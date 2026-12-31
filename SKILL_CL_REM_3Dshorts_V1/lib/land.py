"""Houses, shops, roads, street furniture, trees and rock. `at` is the ground point, `yaw` turns, fronts look towards +z.

How they are made to read well: real depth (frames, sills, steps and eaves that throw shadows), a drawn line on every joint,
trees made of separate leaves with a light side and a dark side, rock in clear bands of colour.
"""
import math
import numpy as np
import tex as T
from kit import box, cyl, lathe, sphere, sheet, extrude, tube, sag, many, Mesh, trs
import props as P
from rides import mats as ride_mats, paintm, slug, decal

INK = .022


def mats(S):
    """materials used here; safe to call more than once"""
    ride_mats(S)
    if "window" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    S.mat("window", "#ffffff", g("window", T.window), 1.0, .22)
    S.mats["window"]["lit"] = "window_g.png"
    S.mat("shopin", "#ffffff", g("shopin", T.shopin), 1.0, .5)
    S.mats["shopin"]["lit"] = "shopin_g.png"
    S.mat("trim", "#fbf7ea", rough=.7)
    S.mat("roof_red", "#ffffff", g("roof_red", T.shingles, "#9c4a3c"), 2.6, .9, bump=.6)
    S.mat("roof_grey", "#ffffff", g("roof_grey", T.shingles, "#5d6478", seed=93), 2.6, .9, bump=.6)
    S.mat("roof_green", "#ffffff", g("roof_green", T.shingles, "#3f7a62", seed=95), 2.6, .9, bump=.6)
    S.mat("rock_red", "#ffffff", g("rock_red", T.strata), 14.0, .95, bump=.7)
    S.mat("rock_grey", "#ffffff", g("rock_grey", T.strata, "#b7a489", "#7d6f68", "#dccdb0", 2048, 97), 14.0, .95, bump=.7)
    S.mat("cactus", "#4f9a63", rough=.8)
    S.mat("needle", "#2f7d55", rough=.85)
    S.mat("needle_dark", "#1d5a48", rough=.9)
    S.mat("needle_light", "#58a866", rough=.85)
    for n, c in (("petal_white", "#fffaf0"), ("petal_yellow", "#f8cf3a"), ("petal_pink", "#ee86a6"), ("petal_blue", "#5a86e0"), ("petal_red", "#e4412f")):
        S.mat(n, c, rough=.7)


def side_tex(S, color):
    """painted wall boards in any colour"""
    k = "siding_" + color[1:]
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.siding, color), 1.5, .85, bump=.6)
    return k


def brick_tex(S, color):
    k = "bricks_" + color[1:]
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.bricks, color), 3.0, .9, bump=.6)
    return k


def frame(S, at, yaw, node=None):
    """helper: A(mesh, material, place, turn, ...) adds a part in the object's own space"""
    return lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m.move(p, r), mat, at, (0, yaw, 0), node=node, **k)


def window(A, x, y, z, w=1.0, h=1.4, trim="trim", shutters=None, arch=False, yaw=0, bars=(2, 2), box_=None):
    """window with frame, sill, glazing bars and optional shutters; (x, y) = middle of the sill on the wall at depth z"""
    R = trs((x, y, z), (0, yaw, 0))
    B = lambda m, mat, p, **k: A(m, mat, (R @ [*p, 1])[:3], (0, yaw, 0), **k)
    t = .09 if w > .7 else .07
    q = Mesh([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, h, 0], [-w / 2, h, 0]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
    B(q, "window", (0, 0, .03), shadow=False)
    for s in (-1, 1):
        B(box(t, h + t, .11, .01), trim, (s * w / 2, -t / 2, .03), ink=.012)
    B(box(w + t, t, .11, .01), trim, (0, h - t / 2, .03), ink=.012)
    B(box(w + .30, .08, .22, .012), trim, (0, -.08, .08), ink=.012)
    for k in range(1, bars[0]):
        B(box(.035, h, .04, .004), trim, (-w / 2 + w * k / bars[0], 0, .04), edge=.004)
    for k in range(1, bars[1]):
        B(box(w, .04, .04, .004), trim, (0, h * k / bars[1] - .02, .045), edge=.004)
    if arch:
        a = np.linspace(0, math.pi, 11)
        B(extrude([(math.cos(u) * (w / 2 + t / 2), math.sin(u) * w * .24) for u in a], .13), trim, (0, h + t / 2, .03), ink=.012, edge=.004)
    else:
        B(box(w + .24, .10, .16, .012), trim, (0, h + t / 2, .05), ink=.012)
    if shutters:
        for s in (-1, 1):
            B(box(w * .42, h + .06, .05, .01), shutters, (s * (w * .71 + t), -.03, .03), ink=.012)
            for k in range(int(h / .12)):
                B(box(w * .32, .035, .03, .004), shutters, (s * (w * .71 + t), .06 + k * .12, .055), edge=.003)
    if box_:
        B(box(w + .10, .18, .22, .015), "wood_dark", (0, -.28, .14), ink=.012)
        return (R @ [0, -.12, .16, 1])[:3]


def door(A, x, y, z, w=.95, h=2.1, mat="wood_red", trim="trim", yaw=0, glass=True):
    R = trs((x, y, z), (0, yaw, 0))
    B = lambda m, mt, p, **k: A(m, mt, (R @ [*p, 1])[:3], (0, yaw, 0), **k)
    B(box(w, h, .08, .01), mat, (0, 0, .03), ink=.010)
    for s in (-1, 1):
        B(box(.11, h + .1, .16, .01), trim, (s * (w / 2 + .05), 0, .04), ink=.012)
        for yy, hh in ((.16, h * .30), (h * .42, h * (.20 if glass else .46))):
            B(box(w * .34, hh, .03, .012), mat, (s * w * .22, yy, .07), ink=.006, edge=.004)
    B(box(w + .34, .16, .20, .012), trim, (0, h, .05), ink=.012)
    if glass:
        B(box(w * .74, h * .24, .03, .008), "window", (0, h * .68, .065), ink=.008, shadow=False, edge=0)
    B(sphere(.045, 9, 6), "gold", (w * .38, h * .44, .11), ink=.006)


def cottage(S, at, yaw=0, w=8.0, d=6.0, h=3.0, floors=1, wall="#f0e6cf", roof="roof_red", shutters="#3f7a8c", porch=True, trimmed="trim", doorm="wood_red", seed=1, chimney=True):
    """wooden house with gabled roof, framed windows, shutters, porch with steps and railing, chimney"""
    mats(S)
    A = frame(S, at, yaw)
    r = np.random.default_rng(seed)
    wm, sh = side_tex(S, wall), paintm(S, shutters) if shutters else None
    H, rise, b = h * floors, d * .40, .45
    A(box(w + .12, b, d + .12, .03), "concrete", ink=INK)
    gable = extrude([(-d / 2, b), (d / 2, b), (d / 2, b + H), (0, b + H + rise), (-d / 2, b + H)], w).move((0, 0, 0), (0, 90, 0))
    gable.uv = np.where(np.abs(gable.n[:, :1]) > .5, gable.v[:, [2, 1]], gable.v[:, [0, 1]])
    A(gable, wm, ink=.03)
    for x in (-1, 1):                                             # corner boards and eaves
        for z in (-1, 1):
            A(box(.16, H, .16, .01), trimmed, (x * w / 2, b, z * d / 2), ink=.010)
        for z in (-1, 1):
            L = math.hypot(d / 2 + .45, rise * (d / 2 + .45) / (d / 2))
            A(box(.10, .20, L, .01), trimmed, (x * (w / 2 + .36), b + H + rise * .5 - rise * .45 / d - .10, z * (d / 4 + .225)), (z * math.degrees(math.atan2(rise, d / 2)), 0, 0), ink=.012)
    e = d / 2 + .5
    for z in (-1, 1):                                             # two roof slabs
        y1, y0 = b + H + rise + .10, b + H - rise * .5 / (d / 2) + .10
        V = np.array([[(x, y0, z * e), (x, y1, 0)] for x in (-w / 2 - .42, w / 2 + .42)])
        m = sheet(V).outward((0, 0, 0))
        s_ = math.hypot(e, y1 - y0)
        m.uv = np.array([[q[0], (0 if abs(q[2]) > .01 else s_)] for q in m.v])
        A(m, roof, ink=.035)
        u = sheet(V - [0, .12, 0]).outward((0, 99, 0))
        A(u, trimmed)
        A(box(w + .84, .13, .05, .008), trimmed, (0, y0 - .13, z * e), ink=.012)
    A(box(w + .86, .12, .26, .03), roof, (0, b + H + rise + .04, 0), ink=.014)
    if chimney:
        x = w * .27 * (1 if seed % 2 else -1)
        A(box(.7, rise + 1.0, .7, .02), "brick", (x, b + H + .25, -d * .12), ink=.022)
        A(box(.86, .16, .86, .02), "concrete", (x, b + H + rise + 1.2, -d * .12), ink=.014)
        for q in (-.16, .16):
            A(cyl(.11, .30, seg=10), "clay", (x + q, b + H + rise + 1.36, -d * .12), ink=.010)
    n = max(2, int(w / 2.6))
    dx = 0 if n % 2 else w / n / 2
    for f in range(floors):
        y = b + f * h + h * .30
        for k in range(n):
            x = (k - (n - 1) / 2) * w / n
            if f == 0 and abs(x - dx) < .1:
                continue
            q = window(A, x, y, d / 2, 1.0, h * .48, trimmed, sh, box_=(f == 0 and not porch))
            if q is not None:
                o = trs(at, (0, yaw, 0))
                P.bush(S, (o @ [*q, 1])[:3], .24, seed * 5 + k, ("petal_red", "petal_yellow", "petal_white")[int(r.integers(3))])
        for s in (-1, 1):
            for z in (-d * .22, d * .22):
                window(A, s * w / 2, y, z, .9, h * .46, trimmed, sh, yaw=90 * s)
    window(A, -w / 2, b + H + rise * .22, 0, .62, .62, trimmed, yaw=-90)
    window(A, w / 2, b + H + rise * .22, 0, .62, .62, trimmed, yaw=90)
    door(A, dx, b, d / 2, mat=doorm, trim=trimmed)
    pd = 1.7 if porch else .9
    pw = w * .86 if porch else 1.7
    px = 0 if porch else dx
    A(box(pw, b - .04, pd, .02), "wood_grey", (px, 0, d / 2 + pd / 2), ink=.016)
    for k in range(2):                                            # steps
        A(box(1.5, .15 * (2 - k), .32, .012), "wood_grey", (dx, 0, d / 2 + pd + .16 + k * .30), ink=.014)
    if porch:
        z = d / 2 + pd - .10
        xs = np.linspace(-pw / 2 + .10, pw / 2 - .10, 5)
        for x in xs:
            A(box(.13, 2.35, .13, .012), trimmed, (x, b, z), ink=.012)
            A(box(.24, .10, .24, .012), trimmed, (x, b + 2.25, z), ink=.010)
        for x0, x1 in zip(xs, xs[1:]):
            if x0 - .1 < dx < x1 + .1 and abs(dx - (x0 + x1) / 2) <= abs(x1 - x0) * .51:
                continue
            for yy in (.18, .86):
                A(box(x1 - x0, .07, .07, .008), trimmed, ((x0 + x1) / 2, b + yy, z), ink=.010)
            for x in np.linspace(x0, x1, 9)[1:-1]:
                A(box(.045, .66, .045, .004), trimmed, (x, b + .22, z), ink=.006, edge=0)
        V = np.array([[(x, b + 2.42, d / 2 + pd + .25), (x, b + 2.95, d / 2 + .02)] for x in (-pw / 2 - .25, pw / 2 + .25)])
        m = sheet(V).outward((0, 0, 0))
        m.uv = np.array([[q[0], 0 if q[1] < b + 2.6 else 2.0] for q in m.v])
        A(m, roof, ink=.026)
        A(sheet(V - [0, .10, 0]).outward((0, 99, 0)), trimmed)
        A(box(pw + .5, .16, .06, .008), trimmed, (0, b + 2.28, d / 2 + pd + .22), ink=.012)


def shop(S, at, yaw=0, w=8.0, d=8.0, floors=3, wall="#b5523d", trim="#f3e7cd", front="#2f6f62", text="BAKERY", awn="cloth_red", cols=None, seed=1, bg=None, stucco=False, goods=True, tank=False):
    """town building: shop front with glass, sign band and awning; brick floors with arched windows; a deep cornice"""
    mats(S)
    A = frame(S, at, yaw)
    r = np.random.default_rng(seed)
    wm = side_tex(S, wall) if stucco else brick_tex(S, wall)
    tm, fm = "trim_" + trim[1:], paintm(S, front)
    S.mat(tm, trim, rough=.8)
    g, f = 3.6, 3.1
    H = g + f * (floors - 1)
    body = box(w, H, d, .03)
    A(body, wm, ink=.035, edge=.014)
    S.lamp((trs(at, (0, yaw, 0)) @ [0, 1.6, d / 2 + 1.4, 1])[:3], "#ffbd6e", 3.5, 7.0, ("night", "dusk", "firenight"))   # the lit shop window spills onto the pavement
    z = d / 2
    for k in range(int(H / 1.1)):                                 # corner stones
        for s in (-1, 1):
            if k * 1.1 > g - .3:
                A(box(.46 if k % 2 else .62, .5, .12, .02), tm, (s * (w / 2 - .22), k * 1.1, z + .03), ink=.010)
    A(box(w + .10, .22, .30, .02), tm, (0, g - .02, z + .05), ink=.016)
    n = cols or max(2, int(w / 2.3))
    for j in range(floors - 1):
        for k in range(n):
            window(A, (k - (n - 1) / 2) * (w - .9) / n, g + j * f + .75, z, 1.05, 1.7, tm, arch=seed % 2 == 0, bars=(2, 2))
        for s in (-1, 1):
            for q in (-.28, .0, .28):
                window(A, s * w / 2, g + j * f + .75, q * d, 1.0, 1.6, tm, yaw=90 * s)
        if 0 < j:
            A(box(w + .04, .12, .14, .012), tm, (0, g + j * f + .05, z + .03), ink=.010)
    # cornice
    A(box(w + .5, .28, .75, .03), tm, (0, H - .06, z + .10), ink=.022)
    A(box(w + .8, .20, 1.0, .03), tm, (0, H + .22, z + .10), ink=.022)
    for x in np.linspace(-w / 2 + .1, w / 2 - .1, int(w / .55)):
        A(box(.16, .30, .30, .02), tm, (x, H - .36, z + .16), ink=.010)
    A(box(w + .04, .5, d, .03), wm, (0, H, 0), ink=.025)
    A(box(w - .4, .06, d - .4, .01), "concrete", (0, H + .50, 0))
    if tank:
        water_tank(S, (trs(at, (0, yaw, 0)) @ [w * .2, H + .5, -d * .2, 1])[:3], 1.1)
    else:
        A(box(1.5, 1.2, 1.5, .04), "brick", (w * .22, H + .5, -d * .2), ink=.02)
        A(cyl(.16, 1.0, seg=10), "silver", (-w * .25, H + .5, -d * .1), ink=.014)
    # shop front
    A(box(w - .5, g - .42, .16, .02), fm, (0, 0, z + .04), ink=.018)
    dx = w * .5 - 1.35
    gx0, gx1 = -w / 2 + .55, dx - .85
    k = (gx1 - gx0) / 2.6
    A(Mesh([(gx0, .78, z + .135), (gx1, .78, z + .135), (gx1, 2.73, z + .135), (gx0, 2.73, z + .135)], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [k, 0], [k, 1], [0, 1]]), "shopin", shadow=False)
    S.mat("shoplight", "#ffdf9e", kind="flat", emit=.35)
    A(box(gx1 - gx0 - .1, .10, .03, .004), "shoplight", ((gx0 + gx1) / 2, 2.60, z + .14), edge=0, shadow=False)
    if goods:
        for _ in range(int((gx1 - gx0) * 5)):
            x, t = r.uniform(gx0 + .2, gx1 - .2), r.uniform(.12, .30)
            lv = 0
            m = ("orange", "red", "cream", "brass", "leaf_light", "blue", "pane", "pipe")[int(r.integers(8))]
            A(box(t, r.uniform(.14, .36), .10, .03) if r.random() < .55 else cyl(t * .4, r.uniform(.14, .34), seg=10), m, (x, .86 + lv * .60, z + .19), ink=.007, edge=.003)
        for lv in (0,):
            A(box(gx1 - gx0 - .1, .03, .16, .004), "wood_dark", ((gx0 + gx1) / 2, .83 + lv * .60, z + .18), ink=.005)
    A(Mesh([(gx0, .78, z + .30), (gx1, .78, z + .30), (gx1, 2.73, z + .30), (gx0, 2.73, z + .30)], [[0, 1, 2], [0, 2, 3]]), "glass", shadow=False)
    for p in np.linspace(gx0, gx1, 4):
        A(box(.08, 1.95, .24, .01), fm, (p, .78, z + .20), ink=.010)
    for y, t in ((.70, .12), (2.72, .12)):
        A(box(gx1 - gx0 + .10, t, .28, .015), fm, ((gx0 + gx1) / 2, y, z + .20), ink=.010)
    for k in range(3):
        a = (gx1 - gx0) / 3
        A(box(a - .34, .42, .05, .012), fm, (gx0 + a * (k + .5), .16, z + .13), ink=.008)
        for q in (0, .16):
            A(tube([(gx0 + a * (k + .30) + q, .95, z + .31), (gx0 + a * (k + .30) + q + .62, 2.6, z + .31)], .018 if q == 0 else .006, 4), "white", shadow=False)
    door(A, dx, .02, z + .12, 1.0, 2.35, fm, tm)
    if text:
        k = "shop_" + slug(text)
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 1024, 150, bg or front, "#fff3d2", "#e9b64c", .88, None, .1), 1.0, .6)
        a, y0 = (w - .7) / 2, g - .66
        A(box(w - .5, .62, .22, .02), fm, (0, y0 - .02, z + .10), ink=.018)
        A(decal([(-a, y0 + .02, z + .218), (a, y0 + .02, z + .218), (a, y0 + .56, z + .218), (-a, y0 + .56, z + .218)]), k, shadow=False)
    if awn:
        o = trs(at, (0, yaw, 0)) @ [(gx0 + gx1) / 2, g - .70, z + .24, 1]
        P.awning(S, o[:3], gx1 - gx0 + .3, 1.15, yaw, awn)


def tower(S, at, w=14, d=14, h=40, glass="#5b86b4", line="#dfe6ee", yaw=0, kind="glass", seed=1):
    """tall building for a skyline. kind: glass or stone"""
    mats(S)
    A = frame(S, at, yaw)
    if kind == "stone":
        k = "facade_t%d" % seed
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.facade, line, 2048, 8, 5, seed + 50, lit=.4), 1.0, .9, bump=.4)
        S.mats[k]["lit"] = k + "_g.png"
        m = box(w, h, d, .05)
        s = np.where(np.abs(m.n[:, :1]) > .5, m.v[:, 2:3] / d, m.v[:, :1] / w)
        m.uv = np.c_[s + .5, m.v[:, 1:2] / 24]
        A(m, k, ink=.07)
        A(box(w + 1, .9, d + 1, .05), paintm(S, line), (0, h, 0), ink=.06)
        A(box(w * .6, 3.5, d * .6, .05), paintm(S, line), (0, h + .8, 0), ink=.06)
        return
    g = paintm(S, glass)
    A(box(w, h, d, .05), g, ink=.07)
    for z in (-1, 1):
        for x in np.linspace(-w / 2, w / 2, int(w / 2) + 1):
            A(box(.14, h, .12, .01), paintm(S, line), (x, 0, z * d / 2), edge=0)
    for x in (-1, 1):
        for z in np.linspace(-d / 2, d / 2, int(d / 2) + 1):
            A(box(.12, h, .14, .01), paintm(S, line), (x * w / 2, 0, z), edge=0)
    for y in np.arange(0, h + 1, 3.0):
        A(box(w + .16, .26, d + .16, .01), paintm(S, line), (0, y, 0), edge=0)


def water_tank(S, at, s=1.0):
    """round wooden roof tank on legs"""
    for x in (-1, 1):
        for z in (-1, 1):
            S.add(tube([(x * 1.05, 0, z * 1.05), (x * .95, 1.7, z * .95)], .07, 6), "iron", at, scale=s, ink=.012)
    S.add(tube([(-1.05, .4, 1.05), (.95, 1.6, .95)], .03, 5), "iron", at, scale=s)
    S.add(cyl(1.35, 2.3, seg=22).move((0, 1.7, 0)), "bark", at, scale=s, ink=.03)
    for y in (1.9, 2.5, 3.1, 3.7):
        S.add(lathe([(1.36, y), (1.385, y + .03), (1.36, y + .06)], 22), "iron", at, scale=s)
    S.add(lathe([(1.55, 3.95), (.05, 5.0), (.001, 5.0)], 22), "roof_grey", at, scale=s, ink=.03)


def barn(S, at, yaw=0, w=9, d=12, h=4.2, wall="#b23a30", roof="roof_grey"):
    """big red barn with a broken-slope roof and white crossed doors"""
    mats(S)
    A = frame(S, at, yaw)
    k = "barn_" + wall[1:]
    S.mat(k, "#ffffff", T.get(S.texdir, k, T.planks, wall, 1024, 8, 53, "#3a1418", False), 2.6, .9, bump=.5)
    pr = [(-w / 2, 0), (w / 2, 0), (w / 2, h), (w * .30, h + 2.2), (0, h + 3.2), (-w * .30, h + 2.2), (-w / 2, h)]
    m = extrude(pr, d)
    m.uv = np.where(np.abs(m.n[:, :1]) > .5, m.v[:, [1, 2]], m.v[:, [1, 0]])
    A(m, k, ink=.04)
    R = [(w / 2 + .5, h - .75), (w * .31, h + 2.28), (0, h + 3.32)]
    for s in (-1, 1):
        for a, b in zip(R, R[1:]):
            V = np.array([[(s * a[0], a[1], z), (s * b[0], b[1], z)] for z in (-d / 2 - .5, d / 2 + .5)])
            q = sheet(V).outward((0, 0, 0))
            q.uv = np.array([[p[2], 0 if abs(p[0] - s * a[0]) < .01 else math.hypot(a[0] - b[0], a[1] - b[1])] for p in q.v])
            A(q, roof, ink=.04)
            A(sheet(V - [0, .14, 0]).outward((0, 99, 0)), "trim")
            for z in (-1, 1):
                A(tube([(s * a[0], a[1] - .08, z * (d / 2 + .5)), (s * b[0], b[1] - .08, z * (d / 2 + .5))], .10, 4), "trim", ink=.014)
    z = d / 2 + .05
    for s in (-1, 1):
        A(box(1.9, 3.3, .12, .02), k, (s * 1.0, 0, z), ink=.016)
        for x in (.13, 1.87):
            A(box(.18, 3.3, .08, .01), "trim", (s * x, 0, z + .08), ink=.010)
        for y in (0, 1.56, 3.12):
            A(box(1.9, .18, .08, .01), "trim", (s * 1.0, y, z + .08), ink=.010)
        for y in (0, 1.56):
            A(box(2.3, .15, .06, .01), "trim", (s * 1.0, y + .80, z + .08), (0, 0, 41 * s), ink=.010)
    A(box(1.5, 1.5, .12, .02), "cabin", (0, h + .4, z), ink=.016)
    for p, q in (((-.8, h + .4), (.16, 1.5)), ((.8, h + .4), (.16, 1.5)), ((0, h + .3), (1.76, .16)), ((0, h + 1.8), (1.76, .16))):
        A(box(q[0], q[1], .10, .01), "trim", (*p, z + .07), ink=.010)
    for x in (-w / 2, w / 2):
        A(box(.2, h, .2, .01), "trim", (x, 0, d / 2), ink=.012)


def picket(S, a, b, h=1.0, mat="trim", gap=.17):
    """picket fence from point a to point b"""
    mats(S)
    a, b = np.array(a, float), np.array(b, float)
    L = float(np.hypot(*(b - a)[[0, 2]]))
    yaw = -math.degrees(math.atan2(b[2] - a[2], b[0] - a[0]))
    p = extrude([(-.045, 0), (.045, 0), (.045, h - .09), (0, h), (-.045, h - .09)], .025)
    k = int(L / gap)
    S.add(many(p, [((x * gap + gap / 2, .06, .03), (0, 0, 0), 1) for x in range(k)]), mat, a, (0, yaw, 0), ink=.010, edge=0)
    for y in (.25, h - .28):
        S.add(box(L, .08, .04, .006).move((L / 2, y, 0)), mat, a, (0, yaw, 0), ink=.010)
    for x in np.linspace(0, L, max(2, int(L / 2.2) + 1)):
        S.add(box(.11, h + .12, .11, .012).move((x, 0, -.04)), mat, a, (0, yaw, 0), ink=.012)


def rail_fence(S, a, b, h=1.1, mat="wood_grey", rails=3):
    """field fence: posts and long rails"""
    a, b = np.array(a, float), np.array(b, float)
    L = float(np.hypot(*(b - a)[[0, 2]]))
    yaw = -math.degrees(math.atan2(b[2] - a[2], b[0] - a[0]))
    n = max(1, int(L / 2.4))
    for k in range(n + 1):
        S.add(box(.14, h + .18, .14, .015).move((k * L / n, 0, 0)), mat, a, (0, yaw, 0), ink=.014)
    for k in range(n):
        for j in range(rails):
            S.add(box(L / n, .12, .05, .01).move(((k + .5) * L / n, .25 + j * (h - .2) / max(1, rails - 1), .08), (0, 0, (k * 7 + j * 5) % 5 - 2)), mat, a, (0, yaw, 0), ink=.010)


def guard_rail(S, x0, x1, z, side=1):
    """steel road barrier along x"""
    pr = [(0, .42), (.06, .47), (.06, .53), (.01, .58), (.06, .63), (.06, .69), (0, .74)]
    m = sheet(np.array([[(x, y, z + side * q) for q, y in pr] for x in (x0, x1)]))
    S.add(P.both(m), "silver")
    S.line([[(x0, y, z + side * (q + .004)), (x1, y, z + side * (q + .004))] for q, y in (pr[0], pr[3], pr[6])], .008)
    for x in np.arange(x0 + 1, x1, 2.4):
        S.add(box(.10, .78, .10, .01), "steel_grey", (x, 0, z - side * .07), ink=.010)


def ribbon(S, path, w, mat, y=.02, tile=8.0, kerb=None):
    """road along a curved line of (x, z) points, texture running with it; kerb = material for raised edges"""
    p = np.array(path, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = np.linspace(-.5, .5, 5)
    V = np.array([[(q[0] + e[0] * w * u, y, q[1] + e[1] * w * u) for u in k] for q, e in zip(p, n)])
    m = sheet(V).outward((p[0, 0], -999, p[0, 1]))
    m.uv = np.array([[a, (u + .5) * tile] for a in s for u in k])
    S.add(m, mat, shadow=False)
    if kerb:
        for u in (-1, 1):
            c = np.array([(q[0] + e[0] * w * .5 * u, y, q[1] + e[1] * w * .5 * u) for q, e in zip(p, n)])
            o = np.array([(e[0] * u, 0, e[1] * u) for e in n])
            K = np.stack([c, c + [0, .14, 0], c + o * .16 + [0, .16, 0], c + o * .36 + [0, .16, 0], c + o * .36 + [0, -.05, 0]], 1)
            S.add(sheet(K).outward((0, -999, 0)), kerb, ink=0)
            S.line([K[:, 1] + o * .02, K[:, 3]], .012)


def road_mat(S, kind="town"):
    k = "road_" + kind
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.road, kind), 8.0, .88 if kind != "dirt" else .96, bump=.6)
    return k


def zebra(S, at, w=6.4, n=8, yaw=0, L=2.6):
    """pedestrian crossing across a road that runs along x"""
    S.mat("paint_road", "#f5f1e6", rough=.8)
    for k in range(n):
        S.add(box(L, .012, w / n * .52, .002).move((0, 0, (k - (n - 1) / 2) * w / n)), "paint_road", at, (0, yaw, 0), shadow=False, edge=0)


def sign_post(S, at, text="STOP", kind="octagon", yaw=0, h=2.3, size=.42):
    """road sign on a pole. kind: octagon (red), diamond (yellow), board (green, for place names)"""
    mats(S)
    A = frame(S, at, yaw)
    k = "rs_%s_%s" % (kind, slug(text))
    if kind == "board":
        w, hh = size * 4.4, size * 1.5
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 1024, 350, "#1f7a55", "#fffdf2", "#fffdf2", .8, None, .05), 1.0, .5)
        for x in (-w * .34, w * .34):
            A(box(.09, h, .06, .01), "steel_grey", (x, 0, -.06), ink=.010)
        A(box(w, hh, .04, .01), "steel_grey", (0, h - hh, -.02), ink=.016)
        A(decal([(-w / 2, h - hh, .006), (w / 2, h - hh, .006), (w / 2, h, .006), (-w / 2, h, .006)]), k, shadow=False)
        return
    n, rot = (8, math.pi / 8) if kind == "octagon" else (4, 0)
    c, f = ("#cf2b2b", "#fffdf6") if kind == "octagon" else ("#f6c21c", "#2b2230")
    S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 512, 512, c, f, None, .72 if kind == "octagon" else .55, None, 0), 1.0, .4)
    A(cyl(.04, h, seg=9), "steel_grey", (0, 0, -.05), ink=.010)
    for R, m, z in ((size, "trim", 0), (size * .90, k, .022)):
        p = np.array([(math.cos(rot + q * 2 * math.pi / n) * R, math.sin(rot + q * 2 * math.pi / n) * R) for q in range(n)])
        e = extrude(p, .03 if z == 0 else .006)
        e.uv = e.v[:, :2] / (2 * size * .95) + .5
        A(e, m, (0, h - .1, z), ink=.018 if z == 0 else 0, edge=0)


def traffic_light(S, at, yaw=0, h=3.4, on="red"):
    mats(S)
    A = frame(S, at, yaw)
    A(lathe([(.14, 0), (.14, .2), (.07, .3), (.06, h)], 12), "iron", ink=.014)
    A(box(.36, 1.0, .30, .04), "yellow", (0, h - .1, .12), ink=.018)
    S.mat("light_red", "#ff4a3d", kind="flat", emit=1.2)
    S.mat("light_green", "#5cff8f", kind="flat", emit=1.2)
    for k, (c, d) in enumerate((("leaf", "green"), ("orange", "yellow"), ("red", "red"))):
        y = h + .08 + k * .30
        A(lathe([(.125, 0), (.125, .16), (.11, .16), (.11, .02)], 14, arc=200), "iron", (0, y, .27), (90, 0, 0))
        lit = (on == "red" and k == 2) or (on == "green" and k == 0)
        A(sphere(.10, 12, 7).move(scale=(1, 1, .4)), ("light_red" if k == 2 else "light_green") if lit else "leaf_dark" if k == 0 else "brass" if k == 1 else "rust", (0, y, .275), shadow=False)


def telegraph(S, pts, h=7.0, yaw=None, wires=3, drop=.5):
    """row of wooden poles with glass insulators and hanging wires; pts = list of ground points"""
    mats(S)
    pts = [np.array(p, float) for p in pts]
    ends = []
    for k, p in enumerate(pts):
        d = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
        a = math.atan2(-d[2], d[0]) if yaw is None else math.radians(yaw)
        o = np.array([math.sin(a), 0, math.cos(a)])
        S.add(tube([p, p + [0, h, 0]], [.14, .10], 9), "bark", ink=.018)
        e = []
        for y, w in ((h - .45, 1.1), (h - 1.15, .85)):
            S.add(box(.10, .12, w * 2, .01), "bark", p + [0, y, 0], (0, math.degrees(a), 0), ink=.014)
            for q in (-.9, -.45, .45, .9):
                c = p + [0, y + .12, 0] + o * w * q
                S.add(lathe([(.03, 0), (.045, .03), (.03, .06), (.045, .09), (.001, .14)], 8), "flask", c, ink=.006)
                if len(e) < wires * 2 and abs(q) > .4:
                    e.append(c + [0, .10, 0])
        ends.append(e)
    for a, b in zip(ends, ends[1:]):
        S.add(many_tubes([sag(p, q, drop, 12) for p, q in zip(a[:wires * 2], b[:wires * 2])], .012), "ink", shadow=False)


def many_tubes(paths, r, seg=4):
    m = tube(paths[0], r, seg, False)
    for p in paths[1:]:
        m = m + tube(p, r, seg, False)
    return m


def billboard(S, at, text, yaw=0, w=6.0, h=2.4, post=3.0, bg="#d8382c", fg="#fff6df", sub=None):
    """advertising board on posts with lamps on top"""
    mats(S)
    A = frame(S, at, yaw)
    k = "bb_" + slug(text)
    S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 1024, int(1024 * h / w), bg, fg, None, .66, sub, .12), 1.0, .7)
    for x in (-w * .36, 0, w * .36):
        A(box(.16, post + h, .16, .015), "wood_dark", (x, 0, -.16), ink=.018)
        A(box(.10, post + h * .7, .10, .01), "wood_dark", (x, 0, -.95), (14, 0, 0), ink=.012)
    A(box(w + .2, h + .2, .10, .02), "trim", (0, post - .1, -.05), ink=.024)
    A(decal([(-w / 2, post, .01), (w / 2, post, .01), (w / 2, post + h, .01), (-w / 2, post + h, .01)]), k, shadow=False)
    for x in (-w * .3, 0, w * .3):
        A(tube([(x, post + h + .1, 0), (x, post + h + .5, .1), (x, post + h + .5, .55)], .022, 5), "iron", ink=.006)
        A(lathe([(.16, 0), (.05, .16), (.001, .18)], 12), "iron", (x, post + h + .36, .6), ink=.010)


# ---------------------------------------------------------------- plants
def spray(S, c, R, n, size, seed, mats3, squash=.8, down=0.0):
    """leaf clusters: each is a fan of 3 pointed leaves, so a crown looks drawn and not like dots"""
    r = np.random.default_rng(seed)
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = np.asarray(c) + d * [R, R * squash, R] * r.uniform(.84, 1.10, (n, 1))
    up = np.cross(d, r.normal(0, 1, (n, 3)))
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    sd = np.cross(d, up)
    lit = d[:, 1] + d[:, 0] * .30 + r.normal(0, .28, n)
    for k, m in enumerate(mats3):
        q = np.digitize(lit, [-.10, .50]) == k
        if not q.any():
            continue
        V, I, N = [], [], []
        for a in (-.75, 0, .75):
            v = up[q] * math.cos(a) + sd[q] * math.sin(a)
            w = np.cross(d[q], v)
            L = size * r.uniform(.8, 1.25, (q.sum(), 1))
            tip = p[q] + v * L + d[q] * L * .35 - [0, 1, 0] * L * down
            mid = p[q] + v * L * .5 + d[q] * L * .30
            o = sum(len(z) for z in V)
            V.append(np.stack([p[q], mid + w * L * .26, tip, mid - w * L * .26], 1).reshape(-1, 3))
            i = np.arange(q.sum())[:, None] * 4 + o
            I += [i + [0, 1, 2], i + [0, 2, 3], i + [2, 1, 0], i + [3, 2, 0]]
            nn = d[q] + [0, .4, 0] + v * .25
            N.append(np.repeat(nn / np.linalg.norm(nn, axis=1, keepdims=True), 4, 0))
        S.add(Mesh(np.vstack(V), np.vstack(I), np.vstack(N)), m)


def oak(S, at, h=8.0, seed=1, n=420, spread=1.0, mats3=("leaf_dark", "leaf", "leaf_light")):
    """big old tree: thick twisting trunk, long boughs, crown of separate leaf clumps with sky between them"""
    mats(S)
    r = np.random.default_rng(seed)
    at = np.array(at, float)
    t = np.linspace(0, 1, 9)
    tr = np.stack([.10 * h * .4 * np.sin(t * 2.2 + seed), h * .50 * t, .04 * h * np.sin(t * 3 + seed * 2)], 1)
    S.add(tube(tr, h * np.interp(t, [0, .08, .25, 1], [.075, .056, .046, .030]), 12), "bark", at, ink=.03)
    for k in range(6):
        a = k * 1.05 + r.uniform(-.3, .3)
        d = np.array([math.cos(a), 0, math.sin(a)])
        S.add(tube([tr[1] * .8, d * h * .07 + [0, h * .02, 0], d * h * .14 + [0, -.04, 0]], [h * .035, h * .024, h * .006], 7), "bark", at, ink=.016)
    for k in range(9):
        a = k * 2.4 + seed
        q = r.uniform(.30, .40) * h * spread * (1 if k < 6 else .35)
        y = h * (r.uniform(.56, .74) if k < 6 else r.uniform(.80, .92))
        e = np.array([math.cos(a) * q, y, math.sin(a) * q])
        s = tr[int(r.integers(5, 9))]
        mid = s * .45 + e * .55 + [0, -h * .04, 0]
        S.add(tube([s, mid, e], [h * .024, h * .016, h * .006], 8), "bark", at, ink=.014)
        for j in range(3 if k < 6 else 2):
            c = at + e + r.normal(0, .075, 3) * h * (1 if j else .2)
            R = h * r.uniform(.11, .165)
            m = sphere(R * .82, 12, 8, .8)
            m.v *= 1 + .10 * np.sin(m.v[:, :1] / R * 5 + k) * np.cos(m.v[:, 1:2] / R * 5)
            S.add(Mesh(m.v, m.i), mats3[0], c, ink=.03)
            spray(S, c, R, int(n * .42), h * .036, seed * 31 + k * 3 + j, mats3)


def pine(S, at, h=9.0, seed=1, n=70, tiers=8):
    """fir tree: drooping tiers of needle sprays, dark inside and lighter at the tips"""
    mats(S)
    r = np.random.default_rng(seed)
    at = np.array(at, float)
    S.add(tube([(0, 0, 0), (0, h * .92, 0)], [h * .028, h * .006], 8), "bark", at, ink=.016)
    for k in range(tiers):
        u = k / tiers
        y, R = h * (.16 + .78 * u), h * .24 * (1 - u) ** .85 + h * .025
        S.add(lathe([(R * .80, -h * .035), (R * .35, h * .055), (.01, h * .13)], 12), "needle_dark", at + [0, y, 0], ink=.02)
        V, I, N = [], [], []
        c = int(n * (1 - u * .6))
        for j in range(c):
            a = j * 2 * math.pi / c + r.uniform(-.12, .12)
            d, e = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
            L = R * r.uniform(.55, 1.12)
            b = d * R * .25 + [0, h * .055 * r.uniform(.4, 1), 0]
            tip = d * L + [0, -h * .045 * r.uniform(.7, 1.3), 0]
            w = h * .017
            o = len(V)
            V += [b, (b + tip) / 2 + e * w + [0, h * .008, 0], tip, (b + tip) / 2 - e * w + [0, h * .008, 0]]
            I += [[o, o + 1, o + 2], [o, o + 2, o + 3], [o + 2, o + 1, o], [o + 3, o + 2, o]]
            N += [d * .5 + [0, .85, 0]] * 4
        S.add(Mesh(V, I, N), ("needle", "needle_light", "needle")[k % 3] if u < .8 else "needle_light", at + [0, y, 0])


def poplar(S, at, h=9.0, seed=1, n=520):
    """tall slim tree"""
    mats(S)
    at = np.array(at, float)
    S.add(tube([(0, 0, 0), (0, h * .4, 0)], [h * .022, h * .012], 8), "bark", at, ink=.014)
    m = sphere(1, 14, 12).move(scale=(h * .085, h * .40, h * .085))
    S.add(m, "leaf_dark", at + [0, h * .55, 0], ink=.025)
    for k in range(5):
        u = k / 4
        spray(S, at + [0, h * (.26 + .62 * u), 0], h * (.105 - .05 * abs(u - .35)), n // 5, h * .026, seed * 11 + k, ("leaf_dark", "leaf", "leaf_light"), 1.25)


def cactus(S, at, h=2.2, seed=1):
    mats(S)
    r = np.random.default_rng(seed)

    def arm(p, w):
        p = np.array(p, float)
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        v = np.r_[np.linspace(0, u[-1] - w * .7, 14), u[-1] - w * .35, u[-1] - w * .1]
        p = np.stack([np.interp(v, u, p[:, k]) for k in range(3)], 1)
        n = 12
        s = np.linspace(0, 1, len(p))
        S.add(tube(p, w * np.r_[np.ones(14), .94, .74], n), "cactus", at, ink=.02)
        S.add(sphere(w * .75, 12, 7, .55), "cactus", np.array(at) + p[-1], ink=.016)
        L = []
        t = np.gradient(p, axis=0)
        for k in range(8):
            a = k * math.pi / 4
            q = []
            for c, d in zip(p, t):
                d = d / np.linalg.norm(d)
                u = np.cross([0, 0, 1], d)
                u = u / max(1e-6, np.linalg.norm(u))
                q.append(c + (math.cos(a) * u + math.sin(a) * np.cross(d, u)) * w * 1.0)
            L.append(q)
        S.line(L, .010, at, mat="needle_dark")
    w = h * .085
    arm([(0, y, 0) for y in np.linspace(0, h, 8)], w)
    for s, y, q in ((-1, .38, .30), (1, .52, .24)):
        a = np.linspace(0, math.pi / 2, 5)
        b = h * .16
        arm([(s * w * .5, h * y, 0)] + [(s * (w + b * math.sin(u)), h * y + b * (1 - math.cos(u)), 0) for u in a] + [(s * (w + b), h * (y + q * r.uniform(.8, 1.2)) + b, 0)], w * .72)


def flowers(S, spots, h=.34, seed=1, kinds=("petal_white", "petal_yellow", "petal_pink", "petal_blue", "petal_red")):
    """wild flowers on thin stalks; spots = list of (x, y, z)"""
    mats(S)
    r = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, 7)[:-1]
    for k, m in enumerate(kinds):
        V, I, C, St = [], [], [], []
        for p in spots[k::len(kinds)]:
            hh = h * r.uniform(.7, 1.3)
            c = np.array(p, float) + [r.normal(0, .03), hh, r.normal(0, .03)]
            St.append([np.array(p, float), c])
            C.append(c)
            q = r.uniform(.05, .075)
            t = trs((0, 0, 0), (r.uniform(-30, 45), r.uniform(0, 360), 0))[:3, :3]
            for u in a:
                o = len(V)
                V += [c, c + t @ [math.cos(u - .42) * q * .8, .02, math.sin(u - .42) * q * .8], c + t @ [math.cos(u) * q * 1.3, .012, math.sin(u) * q * 1.3], c + t @ [math.cos(u + .42) * q * .8, .02, math.sin(u + .42) * q * .8]]
                I += [[o, o + 1, o + 2], [o, o + 2, o + 3], [o + 2, o + 1, o], [o + 3, o + 2, o]]
        if C:
            S.add(Mesh(V, I, np.tile([.1, .95, .3], (len(V), 1))), m)
            S.add(many(sphere(.022, 7, 5), [(c + [0, .012, 0], (0, 0, 0), 1) for c in C]), "brass")
            S.line(St, .006, mat="leaf_dark")


# ---------------------------------------------------------------- rock
def cliff(S, path, h=14.0, mat="rock_red", seed=1, rough=1.0, y=0.0, lean=.18):
    """rock wall along a line of (x, z) points, its face on the right-hand side when walking along the line; broken into buttresses and ledges"""
    mats(S)
    r = np.random.default_rng(seed)
    p = np.array(path, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(8, int(s[-1] / .9))
    u = np.linspace(0, s[-1], n)
    q = np.stack([np.interp(u, s, p[:, k]) for k in (0, 1)], 1)
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    ph = r.uniform(0, 6, 8)
    m = 26
    v = np.linspace(0, 1, m)
    but = np.abs(np.sin(u * .42 + ph[0])) * 1.2 + np.abs(np.sin(u * .95 + ph[1] + np.sin(u * .2))) * .8 + np.abs(np.sin(u * 2.3 + ph[2])) * .35
    top = h * (1 + .10 * np.sin(u * .21 + ph[3]) + .06 * np.sin(u * .7 + ph[4]))
    led = np.interp(v, np.sort(r.uniform(.05, .95, 9)), np.cumsum(r.uniform(.0, 1.0, 9)) / 5)
    R = []
    for k in range(m):
        o = (but * (1 - .30 * v[k]) - led[k] * 1.6 - v[k] * lean * h * .35 + .30 * np.sin(u * 3.1 + v[k] * 9 + ph[5]) * np.sin(v[k] * 17 + ph[6]) + r.normal(0, .07, n)) * rough
        R.append(np.stack([q[:, 0] + nrm[:, 0] * o, y + top * v[k] - .3 * (k == 0), q[:, 1] + nrm[:, 1] * o], 1))
    back = R[-1] - np.stack([nrm[:, 0], nrm[:, 0] * 0, nrm[:, 1]], 1) * 14
    R.append(back)
    V = np.array(R)
    M = sheet(V)
    c = q.mean(0) - nrm.mean(0) * 30
    M = M.outward((c[0], y + h * .3, c[1]))
    M.uv = np.stack([np.tile(u, m + 1), V[..., 1].ravel() - y], 1)
    M.uv[-n:, 1] += 14
    S.add(M, mat, ink=.05)
    S.line([V[k] + np.c_[nrm[:, 0], nrm[:, 0] * 0, nrm[:, 1]] * .02 for k in range(2, m, 5)], .022)
    return V


def mesa(S, at, r0=16, h=18, mat="rock_red", seed=1):
    """flat-topped desert rock on a skirt of rubble"""
    mats(S)
    g = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, 61)
    ph = g.uniform(0, 6, 5)
    f = 1 + .10 * np.sin(a * 2 + ph[0]) + .07 * np.sin(a * 5 + ph[1]) + .05 * np.abs(np.sin(a * 9 + ph[2]))
    f[-1] = f[0]
    pr = [(1.75, 0), (1.35, .20), (1.12, .34), (1.08, .40), (1.00, .42), (.98, .60), (.94, .62), (.92, .80), (.96, .84), (.90, .97), (.84, 1.0), (.001, 1.02)]
    V = np.array([[(math.cos(q) * r0 * k * (w if k > .01 else 1), y * h, math.sin(q) * r0 * k * (w if k > .01 else 1) * .8) for q, w in zip(a, f)] for k, y in pr])
    m = sheet(V).outward((0, h * .4, 0))
    m.uv = np.stack([np.tile(a * r0 * .8, len(pr)), V[..., 1].ravel() * .8], 1)
    S.add(m, mat, at, ink=.06, shadow=False)


def pillar(S, at, r0=5, h=26, mat="rock_grey", seed=1, green=True):
    """sea stack: tall rock with ledges, bushes on top and hanging vines"""
    mats(S)
    g = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, 37)
    ph = g.uniform(0, 6, 6)
    ys = np.linspace(0, 1, 22)
    V = []
    led = np.interp(ys, np.linspace(0, 1, 7), g.uniform(.86, 1.12, 7))
    for k, y in enumerate(ys):
        w = (1.18 - .26 * y) * led[k] * (1 + .10 * np.sin(a * 2 + ph[0] + y * 2) + .08 * np.abs(np.sin(a * 4 + ph[1])) + .03 * np.sin(a * 9 + ph[2] + y * 20))
        w[-1] = w[0]
        V.append(np.stack([np.cos(a) * r0 * w, np.full(37, y * h), np.sin(a) * r0 * w], 1))
    V.append(np.tile([[0, h * 1.01, 0]], (37, 1)))
    V = np.array(V)
    m = sheet(V).outward((0, h / 2, 0))
    m.uv = np.stack([np.tile(a * r0, len(V)), V[..., 1].ravel()], 1)
    S.add(m, mat, at, ink=.06)
    if green:
        c = np.array(at, float) + [0, h, 0]
        for k in range(9):
            q, u = r0 * g.uniform(.15, .95), g.uniform(0, 6.28)
            R = r0 * g.uniform(.22, .40)
            p = c + [math.cos(u) * q, R * .3, math.sin(u) * q]
            S.add(sphere(R * .85, 11, 7, .8), "leaf_dark", p, ink=.05)
            spray(S, p, R, 90, R * .30, seed * 17 + k, ("leaf_dark", "leaf", "leaf_light"))
        L = []
        for k in range(16):
            u = g.uniform(0, 2 * math.pi)
            i = int(u / (2 * math.pi) * 36)
            n = int(g.integers(4, 12))
            L.append(np.array([V[21 - j, i] * [1.02, 1, 1.02] + [0, 0, 0] for j in range(n)]))
        S.line(L, r0 * .009, at, mat="leaf_dark")
        for k, q in enumerate(L):
            for p in q[1:]:
                spray(S, np.array(at) + p, r0 * .05, 4, r0 * .075, seed * 23 + k, ("leaf_dark", "leaf", "leaf_light"), down=.5)
