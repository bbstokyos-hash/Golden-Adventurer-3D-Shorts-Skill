"""Aircraft. Same rules as rides.py: nose to +x, wheels on y = 0, everything hangs on one node the plan can move."""
import math
import numpy as np
import tex as T
from kit import box, lathe, sheet, extrude, tube, trs
from rides import mats, paintm, rim, slug

PX = np.array([-13.0, -12.2, -10.5, -8.2, -5.6, -3, 0, 3, 5.6, 7.6, 9.0, 10.1, 10.9, 11.4, 11.62])      # along the body: position, radius, height of the middle
PR = np.array([.04, .34, .84, 1.36, 1.72, 1.86, 1.90, 1.90, 1.86, 1.72, 1.46, 1.12, .74, .36, .02])
PY = np.array([4.7, 4.55, 4.28, 3.96, 3.72, 3.58, 3.5, 3.5, 3.5, 3.46, 3.38, 3.28, 3.18, 3.12, 3.10])


def skin(x, t, o=0.0):
    """point on the body: t = angle from the +z side upwards, o = distance above the skin"""
    r, y = np.interp(x, PX, PR) + o, np.interp(x, PX, PY)
    return (float(x), float(y + math.sin(t) * r), float(math.cos(t) * r))


def airplane(S, at, yaw=0, node="plane", text="AIR FREIGHT", top="#fbf8ef", stripe="#c8352b", engines=4, door=True):
    """propeller airliner, 25 m; propellers are nodes <node>_p0..3 (turn them with "spin"). door=True: open cargo door on the +z side"""
    mats(S)
    S.node(node, at, (0, yaw, 0))
    A = lambda m, mat, **k: S.add(m, mat, node=node, **k)
    ln = lambda p, w=.012: S.line(p, w, node=node)
    up, lo, red, rad = paintm(S, top), "silver", paintm(S, stripe), math.radians
    xs = np.linspace(-13, 11.62, 96)
    part = lambda t0, t1, n: sheet(np.array([[skin(x, t) for t in np.linspace(t0, t1, n)] for x in xs]))
    q0 = rad(6)
    A(part(q0, math.pi - q0, 34).outward((0, 0, 0)), up, ink=.06)
    A(part(math.pi - q0, 2 * math.pi + q0, 34).outward((0, 9, 0)), lo, ink=.06)
    for side in (0, 1):
        f = (lambda t: t) if side == 0 else (lambda t: math.pi - t)
        A(sheet(np.array([[skin(x, f(t), .012) for t in np.linspace(rad(-1), rad(8), 4)] for x in xs[2:-1]])).outward((0, 3.5, 0)), red)
        ln([[skin(x, f(rad(a)), .014) for x in xs[2:-1]] for a in (-1, 8)], .010)
        ln([[skin(x, f(rad(a)), .010) for a in np.linspace(-84, 88, 60)] for x in (-9.6, -7.2, -2.2, 2.4, 6.2, 8.4)], .009)      # skin joints
        ln([[skin(x, f(rad(a)), .014) for x in np.linspace(-9.6, 8.4, 60)] for a in (48, -34)], .007)
        rot = (69 if side == 0 else 111, 0, 0)
        for k in range(10):                                       # cabin windows: frame, glass, shine
            x = -5.6 + k * 1.16
            if door and side == 0 and -.9 < x < 2.2:
                continue
            p = np.array(skin(x, f(rad(21))))
            A(lathe([(.28, 0), (.28, .05), (.22, .07), (.21, .02)], 18).move(scale=(.86, 1, 1.12)).move(p, rot), "silver", ink=.012)
            A(lathe([(.21, .05), (.001, .05)], 18).move(scale=(.86, 1, 1.12)).move(p, rot), "pane")
            A(box(.05, .012, .22, .004, False).move((-.05, .056, 0), (0, 24, 0)).move(p, rot), "white", edge=0, shadow=False)
        for a0, a1, x0, x1 in ((26, 58, 8.75, 9.75), (62, 88, 9.15, 10.0)):      # cockpit glass
            g = np.array([[skin(x, f(rad(a)), .02) for a in np.linspace(a0, a1, 6)] for x in np.linspace(x0, x1, 5)])
            A(sheet(g).outward((7, 3, 0)), "pane")
            A(tube(np.vstack([g[0], g[1:, -1], g[-1][::-1], g[::-1][1:, 0]]), .030, 5), "silver", ink=.010)
    if door:
        g = np.array([[skin(x, t, .02) for t in np.linspace(rad(-22), rad(44), 9)] for x in np.linspace(-.6, 2.0, 7)])
        A(sheet(g).outward((0, 3.5, 0)), "cabin")
        A(tube(np.vstack([g[0], g[1:, -1], g[-1][::-1], g[::-1][1:, 0]]), .045, 6), "silver", ink=.014)
        A(box(2.6, .07, .55, .02).move((.7, skin(0, rad(-22))[1] - .04, 1.96)), "steel_grey", ink=.016)
    for s in (-1, 1):
        chord, lead, wy = lambda t: 3.7 * (1 - .52 * t), lambda t: 3.1 - 1.55 * t, lambda t: 2.75 + .85 * t
        thick = lambda u, t: .30 * math.sin(math.pi * min(1, max(0, u)) ** .55) * (1 - .6 * t)
        W = np.array([[(lead(t) - chord(t) * u, wy(t) + thick(u, t) * q, s * (1.2 + 15.2 * t)) for q, u in [(1, v) for v in np.linspace(0, 1, 11)] + [(-.35, v) for v in np.linspace(1, 0, 11)]] for t in np.linspace(0, 1, 12)])
        A(sheet(W).outward((0, 3, s * 8)), "silver", ink=.05)
        on = lambda t, u, o=.012: (lead(t) - chord(t) * u, wy(t) + thick(u, t) + o, s * (1.2 + 15.2 * t))
        tt = np.linspace(.06, .96, 14)
        ln([[on(t, .70) for t in tt], [on(t, .22) for t in tt]] + [[on(t, u) for u in np.linspace(.22, .97, 8)] for t in (.10, .30, .48, .50, .66, .92)], .011)
        A(sheet(np.array([[on(t, u, .006) for u in np.linspace(.01, .97, 8)] for t in (.945, .97, .995)])).outward((0, 0, s * 13)), red)
        for j, z in enumerate((5.2, 9.6)[:engines // 2]):
            t = (z - 1.2) / 15.2
            ex, ey = lead(t) + .55, wy(t) - .06
            X = lambda m: m.move((ex, ey, s * z), (0, 0, -90))
            A(X(lathe([(.04, -3.3), (.34, -2.3), (.58, -1.0), (.70, .1), (.72, .75), (.66, 1.10), (.52, 1.16), (.48, .98), (.001, .96)], 24)), lo, ink=.035)
            A(X(lathe([(.715, .42), (.735, .58), (.725, .72)], 24)), red)
            A(X(lathe([(.665, 1.08), (.60, 1.19), (.52, 1.17), (.50, 1.05)], 24)), "chrome", ink=.010)
            ln([[(ex + x, ey + math.cos(a) * r, s * z + math.sin(a) * r) for a in np.linspace(0, 2 * math.pi, 25)] for x, r in ((-.9, .60), (.1, .706), (.42, .732))], .009)
            for k in range(9):                                    # engine cylinders behind the propeller
                a = k * 2 * math.pi / 9
                A(box(.16, .22, .09, .02, False).move((ex + 1.0, ey + math.cos(a) * .30, s * z + math.sin(a) * .30), (math.degrees(a), 0, 0)), "iron", edge=0)
            A(tube([(ex - .5, ey - .62, s * z + .22), (ex - 1.5, ey - .60, s * z + .22)], .07, 8), "pipe", ink=.010)
            pn = f"{node}_p{(s > 0) * 2 + j}"
            S.node(pn, (ex + 1.30, ey, s * z), parent=node)
            S.add(lathe([(.21, -.10), (.20, .12), (.12, .34), (.001, .42)], 16).move((0, 0, 0), (0, 0, -90)), red, node=pn, ink=.016)
            for b in range(3):
                bl = extrude([(-.07, .10), (-.13, .55), (-.12, 1.20), (-.04, 1.42), (.06, 1.40), (.10, .6), (.07, .10)], .035)
                S.add(bl.move((0, 0, 0), (0, 68, 0)).move((0, 0, 0), (120 * b, 0, 0)), "iron", node=pn, ink=.012)
                S.add(box(.05, .17, .20, .01).move((0, 1.22, 0)).move((0, 0, 0), (120 * b, 0, 0)), "yellow", node=pn, edge=0)
        th = np.array([[(-9.9 - .9 * t - 2.0 * (1 - .42 * t) * u, 4.55 + .1 * t + .13 * q * math.sin(math.pi * u ** .6) * (1 - .5 * t), s * (.3 + 4.9 * t)) for q, u in [(1, v) for v in np.linspace(0, 1, 7)] + [(-1, v) for v in np.linspace(1, 0, 7)]] for t in np.linspace(0, 1, 7)])
        A(sheet(th).outward((-11, 4.6, s * 2.6)), up, ink=.04)
        ln([[(-9.9 - .9 * t - 2.0 * (1 - .42 * t) * .64, 4.57 + .1 * t + .12 * (1 - .5 * t), s * (.3 + 4.9 * t)) for t in np.linspace(.08, .95, 7)]], .010)
        gx, gz = 1.35, s * 5.2
        A(tube([(gx, .62, gz), (gx + .1, 2.6, gz)], .11, 10), "chrome", ink=.02)
        A(tube([(gx, .9, gz), (gx - 1.1, 2.6, gz)], .05, 7), "iron", ink=.010)
        A(box(1.5, .85, .05, .02).move((gx - .1, 1.75, gz + s * .42)), lo, ink=.016)
        for dz in (-.28, .28):
            rim(S, (gx, .58, gz + dz), .58, .30, 1 if dz > 0 else -1, 0, node, hub="cream")
    A(extrude([(-12.95, 4.65), (-13.35, 8.15), (-13.05, 8.55), (-12.1, 8.5), (-11.55, 8.1), (-10.2, 5.6), (-8.6, 5.15)], .20), up, ink=.045, edge=.012)
    A(extrude([(-13.16, 6.5), (-13.35, 8.15), (-13.05, 8.55), (-12.1, 8.5), (-11.55, 8.1), (-10.70, 6.5)], .23), red, edge=.010)
    ln([[(-12.25, 4.9, s * .125), (-12.62, 8.4, s * .125)] for s in (-1, 1)], .012)
    A(tube([(8.4, .48, 0), (8.35, 2.4, 0)], .09, 9), "chrome", ink=.018)
    for dz in (-.17, .17):
        rim(S, (8.4, .42, dz), .42, .22, 1 if dz > 0 else -1, 0, node, hub="cream")
    if text:
        k = "air_" + slug(text)
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 1024, 130, top, stripe, None, 1.05, None, 0), 1.0, .3)
        for side in (0, 1):
            f = (lambda t: t) if side == 0 else (lambda t: math.pi - t)
            xx = np.linspace(-4.2, 2.8, 12) if side == 0 else np.linspace(2.8, -4.2, 12)
            m = sheet(np.array([[skin(x, f(a), .014) for a in np.linspace(rad(48), rad(70), 6)] for x in xx]))
            m.uv = np.array([[i / 11, j / 5] for i in range(12) for j in range(6)], float)
            A(m.outward((0, 3.5, 0)), k, shadow=False)
