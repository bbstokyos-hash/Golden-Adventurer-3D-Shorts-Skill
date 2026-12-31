"""Vehicles: cars, lorries, trains and railway track, planes. `at` is the ground point under the middle, `yaw` turns, the nose points to +x.

Give `node` a name and the plan can drive the whole vehicle: "nodes": {"car": [{"at": 0, "pos": [...]}, {"at": "L2", "pos": [...]}]}.
How they are made to read well: big simple body shapes, one strong colour, chrome or dark trim, and a thin drawn line at every panel joint.
"""
import math
import numpy as np
import tex as T
from kit import box, cyl, lathe, sphere, sheet, extrude, tube, many, Mesh, trs

INK = .022


def mats(S):
    """materials used here; safe to call more than once"""
    if "glass" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    for n, c, r, m in (("chrome", "#dfe6f0", .10, .95), ("glass", "#a9d8ee", .06, .1), ("cabin", "#4a4152", .9, 0), ("seat", "#8d6f5a", .85, 0), ("tail", "#e3242b", .25, 0), ("tyre", "#2b2830", .88, 0), ("loco", "#2b3245", .42, .35), ("coal", "#25222b", .9, 0),
                       ("gold", "#eeb548", .28, .75), ("pipe", "#b8743c", .3, .8), ("stone_warm", "#b08a76", .95, 0), ("stone_cool", "#8d8c98", .95, 0), ("stone_pale", "#c9bfb4", .95, 0), ("stone_dark", "#6d6068", .95, 0)):
        S.mat(n, c, rough=r, metal=m)
    S.mats["glass"]["alpha"] = .46
    S.mat("headlight", "#fff6dc", kind="flat", emit=1.15)
    S.mat("stones", "#ffffff", g("stones", T.stones), 2.4, .95, bump=.9)
    S.mat("sleeper", "#ffffff", g("sleeper", T.planks, "#8b7360", 1024, 3, 47, "#3d2f2a", False), .9, .95, bump=.8)
    S.mat("rust", "#ffffff", g("rust", T.blotch, "#8a4a2c", "#5d2f23", "#b86b3a", 1024, 9, 49, 160, "#5a2c22"), 1.2, .9, bump=.5)


def paintm(S, color):
    """glossy paint in any colour"""
    k = "paint_" + color[1:]
    if k not in S.mats:
        S.mat(k, color, rough=.22, metal=.06)
    return k


def slug(t):
    return "".join(q for q in t.lower() if q.isalnum())


def decal(q):
    """flat picture on four corner points: lower left, lower right, upper right, upper left"""
    return Mesh(q, [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


def rim(S, at, r, w, side, yaw=0, node=None, style="spokes", hub="silver"):
    """road wheel: tyre with side wall and tread, rim, spokes or a chrome cap. side = +1 or -1, the outer side along z"""
    c, rot = np.array(at, float), (90 * side, 0, 0)
    P = lambda m, mat, **k: S.add(m.move((0, 0, 0), rot), mat, c, (0, yaw, 0), node=node, **k)
    P(lathe([(.001, -w * .5), (r * .78, -w * .5), (r * .95, -w * .40), (r, -w * .22), (r, w * .22), (r * .95, w * .40), (r * .80, w * .52), (r * .60, w * .42)], 26), "tyre", ink=INK * .8)
    P(lathe([(r * .60, w * .10), (.001, w * .10)], 20), "iron")
    if style == "classic":
        P(lathe([(r * .76, w * .52), (r * .74, w * .535), (r * .62, w * .48)], 26), "cream")
        P(lathe([(r * .60, w * .40), (r * .52, w * .52), (r * .44, w * .44), (r * .30, w * .56), (.001, w * .66)], 24), "chrome", ink=.006)
    else:
        P(lathe([(r * .62, w * .42), (r * .60, w * .50), (r * .53, w * .46), (r * .53, w * .12)], 24), hub, ink=.006)
        P(many(box(r * .46, w * .16, r * .15, .006).move((r * .30, w * .26, 0)), [((0, 0, 0), (0, q * 72, 0), 1) for q in range(5)]), hub, ink=.005)
        P(lathe([(r * .14, w * .2), (r * .13, w * .47), (.001, w * .50)], 14), hub, ink=.005)


CARS = dict(                                                      # L length, W width, g ground gap; heights of nose, bonnet, boot, belt line and roof; r wheel, ax axles, cab: windscreen foot, roof front, roof back, rear glass foot
    sedan=dict(L=4.6, W=1.82, g=.22, nose=.78, hood=.88, boot=.95, belt=.96, roof=1.44, r=.34, ax=(1.42, -1.38), cab=(.92, .20, -1.02, -1.72)),
    classic=dict(L=5.0, W=1.96, g=.24, nose=.80, hood=.94, boot=.92, belt=1.00, roof=1.50, r=.36, ax=(1.52, -1.52), cab=(.72, .28, -1.02, -1.46)),
    wagon=dict(L=4.7, W=1.82, g=.24, nose=.81, hood=.91, boot=1.0, belt=1.00, roof=1.58, r=.35, ax=(1.44, -1.40), cab=(.92, .34, -1.98, -2.24)),
    suv=dict(L=4.7, W=1.96, g=.32, nose=1.0, hood=1.10, boot=1.16, belt=1.18, roof=1.82, r=.41, ax=(1.46, -1.42), cab=(.86, .34, -2.02, -2.26)),
    pickup=dict(L=5.3, W=1.96, g=.36, nose=1.0, hood=1.09, boot=1.10, belt=1.14, roof=1.78, r=.42, ax=(1.72, -1.60), cab=(.98, .44, -.52, -.66)),
    mini=dict(L=3.5, W=1.62, g=.22, nose=.77, hood=.88, boot=.98, belt=.96, roof=1.46, r=.30, ax=(1.06, -1.06), cab=(.78, .30, -1.00, -1.52)),
)


def car(S, at, yaw=0, kind="sedan", color="#d9382c", second=None, node=None, style=None, sign=None, lights=False):
    """a car with cut wheel arches, doors, glass, seats, lamps and trim.
    kind: sedan, classic, wagon, suv, pickup, mini. second: colour of the roof and lower side band. style: 'taxi' or 'police'.
    sign: text on the doors. lights=True adds headlight beams for evening and night"""
    mats(S)
    if node:
        if node not in S.nodes:
            S.node(node, at, (0, yaw, 0))
        at, yaw = (0, 0, 0), 0
    C = CARS[kind]
    L, W, g, r, belt, roof = C["L"], C["W"], C["g"], C["r"], C["belt"], C["roof"]
    a, b, c, d = C["cab"]
    if style == "taxi":
        color = "#f6c21c"
    if style == "police":
        color, second = "#24242f", "#f6f3ea"
    old, bed, h = kind == "classic", kind == "pickup", L / 2
    paint, two = paintm(S, color), paintm(S, second or color)
    A = lambda m, mat, **k: S.add(m, mat, at, (0, yaw, 0), node=node, **k)
    ln = lambda p, w=.0065, mat="ink": S.line(p, w, at, (0, yaw, 0), node=node, mat=mat)
    px = [-h, -h + .10, d - .05, d + .1, a - .05, a + .12, h - .55, h - .09, h]                # side outline from tail to nose
    py = [C["boot"] - .10, C["boot"], C["boot"] + .02, belt, belt, belt - .02, C["hood"] + .02, C["nose"] + .05, C["nose"] + .01]
    top = lambda x: np.interp(x, px, py)
    hw = lambda x: W / 2 * (1 - .13 * np.abs(x / h) ** (5 if old else 4))
    yf = np.array([0, .10, .34, .60, .80, .92, .985, 1.0, 1.012, 1.018])
    zf = np.array([.90, .955, .985, 1.0, .985, .955, .90, .80, .45, 0])
    X = np.unique(np.round(np.r_[np.linspace(-h, h, 33), [q + s * r * 1.20 * math.cos(t) for q in C["ax"] for s in (1, -1) for t in np.linspace(0, 1.57, 9)]], 4))
    X = X[np.r_[True, np.diff(X) > .012]]

    def low(x):
        y = g + .10 * np.clip((np.abs(x) - h + .5) / .5, 0, 1)
        for q in C["ax"]:
            t = np.abs(x - q) / (r * 1.20)
            y = np.where(t < 1, np.maximum(y, r + r * 1.20 * np.sqrt(np.clip(1 - t * t, 0, 1))), y)
        return y
    V = []
    for x in X:
        e = min(1, (h - abs(x)) / .10)                            # soft round nose and tail
        y1, w = top(x) - .05 * (1 - e) ** 2, hw(x) - .06 * (1 - e) ** 2
        y = np.maximum(g + (y1 - g) * yf, min(low(x), y1 - .02))
        V.append(np.stack([np.full(19, x), np.r_[y, y[-2::-1]], np.r_[zf * w, -zf[-2::-1] * w]], 1))
    V = np.array(V)
    mid = (0, .6, 0)
    body = sheet(V).outward(mid)
    for s in (0, -1):
        body = body + Mesh(np.vstack([[V[s].mean(0)], V[s]]), [[0, j + 1, j + 2] for j in range(18)]).outward(mid)
    A(body, paint, ink=INK)
    side = lambda x, y: float(np.interp((y - g) / (top(x) - g), yf, zf) * hw(x))
    on = lambda x, y, s, o=.004: (x, y, s * (side(x, y) + o))
    A(box(L * .92, .16, W * .80, .03).move((0, g - .02, 0)), "iron")
    for q in C["ax"]:                                             # dark wheel wells, arch lips, wheels
        A(box(r * 2.3, r * 1.1, W * .66, .02).move((q, r, 0)), "iron", edge=0)
        for s in (-1, 1):
            t = np.linspace(.06, math.pi - .06, 15)
            A(tube([on(q + math.cos(u) * r * 1.21, r + math.sin(u) * r * 1.21, s, .010) for u in t], .018, 5), "chrome" if old else paint if kind in ("sedan", "mini") else "tyre")
            ln([[on(q + math.cos(u) * r * 1.30, r + math.sin(u) * r * 1.30, s, .006) for u in t]], .005)
            rim(S, (trs(at, (0, yaw, 0)) @ [q, r, s * (W / 2 - .13), 1])[:3], r, .22, s, yaw, node, "classic" if old else "spokes")
    for s in (-1, 1):                                             # two-tone band, trim, door gaps, handles, mirrors
        xs = np.linspace(-h + .12, h - .12, 40)
        band = None
        if style == "police":
            band = np.linspace(d + .35, a + .02, 16), (.10, .35, .60, .80, .97)
        elif second:
            band = xs, (.12, .30, .50, .62)
        if band:
            A(sheet(np.array([[on(x, max(g + (belt - g) * q, float(low(x)) + .012 * (1 + j)), s, .006) for j, q in enumerate(band[1])] for x in band[0]])).outward(mid), two)
        if style == "taxi":
            S.mat("checks", "#ffffff", T.get(S.texdir, "checks", T.strip), 1.0, .5)
            x = np.linspace(-h + .5, h - .7, 30)
            m = sheet(np.array([[on(q, belt - .30 + .12 * k, s, .007) for k in (0, 1)] for q in x]))
            m.uv = np.stack([np.repeat(x / 1.1, 2), np.tile([0, 1], 30)], 1)
            A(m.outward(mid), "checks")
        if old or kind in ("wagon", "suv"):
            A(tube([on(x, g + (belt - g) * (.62 if old else .46), s, .008) for x in xs], .014, 5), "chrome" if old else "tyre")
        m = (b + c) / 2 + .10
        doors = [a - .02, m, c + .12] if kind not in ("pickup", "mini") else [a - .02, c + .02]
        D = [[on(x, y, s, .009) for y in np.linspace(max(g + .12, float(low(x)) + .02), belt - .015, 9)] for x in doors]
        D.append([on(x, g + .12, s, .009) for x in np.linspace(doors[-1], doors[0], 14) if low(x) < g + .11])
        D.append([on(x, belt - .012, s, .009) for x in np.linspace(-h + .25 if not bed else c, h - .5, 22)])
        ln([q for q in D if len(q) > 1])
        for x in doors[:-1]:
            A(box(.17, .035, .035, .012).move(on(x - (.62 if len(doors) > 2 else .95), belt - .14, s, .012)), "chrome", ink=.005, edge=0)
        A(sphere(.085, 12, 8).move(scale=(.75, .75, 1.1)).move((a - .16, belt + .09, s * (W / 2 + .03))), "chrome" if old else paint, ink=.010)
        A(sphere(.07, 10, 6).move(scale=(.2, .8, 1.1)).move((a - .225, belt + .09, s * (W / 2 + .03))), "pane")
    # cabin
    w0, w1, cm = W / 2 * .91, W / 2 * .74, ((a + d) / 2, belt, 0)
    A(box(a - d - .02, .03, w0 * 1.9, .004).move(((a + d) / 2, belt - .004, 0)), "cabin", edge=0)
    Pb, Pr = lambda x, s: np.array([x, belt, s * float(hw(x)) * .90]), lambda x, s: np.array([x, roof - .05, s * w1])
    pane = lambda q: Mesh(q, [[0, 1, 2], [0, 2, 3]]).outward(cm)
    for m in [pane([Pb(a, -1), Pb(a, 1), Pr(b, 1), Pr(b, -1)]), pane([Pb(d, -1), Pb(d, 1), Pr(c, 1), Pr(c, -1)])] + [pane([Pb(a, s), Pb(d, s), Pr(c, s), Pr(b, s)]) for s in (-1, 1)]:
        A(m, "glass", shadow=False)
    for s in (-1, 1):
        A(tube([Pb(a, s), Pr(b, s)], .032, 7), two, ink=.008)
        A(tube([Pb(d, s), Pr(c, s)], .085 if kind in ("sedan", "classic", "mini") else .05, 7), two, ink=.010)
        x = (b + c) / 2 + .10
        if not bed:
            A(tube([Pb(x, s), Pr(x, s)], .030, 6), "chrome" if old else "iron")
        if kind in ("wagon", "suv"):
            A(tube([Pb(c + .36, s), Pr(c + .30, s)], .045, 6), two, ink=.008)
        for p in (.30, .42):                                      # two bright streaks across the side glass
            A(tube([Pb(b - (b - c) * p, s) * [1, 1, 1.006], Pr(b - (b - c) * (p - .14), s) * [1, 1, 1.006]], .012 if p < .4 else .005, 4), "white", shadow=False)
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 11), indexing="ij")
    f = (1 - np.abs(v) ** 5) * (1 - np.abs(u * 2 - 1) ** 6)
    tp = np.stack([c - .08 + (b - c + .14) * u, roof - .055 + .075 * np.clip(f, 0, 1) ** .6, v * (w1 + .03)], 2)
    A(sheet(tp).outward(((b + c) / 2, roof - 1, 0)), two, ink=.014)
    A(sheet(tp * [1, 0, 1] + [0, roof - .075, 0]).outward(((b + c) / 2, roof + 1, 0)), "cream")
    for x in [b - .42] if bed or kind == "mini" else [b - .30, c + .42]:
        for s in (-1, 1):
            A(box(.14, roof - belt - .18, .46, .05).move((x - .28, belt - .04, s * W * .22), (0, 0, 7)), "seat", ink=.008, edge=.003)
            A(box(.10, .15, .24, .04).move((x - .33, roof - .25, s * W * .22), (0, 0, 7)), "seat", ink=.006, edge=0)
    A(box(.30, .10, w0 * 1.7, .03).move((a - .26, belt, 0)), "cabin", ink=.006)
    t = np.linspace(0, 2 * np.pi, 19)
    A(tube(np.stack([t * 0, np.cos(t) * .17, np.sin(t) * .17], 1), .016, 6).move((a - .50, belt + .14, -W * .22), (0, 0, 24)), "tyre")
    # front and back
    ny, nw = C["nose"], hw(h) - .05
    if old:
        for s in (-1, 1):
            A(lathe([(.15, -.06), (.16, 0), (.15, .05), (.125, .02), (.10, .045), (.001, .05)], 22).move((h - .03, ny - .13, s * (nw - .17)), (0, 0, -90)), "chrome", ink=.010)
            A(sphere(.118, 16, 9).move(scale=(.42, 1, 1)).move((h + .012, ny - .13, s * (nw - .17))), "headlight", shadow=False)
            A(sphere(.045, 9, 6).move((h + .03, ny - .33, s * (nw - .10))), "orange", ink=.006)
            A(lathe([(.075, 0), (.06, .055), (.001, .07)], 14).move((-h, C["boot"] - .22, s * (nw - .15)), (0, 0, 90)), "tail", ink=.010)
            A(extrude([(-h + .02, C["boot"] - .10), (-h + 1.25, C["boot"]), (-h - .03, C["boot"] + .16)], .07).move((0, 0, s * (nw - .02))), paint, ink=.012)
        A(box(.05, .24, nw * 1.14, .02).move((h - .01, ny - .28, 0)), "iron", ink=.014)
        for y in np.linspace(.03, .21, 4):
            A(box(.03, .016, nw * 1.12, .003).move((h + .02, ny - .28 + y, 0)), "chrome", edge=0)
        for z in np.linspace(-.5, .5, 11):
            A(box(.02, .22, .012, .002).move((h + .014, ny - .27, z * nw * 1.08)), "chrome", edge=0)
        for x in (h + .06, -h - .06):
            q = np.linspace(-1, 1, 17)
            A(tube(np.stack([x - np.sign(x) * .18 * np.abs(q) ** 5, q * 0 + g + .15, q * (W / 2 + .01)], 1), .078, 10).outward((x, g + .15, 0)), "chrome", ink=.014)
            for z in (-.45, .45):
                A(lathe([(.001, 0), (.05, .01), (.06, .08), (.04, .16), (.001, .18)], 12).move((x + np.sign(x) * .04, g + .07, z)), "chrome", ink=.008)
        A(lathe([(.02, 0), (.03, .05), (.001, .16)], 8).move((h - .22, ny + .05, 0), (0, 0, -70)), "chrome")
    else:
        gy = ny - (.34 if kind == "suv" else .26)
        for x in (h - .035, -h + .035):
            A(box(.07, .20, nw * 1.96, .03).move((x, g + .10, 0)), "tyre", ink=.012)
        A(box(.05, .22 if kind == "suv" else .15, nw * 1.06, .02).move((h - .006, gy, 0)), "iron", ink=.010)
        for y in (.04, .09):
            A(box(.02, .012, nw * .98, .002).move((h + .022, gy + y, 0)), "chrome", edge=0)
        for s in (-1, 1):
            A(box(.10, .17, .40, .03).move((h - .035, ny - .25, s * (nw - .20))), "iron", ink=.012, edge=0)
            A(box(.10, .13, .34, .03).move((h - .022, ny - .23, s * (nw - .20))), "headlight", ink=.012, shadow=False, edge=0)
            A(box(.05, .05, .22, .015).move((h - .01, g + .20, s * (nw - .2))), "headlight", ink=.006, edge=0, shadow=False)
            A(box(.07, .12, .36, .025).move((-h + .035, C["boot"] - .30, s * (nw - .20))), "tail", ink=.010, edge=0)
    for s in (1, -1):
        A(box(.015, .11, .40, .004).move((s * (h + (.145 if old else .006)), g + (.10 if old else .22), 0)), "cream", ink=.006)
    J = [[(x, top(x) + .026, s * hw(x) * .62) for x in np.linspace(a + .16, h - .18, 9)] for s in (-1, 1)] + [[(a + .16, top(a + .16) + .028, z * hw(a)) for z in np.linspace(-.62, .62, 7)]]
    if kind in ("sedan", "classic"):
        J.append([(-h + .30, C["boot"] + .030, z * hw(d)) for z in np.linspace(-.7, .7, 7)])
    ln(J)
    if bed:                                                       # the load bed: rails, floor, tailgate, a dark inside
        bx, bl = (-h + .06 + d - .08) / 2, d - .08 + h - .06
        A(box(bl, .02, W * .74, .004).move((bx, C["boot"] + .012, 0)), "cabin", edge=0)
        for s in (-1, 1):
            A(box(bl, .13, .10, .03).move((bx, C["boot"] - .02, s * W * .415)), paint, ink=.010)
        for x in (-h + .09, d - .10):
            A(box(.09, .13, W * .84, .03).move((x, C["boot"] - .02, 0)), paint, ink=.010)
    if kind in ("wagon", "suv"):
        for s in (-1, 1):
            z = s * w1 * .86
            A(tube([(b - .15, roof + .03, z), (b - .25, roof + .09, z), (c + .25, roof + .09, z), (c + .15, roof + .03, z)], .018, 6), "chrome" if kind == "wagon" else "tyre", ink=.005)
    if style == "taxi":
        lamp(S, "TAXI", ((b + c) / 2, roof + .02, 0), at, yaw, node, "#ffe27a", "#2b2230", .62, .17)
    if style == "police":
        A(box(.22, .05, 1.02, .015).move(((b + c) / 2 + .1, roof + .02, 0)), "iron", ink=.008)
        S.mat("beacon_r", "#ff3b3b", kind="flat", emit=.9)
        S.mat("beacon_b", "#3f78ff", kind="flat", emit=.9)
        for s, m in ((-1, "beacon_r"), (1, "beacon_b")):
            A(box(.20, .13, .42, .05).move(((b + c) / 2 + .1, roof + .07, s * .27)), m, ink=.010, edge=0, shadow=False)
    if sign or style == "police":
        t = sign or "POLICE"
        k = "car_" + slug(t)
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, t, 1024, 220, "#f6f3ea" if style == "police" else color, "#24242f" if style in ("police", "taxi") else "#fff6df", None, .95, None, 0), 1.0, .4)
        for s in (-1, 1):
            x0, y0, w, hh = (b + c) / 2 + .05, g + (belt - g) * .40, s * .675, .29
            A(decal([on(x0 - w, y0, s, .011), on(x0 + w, y0, s, .011), on(x0 + w, y0 + hh, s, .011), on(x0 - w, y0 + hh, s, .011)]), k, shadow=False)
    if lights:
        S.mat("beam", "#ffe9b0", kind="glow", alpha=.10)
        for s in (-1, 1):
            A(lathe([(.10, 0), (1.5, 8.0)], 18).move((h, ny - .16, s * (nw - .19)), (0, 0, -94)), "beam", shadow=False)


def lamp(S, text, p, at, yaw, node, bg, fg, w, h):
    """small lit sign seen from front and back, such as a taxi lamp"""
    k = "lamp_" + slug(text)
    S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 512, 160, bg, fg, None, .95, None, 0), 1.0, kind="flat", emit=1.0)
    S.add(box(.18, h, w, .02).move(p), "cream", at, (0, yaw, 0), node=node, ink=.010)
    for s in (-1, 1):
        q = np.array([[s * .093, .012, s * w * .47], [s * .093, .012, -s * w * .47], [s * .093, h - .012, -s * w * .47], [s * .093, h - .012, s * w * .47]]) + p
        S.add(decal(q), k, at, (0, yaw, 0), node=node, shadow=False)


def lorry(S, at, yaw=0, color="#3f8f78", body="box", second="#f3ead6", text=None, node=None):
    """delivery lorry, 6.4 m. body: 'box' (closed, text on the side), 'flat' (wooden load bed), 'tow' (small crane)"""
    mats(S)
    if node:
        if node not in S.nodes:
            S.node(node, at, (0, yaw, 0))
        at, yaw = (0, 0, 0), 0
    paint, two, W = paintm(S, color), paintm(S, second), 2.0
    A = lambda m, mat, **k: S.add(m, mat, at, (0, yaw, 0), node=node, **k)
    ln = lambda p, w=.008, mat="ink": S.line(p, w, at, (0, yaw, 0), node=node, mat=mat)
    A(box(6.2, .22, 1.1, .03).move((0, .52, 0)), "iron", ink=INK)
    A(extrude([(1.20, .62), (1.20, 2.26), (1.32, 2.36), (2.10, 2.36), (2.26, 2.26), (2.50, 1.46), (3.02, 1.34), (3.14, 1.20), (3.14, .62)], W * .94), paint, ink=INK * 1.2, edge=.008)
    for s in (-1, 1):
        z = s * W * .472
        A(extrude([(1.42, 1.46), (1.42, 2.16), (2.10, 2.16), (2.34, 1.46)], .02).move((0, 0, z)), "pane", ink=.016, edge=0)
        for q in (.06, .13):
            A(tube([(1.62 + q, 1.52, z + s * .014), (1.86 + q, 2.10, z + s * .014)], .012 if q < .1 else .005, 4), "white", shadow=False)
        ln([[(x, y, z + s * .012) for x, y in ((1.34, .80), (1.34, 2.24), (2.14, 2.24), (2.42, 1.44), (2.42, .98))]])
        A(box(.16, .035, .04, .01).move((1.52, 1.28, z + s * .02)), "chrome", ink=.005, edge=0)
        t = np.linspace(0, math.pi, 13)                           # round front wing over the wheel
        A(sheet(np.array([[(2.36 + math.cos(u) * .62, .50 + math.sin(u) * .56, s * q) for u in t] for q in (W * .40, W * .55)])).outward((2.36, .5, s * .95)), two, ink=.02)
        A(Mesh([(2.36, .50, s * W * .55)] + [(2.36 + math.cos(u) * .62, .50 + math.sin(u) * .56, s * W * .55) for u in t], [[0, k + 1, k + 2] for k in range(12)]).outward((2.36, .5, 0)), two)
        A(box(.9, .07, .24, .02).move((1.60, .56, s * W * .48)), "iron", ink=.012)
        A(tube([(2.22, 1.60, s * W * .47), (2.40, 1.72, s * W * .62)], .014, 5), "chrome")
        A(box(.05, .30, .18, .02).move((2.40, 1.58, s * W * .66)), "chrome", ink=.010)
        A(lathe([(.16, -.08), (.16, .03), (.12, .05), (.001, .06)], 18).move((3.14, 1.06, s * .68), (0, 0, -90)), "chrome", ink=.012)
        A(sphere(.125, 14, 8).move(scale=(.4, 1, 1)).move((3.18, 1.06, s * .68)), "headlight", shadow=False)
        A(sphere(.05, 8, 5).move((1.9, 2.40, s * .5)), "orange", ink=.008)
        for x in (2.36, -1.55, -2.45):
            rim(S, (trs(at, (0, yaw, 0)) @ [x, .46, s * (W / 2 + .02 if x > 0 else W / 2 - .10), 1])[:3], .46, .28, s, yaw, node, hub="cream")
    A(Mesh([(2.275, 2.22, -.86), (2.275, 2.22, .86), (2.505, 1.49, .86), (2.505, 1.49, -.86)], [[0, 1, 2], [0, 2, 3]]).outward((0, 1.6, 0)), "pane")
    ln([[(2.29, 2.22, -.86), (2.29, 2.22, .86), (2.52, 1.49, .86), (2.52, 1.49, -.86), (2.29, 2.22, -.86)], [(2.29, 2.22, 0), (2.52, 1.49, 0)]], .014)
    A(box(.06, .50, .92, .03).move((3.12, .72, 0)), "iron", ink=.014)
    for z in np.linspace(-.40, .40, 9):
        A(box(.03, .46, .03, .006).move((3.16, .74, z)), "chrome", edge=0)
    A(box(.16, .22, 2.05, .05).move((3.24, .42, 0)), "chrome", ink=INK)
    A(box(.02, .12, .42, .004).move((3.33, .46, 0)), "cream", ink=.006)
    if body == "box":
        A(box(4.1, 2.2, 2.14, .05).move((-.98, .80, 0)), two, ink=INK * 1.3)
        for s in (-1, 1):
            for y in (.86, 2.80):
                A(box(4.14, .14, .03, .01).move((-.98, y, s * 1.075)), paint, ink=.008)
            ln([[(x, 1.02, s * 1.078), (x, 2.78, s * 1.078)] for x in np.linspace(-2.4, .5, 5)], .005)
        for z in (-.5, .5):
            A(tube([(-3.06, .95, z), (-3.06, 2.85, z)], .022, 6), "chrome", ink=.006)
        ln([[(-3.042, .9, 0), (-3.042, 2.9, 0)]], .012)
        if text:
            k = "lorry_" + slug(text)
            S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 1024, 330, second, color, None, .92, None, .05), 1.0, .5)
            for s in (-1, 1):
                A(decal([(-.98 - s * 1.55, 1.32, s * 1.084), (-.98 + s * 1.55, 1.32, s * 1.084), (-.98 + s * 1.55, 2.32, s * 1.084), (-.98 - s * 1.55, 2.32, s * 1.084)]), k, shadow=False)
        return
    A(box(4.1, .14, 2.1, .03).move((-.98, .80, 0)), "wood", ink=INK)
    if body == "flat":
        for s in (-1, 1):
            for y in (.97, 1.17):
                A(box(4.1, .17, .06, .012).move((-.98, y, s * 1.02)), "wood", ink=.012)
            for x in np.linspace(-2.9, .95, 5):
                A(box(.08, .48, .05, .01).move((x, .86, s * 1.07)), "iron", ink=.008)
        for x in (-3.0, 1.04):
            A(box(.06, .42 if x < 0 else 1.0, 2.0, .012).move((x, .94, 0)), "wood", ink=.012)
    else:
        A(box(3.4, .34, 1.5, .05).move((-.9, .94, 0)), paint, ink=INK)
        for s in (-1, 1):
            A(tube([(.6, 1.2, s * .5), (-2.5, 2.5, s * .18)], .06, 8), "yellow", ink=.014)
            A(tube([(-1.2, 1.2, s * .5), (-1.7, 2.15, s * .28)], .045, 7), "yellow", ink=.012)
        A(tube([(-2.5, 2.5, 0), (-2.5, 1.5, 0)], .018, 5), "iron")
        t = np.linspace(math.pi * .5, -math.pi * .9, 12)
        A(tube(np.stack([np.cos(t) * .11 - 2.5, np.sin(t) * .11 + 1.40, t * 0], 1), .026, 6), "iron", ink=.008)


# ---------------------------------------------------------------- railway
RAIL = .50                                                        # height of the rail top above the ground


def track(S, x0, x1, z=0.0, near=(-9, 9), y=0.0, bed="stones", gauge=1.435, seed=1):
    """straight track along x: loose stones, weathered sleepers, shaped rails with bolted joints. near = the part that gets real single stones"""
    mats(S)
    r = np.random.default_rng(seed)
    L, c = x1 - x0, (x0 + x1) / 2
    if bed:
        prof = np.array([(-2.5, 0), (-2.05, .07), (-1.55, .25), (0, .27), (1.55, .25), (2.05, .07), (2.5, 0)])
        xs = np.linspace(x0, x1, max(2, int(L / 2)))
        m = sheet(np.array([[(x, y + p[1], z + p[0]) for x in xs] for p in prof])).outward((c, y - 50, z))
        m.uv = np.stack([m.v[:, 0], m.v[:, 2]], 1)
        S.add(m, bed)
        k = int((near[1] - near[0]) * 120)
        pz, px = r.uniform(-2.45, 2.45, k), r.uniform(near[0], near[1], k)
        py = np.interp(pz, prof[:, 0], prof[:, 1])
        for j, mt in enumerate(("stone_cool", "stone_warm", "stone_dark", "stone_pale")):
            S.add(many(sphere(1, 6, 4, .72), [((px[q], y + py[q] + .01, z + pz[q]), (r.uniform(-25, 25), r.uniform(0, 360), 0), r.uniform(.035, .085)) for q in range(j, k, 4)]), mt, ink=.005)
    ties = [((x + r.normal(0, .012), y + .20 + r.normal(0, .006), z + r.normal(0, .02)), (0, r.normal(0, .8), 0), 1) for x in np.arange(x0 + .3, x1, .62)]
    S.add(many(box(.24, .14, 2.5, .015), ties), "sleeper", ink=.012)
    web = np.array([(-.075, 0), (-.075, .018), (-.014, .035), (-.012, .115), (-.036, .128), (-.036, .16), (.036, .16), (.036, .128), (.012, .115), (.014, .035), (.075, .018), (.075, 0)])
    for s in (-1, 1):
        zz = z + s * gauge / 2
        S.add(extrude(web, L).move((c, y + .34, zz), (0, 90, 0)), "rust", ink=.008, edge=.003)
        S.add(box(L, .012, .066, .003).move((c, y + .494, zz)), "chrome", edge=0)
        for x in np.arange(x0 + 2 + (s > 0) * 1.2, x1, 6.2):
            if near[0] - 14 < x < near[1] + 14:
                for q in (-1, 1):
                    S.add(box(.62, .075, .018, .004).move((x, y + .375, zz + q * .022)), "rust", ink=.006)
                    for b in (-.22, -.08, .08, .22):
                        S.add(cyl(.018, .02, seg=6).move((x + b, y + .412, zz + q * .032), (90 * q, 0, 0)), "iron")
                S.line([[(x, y + .34, zz - .04), (x, y + .502, zz - .038), (x, y + .502, zz + .038), (x, y + .34, zz + .04)]], .006)
        pl = [((x, y + .335, zz), (0, 0, 0), 1) for x in np.arange(x0 + .3, x1, .62) if near[0] - 8 < x < near[1] + 8]
        if pl:
            S.add(many(box(.18, .022, .26, .004), pl), "rust", ink=.004)


def spoked(r, w, n=12):
    """iron wheel with spokes, lying in the x-y plane"""
    a = lathe([(r * .86, w / 2), (r * .86, -w / 2), (r, -w / 2), (r, w / 2), (r * .86, w / 2)], 28).move((0, 0, 0), (90, 0, 0))
    b = lathe([(.001, -w * .7), (r * .17, -w * .7), (r * .17, w * .7), (.001, w * .7)], 14).move((0, 0, 0), (90, 0, 0))
    s = many(box(r * .80, r * .075, w * .5, .006, False).move((r * .46, 0, 0)), [((0, 0, 0), (0, 0, k * 360 / n), 1) for k in range(n)])
    s.e = []
    return a + b + s


def steam_engine(S, at, yaw=0, color="#2b3245", trim="#c8352b", number="27", node="train", tender=True):
    """steam locomotive with tender on the rails (at = point on the ground under the middle of the engine); it moves with its node"""
    mats(S)
    S.node(node, (at[0], at[1] + RAIL, at[2]), (0, yaw, 0))
    paint, red, y = paintm(S, color), paintm(S, trim), 2.05
    A = lambda m, mat, **k: S.add(m, mat, node=node, **k)
    X = lambda m, p: m.move(p, (0, 0, -90))
    A(X(lathe([(.001, 0), (.80, 0), (.80, 5.0), (.001, 5.0)], 30), (-1.6, y, 0)), paint, ink=.035)
    A(X(lathe([(.86, 0), (.86, 1.15), (.78, 1.22), (.001, 1.22)], 30), (3.4, y, 0)), "loco", ink=.035)
    A(X(lathe([(.66, 0), (.58, .06), (.001, .10)], 26), (4.62, y, 0)), "loco", ink=.02)
    for k in range(12):
        q = k * math.pi / 6
        A(sphere(.035, 7, 4).move((4.64, y + math.cos(q) * .72, math.sin(q) * .72)), "gold")
    for x in (-1.3, -.1, 1.1, 2.3, 3.4):
        e = .06 if x > 3 else 0
        A(X(lathe([(.80 + e, 0), (.825 + e, .02), (.825 + e, .09), (.80 + e, .11)], 30), (x, y, 0)), "gold")
    A(lathe([(.34, 0), (.24, .18), (.22, .78), (.40, 1.12), (.44, 1.22), (.36, 1.24), (.30, 1.1), (.001, 1.1)], 22).move((3.95, y + .74, 0)), "loco", ink=.03)
    A(lathe([(.42, 1.13), (.455, 1.18), (.44, 1.23)], 22).move((3.95, y + .74, 0)), "gold")
    for x, s in ((1.9, 1.0), (.35, .86)):
        A(lathe([(.36, 0), (.33, .12), (.33, .36), (.25, .52), (.10, .60), (.001, .61)], 20).move((x, y + .72, 0), scale=s), "gold" if x > 1 else paint, ink=.022)
    A(tube([(-.5, y + .70, .18), (-.5, y + 1.12, .18)], .05, 8), "gold", ink=.01)
    A(box(.34, .42, .42, .04).move((4.30, y + .82, 0)), red, ink=.02)       # lamp
    A(X(lathe([(.15, 0), (.19, .10), (.17, .12), (.14, .04), (.001, .04)], 18), (4.46, y + 1.04, 0)), "gold", ink=.014)
    A(sphere(.135, 14, 8).move(scale=(.4, 1, 1)).move((4.54, y + 1.04, 0)), "headlight", shadow=False)
    A(box(.22, .40, 2.3, .03).move((4.75, .62, 0)), red, ink=.03)           # buffer beam and cow catcher
    for s in (-1, 1):
        A(X(lathe([(.06, 0), (.06, .22), (.19, .24), (.19, .30), (.001, .32)], 14), (4.86, .84, s * .82)), "iron", ink=.014)
    for k in range(9):
        z = (k - 4) / 4
        A(tube([(4.86, .60, z * .95), (5.55 - .42 * abs(z) ** 1.5, -.20, z * .80)], .035, 5), red, ink=.010)
    A(tube([(5.12, -.20, -.82), (5.55, -.22, 0), (5.12, -.20, .82)], .05, 6), red, ink=.012)
    kk = "plate_" + slug(number)
    S.mat(kk, "#ffffff", T.get(S.texdir, kk, T.sign, number, 256, 256, trim, "#ffe9a8", "#ffe9a8", .95, None, 0), 1.0, .4)
    A(X(lathe([(.27, 0), (.25, .03), (.001, .03)], 22), (4.70, y - .02, 0)), "gold", ink=.010)
    A(decal([(4.745, y - .19, .17), (4.745, y - .19, -.17), (4.745, y + .15, -.17), (4.745, y + .15, .17)]), kk, shadow=False)
    A(box(6.6, .34, .9, .02).move((1.2, .62, 0)), "iron", ink=.02)
    for s in (-1, 1):                                             # running boards, pipes, cylinders, wheels and rods
        A(box(5.9, .07, .62, .012).move((1.35, 1.28, s * .98)), paint, ink=.018)
        A(box(5.9, .06, .03, .008).move((1.35, 1.24, s * 1.30)), red)
        A(tube([(-1.5, y + .42, s * .86), (4.1, y + .42, s * .88)], .026, 6), "gold", ink=.006)
        A(X(lathe([(.001, 0), (.30, 0), (.32, .04), (.32, .80), (.30, .84), (.001, .84)], 18), (3.05, .72, s * 1.00)), paint, ink=.022)
        for x in (-1.0, .45, 1.9):
            A(spoked(.66, .12, 12).move((x, .66, s * .76)), red, ink=.016)
            A(lathe([(.66, -.02), (.72, 0), (.66, .02)], 28).move((x, .66, s * .68), (90, 0, 0)), "chrome")
            A(cyl(.09, .08, seg=12).move((x, .46, s * .92), (90 * s, 0, 0)), "gold", ink=.006)
        for x in (3.15, 4.1):
            A(spoked(.36, .10, 9).move((x, .36, s * .74)), red, ink=.012)
        A(box(2.95, .12, .05, .015).move((.45, .40, s * .90)), "chrome", ink=.010)
        A(box(1.9, .10, .05, .015).move((2.50, .52, s * .98), (0, 0, 9)), "chrome", ink=.010)
    cx = -2.45                                                    # cab
    A(box(.10, 1.5, 2.36, .02).move((cx + .86, 1.30, 0)), paint, ink=.02)
    A(box(1.7, .10, 2.2, .02).move((cx, 1.22, 0)), "wood_dark")
    for s in (-1, 1):
        z = s * 1.15
        A(box(1.8, .95, .07, .02).move((cx, 1.30, z)), paint, ink=.02)
        for x in (cx - .82, cx + .02, cx + .84):
            A(box(.12, 1.15, .07, .01).move((x, 2.22, z)), paint, ink=.010)
        A(box(1.5, .035, .10, .008).move((cx, 2.24, z)), "gold", ink=.006)
        S.line([[(cx - .74, 1.40, z + s * .04), (cx + .74, 1.40, z + s * .04), (cx + .74, 2.14, z + s * .04), (cx - .74, 2.14, z + s * .04), (cx - .74, 1.40, z + s * .04)]], .012, node=node, mat="gold")
    a = np.linspace(-.95, .95, 13)
    for q, m, w in ((0, red, .03), (-.06, "loco", 0)):
        A(sheet(np.array([[(x, 3.28 + q + .34 * math.cos(u * 1.5) - .3, u * 1.42) for u in a] for x in (cx - 1.15, cx + 1.12)])).outward((cx, 0 if q == 0 else 9, 0)), m, ink=w)
    if tender:
        t, g = -5.6, np.random.default_rng(4)
        A(box(3.7, .30, 2.1, .03).move((t, .72, 0)), "iron", ink=.02)
        A(box(3.6, 1.25, 2.3, .05).move((t, 1.02, 0)), paint, ink=.03)
        for s in (-1, 1):
            S.line([[(t + a_ * 1.62, 1.16 + b, s * 1.165) for a_, b in ((-1, 0), (1, 0), (1, .96), (-1, .96), (-1, 0))]], .014, node=node, mat="gold")
            for x in (-1.15, 0, 1.15):
                A(spoked(.40, .10, 9).move((t + x, .40, s * .76)), red, ink=.012)
        A(many(sphere(1, 6, 4).flat(), [((t + g.uniform(-1.5, 1.5), 2.2 + .34 * (1 - (j % 9) / 9), g.uniform(-.9, .9)), (g.uniform(0, 90), g.uniform(0, 360), 0), g.uniform(.14, .25)) for j in range(120)]), "coal", ink=.012)


def wagon(S, at=(0, 0, 0), yaw=0, kind="coach", color="#8e2f35", node=None, text=None, dx=0.0):
    """railway carriage, 9 m. kind: coach (windows), goods (boarded box with a sliding door), open (low sides).
    To pull it behind an engine pass node = the engine's node and dx = how far along the train (the first coach: -12.4)"""
    mats(S)
    if node:
        if node not in S.nodes:
            S.node(node, (at[0], at[1] + RAIL, at[2]), (0, yaw, 0))
        at, yaw = (dx, 0, 0), 0
    else:
        at = (at[0], at[1] + RAIL, at[2])
    paint = paintm(S, color)
    A = lambda m, mat, **k: S.add(m, mat, at, (0, yaw, 0), node=node, **k)
    ln = lambda p, w, mat="ink": S.line(p, w, at, (0, yaw, 0), node=node, mat=mat)
    A(box(8.8, .26, 2.2, .03).move((0, .72, 0)), "iron", ink=.022)
    for x in (-3.0, 3.0):
        A(box(2.1, .26, 1.5, .03).move((x, .46, 0)), "iron", ink=.016)
        for q in (-.65, .65):
            for s in (-1, 1):
                A(spoked(.40, .10, 9).move((x + q, .40, s * .76)), "loco", ink=.012)
                A(lathe([(.38, -.02), (.45, 0), (.38, .02)], 22).move((x + q, .40, s * .69), (90, 0, 0)), "chrome")
    for s in (-1, 1):
        A(box(.5, .12, .12, .02).move((s * 4.65, .78, 0)), "iron", ink=.012)
    if kind == "open":
        A(box(8.6, .9, 2.4, .03).move((0, .98, 0)), "wood_red", ink=.03)
        A(box(8.3, .04, 2.1, .01).move((0, 1.86, 0)), "coal", edge=0)
        for s in (-1, 1):
            for x in np.linspace(-4.1, 4.1, 8):
                A(box(.10, .92, .06, .01).move((x, .97, s * 1.22)), "iron", ink=.010)
        return
    if kind == "goods":
        k = "boards_" + color[1:]
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.planks, color, 1024, 8, 51, "#2a1a1c", False), 1.6, .8, bump=.5)
        b = box(8.6, 2.3, 2.4, .04).move((0, .98, 0))
        b.uv = b.uv[:, ::-1]
        A(b, k, ink=.03)
        for s in (-1, 1):
            A(box(2.0, 2.05, .07, .02).move((.2, 1.06, s * 1.23)), "wood_grey", ink=.018)
            A(box(5.2, .07, .07, .01).move((1.2, 3.12, s * 1.25)), "iron", ink=.010)
            for x in (-4.2, -.9, 1.3, 4.2):
                A(box(.10, 2.3, .05, .01).move((x, .98, s * 1.225)), "iron", ink=.008)
            ln([[(-.7, 1.1, s * 1.275), (1.1, 3.05, s * 1.275)], [(1.1, 1.1, s * 1.275), (-.7, 3.05, s * 1.275)]], .020)
    else:
        A(box(8.6, 1.10, 2.4, .04).move((0, .98, 0)), paint, ink=.03)
        A(box(8.6, .30, 2.4, .04).move((0, 2.98, 0)), paint, ink=.024)
        for s in (-1, 1):
            A(box(8.5, .04, .03, .006).move((0, 2.06, s * 1.21)), "gold", edge=0)
            A(box(8.5, .92, .02, .004).move((0, 2.07, s * 1.14)), "pane", edge=0)
            for x in np.linspace(-4.2, 4.2, 10):
                A(box(.20, .95, .07, .02).move((x, 2.06, s * 1.17)), paint, ink=.010)
            for k in range(9):
                A(box(.70, .035, .04, .006).move((-3.73 + k * .933, 2.72, s * 1.16)), "cream", edge=0)
                for q in (-.28, -.18):
                    A(tube([(-3.73 + k * .933 + q, 2.14, s * 1.155), (-3.73 + k * .933 + q + .20, 2.66, s * 1.155)], .010, 4), "white", shadow=False)
            ln([[(x - .34, 1.16, s * 1.212), (x + .34, 1.16, s * 1.212), (x + .34, 1.92, s * 1.212), (x - .34, 1.92, s * 1.212), (x - .34, 1.16, s * 1.212)] for x in np.linspace(-3.73, 3.73, 9)], .010, "gold")
    a = np.linspace(-1, 1, 15)
    arch = lambda x: [(x, 3.26 + .46 * (1 - abs(u) ** 2.6), u * 1.32) for u in a]
    A(sheet(np.array([arch(-4.45), arch(4.45)])).outward((0, 0, 0)), "steel_grey", ink=.03)
    for x in (-4.44, 4.44):
        A(Mesh([(x, 3.2, 0)] + arch(x), [[0, k + 1, k + 2] for k in range(14)]).outward((0, 3.3, 0)), paint)
    for x in (-2.6, 0, 2.6):
        A(lathe([(.13, 0), (.13, .20), (.20, .22), (.10, .32), (.001, .33)], 12).move((x, 3.68, 0)), "iron", ink=.012)
    if text:
        k = "coach_" + slug(text)
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text, 1024, 96, color, "#ffe9a8", None, 1.0, None, 0), 1.0, .4)
        for s in (-1, 1):
            A(decal([(-s * 1.5, 2.99, s * 1.212), (s * 1.5, 2.99, s * 1.212), (s * 1.5, 3.27, s * 1.212), (-s * 1.5, 3.27, s * 1.212)]), k, shadow=False)
