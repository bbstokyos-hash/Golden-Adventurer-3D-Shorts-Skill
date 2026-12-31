"""The one-rail railway: line on iron trestles, engine with two boilers, back-to-back coach, a flat wagon with a bay on each side, a piano.
Metres, y up. The line runs along x at z = 0; its rail top is y = RAIL.

Every vehicle root node sits ON the rail top (y = RAIL, z = 0), so rot x is the lean: +x lowers the +z side.
Everything inside a vehicle is measured from there: ground = -1.00, bay floor = FLOOR = -.55.

    import monorail as TR
    TR.mats(S); TR.line(S, -30, 30, detail=(-6, 6)); TR.engine(S, "en", 5.0); TR.flat(S, "wg", 0)
    TR.piano(S, "pn", TR.bay("N"), 90, parent="wg")
    TR.run("en", ...) # plan keys: vehicle, wheels and rods together (see its text)
"""
import math

import numpy as np

import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, trs, tube

RAIL, FLOOR = 1.00, -.55
R_EN, CRANK, ROD = .36, .12, 1.42                                 # driving wheel, crank throw, connecting rod length
R_WG = .20                                                        # small wheels of coach and flat
X_WHEELS = (1.00, -.15, -1.30)
BAY_Z = 1.10                                                      # middle of a side bay
SEATS = (-1.42, -.48, .48, 1.42)
DIM = dict(RAIL=RAIL, FLOOR=FLOOR, bay=(.57, 1.60), bay_z=BAY_Z, half_width=1.70, seats=SEATS, seat_y=-.10, seat_z=.92,
           engine=dict(front=2.46, back=-2.52, top=1.98, driver=(-1.72, FLOOR, 1.24), fireman=(-1.72, FLOOR, -1.24), chimney=((1.68, 1.98, .50), (1.68, 1.98, -.50)), wheel_r=R_EN),
           coach=dict(front=2.60, back=-2.60, top=1.95, wheel_r=R_WG), 
           flat=dict(front=1.85, back=-1.85, top=1.76, wheel_r=R_WG), piano=dict(w=1.04, h=1.25, d=.60))


def bay(side="N", x=0.0, dz=0.0):
    """floor point in the middle of a side bay, measured from the vehicle: N = near (+z), F = far (-z)"""
    return (x, FLOOR, (BAY_Z + dz) * (1 if side == "N" else -1))


def seat(side="N", k=0):
    """where a passenger with "sit": 1 has to be (measured from the coach), k = 0..3"""
    return (SEATS[k], -.235, .92 * (1 if side == "N" else -1))


def passenger(who, side="N", k=0, coach="co", **more):
    """cast entry of somebody sitting in the coach, legs down to the floor"""
    return dict(dict(who=who, at=list(seat(side, k)), ride=coach, sit=1, dangle=.30, no_shadow=True), **more)


# ---------------------------------------------------------------- materials
def mats(S):
    """safe to call more than once"""
    if "mr_iron" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "mr_" + name, fn, *a, **k)
    S.mat("mr_iron", "#ffffff", g("iron", T.blotch, "#5b5560", "#3b3842", "#82767a", 1024, 7, 21, 40, "#7a4a34"), 1.1, .62, .25, bump=.25)
    S.mat("mr_rust", "#ffffff", g("rust", T.blotch, "#8a5138", "#5b3529", "#b0714a", 1024, 9, 23, 80, "#5a2c22"), 1.0, .85, .1, bump=.4)
    S.mat("mr_sleeper", "#ffffff", g("sleeper", T.planks, "#8c755f", 1024, 3, 47, "#3a2c22", False), .9, .95, bump=.8)
    S.mat("mr_red", "#ffffff", g("red", T.blotch, "#b23a2c", "#8c2a24", "#cc5640", 1024, 6, 25, 14, "#7a2a22"), 1.3, .42, .05, bump=.12)
    S.mat("mr_deck", "#ffffff", g("deck", T.planks, "#c99254", 1024, 4, 27, "#5a3a20", True), .92, .80, bump=.6)
    S.mat("mr_board", "#ffffff", g("board", T.planks, "#b04532", 1024, 4, 29, "#5a1f1a", False), .80, .60, bump=.4)
    S.mat("mr_maroon", "#ffffff", g("maroon", T.planks, "#8e2f35", 1024, 4, 31, "#451419", False), .90, .45, bump=.25)
    S.mat("mr_cream", "#ffffff", g("cream", T.planks, "#efe2c2", 1024, 5, 33, "#b8a278", False), .90, .60, bump=.25)
    S.mat("mr_walnut", "#ffffff", g("walnut_b", T.planks, "#91542f", 1024, 2, 35, "#6b3a20", False), .90, .42, bump=.05)
    S.mat("mr_walnut_lt", "#ffffff", g("walnut_ltb", T.planks, "#b9743f", 1024, 2, 37, "#96582f", False), .80, .42, bump=.05)
    S.mat("mr_roof", "#ffffff", g("roof", T.blotch, "#cfc7b4", "#a59d8e", "#e8e0cc", 1024, 5, 39, 20, "#8d8474"), 2.0, .85, bump=.2)
    S.mat("mr_coal", "#2c2a33", rough=.35, metal=.1)
    for n, c, r, m in (("mr_steel", "#a5a6a8", .34, .55), ("mr_bright", "#bdbcb8", .28, .6), ("mr_rail", "#8d95a3", .38, .45), ("mr_black", "#34323c", .42, .25), ("mr_green", "#1d6242", .24, .08), ("mr_green_dk", "#14432f", .34, .08),
                       ("mr_scar", "#d2402d", .34, .05), ("mr_brass", "#e2ab45", .24, .75), ("mr_copper", "#cf7a48", .26, .75), ("mr_gold", "#f0c25c", .40, .30), ("mr_ivory", "#fbf3de", .30, 0),
                       ("mr_ebony", "#26222b", .28, 0), ("mr_leather", "#2f6b52", .55, 0), ("mr_silk", "#c04a3c", .75, 0), ("mr_wax", "#fff4d8", .55, 0), ("mr_paper", "#fff9ea", .9, 0),
                       ("mr_pit", "#1d1a22", .95, 0), ("mr_ok", "#4fa84e", .5, 0), ("mr_hide", "#7a4a2c", .7, 0)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("mr_glass", "#a9d3e2", rough=.06, metal=.1, alpha=.40)
    S.mat("mr_lens", "#ffdf9a", rough=.08, emit=.22)
    S.mat("mr_bull", "#fff6da", rough=.05, emit=.55)
    S.mat("mr_fire", "#ff8a2a", rough=.6, emit=1.6)
    S.mat("mr_straw", "#e5bd5a", rough=.95, leafy=True)
    S.mat("mr_straw_b", "#c99a3e", rough=.95, leafy=True)


# ---------------------------------------------------------------- small shapes
def bx(x0, x1, y0, y1, z0, z1, b=.008):
    """box by its limits"""
    x0, x1, y0, y1, z0, z1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), min(z0, z1), max(z0, z1)
    return box(x1 - x0, y1 - y0, z1 - z0, b).move(((x0 + x1) / 2, y0, (z0 + z1) / 2))


def both(m):
    """the same on the other side of the rail"""
    return m + m.move(scale=(1, 1, -1))


def ends(m):
    return m + m.move(scale=(-1, 1, 1))


def rod(a, b, r=.02, seg=8):
    return tube([a, b], r, seg)


def xl(p, seg=28):
    """lathe along +x: (radius, x)"""
    return lathe(p, seg).move(rot=(0, 0, -90))


def zl(p, seg=28):
    """lathe along +z: (radius, z)"""
    return lathe(p, seg).move(rot=(90, 0, 0))


def crv(P, n=6):
    """soft curve through points (Catmull-Rom)"""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for k in range(1, len(Q) - 2):
        for u in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = Q[k - 1:k + 3]
            out.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3))
    return np.array(out + [P[-1]])


def bar(path, w, t, side=(1, 0, 0)):
    """flat iron bar bent along a path: w = width along `side`, t = thickness in the bend; hard edges"""
    p = np.asarray(path, float)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s = np.asarray(side, float)
    n = np.cross(d, s)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    c = [p + s * (a * w / 2) + n * (b * t / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    m = None
    for k in range(4):
        q = sheet(np.array([c[k], c[(k + 1) % 4]]))
        f = np.cross(q.v[q.i[:, 1]] - q.v[q.i[:, 0]], q.v[q.i[:, 2]] - q.v[q.i[:, 0]])
        o = (c[k] + c[(k + 1) % 4]) / 2 - p
        if float(f[0] @ o[0]) < 0:
            q = Mesh(q.v, q.i[:, ::-1])
        m = q if m is None else m + q
    for e, sg in ((0, -1), (-1, 1)):
        V = np.array([k[e] for k in c])
        t_ = np.array([[0, 1, 2], [0, 2, 3]])
        if float(np.cross(V[1] - V[0], V[2] - V[0]) @ d[e]) * sg < 0:
            t_ = t_[:, ::-1]
        m = m + Mesh(V, t_)
    m.e = [k for k in c]
    return m


def _dome(r=.013, seg=6):
    return lathe([(r, 0), (r * .8, r * .45), (.0005, r * .7)], seg)


def rivets(P, face, r=.013):
    """rivet heads at points; face = 'x' '-x' 'y' 'z' '-z': where they stick out"""
    rot = {"x": (0, 0, -90), "-x": (0, 0, 90), "y": (0, 0, 0), "z": (90, 0, 0), "-z": (-90, 0, 0)}[face]
    return many(_dome(r), [(p, rot, 1.0) for p in P])


def bolts(P, face, r=.02):
    rot = {"x": (0, 0, -90), "-x": (0, 0, 90), "y": (0, 0, 0), "z": (90, 0, 0), "-z": (-90, 0, 0)}[face]
    return many(cyl(r, r * .8, seg=6), [(p, rot, 1.0) for p in P])


def round_rect(w, h, r, n=5, c=(0, 0)):
    o = []
    for a0, sx, sy in ((0, 1, 1), (90, -1, 1), (180, -1, -1), (270, 1, -1)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            o.append((c[0] + sx * (w / 2 - r) + math.cos(a) * r, c[1] + sy * (h / 2 - r) + math.sin(a) * r))
    return o


def _plate_tex(S, key, text, bg, fg, w=512, h=256):
    n = "mr_sign_" + key
    if n not in S.mats:
        S.mat(n, "#ffffff", T.get(S.texdir, "sign_" + n, T.sign, text, w, h, bg, fg, fg, .8, None, .1), 1.0, .4)
    return n


def cast_plate(S, node, key, text, at, w, h, side=1, bg="#7d2420", fg="#ffe0a0"):
    """a cast plate with a raised brass rim on a wall facing +z (side 1) or -z (-1)"""
    m = _plate_tex(S, key, text, bg, fg, 512, int(512 * h / w))
    x, y, z = at
    S.add(bx(x - w / 2 - .02, x + w / 2 + .02, y - h / 2 - .02, y + h / 2 + .02, z, z + side * .022, .008), "mr_brass", node=node)
    a, b = (x - w / 2, x + w / 2) if side > 0 else (x + w / 2, x - w / 2)
    zz = z + side * .030
    S.add(Mesh([[a, y - h / 2, zz], [b, y - h / 2, zz], [b, y + h / 2, zz], [a, y + h / 2, zz]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), m, node=node, shadow=False)


# ---------------------------------------------------------------- the line
LEG = [(.035, .895), (.15, .68), (.30, .42), (.425, .24), (.60, .105)]           # z, y of one leg of the A


def _trestle(full=True):
    """one A-shaped iron trestle at x = 0: list of (mesh, material)"""
    P = crv(LEG, 5 if full else 2)
    leg = lambda s: bar(np.c_[np.zeros(len(P)), P[:, 1], P[:, 0] * s], .075, .035)
    out = [(leg(1) + leg(-1), "mr_iron")]
    out.append((bx(-.012, .012, .385, .435, -.335, .335, .004), "mr_iron"))
    out.append((bx(-.12, .12, -.05, .10, -.78, .78, .015), "mr_sleeper"))
    if full:
        web = extrude([(-.055, .90), (.055, .90), (.175, .70), (.10, .665), (0, .72), (-.10, .665), (-.175, .70)], .022).move(rot=(0, 90, 0))
        out.append((web, "mr_iron"))
        out.append((both(bx(-.085, .085, .10, .122, .50, .70, .006)), "mr_iron"))
        out.append((both(bx(-.05, .05, .36, .44, .298, .322, .004)), "mr_iron"))
        out.append((bx(-.075, .075, .872, .897, -.085, .085, .005), "mr_iron"))
        B = [(x, .122, z * s) for x in (-.06, .06) for z in (.535, .665) for s in (-1, 1)]
        out.append((bolts(B, "y", .017), "mr_rust"))
        q = [(.012, y, z) for y, z in ((.86, .025), (.86, -.025), (.72, .125), (.72, -.125), (.41, .24), (.41, -.24))]
        out.append((rivets(q, "x", .014) + rivets([(-a, b, c) for a, b, c in q], "-x", .014), "mr_steel"))
    return out


def line(S, x0, x1, detail=None):
    """trestles every metre from x0 to x1, carrying rail (top at y = RAIL), two guide rails (y .40, z +/-.34).
    detail = (a, b): bolts, gussets and fish plates only there (default: all)"""
    mats(S)
    a, b = detail or (x0, x1)
    X = np.arange(math.ceil(x0 - 1e-6), math.floor(x1 + 1e-6) + 1).astype(float)
    r = np.random.default_rng(int(abs(x0 * 7 + x1 * 3)) + 5)
    for full in (True, False):
        q = X[(X >= a) & (X <= b)] if full else X[(X < a) | (X > b)]
        if not len(q):
            continue
        tone = np.clip(r.normal(1, .08, (len(q), 1)), .8, 1.2) * [1, 1, 1]
        for m, mat in _trestle(full):
            S.scatter(m, mat, np.c_[q, q * 0, q * 0], None, 1.0, tone if mat == "mr_sleeper" else None)
    L = x1 - x0
    mid = (x0 + x1) / 2
    sec = [(-.045, .900), (.045, .900), (.045, .915), (.014, .930), (.012, .955), (.040, .968), (.040, .990), (.028, 1.0), (-.028, 1.0), (-.040, .990), (-.040, .968), (-.012, .955), (-.014, .930), (-.045, .915)]
    S.add(extrude(sec, L).move((mid, 0, 0), (0, 90, 0)), "mr_iron")
    S.add(bx(x0, x1, .996, 1.004, -.024, .024, .001), "mr_rail")                # the polished running strip
    S.add(both(bx(x0, x1, .365, .435, .326, .352, .004)), "mr_iron")
    S.add(both(bx(x0, x1, .428, .441, .322, .360, .003)), "mr_rail")
    J = [x for x in np.arange(math.ceil(x0 / 5) * 5 + .5, x1, 5.0) if a <= x <= b]
    for x in J:
        S.add(both(bx(x - .22, x + .22, .922, .962, .014, .032, .004)), "mr_rust")
        S.add(both(bolts([(x + d, .942, .032) for d in (-.16, -.06, .06, .16)], "z", .014)), "mr_steel")
        S.add(both(bx(x - .12, x + .12, .375, .425, .352, .364, .003)), "mr_rust")
    if J:
        S.line([[(x, 1.0045, -.026), (x, 1.0045, .026)] for x in J], .006)


# ---------------------------------------------------------------- wheels
def _grooved(r, spokes=9, crank=None, paint="mr_scar"):
    """wheel with a groove that sits over the rail, axle along z, its middle at 0"""
    rim = [(r * .80, -.072), (r + .040, -.072), (r + .046, -.062), (r + .040, -.052), (r + .004, -.040), (r, -.030), (r, .030), (r + .004, .040), (r + .040, .052), (r + .046, .062), (r + .040, .072), (r * .80, .072), (r * .80, -.072)]
    out = [(zl(rim, 36), "mr_steel")]
    sp = box(r * .66, r * .11, .05, .006, False).move((r * .50, 0, 0))
    out.append((many(sp, [((0, 0, 0), (0, 0, k * 360 / spokes), 1.0) for k in range(spokes)]), paint))
    out.append((zl([(r * .82, -.066), (r * .74, -.060), (r * .74, .060), (r * .82, .066)], 32), paint))
    out.append((zl([(.001, -.085), (r * .20, -.085), (r * .24, -.06), (r * .24, .06), (r * .20, .085), (.001, .085)], 18), paint))
    if crank is not None:
        for s, a in ((1, 0.0), (-1, 90.0)):                       # near side pin at 0 degrees, far side a quarter turn on
            c = (math.cos(math.radians(a)) * crank, math.sin(math.radians(a)) * crank)
            arm = extrude(round_rect(crank + .15, .13, .06, 4, (crank / 2, 0)), .03).move((0, 0, s * .098), (0, 0, a))
            out.append((arm, "mr_steel"))
            out.append((zl([(.001, 0), (.034, 0), (.034, .13), (.001, .13)], 12).move((c[0], c[1], s * .10), (0 if s > 0 else 180, 0, 0)), "mr_bright"))
            t = np.radians(np.linspace(a + 135, a + 225, 11))
            out.append((extrude([(math.cos(q) * r * .78, math.sin(q) * r * .78) for q in t] + [(math.cos(q) * r * .46, math.sin(q) * r * .46) for q in t[::-1]], .03).move((0, 0, s * .045)), paint))
    return out


def _small_wheels(S, name, xs, r=R_WG):
    for k, x in enumerate(xs):
        n = S.node(f"{name}_w{k + 1}", (x, r, 0), parent=name)
        for m, mat in _grooved(r, 7):
            S.add(m, mat, node=n)
        S.add(both(bx(x - .075, x + .075, r - .07, r + .10, .088, .150, .012)), "mr_black", node=name)          # axle box, lid, spring
        S.add(both(bx(x - .045, x + .045, r - .035, r + .045, .150, .165, .006)), "mr_brass", node=name)
        for j in range(4):
            S.add(both(bx(x - .24 + .05 * j, x + .24 - .05 * j, r + .105 + .018 * j, r + .120 + .018 * j, .09, .145, .003)), "mr_iron", node=name)


def _buffer(S, name, x, y=.16):
    """central sprung buffer with a hook and a screw link, pointing away from the middle"""
    d = 1 if x > 0 else -1
    f = lambda m: m if d > 0 else m.move(scale=(-1, 1, 1))
    S.add(f(xl([(.001, 0), (.10, 0), (.10, .03), (.065, .05), (.060, .17), (.001, .17)], 18)).move((x, y, 0)), "mr_black", node=name)
    S.add(f(xl([(.001, .15), (.035, .15), (.035, .26), (.13, .275), (.145, .29), (.13, .31), (.001, .322)], 36)).move((x, y, 0)), "mr_iron", node=name)
    S.add(f(xl([(.108, .317), (.118, .324), (.128, .314)], 36) + xl([(.034, .318), (.030, .334), (.001, .340)], 18)).move((x, y, 0)), "mr_brass", node=name)
    S.add(f(tube(crv([(.02, -.02, .13), (.12, -.05, .13), (.17, -.12, .13), (.13, -.17, .13)], 5), .014, 6)).move((x, y, 0)), "mr_iron", node=name)


# ---------------------------------------------------------------- the engine
def engine(S, name="en", x=0, dirn=1):
    """dark green engine with a boiler on each side of the rail. Length 4.94 over buffers, nose to +x (dirn=1) or -x (-1).
    nodes: name (pos, rot x = lean) | name_w1..w3 wheels (rot z) | name_rodN/F coupling rods | name_mainN/F connecting rods | name_xhN/F crossheads | name_fireN/F fire doors (rot y) | name_reg regulator (rot x)"""
    mats(S)
    S.node(name, (x, RAIL, 0), (0, 0 if dirn > 0 else 180, 0))
    A = lambda m, mat, **k: S.add(m, mat, node=k.pop("node", name), **k)
    ln = lambda P, w=.007, mat="mr_scar": S.line(P, w, node=name, mat=mat)
    BZ, BY, BR = .50, .80, .335                                   # boilers: z, y, radius
    # spine between the boilers, horn plates, frame stretchers
    A(bx(-2.18, 2.06, .50, .74, -.10, .10, .015), "mr_green_dk")
    A(both(bx(-2.18, 2.06, .725, .75, .02, .14, .005)), "mr_black")
    for wx in X_WHEELS:
        A(both(extrude([(wx - .13, .54), (wx + .13, .54), (wx + .075, .28), (wx - .075, .28)], .018).move((0, 0, .100))), "mr_black")
    # wheels, rods
    for k, wx in enumerate(X_WHEELS):
        n = S.node(f"{name}_w{k + 1}", (wx, R_EN, 0), parent=name)
        for m, mat in _grooved(R_EN, 11, CRANK):
            A(m, mat, node=n)
    span = X_WHEELS[0] - X_WHEELS[2]
    for s, t, a in ((1, "N", 0.0), (-1, "F", 90.0)):
        c = (CRANK * math.cos(math.radians(a)), CRANK * math.sin(math.radians(a)))
        n = S.node(f"{name}_rod{t}", (X_WHEELS[1] + c[0], R_EN + c[1], s * .140), parent=name)
        o = -(X_WHEELS[1] - X_WHEELS[2]) + span / 2
        A(bx(-X_WHEELS[1] + X_WHEELS[2], X_WHEELS[0] - X_WHEELS[1], -.032, .032, -.014, .014, .006), "mr_bright", node=n)
        A(bx(-X_WHEELS[1] + X_WHEELS[2] + .12, -.12, -.012, .012, -.020, .020, .003), "mr_scar", node=n)
        A(bx(.12, X_WHEELS[0] - X_WHEELS[1] - .12, -.012, .012, -.020, .020, .003), "mr_scar", node=n)
        for wx in X_WHEELS:
            A(zl([(.001, -.022), (.060, -.022), (.066, -.016), (.066, .016), (.060, .022), (.001, .022)], 18).move((wx - X_WHEELS[1], 0, 0)), "mr_bright", node=n)
            A(cyl(.014, .03, seg=8).move((wx - X_WHEELS[1], .06, 0)), "mr_brass", node=n)
        ang = math.degrees(math.asin(-c[1] / ROD))
        n = S.node(f"{name}_main{t}", (X_WHEELS[1] + c[0], R_EN + c[1], s * .200), (0, 0, ang), parent=name)
        A(bx(0, ROD, -.026, .026, -.013, .013, .006), "mr_steel", node=n)
        for q in (0, ROD):
            A(zl([(.001, -.024), (.056, -.024), (.056, .024), (.001, .024)], 16).move((q, 0, 0)), "mr_brass", node=n)
        xh = X_WHEELS[1] + c[0] + math.sqrt(ROD ** 2 - c[1] ** 2)
        n = S.node(f"{name}_xh{t}", (xh, R_EN, s * .235), parent=name)
        A(bx(-.075, .075, -.055, .055, -.02, .02, .008), "mr_steel", node=n)
        A(rod((.05, 0, 0), (.52, 0, 0), .018, 8), "mr_bright", node=n)
    A(both(bx(1.02, 1.62, R_EN + .06, R_EN + .082, .205, .262, .004)), "mr_steel")
    A(both(bx(1.02, 1.62, R_EN - .082, R_EN - .06, .205, .262, .004)), "mr_steel")
    A(both(bx(1.00, 1.04, R_EN - .10, .56, .10, .27, .006)), "mr_black")
    A(both(xl([(.001, 0), (.125, 0), (.135, .02), (.135, .05), (.120, .06), (.120, .36), (.135, .37), (.135, .40), (.125, .42), (.001, .42)], 24).move((1.60, R_EN, .245))), "mr_green")
    A(both(xl([(.138, .025), (.138, .045)], 24).move((1.60, R_EN, .245)) + xl([(.138, .375), (.138, .395)], 24).move((1.60, R_EN, .245))), "mr_brass")
    A(both(many(_dome(.014), [((2.02, R_EN + math.cos(q) * .10, .245 + math.sin(q) * .10), (0, 0, -90), 1.0) for q in np.linspace(0, 2 * np.pi, 8, endpoint=False)])), "mr_brass")
    A(both(tube(crv([(1.80, R_EN + .11, .25), (1.80, .50, .30), (1.76, .56, .38)], 4), .045, 10)), "mr_copper")
    # boilers with brass bands, rivets, smokeboxes, doors
    B = lambda p, x0=0.0, seg=48: both(xl(p, seg).move((x0, BY, BZ)))
    A(B([(BR, -.72), (BR, 1.40)]), "mr_green_dk")
    for bxx in (-.62, -.10, .42, .94, 1.36):
        A(B([(BR, 0), (BR + .012, .006), (BR + .012, .040), (BR, .046)], bxx), "mr_brass")
        for d in (-.026, .060):
            A(B([(BR + .001, 0), (BR + .004, .002), (BR + .004, .010), (BR + .001, .012)], bxx + d), "mr_scar")
    A(B([(BR + .020, 0), (BR + .026, .01), (BR + .026, .50), (BR + .012, .52), (.001, .52)], 1.42), "mr_black")
    for xx in (1.45, 1.90):
        A(both(many(_dome(.013), [((xx, BY + math.cos(q) * (BR + .026), BZ + math.sin(q) * (BR + .026)), (math.degrees(q), 0, 0), 1.0) for q in np.linspace(0, 2 * np.pi, 26, endpoint=False)])), "mr_black")
    A(B([(.30, 0), (.305, .012), (.285, .030), (.20, .060), (.001, .078)], 1.94), "mr_black")
    A(B([(.300, .000), (.318, .004), (.318, .018), (.300, .022)], 1.94), "mr_brass")
    for dy in (-.12, .12):
        A(both(bx(1.965, 1.995, BY + dy - .018, BY + dy + .018, BZ - .10, BZ + .30, .005)), "mr_steel")
    A(both(bx(1.94, 2.00, BY - .17, BY + .17, BZ + .29, BZ + .325, .008)), "mr_steel")
    A(B([(.001, .0), (.03, .0), (.03, .05), (.001, .05)], 2.01, 12), "mr_brass")
    A(both(many(rod((0, 0, 0), (0, .115, 0), .011, 6), [((2.045, BY, BZ), (a, 0, 0), 1.0) for a in (20, 110, 200, 290)]) + tube([(2.045, BY + math.cos(q) * .115, BZ + math.sin(q) * .115) for q in np.linspace(0, 2 * np.pi, 21)], .011, 6, caps=False)), "mr_bright")
    # chimneys, domes, valves, whistle, handrails
    C = lambda p, xx, yy, seg=40: both(lathe(p, seg).move((xx, yy, BZ)))
    A(C([(.19, -.05), (.165, .03), (.118, .10), (.104, .16), (.110, .62), (.120, .66)], 1.68, BY + BR), "mr_black")
    A(C([(.118, .62), (.170, .72), (.186, .775), (.180, .80), (.158, .81), (.140, .79), (.120, .70), (.001, .68)], 1.68, BY + BR), "mr_copper")
    A(C([(.108, .15), (.122, .16), (.122, .19), (.108, .20)], 1.68, BY + BR), "mr_brass")
    A(C([(.19, -.06), (.165, .03), (.150, .06)] + [(.150 * math.cos(q), .20 + .16 * math.sin(q)) for q in np.linspace(0, math.pi / 2 - .01, 11)], .68, BY + BR), "mr_brass")
    A(C([(.15, -.05), (.125, .03), (.115, .05)] + [(.115 * math.cos(q), .155 + .065 * math.sin(q)) for q in np.linspace(0, math.pi / 2 - .01, 9)], .14, BY + BR), "mr_green")
    A(C([(.117, .12), (.124, .13), (.124, .15), (.117, .16)], .14, BY + BR), "mr_brass")
    A(both(bx(-.44, -.28, BY + BR - .03, BY + BR + .06, BZ - .08, BZ + .08, .01) + cyl(.026, .16, seg=10).move((-.39, BY + BR + .05, BZ)) + cyl(.026, .16, seg=10).move((-.33, BY + BR + .05, BZ))), "mr_brass")
    A(tube([(-.52, BY + BR + .10, .30), (-.52, BY + BR + .10, -.30)], .018, 8), "mr_copper")
    A(cyl(.032, .13, seg=10).move((-.52, BY + BR + .11, 0)) + sphere(.034, 8, 6).move((-.52, BY + BR + .25, 0)), "mr_brass")
    for s in (-1, 1):
        A(tube([(-.60, BY + .16, s * (BZ + BR + .035)), (1.88, BY + .16, s * (BZ + BR + .055))], .014, 7), "mr_bright")
        A(many(sphere(.024, 8, 5), [((q, BY + .16, s * (BZ + BR + .035 + .02 * (q + .6) / 2.5)), (0, 0, 0), 1.0) for q in (-.5, .3, 1.1, 1.8)]), "mr_brass")
        A(tube(crv([(.68, BY + .30, s * (BZ + .17)), (.95, BY + .27, s * (BZ + .22)), (1.40, BY + .26, s * (BZ + .27)), (1.60, BY + .14, s * (BZ + .345)), (1.66, BY + .02, s * (BZ + .385)), (1.66, BY - .06, s * (BZ + .35))], 5), .026, 8), "mr_copper")
        A(cyl(.060, .03, seg=16).move((0, -.015, 0)).move((1.66, BY - .05, s * (BZ + .352)), (80 * s, 0, 0)), "mr_brass")
    # cradles that hang boilers and water tanks on the spine
    for cx in (-.28, .52, 1.18):
        P = crv([(cx, .72, .10), (cx, .50, .20), (cx, .435, BZ), (cx, .50, BZ + .24), (cx, .30, BZ + .40), (cx, -.02, BZ + .47)], 5)
        A(both(bar(P, .055, .022)), "mr_black")
    # water tanks low on both sides
    tank = [(z + .85, y - .29) for z, y in round_rect(.56, .50, .07, 5)]
    A(both(extrude(tank, 1.72).move((.42, 0, 0), (0, 90, 0), (-1, 1, 1))), "mr_green")
    for s in (-1, 1):
        z = s * 1.135
        for i, (g_, mm) in enumerate(((.06, "mr_scar"), (.085, "mr_gold"))):
            q = round_rect(1.72 - 2 * g_, .50 - 2 * g_, .05, 4, (.42, -.29))
            ln([[(a, b, z) for a, b in q + q[:1]]], .007 if i == 0 else .005, mm)
        A(rivets([(a, y, s * 1.130) for a in np.arange(-.40, 1.26, .092) for y in (-.075, -.505)], "z" if s > 0 else "-z", .010), "mr_green")
        A(tube(crv([(.0, -.16, s * .60), (-.1, .10, s * .62), (-.05, .35, s * .60), (-.02, BY - .30, s * .60)], 4), .020, 7), "mr_copper")
        cast_plate(S, name, "no1b", "No 1", (.42, -.29, s * 1.128), .40, .20, s, "#2f4058", "#efe6d0")
        A(cyl(.075, .03, seg=16).move((.95, -.045, s * .86)) + cyl(.03, .05, seg=10).move((.95, -.02, s * .86)), "mr_brass")
        A(bx(-.50, 1.34, -.60, -.545, s * .62, s * 1.10, .01), "mr_black")
    # fireboxes with doors
    fb = [(BZ + z, .68 + y) for z, y in round_rect(.74, 1.12, .24, 6)]
    A(both(extrude([(a, max(b, .12)) for a, b in fb], .56).move((-.92, 0, 0), (0, 90, 0), (-1, 1, 1))), "mr_green")
    for s in (-1, 1):
        for xx in (-1.19, -.65):
            q = np.array([(xx, max(b, .12), s * a) for a, b in fb])
            q = q + (q - q.mean(0)) * [0, .012, .012]
            A(tube(np.vstack([q, q[:1]]), .012, 6, caps=False), "mr_brass")
        A(bx(-1.212, -1.195, .40, .70, s * (BZ - .15), s * (BZ + .15), .004), "mr_black")
        A(bx(-1.216, -1.200, .44, .66, s * (BZ - .11), s * (BZ + .11), .003), "mr_fire", shadow=False)
        t = "N" if s > 0 else "F"
        n = S.node(f"{name}_fire{t}", (-1.232, .55, s * (BZ - .14)), parent=name)
        A(bx(-.012, .012, -.13, .13, 0, s * .28, .006), "mr_iron", node=n)
        A(bx(-.020, -.010, -.10, -.07, 0, s * .26, .003) + bx(-.020, -.010, .07, .10, 0, s * .26, .003), "mr_steel", node=n)
        A(tube([(-.012, -.04, s * .23), (-.05, -.03, s * .23), (-.05, .03, s * .23), (-.012, .04, s * .23)], .010, 6), "mr_brass", node=n)
        for yy, zz, r_ in ((1.02, -.13, .085), (1.02, .13, .07)):
            A(xl([(.001, 0), (r_, 0), (r_ * 1.1, -.02), (r_ * .95, -.05), (r_ * .85, -.035), (.001, -.033)][::-1], 18).move((-1.20, yy, s * (BZ + zz))), "mr_brass")
            A(xl([(r_ * .84, -.037), (.001, -.037)], 16).move((-1.20, yy, s * (BZ + zz))), "mr_ivory")
            S.line([[(-1.243, yy, s * (BZ + zz)), (-1.243, yy + r_ * .5, s * (BZ + zz + r_ * .4))]], .010, node=name, mat="mr_scar")
        A(rod((-1.24, .78, s * (BZ + .20)), (-1.24, 1.0, s * (BZ + .20)), .014, 7), "mr_glass")
        A(bx(-1.26, -1.20, .76, .79, s * (BZ + .17), s * (BZ + .23), .004) + bx(-1.26, -1.20, .99, 1.02, s * (BZ + .17), s * (BZ + .23), .004), "mr_brass")
        A(tube([(-1.21, .84, s * (BZ - .2)), (-1.30, .84, s * (BZ - .2)), (-1.32, .84, s * (BZ + .02))], .013, 6), "mr_scar")
    for s in (-1, 1):
        zf = s * (BZ + .37)
        nz = "z" if s > 0 else "-z"
        for g_, w_, mm in ((0, .007, "mr_scar"), (.022, .005, "mr_gold")):
            q = round_rect(.40 - 2 * g_, .56 - 2 * g_, .05, 4, (-.92, .60))
            ln([[(a, b, zf + s * .003) for a, b in q + q[:1]]], w_, mm)
        A(rivets([(a, b, zf) for a in (-1.15, -.69) for b in np.arange(.24, 1.0, .085)], nz, .011), "mr_green")
        A(rivets([(a, b, zf) for a in np.linspace(-1.02, -.82, 3) for b in (.46, .60, .74)], nz, .014), "mr_brass")
        for e in (-1, 1):
            q = [(z_ + .85, y_ - .29) for z_, y_ in round_rect(.42, .36, .05, 5)]
            ln([[(.42 + e * .863, y_, s * z_) for z_, y_ in q + q[:1]]], .007, "mr_scar")
            q = [(z_ + .85, y_ - .29) for z_, y_ in round_rect(.37, .31, .04, 5)]
            ln([[(.42 + e * .863, y_, s * z_) for z_, y_ in q + q[:1]]], .005, "mr_gold")
    n = S.node(name + "_reg", (-1.27, .86, BZ), parent=name)
    A(rod((0, -.02, 0), (0, .19, .02), .014, 7) + sphere(.028, 8, 6).move((0, .20, .022)), "mr_scar", node=n)
    # cab: a bay each side, sheets, posts, windscreens, curved roof
    for s in (-1, 1):
        for k in range(5):
            z0 = .57 + k * .210
            A(bx(-2.24, -1.16, FLOOR - .05, FLOOR, s * z0, s * (z0 + .204), .006), "mr_deck")
        A(bx(-2.24, -1.12, FLOOR - .11, FLOOR - .055, s * .60, s * .68, .006) + bx(-2.24, -1.12, FLOOR - .11, FLOOR - .055, s * 1.52, s * 1.60, .006), "mr_black")
        A(bx(-2.26, -1.10, FLOOR - .07, FLOOR + .02, s * 1.62, s * 1.66, .006), "mr_scar")
        side = [(-1.10, FLOOR), (-1.10, .42), (-1.32, .42), (-1.42, .20), (-1.46, FLOOR)]
        A(extrude(side, .035).move((0, 0, s * 1.625)), "mr_green")
        back = [(-2.26, FLOOR), (-2.26, .42), (-2.12, .42), (-2.02, .20), (-1.98, FLOOR)]
        A(extrude(back, .035).move((0, 0, s * 1.625)), "mr_green")
        for q in (side, back):
            q = np.array(q[1:-1])
            c = q.mean(0)
            r_ = q + (c - q) * .22
            ln([[(a, b, s * 1.646) for a, b in r_]], .006, "mr_gold")
        A(bx(-1.12, -1.09, FLOOR, .42, s * .60, s * 1.62, .006), "mr_green")
        A(bx(-2.27, -2.24, FLOOR, .10, s * .57, s * 1.62, .006), "mr_green")
        for xx, top, w_, mm in ((-2.274, .04, .008, "mr_scar"), (-2.274, .012, .005, "mr_gold"), (-1.086, .36, .008, "mr_scar"), (-1.086, .332, .005, "mr_gold")):       # lining on the end sheets
            g_ = .06 if mm == "mr_scar" else .088
            q = round_rect(1.05 - 2 * g_, top - FLOOR - g_, .05, 4, (1.095, (top + FLOOR + g_) / 2))
            ln([[(xx, b, s * a) for a, b in q + q[:1]]], w_, mm)
        A(rivets([(-2.27, y, s * z) for z in np.arange(.60, 1.62, .10) for y in (-.515, .075)], "-x", .010), "mr_green")
        A(tube(crv([(-1.10, .44, s * 1.60), (-1.10, .47, s * 1.2), (-1.10, .44, s * .87)], 4), .018, 7), "mr_brass")
        A(tube([(-2.255, .12, s * 1.62), (-2.255, .12, s * .55)], .018, 7), "mr_brass")
        for px, y0 in ((-1.10, .42), (-2.25, .42)):
            A(rod((px, y0, s * 1.60), (px, 1.60, s * 1.60), .024, 9), "mr_green")
            A(many(lathe([(.026, -.02), (.040, 0), (.026, .02)], 10), [((px, yy, s * 1.60), (0, 0, 0), 1.0) for yy in (y0 + .04, 1.0, 1.52)]), "mr_brass")
        A(rod((-1.36, FLOOR, s * 1.655), (-1.36, .32, s * 1.655), .014, 7) + rod((-2.06, FLOOR, s * 1.655), (-2.06, .32, s * 1.655), .014, 7), "mr_bright")
        # windscreen: a frame round a pane
        f = lambda a, b, c, d: bx(-1.112, -1.088, a, b, s * c, s * d, .005)
        A(f(1.18, 1.26, .20, 1.60) + f(1.56, 1.64, .20, 1.60) + f(1.26, 1.56, .20, .30) + f(1.26, 1.56, .86, .94) + f(1.26, 1.56, 1.50, 1.60), "mr_green")
        A(bx(-1.104, -1.096, 1.255, 1.565, s * .30, s * .86, .001) + bx(-1.104, -1.096, 1.255, 1.565, s * .94, s * 1.50, .001), "mr_glass", shadow=False)
    for px in (-1.10, -2.25):
        A(rod((px, .74, .06), (px, 1.838, .06), .022, 8) + rod((px, .74, -.06), (px, 1.838, -.06), .022, 8), "mr_green")
    q = np.linspace(0, 1.56, 13)                                # front sheet between the windscreens and the curved roof
    A(both(extrude([(0, 1.62), (1.56, 1.62)] + [(a_, 1.605 + .24 * (1 - (a_ / 1.69) ** 2)) for a_ in q[::-1]], .020).move((-1.10, 0, 0), (0, 90, 0))), "mr_green")
    a = np.linspace(-1, 1, 25)
    roof = lambda y, w: np.array([[(xx, y + .24 * (1 - q * q), q * w) for q in a] for xx in (-2.38, -.98)])
    A(sheet(roof(1.625, 1.70)).outward((-1.7, -9, 0)), "mr_green")
    A(sheet(roof(1.590, 1.69)).outward((-1.7, 99, 0)), "mr_cream")
    for xx in (-2.38, -.98):
        A(bar([(xx, 1.608 + .24 * (1 - q * q), q * 1.70) for q in a], .03, .05), "mr_scar")
    A(both(bx(-2.39, -.97, 1.585, 1.632, 1.685, 1.715, .005)), "mr_scar")
    # coal bunker on the spine
    A(bx(-2.20, -1.36, .74, 1.02, -.40, .40, .02), "mr_green")
    A(bx(-2.22, -1.34, 1.01, 1.045, -.42, .42, .008), "mr_brass")
    r = np.random.default_rng(7)
    lump = sphere(1, 6, 4).flat()
    k = 90
    P = np.c_[r.uniform(-2.12, -1.44, k), r.uniform(1.0, 1.06, k), r.uniform(-.33, .33, k)]
    P[:, 1] += .16 * (1 - (np.abs(P[:, 2]) / .36) ** 2) * (1 - (np.abs(P[:, 0] + 1.78) / .42) ** 2)
    A(many(lump, [(p, tuple(r.uniform(0, 360, 3)), tuple(r.uniform(.045, .085, 3))) for p in P]), "mr_coal")
    # front beam, buffers, the big lamp
    A(bx(2.06, 2.12, .07, .30, -1.16, 1.16, .012), "mr_scar")
    A(bx(2.118, 2.128, .10, .27, -1.12, -.16, .004) + bx(2.118, 2.128, .10, .27, .16, 1.12, .004), "mr_black")
    A(rivets([(2.128, y, s * z) for s in (-1, 1) for z in np.arange(.20, 1.12, .11) for y in (.125, .245)], "x", .012), "mr_brass")
    A(both(bar([(2.07, .10, 1.06), (2.05, -.20, 1.08), (1.90, -.55, 1.08)], .05, .02, (0, 0, 1)) + bx(1.78, 2.08, -.58, -.555, .86, 1.20, .006)), "mr_black")
    A(both(bx(1.30, 2.08, .30, .345, .20, 1.14, .008)), "mr_green_dk")
    A(both(bx(1.30, 2.09, .285, .32, 1.135, 1.165, .004)), "mr_scar")
    _buffer(S, name, 2.12, .185)
    _buffer(S, name, -2.18, .185)
    A(bx(-2.22, -2.16, .07, .30, -.50, .50, .01), "mr_scar")
    A(rivets([(-2.22, y, s * z) for s in (-1, 1) for z in (.18, .29, .40) for y in (.115, .255)], "-x", .012), "mr_brass")
    A(bx(-2.24, -2.21, .40, .70, -.34, .34, .008), "mr_green")                                                                      # tool box on the back, tail lamp
    ln([[(-2.244, b, a_) for a_, b in round_rect(.58, .22, .03, 3, (0, .55)) + round_rect(.58, .22, .03, 3, (0, .55))[:1]]], .006, "mr_gold")
    A(bx(-2.30, -2.24, .50, .62, -.055, .055, .012), "mr_black")
    A(xl([(.050, 0), (.050, -.03), (.044, -.03), (.044, 0)], 18).move((-2.30, .56, 0)), "mr_brass")
    A(sphere(.042, 14, 8).move((-2.31, .56, 0), scale=(.5, 1, 1)), "mr_scar")
    ly = 1.30
    A(bx(1.70, 2.06, .74, .78, -.09, .09, .01) + rod((1.92, .76, 0), (1.92, 1.10, 0), .03, 8), "mr_black")
    A(tube(crv([(1.92, .95, 0), (2.05, 1.0, 0), (2.06, 1.08, 0)], 4), .016, 6), "mr_brass")
    L = lambda p, seg=44: xl(p, seg).move((1.90, ly, 0))
    A(L([(.001, -.20), (.10, -.20), (.19, -.12), (.205, -.02), (.205, .12)]), "mr_black")
    A(L([(.20, .06), (.238, .08), (.245, .12), (.232, .165), (.200, .172), (.186, .160), (.184, .134)]), "mr_brass")
    A(L([(.200, .120), (.150, .165), (.07, .190), (.001, .196)]), "mr_lens", shadow=False)
    A(L([(.108, .172), (.118, .186), (.108, .190)]), "mr_brass")
    A(L([(.088, .183), (.055, .206), (.001, .214)]), "mr_bull", shadow=False)
    A(lathe([(.07, .17), (.06, .25), (.085, .27), (.07, .30), (.001, .33)], 14).move((1.88, ly, 0)), "mr_brass")
    A(tube([(1.78, ly + .19, 0), (1.76, ly + .33, 0), (1.90, ly + .40, 0), (2.02, ly + .33, 0), (2.0, ly + .22, 0)], .012, 6), "mr_brass")
    return name


def run(name, keys, wheel_r=R_EN, dirn=1, lean=None, cue=None, rods=None, wheels=3, step=24):
    """plan keys for a vehicle that rolls: returns {node: [keys]} for a shot's "nodes".
    keys = [(seconds, x), (seconds, x, ease), ...]: where the vehicle stands at those times; between them it eases as named (linear, smooth, in, out).
    lean = [(seconds, degrees), ...] in WORLD terms (+ lowers the near, +z side) for either direction. cue = "L10": seconds count from that cue.
    Engine: run("en", ..., rods=True). Coach and flat: wheel_r=R_WG, wheels=2 (rods are left out by themselves)."""
    rods = (wheels == 3) if rods is None else rods
    at = lambda t: round(t, 4) if cue is None else f"{cue}{'+' if t >= 0 else ''}{t:.3f}"
    E = {"linear": lambda u: u, "smooth": lambda u: u * u * (3 - 2 * u), "in": lambda u: u ** 2.2, "out": lambda u: 1 - (1 - u) ** 2.2}
    K = [(k[0], k[1], k[2] if len(k) > 2 else "smooth") for k in keys]
    yaw = 0 if dirn > 0 else 180
    # one list of times for everything: fine enough that wheels, rods and body agree on every frame
    tt = [(K[0][0], K[0][1])]
    for (t0, x0, _), (t1, x1, e) in zip(K, K[1:]):
        turn = abs(x1 - x0) / wheel_r * 180 / math.pi
        n = 1 if x1 == x0 else max(2, int(math.ceil(min(turn * (1 if e == "linear" else 2) / step, (t1 - t0) * 45))) if rods else int(math.ceil((t1 - t0) * 12)))
        tt += [(t0 + (t1 - t0) * u, x0 + (x1 - x0) * E[e](u)) for u in np.linspace(0, 1, n + 1)[1:]]
    lv = lambda t: 0.0 if not lean else float(np.interp(t, [q[0] for q in lean], [q[1] for q in lean]))
    if lean:
        extra = [q[0] for q in lean] + list(np.arange(lean[0][0], lean[-1][0], .1))
        have = [q[0] for q in tt]
        xs = [q[1] for q in tt]
        tt = sorted({round(t, 4): x for t, x in tt + [(t, float(np.interp(t, have, xs))) for t in extra]}.items())
    out = {name: []}
    add = lambda n, k: out.setdefault(n, []).append(k)
    x0 = K[0][1]
    pt = None
    for t, x in tt:
        th = -(x - x0) / wheel_r * 180 / math.pi * dirn
        b = dict(at=at(t if pt is None else pt), ease="linear")
        if pt is not None:
            b["dur"] = round(t - pt, 4)
        add(name, dict(b, pos=[round(x, 4), RAIL, 0], rot=[round(lv(t) * dirn, 3), yaw, 0]))
        for k in range(wheels):
            add(f"{name}_w{k + 1}", dict(b, rot=[0, 0, round(th, 2)]))
        if rods:
            for s, q, a in ((1, "N", 0.0), (-1, "F", 90.0)):
                c, d = CRANK * math.cos(math.radians(th + a)), CRANK * math.sin(math.radians(th + a))
                add(f"{name}_rod{q}", dict(b, pos=[round(X_WHEELS[1] + c, 4), round(R_EN + d, 4), s * .140]))
                add(f"{name}_main{q}", dict(b, pos=[round(X_WHEELS[1] + c, 4), round(R_EN + d, 4), s * .200], rot=[0, 0, round(math.degrees(math.asin(-d / ROD)), 3)]))
                add(f"{name}_xh{q}", dict(b, pos=[round(X_WHEELS[1] + c + math.sqrt(ROD ** 2 - d * d), 4), R_EN, s * .235]))
        pt = t
    return out


def lean_keys(name, keys, dirn=1, x=0.0, cue=None, bob=True, settle=True):
    """plan keys for a standing wagon that leans: keys = [(seconds, degrees, how long it takes, ease)], + lowers the near side.
    The balance bobs on both ends stay plumb and swing a little afterwards. Returns {name: ..., name_bob: ..., name_bobB: ...}"""
    at = lambda t: round(t, 4) if cue is None else f"{cue}{'+' if t >= 0 else ''}{t:.3f}"
    yaw = 0 if dirn > 0 else 180
    out = {name: [dict(at=at(keys[0][0]), pos=[x, RAIL, 0], rot=[keys[0][1] * dirn, yaw, 0])]}
    B = [dict(at=at(keys[0][0]), rot=[-keys[0][1] * dirn, 0, 0])]
    was = keys[0][1]
    for k in keys[1:]:
        t, g, d, e = k[0], k[1], k[2] if len(k) > 2 else .8, k[3] if len(k) > 3 else "smooth"
        out[name].append(dict(at=at(t), dur=d, rot=[g * dirn, yaw, 0], ease=e))
        B.append(dict(at=at(t), dur=d, rot=[-g * dirn, 0, 0], ease=e))
        if settle and abs(g - was) > 1:                           # the hanging weight runs on and dies away
            o = (g - was) * .45
            for j, f in enumerate((1, -.6, .34, -.18, 0)):
                B.append(dict(at=at(t + d + j * .42), dur=.42, rot=[round((-g + o * -f) * dirn, 3), 0, 0], ease="smooth"))
        was = g
    if bob:
        out[name + "_bob"], out[name + "_bobB"] = B, [dict(q) for q in B]
    return out


# ---------------------------------------------------------------- the coach
def coach(S, name, x):
    """open double-sided coach: benches back to back, four seats a side, curved roof, steps over both ends. Length 5.16 over buffers.
    nodes: name (pos, rot x = lean) | name_w1, name_w2 | name_lampA, name_lampB hanging lamps (rot x or z: swing)"""
    mats(S)
    S.node(name, (x, RAIL, 0))
    A = lambda m, mat, **k: S.add(m, mat, node=k.pop("node", name), **k)
    ln = lambda P, w=.006, mat="mr_gold": S.line(P, w, node=name, mat=mat)
    H = 1.93
    _small_wheels(S, name, (1.30, -1.30))
    A(both(bx(-2.42, 2.42, .10, .22, .165, .215, .008)), "mr_black")
    for s in (-1, 1):
        for k in range(5):
            z0 = .57 + k * .205
            A(bx(-H, H, FLOOR - .05, FLOOR, s * z0, s * (z0 + .200), .006), "mr_deck")
        A(bx(-H, H, FLOOR - .12, FLOOR - .055, s * .60, s * .67, .006) + bx(-H, H, FLOOR - .12, FLOOR - .055, s * 1.50, s * 1.57, .006), "mr_black")
        A(bx(-H, H, FLOOR - .09, FLOOR + .015, s * 1.60, s * 1.645, .008), "mr_maroon")
        ln([[(-H + .05, FLOOR - .037, s * 1.648), (H - .05, FLOOR - .037, s * 1.648)]])
        for xx in (-1.85, -.62, .62, 1.85):                       # hangers from the spine down to the floor
            A(bar([(xx, .16, s * .20), (xx, -.02, s * .36), (xx, -.58, s * .54)], .06, .025), "mr_black")
        # bench: skirt, slatted seat, buttoned back
        A(bx(-H + .04, H - .04, FLOOR, -.15, s * .66, s * .69, .005), "mr_maroon")
        for k in range(4):
            z0 = .56 + k * .086
            A(bx(-H + .03, H - .03, -.135, -.10, s * z0, s * (z0 + .076), .008), "mr_walnut_lt")
        A(many(bx(-.03, .03, FLOOR, -.13, s * .83, s * .88, .006), [((q, 0, 0), (0, 0, 0), 1.0) for q in (-1.86, -.95, 0, .95, 1.86)]), "mr_black")
        A(bx(-H + .03, H - .03, -.06, .60, s * .44, s * .52, .02), "mr_walnut")
        for k in SEATS:
            A(bx(k - .43, k + .43, -.03, .53, s * .51, s * .565, .028), "mr_leather")
            A(rivets([(k + a, b, s * .566) for a in (-.28, 0, .28) for b in (.10, .36)], "z" if s > 0 else "-z", .020), "mr_gold")
        A(bx(-H + .02, H - .02, .60, .64, s * .42, s * .56, .012), "mr_brass")
        for q in (-1.90, 0, 1.90):
            A(tube(crv([(q, -.10, s * .87), (q, .10, s * .89), (q, .14, s * .82), (q, .14, s * .52)], 4), .018, 7), "mr_brass")
        # low end sheets, posts, brackets
        for e in (-1, 1):
            A(bx(e * (H - .035), e * H, FLOOR, .02, s * .57, s * 1.60, .006), "mr_maroon")
            q = round_rect(.86, .40, .04, 3, (1.085, -.26))
            ln([[(e * (H + .004), b, s * a) for a, b in q + q[:1]]])
            A(bx(e * (H - .045), e * (H + .010), .02, .05, s * .57, s * 1.61, .006), "mr_brass")
        for q in (-H + .03, H - .03):                                 # no post in the middle: it would stand in front of a face
            A(rod((q, FLOOR, s * 1.575), (q, 1.60, s * 1.575), .026, 10), "mr_maroon")
            A(many(lathe([(.028, -.025), (.044, 0), (.028, .025)], 12), [((q, yy, s * 1.575), (0, 0, 0), 1.0) for yy in (FLOOR + .05, .35, 1.28)]), "mr_brass")
            for d in (-1, 1):
                if abs(q + d * .1) < H:
                    A(tube(crv([(q, 1.28, s * 1.575), (q + d * .08, 1.42, s * 1.575), (q + d * .30, 1.55, s * 1.575)], 5), .013, 6), "mr_cream")
        A(bx(-H - .05, H + .05, 1.555, 1.668, s * 1.55, s * 1.60, .008), "mr_cream")
        w = np.arange(-H - .1, H + .1, .115)                      # scalloped edge under the roof
        A(many(extrude([(-.055, .06), (-.055, 0), (-.035, -.035), (0, -.05), (.035, -.035), (.055, 0), (.055, .06)], .014), [((q + .057, 1.545, s * 1.690), (0, 0, 0), 1.0) for q in w[:-1]]), "mr_cream")
        # little steps over the end
        for e in (-1, 1):
            for y1, z0, z1 in ((.36, 0, .34), (.06, .34, .60), (-.24, .60, .86)):
                A(bx(e * 1.99, e * 2.40, y1 - .035, y1, s * z0, s * z1, .006), "mr_deck")
                A(bx(e * 2.385, e * 2.41, y1 - .05, y1 + .004, s * z0, s * z1, .004), "mr_brass")
            for xx in (2.00, 2.39):
                A(bar([(e * xx, .30, s * .20), (e * xx, .02, s * .50), (e * xx, -.30, s * .80), (e * xx, -.58, s * 1.02)], .025, .07), "mr_black")
            A(tube(crv([(e * 2.02, .36, s * .31), (e * 2.02, .82, s * .31), (e * 2.08, .92, s * .31), (e * 2.32, .92, s * .31), (e * 2.38, .82, s * .31), (e * 2.38, .36, s * .31)], 5), .016, 7), "mr_brass")
            A(bx(e * 1.93, e * 2.42, FLOOR - .05, FLOOR, s * .57, s * 1.12, .006), "mr_deck")
    # centre wall with panes, luggage rail
    A(bx(-H + .02, H - .02, .62, .80, -.05, .05, .006) + bx(-H + .02, H - .02, 1.50, 1.62, -.05, .05, .006), "mr_cream")
    A(bx(-H + .02, H - .02, 1.61, 1.888, -.035, .035, .004), "mr_cream")
    A(bx(-H + .03, H - .03, .585, .625, -.43, .43, .006), "mr_walnut_lt")                     # shelf that joins the two bench backs and carries the wall
    for e in (-1, 1):                                            # end boards under it, open below for the wheels
        A(bx(e * (H - .055), e * (H - .025), .43, .59, -.44, .44, .006), "mr_maroon")
        ln([[(e * (H - .021), b_, a_) for a_, b_ in round_rect(.78, .10, .03, 3, (0, .51)) + round_rect(.78, .10, .03, 3, (0, .51))[:1]]])
    for q in np.linspace(-H + .05, H - .05, 6):
        A(bx(q - .04, q + .04, .80, 1.50, -.045, .045, .006), "mr_cream")
    A(bx(-H + .06, H - .06, .79, 1.51, -.008, .008, .001), "mr_glass", shadow=False)
    A(both(tube([(-H + .05, 1.34, .24), (H - .05, 1.34, .24)], .014, 6)) + both(many(rod((0, 1.30, .05), (0, 1.34, .24), .010, 5), [((q, 0, 0), (0, 0, 0), 1.0) for q in np.linspace(-1.8, 1.8, 9)])), "mr_brass")
    a = np.linspace(-1, 1, 25)
    f = lambda q: (1 - q * q) ** .8
    roof = lambda y, w: np.array([[(xx, y + .28 * f(q), q * w) for q in a] for xx in np.linspace(-2.12, 2.12, 2)])
    A(sheet(roof(1.640, 1.71)).outward((0, -9, 0)), "mr_roof")
    A(sheet(roof(1.600, 1.70)).outward((0, 99, 0)), "mr_cream")
    for xx in (-2.12, 2.12):
        A(bar([(xx, 1.622 + .28 * f(q), q * 1.71) for q in a], .035, .055), "mr_maroon")
    A(both(bx(-2.135, 2.135, 1.60, 1.645, 1.698, 1.722, .005)), "mr_maroon")
    for q in (-1.4, -.7, 0, .7, 1.4):
        S.line([[(q, 1.646 + .28 * f(b), b * 1.71) for b in a]], .010, node=name, mat="mr_iron")
    for e, t in ((1, "A"), (-1, "B")):
        n = S.node(f"{name}_lamp{t}", (e * 2.04, 1.86, 0), parent=name)
        A(rod((0, 0, 0), (0, -.14, 0), .010, 6) + lathe([(.02, -.14), (.07, -.19), (.085, -.21), (.02, -.21)], 14) + cyl(.06, .02, seg=12).move((0, -.40, 0)), "mr_brass", node=n)
        A(lathe([(.045, -.38), (.068, -.33), (.060, -.26), (.04, -.21)], 14), "mr_lens", node=n, shadow=False)
        _buffer(S, name, e * 2.26, .16)
        A(bx(e * 2.20, e * 2.27, .06, .27, -.42, .42, .01), "mr_maroon")
    for s in (-1, 1):
        cast_plate(S, name, "third", "THIRD", (.475, FLOOR + .20, s * .69), .34, .12, s)
    return name


# ---------------------------------------------------------------- the hero wagon
ARCH_W, ARCH_Y, ARCH_H = 1.625, .92, .84                          # middle line of the hoop: half width, where it begins to bend, rise


def _hoop(x, o=0.0, n=30):
    """the hoop as a path in the y-z plane; o = outwards"""
    a = np.linspace(0, np.pi, n)
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / 2.25)
    P = [(x, ARCH_Y + (ARCH_H + o) * f(math.sin(q)), (ARCH_W + o) * f(math.cos(q))) for q in a]
    up = [(x, y, ARCH_W + o) for y in np.linspace(FLOOR - .08, ARCH_Y - .06, 7)]
    return np.array(up + P + [(x, y, -z) for x, y, z in up[::-1]])


def flat(S, name="wg", x=0, hay=True):
    """the hero wagon, 3.0 long: an open planked bay each side, hung from two iron hoops over the rail.
    nodes: name (pos, rot x = lean) | name_gateN, name_gateF (rot x: N +0..+86, F -0..-86 = folded down outwards as a bridge)
           name_bob (+x end), name_bobB (-x end): hanging brass weight, rot x = minus the lean keeps it plumb (lean_keys does it) | name_w1, name_w2"""
    mats(S)
    S.node(name, (x, RAIL, 0))
    A = lambda m, mat, **k: S.add(m, mat, node=k.pop("node", name), **k)
    E = 1.47
    _small_wheels(S, name, (.92, -.92))
    A(both(bx(-1.50, 1.50, .09, .23, .165, .215, .008)), "mr_black")                                                         # saddle girders
    A(both(bx(-1.50, 1.50, .225, .245, .145, .245, .005)), "mr_red")
    A(both(rivets([(q, .16, .215) for q in np.arange(-1.40, 1.41, .14)], "z", .012)), "mr_steel")
    for e in (-1, 1):
        A(bx(e * 1.46, e * 1.52, .06, .27, -.30, .30, .01), "mr_red")
        _buffer(S, name, e * 1.51, .165)
        # the hoop: web and two flanges
        A(bar(_hoop(e * E), .022, .085), "mr_red")
        A(bar(_hoop(e * E, .044), .085, .016) + bar(_hoop(e * E, -.044), .085, .016), "mr_red")
        h = _hoop(e * E)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]
        q = np.arange(.10, L[-1], .19)
        P = np.stack([np.interp(q, L, h[:, k]) for k in range(3)], 1)
        A(rivets(P + [.011, 0, 0], "x", .015) + rivets(P - [.011, 0, 0], "-x", .015), "mr_gold")
        # twin king post with ties, foot on the girders
        A(both(bx(e * (E - .025), e * (E + .025), .20, ARCH_Y + ARCH_H - .05, .150, .185, .006)), "mr_red")
        for y in (1.40,):                                         # carries the pivot of the balance weight
            A(bx(e * (E - .012), e * (E + .012), y - .025, y + .025, -.17, .17, .005), "mr_red")
        A(both(bar(crv([(e * E, 1.20, .18), (e * E, 1.42, .32), (e * E, 1.58, .60), (e * E, 1.655, .87)], 5), .045, .024)), "mr_red")
        # curved hangers from the girder to the inner edge of the floor and the cross bearer under both floors
        A(both(bar(crv([(e * E, .20, .20), (e * E, .02, .36), (e * E, -.30, .49), (e * E, -.60, .545)], 5), .07, .03)), "mr_red")
        A(both(bx(e * (E - .035), e * (E + .035), FLOOR - .115, FLOOR - .055, .537, 1.66, .008)), "mr_black")
        A(both(bx(e * (E - .05), e * (E + .05), FLOOR - .10, FLOOR + .16, 1.575, 1.675, .008)), "mr_red")
        A(both(bolts([(e * (E + .05), FLOOR + y, z) for y in (-.05, .10) for z in (1.60, 1.65)], "x" if e > 0 else "-x", .012)), "mr_gold")
        # toe board and a loose safety chain on each end
        A(both(bx(e * (E - .02), e * (E + .015), FLOOR + .005, FLOOR + .15, .60, 1.57, .006)), "mr_board")
        A(both(bx(e * (E - .024), e * (E + .019), FLOOR + .148, FLOOR + .166, .60, 1.57, .004)), "mr_iron")
    A(tube([(-E, ARCH_Y + ARCH_H + .01, 0), (E, ARCH_Y + ARCH_H + .01, 0)], .030, 9), "mr_red")
    A(both(tube([(-E, 1.42, 1.30), (E, 1.42, 1.30)], .017, 7)), "mr_red")
    A(ends(sphere(.055, 12, 8).move((E + .03, ARCH_Y + ARCH_H + .09, 0)) + cyl(.028, .06, seg=10).move((E + .03, ARCH_Y + ARCH_H + .01, 0))), "mr_brass")
    for xx in (-.50, .50):
        A(both(bar(crv([(xx, .16, .21), (xx, .0, .36), (xx, -.30, .49), (xx, -.60, .545)], 4), .055, .025)), "mr_black")
        A(both(bx(xx - .03, xx + .03, FLOOR - .11, FLOOR - .055, .53, 1.62, .006)), "mr_black")
    for s in (-1, 1):
        nz = "z" if s > 0 else "-z"
        for k in range(5):                                        # floor boards with gaps, nail heads
            z0 = .565 + k * .203
            A(bx(-1.44, 1.44, FLOOR - .05, FLOOR, s * z0, s * (z0 + .196), .007), "mr_deck", at=(0, 0, 0))
        A(rivets([(q, FLOOR, s * (.60 + .203 * k + d)) for q in (-1.38, -.5, .5, 1.38) for k in range(5) for d in (0, .12)], "y", .009), "mr_iron")
        A(bx(-1.46, 1.46, FLOOR - .10, FLOOR + .012, s * 1.590, s * 1.625, .006), "mr_red")
        for k, y0 in enumerate((-.42, -.20, .02)):                # slatted inner wall
            z0 = (.545, .50, .44)[k]
            A(bx(-1.43, 1.43, y0, y0 + .15, s * z0, s * (z0 + .03), .008), "mr_board")
        A(rivets([(q, y0 + .075, s * (z0 + .03)) for q in (-1.38, -.5, .5, 1.38) for y0, z0 in ((-.42, .545), (-.20, .50), (.02, .44))], nz, .013), "mr_steel")
        # outer gate on a hinge at the floor
        n = S.node(name + ("_gateN" if s > 0 else "_gateF"), (0, FLOOR + .02, s * 1.650), parent=name)
        for y0 in (.02, .23, .44):
            A(bx(-1.38, 1.38, y0, y0 + .125, -.018, .018, .008), "mr_board", node=n)
        for q in (-1.34, -.46, .46, 1.34):
            A(bx(q - .035, q + .035, 0, .60, s * .018, s * .034, .005), "mr_iron", node=n)
            A(rivets([(q, y0 + .062, s * .034) for y0 in (.02, .23, .44)], nz, .013), "mr_gold", node=n)
            A(rod((q - .05, 0, 0), (q + .05, 0, 0), .022, 8), "mr_iron", node=n)
        A(bx(-1.39, 1.39, .565, .60, -.026, .026, .008), "mr_iron", node=n)
        A(many(lathe([(.018, 0), (.028, .01), (.018, .05), (.03, .07), (.001, .085)], 10), [((q, .60, 0), (0, 0, 0), 1.0) for q in (-1.34, 1.34)]), "mr_brass", node=n)
    # balance weight on both ends: a rod hanging in front of a brass scale, green in the middle
    for e, t in ((1, "bob"), (-1, "bobB")):
        px, py, R = e * 1.545, 1.40, .92
        A(rod((e * E, py, 0), (px + e * .05, py, 0), .022, 8), "mr_brass")
        arc = lambda a0, a1, r0, r1, x0, n=12: extrude([(math.sin(q) * r0, -math.cos(q) * r0) for q in np.radians(np.linspace(a0, a1, n))] + [(math.sin(q) * r1, -math.cos(q) * r1) for q in np.radians(np.linspace(a1, a0, n))], .012).move((x0, py, 0), (0, 90, 0))
        A(arc(-13, 13, R - .02, R + .15, e * 1.500), "mr_ivory")
        A(arc(-13.8, 13.8, R + .15, R + .175, e * 1.502) + arc(-13.8, 13.8, R - .045, R - .02, e * 1.502), "mr_brass")
        A(arc(-2.2, 2.2, R + .03, R + .14, e * 1.508, 5), "mr_ok")
        A(arc(5.5, 12.5, R + .06, R + .14, e * 1.508, 6) + arc(-12.5, -5.5, R + .06, R + .14, e * 1.508, 6), "mr_scar")
        A(both(bx(e * 1.485, e * 1.50, py - R - .10, py - R - .04, .12, .20, .004)), "mr_brass")
        n = S.node(f"{name}_{t}", (px, py, 0), parent=name)
        A(rod((0, 0, 0), (0, -R + .10, 0), .011, 7), "mr_steel", node=n)
        A(xl([(.001, -.02), (.034, -.02), (.034, .02), (.001, .02)], 14), "mr_brass", node=n)
        A(lathe([(.001, -.17), (.012, -.13), (.058, -.045), (.066, .0), (.055, .035), (.022, .055), (.018, .09), (.001, .092)], 20).move((0, -R, 0)), "mr_brass", node=n)
        A(lathe([(.0665, -.012), (.069, 0), (.0665, .012)], 20).move((0, -R, 0)), "mr_scar", node=n)
    if hay:
        straw(S, name, seed=11)
    return name


def straw(S, name, seed=11, n=1150, x=(-1.40, 1.40), z=(.60, 1.56), y=FLOOR):
    """loose hay on both bay floors"""
    r = np.random.default_rng(seed)
    b = Mesh(np.array([[-.5, 0, -.5], [.5, 0, -.5], [.5, 0, .5], [-.5, 0, .5]]), [[0, 2, 1], [0, 3, 2]], n=np.tile([0, 1., 0], (4, 1)))
    for s in (-1, 1):
        c = np.c_[r.uniform(*x, 16), r.uniform(*z, 16)]
        k = r.integers(0, 16, n)
        px = np.clip(c[k, 0] + r.normal(0, .16, n), *x)
        pz = np.clip(c[k, 1] + r.normal(0, .11, n), *z)
        d = np.hypot(px - c[k, 0], pz - c[k, 1])
        py = y + .008 + r.uniform(0, 1, n) * .10 * np.exp(-(d / .14) ** 2)
        for j, m in enumerate(("mr_straw", "mr_straw_b")):
            q = slice(j, None, 2)
            m_ = len(px[q])
            S.scatter(b, m, np.c_[px[q], py[q], s * pz[q]], np.c_[r.normal(0, 13, m_), r.uniform(0, 360, m_), r.normal(0, 13, m_)], np.c_[r.uniform(.09, .20, m_), np.ones(m_), r.uniform(.006, .011, m_)], np.clip(r.normal(1, .14, (m_, 1)), .7, 1.3) * [1, 1, 1], node=name)


# ---------------------------------------------------------------- the piano
def piano(S, name="pn", at=(0, 0, 0), yaw=0, parent=None, w=1.04):
    """upright piano of the 1880s in walnut; `at` = the floor under its middle, keys towards +z at yaw 0.
    nodes: name (pos, rot) | name_lid top lid (rot x: 0..-100 opens backwards) | name_keys (rot x: 1..2 = a jolt runs through the keys)"""
    mats(S)                                                       # w: 1.04 goes into a bay turned to the end of the wagon (yaw 90, the end-on picture); 1.35 only fits along it (yaw 0)
    S.node(name, at, (0, yaw, 0), parent=parent)
    A = lambda m, mat, **k: S.add(m, mat, node=k.pop("node", name), **k)
    ln = lambda P, q=.004, mat="mr_gold": S.line(P, q, node=name, mat=mat)
    W, W2, L2 = "mr_walnut", "mr_walnut_lt", w / 2
    lr = lambda m: m + m.move(scale=(-1, 1, 1))
    # plinth, castors, ends, back
    A(lr(many(cyl(.028, .022, seg=12).move((0, 0, 0), (90, 0, 0)).move((0, .028, -.011)), [((L2 - .09, 0, z), (0, 0, 0), 1.0) for z in (-.24, .20)])), "mr_brass")
    A(lr(bx(L2 - .115, L2 - .065, .045, .075, -.265, -.215, .004) + bx(L2 - .115, L2 - .065, .045, .075, .175, .225, .004)), "mr_brass")
    A(lr(bx(L2 - .07, L2, .07, 1.17, -.30, .02, .012)), W)
    A(lr(extrude([(-.30, .07), (.27, .07), (.27, .13), (.05, .15), (.02, .24), (-.30, .24)], .078).move((L2 - .036, 0, 0), (0, -90, 0))), W)
    A(bx(-L2 + .05, L2 - .05, .08, 1.16, -.285, -.24, .004), "mr_hide")
    A(many(bx(-.035, .035, .10, 1.14, -.30, -.28, .006), [((q, 0, 0), (0, 0, 0), 1.0) for q in np.linspace(-L2 + .16, L2 - .16, 4)]), W2)
    # lower front: plinth, panel with a moulding, two pedals
    A(bx(-L2 + .06, L2 - .06, .075, .20, -.06, .005, .010), W)
    A(bx(-L2 + .06, L2 - .06, .20, .66, -.06, -.02, .006), W)
    A(bx(-L2 + .15, L2 - .15, .255, .605, -.022, -.004, .010), W2)
    q = round_rect(w - .40, .27, .05, 4, (0, .43))
    ln([[(a, b, .0) for a, b in q + q[:1]]], .006)
    for s in (-1, 1):
        A(tube(crv([(s * .075, .125, -.01), (s * .075, .115, .07), (s * .075, .085, .13)], 4), .012, 7) + sphere(.034, 12, 7, .36).move((s * .075, .080, .15), scale=(.85, 1, 1.35)), "mr_brass")
    # key bed on two carved brackets
    A(bx(-L2, L2, .655, .725, -.06, .295, .012), W)
    A(bx(-L2 + .02, L2 - .02, .640, .658, -.02, .270, .005), W2)
    A(lr(extrude([(-.02, .66), (.27, .66), (.275, .60), (.22, .55), (.14, .50), (.10, .40), (.115, .30), (.17, .20), (.20, .13), (.08, .13), (.04, .24), (.03, .36), (-.02, .42)], .075).move((L2 - .05, 0, 0), (0, -90, 0))), W)
    A(lr(sphere(.05, 14, 8).move((L2 - .05, .585, .225), scale=(.95, 1, 1)) + many(lathe([(.030, -.012), (.042, 0), (.030, .012)], 12), [((L2 - .05, y, z), (0, 0, 0), 1.0) for y, z in ((.30, .14), (.44, .10))])), W2)
    A(lr(extrude([(-.06, .72), (.29, .72), (.295, .775), (.25, .815), (.10, .83), (-.06, .84)], .072).move((L2 - .036, 0, 0), (0, -90, 0))), W)
    A(bx(-L2 + .07, L2 - .07, .722, .752, .245, .285, .006), W)                                                                 # slip in front of the keys
    k = S.node(name + "_keys", (0, .748, .02), parent=name)
    kw = w - .17
    N = int(round(kw / .0325))
    u = kw / N
    A(bx(-kw / 2, kw / 2, -.012, .006, .0, .215, .002), "mr_pit", node=k)
    A(many(box(u - .0035, .024, .212, .004), [((-kw / 2 + (j + .5) * u, .006, .108), (0, 0, 0), 1.0) for j in range(N)]), "mr_ivory", node=k)
    A(many(box(u * .58, .026, .128, .005), [((-kw / 2 + (j + 1) * u, .024, .068), (0, 0, 0), 1.0) for j in range(N - 1) if j % 7 not in (2, 6)]), "mr_ebony", node=k)
    A(bx(-kw / 2, kw / 2, .755, .775, .012, .030, .003), "mr_silk")
    A(sheet(np.array([[(xx, y, z) for y, z in ((.775, .025), (.83, .005), (.90, -.012), (.965, .0))] for xx in (-kw / 2, kw / 2)])).outward((0, .85, -9)), W)       # the open key lid
    A(tube([(-kw / 2, .968, .002), (kw / 2, .968, .002)], .012, 8), W2)
    ln([[(-.16, .885, -.003), (.16, .885, -.003)], [(-.11, .860, .002), (.11, .860, .002)]], .006)
    # upper front: frame, pierced panel over red silk, music desk, candle arms
    A(bx(-L2 + .06, L2 - .06, .84, 1.17, -.09, -.055, .004), W)
    fr = lambda a, b, c, d: bx(a, b, c, d, -.058, -.022, .006)
    A(fr(-L2 + .07, L2 - .07, 1.11, 1.17) + fr(-L2 + .07, L2 - .07, .92, .955) + lr(fr(L2 - .17, L2 - .07, .955, 1.11)) + lr(fr(.17, .22, .955, 1.11)), W2)
    A(bx(-L2 + .16, L2 - .16, .95, 1.115, -.056, -.046, .001), "mr_silk")
    for s in (-1, 1):
        c, h_ = s * (L2 - .17 + .22) / 2, (L2 - .17 - .22) / 2
        for d in (-.5, .5):
            A(tube([(c + d * h_ + math.cos(b) * h_ * .42, 1.032 + math.sin(b) * .064, -.038) for b in np.linspace(0, 2 * np.pi, 19)], .007, 6, caps=False), "mr_gold")
        A(sphere(.016, 8, 6).move((c, 1.032, -.036)), "mr_gold")
    A(bx(-.165, .165, .985, 1.000, -.030, .018, .003), "mr_walnut")
    A(box(.150, .175, .006, .002).move((-.076, 1.000, -.004), (-12, 5, 0)) + box(.150, .175, .006, .002).move((.076, 1.000, -.004), (-12, -5, 0)), "mr_paper")
    for s in (-1, 1):
        for j in range(5):
            y = 1.030 + .028 * j
            z = .0025 - (y - 1.0) * .213
            ln([[(s * .018, y, z + .004 - .0015), (s * .134, y, z + .013 - .0015)]], .0035, "mr_ebony")
        c = s * (L2 - .12)
        A(zl([(.001, 0), (.036, 0), (.040, .008), (.024, .02), (.001, .022)], 16).move((c, 1.03, -.022)), "mr_brass")
        A(tube(crv([(c, 1.03, -.01), (c + s * .015, .995, .05), (c + s * .035, .985, .10), (c + s * .045, 1.02, .125), (c + s * .045, 1.05, .125)], 5), .009, 7), "mr_brass")
        A(lathe([(.012, 0), (.045, .012), (.050, .022), (.020, .022), (.017, .05), (.021, .055)], 16).move((c + s * .045, 1.045, .125)), "mr_brass")
        A(cyl(.0145, .135, seg=10).move((c + s * .045, 1.09, .125)), "mr_wax")
        A(rod((c + s * .045, 1.22, .125), (c + s * .045, 1.245, .127), .0025, 5), "mr_ebony")
    # cornice and lid
    A(bx(-L2 - .012, L2 + .012, 1.165, 1.192, -.305, .012, .008), W2)
    n = S.node(name + "_lid", (0, 1.194, -.300), parent=name)
    A(bx(-L2 - .028, L2 + .028, .002, .036, -.012, .335, .014), W, node=n)
    A(bx(-L2 - .012, L2 + .012, .036, .050, .010, .315, .008), W2, node=n)
    A(lr(bx(L2 - .30, L2 - .22, -.004, .012, -.018, .010, .003)), "mr_brass", node=n)
    A(lr(tube([(L2 - .24, .80, -.296), (L2 - .24, .785, -.328), (L2 - .10, .785, -.328), (L2 - .10, .80, -.296)], .011, 6)), "mr_brass")          # carrying handles
    return name


# ---------------------------------------------------------------- riders that lean
