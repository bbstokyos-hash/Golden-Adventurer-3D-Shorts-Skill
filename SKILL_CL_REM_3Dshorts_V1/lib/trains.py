"""Railway: curved track, steam engine with moving rods, tender, coaches, goods wagons, diesel engine, pump trolley, signals, points, crossing, platform.

Shared measures: gauge 1.435 m; `at` of everything is the point on the GROUND under its middle (bottom of the ballast bed), nose to +x; the rail top lies RAIL_TOP (.34) above it and every wheel stands there.
To couple a train set each vehicle on the same line so that its `front` meets the `back` of the one before: x_next = x_prev + prev["back"] - next["front"]; trains.couple(prev, next) gives that step.
"""
import math

import numpy as np

import forge as F
import haulers as H
import tex as T
import wheels as W
from forge import Wall, holed, rect
from groundwork import _path
from haulers import Rig, bx, nuts, pebble, rod, strut, studs, xc, zc
from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, tube
from snowkit import vnoise

PI = math.pi
GAUGE = 1.435
RAIL_TOP = .34
RT = RAIL_TOP
BUF = 1.36                                                        # height of the buffers and couplings above `at`
HALF = GAUGE / 2


def mats(S):
    F.basics(S)
    if "tn_rail" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "tn_" + name, fn, *a, **k)
    S.mat("tn_rail", "#ffffff", g("rail", T.blotch, "#7d4d35", "#4c3027", "#a86c44", 1024, 9, 49, 90, "#5a2c22"), 1.1, .85, .2, bump=.4)
    S.mat("tn_head", "#c9d0d8", rough=.20, metal=.75)
    S.mat("tn_sleeper", "#ffffff", g("sleeper", T.planks, "#7f6a58", 1024, 3, 47, "#33281f", False), .9, .95, bump=.8)
    S.mat("tn_bed", "#ffffff", g("bed", H.tex_gravel, "#8f877c", 1024, 93), 1.15, .97, bump=.9)
    S.mat("tn_oil", "#2a2524", rough=.5, alpha=.45)
    for n, c in (("tn_stone_a", "#a09a92"), ("tn_stone_b", "#7f7a78"), ("tn_stone_c", "#b8a88f")):
        S.mat(n, c, rough=.95)
    S.mat("tn_weed", "#7c9a45", rough=.9, leafy=True)
    S.mat("tn_coal", "#26252b", rough=.28, metal=.15)
    S.mat("tn_ore", "#8a4b30", rough=.9)
    S.mat("tn_sand", "#d3b47e", rough=.97)
    S.mat("tn_fire", "#ff7a22", rough=.5, emit=1.8)
    S.mat("tn_cushion", "#7a2430", rough=.92)
    S.mat("tn_cushion_b", "#2f5148", rough=.92)
    S.mat("tn_net", "#b99b62", rough=.95, leafy=True)
    S.mat("tn_panel", "#ffffff", g("panel", T.planks, "#9b6437", 1024, 3, 219, "#5c3819"), 1.2, .45, bump=.15)
    S.mat("tn_ceiling", "#efe6d0", rough=.9)
    S.mat("tn_ceiling_lit", "#ffe2ab", rough=.9, emit=.42)
    S.mat("tn_panel_lit", "#ffffff", g("panel", T.planks, "#9b6437", 1024, 3, 219, "#5c3819"), 1.2, .45, emit=.16)


def black(S, rust=.12):
    return F.iron(S, "#2c2d33", rust)


def _paints(S, color, second=None, body=None):
    return dict(PAINT=H.coat(S, color), PAINT2=H.coat(S, second or H._tone(color, .5)), BODY=H.coat(S, body or color), BLACK=black(S), RUSTY=F.iron(S, "#4a4038", .5))


def couple(a, b):
    """how far behind vehicle a (its returned measures) the middle of vehicle b must stand"""
    return a["back"] - b["front"]


# ---------------------------------------------------------------- 1. track
def _up(m):
    return m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def straight(x0, x1, z=0.0):
    return [(x0, z), (x1, z)]


def line_of(path, H=None, step=.12):
    """walks along a track: a function s -> (x, y of the ground point `at`, z, yaw) for setting vehicles on a curved line; also its .length"""
    p, t, r, k, b = _path(path, step)
    h = H or (lambda x, z: np.zeros_like(np.asarray(x, float)))
    y = np.asarray(h(p[:, 0], p[:, 1]), float) * np.ones(len(p))
    y = np.convolve(np.pad(y, 12, mode="edge"), np.ones(25) / 25, "valid")
    a = np.unwrap(np.arctan2(-t[:, 1], t[:, 0]))

    def f(s):
        return tuple(float(np.interp(s, k, q)) for q in (p[:, 0], y, p[:, 1])) + (float(np.degrees(np.interp(s, k, a))),)
    f.length = float(k[-1])
    f.data = (p, y, t, r, k)
    return f


def _stone(seed):
    m = sphere(1, 6, 4)
    r = np.random.default_rng(seed)
    q = np.round(m.v * 4).astype(int)
    key = {tuple(v): 1 + r.uniform(-.26, .22) for v in q}
    v = m.v * np.array([key[tuple(k)] for k in q])[:, None] * [1.15, .78, .95]
    return Mesh(v, m.i).flat()


RAILSEC = [(-.068, 0), (.068, 0), (.068, .012), (.012, .030), (.010, .108), (-.010, .108), (-.012, .030), (-.068, .012)]
HEADSEC = [(-.012, .100), (.012, .100), (.035, .112), (.036, .140), (.026, .150), (-.026, .150), (-.036, .140), (-.035, .112)]


def rail(S, P, side_first=True, polish=True):
    """one rail through points on the sleeper tops: rusty foot and web, polished head"""
    S.add(W.sweep(P, RAILSEC), "tn_rail")
    S.add(W.sweep(P, HEADSEC), "tn_head" if polish else "tn_rail")


def track(S, path, H=None, seed=1, ballast=True, near=None, weeds=.4, stones=1.0, worn=False):
    """railway track along a curved (x, z) path over the ground H(x, z): stone bed, sleepers with plates and spikes, rails with a real section, joints with bolts every 12 m, weeds and oil between the rails.
    near = (x, z, radius): single stones only there (default: along the whole track up to 40 m); worn=True: rusty rails and more weeds, a line nobody uses. Returns the walk along the line (see line_of): f(s) -> (x, y, z, yaw)"""
    mats(S)
    f = line_of(path, H)
    p, y, t, r, k = f.data
    rg = np.random.default_rng(seed)
    C = np.c_[p[:, 0], y, p[:, 1]]
    Rv = np.c_[r[:, 0], np.zeros(len(r)), r[:, 1]]
    off = lambda d, h: C + Rv * d + [0, h, 0]
    h0 = H or (lambda x, z: np.zeros_like(np.asarray(x, float)))
    if ballast:
        q = np.array([-2.35, -2.05, -1.75, -1.50, -1.32, -.9, -.45, 0, .45, .9, 1.32, 1.50, 1.75, 2.05, 2.35])
        hh = np.interp(np.abs(q), [0, .7, 1.35, 1.6, 2.05, 2.4], [.125, .150, .150, .125, .03, -.06])
        ii = np.arange(0, len(p), 2) if len(p) > 4 else np.arange(len(p))
        ii = np.unique(np.r_[ii, len(p) - 1])
        G = []
        for d, e in zip(q, hh):
            wob = d + .10 * (vnoise(k[ii] + d, k[ii] * 0 + d * 3, .9, seed) - .5) * (abs(d) > 1.4)
            V = C[ii] + Rv[ii] * np.asarray(wob)[:, None]
            g = np.asarray(h0(V[:, 0], V[:, 2]), float) * np.ones(len(ii))
            b = np.clip((abs(d) - 1.4) / .8, 0, 1)
            V[:, 1] = C[ii, 1] * (1 - b) + g * b + e + .03 * (vnoise(V[:, 0], V[:, 2], .35, seed + 1) - .5)
            G.append(V)
        m = _up(sheet(np.array(G)))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "tn_bed")
    n = max(2, int(f.length / .62))
    s = (np.arange(n) + .5) * f.length / n + rg.normal(0, .012, n)
    q = np.array([f(v) for v in s])
    yaw = q[:, 3] + rg.normal(0, .7, n)
    rot = np.c_[np.zeros(n), yaw, rg.normal(0, .3, n)]
    top = .175
    for a in range(3):
        c = slice(a, None, 3)
        w = (.24, .26, .225)[a]
        S.scatter(box(w, .15, 2.55, .018), "tn_sleeper", q[c, :3] + [0, top - .15, 0], rot[c], 1.0, np.clip(rg.normal(1, .09, (len(q[c]), 1)), .75, 1.25) * [1, .98, .95])
    ax = np.radians(yaw)
    fw, rt = np.c_[np.cos(ax), 0 * ax, -np.sin(ax)], np.c_[np.sin(ax), 0 * ax, np.cos(ax)]
    zr = HALF + .036
    plates, spikes = [], []
    for sg in (-1, 1):
        plates.append(q[:, :3] + rt * sg * zr + [0, top, 0])
        for d, e in ((-.075, .10), (.075, -.10), (-.075, -.10), (.075, .10)):
            spikes.append(q[:, :3] + rt * (sg * zr + e) + fw * d * .8 + [0, top + .012, 0])
    S.scatter(box(.17, .014, .30, .003), "tn_rail", np.vstack(plates), np.tile(np.c_[np.zeros(n), yaw, np.zeros(n)], (2, 1)))
    S.scatter(box(.026, .03, .034, .006), "tn_rail", np.vstack(spikes), np.tile(np.c_[np.zeros(n), yaw, np.zeros(n)], (8, 1)))
    st = max(1, int(.36 / max(np.diff(k).mean(), 1e-6)))
    jj = np.unique(np.r_[np.arange(0, len(p), st), len(p) - 1])
    for sg in (-1, 1):
        P = off(sg * zr, top + .015)[jj]
        rail(S, P, polish=not worn)
        J = np.arange(6.0, f.length - .4, 12.0)
        B = []
        for v in J:
            x, yy, z, a = f(v)
            c = math.radians(a)
            o = np.array([x + math.sin(c) * sg * zr, yy + top + .015, z + math.cos(c) * sg * zr])
            for e in (-1, 1):
                S.add(box(.62, .062, .016, .005, False).move((0, .068, e * .020)).move(tuple(o), (0, a, 0)), "tn_rail")
                B.append(nuts([(d, .068, e * .031) for d in (-.22, -.08, .08, .22)], .015, (90 * e, 0, 0)).move(tuple(o), (0, a, 0)))
            S.add(box(.008, .054, .080, 0, False).move((0, .127, 0)).move(tuple(o), (0, a, 0)), "ha_gap")
        if B:
            S.add(W.join(B), "tn_rail")
    if ballast and stones:
        L = min(f.length, 40.0) if near is None else f.length
        m = int(230 * L * stones)
        u, d = rg.uniform(0, f.length, m), rg.normal(0, 1.15, m)
        d = np.where(np.abs(d) > 2.25, rg.uniform(-2.2, 2.2, m), d)
        P = np.stack([np.interp(u, k, C[:, j]) + np.interp(u, k, Rv[:, j]) * d for j in range(3)], 1)
        if near is not None:
            ok = np.hypot(P[:, 0] - near[0], P[:, 2] - near[1]) < near[2]
            P, u, d = P[ok], u[ok], d[ok]
        g = np.asarray(h0(P[:, 0], P[:, 2]), float) * np.ones(len(P))
        b = np.clip((np.abs(d) - 1.4) / .8, 0, 1)
        hgt = np.interp(np.abs(d), [0, .7, 1.35, 1.6, 2.05, 2.4], [.125, .150, .150, .125, .03, -.005])
        P[:, 1] = P[:, 1] * (1 - b) + g * b + hgt
        clear = (np.abs(np.abs(d) - zr) > .085) & (np.abs(((u + .31) % .62) - .31) > .16)          # not on rails; mostly between the sleepers
        clear |= np.abs(d) > 1.33
        P, d = P[clear], d[clear]
        for a, mt in enumerate(("tn_stone_a", "tn_stone_b", "tn_stone_c")):
            c = slice(a, None, 3)
            N = len(P[c])
            S.scatter(_stone(seed * 7 + a), mt, P[c], rg.uniform(0, 360, (N, 3)), rg.uniform(.020, .046, N), np.clip(rg.normal(1, .13, (N, 1)), .65, 1.35) * [1, 1, 1])
    if weeds:
        m = int(f.length * weeds * (5 if worn else 1.6))
        u, d = rg.uniform(0, f.length, m), rg.choice([-1.9, -1.55, -.35, 0, .35, 1.55, 1.9], m) + rg.normal(0, .12, m)
        P = np.stack([np.interp(u, k, C[:, j]) + np.interp(u, k, Rv[:, j]) * d for j in range(3)], 1)
        P[:, 1] += np.interp(np.abs(d), [0, 1.35, 2.05], [.12, .13, .03])
        tuft = W.join([Mesh(np.array([[0, 0, .006], [0, 0, -.006], [math.cos(a) * w, h, math.sin(a) * w]]), [[0, 1, 2]], n=np.tile([0, .95, .3], (3, 1))) .move((math.cos(a) * .02, 0, math.sin(a) * .02), (0, -math.degrees(a), 0)) for a, w, h in zip(np.linspace(0, 6.1, 13), rg.uniform(.03, .12, 13), rg.uniform(.10, .26, 13))])
        S.scatter(tuft, "tn_weed", P, np.c_[np.zeros(m), rg.uniform(0, 360, m), np.zeros(m)], rg.uniform(.6, 1.5, m), np.clip(rg.normal(1, .2, (m, 1)), .6, 1.5) * [1.05, 1, .8])
    f.top = RAIL_TOP
    return f


# ---------------------------------------------------------------- wheels, bogies, ends
def _rim(r, side_paint_r=.0):
    """tyre of a rail wheel standing on the +z rail: flange inside the rail, sloping tread, polished"""
    z0 = HALF - .028
    return W.zlathe([(r * .86, z0 - .004), (r + .020, z0 - .004), (r + .030, z0 + .008), (r + .026, z0 + .020), (r + .004, z0 + .034), (r, z0 + .044), (r - .006, z0 + .125), (r - .012, z0 + .130), (r * .86, z0 + .130)], 40)


def _wheelset(R, part, x, r, parent=None, style="disc", paint="BLACK", pins=None, cr=0.0, weight=True, n=14):
    """axle with two wheels as one part turning on z; pins = (right, left) crank angles in degrees"""
    R.own(part, (x, RT + r, 0), parent)
    A = lambda m, mat: R.add(m, mat, (x, RT + r, 0), part=part)
    A(zc(max(.06, r * .11), GAUGE, 14), "BLACK")
    z0 = HALF - .028
    for s, k in ((1, 0), (-1, 1)):
        f = (lambda m: m) if s > 0 else (lambda m: m.move(rot=(0, 180, 0)))
        A(f(_rim(r)), "tn_head")
        if style == "disc":
            A(f(W.zlathe([(r * .88, z0 + .004), (r * .80, z0 + .030), (r * .40, z0 + .050), (r * .30, z0 + .01), (.001, z0 + .01)][::-1])), paint)
            A(f(W.zlathe([(r * .88, z0 + .118), (r * .82, z0 + .116), (r * .74, z0 + .085), (r * .42, z0 + .070), (r * .34, z0 + .118), (r * .30, z0 + .135), (.001, z0 + .135)], 32)), paint)
            A(f(W.zlathe([(r * .15, z0 + .13), (r * .14, z0 + .16), (.001, z0 + .162)], 14)), "ha_steel")
            continue
        A(f(W.zlathe([(r * .80, z0 + .012), (r * .88, z0 + .006), (r * .88, z0 + .122), (r * .84, z0 + .126), (r * .80, z0 + .118), (r * .80, z0 + .012)], 40)), paint)
        sp = tube([(r * .14, 0, 0), (r * .5, 0, 0), (r * .82, 0, 0)], [r * .052, r * .040, r * .046], 7, caps=False).move(scale=(1, 1, 1.25))
        A(f(many(sp, [((0, 0, z0 + .064), (0, 0, q * 360 / n), 1.0) for q in range(n)])), paint)
        A(f(W.zlathe([(.001, z0), (r * .19, z0), (r * .20, z0 + .02), (r * .20, z0 + .13), (r * .17, z0 + .15), (.001, z0 + .15)], 22)), paint)
        A(f(W.zlathe([(r * .10, z0 + .14), (r * .095, z0 + .165), (.001, z0 + .167)], 14)), "ha_steel")
        if pins:
            a = math.radians(pins[k])
            c = np.array([math.cos(a) * cr, math.sin(a) * cr])
            zz = s * (z0 + .13)
            A(W.zlathe([(.001, 0), (r * .15, 0), (r * .15, .04), (.001, .04)], 18).move((c[0], c[1], zz if s > 0 else zz - .04)), paint)
            A(extrude(W.rpoly([(c[0] * 1.0 - math.sin(a) * r * .13, c[1] + math.cos(a) * r * .13), (-math.sin(a) * r * .18, math.cos(a) * r * .18), (math.sin(a) * r * .18, -math.cos(a) * r * .18), (c[0] + math.sin(a) * r * .13, c[1] - math.cos(a) * r * .13)][::-1], .02, 3), .10).move((0, 0, s * (z0 + .08))), paint)
            A(zc(.050, .30, 14).move((c[0], c[1], s * (z0 + .28))), "ha_bright")
            if weight:
                b = np.radians(np.linspace(-38, 38, 13)) + a + PI
                o, i = r * .84, r * .50
                A(extrude([(math.cos(q) * o, math.sin(q) * o) for q in b] + [(math.cos(q) * i * (1 + .14 * abs(math.sin((q - a) * 2))), math.sin(q) * i) for q in b[::-1]], .085).move((0, 0, s * (z0 + .070))), paint)


def _box_spring(R, x, y, z, s, part=None, L=.44, box_=True):
    """axle box with its guides and a leaf spring above"""
    if box_:
        R.add(bx(x - .13, x + .13, y - .14, y + .15, z - s * .02, z + s * .15, .02), "BLACK", part=part)
        R.add(bx(x - .10, x + .10, y - .09, y + .06, z + s * .15, z + s * .175, .012), "RUSTY", part=part)
        R.add(nuts([(x + a, y + b, z + s * .176) for a in (-.075, .075) for b in (-.065, .035)], .012, (90 * s, 0, 0)), "ha_steel", part=part)
    H._spring(R, x, y + .33, z + s * .06, L, 6, .075, .075, "BLACK", part)


def _bogie(R, name, x, base=2.2, r=.46, k0=0, kind="plate", brakes=True):
    """four-wheeled truck: turns on y about its pivot; wheelsets w<k0>, w<k0+1>. kind: plate (passenger, long springs), cast (goods: arched side frames)"""
    y = RT + r
    R.own(name, (x, y, 0))
    P = dict(part=name)
    for j, d in enumerate((base / 2, -base / 2)):
        _wheelset(R, f"w{k0 + j}", x + d, r, name)
    for s in (-1, 1):
        z = s * (HALF + .20)
        if kind == "plate":
            o = [(x - base / 2 - .55, y + .10), (x - base / 2 - .28, y - .02), (x - base / 2 - .17, y + .18), (x - base / 2 + .17, y + .18), (x - base / 2 + .26, y - .06), (x - .35, y - .14), (x + .35, y - .14), (x + base / 2 - .26, y - .06), (x + base / 2 - .17, y + .18), (x + base / 2 + .17, y + .18), (x + base / 2 + .28, y - .02), (x + base / 2 + .55, y + .10), (x + base / 2 + .55, y + .34), (x - base / 2 - .55, y + .34)]
            R.add(extrude(o, .035).move((0, 0, z)), "BLACK", **P)
            R.add(bx(x - base / 2 - .55, x + base / 2 + .55, y + .32, y + .36, z - .05, z + .05, .006), "BLACK", **P)
            for d in (base / 2, -base / 2):
                _box_spring(R, x + d, y, z, s, name, .46)
            R.add(many(cyl(.085, .30, None, 12), [((x + d, y - .10, z + s * .03), (0, 0, 0), 1.0) for d in (-.17, .17)]), "RUSTY", **P)
            for d in (-.17, .17):
                for q in np.linspace(-.07, .17, 6):
                    R.add(W.torus(.088, .014, 14, 5).move((x + d, y + q, z + s * .03), (90, 0, 0)), "BLACK", **P)
        else:
            for a, b in (((x - base / 2 - .16, y + .12), (x - .36, y + .30)), ((x - .36, y + .30), (x + .36, y + .30)), ((x + .36, y + .30), (x + base / 2 + .16, y + .12)), ((x - base / 2 - .12, y - .05), (x - .34, y - .22)), ((x - .34, y - .22), (x + .34, y - .22)), ((x + .34, y - .22), (x + base / 2 + .12, y - .05))):
                R.add(strut((*a, z), (*b, z), .10, .085, .02), "BLACK", **P)
            for d in (base / 2, -base / 2):
                R.add(bx(x + d - .15, x + d + .15, y - .13, y + .19, z - .06, z + .10, .035), "BLACK", **P)
                R.add(bx(x + d - .09, x + d + .09, y - .09, y + .07, z + s * .10, z + s * .125, .012), "RUSTY", **P)
            for d in (-.30, .30):
                R.add(bx(x + d - .05, x + d + .05, y - .22, y + .30, z - .05, z + .05, .02), "BLACK", **P)
            for d in (-.17, -.03, .11):
                R.add(cyl(.062, .42, None, 10), "RUSTY", (x + d + .03, y - .18, z), **P)
                for q in np.linspace(-.14, .20, 7):
                    R.add(W.torus(.064, .012, 12, 5).move((x + d + .03, y + q, z), (90, 0, 0)), "BLACK", **P)
        if brakes:
            for d in (base / 2, -base / 2):
                g = 1 if d < 0 else -1
                a = np.radians(np.linspace(-26, 26, 7))
                sh = [(math.cos(v) * (r + .008), math.sin(v) * (r + .008)) for v in a] + [(math.cos(v) * (r + .06), math.sin(v) * (r + .06)) for v in a[::-1]]
                R.add(extrude(sh, .09).move((0, 0, 0), (0, 0, 0 if g > 0 else 180)), "RUSTY", (x + d, y, s * (HALF + .035)), **P)
                R.add(rod((x + d + g * (r + .05), y, s * (HALF + .035)), (x + d + g * (r + .09), y + .34, s * (HALF + .035)), .018, 6), "BLACK", **P)
    R.add(bx(x - .22, x + .22, y - .02, y + .24, -HALF - .2, HALF + .2, .04), "BLACK", **P)
    R.add(cyl(.20, .20, None, 16), "BLACK", (x, y + .22, 0), **P)
    for d in (base / 2 + .5, -base / 2 - .5):
        R.add(bx(x + d - .04, x + d + .04, y + .10, y + .28, -HALF - .2, HALF + .2, .01), "BLACK", **P)


def _buffers(R, x, d, spread=.87, y=BUF, kind="buffers"):
    """what is at the end of a vehicle, pointing in direction d: two sprung buffers and a hook with a screw coupling, or a knuckle coupler"""
    if kind == "buffers":
        for s in (-1, 1):
            z = s * spread
            R.add(W.xlathe([(.001, 0), (.15, 0), (.15, .03), (.10, .05), (.095, .24), (.001, .24)], 20).move(rot=(0, 0 if d > 0 else 180, 0)), "BLACK", (x, y, z))
            R.add(nuts([(x + d * .034, y + a, z + b) for a in (-.115, .115) for b in (-.10, .10)], .017, (0, 0, -90 * d)), "ha_steel")
            R.add(W.xlathe([(.001, .20), (.060, .20), (.060, .42), (.17, .45), (.215, .47), (.215, .495), (.13, .520), (.001, .530)], 26).move(rot=(0, 0 if d > 0 else 180, 0)), "ha_steel", (x, y, z))
        R.add(extrude(W.rpoly([(-.05, -.05), (.18, -.05), (.24, .0), (.24, .10), (.19, .10), (.17, .04), (.10, .04), (.08, .05), (-.05, .05)], .02, 3), .05).move(rot=(0, 0 if d > 0 else 180, 0)), "BLACK", (x, y, 0))
        for s in (-1, 1):
            R.add(tube(W.crv([(x + d * .12, y - .02, s * .045), (x + d * .15, y - .20, s * .06), (x + d * .13, y - .40, s * .05)], 5), .017, 7), "ha_steel")
        R.add(xc(.02, .001), "ha_steel", (x, y, 0))
        R.add(rod((x + d * .13, y - .40, -.07), (x + d * .13, y - .40, .07), .024, 8), "ha_steel")
        return d * .53
    R.add(bx(min(x, x + d * .30), max(x, x + d * .30), y - .10, y + .08, -.09, .09, .02), "BLACK")
    R.add(extrude(W.rpoly([(.26, -.14), (.46, -.16), (.56, -.09), (.56, -.02), (.46, -.03), (.42, .03), (.50, .10), (.46, .16), (.30, .14)], .025, 3), .24).move(rot=(90, 0, 0)).move(rot=(0, 0 if d > 0 else 180, 0)), "BLACK", (x, y, 0))
    R.add(rod((x + d * .10, y + .10, .0), (x + d * .10, y + .10, .55), .012, 6), "ha_steel")
    return d * .53


def _hose(R, x, y, z, d):
    R.add(tube(W.crv([(x, y, z), (x + d * .10, y + .05, z), (x + d * .19, y - .05, z), (x + d * .17, y - .34, z), (x + d * .10, y - .50, z)], 6), .028, 8), "ha_hose")
    R.add(rod((x + d * .10, y - .50, z), (x + d * .08, y - .58, z), .036, 8), "ha_steel")


def _lampbox(R, at, r=.12, d=1, part=None, lens="fg_lens"):
    """round locomotive lamp in a drum housing with a brass rim"""
    f = lambda m: m.move(rot=(0, 0 if d > 0 else 180, 0))
    R.add(f(W.xlathe([(.001, -.20), (r * .7, -.20), (r * 1.05, -.12), (r * 1.08, .03), (r * 1.0, .03)], 24)), "BLACK", at, part=part)
    R.add(f(W.xlathe([(r * 1.10, .0), (r * 1.18, .02), (r * 1.14, .055), (r * .97, .05), (r * .95, .01)], 26)), "fg_brass", at, part=part)
    R.add(f(W.xlathe([(r * .96, .015), (r * .7, .045), (r * .3, .062), (.001, .066)], 22)), lens, at, part=part)
    R.add(cyl(.045, .07, .03, 10), "BLACK", (at[0] - d * .06, at[1] + r * 1.02, at[2]), part=part)


def _roof(x0, x1, half, y, rise, th=.035, n=22, over=.0):
    """barrel roof along x: an arc `rise` high over the width"""
    w = half + over
    Rr = (w * w + rise * rise) / (2 * rise)
    a = np.linspace(-math.asin(w / Rr), math.asin(w / Rr), n)
    o = [(math.sin(q) * Rr, y + rise - Rr + math.cos(q) * Rr) for q in a]
    i = [(math.sin(q) * (Rr - th), y + rise - Rr + math.cos(q) * (Rr - th)) for q in a]
    m = extrude(o[::-1] + i, x1 - x0).move(((x0 + x1) / 2, 0, 0), (0, 90, 0))
    return m


def _end_wall(half, y0, y, rise, over=0.0, n=14):
    """outline (z, y) of an end wall under a barrel roof"""
    q = np.linspace(half, -half, n)
    return np.vstack([[(-half, y0), (half, y0)], [(v, _roof_y(v, half, y, rise, over)) for v in q]])


def _roof_y(z, half, y, rise, over=0.0):
    w = half + over
    Rr = (w * w + rise * rise) / (2 * rise)
    return y + rise - Rr + math.sqrt(max(Rr * Rr - z * z, 0))


def _box_line(R, x0, x1, y0, y1, z, s, mat="LINE", r=.007, rr=.10, part=None):
    """a painted lining rectangle on a side panel"""
    p = W.rpoly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], rr, 5)
    R.add(tube(W.loop(np.c_[p, np.full(len(p), z + s * .003)]), r, 4, caps=False), mat, part=part)


# ---------------------------------------------------------------- 2. steam engine
DR, PR, CR = .78, .42, .30                                         # radius of driving and leading wheels, crank radius
DX = (-2.15, -.30, 1.55)                                          # driving axles; the middle one is driven
PX, CYLX, HEADX = 3.90, 3.22, 2.20                                # leading axle, middle of the cylinder, middle of the crosshead's travel
CZ = 1.14                                                         # distance of the cylinders from the middle
AXY = RT + DR


def rod_pose(angle, node="loco", dx=0.0):
    """where the rods and wheels stand when the driving wheels have turned by `angle` degrees (rot z; rolling forward is NEGATIVE: angle = -degrees(metres / .78)). Returns {node name: {"pos", "rot"}}"""
    out = {}
    for k in range(3):
        out[f"{node}_w{k}"] = dict(rot=[0, 0, angle])
    out[f"{node}_p0"] = dict(rot=[0, 0, angle * DR / PR])
    for s, n, ph in ((1, "r", 0.0), (-1, "l", 90.0)):
        a = math.radians(angle + ph)
        px, py = DX[1] + CR * math.cos(a), AXY + CR * math.sin(a)
        L = HEADX - DX[1]
        lean = math.degrees(math.asin((AXY - py) / L))
        hx = px + math.cos(math.radians(lean)) * L
        out[f"{node}_rod_{n}"] = dict(pos=[px, py, 0])
        out[f"{node}_con_{n}"] = dict(pos=[px, py, 0], rot=[0, 0, lean])
        out[f"{node}_head_{n}"] = dict(pos=[hx, AXY, 0])
    return out


def run_keys(metres, t0, t1, node="loco", per_turn=16, start=0.0, ease=True):
    """keys for a plan: the engine rolls `metres` forward (negative: back) between the seconds t0 and t1; rods, crossheads and wheels move together. Returns {node name: [{"at", "pos", "rot"}, ...]}: merge it into the plan's "nodes" """
    n = max(4, int(abs(metres) / (2 * PI * DR) * per_turn))
    out = {}
    for k in range(n + 1):
        u = k / n
        t = t0 + (t1 - t0) * (.5 - math.sin(math.asin(max(-1, min(1, 1 - 2 * u))) / 3) if ease else u)
        for q, v in rod_pose(start - math.degrees(metres * u / DR), node).items():
            out.setdefault(q, []).append(dict(at=round(t, 4), **{a: [round(c, 4) for c in b] for a, b in v.items()}))
    return out


def _dome(x, y, r, h, seg=26):
    return lathe([(r * 1.32, -.10), (r * 1.16, -.02), (r * 1.03, .06), (r, .14), (r * .99, h * .62), (r * .93, h * .78), (r * .74, h * .92), (r * .4, h * .985), (.001, h)], seg).move((x, y, 0))


def _steam(front, number, bell):
    R = Rig()
    A = R.add
    yb, r1, r2 = 2.62, .80, .90                                   # boiler axis, radius at the front and at the firebox
    # frames, beams
    for s in (-1, 1):
        o = [(-4.75, .95), (-3.2, .80), (3.0, .80), (4.72, 1.05), (4.72, 1.60), (-4.75, 1.60)]
        hs = [[(DX[k] + math.cos(a) * .17 * (1, .7)[j % 2 * 0], AXY - .1 + math.sin(a) * .13) for j, a in enumerate(np.linspace(0, 2 * PI, 13)[:-1])] for k in range(0)]
        A(holed(o, hs, .035).move((0, 0, s * .60)), "BLACK")
        A(nuts([(x, 1.50, s * .620) for x in np.arange(-4.5, 4.6, .32)], .016, (90 * s, 0, 0)), "BLACK")
    A(bx(4.68, 4.78, 1.10, 1.62, -1.27, 1.27, .012), "RED")
    A(bx(-4.80, -4.70, 1.05, 1.62, -1.25, 1.25, .012), "BLACK")
    A(nuts([(4.785, y, z) for y in (1.15, 1.57) for z in np.linspace(-1.2, 1.2, 13)], .014, (0, 0, -90)), "RED")
    M = dict()
    if front == "buffers":
        fx = 4.78 + _buffers(R, 4.78, 1)
        _hose(R, 4.78, 1.44, .30, 1)
        for s in (-1, 1):                                         # guard irons in front of the leading wheels
            A(strut((4.62, 1.10, s * .76), (4.70, RT + .07, s * .76), .05, .022), "BLACK")
    else:
        fx = 4.78 + _buffers(R, 4.78, 1, kind="knuckle")
        n = 8                                                     # pilot: a wedge of iron bars that pushes things off the line
        for s in (-1, 1):
            for k in range(n):
                u = (k + .5) / n
                A(strut((4.80, 1.10, s * u * 1.22), (5.55 - .60 * u, RT + .10, s * u * 1.12), .035, .055, .008), "RED")
            A(strut((5.56, RT + .11, 0), (4.92, RT + .11, s * 1.20), .10, .05), "BLACK")
            A(strut((4.78, RT + .15, s * 1.16), (4.95, RT + .12, s * 1.16), .06, .05), "BLACK")
        A(bx(4.80, 5.02, 1.08, 1.13, -1.22, 1.22, .01), "ha_checker")
        fx = 5.60
    bxk = -4.80 + _buffers(R, -4.80, -1, kind="knuckle")
    # boiler, smokebox, firebox
    A(W.xlathe([(r2, -2.45), (r2, -.45), (r2 - .02, -.40), (r1 + .02, 3.02)], 48), "PAINT", (0, yb, 0))
    A(W.xlathe([(.001, 2.98), (r1 + .045, 2.98), (r1 + .045, 4.30), (r1 + .02, 4.36), (r1 - .08, 4.38), (.001, 4.38)], 48), "BLACK", (0, yb, 0))
    rad = lambda x: r2 if x < -.42 else r2 - .02 + (r1 + .02 - r2 + .02) * (x + .40) / 3.42
    for x in (-2.30, -1.35, -.44, .42, 1.28, 2.14, 2.96):
        q = rad(x) + .001
        A(W.xlathe([(q - .01, -.035), (q + .016, -.032), (q + .016, .032), (q - .01, .035)], 48), "PAINT2", (x, yb, 0))
        for e in (-.040, .040):
            A(W.torus(q + .006, .007, 48, 4).move(rot=(0, 90, 0)), "LINE", (x + e, yb, 0))
    a = np.radians(np.arange(0, 360, 7.5))
    for x in (3.02, 4.26):
        A(studs([(x, yb + math.cos(q) * (r1 + .045), math.sin(q) * (r1 + .045)) for q in a], .016), "BLACK")
    # firebox sides below the boiler, between the wheels
    A(bx(-2.45, -.55, 1.25, 2.55, -.60, .60, .04), "BLACK")
    A(bx(2.98, 4.34, 1.45, 2.10, -.52, .52, .05), "BLACK")        # smokebox saddle
    # smokebox door: a part hinged on its left edge
    R.own("smokedoor", (4.40, yb, -.62))
    dk = dict(part="smokedoor")
    A(W.xlathe([(.64, .0), (.665, .015), (.655, .045), (.60, .060), (.40, .105), (.20, .130), (.001, .138)], 40), "BLACK", (4.375, yb, 0), **dk)
    A(W.torus(.655, .012, 40, 5).move(rot=(0, 90, 0)), "ha_steel", (4.40, yb, 0), **dk)
    for y in (-.30, .30):
        A(strut((4.45, yb + y, -.66), (4.49, yb + y * .9, .24), .018, .055), "BLACK", **dk)
        A(cyl(.026, .12, None, 8), "ha_steel", (4.43, yb + y - .06, -.665), **dk)
    A(W.xlathe([(.055, 0), (.055, .04), (.03, .07), (.001, .075)], 14), "ha_bright", (4.505, yb, 0), **dk)
    for q in (25, 115):
        c, s_ = math.cos(math.radians(q)), math.sin(math.radians(q))
        A(rod((4.555, yb, 0), (4.565, yb + s_ * .22, c * .22), .013, 7), "ha_bright", **dk)
        A(sphere(.022, 8, 6), "ha_bright", (4.565, yb + s_ * .22, c * .22), **dk)
    if number:
        A(bx(4.50, 4.515, yb + .30, yb + .52, -.24, .24, .006), "RED", rot=(0, 0, 0), **dk)
        R.add(_label(.42, .18), "NUM", (4.518, yb + .41, 0), (0, 90, 0), part="smokedoor")
    # chimney, domes, valves, whistle
    A(lathe([(.36, -.16), (.30, -.05), (.225, .06), (.205, .20), (.20, .52), (.215, .60), (.27, .66), (.275, .72), (.235, .75), (.19, .75), (.18, .60), (.17, .1), (.001, .1)], 30), "BLACK", (3.72, yb + r1 + .06, 0))
    A(lathe([(.274, .655), (.288, .68), (.285, .725), (.274, .74)], 30), "fg_copper", (3.72, yb + r1 + .06, 0))
    A(_dome(1.02, yb + rad(1.0), .30, .62), "fg_brass" if bell else "PAINT2")
    A(_dome(2.40, yb + rad(2.4), .25, .46), "PAINT")
    A(W.torus(.302, .008, 30, 4).move((1.02, yb + rad(1) + .30, 0), (90, 0, 0)), "LINE")
    for s in (-1, 1):                                             # sand pipes down to the rail
        A(tube(W.crv([(2.40, yb + rad(2.4) + .12, s * .22), (2.36, yb + .78, s * .60), (2.32, yb + .1, s * (rad(2.3) + .03)), (2.42, 1.9, s * .86), (2.40, RT + .25, s * .78), (2.36, RT + .06, s * .76)], 5), .020, 7), "ha_steel")
    for z in (-.11, .11):
        A(lathe([(.085, -.12), (.07, .0), (.045, .04), (.04, .16), (.06, .19), (.055, .26), (.02, .30), (.001, .31)], 14), "fg_brass", (-1.35, yb + r2, z))
    A(rod((-2.05, yb + r2 - .05, .30), (-2.05, yb + r2 + .22, .30), .014, 7), "fg_brass")
    A(lathe([(.02, .20), (.045, .21), (.045, .36), (.03, .40), (.001, .42)], 14), "fg_brass", (-2.05, yb + r2, .30))
    if bell:
        for s in (-1, 1):
            A(strut((-.35, yb + r2 - .03, s * .22), (-.35, yb + r2 + .34, s * .17), .035, .05), "BLACK")
        R.own("bell", (-.35, yb + r2 + .34, 0))
        A(rod((-.35, yb + r2 + .34, -.18), (-.35, yb + r2 + .34, .18), .018, 7), "ha_steel", part="bell")
        A(lathe([(.16, -.24), (.15, -.21), (.105, -.13), (.09, -.04), (.05, .0), (.001, .01)], 22), "fg_brass", (-.35, yb + r2 + .32, 0), part="bell")
        A(lathe([(.001, -.04), (.088, -.05), (.10, -.13), (.145, -.21), (.155, -.24)], 22), "fg_brass", (-.35, yb + r2 + .32, 0), part="bell")
        A(sphere(.03, 8, 6), "BLACK", (-.35, yb + r2 + .09, 0), part="bell")
    # running boards, splashers, handrails
    for s in (-1, 1):
        A(bx(-2.45, 2.72, 1.955, 1.985, s * .78, s * 1.30, .006), "ha_checker")
        A(bx(-2.45, 2.72, 1.86, 1.985, s * 1.295, s * 1.32, .006), "PAINT")
        A(tube([(-2.45, 1.965, s * 1.324), (2.72, 1.965, s * 1.324)], .006, 4), "LINE")
        A(strut((2.72, 1.97, s * 1.04), (3.02, 2.12, s * 1.04), .50, .028), "ha_checker")
        A(bx(3.02, 4.70, 2.105, 2.135, s * .72, s * 1.30, .006), "ha_checker")
        A(bx(3.02, 4.70, 2.00, 2.135, s * 1.295, s * 1.32, .006), "PAINT")
        for x in (-1.6, .0, 1.1, 2.5):
            A(strut((x, 1.95, s * 1.20), (x, 1.55, s * .62), .03, .06), "BLACK")
        for k in range(3):                                        # steps up at the front
            A(bx(4.30, 4.62, 1.60 - k * .36, 1.625 - k * .36, s * 1.10, s * 1.32, .006), "ha_checker") if k else None
        A(strut((4.30, 2.10, s * 1.29), (4.32, .86, s * 1.27), .025, .05), "BLACK")
        A(strut((4.62, 2.10, s * 1.29), (4.60, .86, s * 1.27), .025, .05), "BLACK")
        y = yb + .30
        zz = lambda x: math.sqrt(max(rad(min(x, 2.9)) ** 2 - .09, .01)) + .10
        P = [(x, y, s * zz(x)) for x in np.linspace(-2.45, 4.1, 9)]
        A(tube(P, .017, 7), "ha_bright")
        for q in P[1:]:
            A(rod((q[0], y, q[2]), (q[0], y, q[2] - s * .12), .015, 6), "fg_brass")
            A(sphere(.028, 8, 6), "fg_brass", q)
    A(tube(W.crv([(4.15, yb + .30, zz(3)), (4.36, yb + .62, .52), (4.40, yb + .74, 0), (4.36, yb + .62, -.52), (4.15, yb + .30, -zz(3))], 6), .017, 7), "ha_bright")
    A(xc(.17, 1.25, 20), "BLACK", (.55, 1.66, -1.10))             # air tank under the left board, pump on the right side of the boiler
    for x in (.15, .95):
        A(W.xlathe([(.171, -.03), (.180, -.027), (.180, .027), (.171, .03)], 20), "ha_steel", (x, 1.66, -1.10))
    zp = r2 + .16
    A(cyl(.13, .34, None, 18), "BLACK", (.10, yb + .02, zp))
    A(cyl(.15, .30, None, 18), "PAINT", (.10, yb - .46, zp))
    A(cyl(.05, .18, None, 10), "ha_bright", (.10, yb - .17, zp))
    for y in (-.46, -.17, .02, .35):
        A(cyl(.165, .03, None, 18), "ha_steel", (.10, yb + y, zp))
    A(tube(W.crv([(.10, yb + .38, zp), (.10, yb + .60, zp - .08), (-.4, yb + .74, .68), (-2.3, yb + .60, .78)], 6), .022, 7), "fg_copper")
    A(tube(W.crv([(.10, yb - .48, zp), (.2, yb - .72, zp + .06), (.55, 1.75, 1.18)], 5), .024, 7), "fg_copper")
    A(tube(W.crv([(-2.4, yb - .35, -.90), (-1.2, yb - .38, -.96), (.9, yb - .20, -.90), (1.6, yb + .08, -.86)], 6), .026, 7), "fg_copper")
    # cylinders, slide bars, valve chest
    for s, n in ((1, "r"), (-1, "l")):
        z = s * CZ
        A(W.xlathe([(.001, -.40), (.25, -.40), (.29, -.385), (.29, -.33), (.262, -.32), (.262, .32), (.29, .33), (.29, .385), (.25, .40), (.001, .42)], 30), "PAINT", (CYLX, AXY, z))
        A(W.xlathe([(.263, -.02), (.272, -.02), (.272, .02), (.263, .02)], 30), "LINE", (CYLX, AXY, z))
        A(nuts([(CYLX + .41, AXY + math.cos(q) * .235, z + math.sin(q) * .235) for q in np.arange(12) * PI / 6], .018, (0, 0, -90)), "ha_steel")
        A(xc(.15, .74, 20), "PAINT", (CYLX, AXY + .42, z - s * .03))
        A(xc(.165, .05, 20), "ha_steel", (CYLX + .36, AXY + .42, z - s * .03))
        A(bx(CYLX - .34, CYLX + .34, AXY + .1, AXY + .42, z - s * .16, z + s * .10, .03), "PAINT")
        A(tube(W.crv([(CYLX, AXY + .5, z - s * .1), (CYLX + .1, 2.0, z - s * .06), (CYLX + .15, yb - .2, s * .82)], 6), .085, 12), "BLACK")
        A(bx(CYLX - .36, CYLX + .36, AXY - .12, AXY + .60, s * .58, z - s * .1, .03), "BLACK")
        x0, x1 = HEADX - CR - .32, CYLX - .38
        for y in (.14, -.14):
            A(bx(x0, x1, AXY + y - .028, AXY + y + .028, z - .05, z + .05, .006), "ha_bright")
        A(bx(x0 - .05, x0 + .02, AXY - .19, AXY + .52, z - s * .30, z + s * .06, .012), "BLACK")
        A(strut((x0 - .02, AXY + .45, z), (x0 - .02, 1.95, z), .06, .06), "BLACK")
        R.own(f"head_{n}", (HEADX + (CR if n == "r" else 0) - (0 if n == "r" else (HEADX - DX[1]) - math.sqrt((HEADX - DX[1]) ** 2 - CR ** 2)), AXY, 0))
        o = R.off[f"head_{n}"]
        P = dict(part=f"head_{n}")
        A(bx(o[0] - .16, o[0] + .16, AXY - .108, AXY + .108, z - .07, z + .07, .02), "ha_steel", **P)
        A(rod((o[0] + .1, AXY, z), (o[0] + .78, AXY, z), .034, 12), "ha_bright", **P)
        A(zc(.045, .24, 14), "ha_bright", (o[0], AXY, z), **P)
        # rods
        ph = math.radians(0 if n == "r" else 90)
        pin = np.array([DX[1] + CR * math.cos(ph), AXY + CR * math.sin(ph), 0])
        R.own(f"rod_{n}", tuple(pin))
        P = dict(part=f"rod_{n}")
        zr_ = s * (HALF + .245)
        X = [pin[0] + d - DX[1] for d in DX]
        A(bx(X[0], X[2], pin[1] - .055, pin[1] + .055, zr_ - .020, zr_ + .020, .008), "ha_steel", **P)
        A(bx(X[0] + .16, X[1] - .16, pin[1] - .026, pin[1] + .026, zr_ + s * .018, zr_ + s * .026, .004), "RED", **P)
        A(bx(X[1] + .16, X[2] - .16, pin[1] - .026, pin[1] + .026, zr_ + s * .018, zr_ + s * .026, .004), "RED", **P)
        for x in X:
            A(zc(.105, .075, 20), "ha_steel", (x, pin[1], zr_), **P)
            A(zc(.060, .09, 16), "fg_brass", (x, pin[1], zr_), **P)
            A(cyl(.022, .06, None, 8), "fg_brass", (x, pin[1] + .10, zr_), **P)
        lean = math.asin((AXY - pin[1]) / (HEADX - DX[1]))
        R.own(f"con_{n}", tuple(pin))
        R.n[f"con_{n}"] = (R.n[f"con_{n}"][0], (0, 0, math.degrees(lean)), None)
        P = dict(part=f"con_{n}")
        L = HEADX - DX[1]
        zz_ = s * (HALF + .345)
        q = lambda d, y, z=zz_: (pin[0] + d, pin[1] + y, z)
        A(extrude([(pin[0], pin[1] - .075), (pin[0] + L, pin[1] - .045), (pin[0] + L, pin[1] + .045), (pin[0], pin[1] + .075)], .045).move((0, 0, zz_)), "ha_steel", **P)
        A(extrude([(pin[0] + .22, pin[1] - .035), (pin[0] + L - .2, pin[1] - .02), (pin[0] + L - .2, pin[1] + .02), (pin[0] + .22, pin[1] + .035)], .008).move((0, 0, zz_ + s * .026)), "RED", **P)
        A(zc(.135, .10, 22), "ha_steel", q(0, 0), **P)
        A(zc(.080, .12, 18), "fg_brass", q(0, 0), **P)
        A(zc(.09, .09, 18), "ha_steel", q(L, 0), **P)
    for k, x in enumerate(DX):
        _wheelset(R, f"w{k}", x, DR, style="spoke", paint="WHEEL", pins=(0, 90), cr=CR, n=16)
    _wheelset(R, "p0", PX, PR, style="spoke", paint="WHEEL", n=10)
    for s in (-1, 1):
        for x in DX:                                              # brake blocks and hangers behind the wheels
            a = np.radians(np.linspace(150, 200, 7))
            A(extrude([(math.cos(v) * (DR + .01), math.sin(v) * (DR + .01)) for v in a] + [(math.cos(v) * (DR + .07), math.sin(v) * (DR + .07)) for v in a[::-1]], .09), "RUSTY", (x, AXY, s * (HALF + .03)))
            A(strut((x - DR - .05, AXY - .05, s * (HALF + .03)), (x - DR * .80, AXY + .60, s * (HALF + .0)), .03, .05), "BLACK")
        A(strut((PX - 1.0, 1.0, s * .30), (PX, RT + PR, s * .55), .07, .09), "BLACK")
        A(bx(PX - .35, PX + .35, RT + PR + .10, RT + PR + .20, s * .50, s * .62, .02), "BLACK")
        A(bx(PX - .11, PX + .11, RT + PR - .11, RT + PR + .14, s * .50, s * .66, .02), "BLACK")
    # cab
    zc0, y0, y1 = 1.33, 1.62, 3.62
    for s in (-1, 1):
        out = np.vstack([[(-4.42, y0), (-2.42, y0), (-2.42, y1), (-4.62, y1), (-4.62, y1 - .22)], W.crv([(-4.30, y1 - .45), (-4.16, 2.95), (-4.20, 2.62), (-4.42, 2.50)], 4)])
        win = [F.arched(-3.30, -2.72, 2.62, 3.32, 10, .12), F.arched(-3.96, -3.38, 2.62, 3.32, 10, .12)]
        A(holed(out, win, .03).move((0, 0, s * zc0)), "CAB")
        A(holed(out, win, .012).move((0, 0, s * (zc0 - .024))), "CABIN")
        for w in win:
            A(F.ring(w, .016).move((0, 0, s * (zc0 + .016))), "fg_brass")
            A(holed(w, (), .006).move((0, 0, s * (zc0 - .01))), "fg_glass", shadow=False)
        _box_line(R, -4.32, -2.54, 1.74, 2.46, s * (zc0 + .015), s)
        A(nuts([(x, y, s * (zc0 + .017)) for x in np.arange(-4.36, -2.44, .12) for y in (y0 + .05,)] + [(-2.46, y, s * (zc0 + .017)) for y in np.arange(y0 + .1, y1, .12)], .011, (90 * s, 0, 0)), "CAB")
        if number:
            A(W.zlathe([(.001, 0), (.19, 0), (.19, .012), (.165, .016), (.16, .008), (.001, .008)], 30).move(rot=(0, 0 if s > 0 else 180, 0)), "fg_brass", (-3.43, 2.10, s * (zc0 + .015)))
            R.add(_label(.26, .20), "NUM2", (-3.43, 2.10, s * (zc0 + .027)), (0, 0 if s > 0 else 180, 0))
        for x in (-4.66, -4.36):
            A(rod((x, 1.75, s * (zc0 + .04)), (x, 3.0, s * (zc0 + .04)), .016, 7), "ha_bright")
        for k in range(3):
            A(bx(-4.68, -4.32, 1.62 - k * .37, 1.65 - k * .37, s * 1.02, s * 1.36, .006), "ha_checker")
        for x in (-4.68, -4.33):
            A(strut((x, 1.62, s * 1.10), (x, .86, s * 1.18), .02, .06), "BLACK")
    q = [F.arched(-1.22, -.92, 2.75, 3.38, 8, .10), F.arched(.92, 1.22, 2.75, 3.38, 8, .10)]
    A(holed(_end_wall(zc0, y0, y1 - .02, .34, .10), q, .03).move((-2.44, 0, 0), (0, 90, 0)), "CAB")
    for w in q:
        A(F.ring(w, .013).move((-2.42, 0, 0), (0, 90, 0)), "fg_brass")
        A(holed(w, (), .006).move((-2.45, 0, 0), (0, 90, 0)), "fg_glass", shadow=False)
    A(_roof(-4.95, -2.28, zc0, y1 - .02, .36, .04, over=.10), "ROOF")
    for x in (-4.93, -2.30):
        A(_roof(x - .02, x + .02, zc0, y1 - .055, .36, .05, over=.10), "CAB")
    yr = _roof_y(0, zc0, y1 - .02, .36, .10)
    A(bx(-4.0, -3.2, yr - .02, yr + .10, -.32, .32, .03), "ROOF")
    A(bx(-4.05, -3.15, yr + .10, yr + .125, -.36, .36, .01), "ROOF")
    for s in (-1, 1):
        A(tube([(-4.9, y1 + .02, s * (zc0 + .08)), (-2.32, y1 + .02, s * (zc0 + .08))], .014, 5), "ROOF")
    fl = 1.78
    A(bx(-4.72, -2.44, fl - .06, fl, -1.30, 1.30, .01), "ha_deck")
    A(bx(-4.72, -2.44, 1.30, fl - .06, -1.16, 1.16, .03), "BLACK")
    # inside of the cab: back of the firebox with its fittings
    A(W.xlathe([(r2 - .05, .0), (r2 - .02, -.03), (r2 - .08, -.05), (.001, -.06)][::-1], 40), "BLACK", (-2.46, yb - .05, 0))
    A(bx(-2.56, -2.44, fl, yb, -.70, .70, .04), "BLACK")
    A(studs([(-2.525, yb - .05 + math.cos(v) * (r2 - .12), math.sin(v) * (r2 - .12)) for v in np.arange(0, 2 * PI, PI / 14) if math.cos(v) > -.6], .015), "ha_steel")
    A(W.xlathe([(.235, -.03), (.20, -.035), (.001, -.035)][::-1], 26), "tn_fire", (-2.545, fl + .46, 0))
    A(W.torus(.225, .022, 28, 6).move(rot=(0, 90, 0)), "ha_steel", (-2.58, fl + .46, 0))
    R.own("firedoor", (-2.60, fl + .46, -.24))
    A(W.xlathe([(.001, 0), (.215, 0), (.215, -.025), (.10, -.045), (.001, -.05)][::-1], 24), "BLACK", (-2.605, fl + .46, 0), part="firedoor")
    A(tube([(-2.66, fl + .46, .12), (-2.72, fl + .46, .12), (-2.72, fl + .46, .22)], .012, 6), "ha_bright", part="firedoor")
    for y, z, q in ((.42, -.28, .085), (.46, .0, .10), (.42, .28, .085), (.18, -.46, .06), (.18, .46, .06)):
        A(W.xlathe([(q, .0), (q * 1.12, -.03), (q * 1.05, -.05), (q * .92, -.04)][::-1], 20), "fg_brass", (-2.52, yb + y, z))
        A(W.xlathe([(q * .95, -.035), (.001, -.035)][::-1], 18), "fg_white", (-2.52, yb + y, z))
        A(strut((-2.560, yb + y, z), (-2.560, yb + y + q * .6, z + q * .35), .008, .008, .001), "ha_black")
        A(tube(W.crv([(-2.52, yb + y - q, z), (-2.55, yb + y - q - .1, z * .9), (-2.51, yb + y - .30, z * .8)], 4), .009, 5), "fg_copper")
    for z in (-.18, .18):
        A(cyl(.016, .30, None, 8), "fg_glass", (-2.60, yb - .02, z), shadow=False)
        for y in (-.02, .27):
            A(bx(-2.63, -2.50, yb + y - .025, yb + y + .025, z - .025, z + .025, .006), "fg_brass")
    R.own("regulator", (-2.62, yb + .24, 0))
    A(xc(.035, .10, 12), "fg_brass", (-2.60, yb + .24, 0), part="regulator")
    A(tube([(-2.65, yb + .24, 0), (-2.68, yb + .16, .22), (-2.70, yb + .08, .46)], .016, 7), "ha_bright", part="regulator")
    R.own("brake", (-2.95, fl, 1.02))
    A(tube([(-2.95, fl, 1.02), (-2.96, fl + .5, 1.02), (-3.02, fl + .92, 1.0)], [.024, .020, .016], 7), "ha_bright", part="brake")
    A(bx(-3.04, -2.86, fl, fl + .10, .94, 1.10, .02), "BLACK")
    A(tube(W.crv([(-2.5, yb + .55, -.6), (-2.62, yb + .62, 0), (-2.5, yb + .55, .6)], 5), .020, 7), "fg_copper")
    for s in (-1, 1):
        A(bx(-3.86, -3.44, fl + .48, fl + .56, s * .84, s * 1.26, .02), "fg_leather")
        A(bx(-3.80, -3.50, fl, fl + .48, s * .92, s * 1.22, .02), "ha_deck")
    _lampbox(R, (4.10, yb + r1 + .24, 0), .15) if front != "buffers" else _lampbox(R, (4.62, 2.38, 0), .115)
    if front == "buffers":
        for s in (-1, 1):
            _lampbox(R, (4.74, 1.86, s * .92), .085)
        A(bx(4.56, 4.70, 2.12, 2.24, -.05, .05, .01), "BLACK")
    else:
        A(bx(3.92, 4.30, yb + r1 + .02, yb + r1 + .10, -.14, .14, .02), "BLACK")
    M.update(length=round(fx - bxk, 2), front=round(fx, 2), back=round(bxk, 2), width=2.75, height=4.18, wheel_r=DR, wheels=["w0", "w1", "w2"], lead=dict(part="p0", r=PR), crank_r=CR, floor=fl, chimney=(3.72, round(yb + r1 + .84, 2), 0.0), whistle=(-2.05, round(yb + r2 + .45, 2), .30),
             driver=(-3.62, fl + .58, 1.04), fireman=(-3.62, fl + .58, -1.04), stand=(-3.3, fl, 0.0), firebox=(-2.6, fl + .46, 0.0), cylinder=(CYLX + .45, AXY, CZ), lamp=(4.8, 2.4, 0.0))
    R.meta = M
    return F.ground_uv(R)


def _label(w, h):
    return Mesh([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


def tex_word(text, fg="#f3e6c4", ratio=1.0, h=256):
    """letters on a clear ground, `ratio` times as wide as high; a wide field spreads the letters out"""
    from PIL import Image, ImageDraw, ImageFont
    h = min(h, int(4096 / ratio))
    n = int(h * ratio)
    c = tuple(int(v) for v in T.rgb(fg))
    im = Image.new("RGBA", (n, h), c + (0,))
    d, k = ImageDraw.Draw(im), int(h * .92)
    f = ImageFont.truetype(T.FONT, k)
    while k > 10 and f.getlength(text) > n * .96:
        k -= 2
        f = ImageFont.truetype(T.FONT, k)
    w = [f.getlength(q) for q in text]
    gap = min((n * .94 - sum(w)) / max(1, len(text) - 1), h * .9) if len(text) > 1 else 0
    x = (n - sum(w) - gap * (len(text) - 1)) / 2
    for q, v in zip(text, w):
        d.text((x + v / 2, h * .5), q, font=f, fill=c + (255,), anchor="mm")
        x += v + gap
    a = np.array(im)
    a[..., 3] = (a[..., 3] * (.82 + .18 * np.clip((T.noise(256, 24, 5, 3)[np.arange(h) % 256][:, np.arange(n) % 256] - .12) / .2, 0, 1))).astype(np.uint8)
    return a


def word(S, text, fg="#f3e6c4", ratio=1.0):
    if not text:
        return None
    k = "tn_txt_" + "".join(c if c.isalnum() else "_" for c in str(text).lower())[:24] + "_" + fg[1:].lower() + f"_{int(ratio * 10)}"
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, tex_word, str(text), fg, ratio), 1.0, .5, alpha=.995)
    return k


def _set(S, R, at, yaw, node, paints, parent=None, dx=None):
    if parent and dx is not None:
        at = (dx, 0, 0)
    F.put(S, R, at, yaw, node, paints, parent if dx is not None else None)
    return F.meta(R)


def steam_loco(S, at=(0, 0, 0), yaw=0, node=None, color="#1f4a2e", lining="#d9a441", number="7", front="buffers", bell=None, wheels="#7d2420", beam="#a8322a", cab=None):
    """steam engine with a separate tender, 10.6 m, 2-6-0. front: buffers, pilot (wedge of iron bars and one big lamp). Parts: w0..w2 (r .78) and p0 (r .42) spin on z; rod_l rod_r, con_l con_r, head_l head_r move as rod_pose(angle, node) says,
    run_keys(metres, t0, t1, node) writes all keys for a run; smokedoor rot y 0..-110, firedoor rot y 0..-100, regulator rot x 0..-40, brake rot z 0..18, bell (front='pilot') rot z -30..30"""
    mats(S)
    bell = front == "pilot" if bell is None else bell
    R = F.keep(("steam", front, bool(number), bell), _steam, front, number, bell)
    P = _paints(S, color)
    P.update(LINE=F.plain(S, "line_" + lining[1:], lining, .35, .3), RED=F.plain(S, "beam_" + beam[1:], beam, .45), CAB=F.boards(S, cab, .35, 1.1) if cab else P["PAINT"], WHEEL=H.coat(S, wheels), ROOF=black(S, .2), CABIN=F.plain(S, "cabin_c9b68e", "#c9b68e", .7))
    if number:
        P.update(NUM=word(S, number, "#f6e7bf", 2.3), NUM2=word(S, number, "#7a1f1a", 1.3))
    return _set(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 3. tender
def _heap_mesh(L, w, h, seed=3, cell=.18, flat=.55):
    """a heap in a box: high in the middle, noise all over; foot at y = 0"""
    x, z = np.linspace(-L / 2, L / 2, max(6, int(L / cell))), np.linspace(-w / 2, w / 2, max(6, int(w / cell)))
    X, Z = np.meshgrid(x, z, indexing="ij")
    e = np.minimum(1 - np.abs(X) / (L / 2), 1) * L / 2, np.minimum(1 - np.abs(Z) / (w / 2), 1) * w / 2
    d = np.clip(np.minimum(*e) / (min(L, w) / 2 * flat), 0, 1)
    Y = h * (.25 + .75 * np.sin(d * PI / 2)) * (.86 + .28 * vnoise(X + 9, Z + 4, .9, seed)) + .05 * (vnoise(X, Z, .16, seed + 1) - .5)
    return _up(sheet(np.stack([X, Y, Z], 2))), X, Y, Z


def _lumps(R, x0, x1, half, y, h, mat, seed=3, size=.085, part=None, count=60):
    """a heap of faceted lumps between x0 and x1"""
    m, X, Y, Z = _heap_mesh(x1 - x0, half * 2, h, seed)
    c = (x0 + x1) / 2
    R.add(m, mat, (c, y, 0), part=part)
    rg = np.random.default_rng(seed)
    n = int(count * (x1 - x0) * half * 2)
    i, j = rg.integers(1, X.shape[0] - 1, n), rg.integers(1, X.shape[1] - 1, n)
    P = np.c_[X[i, j], Y[i, j], Z[i, j]] + rg.uniform(-.09, .09, (n, 3)) * [1, .1, 1] + [c, y, 0]
    P[:, 0] = np.clip(P[:, 0], x0 + .08, x1 - .08)
    P[:, 2] = np.clip(P[:, 2], -half + .08, half - .08)
    for a in range(3):
        q = P[a::3]
        R.add(many(_stone(seed + a), [(tuple(v), tuple(rg.uniform(0, 360, 3)), float(rg.uniform(.5, 1.35) * size)) for v in q]).flat(), mat, part=part)


def _tender(coal, number):
    R = Rig()
    A = R.add
    x0, x1, half = -2.95, 3.0, 1.32
    y0, y1 = 1.62, 2.98
    for s in (-1, 1):
        A(bx(x0, x1, 1.24, 1.56, s * .62, s * .66, .006), "BLACK")
        A(bx(x0, x1, 1.40, 1.60, s * 1.24, s * 1.34, .01), "BLACK")
        A(bx(x0 + .05, x1 - .75, y0, y1, s * half - .015, s * half + .015, .006), "PAINT")
        A(tube([(x0 + .05, y1, s * half), (x1 - .75, y1, s * half)], .022, 7), "fg_brass")
        for x in np.linspace(x0 + .10, x1 - .80, 6):
            A(nuts([(x, y, s * (half + .017)) for y in np.arange(y0 + .06, y1, .10)], .010, (90 * s, 0, 0)), "PAINT")
        A(nuts([(x, y, s * (half + .017)) for x in np.arange(x0 + .1, x1 - .75, .10) for y in (y0 + .05, y1 - .07)], .010, (90 * s, 0, 0)), "PAINT")
        _box_line(R, x0 + .25, x1 - .95, y0 + .20, y1 - .22, s * (half + .014), s, rr=.14)
        A(bx(-1.05, -.25, .82, 1.22, s * .80, s * 1.22, .025), "BLACK")             # tool box under the frame
        for k in range(3):
            A(bx(x1 - .55, x1 - .20, 1.62 - k * .37, 1.65 - k * .37, s * 1.02, s * 1.36, .006), "ha_checker")
        for x in (x1 - .56, x1 - .19):
            A(strut((x, 1.62, s * 1.10), (x, .86, s * 1.18), .02, .06), "BLACK")
        A(rod((x1 - .72, 1.7, s * (half + .05)), (x1 - .72, 2.92, s * (half + .05)), .016, 7), "ha_bright")
        if number:
            R.add(_label(1.0, .55), "NUM", (.0, 2.32, s * (half + .020)), (0, 0 if s > 0 else 180, 0))
    A(bx(x0, x1, 1.56, y0, -1.34, 1.34, .008), "BLACK")
    A(bx(x0 + .04, x0 + .07, y0, y1, -half, half, .006), "PAINT")
    A(bx(x0 + .06, .20, y0, y1 - .32, -half + .02, half - .02, .01), "PAINT")     # water tank behind, coal space in front
    A(bx(.18, .22, y0, y1 + .22, -half + .02, half - .02, .006), "PAINT")
    A(bx(x1 - .80, x1 - .74, y0, y1 - .1, -half, half, .006), "PAINT")
    A(bx(x1 - .82, x1 - .72, 1.62, 2.30, -.36, .36, .01), "BLACK")
    A(bx(.2, x1 - .78, y0, y0 + .5, -half + .02, half - .02, .0), "BLACK")
    A(cyl(.26, .16, None, 24), "PAINT", (x0 + .70, y1 - .32, 0))
    A(cyl(.285, .03, None, 24), "BLACK", (x0 + .70, y1 - .16, 0))
    A(tube(W.crv([(x0 + .55, y1 - .13, 0), (x0 + .70, y1 - .06, 0), (x0 + .85, y1 - .13, 0)], 4), .012, 6), "ha_steel")
    if coal > 0:
        _lumps(R, .24, x1 - .80, half - .03, y0 + .48, .55 + .75 * coal, "tn_coal", 5, .085, count=52)
        _lumps(R, x1 - .85, x1 - .45, .34, y0 - .01, .10, "tn_coal", 8, .06, count=40)
    F.ladder(R, (x0 - .02, 1.0, .85), (x0 - .02, y1 + .05, .85), .36, .014)
    A(tube(W.crv([(x0 - .02, y1 + .05, .67), (x0 + .02, y1 + .30, .67), (x0 + .20, y1 + .30, .67), (x0 + .22, y1, .67)], 4), .014, 6), "ha_steel")
    A(bx(x0 - .10, x0, 1.10, 1.60, -1.25, 1.25, .012), "RED")
    back = x0 - .10 + _buffers(R, x0 - .10, -1)
    front = x1 + .03 + _buffers(R, x1 + .03, 1, kind="knuckle")
    A(bx(x1 - .02, x1 + .45, 1.735, 1.76, -1.05, 1.05, .006), "ha_checker")      # plate over the gap to the engine
    _bogie(R, "bg0", 1.55, 1.75, .46, 0)
    _bogie(R, "bg1", -1.55, 1.75, .46, 2)
    A(rod((x0 + .35, 2.0, half + .04), (x0 + .35, 2.0, half + .30), .014, 6), "ha_steel")
    _lampbox(R, (x0 - .02, y1 + .10, -.55), .09, -1, lens="fg_redlamp")
    R.meta = dict(length=round(front - back, 2), front=round(front, 2), back=round(back, 2), width=2.7, height=3.6, wheel_r=.46, wheels=["w0", "w1", "w2", "w3"], floor=1.62, coal=(1.2, y0 + 1.2, 0.0), filler=(x0 + .70, y1 - .13, 0.0))
    return F.ground_uv(R)


def tender(S, at=(0, 0, 0), yaw=0, node=None, color="#1f4a2e", lining="#d9a441", text="7", coal=.8, parent=None, dx=None):
    """coal and water wagon behind the engine, 7 m; coal 0..1. Parts: bg0 bg1 turn on y (bogies), w0..w3 spin on z (r .46). parent='loco', dx=... hangs it on the engine's node"""
    mats(S)
    R = F.keep(("tender", round(coal, 1), bool(text)), _tender, coal, text)
    P = _paints(S, color)
    P.update(LINE=F.plain(S, "line_" + lining[1:], lining, .35, .3), RED=F.plain(S, "beam_a8322a", "#a8322a", .45))
    if text:
        P["NUM"] = word(S, text, "#f1dfae", 1.82)
    return _set(S, R, at, yaw, node, P, parent, dx)


# ---------------------------------------------------------------- 4. passenger coach
def _under(R, x0, x1, y=1.12, half=1.30, truss=True):
    """steel underframe: sills, cross members, truss rods, tanks, battery box, brake cylinder"""
    for s in (-1, 1):
        R.add(bx(x0, x1, y, y + .20, s * half - .03, s * half + .03, .008), "BLACK")
        R.add(bx(x0, x1, y, y + .22, s * .50 - .02, s * .50 + .02, .006), "BLACK")
        if truss:
            a, b = x0 + (x1 - x0) * .30, x1 - (x1 - x0) * .30
            R.add(tube([(x0 + (x1 - x0) * .20, y, s * .95), (a, y - .42, s * .95), (b, y - .42, s * .95), (x1 - (x1 - x0) * .20, y, s * .95)], .022, 7), "BLACK")
            for x in (a, b):
                R.add(strut((x, y, s * .95), (x, y - .42, s * .95), .05, .06), "BLACK")
    for x in F.rows(max(3, int((x1 - x0) / 1.3)), x0, x1):
        R.add(bx(x - .03, x + .03, y + .02, y + .18, -half, half, .004), "BLACK")


def _coach(cls, lit, text):
    R = Rig()
    A = R.add
    L, half, y0, y1 = 17.6, 1.40, 1.24, 3.30
    x0, x1 = -L / 2, L / 2
    rise, fl = .62, 1.36
    V = 1.15                                                      # length of the entrance at each end
    n = 9 if cls == "saloon" else 7
    X = F.rows(n, x0 + V, x1 - V)
    pw = (x1 - x0 - 2 * V) / n
    ww = pw - (.42 if cls == "saloon" else .74)
    wy0, wy1 = 2.10, 2.98
    doors = [(x0 + V / 2 + .10, "door" if False else None), (x1 - V / 2 - .10, "door")]
    for s in (-1, 1):
        w = Wall(R, (0, 0, s * half), 0 if s > 0 else 180)
        holes = []
        for x in X:
            holes.append(F.window(w, x * s, wy0, ww, wy1 - wy0, frame="WOOD", glass="fg_glass", panes=(1, 1), deep=.035, fr=.045, bar=.02))
            w.add(bx(x * s - ww / 2, x * s + ww / 2, wy1 - .19, wy1 - .165, -.05, -.015, .004), "WOOD")
            w.add(F.ring(rect(x * s - ww / 2 - .015, x * s + ww / 2 + .015, wy0 - .015, wy1 + .015, .03, 3), .012).move((0, 0, .008)), "LINE")
        for x, part in doors:
            nm = (part if s > 0 else part + "2") if part else None
            holes.append(F.door(w, x * s, fl - .06, .82, 1.86, "PAINT", "WOOD", part=nm, deep=.03, panels=1, lite=(.46, .88, 1.60), hinge=-1 if s > 0 else 1))
            for e in (-.52, .52):
                w.add(rod((x * s + e, fl + .12, .07), (x * s + e, fl + 1.35, .07), .016, 7), "fg_brass")
                for y in (fl + .14, fl + 1.33):
                    w.add(rod((x * s + e, y, 0), (x * s + e, y, .07), .012, 6), "fg_brass")
            for k, (y, d) in enumerate(((.96, .20), (.62, .30))):
                w.add(bx(x * s - .38, x * s + .38, y, y + .03, .0, d, .006), "ha_checker")
                for e in (-.36, .36):
                    w.add(strut((x * s + e, y + .02, .02), (x * s + e, 1.24, .02), .02, .05), "BLACK")
        out = rect(x0, x1, y0, y1)
        A(holed(out, [h * [s, 1] for h in holes], .045).move((0, 0, s * half)), "PAINT")
        A(holed(out, [h * [s, 1] for h in holes], .012).move((0, 0, s * (half - .030))), "PANEL")
        for a, b, c in ((y0, y0 + .035, .022), (2.00, 2.045, .018), (y1 - .10, y1 - .06, .018)):      # mouldings that run the whole length, broken at the doors
            xs = sorted([x0] + [q for x, _ in doors for q in (x - .48, x + .48)] + [x1])
            for i in range(0, len(xs), 2):
                w.add(bx(min(xs[i] * s, xs[i + 1] * s), max(xs[i] * s, xs[i + 1] * s), a, b, .02, .02 + c, .006), "PAINT2")
        for x in X:                                               # lower panels
            w.add(F.ring(rect(x * s - pw / 2 + .10, x * s + pw / 2 - .10, y0 + .16, 1.90, .07, 4), .009).move((0, 0, .024)), "LINE")
            for e in (-1, 1):
                w.add(bx(x * s + e * pw / 2 - .02, x * s + e * pw / 2 + .02, y0 + .04, y1 - .1, .02, .032, .004), "PAINT2") if e > 0 else None
        if text:
            R.add(_label(3.4, .19), "WORD", (0, 3.14, s * (half + .030)), (0, 0 if s > 0 else 180, 0))
        # inside: seats, racks, lamps
    hd = [rect(-.36, .36, fl, fl + 1.95, .06, 3)]
    for x, d in ((x0, -1), (x1, 1)):
        A(holed(_end_wall(half, y0, y1 - .02, rise - .04, .05), hd, .05).move((x, 0, 0), (0, 90, 0)), "PAINT")
        A(holed(rect(-.37, .37, fl, fl + 1.95), [rect(-.24, .24, fl + 1.0, fl + 1.75, .05, 3)], .04).move((x - d * .02, 0, 0), (0, 90, 0)), "PANEL")
        A(bx(x - .004 + d * 0, x + .004, fl + 1.0, fl + 1.75, -.24, .24, 0), "fg_glass", shadow=False)
        for s in (-1, 1):                                         # folding gangway
            for k in range(7):
                q = x + d * (.05 + k * .055)
                w_ = .47 - .025 * (k % 2)
                A(bx(q - .024, q + .024, fl - .02, fl + 2.10, s * w_ - .02, s * w_ + .02, .004), "ha_rubber")
        for k in range(7):
            q = x + d * (.05 + k * .055)
            A(bx(q - .024, q + .024, fl + 2.06, fl + 2.12, -.47, .47, .004), "ha_rubber")
        A(holed(rect(-.54, .54, fl - .06, fl + 2.18, .06, 3), [rect(-.42, .42, fl, fl + 2.06, .05, 3)], .03).move((x + d * .44, 0, 0), (0, 90, 0)), "BLACK")
        A(bx(min(x, x + d * .44), max(x, x + d * .44), fl - .06, fl - .02, -.42, .42, .004), "ha_checker")
        _hose(R, x + d * .02, 1.26, -.60, d)
        for s in (-1, 1):
            A(rod((x + d * .05, 1.5, s * 1.18), (x + d * .05, 3.1, s * 1.18), .014, 6), "BLACK")
            _lampbox(R, (x + d * .10, 3.05, s * 1.02), .07, d, lens="fg_redlamp" if d < 0 else "fg_lens")
    A(bx(x0, x1, fl - .06, fl, -half, half, .004), "PANEL")
    A(bx(x0 + .05, x1 - .05, y0 - .02, fl - .06, -half + .04, half - .04, .0), "BLACK")
    A(_roof(x0 - .05, x1 + .05, half, y1 - .02, rise, .04, 26, .05), "ROOF")
    A(_roof(x0 + .02, x1 - .02, half - .06, y1 - .06, rise - .06, .02, 18), "CEIL")
    yr = lambda z: _roof_y(z, half, y1 - .02, rise, .05)
    for s in (-1, 1):
        A(tube([(x0, y1 + .02, s * (half + .05)), (x1, y1 + .02, s * (half + .05))], .018, 6), "ROOF")
        for x in F.rows(6, x0 + .6, x1 - .6):
            A(lathe([(.13, -.06), (.12, .02), (.07, .05), (.07, .12), (.15, .14), (.14, .19), (.001, .22)], 16), "ROOF", (x + s * .4, yr(.62), s * .62))
    for x in F.rows(8, x0, x1):
        A(_roof(x - .02, x + .02, half, y1 + .006, rise, .04, 22, .05), "ROOF")
    for i, x in enumerate(X):
        z0, z1 = .50, 1.33
        if cls == "saloon":
            for s in (-1, 1):                                     # benches face to face, one bay per window
                for e in (-1, 1):
                    bxk = x + e * (pw / 2 - .02)
                    A(pebble(.42, .15, z1 - z0, 6), "SEAT", (bxk - e * .26, fl + .42, s * (z0 + z1) / 2))
                    A(pebble(.13, .66, z1 - z0, 5), "SEAT", (bxk - e * .06, fl + .80, s * (z0 + z1) / 2), (0, 0, e * -5))
                    A(bx(bxk - .45 if e > 0 else bxk + .03, bxk - .03 if e > 0 else bxk + .45, fl, fl + .35, s * (z0 + .04), s * (z1 - .02), .01), "PANEL")
                    A(bx(bxk - .035, bxk + .035, fl + .4, fl + 1.20, s * (z0 - .01), s * (z0 + .03), .015), "WOOD")
                    A(sphere(.045, 10, 7), "fg_brass", (bxk, fl + 1.24, s * (z0 + .01)))
        else:
            for s in (-1, 1):
                for e in (-1, 1):
                    bxk = x + e * (pw / 2 - .04)
                    A(pebble(.52, .18, 1.02, 6), "SEAT", (bxk - e * .30, fl + .42, s * .72))
                    A(pebble(.15, .80, 1.02, 5), "SEAT", (bxk - e * .08, fl + .88, s * .72), (0, 0, e * -6))
                    A(bx(min(bxk - e * .54, bxk), max(bxk - e * .54, bxk), fl, fl + .34, s * .24, s * 1.22, .01), "PANEL")
        for s in (-1, 1):                                         # luggage rack: brass rods, a net, a suitcase now and then
            for q in (1.02, 1.20):
                A(tube([(x - pw / 2 + .05, 3.02 + (1.2 - q) * .3, s * q), (x + pw / 2 - .05, 3.02 + (1.2 - q) * .3, s * q)], .012, 6), "fg_brass")
            A(sheet(np.array([[(x + u * (pw / 2 - .06), 3.03 - .05 * math.sin(v * PI), s * (1.02 + .32 * v)) for u in (-1, 0, 1)] for v in np.linspace(0, 1, 5)])), "tn_net")
            for u in (-1, 1):
                A(tube(W.crv([(x + u * pw * .46, 2.86, s * 1.36), (x + u * pw * .46, 2.92, s * 1.10), (x + u * pw * .46, 3.08, s * 1.0)], 4), .013, 6), "fg_brass")
            if (i * 3 + (s > 0)) % 4 == 1:
                c = x + .22
                A(box(.62, .20, .30, .03), "fg_leather", (c, 3.03, s * 1.18))
                for e in (-.18, .18):
                    A(box(.035, .205, .305, .004), "ha_dash", (c + e, 3.03, s * 1.18))
        yl = yr(0) - .07
        A(rod((x, yl, 0), (x, yl - .22, 0), .012, 6), "fg_brass")
        A(lathe([(.02, 0), (.075, -.02), (.10, -.09), (.085, -.17), (.04, -.21), (.001, -.215)][::-1], 16), "fg_lens" if lit else "fg_white", (x, yl - .20, 0))
        A(lathe([(.001, .02), (.09, .0), (.11, -.02), (.02, -.02)][::-1], 16), "fg_brass", (x, yl - .20, 0))
        if cls != "saloon" and i:                                 # walls between the compartments
            A(holed(np.array([(-half + .05, fl), (half - .05, fl), (half - .05, y1), (0, yr(0) - .08), (-half + .05, y1)]), [rect(-.32, .32, fl, fl + 1.95)], .035).move((x - pw / 2, 0, 0), (0, 90, 0)), "PANEL")
    for x, d in ((x0 + V, 1), (x1 - V, -1)):
        A(holed(np.array([(-half + .05, fl), (half - .05, fl), (half - .05, y1), (0, yr(0) - .08), (-half + .05, y1)]), [rect(-.34, .34, fl, fl + 1.95)], .04).move((x, 0, 0), (0, 90, 0)), "PANEL")
    A(bx(x0 + .1, x1 - .1, fl, fl + .012, -.40, .40, 0), "SEAT")
    _under(R, x0 + .02, x1 - .02, 1.04, 1.30)
    A(xc(.24, 1.7, 22), "BLACK", (1.9, .82, .72))
    A(xc(.17, 1.0, 18), "BLACK", (-1.9, .86, -.78))
    for s in (-1, 1):
        A(bx(-1.35, .15, .66, 1.05, s * .72, s * 1.14, .03), "BLACK")
        for k in range(3):
            A(bx(-1.28 + k * .49, -.86 + k * .49, .71, 1.0, s * 1.14, s * 1.155, .01), "RUSTY")
    A(bx(x0 - .06, x0, 1.06, 1.36, -1.28, 1.28, .01), "BLACK")
    A(bx(x1, x1 + .06, 1.06, 1.36, -1.28, 1.28, .01), "BLACK")
    f = x1 + .06 + _buffers(R, x1 + .06, 1)
    b = x0 - .06 + _buffers(R, x0 - .06, -1)
    _bogie(R, "bg0", 6.1, 2.4, .46, 0)
    _bogie(R, "bg1", -6.1, 2.4, .46, 2)
    if lit:
        R.lamps = [(x, 3.2, 0) for x in (-5.5, 0, 5.5)]
    R.meta = dict(length=round(f - b, 2), front=round(f, 2), back=round(b, 2), width=2.9, height=round(yr(0) + .1, 2), wheel_r=.46, wheels=["w0", "w1", "w2", "w3"], floor=fl, seats=[(round(float(x + e * (pw / 2 - .32)), 2), fl + .52, s * .92) for x in X for e in (-1, 1) for s in (-1, 1)][:36],
                  aisle=[(round(float(x), 2), fl, 0.0) for x in X], door=(doors[1][0], fl, half), step=(doors[1][0], 0.0, half + .6))
    return F.ground_uv(R)


def coach(S, at=(0, 0, 0), yaw=0, node=None, color="#7a1f24", lining="#e2b85a", text=None, lit=False, cls="saloon", roof="#5b5a5e", seat="#7a2430", parent=None, dx=None):
    """passenger carriage, 18.8 m, real seats, racks and lamps behind the glass. cls: saloon (open, face-to-face benches), compartment (walls between). lit=True: warm light inside.
    Parts: door (right side, front end) and door2 (left) rot y 0..95 and 0..-95, bg0 bg1 turn on y, w0..w3 spin on z (r .46). text: letters over the windows"""
    mats(S)
    R = F.keep(("coach", cls, lit, bool(text)), _coach, cls, lit, text)
    P = _paints(S, color, H._tone(color, .72))
    P.update(LINE=F.plain(S, "line_" + lining[1:], lining, .35, .3), WOOD=F.plain(S, "trim_6b3d22", "#6b3d22", .4), PANEL="tn_panel_lit" if lit else "tn_panel", CEIL="tn_ceiling_lit" if lit else "tn_ceiling", ROOF=F.iron(S, roof, .15), SEAT=F.plain(S, "plush_" + seat[1:], seat, .95))
    if text:
        P["WORD"] = word(S, text, lining, 18)
    M = _set(S, R, at, yaw, node, P, parent, dx)
    if lit and not node:
        a = math.radians(yaw)
        for x, y, z in R.lamps:
            S.lamp((at[0] + x * math.cos(a), at[1] + y, at[-1] - x * math.sin(a)), "#ffc27a", 5.0, 5.0)
    return M


# ---------------------------------------------------------------- 5. goods wagons
def _goods_base(R, L, half=1.35, y=1.16, r=.46, axles=2, deck=True, base=None):
    """underframe on two axles (short wagons) or two bogies: sills, axle guards, springs, brake lever with its rack, buffers. Returns front and back"""
    x1 = L / 2
    for s in (-1, 1):
        R.add(bx(-x1, x1, y, y + .22, s * (half - .10) - .035, s * (half - .10) + .035, .008), "BLACK")
        R.add(bx(-x1, x1, y, y + .22, s * .42 - .03, s * .42 + .03, .008), "BLACK")
    for x in F.rows(max(4, int(L / 1.1)), -x1, x1):
        R.add(bx(x - .04, x + .04, y + .01, y + .20, -half + .1, half - .1, .006), "BLACK")
    for d in (-1, 1):
        R.add(bx(min(d * x1, d * (x1 + .10)), max(d * x1, d * (x1 + .10)), y - .02, y + .30, -half + .05, half - .05, .012), "BLACK")
        _hose(R, d * (x1 + .10), y + .10, -.45 * d, d)
    if axles == 2:
        base = base or L * .56
        for k, x in enumerate((base / 2, -base / 2)):
            _wheelset(R, f"w{k}", x, r)
            for s in (-1, 1):
                z = s * (HALF + .20)
                R.add(holed([(x - .52, y + .02), (x - .20, RT + r - .20), (x + .20, RT + r - .20), (x + .52, y + .02)][::-1], [rect(x - .115, x + .115, RT + r - .14, RT + r + .26)], .03).move((0, 0, z)), "BLACK")
                _box_spring(R, x, RT + r, z, s)
        wh = ["w0", "w1"]
    else:
        _bogie(R, "bg0", x1 - 1.75, 1.8, r, 0, "cast")
        _bogie(R, "bg1", -x1 + 1.75, 1.8, r, 2, "cast")
        wh = ["w0", "w1", "w2", "w3"]
    s = 1                                                         # brake lever with its toothed guard, rods and blocks
    R.own("lever", (-.35, RT + .72, half - .02))
    R.add(tube([(-.35, RT + .72, half - .02), (.55, RT + .80, half), (1.25, RT + 1.0, half + .02)], [.022, .020, .024], 7), "ha_steel", part="lever")
    R.add(strut((1.02, RT + .52, half + .01), (1.02, y + .10, half + .01), .012, .07), "BLACK")
    R.add(strut((-.35, RT + .60, half - .02), (-.35, y + .1, half - .06), .05, .05), "BLACK")
    R.add(rod((-.35, RT + .70, -half + .2), (-.35, RT + .70, half), .026, 8), "BLACK")
    R.add(xc(.13, .5, 16), "BLACK", (.75, y - .16, -.35))
    if axles == 2:
        for x in (base / 2, -base / 2):
            for q in (-1, 1):
                g = -1 if x > 0 else 1
                R.add(bx(x + g * (r + .015), x + g * (r + .08), RT + r - .17, RT + r + .13, q * (HALF + .035) - .045, q * (HALF + .035) + .045, .015), "RUSTY")
                R.add(strut((x + g * (r + .06), RT + r + .1, q * (HALF + .035)), (x + g * (r + .10), y + .05, q * (HALF + .035)), .03, .04), "BLACK")
    f = x1 + .10 + _buffers(R, x1 + .10, 1, y=y + .14)
    b = -x1 - .10 + _buffers(R, -x1 - .10, -1, y=y + .14)
    if deck:
        R.add(bx(-x1, x1, y + .22, y + .28, -half, half, .008), "ha_deck")
    return dict(length=round(f - b, 2), front=round(f, 2), back=round(b, 2), width=round(half * 2, 2), wheel_r=r, wheels=wh, floor=round(y + .28, 2))


def _boards(R, x0, x1, y0, y1, z, s, mat="BODY", n=None, th=.035, part=None, gap=.012):
    """horizontal boards on a side"""
    n = n or max(2, int(round((y1 - y0) / .17)))
    h = (y1 - y0) / n
    for k in range(n):
        R.add(bx(x0, x1, y0 + k * h + gap / 2, y0 + (k + 1) * h - gap / 2, z - th / 2, z + th / 2, .007), mat, part=part)
    R.add(bx(x0 + .005, x1 - .005, y0 + .01, y1 - .01, z - s * th * .30 - .004, z - s * th * .30 + .004, 0), "ha_gap", part=part)


def _boxcar(text):
    R = Rig()
    A = R.add
    L, half = 9.0, 1.36
    M = _goods_base(R, L, axles=4)
    fl, x1, y1 = M["floor"], L / 2, 3.42
    rise = .42
    dw = 1.0                                                      # half the door opening
    for s in (-1, 1):
        z = s * half
        for a, b in ((-x1, -dw), (dw, x1)):
            _boards(R, a, b, fl, y1, z, s)
            _boards(R, a, b, fl, y1, z - s * .05, -s, "ha_crate", th=.02)
            for x in np.linspace(a + .04, b - .04, 4):
                A(bx(x - .045, x + .045, fl - .10, y1 + .02, z + s * .018, z + s * .055, .008), "BLACK")
                A(nuts([(x, y, z + s * .057) for y in np.arange(fl + .1, y1, .28)], .016, (90 * s, 0, 0)), "ha_steel")
            c = [(a + .08, fl + .05), (b - .08, y1 - .05)] if (a < 0) else [(b - .08, fl + .05), (a + .08, y1 - .05)]
            A(strut((*c[0], z + s * .034), (*c[1], z + s * .034), .03, .075), "BLACK")
        n = "door" if s > 0 else "door2"
        zz = z + s * .095
        R.own(n, (0, fl, zz))
        for k in range(8):                                        # sliding door: upright boards, a frame, a handle and a hasp
            xx = -dw - .06 + k * (2 * dw + .12) / 8
            A(bx(xx + .006, xx + (2 * dw + .12) / 8 - .006, fl + .02, y1 - .06, zz - .018, zz + .018, .006), "BODY2", part=n)
        A(bx(-dw - .05, dw + .05, fl + .03, y1 - .07, zz - s * .012 - .003, zz - s * .012 + .003, 0), "ha_gap", part=n)
        for y in (fl + .12, (fl + y1) / 2, y1 - .16):
            A(bx(-dw - .06, dw + .06, y - .05, y + .05, zz + s * .018, zz + s * .045, .008), "BLACK", part=n)
        for x in (-dw - .02, dw + .02):
            A(bx(x - .045, x + .045, fl + .02, y1 - .06, zz + s * .018, zz + s * .045, .008), "BLACK", part=n)
        A(tube(W.crv([(dw - .22, fl + .9, zz + s * .02), (dw - .22, fl + .95, zz + s * .08), (dw - .22, fl + 1.2, zz + s * .08), (dw - .22, fl + 1.25, zz + s * .02)], 4), .013, 6), "ha_steel", part=n)
        for x in (-dw * .7, dw * .7):
            A(zc(.075, .035, 16), "ha_steel", (x, y1 + .0, zz + s * .01), part=n)
            A(bx(x - .03, x + .03, y1 - .16, y1 + .03, zz + s * .02, zz + s * .035, .004), "BLACK", part=n)
        A(bx(-dw - .15, 3 * dw + .25, y1 - .085, y1 - .070, z + s * .02, z + s * .13, .004), "ha_steel")
        A(bx(-dw - .15, 3 * dw + .25, fl - .02, fl + .015, z + s * .02, z + s * .13, .004), "ha_steel")
        if text:
            R.add(_label(2.0, .50), "WORD", (-2.75, 2.75, z + s * .060), (0, 0 if s > 0 else 180, 0))
    for x, d in ((-x1, -1), (x1, 1)):
        n_ = 12
        for k in range(n_):                                       # end walls with upright boards under the roof arc
            a, b = -half + k * 2 * half / n_, -half + (k + 1) * 2 * half / n_
            h = min(_roof_y(a, half, y1, rise, .06), _roof_y(b, half, y1, rise, .06)) - .03
            A(bx(x - .018, x + .018, fl, h, a + .005, b - .005, .006), "BODY")
        A(bx(x - .004, x + .004, fl, y1, -half, half, 0), "ha_gap")
        for z in (-.62, .62):
            A(bx(min(x, x + d * .09), max(x, x + d * .09), fl - .1, _roof_y(z, half, y1, rise, .06) - .02, z - .05, z + .05, .01), "BLACK")
        F.ladder(R, (x + d * .10, fl - .10, -1.08), (x + d * .10, y1 + .25, -1.08), .38, .014) if d < 0 else None
    A(_roof(-x1 - .08, x1 + .08, half, y1, rise, .035, 22, .10), "ROOF")
    for x in F.rows(7, -x1, x1):
        A(_roof(x - .025, x + .025, half, y1 + .012, rise, .03, 18, .10), "ROOF")
    A(bx(-x1 - .05, x1 + .05, y1 + rise + .05, y1 + rise + .085, -.24, .24, .008), "ha_deck")
    for x in F.rows(6, -x1, x1):
        A(bx(x - .03, x + .03, y1 + rise - .06, y1 + rise + .05, -.20, .20, .006), "BLACK")
    M.update(height=round(y1 + rise + .1, 2), door=dict(part="door", slide=(2 * dw + .1, 0, 0)), opening=(0.0, fl, half))
    R.meta = M
    return F.ground_uv(R)


def boxcar(S, at=(0, 0, 0), yaw=0, node=None, color="#8b3a2b", door_color=None, text=None, parent=None, dx=None):
    """planked goods van on two bogies, 10.3 m. Parts: door (right) and door2 (left) slide: pos x from their place +2.1; lever rot z 0..-14; bg0 bg1 on y, w0..w3 on z (r .46)"""
    mats(S)
    R = F.keep(("boxcar", bool(text)), _boxcar, text)
    P = _paints(S, color)
    P.update(BODY=F.boards(S, color, .5, 1.1), BODY2=F.boards(S, door_color or H._tone(color, .86), .6, 1.1), ROOF=F.iron(S, "#6a6460", .45))
    if text:
        P["WORD"] = word(S, text, "#efe6d2", 4)
    return _set(S, R, at, yaw, node, P, parent, dx)


def _flat(load):
    R = Rig()
    A = R.add
    L, half = 10.6, 1.35
    M = _goods_base(R, L, axles=4)
    fl, x1 = M["floor"], L / 2
    X = np.linspace(-x1 + .5, x1 - .5, 6)
    for s in (-1, 1):
        for x in X:                                               # stake pockets, tall stakes when it carries logs or pipes
            A(bx(x - .07, x + .07, fl - .28, fl - .04, s * half, s * (half + .09), .01), "BLACK")
            if load in ("logs", "pipes"):
                A(bx(x - .045, x + .045, fl - .26, fl + 1.35, s * half + s * .01, s * half + s * .08, .01), "ha_steel")
        A(bx(-x1, x1, fl - .05, fl + .03, s * half - .02, s * half + .02, .006), "BLACK")
    rg = np.random.default_rng(4)
    if load == "logs":
        S_ = [(.36, [-.84, 0, .84]), (1.0, [-.45, .42]), ]
        k = 0
        for y, zs in ((.35, (-.92, -.30, .33, .95)), (.88, (-.62, .02, .64)), (1.40, (-.30, .32))):
            for z in zs:
                r = .29 + .05 * rg.random()
                k += 1
                ln = 9.6 - .7 * rg.random()
                g = W.log(ln, r, k)
                for m, mt in g if isinstance(g, list) else []:
                    A(m, mt)
                if not isinstance(g, list):
                    A(xc(r, ln, 20, r * .92), "BARK", (rg.uniform(-.2, .2), fl + y, z), (rg.uniform(0, 360), 0, 0))
                    for d in (-1, 1):
                        A(W.xlathe([(r * (.985 if d < 0 else .905), 0), (.001, .004)], 20).move(rot=(0, 0 if d > 0 else 180, 0)), "ENDS", (d * (ln / 2 + .004), fl + y, z))
        for x in (-3.0, 0, 3.0):
            A(tube(W.crv([(x, fl + .05, -half), (x, fl + 1.1, -1.20), (x, fl + 1.72, -.35), (x, fl + 1.74, .35), (x, fl + 1.1, 1.2), (x, fl + .05, half)], 6), .016, 6), "ha_steel")
    elif load == "pipes":
        for y, zs in ((.30, (-1.02, -.51, 0, .51, 1.02)), (.74, (-.76, -.25, .26, .77)), (1.18, (-.51, 0, .51))):
            for z in zs:
                P = [(.255, -4.8), (.255, 4.8), (.215, 4.8), (.215, -4.8), (.255, -4.8)]
                A(W.xlathe(P, 24), "PIPE", (0, fl + y, z))
        for x in (-3.6, 0, 3.6):
            A(bx(x - .06, x + .06, fl, fl + .05, -1.3, 1.3, .008), "ha_deck")
            A(tube(W.crv([(x, fl + .05, -half), (x, fl + .9, -1.22), (x, fl + 1.44, -.52), (x, fl + 1.44, .52), (x, fl + .9, 1.22), (x, fl + .05, half)], 6), .016, 6), "ha_steel")
    elif load == "crates":
        for x, z, w, h, d in ((-4.0, 0, 1.7, 1.5, 2.1), (-2.0, .35, 1.4, 1.1, 1.4), (-2.1, -.8, 1.0, .8, .8), (-.2, 0, 1.6, 1.7, 2.2), (1.7, -.45, 1.5, 1.2, 1.3), (1.6, .75, 1.0, .9, .9), (3.7, 0, 2.0, 1.4, 2.2)):
            _case(R, (x, fl, z), w, h, d)
        for x in (-4.0, -.2, 3.7):
            t = 1.52 if x < -1 else 1.72 if x < 1 else 1.42
            A(tube([(x + .3, fl, -half), (x + .3, fl + t, -1.12), (x + .3, fl + t, 1.12), (x + .3, fl, half)], .014, 6), "fg_rope")
    elif load == "tarp":
        u, v = np.linspace(-1, 1, 29), np.linspace(-1, 1, 25)
        U, V = np.meshgrid(u, v, indexing="ij")
        X_, Z_ = U * 4.6, V * 1.42
        e = np.minimum(np.clip((1 - np.abs(U)) * 4.6 / .5, 0, 1), np.clip((1 - np.abs(V)) * 1.42 / .34, 0, 1))
        hgt = 1.25 + .5 * vnoise(X_ * 1, Z_ * .8 + 5, 1.6, 3) - .10 * np.abs(np.sin(X_ * 1.7))
        Y = .02 + hgt * np.sin(np.clip(e, 0, 1) * PI / 2) ** .7 + .06 * vnoise(X_, Z_, .22, 7) * (e > .02)
        A(_up(sheet(np.stack([X_, Y + fl, Z_], 2))), "TARP")
        for x in np.linspace(-4.1, 4.1, 7):
            A(tube([(x, fl + .0, -1.38), (x, fl + .55, -1.30), (x, fl + 1.1 + .3, -1.0)], .010, 5), "fg_rope")
            i = int((x / 4.6 + 1) / 2 * 28)
            A(tube(np.c_[X_[i] * 0 + x, Y[i] + fl + .02, Z_[i]], .012, 5), "fg_rope")
    M.update(height=round(fl + (1.8 if load else .1), 2), load_top=fl + 1.6)
    R.meta = M
    return F.ground_uv(R)


def _case(R, at, w, h, d, part=None):
    """a big wooden packing case with battens"""
    x, y, z = at
    R.add(box(w, h, d, .01), "ha_crate", at, part=part)
    b = .11
    for s in (-1, 1):
        for a in (y + b / 2, y + h - b / 2, y + h / 2):
            R.add(bx(x - w / 2 - .02, x + w / 2 + .02, a - b / 2, a + b / 2, z + s * d / 2, z + s * (d / 2 + .028), .005), "ha_crateb", part=part)
            R.add(bx(x + s * w / 2, x + s * (w / 2 + .028), a - b / 2, a + b / 2, z - d / 2, z + d / 2, .005), "ha_crateb", part=part)
        for u in (-1, 1):
            R.add(bx(x + u * (w / 2 - b / 2) - b / 2, x + u * (w / 2 - b / 2) + b / 2, y, y + h, z + s * (d / 2 + .026), z + s * (d / 2 + .046), .005), "ha_crateb", part=part)
        R.add(strut((x - w / 2 + b, y + b, z + s * (d / 2 + .014)), (x + w / 2 - b, y + h - b, z + s * (d / 2 + .014)), .026, b), "ha_crateb", part=part)


def flat_wagon(S, at=(0, 0, 0), yaw=0, node=None, color="#4a4640", load=None, tarp="#6d7355", parent=None, dx=None):
    """long flat wagon on two bogies, 11.9 m. load: logs, crates, pipes, tarp (something big under a cloth). Parts: lever, bg0 bg1 on y, w0..w3 on z (r .46)"""
    mats(S)
    if load not in (None, "logs", "crates", "pipes", "tarp"):
        raise ValueError("load: None, logs, crates, pipes, tarp")
    R = F.keep(("flat", load), _flat, load)
    P = _paints(S, color)
    if load == "logs":
        P.update(BARK=F.surf(S, "tn_bark", T.blotch, "#6d4b33", "#3f2a1d", "#94704f", 1024, 14, 61, 200, "#8b8a5a", uv=1.0, bump=1.0), ENDS=F.surf(S, "tn_logend", T.blotch, "#dcb27c", "#b88752", "#efd0a0", 1024, 9, 62, uv=.8, bump=.2))
    if load == "pipes":
        P["PIPE"] = F.iron(S, "#7d8790", .25)
    if load == "tarp":
        P["TARP"] = F.cloth(S, tarp, .5)
    return _set(S, R, at, yaw, node, P, parent, dx)


def _open(load, high):
    R = Rig()
    A = R.add
    L, half = 6.6, 1.34
    M = _goods_base(R, L, axles=2, base=3.7)
    fl, x1 = M["floor"], L / 2
    h = 1.35 if high else .72
    for s in (-1, 1):
        z = s * half
        dw = .75
        for a, b, p in ((-x1, -dw, None), (dw, x1, None), (-dw + .01, dw - .01, "gate" if s > 0 else "gate2")):
            if p:
                R.own(p, (0, fl, z + s * .02))
            _boards(R, a, b, fl, fl + h, z, s, part=p, n=6 if high else 4, th=.05)
            for x in ((a + .05, (a + b) / 2, b - .05) if not p else (a + .16, b - .16)):
                A(bx(x - .045, x + .045, fl - (.08 if not p else 0), fl + h + .01, z + s * .025, z + s * .062, .008), "BLACK", part=p)
                A(nuts([(x, y, z + s * .064) for y in np.arange(fl + .09, fl + h, .17)], .016, (90 * s, 0, 0)), "ha_steel", part=p)
            A(bx(a, b, fl + h, fl + h + .025, z - .045, z + .045, .006), "BLACK", part=p)
        for x in (-dw - .05, dw + .05):
            A(bx(x - .09, x + .09, fl + h * .45, fl + h * .45 + .06, z + s * .06, z + s * .09, .01), "ha_steel")
            A(rod((x, fl + h * .45 - .10, z + s * .085), (x, fl + h * .45 + .12, z + s * .085), .018, 7), "ha_steel")
    for d in (-1, 1):
        n = 6 if high else 4
        for k in range(n):
            y = fl + k * h / n
            A(bx(d * x1 - .025, d * x1 + .025, y + .006, y + h / n - .006, -half + .02, half - .02, .007), "BODY")
        A(bx(d * x1 - .006, d * x1 + .006, fl, fl + h - .01, -half + .03, half - .03, 0), "ha_gap")
        for z in (-.7, .7):
            A(bx(min(d * x1, d * (x1 + .10)), max(d * x1, d * (x1 + .10)), fl - .15, fl + h, z - .06, z + .06, .012), "BLACK")
    if load:
        mt = dict(coal="tn_coal", ore="tn_ore", sand="tn_sand")[load]
        if load == "sand":
            m, *_ = _heap_mesh(L - .1, half * 2 - .1, .55, 5, .16, .8)
            A(m, mt, (0, fl + h - .42, 0))
        else:
            _lumps(R, -x1 + .05, x1 - .05, half - .05, fl + h - .42, .62, mt, 6, .095 if load == "coal" else .115, count=42)
    M.update(height=round(fl + h + (.3 if load else 0), 2), gate=dict(part="gate", open=175))
    R.meta = M
    return F.ground_uv(R)


def open_wagon(S, at=(0, 0, 0), yaw=0, node=None, color="#5b5f66", load="coal", high=True, parent=None, dx=None):
    """short open wagon on two axles, 7.9 m. load: None, coal, ore, sand; high: tall or low sides. Parts: gate (right) and gate2 (left) fold down: rot x 0..178 (gate2 0..-178); lever; w0 w1 on z (r .46)"""
    mats(S)
    R = F.keep(("open", load, high), _open, load, high)
    P = _paints(S, color)
    P["BODY"] = F.boards(S, color, .7, 1.1)
    return _set(S, R, at, yaw, node, P, parent, dx)


def _tankw(text):
    R = Rig()
    A = R.add
    L, half = 8.0, 1.25
    M = _goods_base(R, L, axles=2, deck=False, base=4.6)
    fl = M["floor"] - .06
    y, r, x1 = fl + 1.12, 1.05, 3.55
    A(W.xlathe([(.001, -x1 - .30), (r * .45, -x1 - .26), (r * .80, -x1 - .13), (r * .96, -x1 + .02), (r, -x1 + .16), (r, x1 - .16), (r * .96, x1 - .02), (r * .80, x1 + .13), (r * .45, x1 + .26), (.001, x1 + .30)], 44), "PAINT", (0, y, 0))
    a = np.radians(np.arange(0, 360, 6))
    for x in (-x1 + .18, -1.18, 1.18, x1 - .18):
        A(W.xlathe([(r + .001, -.05), (r + .012, -.047), (r + .012, .047), (r + .001, .05)], 44), "PAINT", (x, y, 0))
        for e in (-.03, .03):
            A(studs([(x + e, y + math.cos(q) * (r + .012), math.sin(q) * (r + .012)) for q in a], .013), "PAINT")
    for x in (-2.4, 0, 2.4):
        for s in (-1, 1):
            A(strut((x, fl + .02, s * .98), (x, y - r * .72, s * .74), .16, .10, .02), "ha_deck")
        A(bx(x - .10, x + .10, fl - .04, fl + .10, -1.15, 1.15, .02), "ha_deck")
        A(tube([(x, fl + .05, -1.12)] + [(x, y + math.cos(q) * (r + .02), math.sin(q) * (r + .02)) for q in np.radians(np.linspace(-100, 100, 21))] + [(x, fl + .05, 1.12)], .018, 6), "ha_steel")
    A(_dome(0, y + r, .40, .50, 30), "PAINT")
    A(cyl(.30, .06, None, 26), "BLACK", (0, y + r + .50, 0))
    A(tube(W.crv([(-.2, y + r + .56, 0), (0, y + r + .64, 0), (.2, y + r + .56, 0)], 4), .014, 6), "ha_steel")
    A(nuts([(math.cos(q) * .26, y + r + .565, math.sin(q) * .26) for q in np.arange(10) * PI / 5], .022, (0, 0, 0)), "ha_steel")
    for s in (-1, 1):                                             # walkway and ladder over the side
        A(bx(-1.3, 1.3, y + r * .72, y + r * .72 + .03, s * .62, s * .98, .006), "ha_checker")
        F.railing(R, [(-1.28, y + r * .72 + .03, s * .97), (1.28, y + r * .72 + .03, s * .97)], "ha_steel", .85, .015, 1.28)
        F.ladder(R, (0, fl + .05, s * 1.26), (0, y + r * .72, s * 1.02), .40, .015, side=(1, 0, 0))
        for x in (-1.2, 1.2):
            A(strut((x, y + r * .72, s * .92), (x, y + .2, s * 1.04), .04, .05), "BLACK")
        if text:
            R.add(_label(2.3, .50), "WORD", (0, y + .08, s * (r + .012)), (0, 0 if s > 0 else 180, 0))
    A(cyl(.10, .42, None, 14), "BLACK", (0, fl - .35, 0))
    A(tube(W.crv([(0, fl - .34, 0), (0, fl - .5, .2), (0, fl - .5, .9)], 5), .055, 10), "BLACK")
    A(W.zlathe([(.085, 0), (.085, .07), (.001, .075)], 14), "fg_brass", (0, fl - .5, .9))
    M.update(height=round(y + r + .6, 2), top=(0.0, y + r + .56, 0.0), walkway=round(y + r * .72 + .03, 2))
    R.meta = M
    return F.ground_uv(R)


def tank_wagon(S, at=(0, 0, 0), yaw=0, node=None, color="#c9c4b4", text=None, text_color="#35383d", parent=None, dx=None):
    """riveted tank with a dome, straps, two ladders and walkways, on two axles, 9.3 m. Parts: lever, w0 w1 on z (r .46)"""
    mats(S)
    R = F.keep(("tankw", bool(text)), _tankw, text)
    P = _paints(S, color)
    if text:
        P["WORD"] = word(S, text, text_color, 4.6)
    return _set(S, R, at, yaw, node, P, parent, dx)


def _van(text):
    R = Rig()
    A = R.add
    L, half = 6.4, 1.34
    M = _goods_base(R, L, axles=2, base=3.4)
    fl, x1 = M["floor"], L / 2
    a, b, y1, rise = -1.75, 2.15, 3.30, .40                       # the cabin between two verandas
    for s in (-1, 1):
        w = Wall(R, (0, 0, s * half), 0 if s > 0 else 180)
        hs = [F.window(w, q * s, fl + .95, .62, .62, frame="fg_white", glass="fg_glass", panes=(2, 2), deep=.02, fr=.05) for q in (-.85, 1.2)]
        A(holed(rect(a, b, fl, y1), [h * [s, 1] for h in hs], .05).move((0, 0, s * half)), "BODY")
        for x in np.linspace(a + .03, b - .03, 5):
            w.add(bx(x * s - .04, x * s + .04, fl, y1, .022, .05, .006), "BLACK") if abs(x - .2) > 1.2 or abs(x - .2) < .3 else None
        w.add(bx(-1.2, 1.4 if s > 0 else 1.2, fl + .08, fl + .60, .02, .03, .004), "BODY") if False else None
        for x, d in ((-x1, -1), (x1, 1)):
            A(bx(x - d * .02 - .04, x - d * .02 + .04, fl, y1, s * half - .05, s * half + .03, .012), "BODY2")
        for p, q in ((-x1, a), (b, x1)):
            A(bx(p, q, fl, fl + .84, s * half - .02, s * half + .02, .006), "BODY")
            A(bx(p, q, fl + .84, fl + .89, s * half - .045, s * half + .045, .012), "BODY2")
    for x, d in ((a, -1), (b, 1)):
        n = "door" if d < 0 else None
        w = Wall(R, (x, 0, 0), 90 * d)
        h = F.door(w, .45 * -d if d < 0 else -.45, fl, .72, 1.88, "BODY2", "fg_white", part=n, deep=.02, panels=1, lite=(.42, .95, 1.60))
        w2 = F.window(w, -.55 * -d if d < 0 else .55, fl + .95, .5, .62, frame="fg_white", glass="fg_glass", panes=(1, 2), deep=.02, fr=.05)
        A(holed(_end_wall(half, fl, y1, rise, .05), [h, w2], .05).move((x, 0, 0), (0, 90 * d, 0)), "BODY")
    for x, d in ((-x1, -1), (x1, 1)):
        for z0, z1 in ((-half, -.42), (.42, half)) if d < 0 else ((-half, half),):
            A(bx(x - .02, x + .02, fl, fl + .84, z0, z1, .006), "BODY")
            A(bx(x - .045, x + .045, fl + .84, fl + .89, z0, z1, .012), "BODY2")
        A(bx(x - .05, x + .05, y1 - .10, y1 + .04, -half, half, .01), "BODY2")
    A(_roof(-x1 - .12, x1 + .12, half, y1, rise, .035, 22, .10), "ROOF")
    for s in (-1, 1):
        A(bx(-x1 - .12, x1 + .12, y1 - .02, y1 + .03, s * (half + .07), s * (half + .11), .006), "BODY2")
    yr = y1 + rise
    A(cyl(.075, .95, None, 14), "BLACK", (.9, yr - .15, .45))
    A(lathe([(.001, .20), (.16, .10), (.17, .07), (.08, .06), (.08, .0)][::-1], 16), "BLACK", (.9, yr + .78, .45))
    A(cyl(.17, .62, .15, 18), "BLACK", (.9, fl, .45))              # stove, bench, desk, brake wheel
    A(cyl(.075, 1.3, None, 12), "BLACK", (.9, fl + .6, .45))
    A(W.zlathe([(.09, 0), (.001, 0)], 14), "tn_fire", (.9, fl + .28, .625))
    A(bx(-1.6, .3, fl + .38, fl + .46, -1.30, -.86, .02), "ha_deck")
    A(bx(-1.6, .3, fl, fl + .38, -1.30, -.94, .01), "tn_panel")
    A(bx(1.4, 2.05, fl + .72, fl + .77, -1.28, -.5, .01), "ha_deck")
    R.own("brakewheel", (-x1 + .55, fl + 1.02, -.85))
    A(W.torus(.24, .016, 26, 7).move(rot=(90, 0, 0)), "ha_steel", (-x1 + .55, fl + 1.02, -.85), part="brakewheel")
    for q in range(4):
        c, t = math.cos(q * PI / 2), math.sin(q * PI / 2)
        A(rod((-x1 + .55, fl + 1.02, -.85), (-x1 + .55 + c * .23, fl + 1.02, -.85 + t * .23), .012, 6), "ha_steel", part="brakewheel")
    A(cyl(.022, 1.0, None, 8), "ha_steel", (-x1 + .55, fl, -.85))
    for s in (-1, 1):
        for k, (y, z) in enumerate(((.98, .16), (.62, .26))):
            A(bx(-x1 + .10, -x1 + .72, y, y + .03, s * half, s * (half + z), .006), "ha_checker")
        for x in (-x1 + .12, -x1 + .70):
            A(strut((x, .62, s * (half + .05)), (x, fl, s * (half + .03)), .02, .05), "BLACK")
        A(rod((-x1 + .02, fl + .1, s * (half + .07)), (-x1 + .02, fl + 1.7, s * (half + .07)), .015, 7), "fg_white")
        _lampbox(R, (-x1 - .16, 2.75, s * 1.16), .10, -1, lens="fg_redlamp")
        A(bx(-x1 - .16, -x1, 2.60, 2.64, s * 1.16 - .03, s * 1.16 + .03, .004), "BLACK")
    if text:
        for s in (-1, 1):
            R.add(_label(1.3, .33), "WORD", (.18, fl + .45, s * (half + .030)), (0, 0 if s > 0 else 180, 0))
    M.update(height=round(yr + 1.0, 2), veranda=(-x1 + .6, fl, 0.0), inside=(.2, fl, 0.0), chimney=(.9, yr + 1.0, .45))
    R.meta = M
    return F.ground_uv(R)


def brake_van(S, at=(0, 0, 0), yaw=0, node=None, color="#6d3a2c", second="#e8dfcb", text=None, parent=None, dx=None):
    """guard's van for the end of a goods train: a small cabin with stove and bench between two open verandas, red lamps at the back, 7.7 m. Parts: door rot y, brakewheel rot y, lever, w0 w1 on z (r .46)"""
    mats(S)
    R = F.keep(("van", bool(text)), _van, text)
    P = _paints(S, color)
    P.update(BODY=F.boards(S, color, .4, 1.1), BODY2=F.plain(S, "trim_" + second[1:], second, .6), ROOF=F.iron(S, "#5d5a58", .3))
    if text:
        P["WORD"] = word(S, text, "#efe6d2", 4)
    return _set(S, R, at, yaw, node, P, parent, dx)


# ---------------------------------------------------------------- 6. diesel engine
def _louvres(R, x0, x1, y0, y1, z, s, n=9, mat="PAINT", part=None):
    """a sunk panel with slanting blades on a bonnet side"""
    R.add(bx(x0, x1, y0, y1, z - s * .010, z + s * .004, 0), "ha_gap", part=part)
    R.add(F.ring(rect(x0, x1, y0, y1, .02, 2), .012).move((0, 0, z + s * .006)), mat, part=part)
    h = (y1 - y0) / n
    R.add(many(box(x1 - x0 - .02, .008, h * 1.05, 0, False), [(((x0 + x1) / 2, y0 + (k + .5) * h, z + s * .012), (s * 52, 0, 0), 1.0) for k in range(n)]), mat, part=part)


def _diesel(number):
    R = Rig()
    A = R.add
    x1 = 7.6
    yd = 1.62                                                     # deck of the walkways
    r = .50
    for s in (-1, 1):
        A(bx(-x1, x1, yd - .34, yd - .02, s * 1.40, s * 1.46, .012), "PAINT2")
        A(bx(-x1, x1, yd - .025, yd + .005, s * .80, s * 1.46, .006), "ha_checker")
        A(bx(-x1, x1, yd - .32, yd - .27, s * 1.455, s * 1.475, .006), "LINE")
        A(bx(-x1 + .2, x1 - .2, .98, yd - .05, s * .55, s * .62, .01), "BLACK")
    A(bx(-x1 + .1, x1 - .1, yd - .26, yd - .03, -1.38, 1.38, .01), "BLACK")
    # bonnet: long one ahead, short one behind the cab
    hw, hy = .86, 3.42
    sec = lambda x, w, y: np.c_[np.full(17, x), np.r_[yd, [y - .30 + .30 * math.sin(q) for q in np.linspace(0, PI, 15)], yd], np.r_[-w, [-w + (w * .28) * (1 - math.cos(q)) if q < PI / 2 else w - (w * .28) * (1 + math.cos(q)) for q in np.linspace(0, PI, 15)], w]]

    def hood(xa, xb, w, y, nose):
        X = [xa, xb - .30, xb - .14, xb - .04, xb] if nose > 0 else [xa, xa + .04, xa + .14, xa + .30, xb]
        k = [1, 1, .985, .95, .88] if nose > 0 else [.88, .95, .985, 1, 1]
        from snowkit import loft
        m = loft([sec(x, w * q, yd + (y - yd) * (.90 + .10 * q)) for x, q in zip(X, k)])
        A(m.outward(((xa + xb) / 2, yd + .8, 0)), "PAINT")
    hood(-1.60, 7.05, hw, hy, 1)
    hood(-7.05, -4.05, hw, hy - .75, -1)
    for s in (-1, 1):
        for a, b in ((-1.3, -.2), (-.05, 1.05), (1.2, 2.3), (2.45, 3.55)):      # engine-room doors with hinges and latches
            A(F.ring(rect(a, b, yd + .10, hy - .42, .04, 3), .010).move((0, 0, s * (hw + .002))), "PAINT")
            _louvres(R, a + .16, b - .16, yd + .95, hy - .58, s * hw, s, 8)
            A(bx((a + b) / 2 - .05, (a + b) / 2 + .05, yd + .55, yd + .62, s * hw, s * (hw + .02), .008), "ha_steel")
            for y in (yd + .25, hy - .55):
                A(cyl(.016, .10, None, 7), "ha_steel", (a + .01, y - .05, s * (hw + .012)))
        A(bx(4.55, 6.45, yd + .55, hy - .50, s * hw - s * .01, s * hw + s * .004, 0), "ha_gap")      # radiator grille with its frame
        A(F.ring(rect(4.55, 6.45, yd + .55, hy - .50, .04, 3), .022).move((0, 0, s * (hw + .006))), "LINE")
        A(many(box(.018, hy - yd - 1.10, .030, .003, False), [((x, (yd + .55 + hy - .50) / 2, s * (hw + .014)), (0, 0, 0), 1.0) for x in np.arange(4.62, 6.44, .062)]), "BLACK")
        for y in (yd + .95, yd + 1.3):
            A(bx(4.55, 6.45, y - .015, y + .015, s * (hw + .02), s * (hw + .035), .003), "BLACK")
        A(bx(-6.6, -4.4, yd + .18, yd + .82, s * hw * .999, s * (hw + .012), .02), "PAINT")
        _louvres(R, -6.4, -5.6, yd + .28, yd + .72, s * (hw + .012), s, 6)
        # warm stripe along the bonnet
        A(bx(-1.55, 6.70, yd + .42, yd + .50, s * hw, s * (hw + .010), .003), "LINE") if False else None
        F.railing(R, [(-1.45, yd, s * 1.42), (7.0, yd, s * 1.42)], "RAILS", 1.02, .017, 1.4, 1)
        F.railing(R, [(-7.0, yd, s * 1.42), (-4.2, yd, s * 1.42)], "RAILS", 1.02, .017, 1.4, 1)
        for x, d in ((x1, 1), (-x1, -1)):
            for k in range(4):                                    # steps at the corners
                A(bx(min(x - d * .52, x - d * .08), max(x - d * .52, x - d * .08), yd - .02 - k * .34, yd + .01 - k * .34, s * 1.10, s * 1.47, .006), "ha_checker")
            for e in (.53, .07):
                A(strut((x - d * e, yd, s * 1.44), (x - d * e, yd - 1.06, s * 1.44), .02, .06), "BLACK")
                A(tube([(x - d * e, yd, s * 1.46), (x - d * e, yd + 1.0, s * 1.46)], .017, 7), "RAILS")
    for k, x in enumerate((4.95, 6.05)):                          # fans in the roof, as parts
        A(cyl(.46, .10, None, 30), "BLACK", (x, hy - .04, 0))
        R.own(f"fan{k}", (x, hy + .075, 0))
        A(cyl(.08, .05, None, 12), "ha_steel", (x, hy + .05, 0), part=f"fan{k}")
        A(many(box(.34, .012, .12, .003, False).move((.24, 0, 0), (16, 0, 0)), [((0, 0, 0), (0, q * 60, 0), 1.0) for q in range(6)]), "ha_steel", (x, hy + .075, 0), part=f"fan{k}")
        for q in (.18, .30, .42):
            A(W.torus(q, .008, 26, 4).move((x, hy + .12, 0), (90, 0, 0)), "BLACK")
        for q in range(4):
            A(box(.90, .010, .016, 0, False), "BLACK", (x, hy + .12, 0), (0, q * 45, 0))
    for x in (.6, 1.8):
        A(lathe([(.16, 0), (.16, .22), (.13, .24), (.12, .10), (.001, .10)], 20), "ha_exhaust", (x, hy - .03, 0))
    A(bx(2.7, 3.7, hy - .02, hy + .08, -.40, .40, .03), "PAINT")
    # cab
    cx0, cx1, ch, cy = -4.05, -1.60, 1.40, 3.60
    for s in (-1, 1):
        w = Wall(R, (0, 0, s * ch), 0 if s > 0 else 180)
        h1 = F.window(w, -2.30 * s, yd + .98, 1.05, .74, frame="ha_rubber", glass="fg_glass", panes=(2, 1), deep=.02, fr=.045)
        h2 = F.door(w, -3.55 * s, yd, .74, 1.90, "PAINT", "ha_rubber", part="door" if s > 0 else "door2", deep=.02, panels=0, lite=(.44, 1.0, 1.66), hinge=-1 if s > 0 else 1, knob="ha_steel")
        A(holed(rect(cx0, cx1, yd - .02, cy), [h * [s, 1] for h in (h1, h2)], .05).move((0, 0, s * ch)), "PAINT")
        A(bx(-3.0, -1.62, yd + .40, yd + .48, s * (ch + .02), s * (ch + .032), .003), "LINE")
        for x in (-3.08, -4.0):
            A(rod((x, yd + .1, s * (ch + .07)), (x, yd + 1.35, s * (ch + .07)), .016, 7), "RAILS")
        if number:
            R.add(_label(.62, .44), "NUM", (-2.30, yd + .70, s * (ch + .035)), (0, 0 if s > 0 else 180, 0))
    for x, d, top in ((cx1, 1, hy), (cx0, -1, hy - .75)):
        w = Wall(R, (x, 0, 0), 90 * d)
        hs = [F.window(w, e, max(yd + .98, 0), .36, .74, frame="ha_rubber", glass="fg_glass", panes=(1, 1), deep=.02, fr=.04) for e in (-1.13, 1.13)]
        if d < 0:
            hs.append(F.window(w, 0, yd + 1.32, 1.4, .46, frame="ha_rubber", glass="fg_glass", panes=(2, 1), deep=.02, fr=.04))
        A(holed(_end_wall(ch, yd, cy, .30, .05), hs, .05).move((x, 0, 0), (0, 90 * d, 0)), "PAINT")
    A(_roof(cx0 - .16, cx1 + .16, ch, cy, .32, .05, 24, .08), "ROOF")
    A(bx(cx0, cx1, yd, yd + .02, -ch, ch, 0), "ha_floor")
    A(bx(-1.98, -1.62, yd, yd + .92, -.80, .90, .04), "ha_dash")
    A(bx(-2.06, -1.72, yd + .90, yd + 1.0, -.10, .92, .03), "ha_dash")
    W.dials(R, -2.07, yd + 1.10, ((.2, .055), (.36, .055), (.52, .04), (.64, .04)))
    A(bx(-2.0, -1.9, yd + 1.0, yd + 1.2, .08, .76, .03), "ha_black")
    A(tube([(-2.0, yd + 1.0, .02), (-2.12, yd + 1.12, .02)], .014, 6), "ha_steel")
    A(sphere(.03, 8, 6), "fg_red", (-2.12, yd + 1.13, .02))
    W.seat(R, (-2.72, yd + .62, .55), .25, .52, 10, mat="ha_seat", pipe=None, roll=.17)
    A(cyl(.05, .44, None, 12), "ha_steel", (-2.72, yd, .55))
    A(cyl(.20, .03, None, 16), "ha_black", (-2.72, yd, .55))
    for s in (-.18, .18):                                         # horns
        A(W.xlathe([(.02, -.28), (.028, -.05), (.05, .10), (.09, .20), (.082, .20), (.04, .08), (.001, .05)], 16), "fg_brass", (-1.75, cy + .38, s * 1.2))
    A(bx(-2.0, -1.75, cy + .28, cy + .34, -.28, .28, .01), "BLACK")
    # ends: striped beams, lamps, couplers
    for d in (-1, 1):
        x = d * x1
        A(bx(min(x, x + d * .12), max(x, x + d * .12), .86, yd + .01, -1.44, 1.44, .015), "HAZ")
        F.railing(R, [(x - d * .10, yd, -1.40), (x - d * .10, yd, -.30)], "RAILS", 1.02, .017, 1.1, 1)
        F.railing(R, [(x - d * .10, yd, .30), (x - d * .10, yd, 1.40)], "RAILS", 1.02, .017, 1.1, 1)
        _hose(R, x + d * .12, 1.40, -.5 * d, d)
        A(strut((x + d * .02, 1.0, -.95), (x + d * .32, RT + .12, -.95), .05, .06), "BLACK")
        A(strut((x + d * .02, 1.0, .95), (x + d * .32, RT + .12, .95), .05, .06), "BLACK")
        A(bx(min(x + d * .28, x + d * .32), max(x + d * .28, x + d * .32), RT + .08, .92, -1.2, 1.2, .012), "HAZ")
        top = hy if d > 0 else hy - .75
        for s in (-.17, .17):
            _lampbox(R, (d * 7.05, top - .42, s), .11, d)
            _lampbox(R, (d * 7.10, yd + .28, s * 4.2), .07, d, lens="fg_lens" if d > 0 else "fg_redlamp")
    f = x1 + .12 + _buffers(R, x1 + .12, 1, kind="knuckle")
    A(W.xlathe([(.001, -1.55), (.36, -1.53), (.44, -1.42), (.46, -1.25), (.46, 1.25), (.44, 1.42), (.36, 1.53), (.001, 1.55)], 30), "BLACK", (0, .92, 0), scale=(1, .92, 2.2))
    for s in (-1, 1):
        A(cyl(.05, .06, None, 12), "fg_red", (.9, 1.28, s * .72))
        A(xc(.13, 1.1, 16), "ha_grey", (-2.6, 1.02, s * 1.12))
        A(bx(1.9, 2.7, .80, 1.24, s * .80, s * 1.30, .03), "BLACK")
    _buffers(R, -x1 - .12, -1, kind="knuckle")
    _bogie(R, "bg0", 4.75, 2.6, r, 0, "cast")
    _bogie(R, "bg1", -4.75, 2.6, r, 2, "cast")
    R.meta = dict(length=round(2 * f, 2), front=round(f, 2), back=round(-f, 2), width=2.95, height=round(cy + .45, 2), wheel_r=r, wheels=["w0", "w1", "w2", "w3"], floor=yd, driver=(-2.72, yd + .62, .55), walkway=(2.0, yd, 1.15), stacks=[(.6, hy + .22, 0.0), (1.8, hy + .22, 0.0)], horn=(-1.5, cy + .38, 0.0))
    return F.ground_uv(R)


def diesel_loco(S, at=(0, 0, 0), yaw=0, node=None, color="#c8702c", second="#2d3a4a", line="#f0dcae", number="24"):
    """bonnet-type diesel engine with walkways and railings, 16.5 m. Parts: door (right) rot y 0..95, door2 (left) 0..-95, fan0 fan1 spin on y, bg0 bg1 turn on y, w0..w3 spin on z (r .50)"""
    mats(S)
    R = F.keep(("diesel", bool(number)), _diesel, number)
    P = _paints(S, color, second)
    P.update(LINE=F.plain(S, "line_" + line[1:], line, .4), ROOF=H.coat(S, second), RAILS=F.plain(S, "rail_e9e4d6", "#e9e4d6", .4), HAZ="ha_hazard")
    if number:
        P["NUM"] = word(S, number, line, 1.4)
    return _set(S, R, at, yaw, node, P)


# ---------------------------------------------------------------- 7. pump trolley
def _hand():
    R = Rig()
    A = R.add
    r, y = .27, RT + .27
    for k, x in enumerate((.72, -.72)):
        _wheelset(R, f"w{k}", x, r, paint="WHEEL")
        for s in (-1, 1):
            A(bx(x - .08, x + .08, y - .07, y + .16, s * .50 - .05, s * .50 + .05, .015), "BLACK")
    for s in (-1, 1):
        A(bx(-1.15, 1.15, y + .10, y + .24, s * .50 - .05, s * .50 + .05, .012), "ha_deck")
    n = 13
    for k in range(n):
        x = -1.15 + (k + .5) * 2.3 / n
        A(bx(x - 1.15 / n + .005, x + 1.15 / n - .005, y + .24, y + .285, -.86, .86, .008), "ha_deck")
    fl = y + .285
    A(nuts([(x, fl + .002, z) for x in -1.15 + (np.arange(n) + .5) * 2.3 / n for z in (-.5, .5)], .014, (0, 0, 0)), "ha_steel")
    piv = (0, fl + .82, 0)
    for s in (-1, 1):                                             # A-frames that carry the see-saw
        for d in (-.34, .34):
            A(strut((d, fl, s * .21), (0, piv[1] + .02, s * .21), .05, .06), "PAINT")
        A(bx(-.42, .42, fl, fl + .05, s * .21 - .045, s * .21 + .045, .008), "BLACK")
        A(bx(-.17, .17, fl + .36, fl + .41, s * .21 - .02, s * .21 + .02, .006), "PAINT")
    A(zc(.028, .56, 12), "ha_steel", piv)
    R.own("beam", piv)
    P = dict(part="beam")
    A(bx(-.98, .98, piv[1] - .035, piv[1] + .035, -.06, .06, .012), "PAINT", **P)
    A(zc(.075, .20, 16), "ha_steel", piv, **P)
    for d in (-1, 1):
        A(tube([(d * .92, piv[1], 0), (d * 1.02, piv[1] + .06, 0)], .024, 8), "ha_steel", **P)
        A(zc(.021, .84, 10), "ha_deck", (d * 1.02, piv[1] + .06, 0), **P)
        for s in (-1, 1):
            A(sphere(.027, 8, 6), "ha_steel", (d * 1.02, piv[1] + .06, s * .42), **P)
    A(strut((.30, piv[1] - .03, .10), (.24, fl + .02, .10), .03, .04), "ha_steel", **P)
    A(zc(.15, .05, 22), "ha_steel", (.24, fl - .02, .10))         # crank and gears under the deck
    A(zc(.10, .06, 18), "BLACK", (.55, y + .06, .10))
    A(bx(-1.10, -.55, fl, fl + .24, .48, .84, .015), "PAINT2")    # tool box, lantern, a shovel
    A(tube([(-.95, fl + .24, .66), (-.95, fl + .29, .66), (-.70, fl + .29, .66), (-.70, fl + .24, .66)], .010, 6), "ha_steel")
    A(cyl(.055, .14, None, 14), "fg_brass", (.98, fl, .70))
    A(cyl(.045, .10, None, 14), "fg_lens", (.98, fl + .14, .70))
    A(lathe([(.001, .09), (.05, .05), (.06, .0)][::-1], 14), "fg_brass", (.98, fl + .24, .70))
    A(rod((-.9, fl + .03, -.72), (.45, fl + .03, -.72), .016, 7), "ha_deck")
    A(pebble(.30, .02, .22, 5), "ha_steel", (.60, fl + .03, -.72))
    R.meta = dict(length=2.4, front=1.2, back=-1.2, width=1.75, height=round(piv[1] + .1, 2), wheel_r=r, wheels=["w0", "w1"], floor=round(fl, 3), stand=[(-.86, round(fl, 3), 0.0), (.86, round(fl, 3), 0.0)], pivot=tuple(round(v, 3) for v in piv), grip=1.02)
    return F.ground_uv(R)


def handcar(S, at=(0, 0, 0), yaw=0, node=None, color="#a8322a"):
    """pump trolley for two, 2.4 m. Parts: beam (the see-saw) rot z -16..16: its grips are 1.02 m out and .06 above the pivot; w0 w1 spin on z (r .27). Returns two standing points and the pivot"""
    mats(S)
    P = _paints(S, color, "#46593d")
    P["WHEEL"] = "BLACK" and black(S)
    return _set(S, F.keep(("hand",), _hand), at, yaw, node, P)


# ---------------------------------------------------------------- 8. furniture
def _place(S, R, at, yaw=0, node=None, paints=None):
    q = _paints(S, "#a8322a")
    q.update(WHITE=F.plain(S, "enamel_f0ebdf", "#f0ebdf", .4), RED=F.plain(S, "enamel_bf2f26", "#bf2f26", .4))
    q.update(paints or {})
    F.put(S, R, at, yaw, node, q)
    return F.meta(R)


def _stop():
    R = Rig()
    A = R.add
    for s in (-1, 1):
        z = s * (HALF + .036)
        A(strut((0, RT + .02, z), (.05, 1.62, z), .10, .12), "BLACK")
        A(strut((-1.15, RT + .02, z), (.02, 1.30, z), .09, .11), "BLACK")
        A(strut((.75, RT + .02, z), (.04, 1.20, z), .09, .11), "BLACK")
        A(W.xlathe([(.10, 0), (.10, .22), (.20, .25), (.20, .29), (.001, .30)], 22), "ha_steel", (.12, BUF, s * .87))
        A(nuts([(x, RT + .10, z + e) for x in (-1.0, 0, .62) for e in (-.06, .06)], .022, (90, 0, 0)), "ha_steel")
    A(bx(-.06, .14, 1.16, 1.56, -1.30, 1.30, .02), "RED")
    A(bx(.135, .15, 1.30, 1.42, -1.28, 1.28, .004), "WHITE")
    A(bx(-.10, .02, .70, .86, -.95, .95, .02), "ha_sleep" if False else "ha_deck")
    _lampbox(R, (.05, 1.72, 0), .10, 1, lens="fg_redlamp")
    R.meta = dict(height=1.85, face=.42)
    return R


def buffer_stop(S, at=(0, 0, 0), yaw=0, node=None):
    """end of the line: a braced iron frame with a red beam, buffers and a lamp; it stops trains coming from +x (yaw 180 for the other side)"""
    mats(S)
    return _place(S, F.keep(("stop",), _stop), at, yaw, node)


def _signal(kind, h):
    R = Rig()
    A = R.add
    A(F.box(.62, .34, .62, .03), "STONE", (0, -.06, 0))
    if kind == "semaphore":
        A(F.lattice((0, .26, 0), (0, h, 0), .34, .20, int(h / .55), .022, .55), "BLACK")
        A(lathe([(.05, 0), (.07, .10), (.03, .16), (.05, .24), (.02, .34), (.001, .42)], 14), "RED", (0, h, 0))
        ya = h - .55
        A(bx(-.12, .12, ya - .16, ya + .16, .08, .13, .01), "BLACK")
        R.own("arm", (0, ya, .16))
        P = dict(part="arm")
        A(bx(.10, 1.32, ya - .13, ya + .13, .145, .165, .006), "RED", **P)
        A(bx(1.02, 1.12, ya - .131, ya + .131, .164, .168, .001), "WHITE", **P)
        A(bx(.12, 1.31, ya - .125, ya + .125, .141, .145, .001), "WHITE", **P)
        A(zc(.075, .07, 16), "ha_steel", (0, ya, .16), **P)
        A(holed(W.rpoly([(-.44, -.20), (.12, -.12), (.12, .12), (-.44, .17)], .05, 4), [np.c_[-.30 + .085 * np.cos(q), .055 + .085 * np.sin(q)] for q in [np.linspace(0, 2 * PI, 17)[:-1]]] + [np.c_[-.30 + .085 * np.cos(q), -.115 + .085 * np.sin(q)] for q in [np.linspace(0, 2 * PI, 17)[:-1]]] if False else [np.c_[-.29 + .10 * np.cos(np.linspace(0, 2 * PI, 17)[:-1]), .0 + .10 * np.sin(np.linspace(0, 2 * PI, 17)[:-1])]], .02).move((0, ya, .16)), "BLACK", **P)
        A(zc(.10, .012, 20), "fg_redlamp", (-.29, ya, .16), **P)
        _lampbox(R, (-.29, ya, .06), .085, 1) if False else None
        A(bx(-.38, -.20, ya - .12, ya + .12, -.10, .08, .02), "BLACK")
        A(tube([(-.10, ya - .10, .12), (-.10, .6, .20)], .010, 6), "ha_steel")
        F.ladder(R, (0, .30, -.42), (0, h - .25, -.16), .34, .014, side=(1, 0, 0))
        A(holed(W.rpoly([(-.52, h - 1.25), (.52, h - 1.25), (.52, h - 1.21), (-.52, h - 1.21)], .005, 2), (), .5).move((0, 0, -.30)), "ha_checker")
        F.railing(R, [(-.5, h - 1.21, -.08), (-.5, h - 1.21, -.54), (-.3, h - 1.21, -.54)], "ha_steel", .8, .012, .5)
        F.railing(R, [(.3, h - 1.21, -.54), (.5, h - 1.21, -.54), (.5, h - 1.21, -.08)], "ha_steel", .8, .012, .5)
        R.own("weight", (-.12, .62, .22))
        A(tube([(-.12, .62, .22), (.30, .66, .22)], .016, 7), "ha_steel", part="weight")
        A(zc(.10, .06, 18), "BLACK", (.34, .665, .22), part="weight")
    else:
        A(tube([(0, .26, 0), (0, h, 0)], [.085, .06], 14), "BLACK")
        A(cyl(.14, .06, None, 16), "BLACK", (0, .27, 0))
        A(holed(W.rpoly([(-.30, h - 1.10), (.30, h - 1.10), (.30, h + .22), (-.30, h + .22)], .22, 7), (), .03).move((0, 0, .02)), "BLACK")
        A(F.ring(W.rpoly([(-.29, h - 1.09), (.29, h - 1.09), (.29, h + .21), (-.29, h + .21)], .21, 7), .010).move((0, 0, .036)), "WHITE")
        for k, y in enumerate((h - .02, h - .44, h - .86)):
            A(W.zlathe([(.001, .03), (.115, .03), (.125, .05), (.125, .24), (.118, .24), (.112, .06)], 22), "BLACK", (0, y, 0))
            A(W.zlathe([(.112, .05), (.08, .075), (.001, .09)], 20), f"LAMP{k}", (0, y, 0))
            a = np.linspace(.15, PI - .15, 11)
            A(F.twin(sheet(np.array([[(math.cos(q) * .13, y + math.sin(q) * .13, .20 + d * (.6 + .4 * math.sin(q))) for q in a] for d in (0, .20)]))), "BLACK")
        F.ladder(R, (0, .30, -.40), (0, h, -.16), .34, .014, side=(1, 0, 0))
        A(bx(-.22, .22, .30, 1.15, -.16, .16, .03) if False else bx(.16, .52, .10, .95, -.20, .16, .03), "ha_grey")
    R.meta = dict(height=round(h + .4, 2), arm=(0.0, h - .55, .16) if kind == "semaphore" else None)
    return R


def signal(S, at=(0, 0, 0), yaw=0, kind="semaphore", node="signal", h=6.2, light="red"):
    """railway signal; its front looks to +z (turn it so that it faces the driver). semaphore: lattice post with ladder and platform; part arm rot z 0 level = stop, 45 up = go; weight rot z 0..-25. lamps: tube post, light = red, amber, green or None"""
    mats(S)
    if kind == "lamps":
        h = min(h, 4.6)
    R = F.keep(("signal", kind, h), _signal, kind, h)
    dim = lambda n, c: F.plain(S, n, c, .3)
    q = dict(STONE=F.stone(S, moss=.15), LAMP0="fg_greenlamp" if light == "green" else dim("dimgreen", "#1f4a34"), LAMP1=F.plain(S, "amberlamp", "#ffb02e", .3, emit=1.2) if light == "amber" else dim("dimamber", "#5a4218"), LAMP2="fg_redlamp" if light == "red" else dim("dimred", "#551c18"))
    return _place(S, R, at, yaw, node, q)


def points(S, at=(0, 0, 0), yaw=0, hand=1, node="points", L=17.0, seed=3):
    """a turnout: the straight line runs from at (toe) towards +x for L metres and a curved branch leaves it to hand = 1 (right, +z) or -1. Lay track() up to x = 0 and from the ends that are returned. Parts: blades pos z 0..hand*.11 (0 = straight on), lever rot x -28..28, target rot y 0..90"""
    mats(S)
    rg = np.random.default_rng(seed)
    a0 = math.radians(yaw)
    ca, sa = math.cos(a0), math.sin(a0)
    P3 = lambda q: np.c_[at[0] + q[:, 0] * ca + q[:, 2] * sa, at[1] + q[:, 1], at[-1] - q[:, 0] * sa + q[:, 2] * ca]
    Rr = 62.0                                                     # radius of the branch
    zb = lambda x: hand * x * x / (2 * Rr)
    x = np.linspace(0, L, 60)
    top, zr = .175, HALF + .036
    # bed and long sleepers
    c = np.stack([np.stack([x, np.full(60, h), np.minimum(0, zb(x)) + d if d < 0 else np.maximum(0, zb(x)) + d], 1) for d, h in ((-2.35, -.06), (-2.05, .03), (-1.6, .125), (-1.3, .15), (-.6, .145), (.6, .145), (1.3, .15), (1.6, .125), (2.05, .03), (2.35, -.06))])
    m = _up(sheet(c))
    m.uv = m.v[:, [0, 2]]
    S.add(m, "tn_bed", at, (0, yaw, 0))
    n = int(L / .62)
    for k in range(n):
        xx = (k + .5) * L / n
        z0, z1 = min(0, zb(xx)) - 1.28, max(0, zb(xx)) + 1.28
        S.add(bx(xx - .12, xx + .12, top - .15, top, z0, z1, .018), "tn_sleeper", at, (0, yaw + rg.normal(0, .5), 0)) if False else S.add(bx(-.12, .12, top - .15, top, z0, z1, .018).move((xx, 0, 0)), "tn_sleeper", at, (0, yaw, 0))
        pl = [(xx, top, s * zr) for s in (-1, 1)] + [(xx, top, zb(xx) + s * zr) for s in (-1, 1)]
        S.add(many(box(.17, .014, .28, .003), [(p, (0, 0, 0), 1.0) for p in pl]), "tn_rail", at, (0, yaw, 0))
    m_ = int(L * 60)
    px, pz = rg.uniform(0, L, m_), rg.uniform(-2.0, 2.0, m_)
    pz = np.where(pz > 0, pz + np.maximum(0, zb(px)), pz + np.minimum(0, zb(px)))
    clear = (np.abs(((px / (L / n)) % 1) - .5) > .28)
    q = np.c_[px, np.full(m_, .15), pz][clear]
    for j, mt in enumerate(("tn_stone_a", "tn_stone_b", "tn_stone_c")):
        v = q[j::3]
        S.scatter(_stone(j + 40), mt, P3(v), rg.uniform(0, 360, (len(v), 3)), rg.uniform(.02, .042, len(v)))
    y = top + .015
    outer, inner = -hand, hand
    xb = 4.4                                                      # length of the moving blades
    xf = math.sqrt(2 * Rr * 2 * zr)                               # the frog: where the inner rails cross
    line = lambda X, Z: np.c_[X, np.full(len(X), y), Z]

    def R_(X, Z, **k):
        rail(S, P3(line(np.asarray(X, float), np.asarray(Z, float) * np.ones(len(X)))), **k)
    X = np.linspace(0, L, 50)
    R_(X, outer * zr)                                             # outer rail of the straight line, outer rail of the branch
    R_(X, zb(X) + inner * zr)
    X1 = np.linspace(xb, min(xf - .35, L), 30)
    if xf < L:
        X2, X3 = np.linspace(xf + .35, L, 12), np.linspace(xb, xf - .35, 30)
        R_(X2, np.full(12, inner * zr))
        R_(X2, zb(X2) + outer * zr)
        R_(X3, np.full(30, inner * zr))
        R_(X3, zb(X3) + outer * zr)
        for z1_, z2_ in ((inner * zr, zb(xf + .35) + outer * zr),):
            S.add(extrude([(xf - .30, 0), (xf + .42, -.12), (xf + .42, .12)], .13).move((0, y + .075, inner * zr), (90, 0, 0)), "tn_head", at, (0, yaw, 0))
        for zc_, fz in ((outer * (zr - .075), None), (None, inner)):      # check rails opposite the frog
            Xc = np.linspace(xf - 1.6, xf + 1.6, 9)
            Z = np.full(9, outer * (zr - .115)) if fz is None else zb(Xc) + inner * (zr - .115)
            R_(Xc, Z)
    else:
        R_(X1, np.full(30, inner * zr))
        R_(X1, zb(X1) + outer * zr)
    if node:
        S.node(node, at, (0, yaw, 0))
        S.node(node + "_blades", (0, 0, 0), parent=node)
        S.node(node + "_lever", (1.0, .34, outer * 2.35), parent=node)
        S.node(node + "_target", (1.0, .30, outer * 2.95), parent=node)
    put_ = lambda m, mt, part=None, o=(0, 0, 0): S.add(m.move(tuple(-np.asarray(o, float))), mt, node=f"{node}_{part}") if node and part else S.add(m, mt, at, (0, yaw, 0))
    Xb = np.linspace(.15, xb, 14)
    t = 1 - (Xb - .15) / (xb - .15)
    for Z in (np.full(14, inner * zr) - inner * .11 * t, zb(Xb) + outer * zr):
        put_(W.sweep(line(Xb, Z), RAILSEC), "tn_rail", "blades")
        put_(W.sweep(line(Xb, Z), HEADSEC), "tn_head", "blades")
    for xx in (.5, 1.6):
        put_(rod((xx, y + .05, -zr + .1), (xx, y + .05, zr - .1), .018, 7), "ha_steel", "blades")
    put_(rod((.5, y + .04, 0), (.5, y + .04, outer * 2.2), .020, 7), "ha_steel", "blades")
    b = (1.0, .34, outer * 2.35)
    S.add(bx(.30, 1.9, -.08, .24, outer * 2.0, outer * 3.2, .02), "tn_sleeper", at, (0, yaw, 0))
    S.add(bx(.80, 1.20, .24, .36, outer * 2.12, outer * 2.58, .03), black(S), at, (0, yaw, 0))
    put_(tube([(1.0, .34, outer * 2.35), (1.0, .80, outer * 2.45), (1.0, 1.22, outer * 2.62)], [.024, .019, .017], 8), "ha_steel", "lever", b)
    put_(rod((1.0, 1.05, outer * 2.54), (1.0, 1.30, outer * 2.655), .024, 8), "fg_red", "lever", b)
    b = (1.0, .30, outer * 2.95)
    put_(cyl(.022, 1.15, None, 8).move((1.0, .24, outer * 2.95)), "ha_steel", "target", b)
    put_(zc(.19, .015, 24).move((1.0, 1.30, outer * 2.95)), "fg_red", "target", b)
    put_(xc(.10, .02, 16).move((1.0, 1.30, outer * 2.95)), "fg_white", "target", b)
    e = lambda q: tuple(float(v) for v in P3(np.array([q], float))[0])
    return dict(straight=e((L, 0, 0)), branch=e((L, 0, zb(L))), branch_yaw=yaw - math.degrees(math.atan(hand * L / Rr)), lever=e((1.0, 0, outer * 3.0)), frog=e((xf, 0, inner * zr)))


def _crossing(w, kind):
    R = Rig()
    A = R.add
    top = RT - .005
    n = int(w / .24)
    for z0, z1 in ((-.60, .60), (.86, 1.95), (-1.95, -.86)):
        m = max(2, int((z1 - z0) / .24))
        for k in range(m):
            a, b = z0 + k * (z1 - z0) / m, z0 + (k + 1) * (z1 - z0) / m
            A(bx(-w / 2, w / 2, .12, top, a + .006, b - .006, .012), "ha_deck")
        A(nuts([(x, top + .001, z0 + (k + .5) * (z1 - z0) / m) for x in (-w / 2 + .12, 0, w / 2 - .12) for k in range(m)], .018, (0, 0, 0)), "ha_steel")
    for s in (-1, 1):                                             # earth ramps up to the rails
        v = np.linspace(0, 1, 7)
        A(_up(sheet(np.array([[(x, top - .01 - (top + .02) * q ** 1.4 if q else top - .01, s * (1.95 + 2.6 * q)) for x in np.linspace(-w / 2 - .2 * 0, w / 2, 9)] for q in v]))), "ha_soil")
    for s in (-1, 1):
        z = s * 3.3
        for d in ((-1, 1) if kind == "gates" else (-s,)):
            x = d * (w / 2 + .45)
            A(F.box(.42, .30, .42, .03), "STONE", (x, -.05, z))
            if kind == "gates":
                A(F.box(.22, 1.65, .22, .02), "WHITE", (x, 0, z))
                A(lathe([(.17, 0), (.17, .04), (.06, .15), (.001, .17)], 4), "WHITE", (x, 1.65, z), (0, 45, 0))
                nme = f"g{'lr'[d > 0]}{'fb'[s > 0]}"
                R.own(nme, (x, 0, z))
                P = dict(part=nme)
                L_ = w / 2 + .38
                X = lambda q: x - d * q
                for y in (.32, .62, .92, 1.22):
                    A(bx(min(X(.12), X(L_)), max(X(.12), X(L_)), y, y + .09, z - .022, z + .022, .008), "WHITE", **P)
                for q in (.17, L_ * .5, L_ - .05):
                    A(bx(X(q) - .05, X(q) + .05, .26, 1.38, z - .035, z + .035, .010), "WHITE", **P)
                A(strut((X(.2), .34, z + s * .035), (X(L_ - .1), 1.26, z + s * .035), .02, .08), "WHITE", **P)
                if d > 0:
                    A(W.zlathe([(.001, 0), (.24, 0), (.24, .012), (.001, .012)], 26).move(rot=(0, 0 if s > 0 else 180, 0)), "RED", (X(L_ * .5), .80, z + s * .05), **P)
            else:
                A(F.box(.34, 1.05, .34, .03), "WHITE", (x, .24, z))
                nme = "boom" if s > 0 else "boom2"
                R.own(nme, (x, 1.12, z + s * .24))
                P = dict(part=nme)
                for k in range(8):
                    q0, q1 = .1 + k * (w + .5) / 8, .1 + (k + 1) * (w + .5) / 8
                    A(bx(min(x - d * q0, x - d * q1), max(x - d * q0, x - d * q1), 1.12 - .055, 1.12 + .055, z + s * .24 - .03, z + s * .24 + .03, .004), ("RED", "WHITE")[k % 2], **P)
                A(bx(min(x, x + d * .9), max(x, x + d * .9), 1.06, 1.18, z + s * .24 - .04, z + s * .24 + .04, .01), "BLACK", **P)
                A(bx(x + d * .6 - .22, x + d * .6 + .22, .92, 1.30, z + s * .24 - .11, z + s * .24 + .11, .03), "BLACK", **P)
                _lampbox(R, (x - d * (w * .5), 1.24, z + s * .24), .055, 1, part=nme, lens="fg_redlamp")
        x, zz = s * (w / 2 + 1.1), s * 4.1
        A(F.box(.36, .26, .36, .03), "STONE", (x, -.05, zz))      # crossed warning boards on a post
        A(cyl(.05, 3.0, None, 12), "WHITE", (x, .2, zz))
        for q in (32, -32):
            A(box(1.35, .20, .03, .008, False), "WHITE", (x, 2.75, zz + s * (.07 + .02 * (q > 0))), (0, 0, q))
            for e in (-1, 1):
                A(box(.24, .202, .032, .002, False).move((e * .56, 0, 0)), "RED", (x, 2.75, zz + s * (.07 + .02 * (q > 0))), (0, 0, q))
        A(bx(x - .34, x + .34, 1.92, 1.98, zz - .03, zz + .03, .01), "BLACK")
        for e in (-.28, .28):
            f = lambda m: m.move(rot=(0, 0 if s > 0 else 180, 0))
            A(f(W.zlathe([(.001, -.06), (.12, -.05), (.13, .02), (.16, .03), (.16, .05), (.11, .05)], 22)), "BLACK", (x + e, 1.95, zz))
            A(f(W.zlathe([(.11, .04), (.07, .065), (.001, .075)], 18)), "fg_redlamp", (x + e, 1.95, zz))
    R.meta = dict(road=(0.0, RT, 0.0), width=w, wait=[(0.6, 0.0, 5.2), (-.6, 0.0, -5.2)])
    return R


def level_crossing(S, at=(0, 0, 0), yaw=0, w=6.0, node="gate", kind="gates"):
    """road over the rails along z, w metres wide: planks flush with the rail tops, ramps, warning crosses with red lamps. kind gates: four white field gates as parts glf glb grf grb (stand closed across the road; rot y to open: glb -90, grb 90, glf 90, grf -90);
    booms: two striped booms as parts boom and boom2 (rot z: boom -80, boom2 80 lifts)"""
    mats(S)
    return _place(S, F.keep(("cross", w, kind), _crossing, w, kind), at, yaw, node, dict(STONE=F.stone(S, moss=.15)))


def _crane():
    R = Rig()
    A = R.add
    A(cyl(.48, .16, .44, 28), "STONE", (0, -.02, 0))
    A(lathe([(.34, 0), (.34, .06), (.24, .16), (.19, .32), (.17, 2.6), (.20, 2.66), (.20, 2.74), (.15, 2.80)], 24), "PAINT", (0, .14, 0))
    for y in (.75, 1.9):
        A(lathe([(.18, 0), (.215, .02), (.215, .06), (.18, .08)], 24), "LINE", (0, y, 0))
    y = 3.05
    R.own("arm", (0, y, 0))
    P = dict(part="arm")
    A(lathe([(.20, -.14), (.22, -.08), (.22, .16), (.12, .30), (.06, .36), (.05, .55), (.001, .60)], 24), "PAINT", (0, y, 0), **P)
    A(tube(W.crv([(0, y, 0), (.5, y + .10, 0), (1.9, y + .12, 0), (2.5, y + .05, 0), (2.62, y - .16, 0), (2.62, y - .30, 0)], 8), .115, 18), "PAINT", **P)
    A(tube([(.05, y + .52, 0), (1.95, y + .22, 0)], .016, 7), "ha_steel", **P)
    A(tube(W.crv([(.9, y - .02, 0), (.75, y - .35, 0), (.2, y - .14, 0)], 6), .020, 7), "LINE", **P)
    for x in (.95, 1.9):
        A(W.xlathe([(.12, -.03), (.16, -.03), (.16, .03), (.12, .03)], 22), "ha_steel", (x, y + .115, 0), **P)
    v = np.linspace(0, 1, 12)
    g = [[(2.62 + math.cos(q) * (.125 + .02 * math.sin(u * 22)), y - .28 - 1.25 * u, math.sin(q) * (.125 + .02 * math.sin(u * 22))) for q in np.linspace(0, 2 * PI, 17)] for u in v]
    A(F.twin(sheet(np.array(g))), "fg_leather", **P)
    A(tube([(2.40, y + .02, .13), (2.40, y - 1.2, .16)], .008, 5), "ha_steel", **P)
    A(W.zlathe([(.17, -.02), (.20, 0), (.17, .02)], 22), "RED", (0, 1.45, .28))
    A(zc(.03, .20, 10), "ha_steel", (0, 1.45, .20))
    for q in range(4):
        A(rod((0, 1.45, .28), (math.cos(q * PI / 2) * .18, 1.45 + math.sin(q * PI / 2) * .18, .28), .012, 6), "RED")
    _lampbox(R, (0, 2.42, .24), .07, 1)
    R.meta = dict(height=3.7, arm=dict(part="arm", hinge=(0, y, 0)), spout=(2.62, y - 1.55, 0.0))
    return R


def water_crane(S, at=(0, 0, 0), yaw=0, node=None, color="#2d4a3a"):
    """water crane for steam engines: a cast-iron post with a swinging arm and a leather hose. Part arm rot y (0 points to +x). Returns the spout"""
    mats(S)
    return _place(S, F.keep(("crane",), _crane), at, yaw, node, dict(STONE=F.stone(S), PAINT=H.coat(S, color), LINE=F.plain(S, "line_d9a441", "#d9a441", .35, .3)))


def _platform(L, w, h, canopy, text, seed, lit):
    """built along x from 0 to L; the track side is +z at z = 0, the back at z = -w"""
    R = Rig()
    A = R.add
    rg = np.random.default_rng(seed)
    A(bx(0, L, -.10, h - .10, -w, -.06, .01), "BRICK")
    n = int(L / 1.1)
    for k in range(n):                                            # edge stones, a white line, flagstones
        a, b = k * L / n, (k + 1) * L / n
        A(bx(a + .005, b - .005, h - .12 + rg.uniform(-.004, .004), h, -.52, .06, .014), "EDGE")
    A(bx(.0, L, h, h + .004, -.40, -.30, 0), "WHITE")
    A(bx(0, L, h - .10, h - .006, -w + .02, -.52, .004), "FLAGS")
    for x, s in ((0, -1), (L, 1)):                                # ramps at both ends
        v = np.array([[(x, h - .006, z), (x + s * 3.2, -.02, z)] for z in (-w + .02, -.52, -.06)])
        A(_up(sheet(v)), "FLAGS")
        for z in (-w + .02, -.06):
            A(F.twin(Mesh([[x, -.1, z], [x + s * 3.2, -.1, z], [x, h - .006, z]], [[0, 1, 2]], n=np.tile([0, 0, 1.], (3, 1)), uv=[[0, 0], [3.2, 0], [0, h]])), "BRICK")
    M = dict(floor=h, length=L, width=w, stand=[(round(float(x), 2), h, -1.1) for x in F.rows(max(3, int(L / 2.5)), 0, L)], edge=(L / 2, h, 0.0))
    if canopy:
        nb = max(2, int(round(L / 4.2)))
        X = np.linspace(L * .08, L * .92, nb)
        zc_, yc = -w * .56, h + 2.75
        for x in X:                                               # cast-iron columns with brackets
            A(lathe([(.20, 0), (.20, .10), (.13, .16), (.11, .30), (.085, .60), (.075, 2.3), (.12, 2.40), (.12, 2.48), (.08, 2.52), (.08, 2.75)], 18), "PAINT", (x, h - .01, zc_))
            for z1, r_ in ((-.45, 1), (-w + .25, -1)):
                p = W.crv([(x, h + 1.75, zc_ + r_ * .08), (x, h + 2.35, zc_ + r_ * .32), (x, yc - .02, zc_ + r_ * .95)], 8)
                A(tube(p, .028, 7), "PAINT")
                A(W.torus(.16, .020, 22, 6).move((x, h + 2.50, zc_ + r_ * .28), (0, 90, 0)), "PAINT")
                A(strut((x, yc, zc_), (x, yc + (.0 if r_ > 0 else .28), z1), .07, .12), "PAINT")
        x0, x1 = X[0] - .9, X[-1] + .9
        A(F.slope(x0, x1, (yc + .02, .0), (yc + .62, zc_), .05), "ZINC")
        A(F.slope(x0, x1, (yc + .02, -w - .1), (yc + .62, zc_), .05), "ZINC")
        for z in (-.02, -w - .08):
            A(bx(x0, x1, yc - .02, yc + .10, z - .03, z + .03, .008), "PAINT")
            m_ = int((x1 - x0) / .17)                             # wooden valance with pointed boards
            for k in range(m_):
                a = x0 + k * (x1 - x0) / m_
                q = (x1 - x0) / m_
                A(extrude([(a + .006, 0), (a + .006, -.24), (a + q / 2, -.34), (a + q - .006, -.24), (a + q - .006, 0)], .022).move((0, yc, z)), ("CREAM", "PAINT")[k % 2])
        for x in (x0, x1):
            A(F.twin(Mesh([[x, yc, 0], [x, yc, -w - .08], [x, yc + .62, zc_]], [[0, 1, 2]], n=np.tile([1., 0, 0], (3, 1)), uv=[[0, 0], [w, 0], [w / 2, .6]])), "CREAM")
        xm = (X[0] + X[1]) / 2
        for d in (-.8, .8):                                       # hanging name board, clock on a bracket
            A(rod((xm + d, yc + .30, zc_ + .8), (xm + d, yc - .42, zc_ + .8), .010, 6), "ha_steel")
        A(bx(xm - 1.15, xm + 1.15, yc - .82, yc - .42, zc_ + .8 - .03, zc_ + .8 + .03, .02), "BOARD")
        A(F.ring(rect(xm - 1.11, xm + 1.11, yc - .78, yc - .46, .03, 3), .010).move((0, 0, zc_ + .834)), "CREAM")
        if text:
            for s in (-1, 1):
                R.add(_label(1.9, .27), "WORD", (xm, yc - .62, zc_ + .8 + s * .036), (0, 0 if s > 0 else 180, 0))
        xc_ = X[-1]
        A(tube(W.crv([(xc_, h + 2.05, zc_ + .08), (xc_, h + 2.15, zc_ + .40), (xc_, h + 2.06, zc_ + .62)], 5), .022, 7), "PAINT")
        A(xc(.27, .14, 30), "PAINT", (xc_, h + 1.86, zc_ + .62))
        for s in (-1, 1):
            f = lambda m: m.move(rot=(0, 0 if s > 0 else 180, 0))
            A(f(W.xlathe([(.25, .0), (.001, .0)][::1], 28)), "fg_white", (xc_ + s * .074, h + 1.86, zc_ + .62))
            A(W.torus(.255, .018, 30, 6).move((xc_ + s * .074, h + 1.86, zc_ + .62), (0, 90, 0)), "fg_brass")
            for q in range(12):
                a = q * PI / 6
                A(box(.004, .045 if q % 3 == 0 else .025, .012, 0, False), "ha_black", (xc_ + s * .077, h + 1.86 + math.cos(a) * .205, zc_ + .62 + math.sin(a) * .205), (math.degrees(a), 0, 0))
        R.own("hour", (xc_ + .082, h + 1.86, zc_ + .62))
        A(box(.005, .125, .018, .002).move((0, -.015, 0)), "ha_black", (xc_ + .082, h + 1.86, zc_ + .62), (-55, 0, 0), part="hour")
        R.own("minute", (xc_ + .088, h + 1.86, zc_ + .62))
        A(box(.005, .19, .012, .002).move((0, -.02, 0)), "ha_black", (xc_ + .088, h + 1.86, zc_ + .62), (62, 0, 0), part="minute")
        for x in X[:-1]:                                          # hanging lamps between the columns
            q = x + (X[1] - X[0]) / 2
            A(rod((q, yc + .5, zc_), (q, yc - .05, zc_), .010, 6), "ha_steel")
            A(lathe([(.06, .0), (.20, -.10), (.21, -.12), (.05, -.04)][::-1], 20), "PAINT", (q, yc, zc_))
            A(sphere(.075, 14, 9), "LAMP", (q, yc - .13, zc_))
    for x in F.rows(max(2, int(L / 6)), L * .1, L * .9):          # benches with iron ends
        z = -w + .75
        for s in (-1, 1):
            A(tube(W.crv([(x + s * .75, h, z + .30), (x + s * .75, h + .24, z + .22), (x + s * .75, h + .42, z + .30)], 5), .022, 7), "PAINT")
            A(tube(W.crv([(x + s * .75, h, z - .22), (x + s * .75, h + .40, z - .14), (x + s * .75, h + .88, z - .30)], 5), .022, 7), "PAINT")
            A(tube(W.crv([(x + s * .75, h + .62, z - .20), (x + s * .75, h + .66, z + .12), (x + s * .75, h + .42, z + .30)], 5), .018, 7), "PAINT")
        for k in range(4):
            A(bx(x - .85, x + .85, h + .425, h + .45, z - .12 + k * .11, z - .03 + k * .11, .008), "ha_deck")
        for k in range(3):
            A(box(1.7, .085, .022, .008), "ha_deck", (x, h + .52 + k * .13, z - .175 - k * .032), (-14, 0, 0))
    # a luggage trolley with trunks, milk churns, tubs with flowers
    x, z = L * .32, -w * .40
    A(bx(x - .75, x + .75, h + .38, h + .43, z - .40, z + .40, .01), "ha_deck")
    for s in (-1, 1):
        A(W.zlathe([(.13, -.03), (.21, -.03), (.21, .03), (.13, .03)], 20), "ha_rubber", (x - .42, h + .21, z + s * .36))
        A(W.zlathe([(.001, .0), (.13, .02), (.13, -.02), (.001, -.0)][::-1], 14), "RED", (x - .42, h + .21, z + s * .36))
        A(rod((x + .55, h, z + s * .33), (x + .55, h + .38, z + s * .33), .022, 7), "ha_steel")
        A(tube(W.crv([(x - .74, h + .42, z + s * .3), (x - .95, h + .85, z + s * .28), (x - 1.06, h + 1.0, z + s * .24)], 4), .018, 7), "ha_steel")
    A(rod((x - 1.06, h + 1.0, z - .25), (x - 1.06, h + 1.0, z + .25), .020, 7), "ha_deck")
    for q, (w_, h_, d_, mt, dx, y0) in enumerate(((.86, .40, .56, "fg_leather", .2, .43), (.62, .30, .44, "ha_seatb", .25, .83), (.50, .34, .40, "fg_brass", -.5, .43))):
        mt = "TRUNK" if q == 2 else mt
        A(box(w_, h_, d_, .025), mt, (x + dx, h + y0, z))
        for e in (-.3, .3):
            A(box(.045, h_ + .012, d_ + .012, .006), "ha_dash", (x + dx + e * w_, h + y0 - .002, z))
        A(tube([(x + dx - .08, h + y0 + h_ * .7, z + d_ / 2 + .005), (x + dx - .06, h + y0 + h_ * .62, z + d_ / 2 + .03), (x + dx + .06, h + y0 + h_ * .62, z + d_ / 2 + .03), (x + dx + .08, h + y0 + h_ * .7, z + d_ / 2 + .005)], .010, 5), "ha_dash")
    for q, x in enumerate((L * .60, L * .60 + .42)):
        A(lathe([(.001, 0), (.15, 0), (.17, .03), (.17, .38), (.10, .50), (.095, .58), (.13, .60), (.13, .64), (.001, .66)], 20), "ha_alu", (x, h, -w * .74 + q * .1))
        for s in (-1, 1):
            A(tube(W.crv([(x + s * .14, h + .42, -w * .74 + q * .1), (x + s * .20, h + .48, -w * .74 + q * .1), (x + s * .11, h + .54, -w * .74 + q * .1)], 4), .010, 5), "ha_alu")
    for x in (L * .05, L * .95):
        A(lathe([(.001, .0), (.26, 0), (.32, .36), (.30, .37), (.28, .32), (.001, .32)], 22), "ha_deck", (x, h, -w + .42))
        for y in (.08, .26):
            A(lathe([(.275 + y * .14, -.015), (.285 + y * .14, -.012), (.285 + y * .14, .012), (.275 + y * .14, .015)], 22), "ha_steel", (x, h + y, -w + .42))
        rr = rg.uniform(0, 1, (46, 3))
        for k in range(46):
            a, q = rr[k, 0] * 2 * PI, math.sqrt(rr[k, 1]) * .30
            p = (x + math.cos(a) * q, h + .36 + (.26 - q * .4) * (.6 + rr[k, 2] * .6), -w + .42 + math.sin(a) * q)
            if k % 2:
                A(sphere(.032, 6, 4), ("fg_red", "fg_white", "FLOWER")[k % 3], p)
            A(pebble(.09, .03, .06, 2.4, 8, 4), "LEAF", (p[0], p[1] - .05, p[2]), (rr[k, 0] * 50, rr[k, 1] * 360, 20))
    R.meta = M
    return R


def platform(S, a=(0, 0), b=(18, 0), w=4.0, h=1.05, canopy=True, text="STATION", seed=1, node=None, color="#2f5a48", y=0.0, lit=True):
    """station platform from ground point a to b (x, z); the track lies on its RIGHT side when you walk from a to b, its middle 1.70 m from the edge: lay track() there. Brick face, stone edge, flags, a canopy on iron columns with a name board, a clock (parts hour, minute rot x), lamps, benches,
    a luggage trolley, churns, flower tubs. Returns standing points along the edge (world)"""
    mats(S)
    a, b = np.asarray(a, float)[[0, -1]], np.asarray(b, float)[[0, -1]]
    L = float(np.hypot(*(b - a)))
    yaw = math.degrees(math.atan2(-(b - a)[1], (b - a)[0]))
    R = F.keep(("plat", round(L, 2), w, h, canopy, text, seed), _platform, L, w, h, canopy, text, seed, lit)
    P = dict(BRICK=F.bricks(S), EDGE=F.surf(S, "tn_edge", T.blotch, "#c9c0ae", "#9a907f", "#e2dbcb", 1024, 7, 71, 60, uv=1.4, bump=.3), FLAGS=F.surf(S, "tn_flags", T.slabs, "#b9ae9c", "#6d6457", 1024, 4, 3, uv=2.6, rough=.9, bump=.5),
             ZINC=F.surf(S, "tn_zinc", T.ribs, "#7d8a90", 1024, 8, 5, .3, uv=1.4, rough=.5, metal=.2, bump=.6), PAINT=H.coat(S, color), CREAM=F.plain(S, "cream_efe5cb", "#efe5cb", .6), BOARD=F.plain(S, "board_" + color[1:], H._tone(color, .7), .45), LAMP="fg_lens" if lit else "fg_white", TRUNK=F.plain(S, "trunk_3f6480", "#3f6480", .6),
             FLOWER=F.plain(S, "flower_f2b632", "#f2b632", .8), LEAF=F.plain(S, "leaf_4f7a35", "#4f7a35", .8))
    if text:
        P["WORD"] = word(S, text, "#f3ead0", 7)
    M = _place(S, R, (a[0], y, a[1]), yaw, node, P)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    f = lambda p: (round(a[0] + p[0] * c + p[2] * s, 3), round(y + p[1], 3), round(a[1] - p[0] * s + p[2] * c, 3))
    M["stand"] = [f(p) for p in M["stand"]]
    M["edge"] = f(M["edge"])
    M["yaw"] = yaw
    if lit and canopy:
        for x in F.rows(max(1, int(L / 7)), 0, L):
            S.lamp(f((x, h + 2.55, -w * .56)), "#ffc27a", 6.0, 7.0)
    return M
