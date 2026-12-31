"""Railway things: a dray (horse wagon), a tunnel mouth, a planked crossing with warning boards, old goods cars with a walkway on the roof."""
import math
import numpy as np
import forge as F
import haulers as H
import tex as T
import wheels as W
import trains as TR
from haulers import Rig, bx, nuts, rod, strut
from kit import cyl, lathe, sheet, sphere, tube, Mesh

PI = math.pi


def _wheel(R, name, at, r, n=14):
    R.own(name, at)
    P = dict(part=name)
    x, y, z = at
    s = 1 if z > 0 else -1
    A = R.add
    A(W.zlathe([(r - .075, -.032), (r, -.032), (r, .032), (r - .075, .032)], 44), "RIMW", at, **P)
    A(W.zlathe([(r, -.034), (r + .012, -.034), (r + .012, .034), (r, .034)], 44), "ha_steel", at, **P)
    A(W.zlathe([(.001, -.14), (.075, -.14), (.10, -.05), (.10, .05), (.075, .13), (.05, .17), (.001, .17)], 20), "HUB", at, (0, 0 if s > 0 else 180, 0), **P)
    for k in range(n):
        a = 2 * PI * k / n
        c, q = math.cos(a), math.sin(a)
        A(strut((x + c * .08, y + q * .08, z), (x + c * (r - .06), y + q * (r - .06), z), .034, .052), "RIMW", **P)


def _dray():
    """flat brewer's wagon 4.2 m long, nose to +x: seat box, stakes with chains, tongue and swingle bars"""
    R = Rig()
    A = R.add
    y = 1.02
    for k in range(9):                                            # deck planks
        z = -.84 + k * .187
        A(bx(-2.1, 1.95, y, y + .05, z + .005, z + .182, .01), "DECK")
    for z in (-.86, .86):
        A(bx(-2.14, 2.0, y - .16, y + .02, z - .05, z + .05, .015), "PAINT")
        A(nuts([(x, y - .07, z + (.052 if z > 0 else -.052)) for x in np.arange(-2.0, 1.95, .35)], .016, (90 if z > 0 else -90, 0, 0)), "ha_steel")
        for x in np.arange(-1.95, 1.0, .72):                      # stakes and the rail that holds the load
            A(bx(x - .035, x + .035, y - .1, y + .62, z - .035, z + .035, .01), "PAINT")
        A(bx(-2.05, .98, y + .54, y + .62, z - .025, z + .025, .008), "PAINT")
        A(bx(-2.05, .98, y + .26, y + .34, z - .022, z + .022, .008), "PAINT")
    for x in (-2.12, .98):
        for h in (.26, .54):
            A(bx(x - .02, x + .02, y + h, y + h + .08, -.86, .86, .006), "PAINT")
    A(bx(-1.7, 1.6, y - .30, y - .16, -.07, .07, .02), "PAINT")
    for x, r in ((-1.35, .60), (1.30, .50)):                      # axles, springs, wheels
        A(bx(x - .06, x + .06, r - .06, r + .06, -.90, .90, .015), "HUB")
        for z in (-.62, .62):
            for k in range(4):
                L = .52 - k * .10
                A(tube([(x + u * L, y - .19 - k * .028 - .10 * (1 - u * u) + .04, z) for u in np.linspace(-1, 1, 9)], .016, 5), "ha_steel")
            A(bx(x - .05, x + .05, r, y - .28, z - .04, z + .04, .008), "ha_steel")
    for i, (x, r, z) in enumerate(((-1.35, .60, 1.0), (-1.35, .60, -1.0), (1.30, .50, 1.0), (1.30, .50, -1.0))):
        _wheel(R, f"w{i}", (x, r, z), r)
    for z in (-.55, .55):                                         # seat on a box, foot board
        A(bx(1.15, 1.62, y + .05, y + .50, z - .04, z + .04, .01), "PAINT")
    A(bx(1.12, 1.68, y + .50, y + .56, -.75, .75, .02), "DECK")
    A(bx(1.10, 1.16, y + .56, y + .92, -.75, .75, .02), "PAINT")
    A(F.box(.50, .10, 1.36, .045), "fg_leather", (1.40, y + .56, 0))
    A(strut((1.95, y + .03, 0), (2.22, y + .30, 0), .04, 1.5), "DECK")
    A(rod((1.9, .62, 0), (4.75, .92, 0), .042, 10), "PAINT")      # tongue between the horses
    A(rod((2.15, .66, -.95), (2.15, .66, .95), .035, 8), "PAINT")
    for z in (-.55, .55):
        A(rod((2.24, .74, z - .34), (2.24, .74, z + .34), .028, 8), "DECK")
        for q in (-.30, .30):                                     # traces to the collar
            A(F.rope((2.26, .76, z + q), (3.95, 1.10, z + q * .95), .05, .012, 10), "fg_leather")
    A(rod((4.72, .92, -.62), (4.72, .92, .62), .026, 8), "DECK")
    # load: two rows of barrels and a few crates
    def barrel(x, y0, z, lie=False):
        m = lathe([(.001, 0), (.215, 0), (.23, .02), (.275, .22), (.29, .38), (.275, .54), (.23, .74), (.215, .76), (.20, .74), (.001, .74)], 24)
        A(m, "BARREL", (x, y0, z))
        for a, r in ((.06, .245), (.20, .275), (.54, .278), (.68, .248)):
            A(lathe([(r, a), (r + .008, a), (r + .008, a + .045), (r, a + .045)], 24), "ha_steel", (x, y0, z))
    for x in (-1.72, -1.10, -.48):
        for z in (-.55, .06):
            barrel(x, y + .05, z)
    for x, z, w, h, d, ya in ((-1.45, .55, .55, .42, .38, 0), (-.75, .55, .60, .50, .40, 0), (.30, .30, .78, .62, .78, 0), (.30, -.50, .70, .45, .52, 0), (.28, .28, .52, .36, .50, .62)):
        y0 = y + .05 + ya
        A(F.box(w, h, d, .015), "CRATE", (x, y0, z))
        for sx in (-1, 1):
            for sz in (-1, 1):
                A(bx(x + sx * (w / 2 - .035) - .04, x + sx * (w / 2 - .035) + .04, y0, y0 + h + .012, z + sz * d / 2 - .014, z + sz * d / 2 + .014, .004), "DECK")
        for v in (.035, h - .035):
            for sz in (-1, 1):
                A(bx(x - w / 2, x + w / 2, y0 + v - .035, y0 + v + .035, z + sz * d / 2 - .012, z + sz * d / 2 + .012, .004), "DECK")
    R.meta = dict(seat=(1.40, y + .66, 0.0), tongue=4.75, horses=[(3.35, 0, .55), (3.35, 0, -.55)], wheels=[(f"w{i}", r) for i, r in enumerate((.60, .60, .50, .50))])
    return R


def dray(S, at=(0, 0, 0), yaw=0, node="wg", color="#3f6a5c"):
    TR.mats(S)
    R = F.keep(("dray",), _dray)
    F.put(S, R, at, yaw, node, dict(PAINT=F.boards(S, color, .5, 1.1), DECK=F.boards(S, "#9a7a56", .7, 1.0), RIMW=F.boards(S, "#c0924a", .4, .8), HUB=F.plain(S, "hub_35302e", "#35302e", .6), BARREL=F.boards(S, "#8d5a34", .35, .8), CRATE=F.boards(S, "#c39a62", .5, .9)))
    return F.meta(R)


def _portal():
    """stone tunnel mouth facing +x, its face at x = 0"""
    R = Rig()
    A = R.add
    w, h, r = 8.6, 9.4, 2.75                                      # half width, height, half width of the bore
    hole = F.arched(-r, r, -.4, 6.3, 22)
    face = [(-w, -.6), (w, -.6), (w, h - 1.6), (w - 1.6, h - 1.6), (w - 1.6, h), (-w + 1.6, h), (-w + 1.6, h - 1.6), (-w, h - 1.6)]
    A(F.holed(face, [hole], 1.1).move((0, 0, 0), (0, 90, 0)), "STONE", (-.55, 0, 0))
    # ring of cut stones, each a little proud
    cy, n = 6.3 - r, 17
    for k in range(n):
        a0, a1 = PI * k / n + .012, PI * (k + 1) / n - .012
        d = .20 if k == n // 2 else .11
        o = 3.62 if k == n // 2 else 3.38
        P = [(math.cos(a0) * (r - .03), cy + math.sin(a0) * (r - .03)), (math.cos(a0) * o, cy + math.sin(a0) * o), (math.cos(a1) * o, cy + math.sin(a1) * o), (math.cos(a1) * (r - .03), cy + math.sin(a1) * (r - .03))]
        A(F.holed(P, (), .5 + d).move((0, 0, 0), (0, 90, 0)), "STONE2", (-.25 + d / 2 + .02, 0, 0))
    for s in (-1, 1):
        for k in range(7):
            y0 = -.4 + k * .56
            A(bx(-.5, .10 + .03 * (k % 2), y0 + .015, y0 + .55, min(s * (r - .03), s * (3.30 + .14 * (k % 2))), max(s * (r - .03), s * (3.30 + .14 * (k % 2))), .03), "STONE2")
        A(bx(-.9, .55, -.6, h - .7, min(s * (w - .2), s * (w - 1.7)), max(s * (w - .2), s * (w - 1.7)), .06), "STONE")      # end piers
        A(bx(-1.0, .68, h - .7, h - .35, min(s * (w - .05), s * (w - 1.85)), max(s * (w - .05), s * (w - 1.85)), .05), "STONE2")
        A(lathe([(.95, 0), (.001, .75)], 4), "STONE2", (-.17, h - .35, s * (w - .95)), (0, 45, 0))
    A(bx(-1.0, .30, h - .10, h + .30, -w + 1.6, w - 1.6, .05), "STONE2")      # coping
    A(bx(-.4, .14, h - 1.55, h - 1.30, -w + 1.6, w - 1.6, .03), "STONE2")
    A(bx(-.2, .10, 7.05, 7.75, -1.5, 1.5, .03), "STONE2")          # date stone
    A(TR._label(2.6, .55), "YEAR", (.105, 7.4, 0), (0, 90, 0))
    # the bore: sooty brick, 60 m deep
    P = np.vstack([[(r, -.4)], np.c_[r * np.cos(np.linspace(0, PI, 19)), cy + r * np.sin(np.linspace(0, PI, 19))], [(-r, -.4)]])
    X = np.r_[np.arange(-.3, -12, -1.5), -20, -34, -60]
    m = sheet(np.array([[(x, y, z) for z, y in P] for x in X]))
    m.uv = np.array([[q[0], q[1] + abs(q[2])] for q in m.v])
    A(m.outward((-20, -3, 0)) if False else Mesh(m.v, np.vstack([m.i, m.i[:, ::-1]]) if np.ndim(m.i) == 2 else m.i, m.n, m.uv), "SOOT")
    A(bx(-60.2, -60, -.5, 7, -4, 4, .01), "NIGHT")
    # soot over the crown of the arch
    return R


def portal(S, at, yaw=0, node=None, year="1851"):
    TR.mats(S)
    R = F.keep(("portal", year), _portal)
    F.put(S, R, at, yaw, node, dict(STONE=F.stone(S, "#a3937f", 2.4, 6, .35), STONE2=F.stone(S, "#c2b299", 1.7, 3, .12), SOOT=F.bricks(S, "#4a3a36", "#3a3230"), NIGHT=F.plain(S, "tunnel_night", "#0b0a0f", 1.0), YEAR=TR.word(S, year, "#4f463c", 4.7)))


def planks(S, at=(0, 0, 0), w=6.4):
    """timber crossing flush with the rail tops, along z"""
    TR.mats(S)
    R = Rig()
    A, top = R.add, TR.RT - .005
    for z0, z1 in ((-.60, .60), (.86, 1.95), (-1.95, -.86)):
        m = max(2, int((z1 - z0) / .24))
        for k in range(m):
            a, b = z0 + k * (z1 - z0) / m, z0 + (k + 1) * (z1 - z0) / m
            A(bx(-w / 2, w / 2, .12, top - .006 * (k % 2), a + .006, b - .006, .012), "ha_deck")
        A(nuts([(x, top + .001, z0 + (k + .5) * (z1 - z0) / m) for x in (-w / 2 + .12, 0, w / 2 - .12) for k in range(m)], .018, (0, 0, 0)), "ha_steel")
    F.put(S, R, at, 0, None, {})


def warning(S, at, yaw=0):
    """white crossed boards on a post, before the days of lamps"""
    R = Rig()
    A = R.add
    A(F.box(.17, 3.2, .17, .015), "POST")
    A(F.box(.34, .3, .34, .03), "ST", (0, -.05, 0))
    for q in (28, -28):
        m = F.holed([(-.95, -.13), (.95, -.13), (.95, .13), (-.95, .13)], (), .035)
        A(m, "POST", (0, 2.85, .10 + .02 * (q > 0)), (0, 0, q))
    A(TR._label(1.5, .20), "W1", (0, 2.85, .142), (0, 0, 28))
    F.put(S, R, at, yaw, None, dict(POST=F.plain(S, "enamel_efe9da", "#efe9da", .6), ST=F.stone(S, moss=.2), W1=TR.word(S, "LOOK OUT", "#2d2a2c", 7.0)))


def _goods():
    """old goods car with a brake wheel on a staff at the front end of the roof and a crust of snow on the roof"""
    R = TR._boxcar("")
    A = R.add
    x1, half, y1, rise = 4.5, 1.36, 3.42, .42
    top = y1 + rise + .085
    R.own("bw", (x1 - .42, top + .92, 0.0))
    P = dict(part="bw")
    c = (x1 - .42, top + .92, 0.0)
    A(W.torus(.37, .024, 40, 8).move(rot=(90, 0, 0)), "WHEELB", c, **P)
    for k in range(5):
        a = 2 * PI * k / 5
        A(tube(W.crv([(c[0], c[1], c[2]), (c[0] + math.cos(a + .25) * .18, c[1] - .02, c[2] + math.sin(a + .25) * .18), (c[0] + math.cos(a) * .362, c[1], c[2] + math.sin(a) * .362)], 4), .013, 6), "WHEELB", **P)
    A(cyl(.045, .07, None, 14).move((0, -.03, 0)), "WHEELB", c, **P)
    A(rod((c[0], top - .1, 0), (c[0], top + .92, 0), .021, 10), "ha_steel")
    A(lathe([(.10, 0), (.10, .03), (.045, .06), (.035, .14), (.001, .14)], 16), "BLACK", (c[0], top, 0))
    A(lathe([(.085, 0), (.10, .012), (.085, .03), (.001, .03)], 14), "BLACK", (c[0], top + .20, 0))      # ratchet
    rg = np.random.default_rng(3)
    U = np.linspace(0, 1, 40)
    for s in (-1, 1):                                             # snow lies between the walkway and the eaves, with a soft uneven rim
        g = []
        for v in np.linspace(0, 1, 9):
            row = []
            for u in U:
                x = -x1 - .04 + (2 * x1 + .08) * u
                e = .035 * math.sin(u * 23 + s) + .03 * math.sin(u * 51 + 2 * s)
                z = .29 + .03 * math.sin(u * 17) + (half + .06 + e - .29) * v
                h = .075 * math.sin(math.pi * min(1, max(0, .04 + v * .96))) ** .45 * (1 + .25 * math.sin(u * 13 + v * 3))
                row.append((x, TR._roof_y(min(z, half + .09), half, y1, rise, .10) + .045 + h - .05 * (v > .99) - .04 * (v < .01), s * z))
            g.append(row)
        A(TR._up(sheet(np.array(g))), "SNOW")
    R.meta = dict(length=10.3, top=round(top, 3), wheel=(c[0], c[1], 0.0))
    return R


def goods(S, at, node, color, snow=True):
    TR.mats(S)
    R = F.keep(("goodscar",), _goods)
    P = TR._paints(S, color)
    if "tr_snow" not in S.mats:
        S.mat("tr_snow", "#ffffff", T.get(S.texdir, "tr_snow", T.snow), 5.0, .6, bump=.3)
    P.update(BODY=F.boards(S, color, .5, 1.1), BODY2=F.boards(S, H._tone(color, .86), .6, 1.1), ROOF=F.iron(S, "#6a6460", .45), SNOW="tr_snow" if snow else "tr_none", WHEELB=F.plain(S, "bw_c9502f", "#c98a2f", .4, .2))
    if not snow:
        q, R = R, Rig()
        R.p, R.l, R.n, R.off, R.meta = [e for e in q.p if e[1] != "SNOW"], q.l, q.n, q.off, q.meta
    F.put(S, R, at, 0, node, P)
    return R.meta
