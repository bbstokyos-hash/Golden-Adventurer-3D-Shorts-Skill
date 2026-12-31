"""Hair, headwear and clothes of twenty of the bold people (see bold.py, which loads this file)."""
import numpy as np
import puppet as PU
import wardrobe as WR
import bold as N
from bold import (CORAL, MUSTARD, TEAL, NAVY, PLUM, SAND, CREAM, BROWN, INK, LINE, CTX, HW, HH, sh, mix, ring, spl, rot, sin, cos, rad, away, leaf, lock, lock_ink, lock_fill, soft_line,
                       plump, tie, strokes, h_crop, outfit, rounded, zipper, soft)
RED, PINK, LEAF, ICE, DARK, GREY, WHITE, WINE = "#c23a35", "#e88aa0", "#5f9a4a", "#8fc6e0", "#352f45", "#9aa3b8", "#f6f3ee", "#7d2f45"


# ---------------------------------------------------------------- hair and headwear
PU.FRINGE.update(
    braid=([(.86, .06), (.70, .46), (.36, .60), (.02, .70), (-.36, .74), (-.70, .46), (-.86, .04)], None),
    widowpeak=([(.80, .34), (.58, .66), (.26, .78), (0, .56), (-.26, .78), (-.58, .66), (-.80, .34)], None),
    topbun=([(.84, .10), (.62, .54), (.30, .74), (0, .79), (-.30, .74), (-.62, .54), (-.84, .10)], None),
    hoodie=([(.97, -.72), (.95, -.40), (.89, -.02), (.80, .40), (.46, .68), (0, .76), (-.46, .68), (-.80, .40), (-.89, -.02), (-.95, -.40), (-.97, -.72)], None),
    nemes=([(.88, .10), (.76, .52), (.40, .60), (0, .62), (-.40, .60), (-.76, .52), (-.88, .10)], None))
PU.NAPE.update(braid=-.36, widowpeak=-.56, topbun=-.20, hoodie=-.96, nemes=-.94)
SC = np.array([HW, HH])
near = lambda deg: (deg + 180) % 360 - 180
puff_ = lambda top, side=1.09, w=42: (lambda z: side + (top - side) * np.exp(-((z - 90) / w) ** 2))
FLAT = dict(a=.999)


def ball(P, x, y, rx, ry, c, w=None, curl=True, k=None):
    """a round bun, bobble or bead with one shade and one light"""
    H, q = away(), ring(x, y, rx, ry, 44)
    P.inked(q, sh(c, .66), w or PU.OUT, 1)
    P.fill(ring(x, y, rx, ry, 44) - H * rx * .30, c, k=q)
    if curl:
        a = np.linspace(.4, 5.4, 26)
        P.line(np.stack([x + np.cos(a) * rx * (.18 + .10 * a), y + np.sin(a) * ry * (.18 + .10 * a)], 1), .004, INK, .015, k=q)
    leaf(P, np.stack([x - H[0] * rx * .62 + np.linspace(-.25, .25, 6) * rx, y - H[1] * ry * .80 + np.linspace(-.05, .18, 6) * ry], 1), min(rx, ry) * .22, mix(c, "#ffffff", .5), k=q)


def dome(P, D, c, y0, top=1.16, side=1.09, dip=0.0, seed=1, light=True):
    """a cap that sits on the round head; its lower edge at height y0, lower by dip where the face is"""
    v = np.linspace(-90, 90, 41)
    y = y0 + dip * np.cos(np.radians(v - D))
    low = PU.globe(v, y, 0)[0] * side
    a0, a1 = N.math.asin(y[-1]), N.math.pi - N.math.asin(y[0])
    A = np.linspace(a0, a1, 70)
    u = np.sin(np.linspace(0, np.pi, 70))
    q = np.vstack([np.stack([np.cos(A) * side, np.sin(A) * (side + (top - side) * u)], 1) * SC, low])
    P.fill(q + [.006, -.030], "#7d6fae", a=.26, k=ring(0, 0, HW, HH, 60))
    P.inked(q, sh(c, .66), PU.OUT, seed)
    P.fill(np.stack([np.cos(np.linspace(0, 6.28, 60)) * HW * 1.10, np.sin(np.linspace(0, 6.28, 60)) * HH * 1.20], 1) - away() * .075 + [0, .02], c, k=q)
    if light:
        t = np.radians(90 + CTX["side"] * np.linspace(18, 52, 9))
        leaf(P, np.stack([np.cos(t) * HW * .92, np.sin(t) * HH * (top - .16)], 1), .040, mix(c, "#ffffff", .45), k=q)
    return q, low


def cuff(P, q, low, h, c, ink=True):
    """a band along the lower edge"""
    up = low + [0, h * HH]
    if ink:
        P.line(up, .020, k=None if h < 0 else q)
    P.fill(np.vstack([low * [1.02, 1], up[::-1] * [1.02, 1]]), c, k=q)
    s = CTX["side"]
    P.fill(np.array([[s * .52 * HW, -HH], [s * .60 * HW, HH * 1.4], [s * 1.6 * HW, HH * 1.4], [s * 1.6 * HW, -HH]]), "#2a1740", a=.26, k=np.vstack([low, up[::-1]]))


def patch(D, l0, l1, y0, y1, k=1.10, n=16):
    """a piece that lies on the head between two longitudes; None when it is round the back"""
    v = np.linspace(l0, l1, n) + D
    v = (v - v.mean()) + near(v.mean())
    if v[-1] < -84 or v[0] > 84:
        return None
    v = np.clip(v, -88, 88)
    if v[-1] - v[0] < 6:
        return None
    a = PU.globe(v, np.full(n, y0), 0)[0] * k
    b = PU.globe(v, np.full(n, y1), 0)[0] * k
    return rounded(np.vstack([a, b[::-1]]), .010, 60)


def tongue(P, D, at, y0, c, reach=.46, drop=.16, half=56):
    """the peak of a cap, pointing to the longitude at"""
    a = np.linspace(-half, half, 41)
    v = np.radians(a + at + D)
    z, mid = np.cos(v), np.cos(np.radians(a * 90 / half))
    r = 1.05 + reach * mid ** .7
    show = z > -.2 if cos(rad(at + D)) > .25 else np.abs(np.sin(v)) * r > 1.0
    if show.sum() < 5:
        return
    base = np.stack([1.05 * np.sin(v), y0 + .10 * z * 0 + v * 0], 1)
    edge = np.stack([r * np.sin(v), y0 - .05 - drop * np.clip(z, 0, 1) * mid ** .8 - .04 * mid], 1)
    q = np.vstack([base[show], edge[show][::-1]]) * SC
    P.inked(q, c, PU.OUT * .9, 1)


def h_braid(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    a = rad(100 + deg)                                            # the braid hangs behind one ear
    if (cos(a) > -.05) == (layer == "over") or layer == "over" and abs(D) > 150:
        if layer == "over":
            plump(P, d, seed, D, head, "braid", puff_(1.16), [[(20, .84), (-14, .86), (-48, .54)], [(26, .92), (-24, .95), (-68, .50)], [(34, .80), (56, .56), (66, .30)]] + [[(g * l, .88), (g * (l - 12), .5), (g * (l - 26), .02)] for g in (-1, 1) for l in (150, 122)])
        x0, s = sin(a) * HW * 1.02, sin(a) + .001
        for i in range(6, -1, -1):
            t = i / 6
            r = .098 - .040 * t
            x = x0 + s * (.055 + .030 * sin(t * 2.6))
            y = -HH * .16 - i * .098
            ball(P, x + (.014 if i % 2 else -.014), y, r * .92, r * .80, c, PU.OUT * .8, False)
            P.line(PU.curve((x - r * .45, y + r * .30), (x, y - r * .30), (x + r * .45, y + r * .30), 10), .011, INK, .005)
        x, y = x0 + s * .070, -HH * .16 - 6.6 * .098
        lock(P, [(x, y - .01), (x + s * .02, y - .06), (x + s * .005, y - .115)], (.04, .075, .02), c, 1, 0)
        tie(P, x, y - .006, d["trim_c"], .036)
    elif layer == "over":
        plump(P, d, seed, D, head, "braid", puff_(1.16), [[(20, .84), (-14, .86), (-48, .54)], [(26, .92), (-24, .95), (-68, .50)], [(34, .80), (56, .56), (66, .30)]])
    if layer == "over":                                           # a flower over the other ear
        g, z = PU.globe([-62], [.52], D, 1.10)
        if z[0] > .05:
            flower(P, g[0][0], g[0][1], .042, d["trim_c"])


def flower(P, x, y, r, c, k=None):
    a = np.linspace(0, 2 * np.pi, 5, endpoint=False) + .3
    for w, col in ((.012, INK), (0, c)):
        for t in a:
            P.fill(ring(x + np.cos(t) * r * .72, y + np.sin(t) * r * .72, r * .58 + w, r * .58 + w, 16), col, k=k)
    P.fill(ring(x, y, r * .42, r * .42, 14), MUSTARD, k=k)


def h_backcap(P, d, seed, layer, deg, head):
    D, c = near(deg), d["cap_c"]
    if (cos(rad(180 + D)) > 0) == (layer == "over") and layer == "under" or layer == "under" and abs(sin(rad(D))) > .3 and abs(D) < 100:
        tongue(P, D, 180, .34, sh(c, .80))
    if layer == "under":
        return
    h_crop(P, d, seed, layer, deg, head)
    q, low = dome(P, D, c, .40, 1.17, 1.10, .06, seed)
    for l in (-60, 0, 60, 120, 180):                              # the seams
        strokes(P, D, [[(l + 8 * (l == 0), .46 if l else .84), (l, .8), (l, .99)]], q, 1.12, .010)
    ball(P, -sin(rad(D)) * 0, HH * 1.17, .030, .020, c, .014, False)
    w = patch(D, -26, 26, .50, .80, 1.10)                         # the gap over the strap shows the hair
    if w is not None:
        P.inked(w, d["hair_c"], .012, 1)
        s = patch(D, -28, 28, .47, .56, 1.115)
        P.inked(s, sh(c, .82), .012, 1)
    if abs(D) >= 100:
        tongue(P, D, 180, .34, sh(c, .80))


def h_bubble(P, d, seed, layer, deg, head):
    D = near(deg)
    big = ring(0, HH * .10, HW * 1.42, HH * 1.42, 90)
    if layer == "under":
        P.inked(big, "#cfe0ee", PU.OUT, seed)
        P.fill(big - away() * .05, "#e6f1f8", k=big)
        return
    h_crop(P, d, seed, layer, deg, head)
    rim = ring(0, -HH * 1.14, HW * .98, HH * .20, 60)
    P.inked(rim, GREY, PU.OUT, seed)
    P.fill(rim * [1, 1] + [0, .022], sh(GREY, 1.28), k=rim)
    P.fill(ring(0, -HH * 1.02, HW * .80, HH * .14, 50), "#e6f1f8", k=rim)
    P.fill(big, "#bfe2f5", a=.13)
    s = -CTX["side"]
    for r, w, a0, a1, al in ((1.26, .050, 20, 62, .85), (1.26, .042, 70, 80, .85), (1.28, .026, 200, 236, .5)):
        t = np.radians(np.linspace(a0, a1, 14))
        leaf(P, np.stack([s * np.cos(t) * HW * r, HH * .10 + np.sin(t) * HH * r], 1), w, "#ffffff", a=al)


def h_flattop(P, d, seed, layer, deg, head):
    if layer == "under":
        return
    D = near(deg)
    def box(z):
        s, c = np.abs(np.sin(np.radians(z))), np.abs(np.cos(np.radians(z)))
        return np.where(np.sin(np.radians(z)) > 0, ((s / 1.27) ** 5 + (c / 1.09) ** 5) ** -.2, 1.09)
    q = plump(P, d, seed, D, head, "crop", box, [[(g * l, .02), (g * (l + 2), .4), (g * l, .84)] for g in (-1, 1) for l in (72, 104, 140)])
    for x in (-.55, -.28, 0, .28, .55):
        P.line([(x * HW, HH * 1.20), (x * HW * .97, HH * (1.02 - .05 * abs(x)))], .017, INK, .004, k=q)


def h_topbun(P, d, seed, layer, deg, head):
    D = near(deg)
    x = -sin(rad(D)) * .30 * HW
    if (layer == "under") == (cos(rad(D)) > -.2):
        if layer == "over":
            plump(P, d, seed, D, head, "topbun", puff_(1.12), [[(g * l, .0), (g * (l - 4), .5), (g * (l - 8), .90)] for g in (-1, 1) for l in (120, 160)])
        ball(P, x, HH * 1.34, .135, .118, d["hair_c"])
        P.inked(ring(x, HH * 1.10, .080, .030, 30, 2.6), d["trim_c"], .014, 1)
    elif layer == "over":
        plump(P, d, seed, D, head, "topbun", puff_(1.12), [[(g * 22, .84), (g * 12, .92), (g * 2, .99)] for g in (-1, 1)] + [[(g * 48, .64), (g * 40, .84), (g * 20, .97)] for g in (-1, 1)] + [[(g * 100, .10), (g * 110, .5), (g * 130, .88)] for g in (-1, 1)])


def h_widowpeak(P, d, seed, layer, deg, head):
    if layer == "over":
        plump(P, d, seed, near(deg), head, "widowpeak", puff_(1.18), [[(g * a, b), (g * (a + 6), (b + .98) / 2 + .05), (g * (a + 14), .985)] for g in (-1, 1) for a, b in ((14, .80), (38, .82), (62, .56))] + [[(g * l, -.4), (g * l, .1), (g * (l - 6), .7)] for g in (-1, 1) for l in (112, 150)])


def straw(P, D, c, band, y0=.52, wide=1.62, top=1.46, seed=1):
    """a round straw hat, the same from every side"""
    b = ring(0, HH * y0, HW * wide, HH * .17, 70)
    P.inked(b, sh(c, .78), PU.OUT, seed)
    P.fill(b + [0, .020], c, k=b)
    q = np.vstack([spl([(-.92, y0 + .04), (-.98, y0 + .40), (-.74, top - .10), (0, top), (.74, top - .10), (.98, y0 + .40), (.92, y0 + .04)], 60), spl([(.92, y0 + .04), (0, y0 - .10), (-.92, y0 + .04)], 20)]) * SC
    P.inked(q, sh(c, .72), PU.OUT * .9, seed)
    P.fill(q * [.98, 1] - away() * .07, c, k=q)
    u = np.linspace(-1.1, 1.1, 24)
    for g, col in ((.03, INK), (0, band)):
        P.fill(np.vstack([np.stack([u, y0 + .00 + .12 * u * u - g], 1), np.stack([u, y0 + .17 + .12 * u * u + g], 1)[::-1]]) * SC, col, k=q)
    for y in (.34, .52, .70):
        P.line(np.stack([u, y0 + y + .10 * u * u], 1) * SC, .008, sh(c, .60), .008, k=q)
    return b


def h_veil(P, d, seed, layer, deg, head):
    net = np.vstack([spl([(-1.34, .70), (-1.40, -.05), (-1.18, -.86), (-.70, -1.20), (0, -1.28), (.70, -1.20), (1.18, -.86), (1.40, -.05), (1.34, .70)], 60)]) * SC
    if layer == "under":
        P.inked(net, "#d9d3c4", PU.OUT * .8, seed)
        return
    h_crop(P, d, seed, layer, deg, head)
    P.fill(net, "#6f6a60", a=.10)
    for x in np.linspace(-1.3, 1.3, 14):                          # the net: so fine that the face stays clear
        P.line(np.stack([np.full(12, x) * np.linspace(1, .72, 12), np.linspace(.7, -1.3, 12)], 1) * SC, .0045, "#5a5348", .0045, a=.30, k=net)
    for y in np.linspace(.35, -1.15, 9):
        P.line(np.stack([np.linspace(-1.5, 1.5, 14), y - .08 * (1 - np.linspace(-1, 1, 14) ** 2)], 1) * SC, .0045, "#5a5348", .0045, a=.30, k=net)
    straw(P, near(deg), d["cap_c"], d["trim_c"], .70, 1.62, 1.56, seed)


def h_pomp(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    sn, cs = sin(rad(D)), cos(rad(D))
    x, w, H = sn * .34 * HW, HW * (.94 - .10 * abs(sn)), away()
    def roll():
        q = rounded(np.array([(-1.0, .02), (-1.08, .34), (-.80, .74), (-.20, .92), (.44, .86), (.96, .56), (1.04, .18), (.86, -.06), (.30, -.12), (-.40, -.12)]) * [w, HH * .80] * [1 if sn >= -.05 else -1, 1] + [x, HH * .74], .030, 120)
        P.inked(q, sh(c, .60), PU.OUT, seed)
        P.fill(q - H * .050, sh(c, 1.12), k=q)
        g = 1 if sn >= -.05 else -1
        for i in range(3):
            r = 1 - i * .26
            P.line(spl(np.array([(-.86 * r, .06), (-.60 * r, .50 * r + .08), (0, .66 * r + .08), (.62 * r, .42 * r + .08)]) * [w * g, HH * .80] + [x, HH * .74], 26), .022, INK, .004, k=q)
        leaf(P, np.array([(-.66, .52), (-.40, .70), (-.05, .78)]) * [w * g, HH * .80] + [x, HH * .74], .030, mix(c, "#ffffff", .45), k=q)
    if layer == "under":
        if cs <= -.2:
            roll()
        return
    h_crop(P, d, seed, layer, deg, head)
    if cs > -.2:
        roll()


def h_horns(P, d, seed, layer, deg, head):
    D, c = near(deg), d["cap_c"]

    def horn(sd):
        s, o = sin(rad(sd * 90 + deg)), sin(rad(sd * 112 + deg))
        x0 = s * .92 * HW
        lock(P, [(x0, HH * .74), (x0 + o * .15, HH * .82), (x0 + o * .25, HH * 1.16), (x0 + o * .20, HH * 1.62)], (.13, .13, .095, .012), "#efe4cc", seed, 0)
        P.inked(ring(x0 + o * .015, HH * .75, .035 + .040 * abs(cos(rad(sd * 90 + deg))), .080, 24), d["trim_c"], .014, 1)
    if layer == "over":
        PU.FRINGE["short"]
        h_crop(P, d, seed, layer, deg, head)
    for sd in (-1, 1):
        if (cos(rad(sd * 90 + deg)) > .02) == (layer == "over") and layer == "under":
            horn(sd)
    if layer == "under":
        return
    q, low = dome(P, D, c, .46, 1.24, 1.10, -.02, seed)
    for l in (0, 90, 180, 270):
        e = patch(D, l - 7, l + 7, .50, .985, 1.13)
        if e is not None:
            P.fill(PU.grow(e, .010, 0, 0), INK, k=q)
            P.fill(e, d["trim_c"], k=q)
    cuff(P, q, low, .20, d["trim_c"])
    for l in range(0, 360, 30):
        g, z = PU.globe([l], [.55], D, 1.10)
        if z[0] > .12:
            P.fill(ring(g[0][0], g[0][1], .014 * max(.4, z[0]), .014, 14), INK)
            P.fill(ring(g[0][0] - .002, g[0][1] + .002, .009 * max(.4, z[0]), .009, 12), "#fff2c0")
    for sd in (-1, 1):
        if cos(rad(sd * 90 + deg)) > .02:
            horn(sd)


def h_nemes(P, d, seed, layer, deg, head):
    D, c, b = near(deg), d["hair_c"], d["trim_c"]
    if layer == "under":
        q = rounded(np.array([(-.90, .80), (-1.22, .40), (-1.46, -.20), (-1.44, -.78), (-1.10, -1.04), (0, -1.10), (1.10, -1.04), (1.44, -.78), (1.46, -.20), (1.22, .40), (.90, .80), (0, 1.0)]) * SC, .020, 120)
        P.inked(q, sh(c, .86), PU.OUT, seed)
        for y in np.arange(.55, -1.1, -.26):
            P.line(spl([(-1.6, y - .20), (0, y + .10), (1.6, y - .20)], 24) * SC, .036, b, .036, k=q)
        return
    q = plump(P, d, seed, D, head, "nemes", puff_(1.15, 1.12), [])
    for y in (.80, .52, .22, -.08, -.38, -.68):                   # stripes that run round the cloth
        v = np.linspace(-88, 88, 40)
        l = near(1) * 0 + v - D
        lon, low = N.round_hairline("nemes")
        g = PU.globe(v, np.full(40, y), 0)[0] * 1.10
        keep = y > np.interp(l, lon, low) + .05
        for a_ in np.split(np.arange(40), np.flatnonzero(np.diff(keep.astype(int))) + 1):
            if keep[a_[0]] and len(a_) > 3 and y < .7:
                P.line(g[a_], .036, b, .036, k=q)
    e = patch(D, -58, 58, .60, .74, 1.10)
    if e is not None:
        P.inked(e, MUSTARD, .014, 1)
    for sd in (-1, 1):                                            # the two flaps on the chest
        z, x = cos(rad(sd * 66 + deg)), sin(rad(sd * 66 + deg)) * HW * 1.06
        if z > .12:
            w = .055 + .055 * z
            f = rounded(np.array([(x - w * .8, HH * -.10), (x + w * .8, HH * -.10), (x + w, -HH * 1.72), (x - w, -HH * 1.72)]), .012, 70)
            P.inked(f, c, PU.OUT * .8, 1)
            for y in np.arange(-.34, -1.7, -.25):
                P.line([(x - w * 1.2, y * HH), (x + w * 1.2, y * HH)], .034, b, .034, k=f)
    g, z = PU.globe([0], [.84], D, 1.14)
    if z[0] > .1:                                                 # the little snake on the forehead
        x, y = g[0]
        lock(P, [(x, y - .05), (x - .010, y + .02), (x + .004, y + .075), (x + .004 + .02 * sin(rad(D)), y + .11)], (.030, .046, .050, .026), MUSTARD, 1, 0)


def h_swimcap(P, d, seed, layer, deg, head):
    if layer == "under":
        return
    D, c = near(deg), d["hair_c"]
    q, low = dome(P, D, c, -.02, 1.09, 1.06, .56, seed)
    P.line(low, .010, sh(c, .6))
    for y in (.80, .88):
        P.line(PU.globe(np.linspace(-90, 90, 30), np.full(30, y), 0)[0] * 1.06, .022, WHITE, .022, k=q)
    v = np.linspace(-90, 90, 40)
    P.line(PU.globe(v, .60 - .16 * (1 - np.cos(np.radians(v - D))), 0)[0] * 1.07, .030, k=q)
    P.line(PU.globe(v, .60 - .16 * (1 - np.cos(np.radians(v - D))), 0)[0] * 1.07, .014, DARK, .014, k=q)
    for sd in (-1, 1):                                            # goggles pushed up
        e = patch(D, sd * 20 - 15, sd * 20 + 15, .55, .79, 1.10)
        if e is not None:
            P.inked(e, CORAL, .015, 1)
            i = patch(D, sd * 20 - 10, sd * 20 + 10, .60, .74, 1.10)
            if i is not None:
                P.fill(i, "#5fb7d8")
                P.fill(i * [1, 1] + [-.012, .016], "#c9ecf7", k=i)


def h_pompom(P, d, seed, layer, deg, head):
    D, c = near(deg), d["cap_c"]
    if layer == "under":
        a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        r = .105 * (1 + .07 * np.abs(np.sin(a * 5)))
        q = np.stack([np.cos(a) * r, HH * 1.40 + np.sin(a) * r], 1)
        P.inked(q, sh(WHITE, .80), PU.OUT, 1)
        P.fill(q - away() * .032, WHITE, k=q)
        return
    h_crop(P, d, seed, layer, deg, head)
    q, low = dome(P, D, c, .34, 1.20, 1.10, .10, seed)
    strokes(P, D, [[(l, .60), (l, .82), (l, .985)] for l in range(0, 360, 24)], q, 1.12, .011)
    v = np.linspace(-90, 90, 41)
    y = .34 + .10 * np.cos(np.radians(v - D))
    lo_, up = PU.globe(v, y - .03, 0)[0] * 1.15, PU.globe(v, y + .22, 0)[0] * 1.17
    k = rounded(np.vstack([lo_, up[::-1]]), .010, 120)
    P.inked(k, WHITE, .022, 1)
    for l in range(0, 360, 14):
        w = near(l + D)
        if abs(w) < 84:
            yy = np.interp(w, v, y)
            P.line(PU.globe([w, w], [yy, yy + .19], 0)[0] * 1.16, .008, "#b9b4c4", .008, k=k)
    e = patch(D, -50, 50, .60, .92, 1.20)                         # ski goggles pushed up
    if e is not None:
        P.inked(e, DARK, .016, 1)
        i = patch(D, -42, 42, .66, .86, 1.21)
        if i is not None:
            P.fill(i, "#f0a23a")
            P.fill(i + [0, .030], "#ffd98a", k=i)
            leaf(P, i[4:14], .012, "#ffffff", k=i, a=.8)


def h_dreads(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    def tails(front):
        L = []
        for i, l in enumerate(range(62, 300, 17)):
            z = cos(rad(l + D))
            if (z > .02) == front:
                L.append((z, i, l))
        for z, i, l in sorted(L):
            s = sin(rad(l + D))
            x0, y0 = s * HW * .96, HH * (.34 + .06 * (i % 2))
            o = s * .055 + .012 * (1 if i % 2 else -1)
            lock(P, [(x0, y0), (x0 + o, y0 - .10), (x0 + o * 1.4, y0 - .22 - .02 * (i % 3)), (x0 + o * 1.1, y0 - .31 - .03 * (i % 3))], (.075, .086, .080, .050), c, i, 0)
            y = y0 - .235 - .02 * (i % 3)
            if i % 3 == 0:
                P.inked(ring(x0 + o * 1.35, y, .040, .018, 16, 3), d["trim_c"], .010, 1)
    if layer == "under":
        return tails(False)
    q = plump(P, d, seed, D, head, "topbun", puff_(1.18), [[(g * l, .52), (g * (l + 3), .78), (g * (l * .8), .97)] for g in (-1, 1) for l in (14, 44, 78, 112, 146)])
    tails(True)
    v = np.linspace(-89, 89, 30)
    P.line(PU.globe(v, np.full(30, .56), 0)[0] * 1.10, .070)
    P.line(PU.globe(v, np.full(30, .56), 0)[0] * 1.10, .044, d["trim_c"], .044)


def drape(P, D, c, seed, over):
    x = -sin(rad(D)) * .24
    q = rounded(np.array([(-.70, .90), (-1.16, .30), (-1.24, -.40), (-1.30, -1.10), (-1.02, -1.52), (-.50, -1.46), (0, -1.60), (.50, -1.46), (1.02, -1.52), (1.30, -1.10), (1.24, -.40), (1.16, .30), (.70, .90)]) * [HW * (1 - .22 * abs(sin(rad(D)))), HH] + [x * HW, 0], .016, 160)
    P.inked(q, sh(c, .64), PU.OUT, seed)
    P.fill(q - away() * .055, c if over else sh(c, .82), k=q)
    for u in (-.86, -.55, -.2, .2, .55, .86) if over else (-1.05, 1.05):
        P.line(spl([(u * .7 + x, .70), (u * .98 + x, -.3), (u * .92 + x, -1.36)], 24) * SC, .004, INK, .019, k=q)


def h_flow(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    if layer == "under":                                          # two curtains; the chest between them stays free
        if cos(rad(D)) < -.1:
            return
        for sd in (-1, 1):
            if sd * D + 62 > 100:
                continue
            i, o = sin(rad(D + sd * 62)), sd * (1.16 + .08 * abs(cos(rad(D))))
            q = rounded(np.array([(i * .6, .60), (o * .92, .60), (o, .10), (o * 1.02, -.60), (o * 1.06, -1.20), (o * .93, -1.66), ((o * .6 + i * .4), -1.80), (i + .02 * sd, -1.60), (i - .02 * sd, -1.10), (i * .9, -.5)]) * SC, .018, 130)
            P.inked(q, sh(c, .64), PU.OUT, seed)
            P.fill(q - away() * .040, sh(c, .94), k=q)
            for t in (.30, .62):
                x = i + (o - i) * t
                P.line(spl([(x, -.30), (x * 1.02, -.95), (x * 1.01, -1.62)], 20) * SC, .004, INK, .017, k=q)
        return
    plump(P, d, seed, D, head, "pigtails", puff_(1.13), [[(g * a, b) for a, b in q] for g in (-1, 1) for q in ([(10, .88), (36, .72), (62, .30)], [(18, .96), (62, .76), (84, .20)])] + [[(0, .80), (0, .92), (0, .995)]])
    if cos(rad(D)) < -.1:
        drape(P, D, c, seed, True)
    v = np.linspace(-89, 89, 40)
    y = .46 + .10 * np.cos(np.radians(v - D))
    for w, col in ((.056, INK), (.034, d["trim_c"])):
        P.line(PU.globe(v, y, 0)[0] * 1.10, w, col, w)
    for l in range(0, 360, 36):
        w = near(l + D)
        if abs(w) < 80:
            g = PU.globe([w], [np.interp(w, v, y)], 0)[0][0] * 1.10
            P.fill(ring(g[0], g[1], .011, .011, 12), CREAM)


def h_wig(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    def rolls(front):
        for l, r in ((78, 1), (112, .9), (146, .9), (180, .9), (214, .9), (248, .9), (282, 1)):
            z, s = cos(rad(l + D)), sin(rad(l + D))
            if (z > .02) != front:
                continue
            for y in (-.62, -.34, -.06):
                w = .060 + .035 * abs(z)
                q = ring(s * HW * 1.10, y * HH, w, .052, 34, 2.6)
                P.inked(q, sh(c, .76), .022, 1)
                P.fill(q - away() * .016, c, k=q)
                a = np.linspace(.2, 5, 20)
                P.line(np.stack([s * HW * 1.10 + np.cos(a) * w * (.08 + .10 * a), y * HH + np.sin(a) * .046 * (.08 + .10 * a)], 1), .004, INK, .010, k=q)
    if layer == "under":
        return rolls(False)
    q = plump(P, d, seed, D, head, "topbun", puff_(1.18, 1.12), [])
    for y in (.93, .78, .60, .40, .20):
        v = np.linspace(-88, 88, 60)
        lon, low = N.round_hairline("topbun")
        keep = y > np.interp(v - D, lon, low) + .07
        g = PU.globe(v, y + .035 * np.abs(np.sin(np.radians((v - D) * 6))), 0)[0] * 1.08
        for a_ in np.split(np.arange(60), np.flatnonzero(np.diff(keep.astype(int))) + 1):
            if keep[a_[0]] and len(a_) > 5:
                P.line(g[a_], .013, INK, .008, k=q)
    rolls(True)


def h_jester(P, d, seed, layer, deg, head):
    D, a, b = near(deg), d["body_c"], d["body_c2"]

    def horn(sd):
        s, o = sin(rad(sd * 92 + deg)), sin(rad(sd * 118 + deg))
        x0, c = s * .62 * HW, a if sd < 0 else b
        lock(P, [(x0, HH * .92), (x0 + o * .13, HH * 1.24), (x0 + o * .33, HH * 1.36), (x0 + o * .47, HH * .98), (x0 + o * .47, HH * .66)], (.22, .27, .20, .13, .05), c, seed, 1)
        ball(P, x0 + o * .47, HH * .52, .046, .046, "#f5cf55", .016, False)
        P.line([(x0 + o * .47, HH * .50), (x0 + o * .47, HH * .40)], .012)
    for sd in (-1, 1):
        if cos(rad(sd * 92 + deg)) <= .02 and layer == "under":
            horn(sd)
    if layer == "under":
        return
    q, low = dome(P, D, a, .40, 1.14, 1.09, .08, seed, False)
    e = [patch(D, 0, 90, -.3, .999, 1.2, 24), patch(D, 90, 180, -.3, .999, 1.2, 24)]
    for i in e:
        if i is not None:
            P.fill(i, b, k=q)
    s = CTX["side"]
    P.fill(np.array([(s * .60, -.2), (s * .52, 1.3), (s * 1.5, 1.3), (s * 1.5, -.2)]) * SC, "#2a1740", a=.28, k=q)
    for sd in (-1, 1):
        if cos(rad(sd * 92 + deg)) > .02:
            horn(sd)
    v = np.linspace(-90, 90, 41)
    y = .40 + .08 * np.cos(np.radians(v - D))
    k = rounded(np.vstack([PU.globe(v, y - .02, 0)[0] * 1.12, PU.globe(v, y + .14, 0)[0][::-1] * 1.14]), .008, 100)
    P.inked(k, d["trim_c"], .020, 1)


def h_paper(P, d, seed, layer, deg, head):
    if layer == "under":
        return
    h_crop(P, d, seed, layer, deg, head)
    w = 1 - .16 * abs(cos(rad(deg)))
    q = rounded(np.array([(-1.02 * w, .56), (-1.10 * w, 1.06), (-.92 * w, 1.22), (0, 1.44), (.92 * w, 1.22), (1.10 * w, 1.06), (1.02 * w, .56), (.5 * w, .50), (0, .48), (-.5 * w, .50)]) * SC, .012, 120)
    P.fill(q + [.006, -.03], "#7d6fae", a=.26, k=head)
    P.inked(q, sh(WHITE, .80), PU.OUT, seed)
    P.fill(q - away() * .06, WHITE, k=q)
    u = np.linspace(-1.3, 1.3, 20)
    for y in (.66, .80):
        P.line(np.stack([u, y + .05 * u * u], 1) * SC, .026, d["trim_c"] if y < .7 else CORAL, .026, k=q)
    P.line(spl([(-1.02 * w, 1.02), (0, 1.16), (1.02 * w, 1.02)], 24) * SC, .014, INK, .014, k=q)


def h_dino(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    sn, cs = sin(rad(D)), cos(rad(D))
    def crest(front):
        for f in (100, 124, 148, 172):
            z = cos(rad(f)) * cs
            if (z > -.02) != front:
                continue
            e = np.array([sn * cos(rad(f)), sin(rad(f))])
            b = e * [HW * 1.12, HH * 1.12]
            n = np.array([-e[1], e[0]]) if abs(sn) > .35 else np.array([1, 0.0])
            t = e * [1, 1] + [0, .35]
            q = rounded(np.array([b - n * .075, b + t * .125, b + n * .075, b - t * .03]), .010, 60)
            P.inked(q, d["trim_c"], .022, 1)
    if layer == "under":
        q = ring(-.13 * sn * HW, 0, HW * 1.20, HH * 1.18, 90)
        P.inked(q, sh(c, .66), PU.OUT, seed)
        P.fill(q - away() * .05, sh(c, .86), k=q)
        return crest(False)
    t = np.radians(np.linspace(90, 450, 121)[:-1])                  # the round opening for the face, a circle on the ball
    A, x3 = rad(57), np.zeros((120, 3))
    x3[:] = np.stack([np.cos(t) * sin(A), np.sin(t) * sin(A) * .98 - .05, np.full(120, cos(A))], 1)
    X, Z = x3[:, 0] * cs + x3[:, 2] * sn, x3[:, 2] * cs - x3[:, 0] * sn
    e, see = np.stack([X * HW, x3[:, 1] * HH], 1), Z > 0
    mid = np.array([-.13 * sn * HW, 0])
    arc = lambda a0, a1, n=90: mid + np.stack([np.cos(np.linspace(a0, a1, n)) * HW * 1.165, np.sin(np.linspace(a0, a1, n)) * HH * 1.145], 1)
    if see.all():
        q, edge = np.vstack([arc(np.pi / 2, np.pi * 2.5), e, e[:1]]), np.vstack([e, e[:1]])
    elif not see.any():
        q, edge = arc(0, 2 * np.pi), None
    else:
        i = next(j for j in range(120) if see[j] and not see[j - 1])
        edge = np.array([e[(i + j) % 120] for j in range(int(see.sum()))])
        a0, a1 = (N.math.atan2(p[1] / HH, p[0] / HW) for p in (edge[-1], edge[0]))
        g = -1                                                      # the long way round, behind the head
        while (a1 - a0) * g < 0:
            a1 += 2 * np.pi * g
        q = np.vstack([edge, arc(a0, a1)])
    P.fill(q, sh(c, .70))
    P.fill(ring(mid[0], .01, HW * 1.17, HH * 1.17, 80) - away() * .060, c, k=q)
    if edge is not None:
        P.line(edge, .026, INK, .026)
        for a_ in (0, 9, 18, -9, -18):                             # teeth along the top of the opening
            j = [(a_ + o) % 120 for o in (-3, 0, 3)]
            if Z[j].min() > .08:
                w = np.array([e[j[0]], e[j[1]] * [1, 1] - [0, .034], e[j[2]]])
                P.fill(PU.grow(w, .009, 0, 0), INK)
                P.fill(w, WHITE)
    for l, y, r in ((70, .62, .034), (-76, .50, .040), (118, .30, .044), (-128, .58, .040), (160, -.1, .046), (-165, -.4, .042), (96, -.20, .034)):
        g, z = PU.globe([l], [y], D, 1.10)
        if z[0] > .2:
            P.fill(ring(g[0][0], g[0][1], r * z[0], r, 20), sh(c, .78), k=q)
    crest(True)
    for sd in (-1, 1):                                            # its eyes on top
        z, x = cos(rad(sd * 40 + deg)), sin(rad(sd * 40 + deg))
        if z > -.15:
            ball(P, x * HW * .72, HH * 1.10, .066, .066, c, .022, False)
            P.fill(ring(x * HW * .72 + .010 * sn, HH * 1.11, .040, .042, 22), WHITE)
            P.fill(ring(x * HW * .72 + .020 * sn, HH * 1.105, .018, .024, 16), INK)


def h_beehive(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    if layer == "under":
        q = rounded(np.array([(-.90, .50), (-.98, .95), (-.80, 1.40), (-.52, 1.74), (0, 1.92), (.52, 1.74), (.80, 1.40), (.98, .95), (.90, .50)]) * SC, .016, 120)
        P.inked(q, sh(c, .64), PU.OUT, seed)
        P.fill(q - away() * .065, c, k=q)
        for i, y in enumerate((1.12, 1.38, 1.62)):                # it winds upwards
            w = (1.0, .84, .58)[i]
            P.line(spl([(-w, y - .06), (-w * .3, y - .16), (w * .5, y - .02), (w, y + .12)], 26) * SC, .005, INK, .022, k=q)
        leaf(P, np.array([(-.62, 1.10), (-.60, 1.35), (-.40, 1.60)]) * SC * [CTX["side"], 1], .034, mix(c, "#ffffff", .32), k=q)
        return
    plump(P, d, seed, D, head, "topbun", puff_(1.14), [[(g * 20, .84), (g * 34, .92), (g * 60, .96)] for g in (-1, 1)] + [[(g * 52, .60), (g * 66, .74), (g * 96, .86)] for g in (-1, 1)] + [[(g * 160, -.1), (g * 150, .4), (g * 130, .86)] for g in (-1, 1)])
    v = np.linspace(-90, 90, 40)
    g = PU.globe(v, np.full(40, .80), 0)[0] * 1.13                # a string of pearls round it
    P.line(g, .020)
    for l in range(0, 360, 15):
        w = near(l + D)
        if abs(w) < 84:
            e = PU.globe([w], [.80], 0)[0][0] * 1.13
            P.fill(ring(e[0], e[1], .021, .021, 16), INK)
            P.fill(ring(e[0], e[1], .014, .014, 14), WHITE)


def h_buns(P, d, seed, layer, deg, head):
    D, c = near(deg), d["hair_c"]
    def bun(sd):
        s = sin(rad(sd * 90 + deg))
        ball(P, s * .72 * HW - .02 * sin(rad(D)), HH * 1.04, .122, .116, c)
    for sd in (-1, 1):
        if layer == "under" and cos(rad(sd * 90 + deg)) <= .30:
            bun(sd)
    if layer == "under":
        return
    plump(P, d, seed, D, head, "pigtails", puff_(1.10), [[(g * a, b) for a, b in q] for g in (-1, 1) for q in ([(12, .86), (34, .86), (56, .78)], [(56, .34), (62, .56), (72, .74)], [(164, -.02), (158, .30), (140, .66)], [(134, .0), (126, .32), (112, .62)])] + [[(0, .80), (0, .92), (0, .995)]])
    for sd in (-1, 1):
        if cos(rad(sd * 90 + deg)) > .30:
            bun(sd)
    v = np.linspace(-89, 89, 40)
    y = .52 + .10 * np.cos(np.radians(v - D)) + .02
    for w, col in ((.070, INK), (.046, d["trim_c"])):
        P.line(PU.globe(v, y + .10, 0)[0] * 1.09, w, col, w)
    P.line(PU.globe(v, y + .10, 0)[0] * 1.09, .012, WHITE, .012)


N.HAIR.update({k[2:]: f for k, f in list(globals().items()) if k.startswith("h_") and k != "h_crop"})

# ---------------------------------------------------------------- clothes
WR.SKIRT.update(florist=(.30, .22), boxer=(.42, .12), ballerina=(.13, 1.9), magician=(.46, .24), beekeeper=(.10, .05), viking=(.24, .16), pharaoh=(.40, .10), judge=(.60, .22), diva=(.56, .40), icecream=(.22, .12), rollerskater=(.10, .20), hippie=(.08, .10))
U = np.linspace(-1.3, 1.3, 26)


def stripes(s, step, w, col, v0=-.4, off=0.0):
    """upright stripes round the whole body, so none are missing from the side"""
    for l in np.arange(-180, 180, step):
        a = near(l + off + s.phi)
        if abs(a) < 88:
            s.P.line(s.M0(np.stack([np.full(16, 1.10 * sin(rad(a))), np.linspace(1.14, v0, 16)], 1)), w * (.35 + .65 * cos(rad(a))), col, w * (.35 + .65 * cos(rad(a))), k=s.b)


def neck(s, col, v=.60, w=.44):
    s.F([(-w, 1.14), (w, 1.14), (.02, v), (-.02, v)], col)
    s.L([(-w, 1.12), (-.02, v)], .014)
    s.L([(w, 1.12), (.02, v)], .014)


def collar(s, col, v=.80):
    for sd in (-1, 1):
        s.box([(sd * .03, v + .06), (sd * .30, v - .03), (sd * .56, .94), (sd * .48, 1.14), (sd * .12, 1.12)], col, .012)


def star(s, u, v, r, col):
    a = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 10, endpoint=False)
    k = np.where(np.arange(10) % 2, .46, 1)
    s.box([(u + np.cos(t) * r * j, v + np.sin(t) * r * j * .37) for t, j in zip(a, k)], col, .010)


def hem(s, col, v0=-1.0, v1=None):
    s.band(v0, -s.hang + .05 if v1 is None else v1, col, .010)


@outfit
def florist(s):
    """green dress, cream apron with a pocket full of flowers"""
    hem(s, sh(s.c, .82))
    if s.front:
        collar(s, sh(s.c, 1.2))
        s.box([(-.50, .80), (.50, .80), (.60, .40), (.90, .34), (.94, -.36), (-.94, -.36), (-.90, .34), (-.60, .40)], s.c2, .014, .16)
        s.L([(-.88, .33), (0, .30), (.88, .33)], .016)
        for u, v, col in ((-.24, .20, s.trim), (.02, .25, MUSTARD), (.28, .20, CORAL)):
            s.L([(u, v), (u * .8, .02)], .012, "#3f7a3a", .012)
            x, y = s.M([(u, v)])[0]
            flower(s.P, x, y, .034, col, s.b)
        s.box([(-.42, .10), (.42, .10), (.36, -.16), (-.36, -.16)], sh(s.c2, .94), .013)
    else:
        for sd in (-1, 1):
            s.L([(sd * .40, 1.1), (0, .66), (-sd * .8, .36)], .050)
            s.L([(sd * .40, 1.1), (0, .66), (-sd * .8, .36)], .030, s.c2, .030)
        s.band(.28, .35, s.c2, .014)
        s.box([(-.05, .32), (-.34, .44), (-.34, .22)], s.c2)
        s.box([(.05, .32), (.34, .44), (.34, .22)], s.c2)
    s.shade()


@outfit
def skater(s):
    """big tee with a stripe, a checked shirt tied round the waist"""
    s.band(.50, .60, s.c2, .012)
    if s.front:
        s.L([(-.44, 1.06), (0, .88), (.44, 1.06)], .034, sh(s.c, .74), .034)
        s.L([(-.46, 1.02), (0, .84), (.46, 1.02)], .012)
        s.box([(-.12, .78), (.10, .78), (.02, .70), (.16, .70), (-.08, .56), (-.02, .66), (-.16, .66)], DARK, .004)
    s.band(-.2, .22, s.trim, .018)
    for u in np.linspace(-1.15, 1.15, 11):
        s.L([(u, .22), (u, -.1)], .012, sh(s.trim, .55), .012)
    for v in (.15, .05):
        s.P.line(s.M0(np.stack([U, U * 0 + v], 1)), .010, CREAM, .010, k=s.b)
    if s.front:
        for sd in (-1, 1):
            s.box([(sd * .02, .20), (sd * .26, .16), (sd * .30, -.10), (sd * .10, -.10)], sh(s.trim, 1.15), .013)
        s.box([(-.12, .24), (.12, .24), (.12, .12), (-.12, .12)], s.trim, .013)
    s.folds(((-.84, .46), (-.66, .40), (-.56, .30)), ((.86, .44), (.70, .38), (.62, .30)))
    s.shade()


@outfit
def astronaut(s):
    """white space suit: control box, two hoses, patches, orange stripes"""
    s.band(.12, .20, GREY, .016)
    s.band(.86, 1.2, sh(s.c, .84), .014)
    if s.front:
        for sd in (-1, 1):
            s.L([(sd * .20, .62), (sd * .66, .74), (sd * .80, .92)], .052)
            s.L([(sd * .20, .62), (sd * .66, .74), (sd * .80, .92)], .030, s.c2 if sd < 0 else s.trim, .030)
        s.box([(-.40, .66), (.40, .66), (.40, .34), (-.40, .34)], "#cfd4e0", .015)
        s.box([(-.28, .60), (.04, .60), (.04, .48), (-.28, .48)], "#2f5a78", .009)
        s.dot(.24, .56, CORAL, .016)
        s.dot(.24, .44, MUSTARD, .016)
        s.L([(-.24, .41), (.04, .41)], .014)
        s.box([(-.12, .225), (.12, .225), (.12, .10), (-.12, .10)], MUSTARD, .010)
        s.folds(((-.86, .06), (-.6, .02), (-.4, .05)), ((.86, .06), (.6, .02), (.4, .05)))
    else:
        s.box([(-.66, .92), (.66, .92), (.66, .22), (-.66, .22)], sh(s.c, .92), .018)
        s.box([(-.40, .80), (.40, .80), (.40, .62), (-.40, .62)], s.trim, .011)
        for u in (-.3, 0, .3):
            s.L([(u, .52), (u, .32)], .014)
    s.shade()


@outfit
def boxer(s):
    """shiny boxing robe with a wide shawl collar and a sash"""
    hem(s, s.trim)
    if s.front:
        s.F([(-.40, 1.14), (.40, 1.14), (.05, .40), (-.05, .40)], "#fff7e8")
        s.L([(-.10, .72), (.10, .72)], .010, "#d8c8b0", .010)
        for sd in (1, -1):
            s.box([(sd * .02, .28), (-sd * .14, .36), (sd * .24, .74), (sd * .30, 1.15), (sd * .62, 1.15), (sd * .56, .70)], s.trim, .015, .18)
        s.L([(.04, .24), (.07, -.8)], .015)
    else:
        s.L([(-.66, 1.02), (0, .84), (.66, 1.02)], .060)
        s.L([(-.66, 1.02), (0, .84), (.66, 1.02)], .036, s.trim, .036)
        star(s, 0, .58, .42, s.trim)
    s.band(.22, .32, s.c2, .018)
    if s.front:
        s.box([(-.02, .27), (-.30, .38), (-.34, .20)], s.c2, .013)
        s.box([(.10, .25), (.26, .25), (.36, -.18), (.16, -.20)], s.c2, .013)
        s.folds(((-.76, .10), (-.70, -.06), (-.74, -.24)), ((.76, .10), (.70, -.06), (.76, -.24)))
    s.shade()


@outfit
def ballerina(s):
    """leotard and a stiff tutu of net"""
    if s.front:
        s.F([(-.52, 1.14), (.52, 1.14), (.30, .82), (0, .74), (-.30, .82)], "#fff7e8")
        s.L([(-.56, 1.12), (-.30, .82), (0, .74), (.30, .82), (.56, 1.12)], .016)
        s.dot(0, .73, s.trim, .020)
        s.L([(0, .68), (0, .28)], .009, sh(s.c, .6), .009)
        for sd in (-1, 1):
            s.L([(sd * .50, .72), (sd * .34, .30)], .010, sh(s.c, .6), .006)
    else:
        for v in (.70, .56, .42):
            s.L([(-.12, v + .03), (.12, v - .03)], .012, s.trim, .012)
            s.L([(.12, v + .03), (-.12, v - .03)], .012, s.trim, .012)
    s.P.fill(s.M0(np.vstack([np.stack([U, .10 + .02 * np.sin(U * 9)], 1), np.stack([np.full(20, 1.3), np.linspace(.1, -1, 20)], 1), np.stack([U, U * 0 - 1], 1)[::-1], np.stack([np.full(20, -1.3), np.linspace(-1, .1, 20)], 1)])), s.c2, k=s.b)
    for u in np.linspace(-1, 1, 15):
        s.P.line(s.M0(np.linspace((u * .92, .10), (u, -.9), 40)), .004, sh(s.c, .72), .012, k=s.b)
    s.band(.14, .23, s.trim, .015)
    s.shade()


@outfit
def magician(s):
    """black cloak with a red lining, white shirt, waistcoat and a bow tie"""
    if s.front:
        s.F([(-.60, 1.14), (.60, 1.14), (.66, .10), (.50, -1), (-.50, -1), (-.66, .10)], s.trim)
        s.box([(-.50, 1.14), (.50, 1.14), (.50, .06), (-.50, .06)], PLUM, .014, .06)
        s.F([(-.30, 1.14), (.30, 1.14), (.02, .52), (-.02, .52)], s.c2)
        s.L([(-.30, 1.12), (0, .52)], .013)
        s.L([(.30, 1.12), (0, .52)], .013)
        for v in (.42, .28, .14):
            s.dot(0, v, MUSTARD, .013)
        for sd in (-1, 1):
            s.box([(sd * .02, .86), (sd * .26, .95), (sd * .26, .77)], s.trim, .012)
            s.L([(sd * .58, 1.14), (sd * .62, .3), (sd * .50, -1)], .022)
            s.box([(sd * .50, 1.0), (sd * .74, .92), (sd * 1.0, 1.02), (sd * .84, 1.2), (sd * .5, 1.2)], s.trim, .014)
        s.dot(0, .86, sh(s.trim, .8), .014)
    else:
        s.box([(-.9, 1.2), (-.7, .90), (0, .84), (.7, .90), (.9, 1.2)], s.trim, .014)
    for q in (((-.86, .60), (-.80, .1), (-.86, -.36)), ((.86, .60), (.80, .1), (.86, -.36))) + ((((-.3, .6), (-.34, 0), (-.3, -.4)), ((.3, .6), (.34, 0), (.3, -.4))) if s.back else ()):
        s.L(q, .006, sh(s.c, 1.35), .014)
    s.shade()


@outfit
def beekeeper(s):
    """thick white overall with a zip, a honey jar on the pocket and two bees"""
    if s.front:
        zipper(s, .98, -.3)
        s.box([(.22, .66), (.76, .66), (.74, .40), (.26, .40)], sh(s.c, .92), .012)
        s.box([(.34, .62), (.62, .62), (.62, .46), (.34, .46)], s.c2, .010)
        s.L([(.32, .635), (.64, .635)], .018, s.trim, .018)
        for sd in (-1, 1):
            s.L([(sd * .36, .26), (sd * .72, .16)], .016, INK, .008)
    for u, v in ((-.52, .56), (-.30, .34)) if s.front else ((.3, .6), (-.4, .3)):
        x, y = s.M([(u, v)])[0]
        for e in (-1, 1):
            s.P.fill(ring(x + e * .012, y + .022, .013, .018, 14), "#cfe6f2", k=s.b)
        s.P.fill(ring(x, y, .030, .021, 18), INK, k=s.b)
        s.P.fill(ring(x, y, .023, .014, 16), s.c2, k=s.b)
        for e in (-.006, .008):
            s.P.line([(x + e, y - .013), (x + e, y + .013)], .006, k=s.b)
    s.band(-.4, .0, sh(s.c, .88), .012)
    s.folds(((-.86, .30), (-.70, .24), (-.60, .14)), ((.88, .30), (.74, .22), (.64, .14)))
    s.shade()


@outfit
def barber(s):
    """white smock, red and blue piping, comb and scissors in the pocket"""
    if s.front:
        for g, col in ((.0, s.c2), (.10, s.trim)):
            s.L([(-.30 - g, 1.10), (-.34 - g, .66), (-.34 - g, -.1)], .030, col, .030)
        s.L([(-.24, 1.12), (-.28, .66), (-.28, -.1)], .015)
        for v in (.70, .48, .26):
            s.dot(-.14, v, s.trim, .015)
        collar(s, s.c2)
        s.L([(.42, .60), (.40, .80)], .030)
        s.L([(.42, .60), (.40, .79)], .016, TEAL, .016)
        s.L([(.62, .60), (.66, .76)], .016, "#8b93a6", .010)
        s.L([(.68, .60), (.60, .76)], .016, "#8b93a6", .010)
        s.box([(.28, .62), (.82, .62), (.80, .38), (.32, .38)], sh(s.c, .92), .012)
    else:
        s.L([(0, .9), (0, -.1)], .013)
        s.L([(-.6, .88), (0, .82), (.6, .88)], .030, s.c2, .030)
    s.band(-.2, .10, s.trim, .015)
    s.band(.05, .10, s.c2, 0)
    s.folds(((-.90, .42), (-.76, .36), (-.70, .26)), ((.90, .30), (.76, .24), (.66, .18)))
    s.shade()


@outfit
def viking(s):
    """leather tunic, fur on the shoulders, wide belt with a round buckle"""
    hem(s, sh(s.c, .74))
    for u in np.linspace(-1, 1, 7):
        s.L([(u, -.02), (u, -.4)], .011, sh(s.c, .5), .011)
    if s.front:
        for v in (.56, .44):
            s.L([(-.14, v + .05), (.14, v - .05)], .013, s.c2, .013)
            s.L([(.14, v + .05), (-.14, v - .05)], .013, s.c2, .013)
    u = np.linspace(-1.3, 1.3, 53)
    f = .70 + .055 * np.abs(np.sin(u * 7.2)) - .04 * np.cos(u * 1.4)
    for g, col in ((.030, INK), (0, s.c2)):
        s.P.fill(s.M0(np.vstack([np.stack([u, f - g], 1), np.stack([u, u * 0 + 1.25], 1)[::-1]])), col, k=s.b)
    for a, b in ((-.8, .90), (-.45, .84), (-.1, .90), (.25, .84), (.6, .90), (-.62, .98), (.42, .98)):
        s.L([(a, b), (a + .05, b - .04), (a + .03, b - .09)], .004, INK, .014)
    s.band(.13, .27, BROWN, .018)
    if s.front:
        x, y = s.M([(0, .20)])[0]
        g = max(.4, cos(rad(s.phi)))
        s.P.fill(ring(x, y, .068 * g, .068, 30), INK)
        s.P.fill(ring(x, y, .056 * g, .056, 30), s.trim)
        s.P.fill(ring(x, y, .030 * g, .030, 24), INK)
        s.P.fill(ring(x, y, .021 * g, .021, 20), s.trim)
    s.shade()


@outfit
def pharaoh(s):
    """white linen, a broad collar in rings of gold and blue, a hanging apron"""
    u = np.linspace(-1.3, 1.3, 30)
    for i, col in enumerate((INK, s.trim, s.c2, "#c23a35", s.c2)):
        v = (.505, .53, .62, .71, .78)[i] + .15 * np.abs(u) ** 2 * .8
        s.P.fill(s.M0(np.vstack([np.stack([u, v], 1), np.stack([u, u * 0 + 1.3], 1)[::-1]])), col, k=s.b)
        if i > 1:
            s.P.line(s.M0(np.stack([u, v], 1)), .009, k=s.b)
    for u in np.linspace(-.9, .9, 9):
        s.L([(u, .36), (u, .12 + .02)], .004, sh(s.c, .6), .009)
        s.L([(u, .0), (u * 1.02, -.7)], .004, sh(s.c, .6), .010)
    s.band(.10, .20, s.c2, .018)
    if s.front:
        s.box([(-.20, .16), (.20, .16), (.30, -.48), (-.30, -.48)], s.trim, .014, .12)
        s.L([(0, .10), (0, -.42)], .034, s.c2, .034)
        for v in (-.06, -.24):
            s.L([(-.24, v), (.24, v)], .016, "#c23a35", .016)
    s.shade()


@outfit
def lifeguard(s):
    """red vest with a white cross and a whistle on a cord"""
    s.band(-.2, .14, NAVY, .016)
    if s.front:
        s.F([(-.62, 1.14), (.62, 1.14), (.40, .82), (0, .74), (-.40, .82)], "#fff7e8")
        s.L([(-.66, 1.12), (-.40, .82), (0, .74), (.40, .82), (.66, 1.12)], .042)
        s.L([(-.66, 1.12), (-.40, .82), (0, .74), (.40, .82), (.66, 1.12)], .022, s.c2, .022)
        s.L([(-.30, 1.1), (-.22, .72), (0, .60)], .012, s.trim, .012)
        s.L([(.30, 1.1), (.22, .72), (0, .60)], .012, s.trim, .012)
        s.box([(-.07, .61), (.16, .61), (.16, .52), (-.03, .52)], s.trim, .011)
        q = [(-.09, .47), (.09, .47), (.09, .39), (.30, .39), (.30, .31), (.09, .31), (.09, .23), (-.09, .23), (-.09, .31), (-.30, .31), (-.30, .39), (-.09, .39)]
    else:
        s.L([(-.6, 1.05), (0, .9), (.6, 1.05)], .022, s.c2, .022)
        q = [(-.12, .74), (.12, .74), (.12, .62), (.42, .62), (.42, .50), (.12, .50), (.12, .38), (-.12, .38), (-.12, .50), (-.42, .50), (-.42, .62), (-.12, .62)]
    s.box(q, s.c2, .010, .06)
    s.shade()


@outfit
def snowboarder(s):
    """puffy jacket in fat rolls, a light yoke and a high collar"""
    u = np.linspace(-1.3, 1.3, 30)
    s.P.fill(s.M0(np.vstack([np.stack([u, u * 0 + .70], 1), np.stack([u, u * 0 + 1.2], 1)[::-1]])), s.c2, k=s.b)
    for v in (.70, .50, .30, .10):
        s.P.line(s.M0(np.stack([u, v - .022 * np.abs(np.sin(u * 3.1 + v * 9))], 1)), .017, k=s.b)
        s.P.line(s.M0(np.stack([u, v - .05 - .022 * np.abs(np.sin(u * 3.1 + v * 9))], 1)), .013, mix(s.c, "#ffffff", .35), .013, k=s.b, a=.8)
    s.band(.92, 1.3, s.trim, .017)
    if s.front:
        zipper(s, 1.08, -.02)
        for sd in (-1, 1):
            s.L([(sd * .40, .38), (sd * .66, .22)], .022, s.trim, .022)
        s.box([(.30, .86), (.72, .84), (.72, .74), (.30, .76)], MUSTARD, .010)
    s.band(-.2, .055, sh(s.c, .66), .014)
    s.shade()


@outfit
def striker(s):
    """football shirt with a sash of stripes and a big nine"""
    stripes(s, 45, .070, sh(s.c, 1.28), -.1, 22.5)
    if s.front:
        s.box([(-.46, 1.14), (.46, 1.14), (0, .82)], "#fff7e8", .016)
        s.L([(-.50, 1.12), (0, .80), (.50, 1.12)], .040)
        s.L([(-.50, 1.12), (0, .80), (.50, 1.12)], .022, s.trim, .022)
        s.box([(.46, .80), (.66, .80), (.66, .72), (.56, .68), (.46, .72)], s.trim, .009)
    v, k = (.42, 1.0) if s.front else (.56, 1.35)
    a = np.linspace(-2.7, 3.3, 24)
    n = [(np.cos(t) * .23 * k, v + .06 * k + np.sin(t) * .085 * k) for t in a]
    for w, col in ((.048 * k, INK), (.026 * k, s.c2)):
        s.L(n, w, col, w)
        s.L([(.23 * k, v + .06 * k), (.19 * k, v - .06 * k), (-.12 * k, v - .12 * k)], w, col, w)
    s.band(-.2, .11, s.c2, .016)
    s.band(.03, .06, s.trim, 0)
    s.shade()


@outfit
def hippie(s):
    """tie-dyed shirt in rings, a peace sign on a cord"""
    for i, (r, col) in enumerate(((1.10, TEAL), (.84, "#e9a23b"), (.60, CORAL), (.36, "#f4c94a"))):
        t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        w = r * (1 + .07 * np.sin(t * 7 + i))
        s.F([(np.cos(e) * k * 1.05, .40 + np.sin(e) * k * .40) for e, k in zip(t[::2], w[::2])], col)
    if s.front:
        s.F([(-.30, 1.14), (.30, 1.14), (.02, .74), (-.02, .74)], "#fff7e8")
        s.L([(-.32, 1.12), (0, .72)], .016)
        s.L([(.32, 1.12), (0, .72)], .016)
        s.L([(-.40, 1.08), (-.24, .64), (0, .50)], .012, BROWN, .012)
        s.L([(.40, 1.08), (.24, .64), (0, .50)], .012, BROWN, .012)
        x, y = s.M([(0, .42)])[0]
        g = max(.4, cos(rad(s.phi)))
        s.P.fill(ring(x, y, .060 * g, .060, 30), INK)
        s.P.fill(ring(x, y, .050 * g, .050, 30), "#e8ebf2")
        s.P.line(ring(x, y, .040 * g, .040, 30), .009)
        for e in ((0, .04), (0, -.04), (-.028, -.028), (.028, -.028)):
            s.P.line([(x, y), (x + e[0] * g, y + e[1])], .009)
    for u in np.linspace(-1, 1, 12):
        s.L([(u, -.02), (u * 1.01, -.14)], .010, INK, .003)
    s.shade()


@outfit
def judge(s):
    """black gown with wide folds, red bands, white bib"""
    for u in (-.80, -.46, .46, .80):
        s.L([(u * .92, .80), (u, .1), (u * 1.02, -.7)], .005, sh(s.c, 1.35), .016)
    if s.front:
        for sd in (-1, 1):
            s.box([(sd * .16, 1.16), (sd * .42, 1.16), (sd * .34, .1), (sd * .32, -.9), (sd * .10, -.9), (sd * .10, .1)], s.trim, .015, .05)
        s.L([(0, .60), (0, -.9)], .013)
        for sd in (-1, 1):
            s.box([(sd * .02, .98), (sd * .16, .98), (sd * .26, .56), (sd * .04, .56)], s.c2, .013, .16)
        s.box([(-.26, 1.14), (.26, 1.14), (.22, .92), (-.22, .92)], s.c2, .012)
    else:
        s.box([(-.72, 1.16), (.72, 1.16), (.60, .82), (0, .70), (-.60, .82)], s.trim, .015)
        for u in (-.2, .0, .2):
            s.L([(u, .62), (u * 1.2, .1), (u * 1.3, -.7)], .005, sh(s.c, 1.35), .014)
    s.shade()


@outfit
def jester(s):
    """two colours in halves, diamonds and a pointed collar with bells"""
    s.F([(0, 1.2), (1.2, 1.2), (1.2, -.3), (0, -.3)], s.c2)
    s.L([(0, 1.1), (0, -.1)], .013)
    for u, v in ((-.55, .52), (-.55, .20), (.55, .52), (.55, .20)):
        s.box([(u, v + .13), (u + .21, v), (u, v - .13), (u - .21, v)], s.c if u > 0 else s.c2, .011, .05)
    for i, u in enumerate((-.86, -.44, 0, .44, .86)):
        col = s.trim if i % 2 == 0 else CORAL
        s.box([(u - .25, 1.0), (u + .25, 1.0), (u, .66 + .05 * abs(u))], col, .013, .10)
        s.dot(u, .655 + .05 * abs(u), "#f5cf55", .017)
    s.band(.95, 1.3, s.trim, .014)
    s.band(-.2, .05, s.trim, .015)
    s.shade()


@outfit
def icecream(s):
    """striped waistcoat, white apron with a cone on it, bow tie"""
    stripes(s, 18, .038, s.c2)
    if s.front:
        collar(s, s.c2)
        for sd in (-1, 1):
            s.box([(sd * .02, .82), (sd * .28, .91), (sd * .28, .73)], s.trim, .013)
        s.dot(0, .82, sh(s.trim, .8), .015)
        s.box([(-.76, .46), (.76, .46), (.90, .38), (.92, -.24), (-.92, -.24), (-.90, .38)], s.c2, .014, .14)
        s.box([(-.15, .20), (.15, .20), (0, -.08)], "#dfa355", .012, .08)
        x, y = s.M([(0, .27)])[0]
        for dx, dy, col in ((-.030, 0, "#f4a9b5"), (.030, 0, "#a9d8c4"), (0, .042, "#7a4630")):
            s.P.fill(ring(x + dx, y + dy, .042, .040, 22), INK, k=s.b)
            s.P.fill(ring(x + dx, y + dy, .032, .030, 22), col, k=s.b)
    else:
        s.band(.38, .45, s.c2, .014)
        for sd in (-1, 1):
            s.box([(sd * .04, .42), (sd * .34, .54), (sd * .34, .32)], s.c2, .012)
    s.shade()


@outfit
def dinokid(s):
    """green dinosaur suit with a pale striped belly and a zip"""
    if s.front:
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        b = [(np.cos(e) * .62, .40 + np.sin(e) * .46) for e in t]
        s.box(b, s.c2, .014, .2)
        for v in (.66, .48, .30, .12):
            s.L([(-.56, v), (0, v - .03), (.56, v)], .012, sh(s.c2, .66), .012)
    else:
        for v in (.86, .62, .38, .14):
            s.box([(-.16, v), (.16, v), (0, v + .16)], s.trim, .013, .1)
    for u, v in ((-.84, .74), (.86, .60), (-.88, .22), (.84, .16)):
        s.F([(u + np.cos(e) * .11, v + np.sin(e) * .045) for e in np.linspace(0, 6.28, 12, endpoint=False)], sh(s.c, .76))
    s.shade()


@outfit
def diva(s):
    """long evening gown with a sweetheart neck, gold beads and a pink sash"""
    s.P.fill(s.M0(np.vstack([np.stack([U, U * 0 + .80], 1), np.stack([U, U * 0 + 1.3], 1)[::-1]])), "#fff7e8", k=s.b)
    s.P.line(s.M0(np.stack([U, U * 0 + .80], 1)), .017, k=s.b)
    if s.front:
        s.F([(-1.0, .78), (-.70, .84), (-.36, .88), (0, .74), (.36, .88), (.70, .84), (1.0, .78), (.6, .70), (-.6, .70)], s.c)
        s.F([(-1.2, 1.3), (1.2, 1.3), (1.2, .80), (.70, .84), (.36, .88), (0, .74), (-.36, .88), (-.70, .84), (-1.2, .80)], "#fff7e8")
        s.L([(-1.15, .80), (-.70, .84), (-.36, .88), (0, .74)], .018)
        s.L([(1.15, .80), (.70, .84), (.36, .88), (0, .74)], .018)
        q = s.M(spl([(-.52, 1.10), (-.34, .97), (0, .92), (.34, .97), (.52, 1.10)], 15))
        for e in q:
            s.P.fill(ring(e[0], e[1], .019, .019, 14), INK, k=s.b)
            s.P.fill(ring(e[0], e[1], .012, .012, 12), s.trim, k=s.b)
    else:
        s.F([(-.72, .82), (.72, .82), (.40, .70), (0, .66), (-.40, .70)], "#fff7e8")
        s.L([(-.76, .80), (-.40, .70), (0, .66), (.40, .70), (.76, .80)], .017)
    s.band(.20, .32, s.c2, .017)
    for u in (-.70, -.30, .30, .70):
        s.L([(u * .9, .14), (u, -.3), (u * 1.05, -.9)], .005, INK, .015)
    if s.front:
        s.box([(-.36, .38), (-.62, .44), (-.66, .10), (-.36, .24)], sh(s.c2, 1.05), .013)
        s.box([(-.36, .38), (-.10, .44), (-.10, .10), (-.36, .24)], sh(s.c2, 1.05), .013)
        s.dot(-.36, .28, s.trim, .022)
    for i in range(18):
        u, v = -.92 + 1.84 * ((i * .7549) % 1), -.12 - .8 * ((i * .5698) % 1)
        s.F([(u + np.cos(e) * .028, v + np.sin(e) * .013) for e in np.linspace(0, 6.28, 8, endpoint=False)], s.trim)
    s.shade()


@outfit
def rollerskater(s):
    """seventies top with a rainbow over the chest and a star"""
    for i, col in enumerate((INK, CORAL, s.c2, TEAL, s.c)):
        r = (.80, .76, .60, .44, .28)[i]
        t = np.linspace(0, np.pi, 24)
        if s.front:
            s.F([(np.cos(e) * r * 1.0, .26 + np.sin(e) * r * .58) for e in t] + [(-r, -.4), (r, -.4)], col)
    if s.front:
        collar(s, s.c2, .86)
        star(s, 0, .22, .22, s.c2)
    else:
        star(s, 0, .56, .44, s.c2)
        s.L([(-.6, .86), (0, .80), (.6, .86)], .013)
    s.band(-.06, .06, s.c2, .016)
    s.band(-.4, -.075, CORAL, .012)
    s.shade()
