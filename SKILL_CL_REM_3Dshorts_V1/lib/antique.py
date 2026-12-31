"""Clothes of an old sea war for the bold line. bold.py loads this module; it adds outfits (general, seaman, royal, marine, envoy) and details (glow, trousers, sandals).
"""
import numpy as np

import bold as BO
import detail as DE
import puppet as PU
import wardrobe as WR

INK, sh, ring, spl = PU.INK, PU.shade, PU.ring, PU.spl
WR.SKIRT.update(general=(.30, .16), royal=(.80, .24), marine=(.24, .18), envoy=(.42, .20), seaman=(0, 0))


def chest(s, skin, deep=.42):
    """an open neck: skin, a few hairs"""
    if s.front:
        s.F([(-.36, 1.14), (.36, 1.14), (0, deep)], INK)
        s.F([(-.31, 1.14), (.31, 1.14), (0, deep + .07)], skin)


@BO.outfit
def seaman(s):
    """sleeveless jacket over a bare chest or shirt, laced, with a broad knotted sash"""
    chest(s, s.c2, .34)
    if s.front:
        for v in (.88, .76, .64):
            s.L([(-.10 - (v - .6) * .2, v + .03), (.10 + (v - .6) * .2, v - .03)], .010, "#7a5634", .010)
            s.L([(.10 + (v - .6) * .2, v + .03), (-.10 - (v - .6) * .2, v - .03)], .010, "#7a5634", .010)
        s.L([(0, .40), (.01, .28)], .014)
        s.L([(-.66, .62), (-.60, .50), (-.64, .38)], .013, sh(s.c, .5), .003)
    else:
        s.L([(0, .96), (.02, .60), (0, .30)], .012, sh(s.c, .5), .004)
    s.band(.08, .26, s.trim, .020)
    for v in (.13, .20):
        s.L([(-1, v), (0, v - .02), (1, v + .01)], .008, sh(s.trim, .58), .006)
    s.shade()


@BO.outfit
def general(s):
    """bronze breastplate with carved muscles, leather strips below, a cloak pinned on one shoulder"""
    cl = s.d.get("sash_c", "#b32c2c")
    for i, u in enumerate(np.linspace(-1.05, 1.05, 9)):           # leather strips with a gold stud
        s.box([(u - .12, .10), (u + .12, .10), (u + .13, -.98), (u - .13, -.98)], s.c2 if i % 2 else sh(s.c2, .88), .012, .1)
        s.dot(u, -.74, s.trim, .013)
    s.band(.12, 1.3, s.c, .020)
    if s.front:
        lo = sh(s.c, .52)
        s.L([(-.62, .80), (-.34, .60), (-.03, .66)], .018, lo, .008)
        s.L([(.62, .80), (.34, .60), (.03, .66)], .018, lo, .008)
        s.L([(0, .84), (.01, .55), (0, .28)], .014, lo, .006)
        for v in (.48, .37):
            s.L([(-.30, v + .02), (-.14, v - .02), (-.03, v)], .012, lo, .004)
            s.L([(.30, v + .02), (.14, v - .02), (.03, v)], .012, lo, .004)
        s.L([(-.52, .92), (-.40, .86), (-.22, .84)], .020, "#fff2c0", .004)
    s.band(.12, .22, s.c2, .018)
    if s.front:
        s.box([(-.13, .25), (.13, .25), (.13, .09), (-.13, .09)], s.trim, .013, .35)
        s.F([(-1.4, 1.3), (1.1, 1.3), (.62, .96), (-.10, .70), (-1.4, .34)], INK)      # the cloak across the chest
        s.F([(-1.4, 1.3), (1.1, 1.3), (.56, 1.0), (-.14, .76), (-1.4, .41)], cl)
        for a in ((-.95, .62), (-.55, .76), (-.12, .88)):
            s.L([(.56, 1.02), (a[0] * .4 + .2, a[1] + .16), a], .014, sh(cl, .58), .004)
        s.dot(.52, .96, s.trim, .036)
    else:
        s.F([(-1.4, 1.3), (1.4, 1.3), (1.4, -1.1), (-1.4, -1.1)], cl)
        for u in (-.6, -.2, .22, .62):
            s.L([(u * .6, .96), (u, .3), (u * 1.05, -.9)], .013, sh(cl, .56), .008)
    s.shade()


@BO.outfit
def royal(s):
    """a long robe with a gold wave hem, a wide gold collar and a belt with a star"""
    s.band(-1.1, -.80, s.trim, .018)
    for u in np.linspace(-.96, .96, 9):
        s.L([(u - .10, -.90), (u, -.985), (u + .06, -.90), (u - .02, -.875)], .014, s.c, .010)
    for u in (-.55, -.12, .34, .7):
        s.L([(u, .06), (u * 1.06, -.36), (u * 1.10, -.74)], .013, sh(s.c, .5), .004)
    if s.front:
        s.F([(-.22, .14), (.22, .14), (.27, -.80), (-.27, -.80)], INK)
        s.F([(-.17, .14), (.17, .14), (.22, -.80), (-.22, -.80)], s.c2)
        for v in (-.05, -.28, -.51, -.72):
            s.box([(0, v + .09), (.09, v), (0, v - .09), (-.09, v)], s.trim, .010, .02)
    u = np.linspace(-1.3, 1.3, 30)
    for g, col in ((.030, INK), (0, s.trim), (-.13, INK), (-.15, s.c2), (-.25, s.trim)):
        v = .66 - g + .14 * np.abs(u) ** 2
        s.P.fill(s.M0(np.vstack([np.stack([u, v], 1), np.stack([u, u * 0 + 1.3], 1)[::-1]])), col, k=s.b)
    s.band(.10, .24, s.trim, .020)
    if s.front:
        BO.boldcast.star(s, 0, .17, .10, s.c2)
    s.shade()


@BO.outfit
def marine(s):
    """stiff linen armour: shoulder flaps, a belt of scales, cut strips at the hips"""
    for i, u in enumerate(np.linspace(-1.05, 1.05, 8)):
        s.box([(u - .135, .10), (u + .135, .10), (u + .14, -.96), (u - .14, -.96)], s.c, .012, .08)
    s.band(.12, 1.3, s.c, .018)
    s.band(.14, .42, s.c2, .018)
    for j, v in enumerate((.36, .27, .18)):
        for u in np.linspace(-1, 1, 11):
            s.L([(u - .09 + .09 * (j % 2), v + .02), (u + .09 * (j % 2), v - .045), (u + .09 + .09 * (j % 2), v + .02)], .009, sh(s.c2, .5), .009)
    if s.front:
        for g in (-1, 1):
            s.box([(g * .74, 1.10), (g * .36, 1.14), (g * .22, .58), (g * .50, .56)], s.trim, .015, .14)
            s.dot(g * .36, .64, "#e3a336", .018)
        s.L([(-.30, .52), (0, .46), (.30, .52)], .012, "#7a5634", .012)
    else:
        s.box([(-.6, 1.1), (.6, 1.1), (.52, .72), (-.52, .72)], s.trim, .015, .14)
    s.shade()


@BO.outfit
def envoy(s):
    """a plain pale tunic with a coloured edge and a short cloak thrown over one shoulder"""
    s.band(-1.1, -.76, s.trim, .015)
    for u in (-.6, -.15, .3, .68):
        s.L([(u, .08), (u * 1.05, -.28), (u * 1.08, -.66)], .012, sh(s.c, .55), .004)
    chest(s, s.d.get("skin", "#fff7e8"), .74)
    s.band(.12, .20, "#8a5a34", .016)
    if s.front:
        s.F([(-1.4, 1.3), (.40, 1.3), (-.16, .92), (-.52, .40), (-1.4, -.10)], INK)
        s.F([(-1.4, 1.3), (.33, 1.3), (-.22, .94), (-.58, .44), (-1.4, .0)], s.c2)
        s.L([(-.2, 1.0), (-.66, .74), (-.94, .34)], .013, sh(s.c2, .55), .004)
    else:
        s.F([(-.2, 1.3), (1.4, 1.3), (1.4, .0), (.5, .3)], s.c2)
    s.shade()


# ---------------------------------------------------------------- light on the face, legs, feet
def _glow(P, fig, col):
    """a clean cool pool of light thrown back from the sea: the lower part of the face turns blue-green, the rest stays warm"""
    for k, c in (("face_shade", PU.mixc(col, "#6f86c8", .25)), ("face_bounce", PU.mixc(col, "#ffffff", .42))):
        q = fig.mark.get(k)
        if q:
            q["c"] = c


def _trousers(P, fig, *a):
    """wide linen trousers to the calf with a rolled hem"""
    kind, i, A, w0, w1, col = (*a[:5], a[-1]) if len(a) >= 6 else (*a, "#d8b27a")
    if kind != "leg":
        return
    n = int(len(A) * .60)
    q = np.asarray(A)[:n]
    d = np.gradient(q, axis=0)
    N = np.stack([-d[:, 1], d[:, 0]], 1) / (np.hypot(*d.T) + 1e-9)[:, None]
    w = np.linspace(.090, .098, n)[:, None] * fig.d.get("wide", 1) ** .5
    b = np.vstack([q + N * w, (q - N * w)[::-1]])
    P.inked(b, col, PU.OUT * .82, fig.seed + i)
    P.fill(np.vstack([q + N * w * fig.sx * -.15, (q + N * w * fig.sx * -1.0)[::-1]]) if fig.sx > 0 else np.vstack([q - N * w * .15 * fig.sx * -1, (q - N * w * fig.sx)[::-1]]), sh(col, .74), k=b)
    c = np.vstack([q[-4:] + N[-4:] * w[-4:] * 1.14, (q[-4:] - N[-4:] * w[-4:] * 1.14)[::-1]])
    P.inked(c, sh(col, 1.28), PU.OUT * .60, fig.seed + i + 5)


def _sandals(P, fig, i, ank, s_, col="#a9683a"):
    x, y = ank
    P.inked(np.array([[x - .045 * s_, y - .026], [x + .125 * s_, y - .030], [x + .125 * s_, y - .010], [x - .045 * s_, y - .006]]), col, .010, 1)
    for d in (.010, .062):
        P.line([(x + d * s_, y - .012), (x + (d + .012) * s_, y + .024)], .014, col)
    for d in (.05, .10):
        P.line([(x - .028, y + d), (x + .028, y + d + .012)], .011, col)


def _face_glow(F, fig, col):
    _glow(F, fig, col or "#7fd3e4")


DE.add("glow", "cool light from the sea on the lower face; colour = the light", face=_face_glow)
DE.add("trousers", "wide linen trousers to the calf with a rolled hem; colour = the cloth", limb=lambda P, fig, kind, i, A, w0, w1, col: _trousers(P, fig, kind, i, A, w0, w1, col or "#d8b27a"))
DE.add("sandals", "strapped sandals; colour = the leather", foot=lambda P, fig, i, ank, s_, col: _sandals(P, fig, i, ank, s_, col or "#a9683a"))
WR.OUTFITS += tuple(k for k in ("seaman", "general", "royal", "marine", "envoy") if k not in WR.OUTFITS)
PU.OUTFITS = WR.OUTFITS


def _tails(P, fig, col):
    """the two ends of the sash, hanging from the knot; they lag behind the hips and stir a little"""
    if fig.bview != "front":
        return
    col = col or "#e0b050"
    u = np.sin(np.arcsin(.52) + np.radians(fig.phi))
    x, y = fig.toB([(u * fig.bW, fig.bH * .15)])[0]
    w0 = 1.8 * fig.t + fig.seed
    drag = -1.1 * fig.st.get("lean", 0) + .010 * np.sin(w0)
    for k, (dx, L, w) in enumerate(((-.030, .23, .044), (.050, .30, .050))):
        t = np.linspace(0, 1, 12)
        c = np.stack([x + dx * t + (drag + .008 * np.sin(w0 * 1.3 + k)) * t ** 1.6 + .010 * np.sin(t * 5 + k), y - L * t], 1)
        W = (w * (.55 + .55 * t))[:, None] * [1, 0]
        q = np.vstack([c - W, (c + W)[::-1]])
        q[11:13, 1] += [.02, -.02]                                # cut at a slant
        P.inked(q, col if k else sh(col, .84), PU.OUT * .62, fig.seed + k)
        P.line(c[2:10] + [w * .15, 0], .011, sh(col, .55), .003, k=q)
    P.inked(ring(x, y + .006, .050, .045, 24), sh(col, 1.12), PU.OUT * .62, 3)
    P.line([(x - .02, y + .02), (x + .012, y - .016)], .010, sh(col, .55), .004)


def _tails_in(P, fig, col):
    """this place draws in head space, so the points are turned back there"""
    Q = PU.Pen()
    _tails(Q, fig, col)
    PU._map(Q.o, lambda q: PU.rot(np.asarray(q) - fig.hc, fig.hl))
    P.o += Q.o


DE.add("tails", "the hanging ends of a sash; colour = the cloth", head_under=_tails_in)

# ---------------------------------------------------------------- a bronze helmet with cheek guards and a horsehair crest
BC = BO.boldcast
PU.FRINGE["helm"], PU.NAPE["helm"] = PU.FRINGE["crop"], -.50


def h_helm(P, d, seed, layer, deg, head):
    from scipy.spatial import ConvexHull
    if layer == "under":
        return
    D, c, pl = BC.near(deg), d["cap_c"], d.get("plume_c", "#b5342a")
    HW, HH = PU.HEAD
    lon = np.radians(D)
    BO.h_crop(P, d, seed, layer, deg, head)
    side = abs(np.sin(lon)) > .40
    a = np.linspace(-.78, 1.30 if side else .60, 40)              # the crest along the middle of the skull: 0 = top, + = to the back
    mid = np.stack([-np.sin(a) * np.sin(lon) * HW, np.cos(a) * HH], 1)
    big = 1.22 + .52 * np.sin(np.linspace(.5, 2.75, 40)) ** .6
    o, i, w = mid * big[:, None], mid * 1.02, np.array([.034 + .058 * abs(np.cos(lon)), 0])
    q = np.vstack([o + w * .55, i[::-1] + w * .3, i - w * .3, (o - w * .55)[::-1]]) if side else np.vstack([o[14:26] + w * 1.5, o[14:26] - w * 1.5, i[14:26] + w * .8, i[14:26] - w * .8])
    b = BO.rounded(np.vstack([o, i[::-1]]) if side else q[ConvexHull(q).vertices], .016, 90)
    P.inked(b, pl, PU.OUT * .9, seed)
    for j in range(2, 39, 3) if side else (20,):
        for sd in ((0,) if side else (-1.0, -.5, 0, .5, 1.0)):
            P.line([i[j] + w * sd * .7, o[j] * .985 + w * sd * 1.3], .013, sh(pl, .52), .004, k=b)
    q, low = BC.dome(P, D, c, .40, 1.20, 1.11, .02, seed)
    BC.cuff(P, q, low, .13, d["trim_c"])
    if abs(D) > 105:                                              # from behind: the bronze goes down over the neck
        e = BC.patch(D, 98, 262, .50, -.52, 1.09)
        if e is not None:
            P.inked(e, sh(c, .94), PU.OUT * .8, seed + 5)
            for y in (.12, -.30): P.line(np.stack([np.linspace(-.80, .80, 24) * HW, y * HH - .07 * np.cos(np.linspace(-1.3, 1.3, 24))], 1), .012, sh(c, .55), .003, k=e)
    for sd in (-1, 1):                                            # cheek guards
        e = BC.patch(D, *sorted((sd * 56, sd * 94)), .46, -.50, 1.09)
        if e is not None:
            P.inked(e, sh(c, .94), PU.OUT * .8, seed + sd)
            P.line(e.mean(0) + (e[8:26] - e.mean(0)) * .62, .010, sh(c, .5), .003, k=e)


BO.HAIR["helm"] = h_helm
