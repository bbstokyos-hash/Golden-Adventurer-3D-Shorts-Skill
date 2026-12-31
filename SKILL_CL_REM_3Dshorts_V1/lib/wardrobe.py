"""Hats, clothes and the small things people wear.

The rule of this wardrobe: one clear shape, one colour, one soft shine, one or two small details. If a thing cannot be
recognised when the person is 150 pixels tall, it is left out. Nobody wears boots, gloves or sleeves: arms and legs are
plain dark lines, and that is what makes the figures read at any size.

hat(...)      drawn in head units: x and y -1..1 is the head, so y .55 is the forehead and 1 the top of the skull
clothes(...)  drawn in body units: u -1..1 round the front, v 0..1 from hips to neck; it wraps and turns with the body
wear(...)     small things from the design's "wear" list, such as "bowtie", "badge:#d9b04f" (name:colour)

Layers (puppet.LAYERS) add to hats and clothes at fixed places: see the list above puppet.Fig, and Cloth below for drawing on the body.
"""
import math

import numpy as np

import puppet as pu

INK = pu.INK
HATS = ("captain", "police", "beanie", "hardhat", "fire", "scarf", "bowler", "boater", "wide", "ranger", "flatcap", "tophat", "straw", "pith", "wrap", "hood", "cap", "ballcap", "engine", "cloche",
        "chef", "bandana", "crown", "knight", "crested", "army", "bike", "pirate", "visor", "balaclava", "nightcap", "bucket", "fez", "beret", "wizard", "cowl", "aviator", "kasa")
OUTFITS = ("plain", "polo", "cardigan", "coat", "uniform", "overalls", "stripes", "vest", "hivis", "waistcoat", "robe", "kimono", "tunic", "shirt", "apron", "suit", "tux", "jumpsuit", "firesuit", "safari", "aloha", "dress",
           "labcoat", "harness", "armor", "hoodie", "poncho", "soldier", "sweater", "haori", "hakama", "happi", "mawashi")
WEAR_BODY = ("bowtie", "tie", "flower", "badge", "nametag", "lanyard", "strap", "belt", "toolbelt", "pouches", "chain", "medal", "necklace", "beads", "muffler", "kerchief", "camera", "braces", "pen", "sash", "walkie")
WEAR_HEAD = ("headset", "headband", "headlamp", "shades", "aviators", "goggles", "eyepatch", "monocle", "pencil", "grass", "earrings", "mask", "blush", "topknot")
SKIRT = dict(robe=(.80, .24), kimono=(.82, .14), dress=(.46, .34), tunic=(.24, .16), labcoat=(.36, .20), poncho=(.10, .30),
             haori=(.80, .46), hakama=(.80, .46), happi=(.26, .20), mawashi=(.10, -.30))     # how far below the hips it hangs (share of the leg) and how much it flares


def skirt(d):
    """how far the clothes hang below the hips (share of the leg) and how much they flare: the outfit's own, or the design's "skirt": [hang, flare]"""
    return tuple(d["skirt"]) if d.get("skirt") else SKIRT.get(d.get("outfit"), (0, 0))


def hat(P, d, view, seed, deg=0, head=None, fig=None):
    """a hat is round: its outline stays, everything stuck on it (peak, badge, seams, stripes) travels round with the head.
    fig: the figure it belongs to (puppet.Fig); without it the hat is drawn on its own, and the layers still add what belongs on it"""
    h = d.get("hat")
    if not h:
        return
    if h not in HATS:
        raise SystemExit(f"no hat called {h}; there are: " + " ".join(HATS))
    sh, rot, spl, ring, OUT = pu.shade, pu.rot, pu.spl, pu.ring, pu.OUT
    c = d.get("hat_c", "#2f4b8f")
    lo, hi, trim, band = sh(c, .66), sh(c, 1.40), d.get("trim_c", "#e2b23c"), d.get("band_c", "#1c1a2b")
    back = view == "back"
    tl = math.radians(d.get("hat_tilt", -5))
    S, o = np.array(pu.HEAD), (0, pu.HEAD[1] * .7)
    sn, cs, first = math.sin(math.radians(deg)), math.cos(math.radians(deg)), len(P.o)
    badge = []                                                    # where the hat's badge is in P.o, for a layer that takes it off
    tl *= cs
    R = lambda q: rot(np.asarray(q, float) * S, tl, o)

    def T(q, w=1.1):                                              # the same, turned with the head
        q = np.array(q, float)
        q[:, 0] = w * np.sin(np.radians(np.clip(_lon(q[:, 0] / w, deg), -90, 90)))
        return R(q)
    G = lambda a, b, col=None: [*(float(v) for v in rot(np.multiply(a, S), tl, o)), *(float(v) for v in rot(np.multiply(b, S), tl, o)), col or lo]
    L = lambda pts, w, col=INK, w1=None, **k: P.line(R(spl(pts, 26)), w, col, w1, **k)

    def LT(pts, w, col=INK, w1=None, **k):
        """a line that turns with the head; nothing is drawn once it is round the back"""
        q = np.asarray(spl(pts, 26))
        if cs > .05:
            P.line(T(q), w, col, w1, **k)

    def ribs(step, prof, w, col=INK, w1=None, off=0, **k):
        """lines from the top to the rim all the way round; prof: (radius, height)"""
        for a in np.arange(off, 360 + off, step):
            v = (a + deg + 180) % 360 - 180
            if abs(v) < 84:
                P.line(R(spl([(r * math.sin(math.radians(v)), y) for r, y in prof], 26)), w, col, w1, **k)

    def piece(*runs, col=c, w=OUT, g=((-.7, 1.4), (1.0, .4)), shadow=False, gcol=None):
        """one inked shape from smooth runs of points"""
        q = R(np.vstack([spl(r, 60 if len(r) > 5 else 24) for r in runs]))
        if shadow and head is not None and not back:
            P.fill(q + [.008, -.034], "#6f62a6", a=.28, k=head)
        P.inked(q, col, w, seed, l=G(*g, gcol or sh(col, .66)))
        return q

    def ribbon(q, y0, y1, col, x=1.2, sag=.14):
        """a band round the crown"""
        P.fill(R(np.vstack([spl([(-x, y0), (0, y0 + sag), (x, y0 - .02)], 20), spl([(x, y1 - .02), (0, y1 + sag), (-x, y1)], 20)])), col, k=q)

    def shine(q, pts, w=.022, a=.75):
        L(pts, .004, "#ffffff", w, k=q, a=a)

    def emblem(x, y, kind, col=trim, r=.052):
        v = float(_lon(x / 1.06, deg))
        if abs(v) > 78:
            return
        n_, b, f = len(P.o), R([(1.06 * math.sin(math.radians(v)), y)])[0], math.cos(math.radians(v))
        emblem_(b, kind, col, r)
        pu._map(P.o[n_:], lambda q: np.stack([b[0] + (q[:, 0] - b[0]) * f, q[:, 1]], 1))
        badge[:] = [n_, len(P.o)]

    def emblem_(b, kind, col, r):
        if kind == "star":
            a = np.linspace(math.pi / 2, math.pi / 2 + 2 * math.pi, 10, endpoint=False)
            P.inked(np.stack([b[0] + np.cos(a) * np.where(np.arange(10) % 2, .45, 1) * r, b[1] + np.sin(a) * np.where(np.arange(10) % 2, .45, 1) * r], 1), col, .008, seed)
        elif kind == "skull":
            P.fill(ring(b[0], b[1] + .008, r * .62, r * .58, 20), "#fffaf0")
            P.fill(ring(b[0], b[1] - r * .45, r * .34, r * .28, 14, 3), "#fffaf0")
            for sd in (-1, 1):
                P.fill(ring(b[0] + sd * r * .24, b[1] + .006, r * .15, r * .17, 10), INK)
                P.line([b + [sd * r * 1.05, -r * .95], b + [-sd * r * .2, -r * .5]], .010, "#fffaf0")
        else:
            P.inked(ring(b[0], b[1], r * (.9 if kind == "shield" else 1), r, 26, 2.6 if kind == "shield" else 2), col, .010, seed, l=[float(b[0] - r), float(b[1] + r), float(b[0] + r), float(b[1] - r), sh(col, .7)])

    def peak(y=.50, x=.86, dy=.22, col=None, sh_=True, out=.40):
        """a stiff peak over the eyes: a flat tongue that points where the face points"""
        if cs < -.85:
            return
        col = col or sh(c, .74)
        half = 62 * min(1.1, x / .86)
        a = np.linspace(-half, half, 41)
        v = np.radians(a + deg)
        z, mid = np.cos(v), np.cos(np.radians(a * 90 / half))      # facing us; 1 at the middle of the peak
        r_ = 1.03 + out * mid ** .7
        base = np.stack([1.03 * np.sin(v), y - .02 + .15 * z], 1)
        edge = np.stack([r_ * np.sin(v), y - .06 + .15 * z - (.08 + (dy + .06) * np.clip(z, 0, 1)) * mid ** .8], 1)
        show = z > -.2 if cs > .25 else np.abs(np.sin(v)) * r_ > 1.0      # from the side and behind only the part that sticks out
        if show.sum() < 5:
            return
        q = R(np.vstack([base[show], edge[show][::-1]]))
        if sh_ and head is not None:
            P.fill(q + [.006, -.030], "#6f62a6", a=.28, k=head)
        n_ = len(P.o)
        P.inked(q, col, OUT * .9, seed, l=G((-.5, y + .1), (.7, y - .2), sh(col, .66)))
        if cs < .25:                                              # then it comes from behind the crown
            P.o[first:first] = [P.o.pop() for _ in range(len(P.o) - n_)][::-1]

    def brim(x, y, dip, thick=.15, col=c, lift=0):
        """a round brim seen from the front"""
        return piece([(-x * .97, y + lift + .10), (-x * 1.035, y + lift + .045), (-x, y + lift)], [(-x, y + lift), (-x * .55, y - dip * .7), (0, y - dip), (x * .55, y - dip * .74), (x, y + lift - .03)], [(x, y + lift - .03), (x * 1.035, y + lift + .015), (x * .97, y + lift + .07)], [(x * .97, y + lift + .07), (x * .5, y - dip * .6 + thick), (0, y - dip + thick + .04), (-x * .5, y - dip * .6 + thick), (-x * .97, y + lift + .10)], col=col, g=((-x, y), (x, y)), shadow=True)
    if h in ("captain", "police"):                                # flat top, dark band, peak, one badge
        wide = 1.24 if h == "captain" else 1.18
        q = piece([(-.98, .52), (-wide, .98), (-wide * .98, 1.22), (-.5, 1.40), (.2, 1.45), (wide * .9, 1.30), (wide, 1.02), (.98, .50)], [(.98, .50), (0, .66), (-.98, .52)])
        shine(q, [(-wide * .86, 1.10), (-.62, 1.27), (-.1, 1.35)])
        ribbon(q, .50, .74, band)
        ribbon(q, .74, .78, trim)
        peak(.54, .84, .21, "#17151f")
        emblem(0, 1.05, "shield", trim, .056)
    elif h in ("cap", "flatcap", "engine", "aviator"):
        if h == "aviator" and cs < -.5:                           # from behind the leather covers the whole head down to the neck
            piece([(-1.04, .60), (-1.09, .10), (-.96, -.46), (-.58, -.90), (0, -1.05), (.58, -.90), (.96, -.46), (1.09, .10), (1.04, .60)], [(1.04, .60), (-1.04, .60)], col=sh(c, .94), g=((-.8, .6), (.9, -.8)))
            P.line(R(spl([(.02, .56), (.03, -.20), (.0, -1.02)], 20)), .013, lo)
            P.line(R(spl([(-.80, -.66), (0, -.84), (.80, -.66)], 24)), .011, lo)
        q = piece([(-1.07, .44), (-1.17, .84), (-.84, 1.20), (-.16, 1.35), (.56, 1.27), (1.10, .94), (1.16, .60), (1.05, .42)], [(1.05, .42), (0, .58), (-1.07, .44)], shadow=h == "flatcap")
        if h == "engine":                                         # railway cap, striped
            ribs(20, [(.10, 1.36), (.66, 1.22), (1.06, .92), (1.16, .66), (1.10, .40)], .022, "#f6f2e6", .030, 10, k=q)
        shine(q, [(-.88, .90), (-.66, 1.10), (-.26, 1.22)])
        if h == "cap":
            ribbon(q, .42, .60, sh(c, .62))
            emblem(.0, .92, "shield", d.get("badge_c", "#fff3da"), .048)
        if h == "aviator":                                        # leather flying cap with ear flaps
            if d.get("crown_c"):                                  # a crown of light canvas between dark leather sides
                a = [(deg - 44 + 88 * u + 180) % 360 - 180 for u in np.linspace(0, 1, 15)]
                a = [max(-86.0, min(86.0, v)) for v in a if abs(v) < 130]
                if len(a) > 3:
                    lo_, hi_ = [(1.10 * math.sin(math.radians(v)), .54 + .02 * abs(math.sin(math.radians(v)))) for v in a], [(1.02 * math.sin(math.radians(v)), 1.40 - .34 * math.sin(math.radians(v)) ** 2) for v in a]
                    P.fill(R(np.vstack([spl(lo_, 30), spl(hi_[::-1], 30)])), d["crown_c"], k=q)
                    for e in (deg - 44, deg + 44):
                        e = (e + 180) % 360 - 180
                        if abs(e) < 84:
                            m_ = math.sin(math.radians(e))
                            P.line(R(spl([(1.10 * m_, .55), (1.12 * m_, .90), (.86 * m_, 1.26)], 20)), .012, INK, k=q)
            LT([(0, 1.36), (.02, .95), (0, .56)], .012, lo if not d.get("crown_c") else sh(d["crown_c"], .72), k=q)
            for sd in (-1, 1):
                v = (sd * 84 + deg + 180) % 360 - 180
                if abs(v) < 102:                                  # hangs over the ear and goes round with it; the far one slips away behind the edge, never over an eye
                    u_ = max(0.0, abs(v) - 84) / 20
                    m_, w_ = 1.02 * math.sin(math.radians(max(-84, min(84, v)))) * (1 + .05 * u_), (.11 + .16 * max(0, math.cos(math.radians(v)))) * (1 - u_)
                    piece([(m_ - w_, .60), (m_ - w_ * 1.05, .06), (m_ - w_ * .5, -.40), (m_, -.48), (m_ + w_ * .5, -.40), (m_ + w_ * 1.05, .06), (m_ + w_, .60)], [(m_ + w_, .60), (m_ - w_, .60)], col=sh(c, .9), w=OUT * .8)
                    if d.get("cups"):                             # a round earphone in each flap
                        rx = w_ * .92 + .035 * (1 - u_)
                        o_ = R(ring(m_, .10, rx, .235, 30))
                        P.inked(o_, d["cups"], OUT * .8, seed, l=G((-.4, .5), (.5, -.3), sh(d["cups"], .60)))
                        if rx > .09:
                            i_ = R(ring(m_, .10, rx * .58, .140, 24))
                            P.line(np.vstack([i_, i_[:3]]), .010, INK, k=o_)
                            P.line(R(spl([(m_ - rx * .60, .16), (m_ - rx * .30, .26), (m_ + rx * .10, .285)], 12)), .004, "#ffffff", .016, a=.7, k=o_)
        else:
            peak(.50, .80 if h != "flatcap" else .92, .19, None if h != "engine" else sh(c, .9))
    elif h == "ballcap":                                          # round crown, long peak to one side
        q = piece([(-1.06, .42), (-1.10, .92), (-.72, 1.30), (0, 1.42), (.72, 1.28), (1.10, .90), (1.06, .40)], [(1.06, .40), (0, .56), (-1.06, .42)])
        ribs(60, [(.04, 1.40), (.60, 1.28), (1.00, .94), (1.08, .46)], .010, lo, .006, 30, k=q)
        P.fill(R(ring(0, 1.42, .08, .06, 16)), INK)
        shine(q, [(-.84, .90), (-.66, 1.12), (-.34, 1.27)])
        peak(.50, .80, .18, sh(c, .92), out=.54)
    elif h == "beanie":
        q = piece([(-1.02, .50), (-1.08, .96), (-.76, 1.34), (-.1, 1.50), (.62, 1.40), (1.06, 1.00), (1.02, .48)], [(1.02, .48), (0, .64), (-1.02, .50)])
        ribs(24, [(.05, 1.50), (.66, 1.34), (1.02, 1.00), (1.06, .56)], .010, lo, .008, k=q)
        piece([(-1.10, .40), (0, .54), (1.10, .38)], [(1.12, .66), (0, .84), (-1.12, .68)], col=sh(c, 1.10))
        shine(q, [(-.84, 1.00), (-.66, 1.20), (-.36, 1.36)])
    elif h in ("hardhat", "fire", "bike", "army"):
        q = piece([(-1.02, .56), (-1.06, 1.00), (-.70, 1.36), (0, 1.48), (.70, 1.34), (1.06, .98), (1.02, .54)], [(1.02, .54), (0, .68), (-1.02, .56)])
        if h == "hardhat":
            for u in (-.20, .20):
                LT([(u * .8, 1.49), (u, 1.20), (u * 1.15, .74)], .011, lo, .009, k=q)
            brim(1.24, .52, .02, .13, sh(c, 1.06))
        elif h == "fire":                                         # helmet with a comb, a long brim and a shield
            piece([(-.20, .80), (-.22, 1.36), (0, 1.66), (.22, 1.36), (.20, .78)], [(.20, .78), (0, .84), (-.20, .80)], w=OUT * .7, g=((-.2, 1.5), (.3, .9)))
            brim(1.36, .50, .0, .14, sh(c, .94), -.06)
            if cs > .2:
                n_, x0 = len(P.o), R([(1.1 * sn, .9)])[0][0]
                piece([(-.24, 1.14), (0, 1.22), (.24, 1.13)], [(.24, 1.13), (.22, .84), (0, .64), (-.22, .85), (-.24, 1.14)], col=trim, w=.016, g=((-.2, 1.2), (.2, .7)))
                piece([(0, 1.10), (.12, .92), (.06, .78), (-.06, .78), (-.12, .92), (0, 1.10)], col="#d8342b", w=.007)      # a little flame
                pu._map(P.o[n_:], lambda q: np.stack([x0 + q[:, 0] * cs, q[:, 1]], 1))
        elif h == "bike":
            for u in (-.46, 0, .46):
                P.fill(T(rot(ring(u, 1.12 - abs(u) * .16, .085, .19, 22), -u * .7, (u, 1.12))), INK, k=q)
            brim(1.06, .50, .02, .12, lo)
            for sd in (-1, 1):
                P.line(np.multiply([(sd * .98, .46), (sd * .86, -.40), (sd * .20, -1.02)], S), .012)
        else:                                                     # steel helmet with a low rim
            piece([(-1.18, .34), (-1.04, .62), (-.5, .70), (0, .72), (.5, .70), (1.04, .60), (1.18, .32)], [(1.18, .32), (.6, .50), (0, .54), (-.6, .50), (-1.18, .34)], col=sh(c, .92), shadow=True)
        shine(q, [(-.84, .98), (-.64, 1.20), (-.30, 1.35)])
    elif h == "scarf":                                            # headcloth with a cord
        out = spl([(-1.00, -1.20), (-1.24, -.60), (-1.20, .30), (-1.00, .96), (-.5, 1.24), (0, 1.30), (.5, 1.24), (1.00, .96), (1.20, .30), (1.24, -.60), (1.00, -1.20)], 80)
        q = (np.vstack([out, [[.9, -1.15], [-.9, -1.15]]]) if back else np.vstack([out, pu.wrap(np.multiply(spl([(.74, -1.06), (.86, -.40), (.80, .30), (.46, .56), (0, .60), (-.46, .56), (-.80, .30), (-.86, -.40), (-.74, -1.06)], 60), S), deg * .75, .88) / S])) * S
        P.inked(q, c, OUT, seed, l=[-.2, .3, .28, -.25, lo])
        for sd in (-1, 1):
            P.line(spl(np.multiply([(sd * .90, .60), (sd * 1.02, .0), (sd * .98, -1.1)], S), 20), .012, lo, .004, k=q)
        e = spl(np.multiply([(-1.08, .56), (-.55, .82), (0, .89), (.55, .82), (1.08, .56)], S), 40)
        P.line(e, .050, band)
    elif h in ("bowler", "boater", "tophat"):
        top, w0 = {"bowler": (1.50, .84), "boater": (1.12, .74), "tophat": (2.05, .76)}[h]
        if h == "bowler":
            q = piece([(-.84, .62), (-.90, 1.08), (-.58, 1.42), (0, 1.52), (.58, 1.40), (.90, 1.06), (.84, .60)], [(.84, .60), (0, .70), (-.84, .62)])
        else:
            q = piece([(-w0, .62), (-w0, top), (0, top + .09), (w0, top - .02), (w0, .60)][:2], [(-w0, top), (0, top + .09), (w0, top - .02)], [(w0, top - .02), (w0, .60)], [(w0, .60), (0, .70), (-w0, .62)], g=((-.6, 1.4), (.8, 1.2)))
        ribbon(q, .60, .86 if h != "boater" else .84, band if h != "tophat" else d.get("band_c", "#8a2f3a"))
        shine(q, [(-w0 * .72, 1.0), (-w0 * .72, top * .55 + .45), (-w0 * .60, top - .14)])
        brim(1.28, .70, .18, .13, c, .02)
    elif h in ("wide", "ranger"):
        k = h == "wide"
        q = piece([(-.72, .62), (-.78, 1.16), (-.54, 1.56), (-.26, 1.64), (0, 1.50 if k else 1.60), (.26, 1.64), (.56, 1.54), (.78, 1.12), (.72, .60)], [(.72, .60), (0, .70), (-.72, .62)])
        L([(0, 1.50), (.02, 1.34), (-.02, 1.18)], .013, lo, .003, k=q)
        ribbon(q, .60, .80, band)
        brim(1.72 if k else 1.50, .72 if k else .58, .28 if k else .06, .15, c, .04 if k else 0)
        shine(q, [(-.60, 1.04), (-.56, 1.30), (-.42, 1.48)])
        if not k:
            emblem(0, .86, "shield", trim, .036)
    elif h == "kasa":                                             # cone of woven straw: one wide triangle with a soft rim
        q = piece([(-1.74, .50), (-1.02, .98), (-.34, 1.46), (0, 1.60), (.34, 1.45), (1.02, .96), (1.74, .48)], [(1.74, .48), (.95, .36), (0, .30), (-.95, .37), (-1.74, .50)], g=((-.8, 1.3), (.9, .4)), shadow=True)
        for u in np.linspace(-1.5, 1.5, 11):
            L([(u * .03, 1.56), (u * .52, .98), (u, .37 + .05 * abs(u))], .007, lo, k=q)
        for k_ in (.36, .70):
            L([(-1.74 * k_, 1.60 - 1.10 * k_), (0, 1.60 - 1.28 * k_), (1.74 * k_, 1.60 - 1.12 * k_)], .009, lo, k=q)
        shine(q, [(-1.05, .88), (-.62, 1.16), (-.28, 1.40)])
    elif h == "straw":
        q = piece([(-.78, .60), (-.82, 1.06), (-.52, 1.34), (0, 1.42), (.52, 1.32), (.82, 1.04), (.78, .58)], [(.78, .58), (0, .68), (-.78, .60)])
        ribbon(q, .58, .80, band)
        f = brim(1.58, .60, .20, .18)
        for u in np.linspace(-1.4, 1.4, 13):
            L([(u, .34), (u * .93, .56), (u * .88, .74)], .006, lo, k=f)
        for e in ((1.50, .10), (-1.52, .22), (-1.40, -.02)):
            L([(e[0], .58), (e[0] * 1.14, .60 + e[1])], .012, INK, .004)
    elif h == "pith":
        q = piece([(-.98, .58), (-1.00, 1.04), (-.62, 1.42), (0, 1.56), (.62, 1.40), (1.00, 1.02), (.98, .56)], [(.98, .56), (0, .68), (-.98, .58)])
        P.inked(R(ring(0, 1.58, .09, .08, 18)), c, .012, seed)
        ribbon(q, .56, .78, band)
        shine(q, [(-.78, 1.00), (-.60, 1.22), (-.28, 1.38)])
        brim(1.46, .34, -.10, .20, sh(c, 1.05), -.10)
    elif h == "wrap":                                             # wound cloth, with a veil over the mouth if veil is true
        q = piece([(-1.08, .30), (-1.28, .78), (-1.00, 1.24), (-.40, 1.48), (.34, 1.50), (1.00, 1.24), (1.28, .80), (1.08, .28)], [(1.08, .28), (.4, .44), (-.4, .46), (-1.08, .30)], shadow=True)
        for a, b, m in (((-1.24, .74), (1.06, 1.22), (0, .76)), ((1.26, .62), (-.96, 1.26), (.2, .86)), ((-1.0, 1.22), (.74, 1.46), (-.2, 1.26))):
            L([a, m, b], .016, lo, .006, k=q)
        if back and d.get("veil", True):                          # the same cloth from behind: it goes round the neck
            v = np.vstack([spl([(-1.02, .10), (-.5, .02), (0, .0), (.5, .02), (1.02, .10)], 40), spl([(1.05, -.5), (.80, -1.02), (.30, -1.30), (-.30, -1.30), (-.80, -1.02), (-1.05, -.5)], 50)]) * S
            P.inked(v, c, OUT, seed, l=[-.1, 0, .22, -.36, lo])
            for k in (.42, .80):
                P.line(spl(np.multiply([(-.98, -k + .14), (0, -k - .06), (.98, -k + .16)], S), 24), .014, lo, .005, k=v)
        if not back and d.get("veil", True):
            v = pu.wrap(np.multiply(np.vstack([spl([(-1.04, -.10), (-.5, -.28), (0, -.32), (.5, -.28), (1.04, -.10)], 40), spl([(1.06, -.5), (.80, -1.02), (.30, -1.34), (-.30, -1.34), (-.80, -1.02), (-1.06, -.5)], 50)]), S), deg * .5)
            P.inked(v, c, OUT, seed, l=[-.1, 0, .22, -.36, lo])
            for k in (.56, .86):
                P.line(spl(np.multiply([(-.96, -k + .14), (0, -k - .10), (.96, -k + .16)], S), 24), .014, lo, .005, k=v)
    elif h in ("hood", "knight", "cowl", "balaclava"):   # covers the whole head: the face shows through a window
        big = {"knight": 1.16, "hood": 1.20, "cowl": 1.20, "balaclava": 1.04}[h]
        col = c
        if h == "cowl":                                           # soft cloth hood with a drooping point
            q = np.vstack([spl([(-.92, -1.12), (-1.24, -.4), (-1.20, .50), (-.70, 1.20), (.10, 1.46), (.62, 1.30), (1.12, .62), (1.24, -.3), (.92, -1.12)], 90), spl([(.92, -1.12), (0, -1.02), (-.92, -1.12)], 20)]) * S
        else:
            q = ring(0, 0, S[0] * big, S[1] * big, 90, 2.15)
        P.inked(q, col, OUT, seed, l=[-.2, .3, .26, -.3, sh(col, .70)])
        if h == "balaclava":
            for u in np.linspace(-.9, .9, 9):
                P.line(spl(np.multiply([(u * .4, 1.0), (u, .1), (u * .5, -1.0)], S), 20), .008, hi, k=q, a=.5)
        if h == "knight":
            for sd in (-1, 1):
                P.inked(ring(sd * S[0] * 1.08, 0, .036, .036, 18), trim, .010, seed)
            P.inked(np.vstack([spl([(-1.12, .40), (-.5, .96), (.3, 1.02), (1.12, .42)], 24), spl([(1.16, .62), (.4, 1.30), (-.5, 1.26), (-1.16, .60)], 24)]) * S, sh(c, 1.08), OUT * .8, seed, l=[-.2, .3, .2, .1, lo])
            for u in (-.4, 0, .4):
                P.line(np.multiply([(u, 1.02), (u, 1.14)], S), .016)
        P.line(np.stack([np.cos(np.radians(np.linspace(112, 152, 14))) * S[0] * big * .90, np.sin(np.radians(np.linspace(112, 152, 14))) * S[1] * big * .90], 1), .005, "#ffffff", .024, k=q, a=.9)
        if not back:
            wx, wy, sq, y = {"knight": (.82, .70, 2.6, -.02), "hood": (.84, .52, 4, .04), "cowl": (.86, .86, 2.1, -.06), "balaclava": (.68, .31, 3.6, .03)}[h]
            w_ = pu.wrap(ring(0, S[1] * y, S[0] * wx, S[1] * wy, 60, sq) / (big + .06), deg) * (big + .06)      # on the ball of the hood itself
            P.inked(w_, d.get("skin", "#fdfdff"), OUT * .8, seed, l=[-.1, .12, .24, -.2, "#c9cbee"])
            if h == "balaclava":
                m_ = pu.wrap(ring(0, -S[1] * .42, .070, .044, 30), deg)
                P.inked(m_, d.get("skin", "#fdfdff"), OUT * .5, seed)
    elif h == "cloche":
        q = piece([(-1.10, .26), (-1.14, .84), (-.74, 1.30), (0, 1.44), (.74, 1.30), (1.14, .82), (1.10, .24)], [(1.18, .16), (.5, .40), (-.5, .44), (-1.18, .18)], shadow=True)
        ribbon(q, .34, .56, band, 1.3, .20)
        emblem(.62, .70, "round", trim, .050)
        shine(q, [(-.88, .86), (-.66, 1.10), (-.34, 1.26)])
    elif h == "chef":
        q = piece([(-.82, .60), (-.90, 1.20), (-1.22, 1.46), (-1.06, 1.90), (-.52, 2.00), (0, 2.14), (.54, 1.98), (1.10, 1.86), (1.22, 1.42), (.90, 1.18), (.82, .58)], [(.82, .58), (0, .70), (-.82, .60)], g=((-.8, 1.8), (1.2, 1.0)), gcol="#c9c6e2")
        for u in np.linspace(-.66, .66, 7):
            L([(u, .64), (u * 1.05, 1.24)], .009, "#a9a5c8", .004, k=q)
        for x, y in ((-.5, 1.86), (.46, 1.84)):
            L([(x, y), (x * .7, 1.62), (x * .74, 1.44)], .012, "#a9a5c8", .003, k=q)
    elif h == "bandana":
        q = piece([(-1.05, .44), (-1.08, .86), (-.72, 1.22), (0, 1.34), (.72, 1.20), (1.08, .84), (1.05, .42)], [(1.05, .42), (0, .58), (-1.05, .44)], shadow=True)
        for x, y in ((-.72, .70), (-.36, .98), (0, .78), (.34, 1.04), (.70, .74), (-.02, 1.20), (-.70, 1.02)):
            P.fill(R(ring(x, y, .058, .058, 14)), "#fff8ea", k=q)
        for dx, dy in ((1.46, .52), (1.36, .20)):
            piece([(1.02, .52), (dx * .92, dy + .10), (dx, dy), (dx * .90, dy - .10), (1.02, .42)], [(1.02, .42), (1.02, .52)], w=OUT * .7, g=((1, .6), (1.4, .1)))
        P.inked(R(ring(1.07, .46, .10, .10, 18)), c, OUT * .6, seed)
    elif h == "crown":
        a = [(-.78, .60), (-.96, 1.46), (-.50, 1.08), (-.30, 1.62), (0, 1.12), (.30, 1.60), (.50, 1.06), (.96, 1.42), (.78, .58)]
        q = R(np.vstack([np.array(a), spl([(.78, .58), (0, .70), (-.78, .60)], 16)]))
        P.inked(q, c, OUT, seed, l=G((-.8, 1.3), (.9, .7)))
        for x, y in ((-.96, 1.46), (-.30, 1.62), (.30, 1.60), (.96, 1.42)):
            P.inked(R(ring(x, y, .085, .085, 16)), hi, .010, seed)
        for x, col in ((-.44, "#d8405a"), (0, "#3f8fd8"), (.44, "#d8405a")):
            P.inked(R(ring(x, .86 - abs(x) * .1, .09, .10, 16)), col, .009, seed)
    elif h == "crested":                                          # helmet with a brush of red bristles
        pc = d.get("plume_c", "#d8342b")
        f = piece([(-.16, 1.30), (-.50, 1.70), (-.10, 2.06), (.52, 1.96), (1.02, 1.50), (1.14, 1.10)], [(1.14, 1.10), (.80, 1.22), (.40, 1.42), (.10, 1.38), (-.16, 1.30)], col=pc, g=((-.3, 1.9), (1.0, 1.2)))
        for t in np.linspace(0, 1, 9):
            L([(.1 + t * .6, 1.40 - t * .2), (-.2 + t * 1.25, 2.0 - t * .65)], .010, sh(pc, .6), .004, k=f)
        q = piece([(-1.02, .52), (-1.04, .98), (-.68, 1.30), (0, 1.42), (.68, 1.28), (1.04, .96), (1.02, .50)], [(1.02, .50), (0, .66), (-1.02, .52)])
        ribbon(q, .50, .66, trim, 1.2, .15)
        shine(q, [(-.82, .94), (-.64, 1.14), (-.30, 1.28)])
    elif h == "pirate":
        q = piece([(-1.36, .60), (-1.10, 1.10), (-.50, 1.22), (0, 1.52), (.50, 1.20), (1.10, 1.08), (1.36, .56)], [(1.36, .56), (.7, .62), (0, .56), (-.7, .64), (-1.36, .60)], shadow=True)
        L([(-1.28, .70), (-.7, .98), (0, 1.20), (.7, .96), (1.28, .66)], .016, trim, k=q)
        emblem(0, .88, "skull", r=.074)
    elif h == "visor":
        piece([(-1.06, .42), (0, .58), (1.06, .40)], [(1.07, .62), (0, .80), (-1.07, .64)])
        peak(.56, .98, .26, sh(c, 1.15))
    elif h == "nightcap":
        q = piece([(-1.04, .46), (-1.02, .92), (-.62, 1.30), (.10, 1.50), (.90, 1.30), (1.40, .70), (1.52, .10)], [(1.52, .10), (1.36, .30), (1.04, .46)], [(1.04, .46), (0, .60), (-1.04, .46)])
        for u in np.linspace(-.8, 1.6, 7):
            L([(u - .3, .40), (u - .1, .96), (u + .3, 1.60)], .030, d.get("trim_c", "#fff6e6"), k=q)
        P.inked(R(ring(1.50, .02, .18, .18, 24)), "#fffaf0", OUT * .8, seed)
        piece([(-1.10, .38), (0, .52), (1.10, .36)], [(1.10, .58), (0, .74), (-1.10, .60)], col="#fffaf0", gcol="#c9c6e2")
    elif h == "bucket":
        q = piece([(-.80, .62), (-.74, 1.26), (0, 1.36), (.74, 1.24), (.80, .60)], [(.80, .60), (0, .70), (-.80, .62)])
        ribbon(q, .60, .78, band)
        f = brim(1.34, .48, -.06, .20, c, -.10)
        for x, y, col in ((-.46, 1.02, "#d8405a"), (.06, 1.10, "#f3c64b"), (.50, .98, "#3f8fd8")):
            P.inked(R(rot(ring(x, y, .12, .055, 16), .5, (x, y))), col, .008, seed)
    elif h == "fez":
        q = piece([(-.60, .72), (-.44, 1.46)], [(-.44, 1.46), (0, 1.52), (.44, 1.44)], [(.44, 1.44), (.60, .70)], [(.60, .70), (0, .78), (-.60, .72)])
        L([(0, 1.50), (.40, 1.46), (.66, 1.10), (.68, .86)], .012, trim)
        P.inked(R(ring(.68, .78, .06, .12, 14)), trim, .008, seed)
        shine(q, [(-.44, .94), (-.36, 1.30)])
    elif h == "beret":
        q = piece([(-1.02, .62), (-1.30, .92), (-.90, 1.26), (-.10, 1.40), (.70, 1.30), (1.16, .98), (1.00, .60)], [(1.00, .60), (0, .70), (-1.02, .62)], shadow=True)
        L([(-.10, 1.38), (-.06, 1.54)], .026)
        ribbon(q, .58, .68, lo)
        shine(q, [(-1.04, .96), (-.74, 1.14), (-.34, 1.24)])
    elif h == "wizard":
        q = piece([(-.74, .62), (-.44, 1.30), (.02, 2.00), (.34, 2.46)], [(.34, 2.46), (.40, 1.90), (.56, 1.20), (.74, .60)], [(.74, .60), (0, .70), (-.74, .62)])
        for x, y, r in ((-.16, 1.14, .05), (.24, 1.42, .04), (.16, 1.90, .034)):
            b = R([(x, y)])[0]
            a = np.linspace(math.pi / 2, math.pi / 2 + 2 * math.pi, 10, endpoint=False)
            P.fill(np.stack([b[0] + np.cos(a) * np.where(np.arange(10) % 2, .42, 1) * r, b[1] + np.sin(a) * np.where(np.arange(10) % 2, .42, 1) * r], 1), trim, k=q)
        ribbon(q, .60, .80, trim)
        brim(1.36, .66, .14, .14)
    if fig is None and pu.LAYERS:                                   # a hat on its own (held in a hand): no figure, but the same hat
        Ls = pu._layers(d, {})
        if any("hat" in q for q in Ls):
            fig = pu.Fig(d, {}, Ls)
            fig.__dict__.update(seed=seed, deg=deg, view=view, head=head)
    if fig:
        fig.mark["hat_badge"] = tuple(badge)
        fig.call("hat", P, fig, first)


def _lon(u, deg):
    """where something at u (-1 to 1 across the front) is after a turn: -90 left edge, 0 facing us, 90 right edge"""
    return np.degrees(np.arcsin(np.clip(u, -1, 1))) + (deg + 180) % 360 - 180


# ---------------------------------------------------------------- clothes
class Cloth:
    """the body as a layer draws on it. Body units: u -1..1 across the side that faces us (0 the middle; a band runs to +-1.3 to go round the edges),
    v 0 at the hips to 1 at the neck (1.12 the top of the shoulders), below 0 down a skirt (-1 = one leg length).
    turn=True: sewn on the front, it travels round the body as the person turns (draw it only `if C.front`, the back is plain);
    turn=False: it goes all the way round (bands, hems), a turn does not change it. clip=True cuts at the outline of the body.
    P pen, d design, st state, G the figure (puppet.Fig), b outline of the body, c body colour, W H LEG sizes in metres, hang flare of the skirt."""

    def __init__(s, P, d, b, view, phi, G=None):
        s.P, s.d, s.b, s.view, s.phi, s.G = P, d, b, view, phi, G
        s.st = G.st if G else {}
        s.front, s.c = view != "back", d["body_c"]
        s.W, s.H, s.LEG = pu.BODY_W * d.get("wide", 1), pu.BODY_H * d.get("tall", 1), pu.LEG * d.get("legs", 1)
        s.hang, s.flare = skirt(d)

    def M0(s, q):
        """body units -> metres, no turn"""
        q = np.asarray(q, float)
        u, v = q[:, 0], q[:, 1]
        return np.stack([s.W * pu._prof(np.clip(v, 0, 1)) * (1 + s.flare * np.clip(-v, 0, 1)) * u, np.where(v < 0, v * s.LEG, s.H * v) - .012 * (1 - np.minimum(1, u * u))], 1)

    def M(s, q):
        """body units -> metres, turned with the body"""
        q = np.array(q, float)
        if s.front:
            q[:, 0] = 1.12 * np.sin(np.radians(np.clip(_lon(q[:, 0] / 1.12, s.phi), -90, 90)))
        return s.M0(q)

    def at(s, u, v, turn=True):
        return (s.M if turn else s.M0)([(u, v)])[0]

    def fill(s, q, col, turn=True, clip=True, **o):
        s.P.fill((s.M if turn else s.M0)(q), col, k=s.b if clip else None, **o)

    def line(s, q, w=.011, col=INK, w1=None, turn=True, clip=True, **o):
        """a smooth line through the points q"""
        s.P.line((s.M if turn else s.M0)(pu.spl(q, 18) if len(q) > 2 else np.linspace(q[0], q[1], 12)), w, col, w1, k=s.b if clip else None, **o)

    def piece(s, q, col, w=.011, turn=True, clip=True, lift=False, n=6):
        """a flat piece with a dark edge from the corner points q; lift: a thin shadow under it, so it lies ON the cloth. Gives back its outline in metres"""
        m = (s.M if turn else s.M0)(np.vstack([np.linspace(a, e, n)[:-1] for a, e in zip(q, list(q[1:]) + [q[0]])]))
        k = s.b if clip else None
        s.P.fill(pu.grow(m, w, 0, 0), INK, k=k)
        s.P.fill(m, col, k=k)
        if lift:
            s.P.fill(m + [0, -.012], "#1a1026", a=.22, k=k)
            s.P.fill(m, col, k=k)
        return m

    def band(s, v0, v1, col, ink=True, **o):
        """a band all the way round, from height v0 to v1"""
        u = np.linspace(-1.3, 1.3, 24)
        if ink:
            s.fill(np.vstack([np.stack([u, u * 0 + v0 - .018], 1), np.stack([u[::-1], u * 0 + v1 + .018], 1)]), INK, False)
        s.fill(np.vstack([np.stack([u, u * 0 + v0], 1), np.stack([u[::-1], u * 0 + v1], 1)]), col, False, **o)

    def dot(s, u, v, col, r=.016, turn=True):
        """a button"""
        x, y = s.at(u, v, turn)
        s.P.fill(pu.ring(x, y, r + .007, r + .007, 18), INK, k=s.b)
        s.P.fill(pu.ring(x, y, r, r, 18), col, k=s.b)

    def dashes(s, q, col, w=.006, n=40, turn=True):
        """a stitched seam along the points q"""
        q = np.asarray(pu.spl(q, n) if len(q) > 2 else np.linspace(q[0], q[1], n))
        for i in range(0, len(q) - 2, 4):
            s.P.line((s.M if turn else s.M0)(q[i:i + 3]), w, col, k=s.b)


def clothes(P, d, b, view, phi, fig=None):
    k = d.get("outfit", "plain")
    if k not in OUTFITS:
        raise SystemExit(f"no outfit called {k}; there are: " + " ".join(OUTFITS))
    sh, spl, ring, grow = pu.shade, pu.spl, pu.ring, pu.grow
    c, c2, trim = d["body_c"], d.get("body_c2", "#fff6e6"), d.get("trim_c", "#e2b23c")
    lo, hi = sh(c, .70), sh(c, 1.35)
    W, H = pu.BODY_W * d.get("wide", 1), pu.BODY_H * d.get("tall", 1)
    LEG = pu.LEG * d.get("legs", 1)
    back, front = view == "back", view != "back"
    hang, flare = skirt(d)

    def M0(q):                                                    # goes all the way round: a turn does not change it
        q = np.asarray(q, float)
        u, v = q[:, 0], q[:, 1]
        return np.stack([W * pu._prof(np.clip(v, 0, 1)) * (1 + flare * np.clip(-v, 0, 1)) * u, np.where(v < 0, v * LEG, H * v) - .012 * (1 - np.minimum(1, u * u))], 1)

    def M(q):                                                     # sewn on: travels round the body with the turn
        q = np.array(q, float)
        if front:
            q[:, 0] = 1.12 * np.sin(np.radians(np.clip(_lon(q[:, 0] / 1.12, phi), -90, 90)))
        return M0(q)
    F = lambda q, col, **o: P.fill(M(q), col, k=b, **o)
    L = lambda q, w=.011, col=INK, w1=None, **o: P.line(M(spl(q, 18) if len(q) > 2 else np.linspace(q[0], q[1], 12)), w, col, w1, k=b, **o)

    def box(q, col, w=.011):
        """a small flat piece with a dark edge"""
        m = M(np.vstack([np.linspace(a, e, 6)[:-1] for a, e in zip(q, list(q[1:]) + [q[0]])]))
        P.fill(grow(m, w, 0, 0), INK, k=b)
        P.fill(m, col, k=b)

    F0 = lambda q, col, **o: P.fill(M0(q), col, k=b, **o)
    L0 = lambda q, w=.011, col=INK, w1=None, **o: P.line(M0(spl(q, 18) if len(q) > 2 else np.linspace(q[0], q[1], 12)), w, col, w1, k=b, **o)

    def around(n, v, off=0.0):
        """n points spaced evenly round the whole body at height v; gives those that face us, so a pattern has no end at the side"""
        a = (np.arange(n) + off) * 360 / n + phi
        return [M0([(1.12 * math.sin(math.radians(q)), v)])[0] for q in a if math.cos(math.radians(q)) > .02]

    def band(v0, v1, col, ink=True, **o):
        u = np.linspace(-1.3, 1.3, 24)
        if ink:
            F0(np.vstack([np.stack([u, u * 0 + v0 - .018], 1), np.stack([u[::-1], u * 0 + v1 + .018], 1)]), INK)
        F0(np.vstack([np.stack([u, u * 0 + v0], 1), np.stack([u[::-1], u * 0 + v1], 1)]), col, **o)

    def button(u, v, col=trim, r=.016):
        x, y = M([(u, v)])[0]
        P.fill(ring(x, y, r + .007, r + .007, 18), INK, k=b)
        P.fill(ring(x, y, r, r, 18), col, k=b)

    def pocket(u0, u1, v0, v1, col=None):
        box([(u0, v1), (u1, v1), (u1, v0), (u0, v0)], col or sh(c, .90), .009)

    def belt(v, col=None, buckle=trim, h=.075):
        band(v, v + h, col or "#5a3a26")
        if front:
            box([(-.15, v - .012), (.15, v - .012), (.15, v + h + .012), (-.15, v + h + .012)], buckle)
            F([(-.07, v + .020), (.07, v + .020), (.07, v + h - .020), (-.07, v + h - .020)], INK)

    def collar(col, v=.78, w=.46):
        for sd in (-1, 1):
            box([(sd * .06, v + .07), (sd * .30, v - .02), (sd * (w + .06), .95), (sd * w, 1.12), (sd * .10, 1.10)], col, .010)

    def opening(col, v=.45, w=.36):
        """a V at the neck showing what is worn underneath"""
        F([(-w, 1.12), (w, 1.12), (.03, v), (-.03, v)], col)
        L([(-w, 1.10), (-.02, v)], .013)
        L([(w, 1.10), (.02, v)], .013)

    def lapels(col, v=.42, w=.40):
        for sd in (-1, 1):
            box([(sd * .03, v), (sd * .30, .70), (sd * (w + .14), .76), (sd * (w + .08), 1.12), (sd * .22, 1.12)], col, .010)

    def tie(col, v=.48):
        box([(-.09, .90), (.09, .90), (.06, .80), (.13, v + .08), (0, v), (-.13, v + .08), (-.06, .80)], col, .009)
    if k == "plain":
        if front:
            L([(-.46, 1.04), (0, .86), (.46, 1.04)], .015, lo)
        if d.get("print") and front:
            P.inked(M(np.array(ring(0, .46, .42, .17, 40))), c2, .010, 1, k=b)
    elif k == "polo":
        if front:
            collar(hi, .80, .38)
            L([(0, .86), (0, .60)], .011)
            for v in (.74, .64):
                button(.0, v, c2, .010)
    elif k in ("cardigan", "waistcoat", "tux", "suit"):
        tk = dict(cardigan=.42, waistcoat=.44, tux=.36, suit=.40)[k]
        if k == "waistcoat":                                      # shirt shows at the shoulders
            for sd in (-1, 1):
                F0([(sd * 1.3, .52), (sd * .78, .66), (sd * .66, 1.12), (sd * 1.3, 1.12)], c2)
                L0([(sd * 1.1, .54), (sd * .80, .68), (sd * .66, 1.08)], .012)
        if front:
            opening(c2, tk)
            if k in ("suit", "cardigan") and d.get("tie_c"):
                tie(d["tie_c"], tk + .04)
            if k in ("suit", "tux"):
                lapels(sh(c, 1.22) if k == "suit" else "#2a2536" if c != "#2a2536" else "#4a4460", tk)
            L([(0, tk), (0, -.06)], .011)
            for v in ((.30, .16) if k in ("suit", "tux") else (.34, .22, .10)):
                button(.0 if k != "suit" else .08, v, d.get("button_c", trim if k != "suit" else sh(c, .5)), .013)
            if k == "cardigan":
                for sd in (-1, 1):
                    pocket(*sorted((sd * .40, sd * .80)), .12, .28)
    elif k in ("coat", "uniform", "soldier", "safari"):
        if front:
            if k in ("coat", "safari"):
                opening(c2, .60, .30)
                if d.get("tie_c"):
                    tie(d["tie_c"], .64)
                lapels(sh(c, 1.15), .58)
            else:
                collar(sh(c, 1.12), .84, .36)
            L([(0, .58 if k in ("coat", "safari") else .84), (0, -.06)], .011)
            if k == "coat":
                for v in (.46, .30, .14):
                    for u in (-.30, .30):
                        button(u, v, trim, .020)
            else:
                for v in ((.68, .54, .14) if k != "safari" else (.46, .14)):
                    button(0, v, trim if k != "safari" else sh(c, .5), .013)
                pocket(-.72, -.30, .52, .66, sh(c, 1.10))
                pocket(.30, .72, .52, .66, sh(c, 1.10))
        if k != "coat":
            belt(.25, d.get("belt_c", "#4a3226"))
            if k == "soldier" and front:
                for u in (-.80, -.50, .50, .80):
                    box([(u - .11, .20), (u + .11, .20), (u + .11, .35), (u - .11, .35)], sh(d.get("belt_c", "#4a3226"), 1.35), .009)
    elif k == "overalls":
        if front:
            opening(sh(c, .86), .74, .30)
        band(-.1, .44, c2)
        for sd in (-1, 1):                                       # at the back the straps run down to the trousers
            q = [(sd * .40, .66), (sd * .52, .92), (sd * .60, 1.12)] if front else [(sd * .16, .40), (sd * .34, .72), (sd * .56, 1.12)]
            L(q, .066)
            L(q, .042, c2)
        if front:
            box([(-.50, .44), (.50, .44), (.45, .74), (-.45, .74)], sh(c2, 1.08))
            F([(-.49, .38), (.49, .38), (.49, .47), (-.49, .47)], sh(c2, 1.08))
            pocket(-.24, .24, .48, .62, sh(c2, .92))
            for sd in (-1, 1):
                button(sd * .39, .70, "#e2b23c", .017)
    elif k == "stripes":
        for v in np.arange(.06, .98, .20):
            band(v, v + .10, c2, False)
        if front:
            L([(-.46, 1.04), (0, .88), (.46, 1.04)], .015, lo)
    elif k in ("vest", "hivis"):                                  # reflective waistcoat over a shirt
        s = d.get("body_c2", "#4f6b8c")
        for sd in (-1, 1):
            F0([(sd * 1.3, .54), (sd * .84, .68), (sd * .74, 1.12), (sd * 1.3, 1.12)], s)       # the shirt comes out where the arms are, whichever way the body is turned
            L0([(sd * 1.1, .56), (sd * .84, .70), (sd * .74, 1.08)], .012)
        for v in (.16, .40):
            band(v, v + .10, "#eceef2")
        for sd in (-1, 1):
            F([(sd * .42, .50), (sd * .62, .50), (sd * .58, 1.12), (sd * .40, 1.12)], "#eceef2")
            for u in (.41, .62):
                L([(sd * u, .50), (sd * u * .95, 1.10)], .009)
        if front:
            opening(s, .74, .24)
            L([(0, .74), (0, -.06)], .012)
    elif k in ("robe", "kimono"):
        for u, e in ((-.50, -.62), (.06, .10), (.56, .74)):
            L([(u, .20), ((u + e) / 2, -.3), (e, -.80)], .013, lo, .006)
        if front:
            if k == "kimono":                                     # crossed collar and a wide sash
                for a, e in ((-.40, .14), (.40, -.14)):
                    L([(a, 1.10), (e, .52)], .084)
                    L([(a, 1.10), (e, .52)], .058, c2)
            else:
                opening(sh(c, .86), .62, .24)
        if k == "kimono":
            band(.26, .46, d.get("sash_c", trim))
        band(-.83 if k == "kimono" else -.82, -.74, d.get("sash_c", trim) if k == "kimono" else lo)
    elif k in ("haori", "hakama"):                                # wide pleated trousers; haori adds an open jacket to the thighs
        pc, sc_ = d.get("pants_c", "#8d8a99"), d.get("sash_c", "#f4efe2")
        band(-1.1, .24, pc)
        for u in (-.86, -.58, -.30, .30, .58, .86):
            L([(u * .86, .18), (u * .96, -.35), (u * 1.04, -.80)], .013, sh(pc, .68), .007)
        L([(0, -.10), (0, -.84)], .030, sh(pc, .45), .044)         # the split between the legs
        if k == "hakama":
            band(.24, .38, sc_)
            if front:
                box([(-.15, .20), (.15, .20), (.18, .36), (-.18, .36)], sc_)
                for a, e in ((.38, -.10), (-.38, .10)):
                    L([(a, 1.12), (e, .44)], .084)
                    L([(a, 1.12), (e, .44)], .056, c2)
        else:
            if front:
                F([(-.36, 1.14), (.36, 1.14), (.36, .30), (-.36, .30)], c2)
                for a, e in ((.26, -.08), (-.26, .08)):
                    L([(a, 1.12), (e, .52)], .060)
                    L([(a, 1.12), (e, .52)], .036, sh(c2, 1.5))
                F([(-.40, .20), (.40, .20), (.40, .36), (-.40, .36)], sc_)
                L([(-.40, .36), (.40, .36)], .012)
                L([(-.40, .20), (.40, .20)], .012)
            if front and abs((phi + 180) % 360 - 180) > 12:       # turned: the back of the jacket comes round the side
                F0([(-1.5, 1.14), (1.5, 1.14), (1.5, -.36), (-1.5, -.36)], c)
                L0([(-1.3, -.36), (0, -.375), (1.3, -.36)], .022)
                F([(-.42, .32), (.42, .32), (.54, -.40), (-.54, -.40)], pc)
                F([(-.40, 1.14), (.40, 1.14), (.40, .34), (-.40, .34)], c2)
                for a, e in ((.26, -.08), (-.26, .08)):
                    L([(a, 1.12), (e, .52)], .060)
                    L([(a, 1.12), (e, .52)], .036, sh(c2, 1.5))
                F([(-.42, .20), (.42, .20), (.42, .36), (-.42, .36)], sc_)
                L([(-.40, .36), (.40, .36)], .012)
                L([(-.40, .20), (.40, .20)], .012)
            for sd in (-1, 1):                                    # the two halves of the jacket hang open
                edge = [(sd * .34, 1.14), (sd * .40, .30), (sd * .52, -.36)] if front else [(0, 1.14), (0, .30), (0, -.36)]
                m = [*edge, (sd * 1.5, -.36), (sd * 1.5, 1.14)]
                F(m, c)
                L([(sd * 1.5, -.36), (sd * .9, -.375), edge[-1]], .022)
                L([(sd * 1.4, -.325), (sd * .9, -.335), (edge[-1][0] + sd * .04, -.325)], .010, trim)
                if front:
                    L(edge, .050)
                    L(edge, .026, sh(c, 1.45))
    elif k == "happi":                                            # short work jacket tied with a sash
        if front:
            for a, e in ((.40, -.12), (-.40, .12)):
                L([(a, 1.12), (e, .44)], .086)
                L([(a, 1.12), (e, .44)], .058, c2)
            L([(.10, .20), (.14, -.24)], .012)
        band(.22, .36, d.get("sash_c", trim))
        if front:
            box([(.16, .19), (.34, .19), (.34, .39), (.16, .39)], d.get("sash_c", trim))
        band(-.215, -.15, c2)
    elif k == "mawashi":                                          # bare chest and a thick sumo belt
        sc_ = d.get("sash_c", trim)
        if front:
            for sd in (-1, 1):
                L([(sd * .12, .66), (sd * .42, .57), (sd * .80, .70)], .015, sh(c, .70), .005)
            P.fill(ring(*M([(0, .33)])[0], .011, .014, 12), sh(c, .55), k=b)
            L([(-.46, .25), (0, .205), (.46, .25)], .012, sh(c, .70), .005)
        band(-.2, .16, sc_)
        L([(-1.1, .07), (0, .05), (1.1, .07)], .010, sh(sc_, .62))
        if front:
            box([(-.20, -.13), (.20, -.13), (.22, .155), (-.22, .155)], sh(sc_, 1.18))
            L([(0, .12), (0, -.10)], .010, sh(sc_, .62))
    elif k == "tunic":
        if front:
            opening(c2, .74, .22)
        belt(.22, d.get("belt_c", "#5a3a26"))
        for u in (-.45, .45):
            L([(u, .18), (u * 1.1, -.24)], .011, lo)
    elif k in ("shirt", "apron"):
        if front:
            L([(0, .84), (0, -.06)], .010)
            collar(c2, .80, .38)
            if d.get("tie_c"):
                tie(d["tie_c"], .34)
            else:
                for v in (.66, .48, .30, .12):
                    button(0, v, c2, .011)
            if k == "shirt":
                pocket(.34, .72, .54, .68)
        if k == "apron":                                          # its string goes round the waist
            band(.37, .41, d.get("apron_c", "#f6efdf"))
            if not front:
                for a, e in ((-.26, .47), (.26, .47), (-.14, .20), (.16, .18)):
                    L([(0, .39), (a, e)], .034)
                    L([(0, .39), (a, e)], .016, d.get("apron_c", "#f6efdf"))
        if k == "apron" and front:
            a = d.get("apron_c", "#f6efdf")
            for sd in (-1, 1):
                L([(sd * .34, .80), (sd * .48, 1.10)], .024)
            box([(-.80, -.12), (.80, -.12), (.84, .40), (.42, .54), (.36, .82), (-.36, .82), (-.42, .54), (-.84, .40)], a)
            pocket(-.36, .36, .12, .30, sh(a, .92))
    elif k == "jumpsuit":                                         # one piece with a zip
        if front:
            collar(sh(c, 1.12), .82, .40)
            L([(0, .84), (0, -.06)], .024)
            L([(0, .83), (0, -.06)], .009, "#e6e8ee")
            pocket(.28, .70, .54, .68, sh(c, 1.10))
        belt(.27, d.get("belt_c", "#4a3226"))
    elif k == "firesuit":                                         # turnout coat: bright bands and clasps
        for v in (.14, .50):
            band(v, v + .10, d.get("band2_c", "#f2d21f"))
            band(v + .030, v + .070, "#eef0f4", False)
        if front:
            collar(sh(c, .84), .84, .40)
            L([(0, .84), (0, -.06)], .014)
            for v in (.74, .34):
                box([(-.16, v), (.16, v), (.16, v + .055), (-.16, v + .055)], "#c9ccd6", .009)
    elif k == "aloha":
        for i, (x, y) in enumerate([q for v, off in ((.82, .0), (.58, .5), (.36, .1), (.13, .6)) for q in around(6, v, off)]):
            for j in range(5):
                a = j * 1.2566 + i
                P.fill(ring(x + math.cos(a) * .024, y + math.sin(a) * .024, .019, .019, 12), c2, k=b)
            P.fill(ring(x, y, .013, .013, 10), trim, k=b)
        if front:
            collar(hi, .80, .40)
            L([(0, .84), (0, -.06)], .010)
    elif k == "dress":
        if front:
            collar(c2, .82, .40)
        band(.24, .33, d.get("belt_c", c2))
        for u in (-.6, -.2, .2, .6):
            L([(u, .20), (u * 1.1, -.44)], .012, lo, .006)
        for v, off in ((-.12, 0), (-.30, .5)):
            for x, y in around(16, v, off):
                P.fill(ring(x, y, .013, .013, 10), c2, k=b)
    elif k == "labcoat":
        s = d.get("body_c2", "#7fb7d8")
        if front:
            opening(s, .40, .34)
            if d.get("tie_c"):
                tie(d["tie_c"], .50)
            lapels(sh(c, .97), .40, .38)
            L([(0, .40), (0, -.4)], .012)
            for v in (.28, .12):
                button(.07, v, "#8f93b4", .012)
            pocket(.34, .76, .52, .66, "#f4f5fb")
            L([(.46, .62), (.46, .74)], .016, "#3f6fd8")
    elif k == "harness":
        for sd in (-1, 1):
            L([(sd * .56, 1.12), (sd * .50, .50), (sd * .42, -.02)], .074)
            L([(sd * .56, 1.12), (sd * .50, .50), (sd * .42, -.02)], .050, c2)
        for v in (.18, .56):
            band(v, v + .085, c2)
        if front:
            box([(-.14, .155), (.14, .155), (.14, .29), (-.14, .29)], "#d9dce4")
    elif k == "armor":
        L0([(-1.1, .42), (0, .34), (1.1, .42)], .014)
        L0([(-1.1, .24), (0, .16), (1.1, .24)], .014)
        L([(0, 1.0), (0, .36)], .013, lo)
        L([(-.60, .86), (-.64, .64), (-.58, .48)], .006, "#ffffff", .030, a=.9)
        for sd in (-1, 1):
            x, y = M([(sd * .86, .84)])[0]
            P.inked(ring(x, y, .085, .070, 26, 2.3), hi, .016, 1, l=[float(x - .06), float(y + .05), float(x + .06), float(y - .05), lo])
        band(.02, .10, d.get("belt_c", "#5a3a26"))
    elif k == "hoodie":
        L([(-.66, 1.10), (-.30, .84), (0, .80), (.30, .84), (.66, 1.10)], .085)
        L([(-.66, 1.10), (-.30, .84), (0, .80), (.30, .84), (.66, 1.10)], .058, sh(c, .84))
        if front:
            for sd in (-1, 1):
                L([(sd * .12, .80), (sd * .14, .56)], .012, "#ffffff")
            box([(-.50, .06), (.50, .06), (.36, .30), (-.36, .30)], sh(c, .88), .010)
    elif k == "poncho":
        for v, col in ((.56, c2), (.34, trim), (.10, c2)):
            u = np.linspace(-1.2, 1.2, 25)
            P.line(M0(np.stack([u, v + .035 * np.where(np.arange(25) % 2, 1, -1)], 1)), .020, col, k=b)
        for u in np.linspace(-1, 1, 12):
            L([(u, -.02), (u, -.10)], .009, lo)
    elif k == "sweater":
        band(.40, .60, c2)
        u = np.linspace(-1.2, 1.2, 19)
        P.line(M0(np.stack([u, .50 + .05 * np.where(np.arange(19) % 2, 1, -1)], 1)), .016, trim, k=b)
        band(-.1, .06, sh(c, .82))
        if front:
            L([(-.46, 1.04), (0, .86), (.46, 1.04)], .040, sh(c, .82))
    if d.get("pants_c") and not hang and k not in ("jumpsuit", "firesuit", "overalls", "armor"):
        band(-.2, .085, d["pants_c"])
        if front:
            L([(0, .085), (0, -.06)], .010)
    if d.get("wear"):
        _wear_body(P, d, b, M, F, L, box, band, button, front)
    C = Cloth(P, d, b, view, phi, fig) if fig else None
    if C:
        fig.call("clothes", C)
    # one soft shine on the left, one soft shade on the right: that is all the modelling a body needs
    v = np.linspace(-1.1 if hang else -.06, 1.08, 24)
    side = lambda a0, a1: np.vstack([np.stack([v * 0 + a0, v], 1), np.stack([v * 0 + a1, v], 1)[::-1]])
    for a0, a1 in ((-.74, -.40), (-.68, -.46), (-.63, -.51)):
        F0(side(a0, a1), "#ffffff", a=.10)                        # light stays where it is, the body turns under it
    for a0 in (.52, .66, .80):
        F0(side(a0, 1.5), "#2b1a4a", a=.13)
    if front:
        u = np.linspace(-1.1, 1.1, 24)
        F(np.vstack([np.stack([u, u * 0 + 1.1], 1), np.stack([u, .87 - .06 * (1 - np.minimum(1, u * u))], 1)[::-1]]), "#2b1a4a", a=.20)
    if C:
        fig.call("trim", C)


def _items(d, names):
    for w in d.get("wear", ()):
        n, _, col = w.partition(":")
        if n not in WEAR_BODY and n not in WEAR_HEAD:
            raise SystemExit(f"nothing to wear called {n}; there are: " + " ".join(WEAR_BODY + WEAR_HEAD))
        if n in names:
            yield n, col or None


def _wear_body(P, d, b, M, F, L, box, band, button, front):
    sh, ring = pu.shade, pu.ring
    at = lambda u, v: M([(u, v)])[0]
    for n, col in _items(d, WEAR_BODY):
        if n in ("strap", "sash"):                                # over one shoulder, to the other hip
            col, w = col or ("#7a4a2a" if n == "strap" else "#d8342b"), .050 if n == "strap" else .10
            s = 1 if front else -1
            L([(-s * .62, 1.10), (0, .56), (s * .95, .10)], w + .022)
            L([(-s * .62, 1.10), (0, .56), (s * .95, .10)], w, col)
        elif n == "belt":
            band(.14, .22, col or "#5a3a26")
            if front:
                box([(-.15, .13), (.15, .13), (.15, .23), (-.15, .23)], "#e2b23c")
        elif n in ("toolbelt", "pouches"):
            col = col or "#9a5f34"
            band(.14, .21, col)
            for u in ((-.66, .66) if n == "toolbelt" else (-.78, -.46, .46, .78)):
                box([(u - .15, .03), (u + .15, .03), (u + .15, .20), (u - .15, .20)], sh(col, 1.12), .010)
            if front and n == "toolbelt":
                L([(.60, .20), (.60, .34)], .022, "#c9ccd6")
                L([(.74, .20), (.76, .31)], .026, "#d8342b")
        elif n == "braces":
            for sd in (-1, 1):
                L([(sd * .46, 1.12), (sd * .44, -.06)], .046)
                L([(sd * .46, 1.12), (sd * .44, -.06)], .026, col or "#d8342b")
        elif n == "muffler":
            col = col or "#d8342b"
            L([(-.62, .98), (0, .84), (.62, .98)], .115)
            L([(-.62, .98), (0, .84), (.62, .98)], .085, col)
            if front:
                box([(.18, .86), (.44, .84), (.48, .44), (.22, .42)], col)
                for u, v in (((.26, .78), (.37, .72), (.27, .64), (.38, .58)) if d.get("spots") else ()):      # a spotted silk scarf
                    x, y = at(u, v)
                    P.fill(ring(x, y, .013, .013, 12), d["spots"])
                L([(.22, .50), (.48, .52)], .016, "#fff6e6")
        elif not front:                                           # what hangs round the neck shows its cord at the nape
            cord = {"lanyard": (.020, "#d8342b"), "necklace": (.018, "#f0c64a"), "beads": (.022, "#fffaf0"), "camera": (.020, "#2a2536"), "kerchief": (.075, "#d8342b")}.get(n)
            if cord:
                L([(-.50, 1.08), (0, .97), (.50, 1.08)], cord[0] + .016)
                L([(-.50, 1.08), (0, .97), (.50, 1.08)], cord[0], cord[1] if n == "camera" else col or cord[1])
            continue
        elif n == "bowtie":
            x, y = at(0, .86)
            for sd in (-1, 1):
                P.inked(pu.spl([(x, y), (x + sd * .045, y + .040), (x + sd * .080, y + .034), (x + sd * .080, y - .034), (x + sd * .045, y - .040), (x, y)], 26), col or "#d8342b", .011, 1)
            P.inked(ring(x, y, .019, .022, 16, 3), sh(col or "#d8342b", .8), .009, 1)
        elif n == "tie":
            box([(-.09, .92), (.09, .92), (.06, .80), (.14, .36), (0, .28), (-.14, .36), (-.06, .80)], col or "#b5383a", .009)
        elif n == "flower":
            x, y = at(.46, .72)
            for a in (3.6, 5.2):
                P.inked(pu.rot(ring(x + .05, y, .036, .017, 14), a, (x, y)), "#3fa35a", .008, 1)
            P.inked(ring(x, y, .046, .044, 22), col or "#d8243b", .011, 1)
            P.line(pu.spl([(x - .018, y), (x, y + .018), (x + .020, y), (x, y - .020), (x - .026, y - .008)], 18), .007, sh(col or "#d8243b", .6))
        elif n == "badge":
            x, y = at(-.42, .68)
            a = np.linspace(math.pi / 2, math.pi / 2 + 2 * math.pi, 10, endpoint=False)
            P.inked(np.stack([x + np.cos(a) * np.where(np.arange(10) % 2, .026, .052), y + np.sin(a) * np.where(np.arange(10) % 2, .026, .052)], 1), col or "#e2b23c", .009, 1)
        elif n == "nametag":
            box([(.16, .62), (.74, .62), (.74, .74), (.16, .74)], "#fffdf6", .009)
            L([(.26, .68), (.62, .68)], .013, col or "#d8342b")
        elif n == "lanyard":
            for sd in (-1, 1):
                L([(sd * .40, 1.10), (sd * .06, .52)], .020, col or "#d8342b")
            box([(-.19, .24), (.19, .24), (.19, .50), (-.19, .50)], "#fffdf6", .010)
            P.fill(ring(*at(0, .41), .020, .022, 14), "#9fc4e2", k=b)
            L([(-.10, .30), (.10, .30)], .010, "#8f93b4")
        elif n == "chain":                                        # watch chain
            q = M(pu.spl([(.06, .36), (.26, .22), (.50, .24), (.62, .38)], 13))
            P.line(q, .020)
            for p in q:
                P.fill(ring(p[0], p[1], .0085, .0085, 8), col or "#f0c64a", k=b)
        elif n == "medal":
            for u, c_ in ((.36, col or "#d8342b"), (.58, "#3f6fd8")):
                box([(u - .07, .68), (u + .07, .68), (u + .07, .78), (u - .07, .78)], c_, .008)
                P.inked(ring(*at(u, .62), .022, .022, 16), "#f0c64a", .008, 1)
        elif n in ("necklace", "beads"):
            q = M(pu.spl([(-.46, 1.0), (-.30, .72), (0, .60), (.30, .72), (.46, 1.0)], 15))
            P.line(q, .028)
            for p in q:
                P.fill(ring(p[0], p[1], .012, .012, 10), col or ("#f0c64a" if n == "necklace" else "#fffaf0"), k=b)
            if n == "necklace":
                P.inked(ring(*at(0, .53), .040, .040, 22), col or "#f0c64a", .010, 1)
        elif n == "kerchief":
            box([(-.50, 1.04), (.50, 1.04), (.30, .80), (0, .62), (-.30, .80)], col or "#d8342b", .010)
            for u, v in ((-.18, .88), (.16, .84), (0, .74)):
                P.fill(ring(*at(u, v), .010, .010, 10), "#fff8ea", k=b)
        elif n == "camera":
            for sd in (-1, 1):
                L([(sd * .50, 1.10), (sd * .24, .46)], .020, "#2a2536")
            box([(-.34, .26), (.34, .26), (.34, .48), (-.34, .48)], col or "#3a3448", .010)
            P.inked(ring(*at(0, .37), .036, .036, 20), "#7fb7d8", .012, 1)
        elif n == "pen":
            L([(.50, .56), (.50, .74)], .030)
            L([(.50, .57), (.50, .73)], .016, col or "#3f6fd8")
        elif n == "walkie":
            box([(-.70, .56), (-.42, .56), (-.42, .80), (-.70, .80)], col or "#2f2b3a", .009)
            L([(-.48, .80), (-.46, .98)], .016)
            L([(-.63, .66), (-.50, .66)], .012, "#8f93b4")


def wear_head(P, d, st, view, deg, head):
    """things on the head or face: drawn straight on, then turned with the head"""
    for n, col in _items(d, WEAR_HEAD):
        n0 = len(P.o)
        _wear_one(P, d, st, view, n, col, head, deg)
        if n == "topknot":                                        # sits on the crown, a little behind the middle
            s_ = -math.sin(math.radians(deg)) * .085
            pu._map(P.o[n0:], lambda q: np.asarray(q) + [s_, 0])
        elif n not in ("headset", "headband", "earrings", "pencil", "headlamp"):
            pu._map(P.o[n0:], lambda q: pu.wrap(q, deg, .95))


def _ear(deg, sd, y=0.0):
    """where an ear is after a turn: sideways place in head widths, how far it faces us (-1 to 1); sd = 1 our right ear when the face looks at us"""
    a = math.radians(sd * 90 + deg)
    return math.sin(a), math.cos(a)


def _wear_one(P, d, st, view, n, col, head, deg=0.0):
    sh, ring, spl = pu.shade, pu.ring, pu.spl
    hw, hh = pu.HEAD
    cx = yaw = ey = 0
    for _ in (0,):
        if n == "headset":
            a = np.radians(np.linspace(12, 168, 30))
            sq = math.cos(math.radians(deg))                      # the bow runs from ear to ear: seen from the side it is one line over the crown
            q = np.stack([np.cos(a) * hw * 1.12 * sq, np.sin(a) * hh * 1.16], 1)
            P.line(q, .052)
            P.line(q, .024, col or "#5a5f78")
            for sd in (-1, 1):
                x_, z_ = _ear(deg, sd)
                if z_ > -.30:
                    P.inked(ring(x_ * hw * (1.05 if abs(x_) > .8 else 1), hh * .02, .048 + .040 * max(0, z_), .078, 26, 2.6), col or "#5a5f78", .014, 1)
                    if sd < 0 and z_ > -.1 and view == "front":
                        m_ = pu.wrap([(-.10, -hh * .56)], deg)[0]
                        P.line(spl([(x_ * hw * 1.02, -hh * .12), ((x_ * hw + m_[0]) / 2, -hh * .52), tuple(m_)], 20), .016)
                        P.fill(ring(m_[0], m_[1], .024, .018, 14), INK)
            continue
        if n in ("headband", "headlamp"):
            q = np.vstack([spl([(-hw * 1.03, hh * .38), (0, hh * .56), (hw * 1.03, hh * .38)], 24), spl([(hw * 1.01, hh * .56), (0, hh * .75), (-hw * 1.01, hh * .56)], 24)])
            P.inked(q, col or ("#fffdf6" if n == "headband" else "#4a4f6a"), .016, 1)
            if n == "headlamp" and view == "front":
                P.inked(pu.wrap(ring(0, hh * .62, .062, .058, 26), deg, .95), "#c9ccd6", .014, 1)
                P.fill(pu.wrap(ring(0, hh * .62, .040, .038, 22), deg, .95), "#fff3b0")
            continue
        if n == "topknot":
            k_ = col or d.get("hair_c", "#1f1b28")
            P.inked(np.vstack([spl([(-.050, hh * 1.02), (-.085, hh * 1.26), (-.052, hh * 1.46)], 14), spl([(-.052, hh * 1.46), (0, hh * 1.54), (.056, hh * 1.45)], 12), spl([(.056, hh * 1.45), (.088, hh * 1.25), (.050, hh * 1.02)], 14)]), k_, .024, 1)
            for u in (-.030, .0, .030):
                P.line(spl([(u, hh * 1.16), (u * 1.5, hh * 1.30), (u * .9, hh * 1.46)], 10), .007, sh(k_, 1.35), .003)
            P.inked(np.array([[-.062, hh * 1.06], [.062, hh * 1.06], [.066, hh * 1.17], [-.066, hh * 1.17]]), d.get("tie_c", "#f4efe2"), .012, 1)
            continue
        if n == "earrings":
            for sd in (-1, 1):
                x_, z_ = _ear(deg, sd)
                if z_ > -.2:
                    P.inked(ring(x_ * hw * .985, -hh * .22, .022, .026, 16), col or "#f0c64a", .009, 1)
            continue
        if n == "pencil":                                         # behind the ear on our right
            x_, z_ = _ear(deg, 1)
            if z_ > -.35:
                e = lambda q: [(x_ * hw * .84 + (u - hw * .84) * (x_ if abs(x_) > .3 else .3 * (1 if x_ >= 0 else -1)), v) for u, v in q]
                P.line(e([(hw * .70, hh * .30), (hw * 1.36, hh * .72)]), .050)
                P.line(e([(hw * .72, hh * .31), (hw * 1.22, hh * .63)]), .030, col or "#f0b93a")
                P.line(e([(hw * 1.24, hh * .645), (hw * 1.33, hh * .70)]), .030, "#e98a9a")
            continue
        if view != "front":
            continue
        if n in ("shades", "aviators"):                           # state "goggles": 1 over the eyes, 0 pushed up
            dn = st.get("goggles", 1)
            y = ey + (1 - dn) * hh * (.60 if not d.get("hat") else .92)
            s = cx * (.5 + .5 * dn)
            P.line([(-hw * .96 * (1 if yaw > -.4 else .9), y + .020), (hw * .96, y + .020)], .014, INK)
            if n == "shades":
                for sd in (-1, 1):
                    x = s + sd * .080
                    q = np.vstack([spl([(x - .068, y + .036), (x, y + .042), (x + .068, y + .036)], 12), spl([(x + .066, y - .002), (x + .036, y - .044), (x - .036, y - .044), (x - .066, y - .002)], 18)])
                    P.inked(q, "#211a2b", .010, 1)
                    P.line([(x - .034, y - .018), (x - .006, y + .022)], .004, "#ffffff", .013, a=.8, k=q)
                P.line([(s - .03, y + .026), (s + .03, y + .026)], .018, INK)
            else:
                for sd in (-1, 1):
                    x = s + sd * .076
                    q = np.vstack([spl([(x - .060, y + .038), (x, y + .044), (x + .060, y + .038)], 12), spl([(x + .062, y + .004), (x + sd * .018, y - .058), (x - .062, y + .004)], 20)])
                    P.inked(q, "#e2b23c", .008, 1)
                    P.fill(pu.grow(q, -.010, 0, 0), col or "#6b4a2a", l=[float(x), float(y + .04), float(x), float(y - .05), "#e0a860"])
                    P.line([(x - .030, y - .014), (x - .004, y + .022)], .004, "#ffffff", .012, a=.8, k=q)
                P.line([(s - .02, y + .030), (s + .02, y + .030)], .012, INK)
        elif n == "goggles":                                      # round flying goggles on a strap; state "goggles": 1 over the eyes, 0 pushed up on the forehead
            dn = st.get("goggles", 0)
            y = ey + (1 - dn) * hh * (.62 if not d.get("hat") else .80)
            s, f = cx * (.55 + .45 * dn), .92 + .08 * dn
            rim, glass = d.get("rim_c", "#c9973a"), col or "#a9dcea"
            for sd in (-1, 1):                                    # the strap goes round the cap
                P.line(spl([(s + sd * .13, y), (s + sd * .20, y + .006), (sd * hw * (1.0 if dn > .5 else 1.06), y - .012)], 12), .046, INK)
                P.line(spl([(s + sd * .13, y), (s + sd * .20, y + .006), (sd * hw * (1.0 if dn > .5 else 1.06), y - .012)], 12), .028, "#6a4a34")
            P.line([(s - .03, y + .006), (s + .03, y + .006)], .034, INK)
            for sd in (-1, 1):
                x = s + sd * .078
                P.inked(ring(x, y, .070 * f, .066 * f, 30), rim, .014, 1, l=[float(x - .05), float(y + .05), float(x + .05), float(y - .05), pu.shade(rim, .66)])
                q = ring(x, y, .050 * f, .046 * f, 28)
                if dn > .5:                                       # eyes stay visible behind the glass
                    P.line(np.vstack([q, q[:3]]), .008, INK)
                    P.fill(q, glass, a=.38)
                else:
                    P.inked(q, glass, .008, 1, l=[float(x), float(y + .04), float(x), float(y - .04), "#5f9fb8"])
                P.line([(x - .026, y - .010), (x - .004, y + .020)], .004, "#ffffff", .012, a=.85, k=q)
        elif n == "eyepatch":
            x = cx + .080
            P.line(spl([(-hw * .98, hh * .46), (x, ey + .030), (hw * .98, -hh * .10)], 20), .016)
            P.fill(ring(x, ey, .062, .058, 26, 2.4), INK)
            P.line([(x - .030, ey + .022), (x - .006, ey + .034)], .005, "#8f86a8", .009)
        elif n == "monocle":
            x = cx + .080
            q = ring(x, ey, .066, .066, 34)
            P.line(np.vstack([q, q[:3]]), .024)
            P.line(np.vstack([q, q[:3]]), .012, col or "#e2b23c")
            P.line(spl([(x + .062, ey - .020), (x + .10, ey - .14), (x + .05, ey - .25)], 18), .009, col or "#e2b23c")
        elif n == "grass":
            P.line(spl([(cx + .02, ey - .110), (cx + .12, ey - .120), (cx + .21, ey - .090)], 16), .020)
            P.line(spl([(cx + .02, ey - .110), (cx + .12, ey - .120), (cx + .21, ey - .090)], 16), .010, col or "#e8c25a")
        elif n == "mask":
            q = np.vstack([spl([(cx - .125, ey - .076), (cx, ey - .064), (cx + .125, ey - .076)], 16), spl([(cx + .120, ey - .165), (cx, ey - .205), (cx - .120, ey - .165)], 16)])
            for sd in (-1, 1):
                P.line([(cx + sd * .12, ey - .060), (sd * hw * .98, ey + .02)], .009)
                P.line([(cx + sd * .12, ey - .155), (sd * hw * .90, ey - .13)], .009)
            P.inked(q, col or "#a9e2d6", .013, 1, l=[cx - .1, ey, cx + .12, ey - .2, "#6fb8ac"])
            for v in (.090, .125):
                P.line([(cx - .10, ey - v), (cx + .10, ey - v)], .007, "#5a9c92")
        elif n == "blush":
            for sd in (-1, 1):
                P.fill(ring(cx + sd * .140, ey - .070, .036, .022, 18), col or "#f2a0a6", a=.55, k=head)
