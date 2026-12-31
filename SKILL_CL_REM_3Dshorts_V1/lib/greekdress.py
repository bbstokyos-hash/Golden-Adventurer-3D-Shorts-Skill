"""Ancient Greek dress, helmets and held things, drawn on the skill's people (faces, heads, bodies and the ink line stay their own). compile.py loads it,
so the names below work in every cast.json; ready people: greek_architect, greek_town1..12, greek_guard1..2, siege_king, siege_soldier1..6 and others in cast.py.

In cast.json, on a person :
  "outfit": "plain", "skirt": [hang, flare]     the cloth itself: hang .30 a short work tunic, .50 to the knee, .84 to the ankle
  "detail": ["chiton", "zone:#2f7fb8", "himation:#e9b530", "strap_sandals", "drape"]      name or name:#colour, any order (they are drawn in the order of this file)

  on the body
    chiton      folds, a bloused waist and two shoulder pins on the plain cloth; colour = the fold lines (left out: a darker body colour)
    overfold    the turned-down top of a woman's peplos: a second hem at the hips; colour = its edge stripe
    exomis      a workman's tunic tied on one shoulder: the other shoulder and half the chest are bare; colour = the skin
    zone        a tied cloth belt with two hanging ends; colour = the belt
    border      two stripes along the hem; colour = the stripes
    meander     a broad hem band with a Greek key; colour = the band (the key is drawn in "trim_c")
    linothorax  stiff linen armour: breast, two shoulder flaps tied to the chest, a scale belt, two rows of hanging strips; colour = the linen ("trim_c" = its edges)
    himation    a big mantle over one shoulder, across the body and down to the shins; colour = the mantle ("trim_c" = its edge stripe)
    chlamys     a short riding cloak held by a gold clasp on one shoulder, hanging behind to the knees; colour = the cloak
    shieldback  a round shield slung on the back (seen whole from behind, as a rim on both sides from the front); colour = its field, "shield_sign": "star" | "rose" | "rings"
    strap_sandals  a sole and two straps on each foot; colour = the leather
    drape       soft painted shade on the cloth, so the body has volume (no colour)
  on the head (the head itself and the face are not touched)
    wreath      leaves round the head, meeting over the brow; colour = the leaves (left out: fresh olive leaves; "#e8b93a" = gold)
    fillet      a priest's woollen band round the head with knotted ends hanging beside the ears; colour = the knots
  hats: give the person any hat of the wardrobe ("hat": "army") and one of these, which draws its own hat in its place (hat_c = its colour)
    petasos     a broad felt sun hat with a low round crown; colour = the cord round the crown
    kausia      the Macedonian flat cap, with a king's white band and its ends behind; colour = the band
    helm        a bronze helmet with cheek pieces and a tall horsehair crest from front to back; colour = the crest
    helm_wide   the same with the crest from ear to ear (an officer)
    helm_peak   a bronze helmet with a high forward peak (the king's men) and a short side plume; colour = the plume

Held things (PROPS below; "prop": NAME in a plan):
  mason_sledge   both hands: a mason's sledgehammer, iron head on an ash haft, 1.0 m (same reach as the skill's "sledge")
  mason_sledge1  one hand at the end of the haft, head up; 180 = head down, resting on the ground
  plan_roll      a papyrus roll on two wooden rods, tied with a wine-red cord, points up
  plan_open      the roll opened between its rods, .46 m wide, with the tower drawn on it; stands up from the hand
  spear          a long spear held at its middle, bronze point up, 2.3 m
  shield         a round shield on the arm, .78 m across, seen from its face (field "shield_c", sign "shield_sign" of the person)
"""
import math

import numpy as np

import detail as DT
import holds as HD
import puppet as PU
import wardrobe as WR

INK = PU.INK
sh, mix, ring, spl, grow, rot, curve = PU.shade, PU.mixc, PU.ring, PU.spl, PU.grow, PU.rot, PU.curve
BRONZE, GOLD, LEAF, SKIN = "#dfa53c", "#e8b93a", "#5fa544", "#e2b58b"


# ================================================================ on the body
def _u(n=26):
    return np.linspace(-1.34, 1.34, n)


def _strip(C, v0, v1, col, ink=0.0, **o):
    """a band all the way round between two heights (each a number or a function of u)"""
    u = _u()
    f0 = v0 if callable(v0) else (lambda q: q * 0 + v0)
    f1 = v1 if callable(v1) else (lambda q: q * 0 + v1)
    if ink:
        C.fill(np.vstack([np.stack([u, f0(u) - ink], 1), np.stack([u[::-1], f1(u[::-1]) + ink], 1)]), INK, False)
    C.fill(np.vstack([np.stack([u, f0(u)], 1), np.stack([u[::-1], f1(u[::-1])], 1)]), col, False, **o)


def _hem(C):
    """how far the cloth hangs, in body units (0 without a skirt)"""
    return float(C.hang)


def _luma(c):
    r, g, b = PU._rgb(c)
    return .30 * r + .59 * g + .11 * b


def _white(c):
    """white or nearly white cloth"""
    return min(PU._rgb(c)) > 205


def _whole(C):
    low = -(C.hang * C.LEG) - .1
    return [(-1.9 * C.W, low), (1.9 * C.W, low), (1.9 * C.W, 1.3 * C.H), (-1.9 * C.W, 1.3 * C.H)]


def _shade_c(c):
    """the colour of the shade on cloth of colour c: the cloth's own hue, darker and warmer; pale cool lilac on white cloth (never grey, never green)"""
    return "#9a8fc8" if _white(c) else mix(sh(c, .50), "#7a1c34", .24)


def _chiton(C, col):
    light = _white(C.c)
    lo = col or (mix(C.c, "#8f86c0", .55) if light else sh(C.c, .62))
    hang = _hem(C)
    if light:                                                     # white cloth stays white in the sun
        C.P.fill(_whole(C), "#fffdf4", k=C.b, a=.62)
    if hang:
        n = 7 if hang < .6 else 9
        for i, x in enumerate(np.linspace(-1.08, 1.08, n)):      # folds fall from the belt to the hem, all the way round
            C.line([(x * .92, .17), (x * .98 + .02, -hang * .5), (x * 1.05, -hang * .97)], .011 if i % 2 else .008, lo, .004, turn=False)
        u = _u(40)
        C.P.line(C.M0(np.stack([u, -hang + .012 + .010 * np.abs(np.sin(u * 9))], 1)), .008, lo, k=C.b)
    u = _u(30)
    C.P.line(C.M0(np.stack([u, .315 + .016 * np.sin(u * 7.5)], 1)), .011, lo, k=C.b)      # the cloth bloused over the belt
    if C.front:
        for sd in (-1, 1):
            C.line([(sd * .60, .90), (sd * .46, .62), (sd * .30, .40)], .009, lo, .004)
            C.line([(sd * .92, .82), (sd * .80, .58), (sd * .72, .40)], .008, lo, .003)
            if not DT.has(C.d, "exomis") and not DT.has(C.d, "himation") and not DT.has(C.d, "chlamys") and not DT.has(C.d, "linothorax"):
                C.dot(sd * .80, .90, C.d.get("pin_c", GOLD), .013)                       # the pins that hold it on the shoulders
    else:
        C.line([(0, .92), (.02, .62), (0, .36)], .009, lo, .004)
        for sd in (-1, 1):
            C.line([(sd * .62, .88), (sd * .56, .60), (sd * .50, .40)], .008, lo, .003)


def _overfold(C, col):
    lo, hi = sh(C.c, .62), sh(C.c, 1.16)
    f = lambda u: .02 + .020 * np.abs(np.sin(u * 6.5))
    _strip(C, f, lambda u: u * 0 + .20, hi)
    u = _u(40)
    C.P.line(C.M0(np.stack([u, f(u) + .030], 1)), .016, col or sh(C.c, .50), k=C.b)
    C.P.line(C.M0(np.stack([u, f(u)], 1)), .012, INK, k=C.b)
    for x in np.linspace(-.9, .9, 6):
        C.line([(x, .19), (x * 1.03, .06)], .007, lo, .003, turn=False)


def _exomis(C, col):
    col = col or SKIN
    s = 1 if C.front else -1                                      # the cloth is tied on the person's left shoulder
    edge = [(s * 1.10, .96), (s * .46, .80), (-s * .40, .52), (-s * 1.34, .30)]
    q = np.vstack([spl(edge, 24), [(-s * 1.34, 1.2), (s * .96, 1.2)]])
    C.fill(q, col, False)
    dk = sh(col, .66)
    if C.front:
        C.line([(-s * 1.00, .66), (-s * .66, .56), (-s * .30, .63)], .012, dk, .004, turn=False)      # the chest
        C.line([(-s * .86, .86), (-s * .46, .82), (-s * .10, .87)], .008, dk, .003, turn=False)      # the collar bone
    else:
        C.line([(-s * .40, .90), (-s * .46, .70), (-s * .60, .52)], .009, dk, .003, turn=False)      # the shoulder blade
    C.line(edge, .030, INK, turn=False)
    C.line(edge, .013, sh(C.c, 1.22), turn=False)                 # the rolled edge of the cloth
    x, y = C.at(s * .88, .90, False)                              # the knot on the shoulder
    C.P.fill(ring(x, y, .034, .030, 16), INK, k=C.b)
    C.P.fill(ring(x, y, .024, .020, 16), sh(C.c, 1.25), k=C.b)


def _zone(C, col):
    col = col or "#7a4a2a"
    _strip(C, .215, .285, col, .016)
    C.line([(-1.3, .262), (0, .256), (1.3, .262)], .006, sh(col, 1.5), turn=False, a=.8)
    if C.front:
        for a, e in (((.30, .22), (.40, -.02)), ((.24, .22), (.20, -.06))):
            C.line([a, ((a[0] + e[0]) / 2 + .03, (a[1] + e[1]) / 2), e], .034, INK, .028)
            C.line([a, ((a[0] + e[0]) / 2 + .03, (a[1] + e[1]) / 2), e], .017, col, .013)
        x, y = C.at(.27, .25)
        C.P.fill(ring(x, y, .030, .027, 16), INK, k=C.b)
        C.P.fill(ring(x, y, .020, .017, 16), sh(col, 1.25), k=C.b)


def _border(C, col):
    col, hang = col or "#2f7fb8", _hem(C)
    if hang:
        _strip(C, -hang + .045, -hang + .085, col)
        _strip(C, -hang + .105, -hang + .120, col)


def _meander(C, col):
    col, hang = col or "#2f5fa8", _hem(C)
    if not hang:
        return
    key = C.d.get("trim_c", GOLD)
    v0, v1 = -hang + .035, -hang + .135
    _strip(C, v0, v1, col, .010)
    n = 11                                                        # a square key that runs round the hem
    us = np.linspace(-1.2, 1.2, n + 1)
    q = []
    for i, (a, b) in enumerate(zip(us[:-1], us[1:])):
        m = (a + b) / 2
        lo_, hi_ = v0 + .022, v1 - .022
        q += [(a, lo_), (a, hi_), (m, hi_), (m, lo_ + .022), (m, lo_), (b, lo_)] if i % 2 == 0 else [(a, lo_), (m, lo_), (m, hi_), (b, hi_), (b, lo_)]
    q = np.array(q)
    for a, b in zip(q[:-1], q[1:]):
        C.P.line(C.M0(np.linspace(a, b, 4)), .0075, key, k=C.b)


def _linothorax(C, col):
    col = col or "#f1e8d2"
    trim, hang = C.d.get("trim_c", "#2f7fb8"), _hem(C)
    lo = sh(col, .72)
    P, b = C.P, C.b
    _strip(C, .13, 1.2, col)
    # two rows of stiff hanging strips over the tunic
    low = max(.16, hang * .70) if hang else .0
    if hang:
        for row, (v0, v1, off) in enumerate(((.02, -low, .5), (.14, -low * .62, 0))):
            n = 9
            us = np.linspace(-1.38, 1.38, n + 1) + (off * 2.76 / n)
            for a, e in zip(us[:-1], us[1:]):
                g = (e - a) * .10
                q = [(a + g, v0), (e - g, v0), (e - g, v1 + .035), ((a + e) / 2, v1), (a + g, v1 + .035)]
                m = C.M0(np.vstack([np.linspace(p_, q_, 5)[:-1] for p_, q_ in zip(q, q[1:] + q[:1])]))
                P.fill(grow(m, .008, 0, 0), INK, k=b)
                P.fill(m, col if row else sh(col, .86), k=b)
                P.line(C.M0([((a + e) / 2, v1 + .050), ((a + e) / 2, v1 + .085)]), .010, trim, k=b)
    # the belt of bronze scales
    _strip(C, .13, .36, BRONZE, .012)
    for r_, v in enumerate((.19, .25, .31)):
        for x in np.arange(-1.26 + .09 * (r_ % 2), 1.3, .18):
            P.line(C.M0(curve((x - .08, v + .028), (x, v - .034), (x + .08, v + .028), 7)), .0065, sh(BRONZE, .58), k=b)
    C.line([(-1.3, .345), (0, .335), (1.3, .345)], .006, sh(BRONZE, 1.6), turn=False, a=.8)
    _strip(C, .36, .40, trim, .010)
    if C.front:
        for sd in (-1, 1):                                        # the shoulder flaps come over from the back and are tied down on the chest
            q = [(sd * .34, 1.16), (sd * .96, 1.16), (sd * .84, .66), (sd * .62, .56), (sd * .40, .66)]
            m = C.piece(q, sh(col, 1.10), .012, turn=False, n=7)
            P.line(C.M0([(sd * .44, .70), (sd * .62, .615), (sd * .80, .70)]), .011, trim, k=b)
            P.line(C.M0([(sd * .62, .60), (sd * .22, .52), (0, .47)]), .007, INK, k=b)
        x, y = C.at(0, .47, False)
        P.fill(ring(x, y, .026, .026, 14), INK, k=b)
        P.fill(ring(x, y, .017, .017, 14), GOLD, k=b)
        C.line([(-.30, .92), (0, .86), (.30, .92)], .010, lo, turn=False)
    else:
        q = [(-.96, 1.16), (.96, 1.16), (.84, .70), (.40, .60), (-.40, .60), (-.84, .70)]
        C.piece(q, sh(col, 1.10), .012, turn=False, n=7)
        P.line(C.M0([(-.80, .74), (-.40, .645), (.40, .645), (.80, .74)]), .011, trim, k=b)
        C.line([(0, .58), (0, .42)], .008, lo, turn=False)


def _mantle_edge(C, col, pts, w=.036):
    C.line(pts, w + .020, INK, turn=False)
    C.line(pts, w, sh(col, 1.16), turn=False)
    q = np.asarray(spl(pts, 18))
    C.P.line(C.M0(q + [0, -.022]), .006, sh(col, .62), k=C.b, a=.8)


def _himation(C, col):
    col = col or "#e9b530"
    trim, hang = C.d.get("trim_c", sh(col, .55)), _hem(C)
    lo, hi = sh(col, .68), sh(col, 1.14)
    s = 1 if C.front else -1                                      # it lies on the person's left shoulder
    hm = max(.0, hang - .13)
    P, b = C.P, C.b
    edge = [(s * .98, 1.04), (s * .46, .92), (-s * .36, .66), (-s * 1.36, .46)]
    q = np.vstack([spl(edge, 26), [(-s * 1.36, -hm), (s * 1.36, -hm), (s * 1.36, 1.2), (s * .98, 1.2)]])
    if hm > .05:                                                  # a dark line under the mantle, where the chiton comes out
        u = _u(30)
        P.line(C.M0(np.stack([u, u * 0 - hm - .006], 1)), .022, INK, k=b)
    C.fill(q, col, False)
    if hm > .05:
        _strip(C, -hm + .030, -hm + .068, trim)
    # folds swing from the covered shoulder across the body and down
    for i, (e0, e1, m) in enumerate((((s * .70, .86), (-s * 1.20, .28), (-s * .20, .46)), ((s * .82, .74), (-s * 1.10, -hm * .30 + .02), (-s * .10, .22)),
                                     ((s * .92, .60), (-s * .80, -hm * .62), (s * .10, -.02 - hm * .2)), ((s * 1.0, .44), (-s * .30, -hm * .86), (s * .40, -hm * .40)),
                                     ((s * 1.06, .22), (s * .30, -hm * .92), (s * .72, -hm * .50)))):
        if hm < .05 and e1[1] < .02:
            continue
        C.line([e0, m, e1], .013 if i % 2 == 0 else .010, lo, .004, turn=False)
    C.line([(s * .50, .78), (-s * .20, .56), (-s * .90, .40)], .008, hi, .003, turn=False, a=.8)
    _mantle_edge(C, col, edge)
    # the end thrown over the shoulder hangs down in a zigzag
    zig = [(s * .46, 1.02), (s * 1.34, 1.02), (s * 1.34, .0), (s * 1.02, -.16), (s * .86, -.02), (s * .70, -.18), (s * .54, -.04), (s * .46, .10)]
    C.piece(zig, sh(col, 1.10), .013, turn=False, n=6)
    for x in (.66, .88):
        C.line([(s * x, .92), (s * (x + .02), .50), (s * x, .04)], .009, lo, .003, turn=False)
    C.line([(s * .49, .12), (s * .54, .01), (s * .70, -.13), (s * .86, .03), (s * 1.02, -.11), (s * 1.30, .04)], .011, trim, turn=False)


def _chlamys_under(P, G, col):
    """the cloak hangs behind the body: from the front its two sides show beside the body"""
    if G.bview == "back":
        return
    col = col or "#6a2c91"
    W, H, leg = G.bW, G.bH, G.leg
    low = -leg * .50
    n = 13
    hem = [(x, low - .012 * abs(math.sin(x * 21)) - .02 * (1 - (x / (W * 1.74)) ** 2)) for x in np.linspace(-W * 1.74, W * 1.74, n)]
    q = np.vstack([spl([(-W * .70, H * .98), (-W * 1.34, H * .62), (-W * 1.66, H * .0), (-W * 1.74, low)], 16), hem, spl([(W * 1.74, low), (W * 1.66, H * .0), (W * 1.34, H * .62), (W * .70, H * .98)], 16)])
    m = G.toB(q)
    m[:, 1] = np.maximum(m[:, 1], .014)                           # it lies on the ground when the wearer sits or kneels
    P.inked(m, sh(col, .74), PU.OUT * .95, G.seed, l=[float(m[:, 0].min()), float(m[:, 1].max()), float(m[:, 0].max()), float(m[:, 1].min()), sh(col, .50)])
    for sd in (-1, 1):
        P.line(G.toB(spl([(sd * W * 1.16, H * .66), (sd * W * 1.44, H * .0), (sd * W * 1.52, low + .03)], 12)), .010, sh(col, .46), .004, k=m)
    P.line(G.toB(spl([(x, y + .034) for x, y in hem], 30)), .013, GOLD, k=m)


def _chlamys(C, col):
    col = col or "#6a2c91"
    lo, hi = sh(col, .62), sh(col, 1.22)
    hang = _hem(C)
    hm = min(max(hang - .06, .0), .44) if hang else 0.0
    P, b = C.P, C.b
    if C.front:
        s = -1                                                    # the clasp sits on the person's right shoulder; the cloak covers the left side
        edge = [(s * 1.36, .86), (s * .66, .86), (s * .06, .66), (-s * .46, .26), (-s * .62, -hm)]
        q = np.vstack([spl(edge, 26), [(-s * 1.36, -hm), (-s * 1.36, 1.2), (s * 1.36, 1.2)]])
        C.fill(q, col, False)
        for e0, m, e1 in (((-s * .30, .82), (-s * .50, .40), (-s * .74, -hm * .9)), ((-s * .66, .86), (-s * .90, .40), (-s * 1.04, -hm * .8)), ((s * .20, .82), (-s * .10, .62), (-s * .34, .34))):
            C.line([e0, m, e1], .012, lo, .004, turn=False)
        C.line([(-s * .96, .80), (-s * 1.12, .40), (-s * 1.20, .02)], .009, hi, .003, turn=False, a=.8)
        C.line(edge, .050, INK, turn=False)
        C.line(edge, .028, GOLD, turn=False)
        x, y = C.at(s * .66, .87, False)                          # the round gold clasp
        P.fill(ring(x, y, .056, .054, 22), INK, k=b)
        P.fill(ring(x, y, .043, .041, 22), GOLD, k=b)
        P.fill(ring(x, y, .022, .021, 16), sh(GOLD, .62), k=b)
        P.fill(ring(x - .014, y + .016, .011, .009, 10), "#fff6cf", k=b)
    else:                                                         # from behind the cloak covers the whole back
        f = lambda u: -hm - .014 * np.abs(np.sin(u * 6.0))
        _strip(C, f, 1.2, col, .016)
        _strip(C, lambda u: f(u) + .030, lambda u: f(u) + .068, GOLD)
        for i, x in enumerate(np.linspace(-1.0, 1.0, 6)):
            C.line([(x * .62, .96), (x * .90, .40), (x * 1.06, -hm + .08)], .012 if i % 2 else .009, lo, .004, turn=False)
        C.line([(-.92, .84), (-1.06, .40), (-1.12, .0)], .009, hi, .003, turn=False, a=.8)


def _sign(P, x, y, r, kind, col, k=None):
    """the painted sign of a shield, r = its radius"""
    if kind == "star":                                            # a sun with sixteen rays
        for i in range(16):
            a = i * math.pi / 8
            r1 = r * (.92 if i % 2 == 0 else .62)
            w = r * .085
            q = [(x + math.cos(a) * r1, y + math.sin(a) * r1), (x + math.cos(a + 1.57) * w, y + math.sin(a + 1.57) * w), (x - math.cos(a + 1.57) * w, y - math.sin(a + 1.57) * w)]
            P.fill(q, col, k=k)
        P.fill(ring(x, y, r * .30, r * .30, 18), INK, k=k)
        P.fill(ring(x, y, r * .23, r * .23, 18), col, k=k)
    elif kind == "rose":                                          # a rose: five round petals
        for i in range(5):
            a = math.pi / 2 + i * 2 * math.pi / 5
            c0 = (x + math.cos(a) * r * .46, y + math.sin(a) * r * .46)
            P.fill(ring(*c0, r * .40, r * .40, 18), INK, k=k)
        for i in range(5):
            a = math.pi / 2 + i * 2 * math.pi / 5
            c0 = (x + math.cos(a) * r * .46, y + math.sin(a) * r * .46)
            P.fill(ring(*c0, r * .33, r * .33, 18), col, k=k)
        P.fill(ring(x, y, r * .20, r * .20, 14), INK, k=k)
        P.fill(ring(x, y, r * .13, r * .13, 14), "#fff6cf", k=k)
    else:                                                         # plain rings
        for rr, c_ in ((.74, INK), (.66, col), (.40, INK), (.32, col)):
            P.fill(ring(x, y, r * rr, r * rr, 24), c_, k=k)


def _disc(P, x, y, r, field, kind, sign_c, sq=1.0, face=True, seed=1):
    """a round shield: bronze rim, painted field, its sign; face False = its hollow back with the arm band"""
    q = ring(x, y, r * sq, r, 44)
    P.fill(grow(q, PU.OUT * .95, seed), INK)
    P.fill(q, BRONZE, l=[float(x - r * .6), float(y + r * .8), float(x + r * .7), float(y - r * .8), sh(BRONZE, .58)])
    P.line(ring(x, y, r * sq * .93, r * .93, 40)[22:31], .010, "#fff1c4", .004, a=.9)
    f = ring(x, y, r * sq * .80, r * .80, 40)
    P.fill(grow(f, .010, 0, 0), sh(BRONZE, .46))
    if face:
        P.fill(f, field, l=[float(x - r * .5), float(y + r * .7), float(x + r * .6), float(y - r * .8), sh(field, .62)])
        n0 = len(P.o)
        _sign(P, x, y, r * .66, kind, sign_c, k=f)
        if sq != 1.0:
            PU._map(P.o[n0:], lambda p: np.stack([x + (np.asarray(p)[:, 0] - x) * sq, np.asarray(p)[:, 1]], 1))
        P.line(ring(x, y, r * sq * .70, r * .70, 40)[21:30], .016, "#ffffff", .006, a=.45)
    else:
        P.fill(f, sh(BRONZE, .50), l=[float(x), float(y + r * .7), float(x), float(y - r * .8), sh(BRONZE, .30)])
        P.line([(x - r * .16 * sq, y + r * .72), (x - r * .16 * sq, y - r * .72)], .030, INK)
        P.line([(x - r * .16 * sq, y + r * .70), (x - r * .16 * sq, y - r * .70)], .016, "#8a5a34")


def _shield_d(d):
    return d.get("shield_c", "#8c1f3f"), d.get("shield_sign", "star"), d.get("sign_c", GOLD)


def _shieldback_under(P, G, col):
    """from the front only the rim shows on both sides of the body"""
    if G.bview == "back":
        return
    field, kind, sc = _shield_d(G.d)
    c0 = G.toB([(0, G.bH * .50)])[0]
    _disc(P, float(c0[0]), float(c0[1]), .37, col or field, kind, sc, face=False, seed=G.seed)


def _shieldback(C, col):
    """`body` place: from behind the whole shield hangs on the back"""
    P = C.P
    if C.front:
        return
    field, kind, sc = _shield_d(C.d)
    _disc(P, 0.0, C.H * .50, .37, col or field, kind, sc, face=True, seed=int(C.d.get("seed", 1)))


def _drape(C, col):
    """soft shading: darker towards both edges and the hem, a little warm light on the chest (the cloth keeps its own colour)"""
    W, H, LEG = C.W, C.H, C.LEG
    cols = [c_ for n_, c_ in DT.items(C.d) if n_ in ("himation", "chlamys") and c_] or [C.c]
    dk = _shade_c(cols[0])
    k = .7 if _white(cols[0]) else 1.0
    big = _whole(C)
    bw = W * (1.0 + C.flare * .5)
    sx = C.G.sx if C.G is not None else -1
    for sd in (-1, 1):
        C.P.fill(big, dk, k=C.b, fl=[sd * .42 * bw, 0., sd * 1.06 * bw, 0., 0., (.30 if sd != sx else .12) * k])
    if C.hang:
        C.P.fill(big, dk, k=C.b, fl=[0., .05 * H, 0., -(C.hang * LEG), 0., .10 * k])
    C.P.fill(big, "#fff6dc", k=C.b, fl=[sx * .16 * bw, .98 * H, sx * .02 * bw, .46 * H, .20, 0.])


def _sandals(P, G, i, ank, toe, col):
    col = col or "#b5793f"
    sg = 1 if toe >= 0 else -1
    a = np.asarray(ank, float)
    sole = [a + [-sg * .034, -.020], a + [sg * .060, -.022], a + [sg * .128, -.020]]
    P.line(sole, .024, INK)
    P.line(sole, .012, col)
    for dy in (.040, .092):                                       # two straps round the ankle
        P.line([a + [-.030, dy], a + [.030, dy + .004]], .026, INK)
        P.line([a + [-.026, dy], a + [.026, dy + .004]], .013, col)


DT.add("chiton", "Greek tunic: folds to the hem, a bloused waist, two shoulder pins; colour = the fold lines (left out: a darker body colour)", clothes=_chiton)
DT.add("overfold", "the turned-down top of a woman's peplos: a second hem at the hips; colour = its edge stripe", clothes=_overfold)
DT.add("exomis", "a workman's tunic tied on one shoulder, the other shoulder and half the chest bare; colour = the skin", clothes=_exomis)
DT.add("linothorax", "linen armour: breast, two shoulder flaps, a scale belt, two rows of hanging strips; colour = the linen, trim_c = its edges", clothes=_linothorax)
DT.add("zone", "a tied cloth belt with two hanging ends; colour = the belt", clothes=_zone)
DT.add("border", "two stripes along the hem; colour = the stripes", clothes=_border)
DT.add("meander", "a broad hem band with a Greek key; colour = the band, trim_c = the key", clothes=_meander)
DT.add("himation", "a big mantle over one shoulder, across the body and down to the shins; colour = the mantle, trim_c = its stripe", clothes=_himation)
DT.add("chlamys", "a short cloak held by a gold clasp on one shoulder, hanging behind to the knees; colour = the cloak", under=_chlamys_under, clothes=_chlamys)
DT.add("drape", "soft painted shade on the cloth, so the body has volume (no colour)", clothes=_drape)
DT.add("shieldback", "a round shield slung on the back; colour = its field (left out: shield_c), shield_sign star, rose or rings", under=_shieldback_under, body=_shieldback)
DT.add("strap_sandals", "a sole and two straps on each foot; colour = the leather", foot=_sandals)


# ================================================================ on the head
def _wreath(P, G, col):
    col = col or LEAF
    lo, hi = sh(col, .62), sh(col, 1.35)
    D = (G.deg + 180) % 360 - 180
    hw, hh = PU.HEAD
    y_at = lambda lon: .60 - .30 * (1 - math.cos(math.radians(lon))) / 2          # over the brow in front, lower at the back
    band = []
    for lon in np.arange(-180, 180, 6.0):
        w = (lon + D + 180) % 360 - 180
        if abs(w) < 90:
            band.append((w, y_at(lon)))
    band.sort()
    if len(band) > 3:
        v, yy = np.array(band).T
        q = PU.globe(v, yy, 0, 1.03)[0]
        P.line(q, .030, INK)
        P.line(q, .014, sh(col, .50))
    for i, lon in enumerate(np.arange(-172, 180, 15.0)):
        w = (lon + D + 180) % 360 - 180
        if abs(w) > 86:
            continue
        f = max(.42, math.cos(math.radians(w)))
        for up in (1, -1):                                        # two rows of leaves, all pointing to the brow
            c0 = PU.globe([w], [y_at(lon) + up * .075], 0, 1.05)[0][0]
            lf = rot(ring(0, 0, .058 * f, .026, 14, 1.6), (1.15 if lon > 0 else -1.15) + up * (-.45 if lon > 0 else .45)) + c0
            P.fill(grow(lf, .0095, 0, 0), INK)
            P.fill(lf, col if (i + (up > 0)) % 2 else hi)
            P.line([lf[0] * .75 + lf[7] * .25, lf[7] * .75 + lf[0] * .25], .004, lo)
    if abs(D) < 60:                                               # a small knot of berries over the brow
        c0 = PU.globe([D], [y_at(0) + .01], 0, 1.05)[0][0]
        for dx, dy in ((-.018, .0), (.018, .004), (0, .026)):
            P.fill(ring(c0[0] + dx, c0[1] + dy, .017, .017, 10), INK)
            P.fill(ring(c0[0] + dx, c0[1] + dy, .010, .010, 10), "#fff1c4" if col != LEAF else "#3d2a4a")


def _fillet(P, G, col):
    col = col or "#c23a2e"
    wool = "#fffaf0"
    D = (G.deg + 180) % 360 - 180
    hw, hh = PU.HEAD
    band = [(w, .52) for w in np.linspace(-90, 90, 31)]
    v, yy = np.array(band).T
    for k_, w_, c_ in ((1.035, .078, INK), (1.035, .054, wool)):
        P.line(PU.globe(v, yy + .04 * np.cos(np.radians(v)), 0, k_)[0], w_, c_)
    for lon in np.arange(-165, 180, 30.0):                        # knots of red wool along the band
        w = (lon + D + 180) % 360 - 180
        if abs(w) < 80:
            c0 = PU.globe([w], [.52 + .04 * math.cos(math.radians(w))], 0, 1.035)[0][0]
            f = max(.4, math.cos(math.radians(w)))
            P.fill(ring(c0[0], c0[1], .016 * f, .028, 10), col)
    for sd in (-1, 1):                                            # the two ends hang down beside the ears, with knots and a tassel
        w = (sd * 100 + D + 180) % 360 - 180
        if abs(w) > 100:
            continue
        x0 = hw * 1.04 * math.sin(math.radians(max(-90, min(90, w))))
        t = G.st.get("t", 0)
        sw = .010 * math.sin(t * 2.3 + sd + G.seed)
        q = [(x0, hh * .44), (x0 + sd * .012, -hh * .30), (x0 + sd * .004 + sw, -hh * 1.06)]
        P.line(spl(q, 14), .048, INK, .044)
        P.line(spl(q, 14), .026, wool, .022)
        m = np.asarray(spl(q, 14))
        for j in (3, 7, 11):
            P.fill(ring(m[j, 0], m[j, 1], .020, .014, 10), col)
        e = m[-1]
        tz = [(e[0] - .030, e[1] - .075), (e[0] - .010, e[1] - .060), (e[0], e[1] - .085), (e[0] + .012, e[1] - .060), (e[0] + .030, e[1] - .075), (e[0] + .020, e[1] + .006), (e[0] - .020, e[1] + .006)]
        P.fill(grow(tz, .010, 0, 0), INK)
        P.fill(tz, col)


DT.add("wreath", "leaves round the head, meeting over the brow; colour = the leaves (left out: olive leaves, #e8b93a: gold)", hair=_wreath)
DT.add("fillet", "a priest's woollen band round the head, its knotted ends hanging beside the ears; colour = the knots", hair=_fillet)


# ---------------------------------------------------------------- hats that take the place of a wardrobe hat
class _Hat:
    """draws a hat in head units like the wardrobe does (x, y -1..1 is the head; y .55 the brow, 1 the top of the skull)"""

    def __init__(s, P, G, first):
        del P.o[first:]
        s.P, s.G = P, G
        s.deg = (G.deg + 180) % 360 - 180
        s.back = G.view == "back"
        s.sn, s.cs = math.sin(math.radians(s.deg)), math.cos(math.radians(s.deg))
        s.tl = math.radians(G.d.get("hat_tilt", -5)) * s.cs
        s.S, s.o = np.array(PU.HEAD), (0, PU.HEAD[1] * .7)
        s.seed, s.head = int(G.seed), G.head

    def R(s, q):
        return rot(np.asarray(q, float) * s.S, s.tl, s.o)

    def piece(s, *runs, col, w=PU.OUT, shadow=False, g=((-.7, 1.4), (1.0, .4)), gcol=None):
        q = s.R(np.vstack([spl(r, 60 if len(r) > 5 else 24) for r in runs]))
        if shadow and s.head is not None and not s.back:
            s.P.fill(q + [.008, -.034], "#6f62a6", a=.28, k=s.head)
        a, b = s.R([g[0]])[0], s.R([g[1]])[0]
        s.P.inked(q, col, w, s.seed, l=[float(a[0]), float(a[1]), float(b[0]), float(b[1]), gcol or sh(col, .66)])
        return q

    def line(s, pts, w, col=INK, w1=None, **k):
        s.P.line(s.R(spl(pts, 26) if len(pts) > 2 else np.linspace(pts[0], pts[1], 8)), w, col, w1, **k)

    def shine(s, q, pts, w=.022, a=.75):
        s.line(pts, .004, "#ffffff", w, k=q, a=a)

    def lon(s, l):
        """where a point l degrees from the nose is now: x in head units (1.05 = the hat's edge), and whether it faces us"""
        v = math.radians(l + s.deg)
        return 1.05 * math.sin(v), math.cos(v)

    def done(s):
        s.G.hat_end = len(s.P.o)


def _petasos(P, G, first, col):
    h = _Hat(P, G, first)
    c = G.d.get("hat_c", "#d9c39a")
    cord = col or "#8c1f3f"
    lo = sh(c, .64)
    # the brim: broad, soft, hanging a little at both ends
    X = 1.92
    f = h.piece([(-X * .97, .50), (-X * 1.02, .43), (-X * .96, .36)], [(-X * .96, .36), (-X * .5, .47), (0, .50), (X * .5, .46), (X * .96, .33)], [(X * .96, .33), (X * 1.02, .40), (X * .97, .47)],
                [(X * .97, .47), (X * .5, .72), (0, .80), (-X * .5, .74), (-X * .97, .50)], col=c, g=((-X, .7), (X, .4)), shadow=True)
    h.line([(-X * .86, .46), (-X * .4, .56), (0, .59), (X * .4, .55), (X * .86, .43)], .008, lo, k=f)
    q = h.piece([(-.66, .70), (-.70, 1.02), (-.46, 1.27), (0, 1.36), (.46, 1.26), (.70, 1.00), (.66, .68)], [(.66, .68), (0, .80), (-.66, .70)], col=c)
    h.P.fill(h.R(np.vstack([spl([(-.70, .70), (0, .82), (.70, .68)], 20), spl([(.71, .84), (0, .98), (-.71, .86)], 20)])), cord, k=q)
    h.shine(q, [(-.54, .96), (-.42, 1.13), (-.20, 1.25)])
    h.P.inked(h.R(ring(0, 1.37, .085, .060, 16)), sh(c, .86), .010, h.seed)
    h.done()


def _kausia(P, G, first, col):
    h = _Hat(P, G, first)
    c = G.d.get("hat_c", "#6a2c91")
    band = col or "#fffaf0"
    lo = sh(c, .62)
    if h.back:                                                    # the two ends of the king's band hang behind
        for sd, L in ((-1, -.62), (1, -.44)):
            q = [(sd * .10, .44), (sd * .22, -.10), (sd * .30, L)]
            h.line(q, .058, INK, .050)
            h.line(q, .036, band, .030)
    # a flat round cap, much wider than the head, like a mushroom
    q = h.piece([(-1.00, .50), (-1.38, .64), (-1.50, .86), (-1.22, 1.12), (-.60, 1.27), (0, 1.31), (.60, 1.26), (1.22, 1.09), (1.50, .82), (1.38, .60), (1.00, .48)],
                [(1.00, .48), (.5, .60), (0, .64), (-.5, .62), (-1.00, .50)], col=c, g=((-.9, 1.3), (1.1, .5)), shadow=True)
    h.line([(-1.36, .76), (-.7, .92), (0, .96), (.7, .90), (1.36, .72)], .010, lo, .006, k=q)
    h.shine(q, [(-1.20, .96), (-.86, 1.12), (-.40, 1.21)], .026)
    b = h.R(np.vstack([spl([(-1.02, .46), (-.5, .58), (0, .62), (.5, .58), (1.02, .44)], 30), spl([(1.03, .60), (.5, .74), (0, .78), (-.5, .74), (-1.03, .62)], 30)]))
    P.fill(grow(b, .012, 0, 0), INK)
    P.fill(b, band)
    h.done()


def _helm(P, G, first, col, kind="long"):
    h = _Hat(P, G, first)
    d = G.d
    c = d.get("hat_c", BRONZE)
    crest = col or d.get("plume_c", "#fffaf0")
    stripe = d.get("plume_c2", sh(crest, .55))
    lo, hi = sh(c, .60), sh(c, 1.5)
    sn, cs = h.sn, h.cs

    def hairs(q, x0, y0, n=9, spread=1.0):
        for t in np.linspace(-1, 1, n):
            h.line([(x0 + t * .10 * spread, y0), (x0 + t * spread * .9, y0 + .62 - .22 * t * t)], .008, sh(crest, .62), .003, k=q)

    def tail():
        q = h.piece([(-.20, 1.42), (-.30, .70), (-.24, .0), (-.10, -.36), (0, -.44), (.10, -.36), (.24, .0), (.30, .70), (.20, 1.42)], [(.20, 1.42), (-.20, 1.42)], col=crest, w=PU.OUT * .8, g=((-.3, 1.2), (.4, -.2)))
        for x in (-.12, 0, .12):
            h.line([(x, 1.30), (x * 1.3, .40), (x * .8, -.30)], .008, sh(crest, .62), .003, k=q)
        h.P.fill(h.R(np.vstack([spl([(-.30, .72), (0, .66), (.30, .72)], 10), spl([(.28, .50), (0, .44), (-.28, .50)], 10)])), stripe, k=q)

    if kind == "long":                                            # the crest runs from the brow to the neck: seen end-on it is a tall fan
        x0 = -sn * .30
        w = .36 + .60 * abs(sn)
        q = h.piece([(x0 - w * .62, 1.30), (x0 - w * 1.00, 1.80), (x0 - w * .86, 2.36), (x0, 2.66), (x0 + w * .86, 2.36), (x0 + w * 1.00, 1.80), (x0 + w * .62, 1.30)], [(x0 + w * .62, 1.30), (x0 - w * .62, 1.30)],
                    col=crest, g=((-.4, 2.2), (.6, 1.4)))
        for t in np.linspace(-1, 1, 7):
            h.line([(x0 + t * w * .44, 1.40), (x0 + t * w * .84, 2.56 - .34 * t * t)], .008, sh(crest, .62), .003, k=q)
        h.P.fill(h.R(np.vstack([spl([(x0 - w * 1.2, 1.94), (x0, 2.06), (x0 + w * 1.2, 1.94)], 12), spl([(x0 + w * 1.2, 1.70), (x0, 1.80), (x0 - w * 1.2, 1.70)], 12)])), stripe, k=q)
    elif kind == "wide":                                          # from ear to ear: a broad fan
        k_ = max(.42, abs(cs))
        q = h.piece([(-1.20 * k_, 1.04), (-1.50 * k_, 1.60), (-1.00 * k_, 2.16), (0, 2.38), (1.00 * k_, 2.16), (1.50 * k_, 1.60), (1.20 * k_, 1.04)], [(1.20 * k_, 1.04), (0, 1.30), (-1.20 * k_, 1.04)],
                    col=crest, g=((-.9, 2.2), (1.1, 1.2)))
        for t in np.linspace(-1, 1, 13):
            h.line([(t * .9 * k_, 1.26 - .16 * t * t), (t * 1.36 * k_, 2.26 - .66 * t * t)], .008, sh(crest, .62), .003, k=q)
        a_ = np.radians(np.linspace(18, 162, 24))
        h.P.fill(h.R(np.vstack([np.stack([np.cos(a_) * 1.34 * k_, 1.02 + np.sin(a_) * .98], 1), np.stack([np.cos(a_[::-1]) * 1.16 * k_, 1.02 + np.sin(a_[::-1]) * .80], 1)])), stripe, k=q)
    if kind == "peak":                                            # a tall crown that leans forward, a knob at its tip
        x0 = sn * .34
        top = [(-1.03, .50), (-1.07, .98), (-.82, 1.32), (-.50 + x0 * .5, 1.62), (-.42 + x0, 1.96), (x0, 2.14), (.42 + x0, 1.94), (.50 + x0 * .5, 1.60), (.82, 1.30), (1.07, .96), (1.03, .48)]
    else:
        top = [(-1.03, .50), (-1.07, .98), (-.72, 1.33), (0, 1.46), (.72, 1.31), (1.07, .96), (1.03, .48)]
    if h.back:                                                    # from behind: the bowl runs down into a neck guard
        q = h.piece(top, [(1.03, .48), (1.06, -.16), (1.14, -.50)], [(1.14, -.50), (.6, -.62), (0, -.66), (-.6, -.62), (-1.14, -.50)], [(-1.14, -.50), (-1.06, -.16), (-1.03, .50)], col=c)
        h.line([(-1.10, -.22), (0, -.36), (1.10, -.22)], .012, lo, k=q)
        h.line([(-1.04, .44), (0, .30), (1.04, .44)], .010, lo, k=q)
    else:
        low = []
        for l, y in ((90, .48), (56, .61), (20, .63), (0, .47), (-20, .63), (-56, .61), (-90, .50)):      # the brow edge with its small point over the nose, turning with the head
            v = max(-90.0, min(90.0, l + h.deg))
            low.append((1.03 * math.sin(math.radians(v)), y))
        low[0], low[-1] = (1.03, .48), (-1.03, .50)
        q = h.piece(top, low, col=c)
        h.line([(x, y + .085) for x, y in low], .009, lo, k=q)
    if kind == "peak":
        x0 = sn * .34 if not h.back else -sn * .34
        h.line([(-.44 + x0 * .6, 1.66), (x0 * .8, 1.56), (.44 + x0 * .6, 1.64)], .011, lo, k=q)
        h.shine(q, [(-.86, .98), (-.70, 1.22), (-.44, 1.46)])
        h.shine(q, [(-.28 + x0, 1.84), (-.14 + x0, 2.00)], .018)
        sd = -1 if not h.back else 1                              # a short plume on one side
        xx, f = h.lon(sd * 84 if not h.back else sd * 84 + 180)
        m_ = -1.08 if not h.back else 1.08
        pl = h.piece([(m_, .86), (m_ * 1.30, 1.10), (m_ * 1.46, 1.52), (m_ * 1.30, 1.86), (m_ * 1.04, 1.60), (m_ * .98, 1.20)], [(m_ * .98, 1.20), (m_, .86)], col=crest, w=PU.OUT * .7, g=((m_ * 1.4, 1.8), (m_, 1.0)))
        h.line([(m_ * 1.02, 1.0), (m_ * 1.22, 1.40), (m_ * 1.26, 1.74)], .008, sh(crest, .6), .003, k=pl)
    else:
        h.shine(q, [(-.86, .98), (-.68, 1.19), (-.34, 1.33)])
        if kind == "long":                                        # the crest holder on top
            x0 = -sn * .30
            h.P.inked(h.R([(x0 - .16, 1.28), (x0 + .16, 1.28), (x0 + .20, 1.44), (x0 - .20, 1.44)]), lo, .010, h.seed)
            if h.back:
                tail()
    if not h.back:                                                # cheek pieces hang from the rim beside the face and go round with it
        for sd in (-1, 1):
            v = (sd * 84 + h.deg + 180) % 360 - 180
            if abs(v) < 112:
                m_, w_ = 1.03 * math.sin(math.radians(v)), .10 + .13 * max(0, math.cos(math.radians(v)))
                h.piece([(m_ - w_, .60), (m_ - w_ * 1.12, .04), (m_ - w_ * .50, -.42), (m_ + w_ * .10, -.60), (m_ + w_ * .86, -.34), (m_ + w_ * 1.06, .06), (m_ + w_, .60)], [(m_ + w_, .60), (m_ - w_, .60)],
                        col=sh(c, .92), w=PU.OUT * .8, g=((m_ - .2, .5), (m_ + .3, -.5)))
    h.done()


DT.add("petasos", "takes the place of the wardrobe hat: a broad felt sun hat with a low round crown; colour = the cord, hat_c = the felt", hat=_petasos)
DT.add("kausia", "takes the place of the wardrobe hat: the Macedonian flat cap with a king's band; colour = the band, hat_c = the cap", hat=_kausia)
DT.add("helm", "takes the place of the wardrobe hat: bronze helmet, cheek pieces, a tall crest from front to back; colour = the crest", hat=lambda P, G, first, col: _helm(P, G, first, col, "long"))
DT.add("helm_wide", "the same with the crest from ear to ear; colour = the crest", hat=lambda P, G, first, col: _helm(P, G, first, col, "wide"))
DT.add("helm_peak", "takes the place of the wardrobe hat: bronze helmet with a high forward peak and a side plume; colour = the plume", hat=lambda P, G, first, col: _helm(P, G, first, col, "peak"))


# ================================================================ held things
def _haft(P, T, a, b, w=.036, c="#c9a064"):
    P.line(T([(0, a), (0, b)]), w + .024, INK)
    P.line(T([(0, a), (0, b)]), w, c)
    P.line(T([(-w * .24, a + .03), (-w * .24, b - .03)]), w * .24, sh(c, 1.45), a=.9)
    P.line(T([(w * .30, a + .03), (w * .30, b - .03)]), w * .20, sh(c, .62), a=.8)


def mason_sledge(P, T):
    """a mason's sledgehammer: a heavy iron head with two struck faces on an ash haft; along +y from the lower hand, head at .86 m"""
    _haft(P, T, -.14, .80, .042)
    for y in (.60, .64, .68):                                     # a rawhide binding under the head
        P.line(T([(-.024, y), (.024, y + .012)]), .012, "#7a4a2a")
    iron, y0, y1, X = "#565a6e", .735, .985, .225
    q = [(-X, y0 + .020), (-X + .022, y0), (X - .022, y0), (X, y0 + .020), (X, y1 - .020), (X - .022, y1), (-X + .022, y1), (-X, y1 - .020)]
    P.inked(T(q), iron, .016)
    P.fill(T([(-X + .022, y1 - .050), (X - .022, y1 - .050), (X - .022, y1 - .008), (-X + .022, y1 - .008)]), "#a9b0c6")       # the lit top
    P.fill(T([(-X + .022, y0 + .008), (X - .022, y0 + .008), (X - .022, y0 + .050), (-X + .022, y0 + .050)]), "#34364a")       # the shade side
    for sd in (-1, 1):                                            # the two faces, worn bright
        P.fill(T([(sd * X, y0 + .024), (sd * (X - .040), y0 + .012), (sd * (X - .040), y1 - .012), (sd * X, y1 - .024)]), "#c3c9da" if sd < 0 else "#7d8299")
        P.line(T([(sd * (X - .044), y0 + .008), (sd * (X - .044), y1 - .008)]), .007, INK)
    P.inked(T([(-.030, y1 - .004), (.030, y1 - .004), (.022, y1 + .026), (-.022, y1 + .026)]), "#c9a064", .008)                # the haft comes through, with its wedge
    P.line(T([(0, y1), (0, y1 + .024)]), .006, INK)


def plan_roll(P, T):
    """a papyrus roll on two wooden rods, tied with a cord"""
    pap, r, y0, y1 = "#ecd9a4", .050, -.14, .30
    for x in (-.026, .026):                                       # the knobs of the rods at both ends
        for y in (y0 - .034, y1 + .034):
            P.inked(T(ring(x, y, .018, .022, 12)), "#8a5a34", .008)
    P.inked(T([(-r, y0), (r, y0), (r, y1), (-r, y1)]), pap, .013)
    P.fill(T([(.014, y0), (r, y0), (r, y1), (.014, y1)]), sh(pap, .74))
    P.line(T([(-.022, y0 + .02), (-.022, y1 - .02)]), .010, "#fff8e0", .006)
    P.line(T([(0, y0 + .004), (0, y1 - .004)]), .007, sh(pap, .52))
    for y in np.arange(y0 + .05, y1 - .02, .07):
        P.line(T([(-r + .006, y), (-.006, y + .004)]), .0045, sh(pap, .62))
    P.inked(T([(-r - .004, .05), (r + .004, .05), (r + .004, .095), (-r - .004, .095)]), "#8c1f3f", .008)
    P.inked(T([(.012, .06), (.058, -.03), (.026, -.022), (.006, -.04)]), "#8c1f3f", .007)


def plan_open(P, T):
    """the roll opened between its two rods: the tower drawn on it in red-brown ink"""
    pap, w, y0, y1 = "#f0dfae", .23, .02, .50
    q = [(-w, y0), (w, y0), (w, y1), (-w, y1)]
    P.inked(T(q), pap, .012)
    P.fill(T([(-w, y0), (-w + .05, y0), (-w + .05, y1), (-w, y1)]), sh(pap, .82))
    P.fill(T([(w - .05, y0), (w, y0), (w, y1), (w - .05, y1)]), sh(pap, .76))
    ink = "#7a2f22"
    L = lambda a, b, ww=.008: P.line(T([a, b]), ww, ink)
    L((-.10, y0 + .075), (-.055, y1 - .06))                       # the tower: tapering sides, storeys, a flag, wheels
    L((.10, y0 + .075), (.055, y1 - .06))
    L((-.055, y1 - .06), (.055, y1 - .06))
    for i in range(1, 6):
        t = i / 6
        x = .10 - .045 * t
        y = y0 + .075 + (y1 - .135 - y0) * t
        L((-x, y), (x, y), .005)
    L((0, y1 - .06), (0, y1 - .022), .005)
    P.fill(T([(0, y1 - .022), (.034, y1 - .034), (0, y1 - .046)]), ink)
    L((-.12, y0 + .075), (.12, y0 + .075))
    for x in (-.075, .075):
        P.fill(T(ring(x, y0 + .050, .026, .026, 14)), ink)
        P.fill(T(ring(x, y0 + .050, .011, .011, 10)), pap)
    for x in (-w, w):                                             # the rods, with their knobs
        P.line(T([(x, y0 - .035), (x, y1 + .035)]), .050, INK)
        P.line(T([(x, y0 - .030), (x, y1 + .030)]), .028, "#e2cc92")
        P.line(T([(x - .006, y0), (x - .006, y1)]), .007, "#fff8e0")
        for y in (y0 - .040, y1 + .040):
            P.inked(T(ring(x, y, .018, .022, 12)), "#8a5a34", .008)


def spear(P, T):
    """a long spear held at its middle: bronze point up, a small butt spike down"""
    _haft(P, T, -1.02, 1.02, .026, "#b98548")
    q = [(0, 1.30), (.052, 1.12), (.030, 1.02), (-.030, 1.02), (-.052, 1.12)]
    P.inked(T(q), BRONZE, .012)
    P.fill(T([(0, 1.30), (-.052, 1.12), (-.030, 1.02), (0, 1.02)]), "#f0cf7a")
    P.line(T([(0, 1.04), (0, 1.26)]), .005, sh(BRONZE, .55))
    P.inked(T([(-.022, -1.00), (.022, -1.00), (0, -1.14)]), BRONZE, .009)
    P.inked(T([(-.030, .98), (.030, .98), (.030, 1.03), (-.030, 1.03)]), sh(BRONZE, .8), .007)


def shield(P, T):
    """a round shield on the arm, seen from its face; its middle is .10 m beyond the hand"""
    d = HD.NOW.get("d") or {}
    field, kind, sc = _shield_d(d)
    c0 = T([(0, .10)])[0]
    _disc(P, float(c0[0]), float(c0[1]), .39, field, kind, sc, face=True, seed=int(d.get("seed", 1)))


PROPS = {"mason_sledge": mason_sledge, "mason_sledge1": mason_sledge, "plan_roll": plan_roll, "plan_open": plan_open, "spear": spear, "shield": shield}
ABOUT = {"mason_sledge": "both hands: a mason's sledgehammer, iron head on an ash haft, 1.0 m", "mason_sledge1": "one hand at the end of its haft, head up; 180 = head down",
         "plan_roll": "papyrus roll on two rods with a wine-red cord, points up", "plan_open": "the roll opened, .46 m wide, the tower drawn on it; stands up from the hand",
         "spear": "long spear held at its middle, bronze point up, 2.3 m", "shield": "round shield on the arm, seen from its face (shield_c, shield_sign of the person)"}


def install():
    """kept for old calls: everything is already in place once this module is imported"""
    PU.PROPS.update(PROPS)
    PU.TOOLS["mason_sledge"] = mason_sledge
    HD.ABOUT.update({k: v for k, v in ABOUT.items() if k not in HD.ABOUT})
    if not any(getattr(m, "__file__", None) and DT._same(m.__file__, __file__) for m in PU.LAYERS):      # a change in this file draws the people again
        import sys
        PU.LAYERS.append(sys.modules[__name__])


install()
