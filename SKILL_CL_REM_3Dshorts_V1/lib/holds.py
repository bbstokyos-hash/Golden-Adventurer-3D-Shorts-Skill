"""Things people hold. They are drawn on the person, so they turn and move with the hand.

In a plan, on a person or inside "do":   "prop": "hammer", "prop_ang": 30, "prop_hand": 0
  prop_ang    degrees, anticlockwise; at 0 the thing stands as its line in ABOUT says
  prop_hand   0 = the hand on our right, 1 = on our left; for a thing in both hands it is the hand further along it
  NAME1       a long tool held by one hand at the end of its handle ("spade1", "rake1" ...): 0 = its head up, 180 = down
  prop_top    true draws it over the face and a raised arm
In keyed movement the same names are channels (acting.py), and two more say where a rope or a chain goes:
  prop_end    [x, y] = metres from the person along the stage line and above the ground, or a point of the world [x, y, z], or of a moving part ["part", x, y, z]
  prop_slack  0 = pulled tight, 1 = hangs in a deep bow

One hand:     the thing sits in that hand; the other hand is free (a pose, a movement, or a second thing).
Both hands:   the names in TOOLS run from one hand through the other. Turn them by placing the hands, for example with the pose of the same work
              ("raking", "maul_up", "fell_hit" ...) or with a movement (actions.py), never with prop_ang.
Two at once:  "paintbrush+paintpot": the first in prop_hand, the second in the other hand, hanging straight. Works for any two one-hand things.
The hat:      "prop": "hat" takes the person's own hat off the head and holds it by the brim (people without one get a straw hat).

Your own thing, in PROPS of a places.py:
    def lollipop(P, T):
        P.line(T([(0, -.05), (0, .20)]), .022, holds.INK)          # ink first, a little wider ...
        P.line(T([(0, -.05), (0, .20)]), .010, "#fff6e2")          # ... then the colour
        P.inked(T(holds.ring(0, .28, .085, .085, 28)), "#e8452c", .012)      # a filled shape with an ink edge
        P.fill(T(holds.ring(-.025, .30, .030, .020, 14)), "#ff9a7a")         # the lit side: always give a thing a light and a shade side
    PROPS = {"lollipop": lollipop}
P is the pen, T turns and moves points given in metres from the hand; +y runs along the thing, away from the hand. The fist is drawn on top afterwards.
A thing for both hands runs along +y from the lower hand (0, 0) through the upper one: also write holds.TOOLS["name"] = f.
"""
import math

import numpy as np

import acting as AC
import puppet as PU
import wardrobe as WR

INK = PU.INK
sh, mix, ring, spl, grow, curve = PU.shade, PU.mixc, PU.ring, PU.spl, PU.grow, PU.curve
NOW = dict(d={}, st={}, G=None)                                   # who is being drawn: design, state, figure (set below, in HOOKS)
KEY, FLASH = (.12, .135), (-.02, .325)                            # the box camera's winding key and bulb, metres from the hand
SEAT_H, SEAT_W = .40, .36                                         # the open stool
TIP = .285                                                        # from the grip to the point of the torch


def _arms():
    """[(shoulder, elbow, hand), ...] right then left, and the width of a limb"""
    G = NOW["G"]
    if G is None or not hasattr(G, "arms"):                       # drawn on its own (a picture of the thing): two hands in front of the body
        return [(np.array([.2, .9]), np.array([.35, .7]), np.array([.30, .75])), (np.array([-.2, .9]), np.array([-.35, .7]), np.array([-.05, .72]))], PU.LIMB
    return [tuple(np.asarray(q, float) for q in a) for a in G.arms], G.lw


def _fist(P, h, lw):
    r = lw * 1.18
    P.fill(ring(h[0], h[1], r, r * .96, 24, 2.0, (.04, 7)), INK)
    G = NOW["G"]
    if G is not None:                                             # mittens and gloves of the person go on again
        i = min((0, 1), key=lambda k: float(np.hypot(*(np.asarray(G.arms[k][2]) - h))))
        G.call("hand", P, G, i, np.asarray(h, float), r)
    P.line(ring(h[0], h[1], r * .52, r * .50, 24)[6:13], .006, "#8d84ad", .003)


def _arm(P, a, lw):
    """an arm once more, on top of what is held (its fist too)"""
    s0, el, h = a
    m = (s0 + h) / 2
    P.line(spl([s0, s0 * .5 + el * .5 + (el - m) * .12, el, el * .5 + h * .5 + (el - m) * .12, h], 26), lw * 1.06, INK, lw * .84)
    _fist(P, h, lw)


# ---------------------------------------------------------------- snow, workshop and camp


def _shaft(P, T, a, b, w=.034, c="#c9954f"):
    P.line(T([(0, a), (0, b)]), w + .022, INK)
    P.line(T([(0, a), (0, b)]), w, c)
    P.line(T([(-w * .24, a + .02), (-w * .24, b - .02)]), w * .26, sh(c, 1.5), a=.9)
    P.line(T([(w * .30, a + .02), (w * .30, b - .02)]), w * .22, sh(c, .62), a=.8)


def _scoop(P, T, y0, snow=0.0):
    """a wide snow shovel blade from y0 outwards; snow = how full (0..1)"""
    q = [(-.155, y0), (.155, y0), (.175, y0 + .10), (.165, y0 + .30), (.12, y0 + .355), (-.12, y0 + .355), (-.165, y0 + .30), (-.175, y0 + .10)]
    P.inked(T(q), "#aab4c4", .014)
    P.fill(T([(-.155, y0), (-.175, y0 + .10), (-.165, y0 + .30), (-.12, y0 + .355), (-.075, y0 + .34), (-.105, y0 + .10), (-.10, y0)]), "#eef3fa")
    P.fill(T([(.155, y0), (.175, y0 + .10), (.165, y0 + .30), (.12, y0 + .355), (.085, y0 + .34), (.115, y0 + .10), (.11, y0)]), "#6f7a8e")
    for x in (-.05, .05):
        P.line(T([(x, y0 + .03), (x, y0 + .31)]), .008, "#7d889a", .004)
    P.inked(T([(-.045, y0 - .07), (.045, y0 - .07), (.06, y0 + .04), (-.06, y0 + .04)]), "#5d6878", .010)
    for x in (-.025, .025):
        P.fill(T(ring(x, y0 - .02, .009, .009, 8)), "#e8eef6")
    if snow > 0:
        a = np.linspace(0, math.pi, 22)
        hp = np.stack([np.cos(a) * .16 * (1 + .10 * np.sin(a * 5)), y0 + .12 + np.sin(a) * (.10 + .16 * snow) * (1 + .12 * np.sin(a * 3 + 1))], 1)
        hp = np.vstack([hp, [(-.165, y0 + .10), (.165, y0 + .10)][::-1]])
        P.inked(T(hp), "#f4f6fb", .012)
        P.fill(T(np.vstack([hp[11:22], [(-.165, y0 + .10), (-.02, y0 + .12)]])), "#cfd9ee", a=.9)
        P.line(T(spl([(-.09, y0 + .17), (-.02, y0 + .20 + .10 * snow), (.07, y0 + .17)], 12)), .010, "#ffffff", .004)


def snowshovel(P, T):
    _shaft(P, T, -.20, .66)
    P.inked(T(ring(0, -.235, .058, .046, 18, 2.6)), "#c9954f", .012)          # D grip at the top end
    P.fill(T(ring(0, -.235, .028, .020, 14, 2.6)), INK)
    _scoop(P, T, .66)


def snowshovel_full(P, T):
    _shaft(P, T, -.20, .66)
    P.inked(T(ring(0, -.235, .058, .046, 18, 2.6)), "#c9954f", .012)
    P.fill(T(ring(0, -.235, .028, .020, 14, 2.6)), INK)
    _scoop(P, T, .66, 1.0)


def snowshovel_in(P, T):
    """the shovel with its blade driven into a bank: the outer half is under a broken lip of snow"""
    snowshovel(P, T)
    a = np.linspace(0, 2 * np.pi, 26, endpoint=False)
    w = 1 + .13 * np.sin(a * 5 + .6) + .07 * np.sin(a * 9 + 2)
    P.inked(T(np.stack([.235 * w * np.cos(a), .955 + .135 * w * np.sin(a)], 1)), "#d9dde6", .010)
    P.fill(T(np.stack([-.03 + .17 * w * np.cos(a), .985 + .075 * w * np.sin(a)], 1)), "#f3f4f6")


def snowshovel_bank(P, T):
    """the shovel with its blade deep in packed ice: hard blue slabs stand up around it, split by the blade"""
    snowshovel(P, T)
    P.inked(T([(-.225, .90), (-.17, .815), (-.075, .85), (-.03, .80), (.05, .845), (.13, .805), (.225, .885), (.245, 1.01), (.16, 1.10), (.05, 1.075), (-.04, 1.125), (-.16, 1.085), (-.25, 1.00)]), "#8fa6c4", .011)
    P.fill(T([(-.215, .915), (-.165, .84), (-.08, .87), (-.045, .97), (-.15, 1.06), (-.235, .995)]), "#c4d3e4")
    P.fill(T([(-.03, .825), (.045, .865), (.03, .98), (-.045, .97), (-.07, .875)]), "#dfe8f1")
    P.fill(T([(.06, .865), (.13, .83), (.21, .90), (.225, 1.0), (.15, 1.07), (.05, 1.05), (.04, .98)]), "#b2c4da")
    P.fill(T([(-.04, .985), (.03, .995), (.04, 1.055), (-.04, 1.10), (-.14, 1.07)]), "#eef3f8")
    for q in ([(-.045, .965), (-.10, 1.02), (-.155, 1.065)], [(.035, .985), (.055, 1.03), (.045, 1.07)], [(-.07, .865), (-.045, .965), (.035, .985), (.055, .86)], [(.13, .90), (.165, .96), (.15, 1.02)]):
        P.line(T(q), .007, "#5f7796")


def snowshovel1(P, T):
    """the same shovel held by one hand at its top end (prop_ang turns it)"""
    snowshovel(P, T)


def sigflag(P, T):
    """a trail flag on a bamboo cane, held in one hand"""
    P.line(T([(0, -.20), (0, .98)]), .040, INK)
    P.line(T([(0, -.20), (0, .98)]), .020, "#d9b560")
    for y in (.06, .34, .62, .88):
        P.line(T([(-.012, y), (.012, y)]), .008, "#8a6a2c")
    t = NOW["st"].get("t", 0.0)
    w1, w2 = .05 * math.sin(t * 9.0), .05 * math.sin(t * 9.0 + 1.6)
    top = spl([(0, .96), (.17, .98 + w1), (.34, .93 + w2), (.52, .97 + w1 * .6)], 20)
    bot = spl([(.50, .68 + w1 * .6), (.34, .62 + w2), (.17, .68 + w1), (0, .64)], 20)
    P.inked(T(np.vstack([top, bot])), "#f0762a", .012)
    P.fill(T(np.vstack([spl([(0, .80), (.17, .82 + w1), (.34, .775 + w2), (.52, .81 + w1 * .6)], 20), bot])), "#c9521a", a=.85)
    P.line(T(spl([(.03, .93), (.17, .95 + w1), (.32, .90 + w2)], 12)), .010, "#ffb070", .004)


def hammer(P, T):
    _shaft(P, T, -.10, .30, .028)
    P.inked(T([(-.10, .27), (.09, .27), (.09, .36), (-.10, .36)]), "#6f7888", .012)
    P.fill(T([(-.10, .33), (.09, .33), (.09, .36), (-.10, .36)]), "#b4bfd0")
    P.fill(T([(-.10, .27), (.09, .27), (.09, .29), (-.10, .29)]), "#474f5e")


def lamp(P, T):
    """a storm lamp held by its wire handle"""
    P.line(T(spl([(-.07, -.06), (0, .03), (.07, -.06)], 12)), .012, INK)
    P.inked(T([(-.075, -.085), (.075, -.085), (.055, -.045), (-.055, -.045)]), "#4a6a8a", .010)
    P.inked(T(ring(0, -.17, .072, .085, 22, 2.4)), "#ffe9a8", .011)
    P.fill(T(ring(0, -.175, .036, .050, 16)), "#fff8dc")
    P.fill(T(ring(0, -.18, .016, .030, 12)), "#ff9a2a")
    for x in (-.072, .072):
        P.line(T([(x, -.10), (x, -.25)]), .009, INK)
    P.inked(T([(-.085, -.255), (.085, -.255), (.075, -.305), (-.075, -.305)]), "#4a6a8a", .010)
    P.fill(T([(-.085, -.255), (-.03, -.255), (-.03, -.305), (-.075, -.305)]), "#7a9ac0")


def magazine(P, T):
    P.inked(T([(-.02, -.13), (.20, -.11), (.20, .15), (-.02, .13)]), "#f1ead8", .011)
    P.fill(T([(-.02, .04), (.20, .06), (.20, .15), (-.02, .13)]), "#c8352b")
    P.fill(T([(.01, -.09), (.17, -.075), (.17, .02), (.01, .005)]), "#6f9ac8")
    P.fill(T(ring(.09, -.035, .034, .030, 14)), "#ffd98a")
    for v in (.075, .10):
        P.line(T([(.01, v), (.15, v + .012)]), .010, "#fff6e0")
    P.fill(T([(-.02, -.13), (.02, -.126), (.02, .134), (-.02, .13)]), "#ffffff", a=.5)


def pot(P, T):
    """a cooking pot carried by one handle, a little steam"""
    P.inked(T([(-.02, -.20), (.26, -.20), (.28, -.02), (-.04, -.02)]), "#7d8797", .013)
    P.fill(T([(-.04, -.02), (.04, -.02), (.05, -.20), (-.02, -.20)]), "#c3ccd9")
    P.fill(T([(.20, -.02), (.28, -.02), (.26, -.20), (.19, -.20)]), "#525b6b")
    P.inked(T(ring(.12, -.01, .165, .030, 24)), "#9aa5b5", .010)
    P.inked(T(ring(.12, .03, .030, .022, 12)), "#3a3440", .006)
    P.line(T(spl([(-.03, -.06), (-.075, -.07), (-.075, -.11), (-.03, -.12)], 10)), .020, INK)


def plank(P, T):
    """a timber board carried by two hands, lying along the line between them"""
    q = [(-.045, -.55), (.045, -.55), (.045, 1.15), (-.045, 1.15)]
    P.inked(T(q), "#d8b47c", .013)
    P.fill(T([(-.045, -.55), (-.018, -.55), (-.018, 1.15), (-.045, 1.15)]), "#f0d4a0")
    P.fill(T([(.022, -.55), (.045, -.55), (.045, 1.15), (.022, 1.15)]), "#a8824c")
    for y in (-.3, .15, .62, .95):
        P.line(T([(-.03, y), (.0, y + .10), (.025, y + .26)]), .005, "#8a6434", .002)
    for y in (-.50, 1.10):
        P.fill(T(ring(0, y, .008, .008, 8)), "#4a3a2a")


def _nailed(h):
    def f(P, T):
        """the plank with a nail standing h out of its upper edge near the right end"""
        P.line(T([(-.03, 1.02), (-.045 - h, 1.02)]), .020, INK)
        P.line(T([(-.03, 1.02), (-.045 - h, 1.02)]), .011, "#c3ccd8")
        P.line(T([(-.045 - h, .985), (-.045 - h, 1.055)]), .022, INK)
        P.line(T([(-.046 - h, .992), (-.046 - h, 1.048)]), .011, "#dfe6ee")
        plank(P, T)
    return f


def spanner(P, T):
    """a long tyre spanner for two hands"""
    _shaft(P, T, -.14, .78, .040, "#8d97a8")
    P.inked(T([(-.06, .76), (.06, .76), (.13, .86), (.13, 1.0), (.055, 1.02), (.045, .90), (-.045, .90), (-.055, 1.02), (-.13, 1.0), (-.13, .86)]), "#aab4c4", .013)
    P.fill(T([(-.06, .76), (-.13, .86), (-.13, 1.0), (-.095, 1.01), (-.09, .87), (-.03, .78)]), "#e8eef6")


def spanner1(P, T):
    """the long tyre spanner held by one hand at its handle end (prop_ang turns it)"""
    spanner(P, T)


def thumb(P, T):
    """a thumb stuck out of the fist, in the colour of the person's mittens (prop_ang turns it)"""
    col = "#3a3150"
    for it in NOW["d"].get("detail") or []:
        if it.startswith("mittens:"):
            col = it.split(":")[1]
    q = [(0, .0), (.004, .060), (.0, .112)]
    P.line(T(q), .064, INK, .054)
    P.line(T(q), .043, col, .034)
    P.line(T([(-.011, .035), (-.008, .100)]), .010, PU.shade(col, 1.5), .006)
    P.line(T([(.013, .030), (.012, .095)]), .010, PU.shade(col, .62), .006)


def roll(P, T, y0=-.13, y1=.43):
    """white-blue drawing paper rolled up, a red ribbon round it; the light side is always the one turned up"""
    r = .043
    o, n = T([(0, 0)])[0], T([(1, 0)])[0]
    s = 1 if (n - o) @ np.array([.55, .83]) > 0 else -1           # +1: the +x side is the lit one
    x = lambda u: s * u * r
    P.inked(T([(-r, y0), (r, y0), (r, y1), (-r, y1)]), "#d3e1f4", .013)
    P.fill(T([(x(.30), y0), (x(1), y0), (x(1), y1), (x(.30), y1)]), "#ffffff")
    P.fill(T([(x(-1), y0), (x(-.35), y0), (x(-.35), y1), (x(-1), y1)]), "#8ea9d2")
    P.fill(T([(x(-1), y0), (x(-.74), y0), (x(-.74), y1), (x(-1), y1)]), "#6d8abb")
    P.line(T([(x(.06), y0 + .01), (x(.02), y0 + .20), (x(.08), y1 - .01)]), .006, "#5f84bd", .004)      # the free edge of the sheet
    for y in (y0 + .05, y1 - .07, y1 - .10):
        P.line(T([(x(.10), y), (x(.88), y)]), .006, "#7fa2d6")    # the blue lines of the drawing show at the ends
    P.inked(T(ring(0, y1, r, .017, 22)), "#eef4fc", .010)         # the open end, the paper winding inside
    P.line(T(ring(0, y1, r * .62, .010, 18)), .005, "#5f84bd")
    P.fill(T(ring(0, y1, r * .28, .005, 12)), "#41598a")
    P.fill(T(ring(0, y0, r, .012, 18)), "#7f9bc9")
    b = .165                                                      # the ribbon and its bow
    P.inked(T([(-r - .003, b - .020), (r + .003, b - .020), (r + .003, b + .020), (-r - .003, b + .020)]), "#d23a2e", .007)
    P.fill(T([(x(.30), b - .020), (x(1), b - .020), (x(1), b + .020), (x(.30), b + .020)]), "#ff7b66")
    P.fill(T([(x(-1), b - .020), (x(-.4), b - .020), (x(-.4), b + .020), (x(-1), b + .020)]), "#94221c")
    for q in ([(0, b), (.028, b + .034), (.044, b + .010)], [(0, b), (-.030, b + .030), (-.042, b + .004)]):
        P.inked(T(spl(q + q[:1], 16)), "#e2473a", .006)


def roll_arm(P, T):
    """the roll clamped under the upper arm: it lies across the ribs, the forearm goes round it from below"""
    A, lw = _arms()
    i = int(NOW["st"].get("prop_hand", 0))
    sd = 1 if i == 0 else -1
    s0, el, h = A[i]
    ang = float(NOW["st"].get("prop_ang", 0))
    c = h + np.array([sd * .140, .074])                           # it rests on the hand, a good piece of it sticks out behind the elbow
    u = np.array([-sd * math.cos(ang), math.sin(ang)])            # the front end, towards the other side
    g = math.atan2(-u[0], u[1])
    roll(P, lambda p: PU.rot(np.asarray(p, float) + [0, -.13], g) + c, -.15, .41)
    _arm(P, A[i], lw)


def _torch(P, T, lit):
    o, dn = T([(0, -.10)])[0], T([(0, -.17)])[0]
    v = dn - o
    hose = spl([o, dn, dn + v * .5 + [0, -.05], dn + v * .7 + [.015, -.15], dn + v * .6 + [-.01, -.25]], 24)      # the hose hangs from the back end
    P.line(hose, .036, INK)
    P.line(hose, .017, "#c8432f")
    P.line(hose + [.004, .003], .005, "#ff9a7a", .003)
    P.line(T([(0, .08), (0, .20)]), .036, INK)
    P.line(T([(0, .08), (0, .20)]), .019, "#c08a3a")
    P.line(T([(-.005, .09), (-.005, .20)]), .006, "#ffe1a0")
    P.inked(T([(-.019, .19), (.019, .19), (.010, TIP - .012), (-.010, TIP - .012)]), "#c8713a", .010)
    P.fill(T([(-.019, .19), (-.006, .19), (-.003, TIP - .012), (-.010, TIP - .012)]), "#ffb27a")
    P.inked(T([(-.026, -.11), (.026, -.11), (.030, .07), (-.030, .07)]), "#3f5a78", .012)
    P.fill(T([(-.026, -.11), (-.010, -.11), (-.012, .07), (-.030, .07)]), "#7fa3c8")
    P.fill(T([(.012, -.11), (.026, -.11), (.030, .07), (.014, .07)]), "#263a52")
    P.inked(T([(-.034, .065), (.034, .065), (.034, .095), (-.034, .095)]), "#d9a441", .009)
    P.inked(T(ring(.046, .080, .015, .019, 12)), "#b03a2a", .007)                         # the gas valve
    if lit:
        t = NOW["st"].get("t", 0)
        k = 1 + .25 * math.sin(t * 91)
        P.fill(T(ring(0, TIP + .004, .030 * k, .034 * k, 16)), "#8fd0ff", a=.65)
        P.fill(T(ring(0, TIP + .002, .015, .022 * k, 12)), "#ffffff")


def torch(P, T):
    _torch(P, T, 0)


def torch_lit(P, T):
    _torch(P, T, 1)


def _handmask(P, T):
    """a welder's hand mask on its short handle: a bent dark shell with a small window of dark glass"""
    P.line(T([(0, -.045), (0, .10)]), .046, INK)
    P.line(T([(0, -.045), (0, .10)]), .025, "#8a5a34")
    P.line(T([(-.006, -.04), (-.006, .09)]), .007, "#d59a5c")
    q = np.vstack([spl([(-.115, .085), (-.150, .20), (-.158, .34), (-.115, .425), (0, .450), (.115, .425), (.158, .34), (.150, .20), (.115, .085)], 44), [(0, .062)]])
    P.inked(T(q), "#474a60", .014)
    P.fill(T(np.vstack([spl([(-.115, .085), (-.150, .20), (-.158, .34), (-.115, .425), (-.03, .447)], 22), [(-.085, .36), (-.092, .20), (-.062, .075)]])), "#7d829f")
    P.fill(T(np.vstack([spl([(.115, .085), (.150, .20), (.158, .34), (.115, .425), (.04, .446)], 22), [(.095, .36), (.098, .20), (.070, .075)]])), "#292a3b")
    P.line(T([(0, .075), (0, .235)]), .007, "#2b2c3e", .004)
    P.inked(T([(-.098, .255), (.098, .255), (.098, .345), (-.098, .345)]), "#9a9fb8", .008)
    P.fill(T([(-.082, .268), (.082, .268), (.082, .332), (-.082, .332)]), "#12302e")
    P.fill(T([(-.082, .332), (-.030, .332), (-.062, .268), (-.082, .268)]), "#4f9a86", a=.9)
    P.fill(T([(-.012, .332), (.006, .332), (-.026, .268), (-.044, .268)]), "#4f9a86", a=.7)
    for x, y in ((-.118, .375), (.118, .375), (-.108, .215), (.108, .215)):
        P.fill(T(ring(x, y, .008, .008, 8)), "#c9cede")


def _weldkit(P, T, lit):
    A, lw = _arms()
    st = NOW["st"]
    ph = int(st.get("prop_hand", 1))
    q = 1 - ph                                                    # the hand with the mask
    h = A[q][2]
    k = min(1, max(0, (st["hands"][q][1] - .24) / .22))           # lowered: the mask tips outwards; up: it stands before the face
    k = k * k * (3 - 2 * k)
    lean = float(st.get("lean", 0))
    g = -lean * .8 + math.radians(-24) * (1 - k) * (1 if q == 0 else -1)
    _handmask(P, lambda p: PU.rot(np.asarray(p, float), g) + h)
    _fist(P, h, lw)
    if st["hands"][ph][0] * (1 if ph == 0 else -1) < .13:         # the torch arm reaches over the mask to wipe it
        _arm(P, A[ph], lw)
    _torch(P, T, lit)


def weldkit(P, T):
    _weldkit(P, T, 0)


def weldkit_lit(P, T):
    _weldkit(P, T, 1)


def rag(P, T):
    """a checked cloth between the two hands: it sags when they come together and swings after them"""
    A, lw = _arms()
    a, b = sorted((A[0][2], A[1][2]), key=lambda q: q[0])         # left hand end, right hand end
    t = NOW["st"].get("t", 0)
    D = float(np.hypot(*(b - a)))
    c = (a + b) / 2
    sag = max(.02, .10 - D * .30)
    w = .012 * math.sin(t * 17)
    top = spl([a + [-.035, .012], a + [.02, .004], c + [0, -sag * .6], b + [-.02, .004], b + [.035, .012]], 24)
    low = spl([b + [.050, -.075], b + [.040 + w, -.165], c + [.045 + w, -.215 - sag * .4], c + [-.035 + w, -.190 - sag * .4], a + [-.030 + w, -.200], a + [-.055, -.085]], 34)
    q = np.vstack([top, low])
    P.inked(q, "#d9503e", .013)
    n = len(low) // 2
    P.fill(np.vstack([top[:7], [c + [-.035 + w * .5, -.10]], low[::-1][:9][::-1]]), "#f08a72", k=q)                # the lit fold
    P.fill(np.vstack([top[17:], low[:n], [c + [.040 + w * .5, -.09]]]), "#a2301f", k=q)                               # the shaded fold
    for u in (-.25, .10, .36):
        x = c[0] + u * (D + .10)
        P.line([(x, c[1] + .01), (x + .012 + w, c[1] - .11), (x + .004 + w * 1.5, c[1] - .21)], .008, "#7d1f16" if u > 0 else "#ffd9c8", .004, k=q)
    P.line(np.array(spl([a + [-.04, -.115], c + [0, -.135 - sag * .4], b + [.045, -.11]], 16)), .009, "#ffe3d2", .009, k=q)
    P.fill(ring(c[0] - .02, c[1] - .075, .020, .013, 12), "#33222a", a=.55, k=q)                                      # oil
    P.fill(ring(c[0] + .05, c[1] - .150, .014, .018, 12), "#33222a", a=.45, k=q)


def ladle_pan(P, T):
    """a steaming pan on its long handle in the other hand, the ladle in the prop hand (it lies along +y, the bowl at the end); what is in the pan hides the bowl"""
    A, lw = _arms()
    st = NOW["st"]
    q = 1 - int(st.get("prop_hand", 0))
    h = A[q][2]
    s = 1 if q == 1 else -1                                       # the pan lies on the inner side of the hand
    X = lambda p: np.asarray(p, float) * [s, 1] + h
    cx, w = .30, .175
    P.inked(X(ring(cx, .10, w, .042, 26)), "#dfe6ef", .011)
    P.fill(X(ring(cx, .092, w * .86, .031, 24)), "#b5532a")
    P.fill(X(ring(cx - .04, .098, w * .45, .014, 16)), "#e58a45")
    for x, y in ((.24, .088), (.35, .098), (.39, .086)):
        P.fill(X(ring(x, y, .018, .011, 8)), "#f3c06a")
    P.line(T([(0, -.05), (0, .30)]), .030, INK)              # the ladle
    P.line(T([(0, -.05), (0, .30)]), .015, "#c3ccd9")
    P.inked(T(ring(0, .335, .052, .040, 16)), "#aab4c4", .010)
    P.fill(T(ring(0, .328, .034, .020, 12)), "#c9662f")
    rim = [(cx - w + 2 * w * u, .10 - .042 * math.sin(math.pi * u)) for u in np.linspace(0, 1, 16)]     # the front wall of the pan
    q_ = rim + [(cx + w - .012, -.055), (cx + w - .05, -.085), (cx - w + .05, -.085), (cx - w + .012, -.055)]
    P.inked(X(q_), "#7d8797", .013)
    P.fill(X([(cx - w + .008, .088), (cx - w + .06, .072), (cx - w + .075, -.075), (cx - w + .05, -.080), (cx - w + .020, -.052)]), "#d5dce6")
    P.fill(X([(cx + w - .008, .088), (cx + w - .05, .074), (cx + w - .065, -.075), (cx + w - .05, -.080), (cx + w - .020, -.052)]), "#525b6b")
    P.line(X([(-.03, .012), (cx - w + .01, .035)]), .044, INK)
    P.line(X([(-.03, .012), (cx - w + .01, .035)]), .024, "#8a5a34")
    P.line(X([(-.02, .018), (cx - w - .01, .039)]), .007, "#d59a5c")
    t = float(st.get("t", 0))
    for i, x in enumerate((.22, .37)):                            # two curls of steam, drawn
        c = [(x + .030 * math.sin(6 * u + 5 * t + 2 * i), .15 + .19 * u) for u in np.linspace(0, 1, 10)]
        P.line(X(spl(c, 22)), .020, "#f7f4ee", .004, a=.55)
    _fist(P, h, lw)


def straw(P, T):
    """a long straw of wheat: held near its middle, the chewed end at +y, the ear at the other end"""
    P.line(T([(0, -.10), (0, .215)]), .024, INK)
    P.line(T([(0, -.10), (0, .21)]), .012, "#dcb84e")
    P.line(T([(-.003, -.09), (-.003, .20)]), .004, "#fff2b0")
    P.line(T([(.004, -.09), (.004, .20)]), .003, "#9c7a2a")
    for k, y in enumerate((-.105, -.135, -.165)):                 # the ear
        for sd in (-1, 1):
            P.line(T([(0, y + .012), (sd * .018, y - .016)]), .017, INK, .008)
            P.line(T([(0, y + .010), (sd * .016, y - .013)]), .009, "#e8c860" if sd < 0 else "#b8922f", .004)


def boxcam(P, T):
    """an old box camera with a flash holder. The holding hand is under its back corner (0, 0); the lens looks to +x;
    the other hand lies under the front corner (.17, .0); the winding key is at KEY, the flash bulb at FLASH"""
    x0, x1, y0, y1 = -.055, .185, .005, .185
    P.line(T([(-.035, .10), (-.075, .20), (-.075, .30)]), .030, INK)                          # the flash holder's arm
    P.line(T([(-.035, .10), (-.075, .20), (-.075, .30)]), .014, "#aab4c4")
    a = np.linspace(-1.9, 1.9, 22)                                                           # the reflector: a dish that opens to +x
    dish = np.vstack([np.stack([-.075 + .012 + .060 * (1 - np.cos(a)) * .9, .325 + .085 * np.sin(a) / math.sin(1.9)], 1), [(-.092, .325)]])
    P.inked(T(dish), "#cfd6e2", .012)
    P.fill(T(np.vstack([dish[11:22], [(-.092, .325)]])), "#f6f9fd")
    P.fill(T(ring(-.028, .325, .022, .030, 14)), "#fff7d2")                                    # the bulb
    P.inked(T(spl([(.02, y1), (.045, y1 + .045), (.105, y1 + .045), (.13, y1)], 16).tolist() + [(.115, y1), (.10, y1 + .028), (.05, y1 + .028), (.035, y1)]), "#5a3a22", .009)      # carrying strap
    P.inked(T([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), "#2c2a36", .014)                    # the box, black leather
    P.fill(T([(x0, y1 - .035), (x1, y1 - .035), (x1, y1), (x0, y1)]), "#4d4a5c")                # lit top edge
    P.fill(T([(x0, y0), (x1, y0), (x1, y0 + .03), (x0, y0 + .03)]), "#17151e")                  # shade below
    for x in (x0 + .012, x1 - .012):                                                         # nickel edges
        P.line(T([(x, y0 + .01), (x, y1 - .01)]), .007, "#aab4c4")
    P.inked(T([(x1, .055), (x1 + .05, .065), (x1 + .05, .135), (x1, .145)]), "#8d97a8", .010)   # the lens barrel
    P.fill(T([(x1, .115), (x1 + .05, .112), (x1 + .05, .135), (x1, .145)]), "#d8dfea")
    P.fill(T(ring(x1 + .052, .10, .012, .034, 14)), "#7fb6d8")
    P.inked(T([(.10, y1), (.155, y1), (.155, y1 + .03), (.10, y1 + .03)]), "#aab4c4", .008)     # the finder on top
    P.inked(T(ring(KEY[0], KEY[1], .020, .020, 14)), "#d8dfea", .008)                          # the winding key
    P.line(T([(KEY[0] - .018, KEY[1] + .004), (KEY[0] + .018, KEY[1] - .004)]), .008, "#6f7888")
    P.fill(T(ring(.02, .06, .016, .016, 12)), "#c8352b")                                      # the red window on the side


def stool(P, T):
    """a folding camp stool, folded flat: carried by its middle (0, 0), lying along y"""
    for sd, c in ((-1, "#d8b47c"), (1, "#a8824c")):
        P.line(T([(sd * .020, -.30), (sd * .020, .30)]), .050, INK)
        P.line(T([(sd * .020, -.29), (sd * .020, .29)]), .030, c)
    P.line(T([(-.032, -.27), (-.032, .27)]), .006, "#f0d4a0")
    P.inked(T([(-.062, -.14), (.062, -.14), (.066, .16), (-.066, .16)]), "#c8352b", .011)      # the canvas, wound round the legs
    P.fill(T([(-.062, -.14), (-.02, -.14), (-.022, .16), (-.066, .16)]), "#e2574a")
    P.fill(T([(.03, -.14), (.062, -.14), (.066, .16), (.032, .16)]), "#8f2219")
    for y in (-.06, .06):
        P.line(T([(-.06, y), (.062, y + .012)]), .010, "#f4ecdc")
    for y in (-.29, .29):
        P.fill(T(ring(0, y, .012, .012, 8)), "#4a3a2a")


def stool_open(P, T):
    """the stool opened, held by the middle of its seat's edge (0, 0): crossed legs down to the ground .40 below"""
    w, h = SEAT_W / 2, SEAT_H
    for a, b, c in (((-w, -.005), (w - .03, -h), "#a8824c"), ((w, -.005), (-w + .03, -h), "#d8b47c")):
        P.line(T([a, b]), .052, INK)
        P.line(T([a, b]), .032, c)
        P.line(T([(a[0] - .006, a[1] - .01), (b[0] - .006, b[1] + .01)]), .007, sh(c, 1.3))
    P.fill(T(ring(0, -h * .52, .016, .016, 10)), "#4a3a2a")                                   # the pin where they cross
    seat = spl([(-w - .01, .012), (-w * .5, -.022), (0, -.034), (w * .5, -.022), (w + .01, .012)], 20)
    q = np.vstack([seat, seat[::-1] + [0, .042]])
    P.inked(T(q), "#c8352b", .012)
    P.fill(T(np.vstack([seat[:8], (seat[:8] + [0, .042])[::-1]])), "#e2574a")
    P.fill(T(np.vstack([seat[14:], (seat[14:] + [0, .042])[::-1]])), "#8f2219")
    for x in (-.07, .07):
        P.line(T([(x, -.026), (x, .012)]), .010, "#f4ecdc")


def handbag(P, T):
    """a small handbag clutched by its top (0, 0): it hangs under the hand"""
    P.line(T(spl([(-.05, -.035), (-.03, .012), (.03, .012), (.05, -.035)], 14)), .022, INK)
    P.line(T(spl([(-.05, -.035), (-.03, .012), (.03, .012), (.05, -.035)], 14)), .010, "#7a4a2a")
    q = [(-.095, -.035), (.095, -.035), (.115, -.165), (.09, -.185), (-.09, -.185), (-.115, -.165)]
    P.inked(T(q), "#7a4a2a", .013)
    P.fill(T([(-.095, -.035), (-.045, -.035), (-.06, -.185), (-.09, -.185), (-.115, -.165)]), "#a06a3e")
    P.fill(T([(.05, -.035), (.095, -.035), (.115, -.165), (.09, -.185), (.06, -.185)]), "#4f2f1a")
    P.inked(T([(-.10, -.03), (.10, -.03), (.085, -.095), (0, -.115), (-.085, -.095)]), "#8f5a34", .009)     # the flap
    P.fill(T(ring(0, -.10, .016, .014, 10)), "#e8c24a")                                       # the clasp


# ---------------------------------------------------------------- rope and chain


def chain(P, T):
    """the end of a heavy chain hanging from the hand"""
    for i in range(7):
        y = -.02 - i * .062
        x = .012 * math.sin(i * 1.3)
        if i % 2:
            P.line(T([(x, y + .030), (x, y - .030)]), .026, INK)
            P.line(T([(x, y + .026), (x, y - .026)]), .010, "#9aa3b2")
        else:
            P.inked(T(ring(x, y, .026, .040, 14)), "#8a93a2", .008)
            P.fill(T(ring(x, y, .011, .024, 12)), INK)
            P.line(T([(x - .016, y + .020), (x - .020, y - .012)]), .005, "#e4eaf2")


def _link(P, c, ang, k, s=1.0):
    """one link of a heavy chain at c, lying along the direction ang (radians); every second one is seen edge-on"""
    R = lambda q: PU.rot(np.asarray(q, float) * s, ang - math.pi / 2) + c
    if k % 2:
        P.line(R([(0, .034), (0, -.034)]), .030 * s, INK)
        P.line(R([(0, .029), (0, -.029)]), .014 * s, "#98a1b0")
        P.line(R([(-.004, .024), (-.004, -.012)]), .0045 * s, "#e6ecf4")
        P.line(R([(.005, .020), (.005, -.022)]), .004 * s, "#5b6474")
    else:
        P.inked(R(PU.ring(0, 0, .029, .044, 14)), "#8a93a2", .009 * s)
        P.fill(R(PU.ring(0, 0, .013, .027, 12)), INK)
        P.line(R([(-.018, .022), (-.022, -.012)]), .0055 * s, "#e6ecf4")
        P.line(R([(.019, .016), (.021, -.018)]), .0055 * s, "#5b6474")


def _chain(P, pts, s0=0.0, phase=0.0, pitch=.072, s=1.15):
    """links along a line of points. s0 = the chain's own measure at pts[0]; a link sits wherever that measure is phase + k * pitch,
    so the links keep their places on the chain when it is pulled through the hands (phase) and never swim."""
    p = np.asarray(pts, float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    S = np.concatenate([[0], np.cumsum(seg)])
    if S[-1] < 1e-6:
        return
    k0 = int(math.ceil((s0 - phase) / pitch - 1e-9))
    k = k0
    while phase + k * pitch <= s0 + S[-1] + 1e-9:
        q = phase + k * pitch - s0
        i = int(min(np.searchsorted(S, q, "right") - 1, len(seg) - 1))
        i = max(i, 0)
        u = (q - S[i]) / max(seg[i], 1e-9)
        c = p[i] + (p[i + 1] - p[i]) * u
        j0, j1 = max(i - 1, 0), min(i + 2, len(p) - 1)             # a smooth tangent
        v = p[j1] - p[j0]
        _link(P, c, math.atan2(v[1], v[0]), k, s)
        k += 1


def _hang(p, side=-1, run=.5, away=.30, ground=.03):
    """the slack of a chain below a hand: it hangs to the snow a little to the side (side -1 = to our left) and lies there.
    Points from the far end on the snow up to the hand; the length of the line."""
    p = np.asarray(p, float)
    h = p[1] - ground
    if h < .10:
        q = np.array([(p[0] + side * (away + run), ground), (p[0] + side * .10, ground), p])
    else:
        k = PU.spl([p, (p[0] + side * away * .10, p[1] - h * .45), (p[0] + side * away * .42, ground + h * .16), (p[0] + side * away * .80, ground + .012),
                    (p[0] + side * (away + .08), ground)], 28)
        q = np.vstack([[(p[0] + side * (away + run), ground)], k[::-1]])
    return q, float(np.hypot(*np.diff(q, axis=0).T).sum())


def chainarm(P, T):
    """an armful of heavy chain in two hands: a loop sagging between them, the loose end dangling from the hand on our left,
    the rest running from the other hand down to the snow"""
    a = T([(0, 0)])[0]
    e = T([(0, 1)])[0] - a
    f, k = _hands()
    b = a + e * float(np.hypot(*(f - k)))
    l, r = (a, b) if a[0] <= b[0] else (b, a)
    gr = .03
    sag = float(np.clip(min(l[1], r[1]) - gr - .01, 0.0, .17))
    m = (l + r) / 2 - [0, sag]
    loop = PU.curve(l, 2 * m - (l + r) / 2, r, 12)
    down = min(.36, max(l[1] - gr, 0.0))                           # the loose end: what does not hang lies on the snow
    end = [(l[0] - .04 - (.36 - down), gr), (l[0] - .04, gr)] if down < .35 else []
    left = np.array(end + [(l[0] - .03, l[1] - down * .98), (l[0] - .012, l[1] - down * .5)], float)
    right, _ = _hang(r, side=1, run=.34, away=.24, ground=gr)
    _chain(P, np.vstack([left, loop, right[::-1][1:]]), s0=0.0, phase=.02)


def chainhook(P, T):
    """the end of the chain with its hook, hanging from one hand"""
    _chain(P, T([(0, -.36), (0, 0)]), phase=.0, s=1.05)
    c = T(PU.spl([(0, -.365), (.004, -.43), (.045, -.475), (.085, -.44), (.078, -.40)], 16))
    P.line(c, .034, INK)
    P.line(c, .017, "#8a93a2")
    P.line(c[2:9], .005, "#e6ecf4")


def _end(default):
    """where the far end of a rope is, in the drawing (metres from the standing point)"""
    e = NOW["st"].get("prop_end")
    return np.array(e if e else default, float)


def _bow(a, b, slack, ground=.03, n=18):
    """a line from a to b that hangs through; it never sinks into the ground"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = np.linspace(0, 1, n)[:, None]
    q = a + (b - a) * u
    q[:, 1] -= 4 * (.02 + .55 * slack) * np.hypot(*(b - a)) * .5 * (u * (1 - u))[:, 0]
    q[:, 1] = np.maximum(q[:, 1], min(ground, a[1], b[1]))
    return q


def _rope(P, pts, w=.029, c="#cfa765"):
    """a laid rope along points: ink, colour, and the twist of its strands"""
    pts = np.asarray(pts, float)
    P.line(pts, w + .021, INK)
    P.line(pts, w, c)
    seg = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    at = lambda q: np.array([np.interp(q, seg, pts[:, 0]), np.interp(q, seg, pts[:, 1])])
    for q in np.arange(.03, seg[-1] - .03, .055):
        a, e = at(q), at(q + .02) - at(q)
        e = e / (np.hypot(*e) + 1e-9)
        n = np.array([-e[1], e[0]])
        P.line([a - e * .010 - n * .010, a + e * .010 + n * .010], .007, sh(c, .66))


def _hands():
    """the two hands in the drawing, (the one further along the pull, the other one)"""
    A, _ = _arms()
    i = int(NOW["st"].get("prop_hand", 0))
    return A[i][2], A[1 - i][2]


def ropeline(P, T):
    """a rope through both hands: from prop_end to the front hand, on to the back hand, and the loose end down to the ground behind"""
    f, b = _hands()
    s = 1 if f[0] >= b[0] else -1
    end = _end([f[0] + s * 1.5, f[1] - .05])
    loose, _ = _hang(b, side=-s, run=.30, away=.22)
    _rope(P, np.vstack([_bow(end, f, NOW["st"].get("prop_slack", .08)), _bow(f, b, .10)[1:], loose[::-1][1:]]))


def ropeline1(P, T):
    """a rope held by one hand: from the hand to prop_end"""
    f, _ = _hands()
    s = 1 if int(NOW["st"].get("prop_hand", 0)) == 0 else -1
    _rope(P, _bow(_end([f[0] + s * 1.2, .06]), f, NOW["st"].get("prop_slack", .25)))


def towrope(P, T):
    """a rope over the shoulder: a short loose end, through both hands on the chest, over the shoulder and down behind to prop_end (a sledge, a cart, a boat)"""
    st, d = NOW["st"], NOW["d"]
    f, b = _hands()
    fr = AC.frame(d, st)
    w = d.get("wide", 1)
    x = AC.to_fig([0, .5], fr)[0]
    end = _end([x + 1.9, .35])
    s = 1 if end[0] > x else -1                                   # the side the load is on
    S = [np.array(AC.to_fig((s * q[0], q[1]), fr)) for q in ((.02 * w, .575), (.13 * w, .565), (.195 * w, .49))]
    up, low = sorted((f, b), key=lambda h: -h[1])
    v = (low - up) / (np.hypot(*(low - up)) + 1e-9)
    near = spl([low + v * .05 + [-s * .02, -.15], low + v * .06, low, up, *S], 40)
    _rope(P, np.vstack([near, _bow(S[-1], end, NOW["st"].get("prop_slack", .08))[1:]]))
    P.inked(ring(end[0] - s * .03, end[1] + .012, .036, .032, 16), "#b98f4e", .011)


def chainline(P, T):
    """a heavy chain through both hands, like ropeline; prop_run (metres) lets the links run through the hands"""
    f, b = _hands()
    s = 1 if f[0] >= b[0] else -1
    end = _end([f[0] + s * 1.3, f[1] - .05])
    loose, _ = _hang(b, side=-s, run=.34, away=.24)
    pts = np.vstack([_bow(end, f, NOW["st"].get("prop_slack", .10)), _bow(f, b, .22)[1:], loose[::-1][1:]])
    _chain(P, pts, s0=0.0, phase=float(NOW["st"].get("prop_run", 0.0)) % .144)


def chainline1(P, T):
    """a heavy chain held by one hand: from the hand to prop_end"""
    f, _ = _hands()
    s = 1 if int(NOW["st"].get("prop_hand", 0)) == 0 else -1
    _chain(P, _bow(_end([f[0] + s * 1.0, .06]), f, NOW["st"].get("prop_slack", .20)), phase=float(NOW["st"].get("prop_run", 0.0)) % .144)


# ---------------------------------------------------------------- garden, farm and house


def _pole(P, T, a, b, w=.030, c="#b5793f", bend=0.0):
    """round wooden handle from height a to b"""
    q = T(PU.curve((0, a), (bend, (a + b) / 2), (0, b), 16))
    P.line(q, w + .024, INK)
    P.line(q, w, c)
    P.line(T(PU.curve((-w * .22, a + .03), (bend - w * .22, (a + b) / 2), (-w * .22, b - .03), 14)), w * .24, PU.shade(c, 1.45), a=.9)


def _run(P, q, w, c, ink=.024, w1=None):
    """a coloured line with an ink edge"""
    P.line(q, w + ink, INK, None if w1 is None else w1 + ink)
    P.line(q, w, c, w1)


def axe(P, T):
    """felling axe, .98 m; the blade leads when it is swung"""
    _pole(P, T, -.16, .84, .032, "#c08544", .02)
    q = np.vstack([PU.spl([(-.075, .80), (-.070, .68)], 4), PU.spl([(-.070, .68), (.05, .68), (.14, .635), (.205, .56)], 14),
                   PU.spl([(.205, .56), (.245, .72), (.205, .90)], 14), PU.spl([(.205, .90), (.13, .83), (.05, .795), (-.075, .80)], 14)])
    P.inked(T(q), "#8b97a8", .015)
    e = np.vstack([PU.spl([(.205, .56), (.245, .72), (.205, .90)], 14), PU.spl([(.165, .855), (.195, .72), (.165, .60)], 14)])
    P.fill(T(e), "#eef3f9")
    P.line(T([(-.045, .775), (.06, .770)]), .010, "#c9d3e0", .004)


def rake(P, T):
    """leaf rake, 1.45 m, a fan of springy tines"""
    _pole(P, T, -.42, .72, .028, "#c08544")
    for u in np.linspace(-1, 1, 7):
        q = T(PU.spl([(0, .70), (u * .10, .84), (u * .215, 1.00), (u * .200 + .012, 1.055)], 16))
        _run(P, q, .014, "#e8a02c", .020, .010)
    _run(P, T(PU.curve((-.135, .895), (0, .935), (.135, .895), 12)), .016, "#c8352b", .020)
    P.inked(T([(-.036, .66), (.036, .66), (.050, .78), (-.050, .78)]), "#c8352b", .012)


def hoe(P, T):
    """garden hoe, 1.35 m"""
    _pole(P, T, -.40, .90, .028, "#b5793f")
    _run(P, T(PU.curve((0, .86), (.0, .98), (.075, .955), 10)), .020, "#6f7888", .022)
    P.inked(T([(.050, .99), (.082, 1.00), (.150, .82), (.105, .80)]), "#aab4c2", .013)


def spade(P, T):
    """garden spade with a flat blade and a D grip, 1.15 m"""
    _pole(P, T, -.24, .66, .032, "#c08544")
    g = T(PU.ring(0, -.29, .075, .055, 24, 3.0))
    _run(P, np.vstack([g, g[:2]]), .022, "#c8352b", .024)
    P.inked(T(np.vstack([[(-.095, .62), (.095, .62)], PU.spl([(.100, .64), (.098, .84), (.075, .92)], 10), PU.spl([(.075, .92), (0, .945), (-.075, .92)], 8), PU.spl([(-.075, .92), (-.098, .84), (-.100, .64)], 10)])), "#9aa6b5", .014)
    P.line(T([(0, .64), (0, .80)]), .014, "#5d6878", .004)
    P.line(T([(-.066, .66), (-.066, .86)]), .010, "#e9f0f8", .003)


def _heap(P, T, y0, cs):
    q = np.vstack([PU.spl([(-.135, y0 - .01), (-.120, y0 + .09), (-.055, y0 + .135), (.015, y0 + .165), (.085, y0 + .115), (.135, y0 + .02)], 22), PU.spl([(.135, y0 + .02), (.06, y0 - .045), (-.06, y0 - .050), (-.135, y0 - .01)], 14)])
    P.inked(T(q), cs[0], .013)
    r = np.random.default_rng(4)
    for i in range(13):
        x, y, a = r.uniform(-.09, .09), y0 + r.uniform(-.01, .10), r.uniform(-1, 1)
        P.fill(T(PU.rot(PU.ring(x, y, .028, .011, 10, 3), a, (x, y))), cs[1 + i % (len(cs) - 1)], k=T(q))


def shovel_mulch(P, T):
    """the built-in shovel with a heap of bark mulch on the blade"""
    PU.TOOLS["shovel"](P, T)
    _heap(P, T, .82, ("#7a4a2c", "#a8683a", "#5a3420", "#c08248"))


def shovel_earth(P, T):
    PU.TOOLS["shovel"](P, T)
    _heap(P, T, .82, ("#6a4632", "#85593c", "#4c3024", "#9a6c48"))


def maul(P, T):
    """big wooden mallet for posts, 1.0 m"""
    _pole(P, T, -.16, .80, .034, "#c08544")
    P.inked(T(PU.ring(0, .84, .175, .098, 40, 4.5)), "#a8713a", .015)
    for sd in (-1, 1):
        P.line(T([(sd * .105, .752), (sd * .105, .928)]), .026, "#6f7888")
        P.line(T([(sd * .124, .756), (sd * .124, .924)]), .006, INK)
        P.line(T([(sd * .086, .752), (sd * .086, .928)]), .006, INK)
    P.line(T([(-.05, .905), (.06, .905)]), .012, "#d9a868", .005)


def stick(P, T):
    """a crooked branch as tall as a chest, tip 1.12 m below the hand: a walking stick, or it draws a line in the earth"""
    q = T(PU.spl([(.03, .30), (-.012, .12), (.012, -.10), (-.018, -.42), (.016, -.78), (.0, -1.12)], 44))
    k = T(PU.spl([(-.004, .10), (-.050, .19), (-.058, .26)], 10))
    P.line(k, .052, INK, .032)
    P.line(q, .066, INK, .038)
    P.line(k, .030, "#8a5a34", .012)
    P.line(q, .042, "#9a663a", .016)
    P.line(T(PU.spl([(.018, .27), (-.020, .12), (.002, -.10), (-.026, -.42), (.008, -.70)], 30)), .010, "#cf9a62", .003)
    for y in (-.24, -.60):
        P.line(T(PU.ring(.002 if y > -.5 else .004, y, .013, .017, 10)), .007, "#4a2c1a")


def paintbrush(P, T):
    """broad flat brush, bristles down, wet with white paint"""
    P.inked(T(np.vstack([PU.spl([(-.030, -.09), (-.018, .02), (-.026, .12), (0, .165)], 14), PU.spl([(0, .165), (.026, .12), (.018, .02), (.030, -.09)], 14)])), "#e0a02a", .012)
    P.inked(T([(-.070, -.155), (.070, -.155), (.064, -.085), (-.064, -.085)]), "#aab4c2", .011)
    P.inked(T(np.vstack([[(-.068, -.155), (.068, -.155)], PU.spl([(.074, -.24), (.040, -.292), (0, -.275), (-.040, -.296), (-.074, -.24)], 16)])), "#c98d4a", .012)
    w = T(np.vstack([PU.spl([(-.071, -.215), (-.03, -.200), (.02, -.222), (.071, -.205)], 14), PU.spl([(.074, -.24), (.040, -.292), (0, -.275), (-.040, -.296), (-.074, -.24)], 16)]))
    P.fill(w, "#fffdf6")
    for x in (-.034, .004, .038):
        P.line(T([(x, -.165), (x * 1.05, -.205)]), .006, "#8a5a2c", .003)
    P.line(T([(-.050, -.145), (-.050, -.098)]), .010, "#eef3f9", .005)


def paintpot(P, T):
    """tin of white paint hanging from its wire handle"""
    P.line(T(PU.spl([(-.115, -.150), (-.075, -.03), (0, .0), (.075, -.03), (.115, -.150)], 22)), .013)
    P.inked(T([(-.120, -.150), (.120, -.150), (.104, -.370), (-.104, -.370)]), "#4f8fb8", .014)
    P.fill(T([(-.114, -.235), (.114, -.235), (.108, -.305), (-.108, -.305)]), "#fff3d8")
    P.inked(T(PU.ring(0, -.150, .120, .030, 34)), "#c9d3e0", .011)
    P.fill(T(PU.ring(0, -.150, .098, .021, 30)), "#fffdf6")
    P.inked(T(np.vstack([PU.spl([(.030, -.165), (.034, -.255), (.050, -.272), (.066, -.250), (.068, -.215), (.084, -.200), (.092, -.160)], 26), [(.06, -.172)]])), "#fffdf6", .007)
    P.line(T([(-.090, -.18), (-.082, -.345)]), .010, "#bfe0f2", .004)


def _sheet(P, T, x0, y0, w, h, seal=True):
    """a stiff sheet that rolls itself up again at both ends; blank, with a red wax seal"""
    c, lo = "#fff4d6", "#dcc79a"
    x1, y1 = x0 + w, y0 + h
    P.inked(T(np.vstack([PU.curve((x0, y0), (x0 + .018, (y0 + y1) / 2), (x0 - .006, y1), 12), PU.curve((x1 - .006, y1), (x1 + .018, (y0 + y1) / 2), (x1, y0), 12)])), c, .012, l=[*(float(v) for v in T([(x0, y1)])[0]), *(float(v) for v in T([(x1, y0)])[0]), "#efdcae"])
    for k in (.30, .42, .54, .66):                                # faint pen strokes, never letters
        P.line(T(PU.spl([(x0 + .045 + u * (w - .10), y1 - k * h + .006 * math.sin(u * 19 + k * 40)) for u in np.linspace(0, .62 if k > .6 else 1, 14)], 34)), .0065, "#a58a62", .003)
    for y, up in ((y1, 1), (y0, -1)):                             # the rolls
        r = .027
        P.inked(T(np.vstack([PU.spl([(x0 - .022, y - r), (x0 - .034, y), (x0 - .022, y + r)], 8), PU.spl([(x1 + .016, y + r), (x1 + .028, y), (x1 + .016, y - r)], 8)])), PU.shade(c, .97), .011)
        P.fill(T([(x0 - .020, y - r), (x1 + .014, y - r), (x1 + .018, y - r * .35), (x0 - .026, y - r * .35)]), lo)
        s = T(PU.ring(x1 + .012, y, .013, r * .72, 14))
        P.line(np.vstack([s, s[:2]]), .007)
    if seal:
        x, y = x1 - .062, y0 + .075
        P.inked(T(np.array([(x + math.cos(a) * .034 * (1 + .10 * math.sin(a * 6)), y + math.sin(a) * .034 * (1 + .10 * math.sin(a * 6))) for a in np.linspace(0, 2 * math.pi, 30, endpoint=False)])), "#c8302b", .008)
        P.fill(T(PU.ring(x - .004, y + .004, .016, .016, 14)), "#e8604f")


def paper(P, T):
    """a stiff sheet, .32 x .40 m, held by its lower edge"""
    _sheet(P, T, -.10, .01, .30, .38)


def paper_roll(P, T):
    """the sheet rolled up, with a red ribbon"""
    P.inked(T([(-.040, -.13), (.040, -.13), (.040, .25), (-.040, .25)]), "#fff4d6", .012)
    P.fill(T([(.012, -.13), (.040, -.13), (.040, .25), (.012, .25)]), "#dcc79a")
    P.line(T([(-.018, -.11), (-.018, .23)]), .010, "#ffffff", .006)
    P.inked(T(PU.ring(0, .25, .041, .015, 18)), "#efdcae", .009)
    P.line(T(PU.ring(.002, .25, .020, .007, 14)), .006)
    P.inked(T([(-.043, .075), (.043, .075), (.043, .115), (-.043, .115)]), "#d8342b", .008)
    P.inked(T([(.010, .08), (.050, -.01), (.020, .0), (.004, -.02)]), "#d8342b", .007)


def quill(P, T):
    """a big white goose feather with a dark nib"""
    a = np.array([(-.055, -.115), (.02, .02), (.115, .17), (.235, .365)])
    m = PU.spl(a, 30)
    d = np.gradient(m, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
    u = np.linspace(0, 1, 30)
    w = np.where(u < .30, 0, np.sin(np.clip((u - .30) / .70, 0, 1) ** .8 * math.pi) ** .7) * .062
    q = np.vstack([m[8:] + n[8:] * w[8:, None], (m[8:] - n[8:] * w[8:, None] * .72)[::-1]])
    P.inked(T(q), "#fffdf6", .012, l=[*(float(v) for v in T([m[15] + n[15] * .05])[0]), *(float(v) for v in T([m[15] - n[15] * .05])[0]), "#cfd6ee"])
    for i in (12, 16, 20, 24):
        P.line(T([m[i], m[i - 2] + n[i] * w[i] * .9]), .006, "#9aa3c4", .002)
        P.line(T([m[i], m[i - 2] - n[i] * w[i] * .62]), .006, "#9aa3c4", .002)
    P.line(T(m), .017, INK, .006)
    P.line(T(m[4:27]), .007, "#f1dca8", .003)
    P.line(T(m[:5]), .020, INK, .012)


def clawhammer(P, T):
    """hand hammer with a claw, head up"""
    _pole(P, T, -.11, .28, .028, "#c08544")
    P.inked(T(np.vstack([[(.155, .245), (.155, .355), (.095, .345), (.040, .350)], PU.spl([(.040, .350), (-.055, .350), (-.150, .262)], 10), PU.spl([(-.150, .262), (-.075, .285), (-.035, .262)], 8), [(.040, .262), (.095, .262)]])), "#7d8899", .014)
    P.line(T([(-.03, .333), (.135, .338)]), .012, "#c9d3e0", .005)


def moneybag(P, T):
    """small leather bag of coins, held by its neck"""
    P.inked(T(PU.spl([(-.030, .012), (-.072, .060), (-.030, .052), (0, .078), (.032, .052), (.070, .062), (.030, .012)], 24)), "#b9824a", .011)
    q = np.vstack([PU.spl([(-.030, .0), (-.115, -.085), (-.140, -.185), (-.085, -.262), (0, -.272), (.088, -.260), (.140, -.180), (.112, -.082), (.030, .0)], 50)])
    P.inked(T(q), "#c08a4e", .014, l=[*(float(v) for v in T([(-.09, -.06)])[0]), *(float(v) for v in T([(.12, -.25)])[0]), "#7e5028"])
    P.inked(T(PU.ring(-.004, -.155, .058, .058, 28)), "#f3c23c", .010)
    P.line(T(PU.ring(-.004, -.155, .037, .037, 24)), .007, "#b57f1c")
    P.line(T(PU.curve((-.036, -.125), (-.030, -.110), (-.014, -.106), 8)), .009, "#fff3b0", .004)
    for x in (-.085, .085):
        P.line(T(PU.curve((x * .28, -.02), (x * .8, -.07), (x, -.12), 10)), .008, "#7e5028", .003)
    _run(P, T([(-.036, .004), (.036, .004)]), .016, "#e8dcc0", .016)


def wateringcan(P, T):
    """tin can with a long spout; tip it with prop_ang -35 to pour"""
    P.line(T(PU.spl([(-.115, -.16), (-.105, -.02), (-.01, .005), (.085, -.02), (.105, -.13)], 22)), .040, INK)
    P.line(T(PU.spl([(-.115, -.16), (-.105, -.02), (-.01, .005), (.085, -.02), (.105, -.13)], 22)), .018, "#2f8a7a")
    P.inked(T([(.095, -.335), (.105, -.245), (.262, -.075), (.292, -.105)]), "#2f9a86", .012)
    P.inked(T([(.238, -.052), (.258, -.034), (.330, -.108), (.310, -.128)]), "#f3c23c", .011)
    P.inked(T([(-.125, -.150), (.110, -.150), (.128, -.375), (-.143, -.375)]), "#36ad96", .014, l=[*(float(v) for v in T([(-.12, -.2)])[0]), *(float(v) for v in T([(.13, -.35)])[0]), "#1f7466"])
    P.inked(T(PU.ring(-.007, -.150, .118, .026, 30)), "#1f6a5e", .010)
    P.line(T([(-.134, -.255), (.119, -.255)]), .012, "#1f7466")
    P.line(T([(-.098, -.185), (-.108, -.340)]), .014, "#c4f0e4", .005)


def _acorn(P, T, o, s=1.0, a=0.0):
    f = lambda p: T(PU.rot(np.asarray(p, float) * s, a) + o)
    n = np.vstack([PU.spl([(-.056, .02), (-.056, -.030), (-.030, -.072), (0, -.092)], 18), PU.spl([(0, -.092), (.030, -.072), (.056, -.030), (.056, .02)], 18)])
    P.inked(f(n), "#e39a35", .012, l=[*(float(v) for v in f([(-.04, 0)])[0]), *(float(v) for v in f([(.052, -.05)])[0]), "#a5601c"])
    P.line(f(PU.curve((-.030, .0), (-.034, -.030), (-.016, -.058), 10)), .013 * s, "#ffe2a0", .004)
    c = np.vstack([PU.spl([(-.070, .012), (-.066, .046), (-.030, .072), (0, .077), (.030, .072), (.066, .046), (.070, .012)], 28), PU.spl([(.070, .012), (.035, -.004), (0, -.008), (-.035, -.004), (-.070, .012)], 14)])
    P.inked(f(c), "#8a5a30", .012)
    for i in range(3):
        for u in np.linspace(-.8, .8, 6 - i):
            P.line(f(PU.curve((u * .066 - .008, .020 + i * .019), (u * .066, .011 + i * .019), (u * .066 + .008, .020 + i * .019), 6)), .006 * s, "#4c2e18", .003)
    P.line(f(PU.curve((0, .074), (.002, .094), (.016, .106), 8)), .022 * s, INK, .018)
    P.line(f(PU.curve((0, .074), (.002, .094), (.014, .103), 8)), .009 * s, "#a8743e")


def acorn(P, T):
    """one acorn between the fingers, .20 m with its stalk (about eight times life size, so a phone shows it)"""
    _acorn(P, T, np.array([.0, .118]))


def acorn_twig(P, T):
    """the same acorn on a twig with one oak leaf"""
    q = np.array([(0, 0), (.026, .055), (.074, .050), (.066, .105), (.118, .112), (.098, .165), (.142, .190), (.106, .226), (.118, .272), (.064, .268), (.030, .316), (-.004, .268), (-.058, .262), (-.040, .214), (-.082, .176), (-.034, .152), (-.052, .098), (-.006, .096), (-.020, .044)])
    L = lambda p: T(PU.rot(np.asarray(p, float) * .92, -.75) + [.02, .06])
    P.inked(L(PU.spl(np.vstack([q, q[:1]]), 110)), "#5fa83a", .012, l=[*(float(v) for v in L([(-.05, .25)])[0]), *(float(v) for v in L([(.10, .08)])[0]), "#3a7a2a"])
    P.line(L([(0, 0), (.022, .15), (.030, .30)]), .009, "#cfe88a", .003)
    for a, b in (((.010, .09), (.060, .115)), ((.018, .15), (.088, .19)), ((.012, .11), (-.030, .13)), ((.022, .19), (-.040, .215))):
        P.line(L([a, b]), .006, "#cfe88a", .002)
    P.line(T(PU.curve((-.02, -.05), (.0, .02), (.02, .07), 8)), .020, INK, .014)
    _acorn(P, T, np.array([-.055, .075]), .92, .35)


def rope_end(P, T):
    """thick rope: runs up through the fist and hangs down .55 m to a frayed end"""
    q = T(PU.spl([(.012, .085), (0, 0), (-.030, -.17), (.018, -.36), (-.012, -.50)], 40))
    P.line(q, .058, INK)
    P.line(q, .036, "#dcb266")
    d = np.gradient(q, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
    for i in range(2, 38, 3):
        P.line([q[i] + n[i] * .017, q[i + 1] - n[i] * .017], .008, "#8f6528")
    for u in (-.040, -.015, .012, .038):
        P.line(T(PU.curve((-.012 + u * .3, -.50), (-.012 + u, -.545), (-.012 + u * 1.5, -.600), 8)), .024, INK, .010)
        P.line(T(PU.curve((-.012 + u * .3, -.50), (-.012 + u, -.545), (-.012 + u * 1.5, -.592), 8)), .010, "#f0d08c", .004)
    _run(P, T([(-.038, -.485), (.014, -.492)]), .018, "#c8352b", .014)


def chain_end(P, T):
    """an iron hook above the fist and five links hanging below it"""
    h = T(PU.spl([(0, .02), (.0, .10), (.030, .165), (.080, .155), (.088, .105), (.062, .082)], 26))
    P.line(h, .044, INK, .028)
    P.line(h, .022, "#7a5a4c", .010)
    for i in range(5):
        x, y = .020 * math.sin(i * 1.1), -.058 - i * .088
        if i % 2:
            _run(P, T([(x, y + .046), (x, y - .046)]), .018, "#8f6a56", .020)
        else:
            g = T(PU.ring(x, y, .032, .056, 22, 2.6))
            P.line(np.vstack([g, g[:2]]), .032, INK)
            P.line(np.vstack([g, g[:2]]), .014, "#7a5a4c")


def book(P, T):
    """thick book, shut, .34 x .42 m, spine to the left; held at its lower edge"""
    x0, x1, y0, y1 = -.15, .17, -.02, .38
    P.inked(T([(x0, y0 - .012), (x1 + .010, y0 - .012), (x1 + .034, y0 + .030), (x1 + .034, y1 + .030), (x0 + .040, y1 + .036), (x0, y1)]), "#efe0b8", .014)
    for k in (.010, .020):
        P.line(T([(x1 + k, y0 + k), (x1 + k, y1 + k)]), .004, "#a8925c")
    P.inked(T([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), "#8e2f34", .012, l=[*(float(v) for v in T([(x0, y1)])[0]), *(float(v) for v in T([(x1, y0)])[0]), "#5e1c26"])
    P.fill(T([(x0, y0), (x0 + .058, y0), (x0 + .058, y1), (x0, y1)]), "#6e2029")
    P.line(T([(x0 + .058, y0), (x0 + .058, y1)]), .008)
    for y in (.06, .30):
        P.line(T([(x0, y), (x0 + .058, y)]), .018, "#e2b23c")
    g = T([(x0 + .092, y0 + .045), (x1 - .036, y0 + .045), (x1 - .036, y1 - .045), (x0 + .092, y1 - .045), (x0 + .092, y0 + .045)])
    for a, b in zip(g, g[1:]):
        P.line([a, b], .008, "#e2b23c")
    P.inked(T(PU.ring(.042, .18, .040, .052, 24)), "#e2b23c", .007)


def book_open(P, T):
    """the same book open, seen from the front: two thick wings of blank pages, .62 m wide"""
    P.inked(T(np.vstack([PU.spl([(-.33, .245), (-.31, .0), (0, -.045)], 12), PU.spl([(0, -.045), (.31, .0), (.33, .245)], 12), PU.spl([(.33, .245), (.16, .275), (0, .225), (-.16, .275), (-.33, .245)], 22)])), "#8e2f34", .014)
    for sd in (-1, 1):
        q = np.vstack([PU.spl([(0, -.010), (sd * .14, .050), (sd * .290, .030)], 14), PU.spl([(sd * .305, .245), (sd * .15, .290), (0, .225)], 14)])
        P.inked(T(q), "#fff6dc", .010, l=[*(float(v) for v in T([(sd * .20, .2)])[0]), *(float(v) for v in T([(0, .1)])[0]), "#d9c292"])
        for k in range(4):
            u = np.linspace(.055, .255 if k < 3 else .17, 12)
            P.line(T(np.stack([sd * u, .195 - k * .040 + .050 * np.sin(u * 10.5) * .8 + .003 * np.sin(u * 160)], 1)), .006, "#a58a62", .004)
    P.line(T([(0, .225), (0, -.030)]), .012)
    P.line(T(PU.spl([(.02, .22), (.030, .05), (.040, -.10)], 10)), .020, "#d8342b", .024)


def hat(P, T):
    """the person's own hat, held by the brim on the side of the hand; without a hat of their own it is a straw hat"""
    d = dict(NOW.get("hat") or {})
    if not d.get("hat"):
        d.update(hat=d.get("hat_held", "straw"), hat_c=d.get("hat_held_c", "#f0c95a"), band_c="#c8352b")
    Q = PU.Pen()
    WR.hat(Q, dict(d, hat_tilt=0), "front", d.get("seed", 1), 0, None, NOW["G"])
    q = np.vstack([np.asarray(s["p"]) for s in Q.o])
    sd = 1 if not NOW["st"].get("prop_hand", 0) else -1
    edge = float(np.percentile(q[:, 0], 97) if sd > 0 else np.percentile(q[:, 0], 3))
    low = q[np.abs(q[:, 0] - edge) < .06]
    o = np.array([edge * .93, float(low[:, 1].mean())])
    PU._map(Q.o, lambda p: T(np.asarray(p) - o))
    P.o += Q.o


def paper_lantern(P, T):
    """a paper lantern on a short stick, hanging in front of the hand"""
    P.line(T([(-.04, 0), (.20, .05)]), .030, INK)
    P.line(T([(-.04, 0), (.20, .05)]), .014, "#8a5f30")
    P.line(T([(.19, .05), (.19, -.06)]), .010, INK)
    P.inked(T(ring(.19, -.19, .095, .125, 30, 2.4)), "#ffe2a0", .012)
    P.fill(T(ring(.185, -.20, .050, .075, 20)), "#fff6d8")
    for y in (-.13, -.19, -.25):
        P.line(T([(.10, y), (.28, y)]), .006, "#c98a3a")
    for y in (-.065, -.315):
        P.line(T([(.14, y), (.24, y)]), .026, "#5a3a26")


def straw_bale(P, T):
    """a corded straw bale in both arms (use the pose carry)"""
    P.inked(T(ring(-.10, .12, .34, .20, 40, 3.4)), "#e3bf6c", .018)
    P.line(T([(-.34, .245), (.14, .245)]), .022, "#f6dc98", .008)
    for x in (-.30, -.10, .10):
        P.line(T([(x, -.06), (x + .015, .12), (x, .30)]), .022, "#9a7038")


def broom(P, T):
    """a straw broom, head down"""
    P.line(T([(0, .55), (0, -.55)]), .034, INK)
    P.line(T([(0, .55), (0, -.55)]), .016, "#b98a4a")
    P.inked(T([(-.05, -.50), (.05, -.50), (.17, -.86), (-.17, -.86)]), "#e0b85a", .016)
    for x in (-.08, 0, .08):
        P.line(T([(x * .5, -.54), (x * 1.5, -.84)]), .007, "#9a7430")
    P.line(T([(-.06, -.54), (.06, -.54)]), .022, "#7a2f2a")


def flat_brush(P, T):
    """a flat brush, bristles down"""
    P.line(T([(0, .10), (0, -.16)]), .030, INK)
    P.line(T([(0, .10), (0, -.16)]), .014, "#b98a4a")
    P.inked(T([(-.045, -.15), (.045, -.15), (.055, -.30), (-.055, -.30)]), "#8d8f99", .012)


def smith_hammer(P, T):
    """a smith's heavy hand hammer, head up"""
    P.line(T([(0, -.09), (0, .34)]), .036, INK)
    P.line(T([(0, -.09), (0, .34)]), .017, "#b98a4a")
    P.inked(T([(-.12, .29), (.12, .29), (.12, .43), (-.12, .43)]), "#6f7888", .015)
    P.line(T([(-.08, .40), (.08, .40)]), .012, "#a7b2c2")


# ---------------------------------------------------------------- what there is
NAILS = (.105, .078, .052, .028, .006)                           # plank_n0 .. plank_n4: how far the nail still stands out
def rifle_across(P, T):
    """a long rifle held across the body"""
    P.inked(T([(-.34, -.10), (-.33, .03), (-.10, .05), (.50, .045), (.50, 0), (-.02, -.015), (-.12, -.03)]), "#a4562a", .012)
    P.line(T([(-.30, .005), (-.10, .030), (.48, .030)]), .008, "#c9793f")
    P.line(T([(.0, .055), (.72, .05)]), .030, INK)
    P.line(T([(.0, .055), (.72, .05)]), .012, "#8a93a6")


def canteen(P, T):
    P.inked(T(ring(.02, -.06, .125, .125, 30)), "#4f7fb8", .014)
    P.fill(T(ring(-.02, -.02, .045, .035, 16)), "#8fb4dc")
    P.line(T([(-.085, -.12), (.125, -.12)]), .014, "#f4e2b4")
    P.inked(T([(-.01, .05), (.05, .05), (.05, .12), (-.01, .12)]), "#7d4d2b", .012)


def canteen_down(P, T):
    P.inked(T([(-.01, -.12), (.05, -.12), (.05, -.04), (-.01, -.04)]), "#cfd6de", .012)
    P.inked(T(ring(.02, .07, .125, .125, 30)), "#4f7fb8", .014)
    P.fill(T(ring(-.02, .11, .045, .035, 16)), "#8fb4dc")
    P.line(T([(-.085, .13), (.125, .13)]), .014, "#f4e2b4")


def sealed_order(P, T):
    """a folded paper with a red seal"""
    P.inked(T([(-.10, -.07), (.12, -.07), (.12, .10), (-.10, .10)]), "#fff3d0", .012)
    for y in (.05, .015, -.02):
        P.line(T([(-.07, y), (.08, y)]), .008, "#8a7a6a")
    P.inked(T(ring(.07, -.04, .024, .024, 14)), "#d8342b", .007)


ABOUT = {
    "rifle_across": "a long rifle held across the body, muzzle to the right (one hand draws it, the pose \"hold\" suits it)",
    "canteen": "a round blue water bottle; canteen_down is the same one upside down, for showing it is empty",
    "canteen_down": "the round water bottle upside down",
    "sealed_order": "a folded letter with a red seal, to be passed from hand to hand",
    # both hands: from the lower hand through the upper one
    "snowshovel": "both hands: wide snow shovel, empty blade", "snowshovel_full": "both hands: the same with a load of snow", "snowshovel_in": "both hands: its blade driven into loose snow",
    "snowshovel_bank": "both hands: its blade stuck in packed ice", "plank": "both hands: a timber board along the line between them", "plank_n0": "both hands: the board with a nail to drive in; plank_n1 .. plank_n4 = deeper with every blow",
    "spanner": "both hands: long wheel spanner", "rag": "both hands: a checked cloth between them, for wiping", "axe": "both hands: felling axe, .98 m, the blade leads the swing",
    "rake": "both hands: leaf rake, 1.45 m", "hoe": "both hands: garden hoe, 1.35 m", "spade": "both hands: garden spade with a D grip", "shovel_mulch": "both hands: shovel with a heap of bark",
    "shovel_earth": "both hands: shovel with a heap of earth", "maul": "both hands: big wooden mallet for posts", "chainarm": "both hands: an armful of heavy chain, its ends on the ground",
    "ropeline": "both hands: a rope from prop_end through both hands to the ground behind", "chainline": "both hands: the same with a heavy chain (prop_run lets it run through the hands)",
    "towrope": "both hands on the chest: a rope over the shoulder down to prop_end, for hauling a sledge or a boat",
    # one hand, the other hand needs a place of its own
    "weldkit": "torch in prop_hand, a hand mask in the other hand (raise that hand: it covers the face)", "weldkit_lit": "the same, the torch burning", "ladle_pan": "ladle in prop_hand, bowl down at 180; a steaming pan in the other hand",
    "boxcam": "box camera with a flash, lens to +x; the other hand goes under its front corner, .17 m further on", "roll_arm": "rolled paper clamped under the arm of prop_hand",
    # one hand
    "snowshovel1": "one hand at its top end, blade up; 180 = blade down", "spanner1": "one hand at its end, points up", "sigflag": "trail flag on a cane, points up, the cloth flutters", "hammer": "workshop hammer, head up",
    "paper_lantern": "a lit paper lantern on a stick", "straw_bale": "a corded straw bale in front of the body, pose carry", "broom": "straw broom, head down",
    "flat_brush": "flat brush, bristles down", "smith_hammer": "a smith's hammer, head up",
    "clawhammer": "claw hammer, head up", "lamp": "storm lamp, hangs from the hand", "magazine": "a magazine, blank cover", "pot": "cooking pot with a lid, hangs by its handle", "roll": "rolled paper with a ribbon, points up",
    "torch": "welding torch, points up; hose hangs", "torch_lit": "the same, burning", "straw": "a wheat straw, points up", "stool": "folded camp stool, held at its middle", "stool_open": "open camp stool, held by the seat, legs .40 m down",
    "handbag": "handbag, hangs", "thumb": "a thumb stuck out of the fist: up at 0 (thumbs up), down at 180", "chain": "end of a chain, hangs .45 m", "chainhook": "end of a chain with its hook, hangs .47 m",
    "ropeline1": "a rope from the hand to prop_end", "chainline1": "a heavy chain from the hand to prop_end", "rope_end": "end of a thick rope, hangs .55 m", "chain_end": "a hook above the fist, five links below",
    "stick": "crooked walking stick, tip 1.12 m below the hand", "paintbrush": "broad brush, bristles down", "paintpot": "tin of paint, hangs from its wire", "paper": "a stiff sheet with a red seal, stands up from the hand",
    "paper_roll": "the sheet rolled up with a ribbon, points up", "quill": "big white feather pen, nib down", "moneybag": "small leather bag of coins, hangs", "wateringcan": "watering can, spout to our right; -35 pours",
    "acorn": "one acorn between the fingers, drawn large", "acorn_twig": "the acorn on a twig with a leaf", "book": "thick book, shut, stands up from the hand", "book_open": "the book open, blank pages, .62 m wide; put both hands under it (pose \"onbook\")",
    "hat": "the person's own hat, off the head and held by its brim",
}
_f = globals()
PROPS = {k: _f[k] for k in ABOUT if k != "plank_n0"}
PROPS.update({"plank_n%d" % i: _nailed(h) for i, h in enumerate(NAILS)})
TWO = {k: PROPS[k] for k in ("snowshovel", "snowshovel_full", "snowshovel_in", "snowshovel_bank", "plank", *("plank_n%d" % i for i in range(5)), "spanner", "rag", "axe", "rake", "hoe", "spade", "shovel_mulch", "shovel_earth",
                             "maul", "chainarm", "ropeline", "chainline", "towrope")}
for k_ in ("axe", "rake", "hoe", "spade", "shovel_mulch", "shovel_earth", "maul", "snowshovel_full", "plank"):      # the same in one hand, held at the end of the handle
    PROPS.setdefault(k_ + "1", TWO[k_])
ONE = {k: f for k, f in PROPS.items() if k not in TWO}

POSES = {                                                         # where the hands go for these things and works: (right, left) in body units, as "pose": "raking"
    "sign": ((.42, .22), (.10, .16)), "drag": ((.30, .10), (-.34, .06)), "measure": ((.46, .36), (-.46, .36)),
    "gap": ((.30, .30), (-.30, .30)), "ask": ((.56, .42), (-.22, -.02)), "doff": ((.44, 1.12), (-.25, -.02)),
    "lift": ((.40, 1.12), (-.25, -.02)), "chest": ((.34, .12), (-.28, .10)), "raking": ((.42, .06), (.15, .40)), "wheel": ((.40, .40), (.18, .28)),
    "hook": ((.42, .16), (.24, -.02)), "level": ((.50, .62), (-.25, -.02)), "pail": ((.44, .08), (-.34, .04)),
    "fell_up": ((-.34, .94), (-.20, .66)), "fell_hit": ((.54, .42), (.28, .40)), "maul_up": ((.16, 1.06), (.0, .76)), "maul_hit": ((.50, .32), (.20, .36)),
    "mulch_in": ((.46, .00), (.15, .28)), "mulch_up": ((.50, .26), (.16, .22)), "mulch_out": ((.52, .10), (.17, .30)),
    "peek": ((.42, .56), (-.22, .10)), "onbook": ((.24, .16), (-.06, .12)),
}


# ---------------------------------------------------------------- how it joins the drawing (see "layers" in puppet.py)
def _wants(d, st):
    return bool(st.get("prop")) and not d.get("kind")


def _before(d, st):
    NOW.update(d=d, st=st, G=None, hat=d)
    names = st["prop"].split("+")
    if len(names) > 2 or (len(names) == 2 and any(k in PU.TOOLS for k in names)):
        raise SystemExit(f"nobody can hold {st['prop']}: two things at once are \"a+b\", and each of them must be a one-hand thing")
    if "hat" in names:                                            # the hat is in the hand, not on the head
        d = {k: v for k, v in d.items() if k != "hat"}
    if len(names) == 2:
        if names[1] not in PU.PROPS:
            raise SystemExit(f"nobody can hold a {names[1]}; there are: " + ", ".join(PU.PROPS))
        st = dict(st, prop=names[0], prop_b=names[1])
    NOW.update(st=st)
    return d, st


def _under(P, G):
    NOW["G"] = G


def _second(P, G, kind, hand):
    """the second of two things, in the other hand"""
    b = G.st.get("prop_b")
    if b:
        i = 1 - hand
        x, y = G.arms[i][2]
        NOW["st"] = dict(G.st, prop_hand=i, prop_ang=0)
        PU._prop(P, b, x, y, 0)
        NOW["st"] = G.st
        _fist(P, np.asarray(G.arms[i][2], float), G.lw)


HOOKS = dict(wants=_wants, before=_before, under=_under, prop=_second)
PU.PROPS.update({k: f for k, f in PROPS.items()})
PU.TOOLS.update(TWO)
for k_, v_ in POSES.items():
    PU.POSES.setdefault(k_, v_)
