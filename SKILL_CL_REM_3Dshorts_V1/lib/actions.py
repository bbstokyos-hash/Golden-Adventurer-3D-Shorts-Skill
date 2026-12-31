"""Ready movements for people, by name: {"do": "walk", "to": 1.4} in a person's "move" list (see takes.py).

In a plan   "move": [{"do": "walk", "to": 1.2}, {"do": "dig", "times": 2, "at": "L2:3"}, {"do": "wipe_brow"}]
  at        a cue or seconds from the start of the shot; without it a movement starts when the one before it ends. A negative number
            starts it before the shot, so the person is already in the middle of it on the first frame: {"do": "walk", "to": 1, "at": -0.5}
  side      "right" (as written) or "left": the same movement the other way round
  until     for movements that go on (rake, crank, talk ...): a cue or seconds; without it they go on to the end of the shot
  x, y      where the work is: metres to that side of the person, metres above the ground they stand on
  on        a point of the world [x, y, z] or of a moving part ["part", x, y, z]: the hand covers it in the picture, whatever the camera does
Movements join without a jump: each one starts from the pose the last one left. A tool is in the hand from the start of the shot.

A movement of your own, in a project's places.py (from actions import *):
    @move("bow", "bows to somebody")
    def bow(a, t, deep=.4):                   a = the Take (takes.py), t = its second; write keys, return the second it ends
        body(a, t, t + .25, "out", lean=deep, hip=[-.08, -.03])
        body(a, t + .5, t + .75, "back")      nothing named: back to standing straight
        return t + .75
Write every movement to the right; side="left" mirrors it. What makes it look right: wind up before every act, hit in 2 or 3 frames ("in"),
let the body run on 2 frames and settle ("back"), move hips and lean with every arm, mark the frame of each contact, never two equal repeats.
Known to it: a.c (the present value of every channel), a.len (length of the shot), a.d (the person's design), a.P(point, t) (world point -> stage point).
"""
import inspect
import math

import puppet as PU

MOVES = {}
VARY = (1.0, .84, 1.12, .92, 1.06, .88)                            # repeats are never equal
CARRY = dict(rh=[.30, .46], lh=[-.10, .22])                        # a long tool carried across the body
LONG = {"axe": .86, "maul": .80, "rake": 1.31, "hoe": 1.21, "spanner": .98}      # metres from the lower hand to the working end; other tools 1.0
FPS = 30


def move(name, text, tool=None, hand=0):
    """registers a movement; text = one line for the catalogue; tool = the name of the setting that says what is in the hand from the start, hand=1: in the left one"""
    def f(fn):
        def run(a, t, side="right", **o):
            sd = {"right": 1, "left": -1}.get(side, side)
            if sd not in (1, -1):
                raise SystemExit(f'"side" is "right" or "left", not {side!r}')
            return fn(a.side(sd), t, **o)
        run.fn, run.text, run.tool, run.hand = fn, text, tool, hand
        MOVES[name] = run
        return fn
    return f


def usage(name):
    """the settings of a movement with their defaults"""
    q = list(inspect.signature(MOVES[name].fn).parameters.values())[2:]
    return ", ".join([p.name if p.default is p.empty else f"{p.name}={p.default!r}" for p in q] + ["side='right'"])


def tool_of(name, q):
    """what a movement has in the hand from the start of the shot: (thing, both hands?) or None"""
    m = MOVES[name]
    if not m.tool:
        return None
    k = q.get(m.tool, inspect.signature(m.fn).parameters[m.tool].default)
    return DIG.get(k, (k,))[0] if name == "dig" else k


# ------------------------------------------------------------------ pieces the movements are made of
def body(a, t0, t1, ease="s", **o):
    """hips, lean, arch, head tilt, stretch and knees together; what is not named goes back to standing straight"""
    a.to(t0, t1, ease, **{**dict(hip=[0, 0], lean=0.0, arch=0.0, tilt=0.0, stretch=0.0, crouch=0.0), **o})


def step(a, t, foot, x, dur=.17, lift=.07, mark="step", gain=-15, y=None):
    """one foot is lifted and planted at stage x; returns the frame it lands on"""
    y = a.c["root"][1] if y is None else y
    x0, y0 = a.c[foot]
    a.to(t, t + dur * .55, "out", **{foot: [x0 + (x - x0) * .55, max(y, y0) + lift]}).to(t + dur * .55, t + dur, "in", **{foot: [x, y]})
    if mark:
        a.mark(t + dur, mark, x, y, gain=gain)
    return t + dur


def feet(a, t, wide=0.0, dur=.17):
    """puts the feet under the body again (wide = metres further apart), only when they are not there yet"""
    x, y = a.c["root"]
    for f, s in (("rf", 1), ("lf", -1)):
        q = x + s * (a.foot + wide)
        if abs(a.c[f][0] - q) > .03 or abs(a.c[f][1] - y) > .01:
            t = step(a, t, f, q, dur)
    a.key(t, knee=[1, -1], toe=[1, -1])
    return t


def hand(a, t0, t1, h, to, ease="s"):
    """a hand ("r" / "l") goes to a place and stays on it, whatever the body does: [stage x, height], a point of the world [x, y, z] or ["part", x, y, z]"""
    k, w, p = h + "k", h + "w", h + "t"
    if len(to) == 2:
        if a.c.get(p):
            a.key(t0, **{p: ""})
        if a.c[k] < .5:
            a.key(t0, **{w: to})
            a.to(t0, t1, ease, **{k: 1.0})
        else:
            a.to(t0, t1, ease, **{w: to})
    else:
        a.key(t0, **{p: list(to)})
        if a.c[k] < .5:
            a.to(t0, t1, ease, **{k: 1.0})


def free(a, t0, t1, ease="s", **o):
    """hands go to places on the body (rh=, lh= in body units) and let go of whatever they were on"""
    for h, v in o.items():
        a.to(t0, t1, ease, **{h: v})
        if a.c[h[0] + "k"] > 0:
            a.to(t0, t1, ease, **{h[0] + "k": 0.0})


def down(a, t0, t1, ease="s", also=()):
    """the hands go to the sides, or into the carrying pose of what they hold"""
    held = a.held()
    if len(held) == 2 and a.c["prop"] in PU.TOOLS:
        free(a, t0, t1, ease, **(CARRY if not a.c["prop_hand"] else dict(rh=[.10, .22], lh=[-.30, .46])))
        return
    for h, v in (("rh", .25), ("lh", -.25)):
        free(a, t0, t1, ease, **{h: [v * 1.2, .10] if h in held else [v, -.02]})


def rest(a, t0, t1=None, hands=True, look=True, ease="s"):
    """back to standing: body straight, feet under it, hands down, eyes to the front; returns the end"""
    t1 = t0 + .22 if t1 is None else t1
    body(a, t0, t1, ease)
    if hands:
        down(a, t0, t1, ease)
    if look:
        a.to(t0, t1, "s", look=[0, 0, 0])
    return max(t1, feet(a, t0))


def have(a, t, prop, hand_=0, ang=None):
    """makes sure this thing is in the hand"""
    if a.c["prop"] != prop:
        a.key(t, prop=prop)
    if a.c["prop_hand"] != hand_:
        a.key(t, prop_hand=hand_)
    if ang is not None and abs(a.c["prop_ang"] - ang) > .5:
        a.to(t, t + .12, "s", prop_ang=float(ang))


def end_of(a, until, t=0, most=60):
    """the second a movement that goes on has to stop"""
    return min(a.len + .3 if until is None else until, t + most)


def along(a, t0, t1, f, every=1):
    """writes keys frame by frame: f(t) gives the channels at that second"""
    n = int(round((t1 - t0) * FPS))
    for i in range(0, n + 1, every):
        a.key(t0 + i / FPS, "lin", **f(t0 + i / FPS))


def arc(p, r, deg):
    q = math.radians(deg)
    return [round(p[0] + r * math.cos(q), 4), round(p[1] + r * math.sin(q), 4)]


def base(a):
    return a.c["root"]


# ================================================================== getting about
@move("walk", "walks to a point on the stage line with planted feet")
def walk(a, t, to, per=.30, stride=.46, lean=.07, arms=.10, lift=.10, look=True):
    return a.walk(t, to, per=per, stride=stride, lean=lean, arms=arms, lift=lift, look=look, dust="step")


@move("run", "runs to a point; big steps, elbows bent")
def run(a, t, to, per=.17, stride=.75, lean=.18):
    return a.walk(t, to, per=per, stride=stride, lean=lean, arms=.20, lift=.17, bob=.055, up=.22, dust="step")


@move("creep", "sneaks to a point on bent knees, stops on the way and listens")
def creep(a, t, to, stops=1, per=.42):
    x0 = base(a)[0]
    sg = 1 if to >= x0 else -1
    a.to(t, t + .18, "out", crouch=.30)
    if not a.held():
        free(a, t, t + .2, rh=[.30 + .06 * sg, .40], lh=[-.30 + .06 * sg, .40])
    a.to(t, t + .15, look=[.6 * sg, .8 * sg, 0])
    for i in range(stops + 1):
        t = a.walk(t, x0 + (to - x0) * (i + 1) / (stops + 1), per=per, stride=.32, arms=0, lift=.15, lean=.10, look=False, dust=None)
        if i < stops:                                             # stands like a cat: down, eyes there and back
            t = max([t] + [a.tr[k][-1][0] for k in ("hip", "look") if a.tr.get(k)])         # the last step settles first
            a.to(t + .02, t + .12, "out", hip=[0, -.05], look=[-.6 * sg, -1.0 * sg, .1])
            a.to(t + .36, t + .48, "s", look=[.6 * sg, .9 * sg, .1])
            a.to(t + .5, t + .6, hip=[0, 0])
            t += .6
    a.to(t, t + .2, "s", crouch=0.0)
    down(a, t, t + .2)
    return t + .2


@move("step_back", "one or two steps away from that side, the eyes stay on it")
def step_back(a, t, dist=.35, face=None):
    x, y = base(a)
    if face:
        a.key(t, face=face)
    a.to(t, t + .10, "out", lean=-.12, hip=[-.05, -.03], look=[.6, .9, 0])
    t1 = step(a, t, "lf", x - dist - a.foot, .18, .08)
    a.to(t + .06, t1 + .14, "s", root=[x - dist, y])
    t2 = step(a, t1, "rf", x - dist + a.foot, .17, .06)
    body(a, t1, t2 + .08, "back")
    return t2 + .08


@move("turn", "turns on the spot with small steps: to = away, front, right or left")
def turn(a, t, to="away", dur=.36):
    x, y = base(a)
    away, look = {"away": (1.0, [.2, 0, 0]), "front": (0.0, [0, 0, 0]), "right": (0.0, [.95, 1.0, 0]), "left": (0.0, [-.95, -1.0, 0])}[to]
    a.to(t, t + dur * .6, "s", look=look if away else [look[0], look[1], 0])
    a.to(t + dur * .15, t + dur, "s", away=away)
    a.to(t, t + dur * .5, "out", hip=[.02, -.035]).to(t + dur * .5, t + dur, "back", hip=[0, 0])
    step(a, t, "rf", x + a.foot, dur * .45, .05)
    step(a, t + dur * .45, "lf", x - a.foot, dur * .45, .05)
    return t + dur


@move("climb", "climbs a ladder or rungs: hand and foot in turn; up = metres (minus goes down)")
def climb(a, t, up=1.12, rung=.28, per=.34, x=0.0, away=1):
    x0, y0 = base(a)
    X, n = x0 + x, max(1, int(round(abs(up) / rung)))
    s = up / n
    if away and a.c["away"] < .5:
        a.to(t, t + .14, away=1.0)
    hand(a, t, t + .14, "r", [X + .15, y0 + 1.42])
    hand(a, t, t + .14, "l", [X - .15, y0 + 1.42 - abs(s) / 2])
    t += .16
    for i in range(n):
        r = i % 2 == 0
        f, h, q = ("rf", "lw", 1) if r else ("lf", "rw", -1)
        y = y0 + s * (i + 1)
        a.to(t, t + per * .45, "out", **{h: [X - .15 * q, y + 1.42]})
        a.to(t, t + per * .5, "out", **{f: [X + .10 * q, y + .05]}).to(t + per * .5, t + per * .62, "in", **{f: [X + .10 * q, y]})
        a.mark(t + per * .62, "tap", X, y, gain=-15)
        a.to(t + per * .35, t + per, "s", root=[X, y], lean=.05 * q, hip=[.03 * q, 0])
        t += per
    t = step(a, t, "lf" if n % 2 else "rf", X - .10 if n % 2 else X + .10, .18, .05)
    body(a, t - .1, t + .08)
    return t + .08


@move("jump", "jumps for joy or to see better: dips, both feet leave the ground, lands soft")
def jump(a, t, times=1, h=.24, arms=True, face="laugh"):
    x, y = base(a)
    f = a.foot
    arms = arms and not a.held()
    if face:
        a.key(t + .06, face=face)
    for i in range(times):
        H = h * VARY[i % 6]
        body(a, t, t + .11, "out", hip=[0, -.14], stretch=-.05)                      # the dip
        if arms:
            free(a, t, t + .11, "out", rh=[.32, .30], lh=[-.32, .30])
            free(a, t + .11, t + .23, "out", rh=[.38, 1.02], lh=[-.38, 1.02])
        up, top, dn = t + .11, t + .11 + .34 * math.sqrt(H), t + .11 + .68 * math.sqrt(H)
        a.to(up, top, "out", root=[x, y + H], hip=[0, .02], stretch=.05, rf=[x + f + .05, y + H + .09], lf=[x - f - .05, y + H + .09])
        a.to(top, dn, "in", root=[x, y], stretch=.02, rf=[x + f + .02, y], lf=[x - f - .02, y])
        a.mark(dn, "step", x, y, gain=-9)
        a.to(dn, dn + .07, "out", hip=[0, -.12], stretch=-.05)                      # the landing squashes
        t = dn + .07
    body(a, t, t + .16, "back")
    if arms:
        down(a, t + .02, t + .24)
    return t + .20


@move("sit", "sits down on something behind: h = height of the seat in metres (0.1 = on the ground)")
def sit(a, t, h=.42):
    x, y = base(a)
    k = min(.97, max(0.0, (1 - h / (.72 * a.d.get("legs", 1))) / .8))
    busy = a.held()
    body(a, t, t + .16, "out", hip=[-.02, .015], lean=.10)
    if "rh" not in busy:
        free(a, t, t + .16, rh=[.30, .02])
    if "lh" not in busy:
        free(a, t, t + .16, lh=[-.30, .02])
    a.to(t + .14, t + .40, "in", sit=k, lean=.16)
    out = .20 if h < .25 else .10
    step(a, t + .20, "rf", x + a.foot + out, .16, .05, None)
    if h < .25:
        step(a, t + .24, "lf", x - a.foot - .16, .14, .05, None)
    a.mark(t + .40, "pat", x, h, gain=-14)
    a.to(t + .40, t + .48, "out", stretch=-.05).to(t + .48, t + .64, "back", stretch=0.0, lean=.0)
    free(a, t + .40, t + .60, **{q: [.20 if q == "rh" else -.20, .03] for q in ("rh", "lh") if q not in busy})
    return t + .64


@move("stand_up", "gets up from a seat, a knee or the ground")
def stand_up(a, t):
    low = max(a.c["sit"], -a.c["hip"][1] * 1.4)
    n = .18 + .16 * low
    body(a, t, t + .14, "out", lean=.20, hip=[a.c["hip"][0], a.c["hip"][1] - .02])   # the weight comes forward first
    x = base(a)[0]
    step(a, t + .02, "rf", x + a.foot, .14, .04, None)
    step(a, t + .10, "lf", x - a.foot, .14, .04, None)
    a.to(t + .14, t + .14 + n, "s", sit=0.0, hip=[0, .015], lean=.06, stretch=.03)
    a.key(t + .2, knee=[1, -1], toe=[1, -1])
    body(a, t + .14 + n, t + .30 + n, "back")
    down(a, t + .2, t + .28 + n)
    return t + .30 + n


def _knee(a, t, x, d=.26):
    """down on one knee, beside something on the right; returns the end"""
    y = base(a)[1]
    a.key(t, knee=[1, 1], toe=[1, 1])
    step(a, t, "rf", x + .24, .16, .06)
    a.to(t + .06, t + d, "in", hip=[-.03, -.33], lean=.14)
    a.to(t + .06, t + d, "s", lf=[x - .33, y + .02])
    a.mark(t + d, "step", x - .1, y, gain=-12)
    a.to(t + d, t + d + .10, "out", stretch=-.03).to(t + d + .10, t + d + .22, "s", stretch=0.0)
    return t + d + .12


@move("kneel", "goes down on one knee and stays there (stand_up ends it)")
def kneel(a, t):
    return _knee(a, t, base(a)[0])


@move("fall_back", "loses the ground under the feet and lands on the seat, away from that side")
def fall_back(a, t, face="shock"):
    x, y = base(a)
    a.key(t, face=face)
    busy = a.held()
    arms = {q: v for q, v in (("rh", [.50, .92]), ("lh", [-.50, .80])) if q not in busy}
    a.to(t, t + .12, "out", lean=-.26, hip=[-.04, .02], rf=[x + .34, y + .20], look=[.3, .4, -.3])
    free(a, t, t + .14, "out", **arms)
    a.key(t + .10, knee=[1, 1], toe=[1, 1])
    a.to(t + .10, t + .36, "in", root=[x - .24, y], sit=.93, lean=-.14)
    a.to(t + .12, t + .28, "out", rf=[x + .40, y + .34], lf=[x + .26, y + .26]).to(t + .28, t + .44, "in", rf=[x + .40, y + .04], lf=[x + .22, y + .03])
    a.mark(t + .36, "thud", x - .24, y)
    a.to(t + .36, t + .43, "out", stretch=-.09).to(t + .43, t + .60, "back", stretch=0.0, lean=-.04)
    free(a, t + .36, t + .54, **{q: [.34 if q == "rh" else -.34, .02] for q in arms})
    a.to(t + .62, t + .72, tilt=.12).to(t + .72, t + .84, tilt=-.10).to(t + .84, t + .95, tilt=0.0)
    return t + .95


@move("slip", "a foot shoots away, the arms swing, the balance comes back")
def slip(a, t, face="shock"):
    x, y = base(a)
    a.key(t + .02, face=face)
    a.mark(t, "slip", x + .3, y)
    a.to(t, t + .10, "out", rf=[x + .46, y + .10], hip=[-.10, -.10], lean=-.26, tilt=-.10)
    if not a.held():
        free(a, t, t + .12, "out", rh=[.54, .86], lh=[-.50, .30])
        free(a, t + .16, t + .30, "s", rh=[.46, .34], lh=[-.54, .84])
        free(a, t + .30, t + .44, "s", rh=[.48, .66], lh=[-.46, .48])
    a.to(t + .14, t + .28, "s", hip=[.08, -.12], lean=.24, tilt=.08)
    a.to(t + .12, t + .24, "in", rf=[x + .30, y])
    a.mark(t + .24, "stomp", x + .30, y)
    a.to(t + .28, t + .44, "s", hip=[-.03, -.08], lean=-.08, tilt=0.0)
    return rest(a, t + .46, t + .70, look=False)


# ================================================================== looking and feeling
@move("look", "looks to that side, eyes first, then the head and the shoulders; hold = seconds, back=False stays there")
def look(a, t, hold=.6, up=0.0, turn=.7, back=True, face=None):
    a.to(t, t + .07, "out", look=[a.c["look"][0], .9, up])                              # the eyes go first
    a.to(t + .06, t + .22, "s", look=[turn, .9, up], tilt=.05 - .12 * up)
    a.to(t + .10, t + .30, "back", lean=.05, hip=[.015, -.01])
    if face:
        a.key(t + .20, face=face)
    if not back:
        return t + .30
    e = t + .24 + hold
    a.to(e, e + .16, "s", look=[0, 0, 0], tilt=0.0, lean=0.0, hip=[0, 0])
    return e + .16


@move("look_around", "searches: one side, the other side, leaning after the eyes")
def look_around(a, t, until=None, per=.75):
    e = end_of(a, until, t, 1.7 if until is None else 60)
    i = 0
    while t < e - .1:
        s, p = (1, -1)[i % 2], per * VARY[i % 6]
        a.to(t, t + .20, "s", look=[.75 * s, 1.0 * s, (.15, -.2, .3)[i % 3]], tilt=.06 * s)
        a.to(t + .04, t + .30, "back", lean=.10 * s, hip=[.03 * s, -.02])
        t, i = t + p, i + 1
    a.to(t, t + .18, "s", look=[0, 0, 0], tilt=0.0, lean=0.0, hip=[0, 0])
    return t + .18


@move("double_take", "looks, looks away, and snaps back with wide eyes")
def double_take(a, t, face="shock"):
    a.to(t, t + .12, look=[.6, .8, 0])
    a.to(t + .26, t + .40, "s", look=[-.25, -.3, 0], tilt=-.04)
    a.to(t + .50, t + .58, "in", look=[-.35, -.4, 0], hip=[0, -.05], stretch=-.03)      # wind-up
    a.key(t + .60, face=face)
    a.to(t + .58, t + .67, "out", look=[.75, .9, 0], hip=[-.03, .02], stretch=.06, lean=-.12, tilt=-.08)
    if not a.held():
        free(a, t + .58, t + .68, "out", rh=[.42, .44], lh=[-.40, .40])
        down(a, t + .95, t + 1.15)
    body(a, t + .70, t + .92, "back", lean=.06)
    return t + 1.15


@move("point", "points to that side: winds up, the arm shoots out, two small jabs; up = metres higher than the shoulder")
def point(a, t, hold=.7, up=0.0, face=None):
    h = "rh"
    if face:
        a.key(t + .1, face=face)
    a.to(t, t + .13, "out", lean=-.08, hip=[-.04, -.03], look=[.5, .8, up])
    free(a, t, t + .13, "out", rh=[.33, .22])
    a.key(t + .10, finger=[0])
    y = .60 + up * .7
    free(a, t + .13, t + .22, "in", rh=[.74 - .25 * abs(up), y])
    a.to(t + .13, t + .22, "in", lean=.13, hip=[.06, -.03], look=[.65, 1.0, up])
    e = t + .22 + hold
    a.to(t + .22, t + .34, "back", lean=.09)
    q = t + .36
    while q < e - .22:
        a.to(q, q + .08, "out", **{h: [.68 - .25 * abs(up), y + .05]}).to(q + .08, q + .15, "in", **{h: [.75 - .25 * abs(up), y - .01]})
        q += .26
    a.key(e + .04, finger=[])
    body(a, e, e + .2)
    down(a, e, e + .2)
    return e + .2


@move("wave", "waves with the hand of that side, the shoulders go with it")
def wave(a, t, until=None, times=3, per=.30, face="happy"):
    e = end_of(a, until, t) if until is not None else t + .18 + times * per
    if face:
        a.key(t + .05, face=face)
    free(a, t, t + .18, "out", rh=[.50, .92])
    a.to(t, t + .18, "out", lean=-.05, hip=[-.02, 0], tilt=-.05)
    q, s = t + .18, 1
    while q < e - .02:
        a.to(q, q + per / 2, "s", rh=[.57 + .12 * s, .90 + .03 * (s < 0)], lean=.05 * s, tilt=.07 * s)
        q, s = q + per / 2, -s
    body(a, q, q + .22)
    down(a, q, q + .22)
    return q + .22


@move("cheer", "jumps with both arms up again and again; then it settles")
def cheer(a, t, until=None, times=3, h=.22, face="laugh"):
    if until is not None:
        times = max(1, int(round((until - t) / .52)))
    return jump(a, t, times, h, True, face)


@move("shrug", "shoulders up, hands out, head to one side")
def shrug(a, t, hold=.45, face="doubt"):
    if face:
        a.key(t + .05, face=face)
    body(a, t, t + .10, "out", hip=[0, -.04], stretch=-.03)
    k = {q: v for q, v in (("rh", [.44, .36]), ("lh", [-.44, .36])) if q not in a.held()}
    free(a, t + .06, t + .20, "back", **k)
    a.to(t + .10, t + .22, "back", hip=[0, .015], stretch=.05, tilt=.15)
    a.to(t + .10, t + .22, "s", look=[.12, .5, .5])
    a.to(t + .30, t + .42, tilt=.10).to(t + .42, t + .22 + hold, tilt=.14)
    return rest(a, t + .22 + hold, ease="back")


@move("flinch", "something hits or bangs on that side: head and arm away from it, a step back, then a look at it")
def flinch(a, t, hold=.35, face="shock"):
    x, y = base(a)
    a.key(t + .02, face=face)
    k = dict(rh=[.36, .92]) if "rh" not in a.held() else {}
    a.to(t + .02, t + .12, "out", hip=[-.08, -.05], lean=-.26, tilt=-.15, look=[-.45, -.5, -.2])
    if k:
        free(a, t + .02, t + .15, "s", **k)
    if "lh" not in a.held():
        free(a, t + .03, t + .15, "s", lh=[-.02, .34])
    step(a, t + .06, "lf", x - .38, .18, .08)
    a.to(t + .10, t + .30, "s", root=[x - .12, y])
    e = t + .24 + hold
    a.to(e - .1, e + .10, "s", look=[.55, .8, 0], tilt=.0)
    return rest(a, e, e + .30, look=False)


@move("cower", "ducks with both arms over the head and shakes")
def cower(a, t, until=None, hold=1.0, face="shock"):
    e = end_of(a, until, t) if until is not None else t + hold
    a.key(t + .02, face=face)
    body(a, t, t + .13, "out", crouch=.75, lean=-.08, tilt=-.10, stretch=-.05)
    free(a, t, t + .13, "out", rh=[.22, .98], lh=[-.22, .98])
    a.to(t, t + .13, look=[.25, .5, .5])
    q, s = t + .14, 1
    while q < e:
        a.to(q, q + .055, "lin", hip=[.012 * s, 0])
        q, s = q + .055, -s
    return rest(a, q, q + .28, look=False)


@move("laugh", "laughs with the whole body: back, belly, a slap on the thigh")
def laugh(a, t, until=None, hold=1.2):
    e = end_of(a, until, t) if until is not None else t + hold
    a.key(t, face="laugh")
    k = not a.held()
    if k:
        free(a, t, t + .16, rh=[.12, .22], lh=[-.12, .16])
    a.to(t, t + .16, "out", lean=-.14, tilt=-.12)
    q, i = t + .16, 0
    while q < e:
        fwd = (i // 4) % 2
        a.to(q, q + .07, "out", stretch=.03, hip=[.03 * fwd, .0]).to(q + .07, q + .15, "in", stretch=-.03, hip=[.03 * fwd, -.03])
        if i % 4 == 0 and i:
            a.to(q, q + .22, "s", lean=.22 if fwd else -.12, tilt=.10 if fwd else -.10)
            if fwd and k:
                free(a, q, q + .15, "in", rh=[.26, -.06])
                a.mark(q + .15, "pat", base(a)[0] + .2, .66)
        q, i = q + .15, i + 1
    return rest(a, q, q + .24)


@move("nod", "nods: down, up, a smaller one")
def nod(a, t, times=2):
    g = a.c["look"]
    for i in range(times):
        k = VARY[i % 6] * (1 if i == 0 else .7)
        a.to(t, t + .08, "out", look=[g[0], g[1], -.75 * k], hip=[0, -.045 * k], stretch=-.045 * k, tilt=.09 * k, lean=.05 * k).to(t + .08, t + .20, "s", look=[g[0], g[1], .15], hip=[0, 0], stretch=.01, tilt=-.02, lean=0.0)
        t += .22
    a.to(t, t + .06, look=list(g), tilt=0.0, stretch=0.0)
    return t


@move("shake_head", "says no with the head")
def shake_head(a, t, times=2, face="deadpan"):
    if face:
        a.key(t, face=face)
    for i in range(times * 2):
        s = 1 if i % 2 == 0 else -1
        a.to(t, t + .13, "s", look=[.62 * s, .3 * s, -.1], tilt=.05 * s, lean=.03 * s)
        t += .13
    a.to(t, t + .10, look=[0, 0, 0], tilt=0.0, lean=0.0)
    return t + .10


@move("wipe_brow", "the back of the hand goes across the brow, a breath out")
def wipe_brow(a, t, face="sad"):
    p = a.c["prop"]
    if p in PU.TOOLS and p + "1" in PU.PROPS and not a.c["prop_hand"]:                 # a long tool is stood on the ground; one hand keeps it
        x, y = base(a)
        L = LONG.get(p, 1.0)
        d = -math.degrees(math.asin(min(.97, .90 / L)))
        a.grip(t, (x - .08, y + .98), 31)
        a.to(t, t + .10, rk=1.0, lk=1.0)
        a.swing(t + .08, t + .34, (x - .16, y + .90), d, "s")
        a.to(t + .06, t + .34, "back", hip=[.0, -.04], lean=.06)
        a.mark(t + .34, "tap", x - .16 + L * math.cos(math.radians(d)), y)
        t += .38
        a.key(t, prop=p + "1", prop_hand=1, prop_ang=d - 90)
        a.to(t, t + .08, rk=0.0)
        a.key(t, rh=[.22, .30])
        e = wipe_brow(a, t, face) + .04
        a.key(e - .34, lk=1.0)
        a.grip(e - .02, (x - .16, y + .90), d)
        a.to(e - .16, e - .03, rk=1.0)
        a.key(e, prop=p, prop_hand=0)
        a.swing(e, e + .26, (x - .08, y + .98), 31, "s")
        return rest(a, e + .26, e + .4)
    a.key(t + .04, face=face)
    free(a, t, t + .09, "in", rh=[.42, .56])                                          # round the shoulder, never through it: the elbow would whip
    a.to(t + .09, t + .20, "out", rh=[-.05, .88])
    a.to(t, t + .18, "out", tilt=-.09, look=[.1, .2, -.4])
    a.to(t + .20, t + .42, "s", rh=[.18, .90], tilt=.08)
    a.mark(t + .22, "wipe", base(a)[0] + .05, 1.6, gain=-19) if a.c["snowed"] else None
    a.to(t + .22, t + .48, "s", hip=[.02, -.06], lean=.10)
    a.to(t + .42, t + .50, "in", rh=[.48, .66]).to(t + .50, t + .58, "out", rh=[.46, .26])                                       # and flicks it off
    a.mark(t + .5, "breath", base(a)[0], 1.45)
    if a.c["prop"] and a.c["prop_hand"] and a.c["lk"] > .5:       # leans on a tool: that hand stays there
        body(a, t + .60, t + .84)
        a.to(t + .6, t + .84, look=[0, 0, 0], rh=[.22, .30])
        return t + .84
    return rest(a, t + .60, t + .84)


@move("shiver", "freezes: arms round the body, small fast shakes, a hop from foot to foot")
def shiver(a, t, until=None, hold=1.4, face="worry"):
    e = end_of(a, until, t) if until is not None else t + hold
    x, y = base(a)
    a.key(t, face=face)
    if not a.held():
        free(a, t, t + .16, rh=[-.10, .40], lh=[.10, .34])
    body(a, t, t + .16, crouch=.12, stretch=-.03, arch=.03)
    q, i = t + .16, 0
    while q < e:
        s = 1 if i % 2 else -1
        a.to(q, q + .045, "lin", hip=[.009 * s + .02 * math.sin(i * .35), -.01], tilt=.018 * s)
        if i % 9 == 4 and q + .2 < e:
            f = ("rf", "lf")[(i // 9) % 2]
            step(a, q, f, x + (a.foot if f == "rf" else -a.foot), .16, .06, gain=-17)
        if i % 14 == 6:
            a.mark(q, "breath", x + .1, 1.42)
        q, i = q + .045, i + 1
    return rest(a, q, q + .24)


@move("stamp_feet", "knocks snow or mud off the boots")
def stamp_feet(a, t, times=4, per=.24):
    x, y = base(a)
    for i in range(times):
        f, s = (("rf", 1), ("lf", -1))[i % 2]
        a.to(t, t + per * .5, "out", **{f: [x + s * a.foot, y + .15 * VARY[i]]}, hip=[-.04 * s, .01], lean=-.05 * s)
        a.to(t + per * .5, t + per * .75, "in", **{f: [x + s * a.foot, y]}, hip=[0, -.04], lean=0.0)
        a.mark(t + per * .75, "stomp", x + s * a.foot, y)
        t += per
    a.to(t, t + .12, "back", hip=[0, 0])
    return t + .12


@move("think", "one hand at the chin, the other under the elbow, the eyes wander")
def think(a, t, until=None, hold=1.6, face="think"):
    e = end_of(a, until, t) if until is not None else t + hold
    a.key(t + .05, face=face)
    free(a, t, t + .22, "s", rh=[.10, .64])
    if "lh" not in a.held():
        free(a, t, t + .24, "s", lh=[.14, .28])
    body(a, t, t + .24, "back", hip=[-.03, -.01], lean=-.04, tilt=.07)
    q, i = t + .24, 0
    while q < e - .1:
        g = ([.25, .5, .7], [-.3, -.6, .5], [.1, .2, -.5])[i % 3]
        a.to(q, q + .18, "s", look=g, tilt=(.07, -.06, .10)[i % 3], hip=[(-.03, .03, 0)[i % 3], -.015], lean=(-.04, .04, .02)[i % 3])
        a.to(q + .2, q + .27, "s", rh=[.115, .60]).to(q + .27, q + .34, "s", rh=[.10, .64])      # taps the chin
        q, i = q + .62 * VARY[i % 6], i + 1
    return rest(a, max(q, t + .3))


@move("talk", "explains with the hands: open palm, count, press down; one beat for every phrase")
def talk(a, t, until=None, per=.46, face=None, to=.35):
    e = end_of(a, until, t)
    if face:
        a.key(t, face=face)
    a.to(t, t + .15, look=[to, to * 1.3, 0])
    B = [dict(rh=[.42, .40], lh=[-.24, .06], lean=.05), dict(rh=[.30, .22], lh=[-.40, .36], lean=-.04), dict(rh=[.36, .52], lh=[-.34, .48], lean=.03),
         dict(rh=[.40, .18], lh=[-.26, .14], lean=.07), dict(rh=[.22, .46], lh=[-.42, .20], lean=-.05), dict(rh=[.48, .34], lh=[-.18, .30], lean=.06)]
    i, busy = 0, a.held()
    while t < e - .12:
        q, p = B[(i * 5 + 1) % 6], per * VARY[i % 6]
        k = {h: q[h] for h in ("rh", "lh") if h not in busy}
        a.to(t, t + .09, "out", stretch=.015, hip=[-.4 * q["lean"], 0])
        free(a, t, t + .16, "back", **k)
        a.to(t + .06, t + .18, "back", lean=q["lean"], tilt=q["lean"] * 1.3)
        a.to(t + .09, t + .18, "in", hip=[.4 * q["lean"], -.03], stretch=0.0)
        if k and p > .40:                                          # a small second beat with the same hand
            h = "rh" if "rh" in k else "lh"
            a.to(t + .24, t + .30, "out", **{h: [k[h][0], k[h][1] + .05]}).to(t + .30, t + .36, "in", **{h: k[h]})
        t, i = t + p, i + 1
    return rest(a, t, look=False)


@move("shout", "calls to that side with the hands round the mouth, the body goes with every word")
def shout(a, t, until=None, times=2, face="shout"):
    e = end_of(a, until, t) if until is not None else t + .16 + times * .42
    a.key(t + .08, face=face)
    free(a, t, t + .16, "out", rh=[.30, .74], lh=[-.02, .70])
    a.to(t, t + .14, "out", look=[.6, .9, .1], lean=-.12, hip=[-.03, .0])
    q, i = t + .16, 0
    while q < e - .05:
        a.to(q, q + .09, "in", lean=.16, hip=[.05, -.04], stretch=.03).to(q + .22, q + .38, "s", lean=.02, hip=[0, 0], stretch=0.0)
        q, i = q + .42, i + 1
    return rest(a, q, look=False)


@move("clap", "claps the hands in front of the chest")
def clap(a, t, times=5, per=.22, face="happy"):
    if face:
        a.key(t, face=face)
    free(a, t, t + .12, "out", rh=[.24, .46], lh=[-.24, .44])
    t += .12
    for i in range(times):
        a.to(t, t + per * .4, "in", rh=[.045, .43], lh=[-.045, .43], hip=[0, -.02])
        a.mark(t + per * .4, "tap", base(a)[0], 1.15)
        a.to(t + per * .45, t + per, "out", rh=[.20 * VARY[i % 6], .47], lh=[-.20 * VARY[i % 6], .45], hip=[0, 0])
        t += per
    down(a, t, t + .2)
    return t + .2


@move("facepalm", "the hand slaps the face and slides down, the head sinks")
def facepalm(a, t, hold=.5, face="deadpan"):
    free(a, t, t + .14, "out", rh=[.42, .74])
    a.to(t, t + .14, "out", tilt=-.06, look=[0, 0, .2])
    free(a, t + .14, t + .21, "in", rh=[.03, .86])
    a.mark(t + .21, "pat", base(a)[0], 1.6)
    a.key(t + .20, face=face)
    a.to(t + .21, t + .34, "out", tilt=.12, lean=.08, look=[.05, 0, -.8], hip=[0, -.03])
    a.to(t + .34 + hold * .4, t + .34 + hold, "s", rh=[.05, .66])
    return rest(a, t + .34 + hold, look=True)


@move("salute", "a sharp salute")
def salute(a, t, hold=.5):
    body(a, t, t + .10, "out", hip=[0, -.03])
    free(a, t + .04, t + .16, "in", rh=[.23, .98])
    a.to(t + .10, t + .18, "back", stretch=.04, hip=[0, .01], tilt=-.03)
    free(a, t + .18 + hold, t + .28 + hold, "in", rh=[.25, -.02])
    return rest(a, t + .18 + hold)


@move("hands_on_hips", "stands with the hands on the hips, shifts the weight, looks about")
def hands_on_hips(a, t, until=None, face=None, look=.4):
    e = end_of(a, until, t)
    if face:
        a.key(t, face=face)
    k = {q: v for q, v in (("rh", [.24, .09]), ("lh", [-.24, .09])) if q not in a.held()}
    free(a, t, t + .2, "back", **k)
    a.key(t, bend=[1, 1])
    return wait(a, t + .2, e, look)


@move("wait", "stands and is alive: weight from foot to foot, a look, a breath, a tap of the foot")
def wait(a, t, until=None, look=.4):
    e = end_of(a, until, t)
    i = 0
    while t < e - .1:
        s, p = (1, -1, 1, -1)[i % 4], .80 * VARY[i % 6]
        a.to(t, t + p * .7, "s", hip=[.035 * s, -.018], lean=.035 * s)
        a.to(t + .12, t + .30, "s", look=[look * s * VARY[i % 6], look * 1.5 * s, (.0, .2, -.2)[i % 3]], tilt=.05 * s)
        if i % 3 == 1:
            f, x = ("rf", 1) if s < 0 else ("lf", -1)
            q = t + p * .72
            y = base(a)[1]
            a.to(q, q + .07, "out", **{f: [base(a)[0] + x * a.foot, y + .035]}).to(q + .07, q + .12, "in", **{f: [base(a)[0] + x * a.foot, y]})
        t, i = t + p, i + 1
    return t


# ================================================================== work with tools
DIG = {"snow": ("snowshovel", "snowshovel_full"), "earth": ("spade", "shovel_earth"), "mulch": ("spade", "shovel_mulch")}


@move("dig", "drives a shovel in, a boot on the blade, levers it out and throws the load; what = snow, earth or mulch; throw = behind or front", tool="what")
def dig(a, t, times=1, what="earth", throw="behind", x=.95):
    empty, full = DIG[what]
    x0, y0 = base(a)
    X = x0 + x - .95
    P = lambda u, v: (X + u, y0 + v)
    have(a, t, empty)
    for n in range(times):
        k = 1.0 if n == 0 else .92
        a.to(t, t + .14, "out", rf=[X + .26, y0 + .09]).to(t + .14, t + .22, "in", rf=[X + .44, y0])
        a.to(t, t + .22, hip=[X - x0 + .06, -.05], lean=.06)
        a.key(t, toe=[1, -1], knee=[1, -1])
        a.grip(t, P(-.08, .98), 31)
        a.to(t, t + .12, rk=1.0, lk=1.0)
        t += .14
        a.swing(t, t + .28, P(.15, 1.00), 70, "out")                                    # wind-up: held to the side of the head, the face stays clear
        a.to(t + .08, t + .28, "out", hip=[.02, -.06], lean=-.12, tilt=-.08, stretch=.02)
        a.key(t + .04, face="strain")
        a.to(t, t + .2, look=[.75, .9, -.5])
        t += .28
        a.swing(t + .03, t + .13, P(.40, .80), -54.2, "in")                             # the stab, three frames
        a.to(t + .03, t + .13, "in", hip=[.12, -.15], lean=.42, tilt=.10, stretch=-.04)
        a.mark(t + .13, "dig", X + .95, y0 + .02)
        a.to(t + .13, t + .19, "out", hip=[.13, -.17], stretch=0.0)                    # the body sinks on after the blade stops
        t += .19
        a.to(t, t + .09, "out", rf=[X + .66, y0 + .33]).to(t + .09, t + .16, "in", rf=[X + .80, y0 + .15])      # a boot on the blade
        a.mark(t + .16, "stomp", X + .95, y0 + .05)
        a.swing(t + .12, t + .22, P(.45, .68), -54.2, "out")
        a.to(t, t + .14, "out", hip=[.24, -.21], lean=.46)                              # the body goes along, or the boot does not reach the blade
        a.to(t + .16, t + .24, "out", rf=[X + .84, y0 + .04])
        t += .26
        a.key(t + .10, prop=full)                                                      # lever back: the loaded blade breaks out
        a.swing(t, t + .26 * k, P(.16, .60), -20, "s")
        a.to(t, t + .26 * k, "s", hip=[.05, -.14], lean=.20, tilt=-.06)
        a.to(t + .06, t + .17, "out", rf=[X + .62, y0 + .16]).to(t + .17, t + .25, "in", rf=[X + .46, y0])
        a.mark(t + .25, "step", X + .46, y0)
        t += .27 * k
        if throw == "behind":
            a.swing(t, t + .20, P(.00, .93), 14, "s")
            a.to(t, t + .20, "s", hip=[0, -.02], lean=-.05)
            a.swing(t + .20, t + .32, P(.08, .86), -8, "s")                             # a short swing down before the throw
            a.to(t + .20, t + .32, "s", hip=[.05, -.09], lean=.14, tilt=.06)
            a.to(t + .18, t + .32, look=[-.3, -.5, .4])
            t += .32
            a.swing(t, t + .13, P(.06, .95), 128, "in")
            a.to(t, t + .13, "in", hip=[-.03, -.03], lean=-.20, tilt=-.12, stretch=.04)
            a.key(t + .12, prop=empty)
            a.mark(t + .12, "throw", *a.tip(.88))
            a.swing(t + .13, t + .24, P(.02, .97), 146, "out")                         # the blade runs on a little
            a.to(t + .13, t + .24, "out", stretch=0.0, lean=-.22)
            t += .26
            a.swing(t, t + .30, P(-.08, .98), 31, "s")                                 # back the way it came, over the top
        else:
            a.swing(t, t + .22, P(.10, .92), 4, "s")                                   # up to the edge of the barrow or the hole
            a.to(t, t + .22, "s", hip=[.02, -.03], lean=.04, look=[.7, .9, -.2])
            a.swing(t + .22, t + .34, P(.24, .98), -16, "in")
            a.to(t + .22, t + .34, "in", hip=[.10, -.05], lean=.20)
            a.key(t + .33, prop=empty)
            a.mark(t + .33, "throw", *a.tip(.95), vx=.6, vy=.2)
            a.swing(t + .34, t + .42, P(.26, 1.02), -8, "out")                          # a knock to empty it
            t += .44
            a.swing(t, t + .26, P(-.08, .98), 31, "s")
        a.to(t, t + .24, "back", hip=[0, -.03], lean=.02, tilt=0.0)
        a.to(t + .06, t + .22, look=[.6, .8, -.4])
        t += .26
    a.key(t, face="calm")
    return rest(a, t)


@move("hammer", "swings a hammer with the whole body; each blow jumps back off the thing hit at (x, y)", tool="tool")
def hammer(a, t, times=3, x=.86, y=1.15, tool="hammer", per=.50, mark="clang"):
    X, Y = base(a)
    X, Y = X + x, Y + y
    ang = lambda d: d - 90.0

    def hit(d):                                                   # the hand when the hammer's face meets the thing
        r = math.radians(d - 90)
        u, v = .095, .315
        return [round(X - .045 - (u * math.cos(r) - v * math.sin(r)), 4), round(Y + .015 - (u * math.sin(r) + v * math.cos(r)), 4)]
    H = hit(74)
    have(a, t, tool)
    low = min(.22, max(0.0, (1.15 - y) * .28))                    # a low target: the knees do it
    a.key(t, knee=[1, 1], toe=[1, 1])
    step(a, t, "rf", base(a)[0] + .23, .14, .05)
    a.to(t, t + .14, look=[.55, .9, (y - 1.4) * .6])
    a.key(t + .05, face="strain")
    ready = [H[0] + .06, H[1] + .06]
    hand(a, t, t + .14, "r", ready)
    a.to(t, t + .14, "s", prop_ang=ang(97), hip=[.03, -.05 - low], lean=.09)
    if "lh" not in a.held():
        free(a, t, t + .14, lh=[-.30, .20])
    t += .14
    for i in range(times):
        k = VARY[i % 6]
        q = per * (1 if i else .8)
        up, dn = t + q * .42, t + q * .42 + .067
        a.to(t, up, "out", rw=[H[0] - .09 * k, H[1] + .37 * k], prop_ang=ang(118), hip=[-.045, -.030 - low], lean=-.13 * k, stretch=.035, tilt=-.05)
        a.to(up, dn, "in", rw=H, prop_ang=ang(74), hip=[.085, -.115 - low], lean=.235, stretch=-.035, tilt=.05)
        if "lh" not in a.held():
            a.to(t, up, "out", lh=[-.33, .32]).to(up, dn + .02, "in", lh=[-.43, .18])
        a.mark(dn, mark, X, Y)
        a.to(dn, dn + .075, "out", rw=[H[0] - .03, H[1] + .10], prop_ang=ang(92))        # it jumps back
        a.to(dn, dn + .05, "out", hip=[.10, -.140 - low])
        t += q
        a.to(dn + .08, max(t, dn + .09), "s", hip=[.03, -.045 - low], lean=.09, stretch=0.0, tilt=0.0, rw=ready, prop_ang=ang(96))
        t = max(t, dn + .09)
    return rest(a, t + .02, look=False)


@move("chop", "swings a long tool in both hands (axe, maul) at (x, y): slow up, three frames down, wrenches it out again", tool="tool")
def chop(a, t, times=2, x=1.0, y=.70, tool="axe", per=1.0, mark="chop"):
    x0, y0 = base(a)
    L = LONG.get(tool, .90)
    d1 = max(-46, min(30, (y - .98) * 62))
    low = lambda d, k=0.0: (x0 + x - L * math.cos(math.radians(d)) - k, y0 + y - L * math.sin(math.radians(d)))
    have(a, t, tool)
    a.key(t, knee=[1, -1], toe=[1, -1], face="strain")
    step(a, t, "rf", x0 + .34, .16, .06)
    a.grip(t, (x0 - .06, y0 + .94), 34, .38)
    a.to(t, t + .14, rk=1.0, lk=1.0)
    a.to(t, t + .16, look=[.6, .8, -.3], hip=[.02, -.05], lean=.06)
    t += .16
    for i in range(times):
        k = VARY[i % 6]
        u = per * .40
        a.swing(t, t + u, (x0 - .10, y0 + 1.22), 128 + 8 * k, "out")                     # up and behind the shoulder, the weight on the back foot
        a.to(t, t + u, "out", hip=[-.09, .01], lean=-.20 * k, tilt=-.06, stretch=.04)
        b = t + u + .04
        a.swing(b, b + .11, low(d1), d1, "in")
        a.to(b, b + .11, "in", hip=[.12, -.17], lean=.34, tilt=.08, stretch=-.04)
        a.mark(b + .11, mark, x0 + x, y0 + y)
        a.to(b + .11, b + .18, "out", hip=[.13, -.20], stretch=0.0)
        w = b + .22                                                                      # it sticks: two small pulls
        a.swing(w, w + .07, low(d1 + 5), d1 + 5, "s")
        a.swing(w + .07, w + .13, low(d1), d1, "s")
        a.swing(w + .13, w + .24, low(d1 + 14, .10), d1 + 14, "out")
        a.to(w + .10, w + .24, "back", hip=[.0, -.05], lean=.04, tilt=0.0)
        t = max(w + .26, t + per * .96)
    a.key(t, face="calm")
    return rest(a, t, t + .26)


def _pole(a, tip, h, L):
    """(top hand, direction) of a long tool whose head is at stage x tip on the ground, the top hand h metres up"""
    y0 = base(a)[1]
    h = min(h, L * .97)
    return (tip - math.sqrt(L * L - h * h), y0 + h), -math.degrees(math.asin(h / L))


@move("rake", "rakes or hoes: reaches out, pulls the head over the ground to the feet, lifts it and reaches again", tool="tool")
def rake(a, t, until=None, tool="rake", reach=1.22, pull=.72, per=.95, mark="rustle"):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    L = LONG.get(tool, 1.28)
    have(a, t, tool)
    a.key(t, knee=[1, -1], toe=[1, -1])
    step(a, t, "rf", x0 + .26, .16, .05)
    p, d = _pole(a, x0 + reach - .1, 1.04, L)
    a.grip(t, p, d, .44)
    a.to(t, t + .18, "s", rk=1.0, lk=1.0, look=[.55, .8, -.6])
    a.to(t, t + .18, "s", hip=[.06, -.04], lean=.14)
    t += .18
    i = 0
    while t < e - .15:
        k, q = VARY[i % 6], per * VARY[(i + 2) % 6]
        p, d = _pole(a, x0 + reach, 1.00, L)
        a.swing(t, t + q * .16, p, d, "in")                                              # down on the ground
        a.to(t, t + q * .16, "in", hip=[.10, -.08], lean=.22)
        a.mark(t + q * .16, mark, x0 + reach, y0)
        p, d = _pole(a, x0 + reach - pull * k, 1.12, L)
        a.swing(t + q * .18, t + q * .58, p, d, "s")                                     # the pull: the hips go back first
        a.to(t + q * .14, t + q * .50, "s", hip=[-.08, -.05], lean=-.08, tilt=.05)
        p, d = _pole(a, x0 + reach - .15, 1.00, L)
        up = (p[0] - .02, p[1] + .16)
        a.swing(t + q * .62, t + q, up, d + 9, "s")                                       # lifted, out again
        a.to(t + q * .60, t + q, "s", hip=[.05, -.03], lean=.12, tilt=0.0)
        if i % 3 == 2:
            step(a, t + q * .62, "lf", x0 - a.foot - (.10 if i % 2 else 0), .15, .04)
        t, i = t + q, i + 1
    return rest(a, t, t + .24)


@move("haul", "pulls a rope or a chain hand over hand; end = where it comes from (stage [x, y], a world point, or [\"part\", x, y, z])", tool="tool")
def haul(a, t, times=3, end=None, tool="ropeline", per=.62, give=.45, mark="creak", face="strain"):
    x0, y0 = base(a)
    have(a, t, tool)
    end = [x0 + 1.9, y0 + .85] if end is None else end
    a.key(t, prop_end=list(end), face=face, knee=[1, 1], toe=[1, 1], prop_run=0.0)
    step(a, t, "rf", x0 + .28, .15, .06)
    a.to(t, t + .15, "s", look=[.65, .9, .1], lean=-.06, hip=[-.02, -.03])
    F, B = [x0 + .56, y0 + 1.04], [x0 + .20, y0 + .94]
    hand(a, t, t + .15, "r", F)
    hand(a, t, t + .15, "l", B)
    t += .17
    run_ = 0.0
    for i in range(times):
        k = VARY[i % 6]
        h = per * .36
        a.to(t, t + h, "in", lean=-.36 * k, hip=[-.17 * k, -.10], crouch=.22, tilt=.10, rw=[x0 + .28, y0 + .92], lw=[x0 - .06, y0 + .83], prop_slack=.02)
        run_ += give * .6
        a.mark(t + h, mark, x0 + .3, y0 + .9)
        if i % 2 == 1:
            step(a, t + .02, "lf", x0 - a.foot - .16 - .05 * i, .16, .06)
        a.to(t + h, t + h + .07, "out", lean=-.31, hip=[-.15, -.08])
        g = t + h + .08
        a.to(g, g + per * .20, "s", rw=F, lean=-.18, hip=[-.08, -.05], prop_slack=.10)      # the front hand walks forward, then the back one
        a.to(g + per * .20, g + per * .40, "s", lw=B, lean=-.08, hip=[-.03, -.03], crouch=.08, tilt=-.02)
        a.to(t, g + per * .40, "s", prop_run=-run_)
        t = max(g + per * .40, t + per)
    a.key(t, face="calm")
    return rest(a, t, t + .24, look=False)


@move("tow", "walks bent forward with a rope over the shoulder and drags something behind; load = metres it follows behind", tool="tool")
def tow(a, t, to, load=1.7, high=.30, per=.36, tool="towrope", snag=True):
    x0, y0 = base(a)
    sg = 1 if to >= x0 else -1
    have(a, t, tool)
    a.key(t, face="strain")
    free(a, t, t + .18, rh=[.10, .27], lh=[-.02, .16])
    a.key(t, prop_end=[x0 - sg * load, y0 + high], prop_slack=.05)
    a.to(t, t + .16, "s", crouch=.14, tilt=.06 * sg, look=[.5 * sg, .8 * sg, -.4])
    mid = x0 + (to - x0) * .55
    def leg(t, x1):
        s = a.c["root"][0]
        e = a.walk(t, x1, per=per, stride=.34, lean=.30, lift=.08, arms=0, look=False, dust="step")
        along(a, t, e, lambda q: dict(prop_end=[round(a.at_time("root", q)[0] - sg * load, 4), y0 + high]), 2)
        return e
    if not snag or abs(to - x0) < .9:
        t = leg(t + .02, to)
    else:
        t = leg(t + .02, mid)                                                             # it catches on something: he is pulled back, then throws his weight in
        a.to(t + .10, t + .17, "out", lean=-.10 * sg, hip=[-.08 * sg, -.02], tilt=-.10 * sg)
        a.key(t + .12, face="shock", prop_slack=.0)
        a.mark(t + .12, "creak", mid - sg * .5, .5)
        a.to(t + .32, t + .46, "in", lean=.0, hip=[.0, -.06], tilt=.08 * sg)
        a.key(t + .36, face="strain")
        t = leg(t + .46, to)
    a.to(t, t + .2, "s", crouch=0.0, prop_slack=.25, lean=.06 * sg, tilt=0.0)
    return t + .2


@move("push", "pushes something along: both palms on it, low, short driving steps; x = its edge, h = height of the hands")
def push(a, t, to, x=.52, h=.98, per=.30, slips=True):
    x0, y0 = base(a)
    a.key(t, face="strain")
    hand(a, t, t + .16, "r", [x0 + x, y0 + h])
    hand(a, t, t + .16, "l", [x0 + x - .02, y0 + h - .20])
    a.to(t, t + .16, "s", look=[.6, .8, -.1], crouch=.16, lean=.20, hip=[.02, -.04])
    a.to(t + .18, t + .30, "in", lean=.32, hip=[.0, -.08])                              # leans in: nothing moves yet
    a.mark(t + .30, "creak", x0 + x, y0 + h)
    t += .42
    s = a.c["root"][0]
    a.to(t - .1, t, lean=.20)
    e = a.walk(t, to, per=per, stride=.30, lean=.10, lift=.06, arms=0, look=False, dust="step", knee=1, bob=.02)
    along(a, t, e, lambda q: dict(rw=[round(a.at_time("root", q)[0] + x, 4), y0 + h], lw=[round(a.at_time("root", q)[0] + x - .02, 4), y0 + h - .20]))
    return rest(a, e + .04, e + .3, look=False)


@move("pick_up", "bends down, takes a thing and lifts it; (x, y) = where the hand grips it; heavy=True: with both arms, knees and a groan")
def pick_up(a, t, thing, x=.42, y=.26, heavy=False):
    x0, y0 = base(a)
    p = [x0 + x, y0 + y]
    a.to(t, t + .14, look=[.5, .7, -.9])
    d = min(.40, max(.05, (.95 - y) * .46))
    a.key(t, knee=[1, -1], toe=[1, -1])
    if heavy:
        step(a, t, "rf", x0 + .30, .15, .05)
        step(a, t + .1, "lf", x0 - .20, .15, .05)
    body(a, t + .02, t + .30, "s", hip=[-.06, -d], lean=.42 if y < .5 else .22, arch=.06)
    hand(a, t + .06, t + .30, "r", p, "out")
    if heavy:
        hand(a, t + .06, t + .32, "l", [p[0] - .22, p[1] + .06], "out")
    a.key(t + .32, prop=thing, prop_hand=0, prop_ang=0.0)
    a.mark(t + .32, "pat", *p)
    t += .36
    if heavy:
        a.key(t, face="strain")
        a.to(t, t + .16, "in", rw=[p[0], p[1] + .05], hip=[-.08, -d - .03]).to(t + .16, t + .22, "s", rw=[p[0], p[1] + .03])      # it does not want to
        a.to(t + .24, t + .62, "s", hip=[-.03, -.05], lean=-.08, arch=0.0, look=[.2, .3, -.3])
        a.to(t + .24, t + .60, "s", rw=[x0 + .24, y0 + 1.06])
        a.to(t + .24, t + .60, "s", lw=[x0 - .02, y0 + 1.00])
        a.to(t + .62, t + .76, "back", lean=-.05, hip=[0, -.03])
        a.key(t + .7, face="calm")
        free(a, t + .62, t + .80, rh=[.24, .34], lh=[.0, .28])
        return t + .80
    body(a, t, t + .28, "back")
    down(a, t, t + .28)
    a.to(t + .1, t + .3, look=[.2, .4, -.5]).to(t + .5, t + .62, look=[0, 0, 0])
    return t + .34


@move("put_down", "bends down and sets the held thing down, the hand at (x, y); show it in the world from that frame on")
def put_down(a, t, x=.42, y=.26):
    x0, y0 = base(a)
    p = [x0 + x, y0 + y]
    d = min(.40, max(.05, (.95 - y) * .46))
    both = "lh" in a.held() or a.c["lk"] > .5 or a.c["lh"][0] > -.06
    a.to(t, t + .12, look=[.5, .7, -.9])
    body(a, t, t + .32, "s", hip=[-.06, -d], lean=.42 if y < .5 else .22, arch=.06)
    hand(a, t, t + .32, "r", p)
    if both:
        hand(a, t, t + .32, "l", [p[0] - .22, p[1] + .06])
    a.mark(t + .32, "thud", *p, gain=-14)
    a.key(t + .34, prop="")
    a.to(t + .36, t + .42, "out", rw=[p[0] - .04, p[1] + .08])
    return rest(a, t + .42, t + .68, ease="back")


@move("carry", "walks with a heavy load: short quick steps, bent knees, leaning against the weight")
def carry(a, t, to, per=.25):
    sg = 1 if to >= base(a)[0] else -1
    a.key(t, face="strain")
    if "lh" not in a.held():
        free(a, t, t + .12, rh=[.24, .34], lh=[.0, .28])
    a.to(t, t + .14, crouch=.16, arch=-.05 * sg)
    t = a.walk(t + .04, to, per=per, stride=.26, lean=-.08, lift=.05, arms=0, bob=.04, dust="step")
    a.to(t, t + .16, crouch=0.0, arch=0.0)
    return t + .16


@move("crank", "turns a crank handle with both hands, the whole body goes round with it; (x, y) = the axle, r = the arm of the crank")
def crank(a, t, until=None, x=.46, y=.98, r=.20, per=.85, way=-1, mark="creak"):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    c = (x0 + x, y0 + y)
    a.key(t, face="strain", knee=[1, -1], toe=[1, 1])
    step(a, t, "rf", x0 + .24, .15, .05)
    g = [x0 + x, y0 + y + r]
    hand(a, t, t + .16, "r", [g[0] + .03, g[1]])
    hand(a, t, t + .16, "l", [g[0] - .06, g[1] + .015])
    a.to(t, t + .16, look=[.4, .6, -.4], hip=[.05, -.02], lean=.19)
    t0 = t + .18

    def turn_(q):                                                 # heavy at the bottom: slower on the way up
        w = (q - t0) / per * 2 * math.pi
        return 90 + way * math.degrees(w + .28 * math.sin(w)) * 1.0
    n = max(1, round((e - t0) / per * 2) / 2)
    e = t0 + n * per

    def f(q):
        h = arc(c, r, turn_(q))
        u, w = (h[1] - c[1]) / r, (h[0] - c[0]) / r
        return dict(rw=[round(h[0] + .03, 4), h[1]], lw=[round(h[0] - .06, 4), round(h[1] + .015, 4)], hip=[round(.05 + .055 * w, 4), round(-.135 + .115 * u, 4)],
                    lean=round(.24 - .05 * u + .06 * w, 4), tilt=round(.04 * w, 4))
    along(a, t0, e, f)
    for i in range(int(n * 2)):
        a.mark(t0 + (i + .5) * per / 2, mark, *c)
    a.key(e, face="calm")
    return rest(a, e + .02, e + .26, look=False)


@move("lever", "throws a long lever: grips it, a heave with the whole body, it clacks over; (x, y) = its knob, throw = how far it goes")
def lever(a, t, times=1, x=.52, y=1.02, throw=-.34, mark="clunk"):
    x0, y0 = base(a)
    A, B = [x0 + x, y0 + y], [x0 + x + throw, y0 + y - .05]
    a.to(t, t + .14, look=[.5, .8, -.2])
    a.key(t, knee=[1, -1], toe=[1, -1])
    step(a, t, "rf", x0 + .22, .15, .05)
    hand(a, t, t + .16, "r", A)
    if "lh" not in a.held():
        hand(a, t + .02, t + .18, "l", [A[0] - .05, A[1] - .11])
    a.to(t, t + .18, "s", hip=[.04, -.02], lean=.12)
    t += .20
    for i in range(times):
        p, q = (B, A) if i % 2 == 0 else (A, B)
        s = -1 if p[0] < q[0] else 1
        a.key(t, face="strain")
        a.to(t, t + .13, "out", hip=[.05 * -s, -.05], lean=.05 * -s + .10)                  # it is stiff
        a.to(t + .14, t + .15, "s", rw=q)
        a.to(t + .15, t + .29, "in", rw=p, lean=.10 + .24 * s, hip=[.10 * s, -.08])
        if a.c["lk"] > .5:
            a.to(t + .15, t + .29, "in", lw=[p[0] - .05, p[1] - .11])
        a.mark(t + .29, mark, *p)
        a.to(t + .29, t + .44, "back", lean=.10 + .10 * s, hip=[.03 * s, -.03])
        t += .62 if i + 1 < times else .48
    a.key(t, face="calm")
    return rest(a, t, look=False)


@move("tighten", "a long spanner on a nut at (x, y): heaves with the whole weight, the last one gives and he drops with it", tool="tool")
def tighten(a, t, times=3, x=.78, y=1.36, tool="spanner"):
    x0, y0 = base(a)
    L, J = .98, (x0 + x, y0 + y)
    low = lambda d: (J[0] - L * math.cos(math.radians(d)), J[1] - L * math.sin(math.radians(d)))
    have(a, t, tool)
    a.key(t, face="strain", knee=[1, 1], toe=[1, 1])
    step(a, t, "rf", x0 + .20, .14, .05)
    step(a, t + .06, "lf", x0 - .20, .14, .05)
    a.grip(t, low(24), 24)
    a.to(t, t + .16, "s", rk=1.0, lk=1.0, look=[.5, .8, .3], hip=[.04, -.03], lean=.10)
    t += .18
    for i in range(times - 1):                                    # up on the toes, down on the handle: it barely moves and springs back
        k = VARY[i % 6]
        a.swing(t, t + .16, low(13), 13, "out")
        a.to(t, t + .16, "out", hip=[-.02, .0], lean=-.04, stretch=.07)
        a.swing(t + .18, t + .27, low(33), 33, "in")
        a.to(t + .18, t + .27, "in", hip=[.09, -.15 * k], lean=.27 * k, stretch=-.04)
        a.mark(t + .27, "creak", *J)
        a.swing(t + .29, t + .46, low(26), 26, "out")
        a.to(t + .29, t + .46, "back", hip=[.05, -.05], lean=.14, stretch=0.0)
        t += .52
    a.swing(t, t + .18, low(8), 8, "out")
    a.to(t, t + .18, "out", hip=[-.04, .0], lean=-.08, stretch=.085)
    a.to(t, t + .16, "out", rf=[x0 + .20, y0 + .05])
    a.swing(t + .20, t + .30, low(58), 58, "in")                  # the nut gives
    a.to(t + .20, t + .30, "in", hip=[.16, -.26], lean=.44, stretch=-.04)
    a.to(t + .20, t + .28, "in", rf=[x0 + .30, y0])
    a.mark(t + .30, "clang", *J)
    a.key(t + .26, face="shock")
    a.swing(t + .32, t + .60, low(52), 52, "s")
    a.to(t + .32, t + .60, "back", hip=[.12, -.16], lean=.30, stretch=0.0)
    a.key(t + .75, face="proud")
    return rest(a, t + .80, t + 1.06)


@move("weld", "welds a seam at (x, y): mask up, the torch climbs the seam, mask down, a look at it, again", tool="tool")
def weld(a, t, until=None, x=.66, y=1.12, tool="weldkit", burst=.55):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    TIP, D = .285, 52
    at = lambda v, d=D, off=0.0: [round(x0 + x - off - TIP * math.cos(math.radians(d)), 4), round(y0 + v - TIP * math.sin(math.radians(d)), 4)]
    UP, DOWN = [.095, .49], [-.135, .20]                          # the mask before the face, the mask at the chest
    have(a, t, tool, 0, D - 90)
    a.key(t, prop_top=1)
    first, i = True, 0
    while t < e - .1:
        v = y - .05 + .035 * (i % 3)
        a.to(t, t + .14, "s", lh=UP, look=[.55, .8, -.4])
        a.to(t, t + .16, "s", hip=[.115, -.055], lean=.22, tilt=.03)
        hand(a, t, t + .16, "r", at(v))
        a.to(t, t + .15, prop_ang=float(D - 90))
        a.key(t + .10, face="strain")
        t += .17
        n = max(3, int(round(min(burst * VARY[i % 6], max(.2, e - t)) * FPS)))
        a.key(t, prop=tool + "_lit")
        for j in range(0, n, 14):
            a.mark(t + j / FPS, "weld", x0 + x, y0 + v + .04 * j / n)
        for j in range(1, n + 1):                                 # the hand creeps up the seam and shivers with the flame
            a.key(t + j / FPS, "lin", rw=at(v + .04 * j / n + (.005 if j % 2 else -.005)))
        t += n / FPS
        a.key(t, prop=tool, face="think")
        a.to(t, t + .10, "out", rw=at(v, D - 4, .055), prop_ang=float(D - 100))
        a.to(t + .01, t + .13, "back", hip=[.085, -.010], lean=.055)
        a.to(t + .02, t + .12, "out", lh=DOWN)
        a.to(t + .03, t + .13, "out", look=[.50, 1.0, -.3], tilt=-.12 if i % 2 else .13)
        t, i = t + .34, i + 1
    a.key(t, prop_top=0, face="calm")
    return rest(a, t)


@move("paint", "paints a wall or a board at (x, y): long strokes down and up, dips the brush in the pot", tool="tool")
def paint(a, t, until=None, x=.72, y=1.10, tool="paintbrush+paintpot", h=.36, per=.52):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    have(a, t, tool)
    X, Y = x0 + x - .16, y0 + y
    a.key(t, face="think")
    free(a, t, t + .14, lh=[-.22, .20])
    a.to(t, t + .14, look=[.55, .8, .1])
    i = 0
    while t < e - .1:
        k, q = VARY[i % 6], per * VARY[(i + 1) % 6]
        dx = .035 * (i % 3) - .03
        hand(a, t, t + .13, "r", [X + dx, Y + h / 2 + .02], "s")
        a.to(t, t + .13, "s", prop_ang=128.0, hip=[.03, .01], lean=.05, stretch=.02)
        a.to(t + .14, t + .14 + q * .55, "s", rw=[X + dx, Y - h / 2 * k + .06], prop_ang=52.0, hip=[.05, -.06], lean=.12, stretch=-.01, tilt=.05)
        a.to(t + .14, t + .14 + q * .55, "s", look=[.55, .8, -.4]).to(t + .16 + q * .55, t + .30 + q * .55, "s", look=[.55, .8, .15])
        a.mark(t + .16, "wet", X, Y)
        t += .16 + q * .55
        if i % 3 == 2:                                            # into the pot, off the rim
            a.key(t, rh=[.20, .40])
            free(a, t, t + .16, rh=[-.16, .30])
            a.to(t, t + .16, "s", prop_ang=0.0, look=[-.4, -.6, -.8], lean=-.02, hip=[-.02, -.02], tilt=-.05)
            a.to(t + .16, t + .24, "in", rh=[-.18, .18]).to(t + .24, t + .34, "out", rh=[-.13, .32])
            a.mark(t + .24, "wet", x0 - .2, y0 + .8)
            a.to(t + .34, t + .44, "s", look=[.55, .8, .15])
            t += .36
        i += 1
    a.key(t, face="calm")
    a.to(t, t + .16, prop_ang=0.0)
    return rest(a, t)


@move("write", "writes on a sheet in the other hand: small quick strokes line by line, a dot, a look up", tool="tool", hand=1)
def write(a, t, until=None, tool="paper+quill"):
    e = end_of(a, until, t)
    have(a, t, tool, 1)
    a.key(t, face="think", prop_ang=0.0)
    free(a, t, t + .16, lh=[-.10, .16])
    free(a, t, t + .18, rh=[-.06, .44])
    body(a, t, t + .18, "s", tilt=-.08, lean=-.03)
    a.to(t, t + .16, look=[-.25, -.4, -.8])
    q, i = t + .18, 0
    a.mark(q, "write", 0, 1.2, dur=round(max(.3, e - q), 2))
    while q < e - .05:
        n = i % 8
        x, y = -.09 + .022 * n, .46 - .045 * ((i // 8) % 4)
        a.to(q, q + .035, "lin", rh=[x + .010, y + .022]).to(q + .035, q + .07, "lin", rh=[x + .016, y - .006])
        q += .07
        if n == 7:
            a.to(q, q + .11, "s", rh=[-.09, .46 - .045 * ((i // 8 + 1) % 4)], tilt=-.05 if (i // 8) % 2 else -.10)
            q += .11
        i += 1
    a.to(q, q + .05, "out", rh=[.10, .52]).to(q + .05, q + .10, "in", rh=[.06, .40])            # the full stop
    a.mark(q + .10, "tap", 0, 1.1)
    return rest(a, q + .16)


@move("stir", "stirs a pan and tastes", tool="tool")
def stir(a, t, until=None, tool="ladle_pan", taste=True, per=.36):
    e = end_of(a, until, t)
    have(a, t, tool, 0, 180)
    a.key(t, face="happy")
    c = (-.02, .61)
    free(a, t, t + .14, lh=[-.40, .30], rh=[c[0] + .05, c[1]])
    a.to(t, t + .14, look=[-.2, -.3, -.8])
    t += .14
    stop = e - (.55 if taste and e - t > 1.2 else 0)
    n = max(1, int(round((stop - t) / per)))
    f = lambda q: dict(rh=[round(c[0] + .055 * math.cos((q - t) / per * 2 * math.pi), 4), round(c[1] + .018 * math.sin((q - t) / per * 2 * math.pi), 4)],
                       hip=[round(.012 * math.cos((q - t) / per * 2 * math.pi), 4), -.01], tilt=round(.03 * math.cos((q - t) / per * 2 * math.pi + 1), 4))
    along(a, t, t + n * per, f)
    t += n * per
    if stop < e:
        a.to(t, t + .16, "s", rh=[.26, .90], prop_ang=118.0, look=[0, 0, 0], tilt=-.06)
        a.key(t + .16, face="sleep")
        a.key(t + .36, face="grin")
        nod(a, t + .34, 1)
        t += .55
    return t


@move("pour", "tips a can or a jug: raises it, pours with a small shake, sets it upright", tool="tool")
def pour(a, t, until=None, hold=1.2, x=.52, y=1.02, tool="wateringcan", tilt=-48):
    e = end_of(a, until, t) if until is not None else t + .3 + hold
    x0, y0 = base(a)
    have(a, t, tool)
    a.to(t, t + .2, look=[.5, .8, -.7])
    hand(a, t, t + .22, "r", [x0 + x, y0 + y + .06])
    body(a, t, t + .22, "s", hip=[-.03, -.01], lean=-.03)
    a.to(t + .16, t + .34, "s", prop_ang=float(tilt), lean=.10, tilt=.08, hip=[.03, -.04])
    a.mark(t + .34, "pour", x0 + x + .30, y0 + y - .12, dur=round(max(.2, e - t - .34), 2))
    q, s = t + .34, 1
    while q < e:
        a.to(q, q + .16, "s", rw=[x0 + x + .035 * s, y0 + y + .045 + .012 * s], lean=.10 + .015 * s)
        q, s = q + .16, -s
    a.to(q, q + .16, "back", prop_ang=0.0)
    return rest(a, q + .04, q + .28)


@move("plant", "kneels, sets something in the earth and pats the earth down with both hands")
def plant(a, t, pats=3, x=.44):
    x0, y0 = base(a)
    a.to(t, t + .16, look=[.45, .6, -1.0])
    t = _knee(a, t, x0)
    a.to(t - .1, t + .12, "s", lean=.44, hip=[-.02, -.36])
    hand(a, t - .1, t + .12, "r", [x0 + x + .10, y0 + .16])
    hand(a, t - .1, t + .14, "l", [x0 + x - .12, y0 + .14])
    a.key(t, face="happy")
    t += .16
    for i in range(pats):
        k = VARY[i % 6]
        a.to(t, t + .10, "out", rw=[x0 + x + .12, y0 + .20 * k], lw=[x0 + x - .14, y0 + .18 * k], lean=.40)
        a.to(t + .10, t + .16, "in", rw=[x0 + x + .08, y0 + .06], lw=[x0 + x - .10, y0 + .05], lean=.47)
        a.mark(t + .16, "pat", x0 + x, y0 + .04, gain=-12)
        t += .26
    a.to(t, t + .2, "s", lean=.12, look=[.2, .3, -.4])
    free(a, t, t + .22, rh=[.26, .10], lh=[-.20, .10])
    return stand_up(a, t + .26)


@move("photograph", "raises a camera with both hands, looks through it, presses: flash", tool="tool")
def photograph(a, t, tool="boxcam", hold=.45):
    have(a, t, tool)
    x0, y0 = base(a)
    free(a, t, t + .2, "s", rh=[.18, .60], lh=[.02, .60])
    body(a, t, t + .2, "s", lean=.06, tilt=.05, hip=[.01, -.04])
    a.to(t, t + .16, look=[.5, .8, 0])
    a.key(t + .12, face="wink")
    a.to(t + .24, t + .2 + hold, "s", hip=[.03, -.06])
    f = t + .24 + hold
    a.to(f, f + .04, "in", rh=[.18, .585])
    a.mark(f + .04, "flash", x0 + .18, y0 + 1.62)
    a.to(f + .04, f + .12, "out", rh=[.18, .62], lh=[.02, .62], lean=-.03)
    a.key(f + .16, face="happy")
    free(a, f + .24, f + .44, rh=[.22, .26], lh=[.05, .26])
    body(a, f + .2, f + .42)
    return f + .46


@move("drink", "lifts a cup to the mouth, head back, and down again", tool="thing")
def drink(a, t, thing="mug", hold=.5):
    have(a, t, thing)
    free(a, t, t + .22, "s", rh=[.15, .70])
    a.to(t + .16, t + .30, "s", prop_ang=48.0, tilt=-.14, look=[0, 0, .3], lean=-.06)
    a.key(t + .24, face="sleep")
    for i in range(int(hold / .2)):
        a.to(t + .3 + i * .2, t + .4 + i * .2, stretch=.012).to(t + .4 + i * .2, t + .5 + i * .2, stretch=0.0)
    e = t + .3 + hold
    a.to(e, e + .14, prop_ang=0.0)
    a.key(e + .1, face="happy")
    a.mark(e + .16, "breath", base(a)[0], 1.42)
    return rest(a, e + .02, e + .26)


@move("read", "holds a sheet, a book or a magazine up and reads line by line", tool="thing")
def read(a, t, until=None, thing="paper", face="think"):
    e = end_of(a, until, t)
    have(a, t, thing)
    a.key(t + .1, face=face)
    free(a, t, t + .24, "back", rh=[.24, .30])
    if "lh" not in a.held():
        free(a, t, t + .26, "s", lh=[-.10, .22])
    body(a, t, t + .24, tilt=.06, lean=.02)
    q, i = t + .24, 0
    while q < e - .1:
        y = -.25 - .22 * (i % 3)
        a.to(q, q + .08, "s", look=[.12, .1, y]).to(q + .08, q + .44, "lin", look=[.34, .8, y], tilt=.08)
        a.to(q, q + .4, "s", hip=[.02 * (1 if i % 2 else -1), -.01])
        q, i = q + .5, i + 1
    return q


# ================================================================== with things, vehicles and each other
@move("steer", "both hands on a steering wheel, corrections, one hard pull; wheel = [x, y] of its middle, r = its radius; on = [\"part\", x, y, z] of its middle")
def steer(a, t, until=None, wheel=(.34, 1.02), r=.18, pull=None, amount=26, on=None):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    c = (x0 + wheel[0], y0 + wheel[1])
    pull = t + (e - t) * .5 if pull is None else pull
    W = lambda q: 5 * math.sin(q * 5.1) + 3 * math.sin(q * 11.3 + 1) + amount * math.exp(-((q - pull) / .20) ** 2)

    def f(q):
        w = W(q)
        k = w / max(abs(amount), 1)
        out = dict(lean=round(.05 + .07 * k, 4), tilt=round(.05 * k, 4), hip=[round(.012 * k, 4), round(.008 * math.sin(q * 23), 4)])
        if on:
            for h, g in (("r", 20), ("l", 160)):
                q_ = math.radians(g - w)
                out[h + "t"] = [on[0], round(on[1] + r * math.cos(q_), 4), round(on[2] + r * math.sin(q_), 4), on[3]]
        else:
            out.update(rw=arc(c, r, 20 - w), lw=arc(c, r, 160 - w))
        return out
    if on:
        a.key(t, rk=1.0, lk=1.0)
    else:
        hand(a, t, t + .12, "r", arc(c, r, 20 - W(t)))
        hand(a, t, t + .12, "l", arc(c, r, 160 - W(t)))
    along(a, t + (.13 if not on else 0), e, f)
    a.to(t, t + .15, look=[.45, .7, .0])
    a.key(max(t, pull - .10), face="strain")
    a.to(max(t + .16, pull - .12), pull + .02, look=[.65, .9, .1])
    a.key(pull + .42, face="calm")
    return e


@move("ride", "is carried by something that jolts: every bump goes through hips, back and head (use with \"ride\" on the person); hands stay where they are")
def ride(a, t, until=None, jolt=1.0, look=.5):
    e = end_of(a, until, t)
    i, g = 0, t
    while t < e:
        h = (.020, -.012, .010, -.020, .014, -.008)[i % 6] * jolt
        a.to(t, t + .085, "s", hip=[h * .8, h], tilt=h * 2.4, stretch=h * .9, lean=.02 + h)
        t, i = t + .085, i + 1
    k = 0
    while g < e - .3:
        a.to(g, g + .16, look=[look * (1, -.7, .4)[k % 3], look * 1.4 * (1, -.7, .4)[k % 3], (.1, 0, -.3)[k % 3]])
        g, k = g + .8 * VARY[k % 6], k + 1
    return e


@move("hold_on", "takes hold of a rail or a handle at (x, y) or on= and stays on it while the body sways; until = when to let go")
def hold_on(a, t, until=None, x=.42, y=1.18, on=None, both=False):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    p = list(on) if on else [x0 + x, y0 + y]
    hand(a, t, t + .14, "r", p, "out")
    a.mark(t + .14, "pat", x0 + x, y0 + y, gain=-19)
    if both:
        hand(a, t + .03, t + .18, "l", p if on else [p[0] - .16, p[1]], "out")
    q, i = t + .16, 0
    while q < e - .1:
        s = 1 if i % 2 else -1
        a.to(q, q + .42 * VARY[i % 6], "s", hip=[.03 * s, -.02], lean=.05 * s, tilt=.04 * s)
        q, i = q + .42 * VARY[i % 6], i + 1
    if until is None:
        return q
    return rest(a, q, look=False)


@move("knock", "knocks on a door at (x, y) or on=, waits with the ear to it")
def knock(a, t, times=3, x=.50, y=1.22, on=None):
    x0, y0 = base(a)
    p = [x0 + x, y0 + y]
    a.to(t, t + .14, look=[.55, .8, .1])
    a.to(t, t + .16, "s", lean=.05, hip=[.03, -.01])
    if on:
        a.key(t, rh=[.42, .52])
        hand(a, t, t + .16, "r", on)
    else:
        hand(a, t, t + .14, "r", [p[0] - .11, p[1] + .03])
    t += .16
    for i in range(times):
        if on:
            a.to(t, t + .07, "out", rk=.80).to(t + .07, t + .115, "in", rk=1.0)
        else:
            a.to(t, t + .07, "out", rw=[p[0] - .12, p[1] + .04]).to(t + .07, t + .115, "in", rw=p)
        a.mark(t + .115, "knock", *p)
        t += .17
    a.to(t, t + .2, "s", lean=.14, tilt=.12, look=[.3, -.4, .2])                          # listens
    return rest(a, t + .5, look=False)


@move("pat", "pats a thing or an animal at (x, y) or on=, twice, pleased")
def pat(a, t, times=2, x=.48, y=1.02, on=None, face="happy"):
    x0, y0 = base(a)
    p = [x0 + x, y0 + y]
    if face:
        a.key(t + .1, face=face)
    a.to(t, t + .14, look=[.5, .8, -.1])
    hand(a, t, t + .15, "r", on or [p[0] - .01, p[1] + .10])
    a.to(t, t + .16, "s", lean=.08, hip=[.03, -.02])
    t += .16
    for i in range(times):
        if on:
            a.to(t, t + .09, "out", rk=.86).to(t + .09, t + .15, "in", rk=1.0)
        else:
            a.to(t, t + .09, "out", rw=[p[0] - .01, p[1] + .10]).to(t + .09, t + .15, "in", rw=p)
        a.to(t + .08, t + .15, "in", lean=.11).to(t + .15, t + .2, lean=.08)
        a.mark(t + .15, "pat", *p)
        t += .23
    return rest(a, t + .06, look=False)


@move("lean_on", "leans on a wall or a rail at (x, y) or on= with a straight arm, one leg crossed")
def lean_on(a, t, until=None, x=.62, y=1.18, on=None, face="smug"):
    e = end_of(a, until, t)
    x0, y0 = base(a)
    hand(a, t, t + .24, "r", on or [x0 + x, y0 + y], "out")
    a.mark(t + .22, "pat", x0 + x, y0 + y)
    a.to(t + .06, t + .32, "back", lean=.24, hip=[-.06, -.02])
    if "lh" not in a.held():
        free(a, t + .1, t + .32, lh=[-.24, .09])
    step(a, t + .16, "lf", x0 + .20, .2, .07, None)
    if face:
        a.key(t + .26, face=face)
    q, i = t + .34, 0
    while q < e - .15:
        s = 1 if i % 2 else -1
        a.to(q, q + .55, "s", tilt=.07 * s, look=[.25 * s, .5 * s, .1], hip=[-.06 + .012 * s, -.025])
        q, i = q + .62, i + 1
    if until is None:
        return q
    return rest(a, q, look=False)


@move("open_door", "takes the knob at (x, y) or on=, turns it, pulls with a step back; swing the door part from the returned beat on (0.40 s after the start)")
def open_door(a, t, x=.50, y=1.00, on=None):
    x0, y0 = base(a)
    p = [x0 + x, y0 + y]
    a.to(t, t + .14, look=[.55, .8, -.2])
    hand(a, t, t + .18, "r", on or p, "out")
    a.to(t, t + .2, "s", lean=.10, hip=[.04, -.03])
    a.mark(t + .30, "tap", *p)
    a.to(t + .24, t + .32, "s", hip=[.05, -.05])
    a.to(t + .36, t + .58, "in", lean=-.12, hip=[-.06, -.04])
    if not on:
        a.to(t + .36, t + .62, "in", rw=[p[0] - .22, p[1] + .01])
    a.mark(t + .40, "creak", *p)
    step(a, t + .38, "lf", x0 - .30, .2, .06)
    a.to(t + .42, t + .62, "s", root=[x0 - .15, y0])
    return rest(a, t + .70, look=False)


@move("give", "holds something out to that side, waits, lets go (the other one: take)", tool="thing")
def give(a, t, thing="paper_roll", hold=.35, face="happy"):
    have(a, t, thing)
    x0, y0 = base(a)
    if face:
        a.key(t, face=face)
    a.to(t, t + .10, "out", hip=[-.03, -.02], lean=-.04, look=[.5, .8, 0])
    free(a, t, t + .10, "out", rh=[.18, .28])
    step(a, t + .06, "rf", x0 + .24, .17, .05)
    free(a, t + .10, t + .28, "back", rh=[.62, .46])
    a.to(t + .10, t + .28, "back", lean=.14, hip=[.06, -.04])
    e = t + .28 + hold
    a.key(e, prop="")
    a.to(e, e + .08, "out", rh=[.58, .50])
    return rest(a, e + .10, look=False)


@move("take", "reaches out to that side and takes something out of another hand (start it 0.25 s after the other one's give)")
def take(a, t, thing="paper_roll", face="happy"):
    x0, y0 = base(a)
    a.to(t, t + .14, look=[.5, .8, -.1])
    free(a, t + .02, t + .24, "out", rh=[.62, .46])
    a.to(t + .02, t + .24, "out", lean=.14, hip=[.05, -.03])
    a.key(t + .38, prop=thing, prop_hand=0, prop_ang=0.0)
    a.mark(t + .38, "pat", x0 + .6, y0 + 1.15, gain=-19)
    if face:
        a.key(t + .42, face=face)
    free(a, t + .40, t + .60, "back", rh=[.28, .30])
    body(a, t + .40, t + .62, "back")
    a.to(t + .44, t + .58, look=[.3, .5, -.6]).to(t + .85, t + .97, look=[0, 0, 0])
    return t + .97


@move("throw", "throws the held thing to that side: turns away, whips round, the arm follows through; fly it in the world from the returned beat (0.36 s after the start)", tool="thing")
def throw(a, t, thing="paper_roll", mark="swish"):
    have(a, t, thing)
    x0, y0 = base(a)
    a.to(t, t + .24, "out", lean=-.22, hip=[-.09, -.05], tilt=-.06, look=[.5, .8, .2])
    free(a, t, t + .24, "out", rh=[-.16, .88])
    if "lh" not in a.held():
        free(a, t, t + .24, "out", lh=[.30, .50])
    a.to(t + .10, t + .22, "out", rf=[x0 + .22, y0 + .12]).to(t + .22, t + .32, "in", rf=[x0 + .36, y0])
    a.mark(t + .32, "step", x0 + .36, y0)
    a.to(t + .27, t + .38, "in", lean=.26, hip=[.12, -.06], stretch=.03)
    free(a, t + .27, t + .37, "in", rh=[.66, .74])
    a.key(t + .36, prop="")
    a.mark(t + .34, mark, x0 + .5, y0 + 1.4)
    free(a, t + .37, t + .48, "out", rh=[.42, .10], lh=[-.34, .20])
    a.to(t + .38, t + .48, "out", lean=.32, stretch=0.0)
    return rest(a, t + .62, t + .88, look=False)


@move("kick", "a leg goes back and kicks something at (x, y): contact 0.24 s after the start, a hop, the foot comes back")
def kick(a, t, x=.60, y=.12, mark="thud"):
    x0, y0 = base(a)
    a.key(t, knee=[1, 1], toe=[1, 1])
    a.to(t, t + .15, "out", rf=[x0 - .30, y0 + .22], lean=.10, hip=[-.04, -.05], look=[.5, .7, -.7])
    if not a.held():
        free(a, t, t + .15, "out", rh=[.10, .30], lh=[-.44, .34])
        free(a, t + .15, t + .24, "in", rh=[.44, .20], lh=[-.10, .30])
    a.to(t + .15, t + .24, "in", rf=[x0 + x - .09, y0 + y], lean=-.16, hip=[-.02, -.02])
    a.mark(t + .24, mark, x0 + x, y0 + y)
    a.to(t + .24, t + .32, "out", rf=[x0 + x - .16, y0 + y + .05])
    a.to(t + .34, t + .50, "s", rf=[x0 + a.foot, y0])
    a.mark(t + .50, "step", x0 + a.foot, y0)
    return rest(a, t + .36, t + .60, look=False)


import bigmoves                                                   # noqa: E402,F401  the bigger movements add themselves to MOVES
