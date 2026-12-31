"""Writes movement for one person in one shot, and turns its contacts into effects and sounds (see acting.py for the channels).

In plan.json:   {"who": "explorer", "at": [1.2, 0.4], "move": [{"do": "walk", "to": 1.4}, {"do": "dig", "at": "L2:3", "times": 2}]}
Each entry is one ready movement from actions.py (list: python tools/catalog.py moves). "at" is a cue or seconds from the start of the shot;
without it the movement starts when the one before it ends. x = metres along the stage line (to the right in the picture) from the person's `at`.

In a planning script (when a shot needs its own acting):
    a = Take(az)                     az = the camera's azimuth in that shot
    a.key(1.2, face="shock")         a value at a moment (seconds from the start of the shot)
    a.to(1.2, 1.5, "out", lean=.3)   hold until 1.2, be there at 1.5
    t = a.walk(0, 1.4)               walk the standing point to 1.4 m along the stage line, feet planted; returns when it ends
    a.mark(1.5, "thud", x=.4)        a contact: its effect and its sound land on that exact frame
    b = a.side(-1)                   the same Take seen in a mirror: what b does to the right happens to the left
    person["acting"], (fx, sfx) = a.out(), effects(a)
"""
import math

import acting as AC
import aim as AIM

REST = dict(root=[0, 0], hip=[0, 0], crouch=0.0, sit=0.0, lean=0.0, arch=0.0, stretch=0.0, tilt=0.0, rf=[.105, 0], lf=[-.105, 0], knee=[1, -1], toe=[1, -1], bend=[1, 1],
            rh=[.25, -.02], lh=[-.25, -.02], rw=[.3, 1.0], lw=[-.3, 1.0], rk=0.0, lk=0.0, look=[0, 0, 0], away=0.0, face="calm",
            prop="", prop_ang=0.0, prop_hand=0, prop_top=0, prop_end="", prop_slack=.08, prop_run=0.0, finger=[], behind=[], snowed=0.0, ru=0, lu=0)


class Take:
    def __init__(s, az=0.0, foot=.105, **start):
        s.foot, s.at, s.scale, s.cam, s.len, s.d = foot, [0, 0, 0], 1.0, None, 99.0, {}
        s.axis = [round(math.cos(math.radians(az)), 4), round(-math.sin(math.radians(az)), 4)]
        s.tr, s.c, s.marks = {}, {**REST, "rf": [foot, 0], "lf": [-foot, 0]}, []
        s.t_first, s.soft = 0.0, False                            # soft: a new movement may take a channel over while the last one still settles (set by expand)
        s.c.update(start)
        for k, v in start.items():
            s.tr[k] = [[0.0, v, "s"]]

    def cut(s, k, t):
        """channel k ends at t with the value it has there"""
        K = s.tr[k]
        v = s.at_time(k, t)
        K[:] = [q for q in K if q[0] < t - 1e-6]
        K.append([round(t, 4), v, "lin"])
        s.c[k] = v

    def at_time(s, k, t):
        """the value of channel k at second t"""
        if k not in s.tr:
            return s.c[k]
        K = s.tr[k]
        v = AC.step(K, t)[0] if k in AC.STEP or k in ("rt", "lt", "prop_end") or isinstance(K[0][1], str) else AC.val(K, t)
        return [round(q, 4) for q in v] if isinstance(v, list) and v and all(isinstance(q, float) for q in v) else v

    def _put(s, k, t, v, ease):
        K = s.tr.setdefault(k, [[s.t_first, s.c[k], "s"]])
        if t < K[-1][0] - 1e-6 and s.soft:
            s.cut(k, t)
        if t < K[-1][0] - 1e-6:
            raise SystemExit(f"movement: '{k}' is keyed at {t:.2f} after {K[-1][0]:.2f}; write each channel in order of time")
        v = list(v) if isinstance(v, (list, tuple)) else v
        if abs(t - K[-1][0]) < 1e-6:
            K[-1] = [K[-1][0], v, ease]
        else:
            K.append([round(t, 4), v, ease])
        s.c[k] = v

    def key(s, t, ease="s", **ch):
        for k, v in ch.items():
            s._put(k, t, v, ease)
        return s

    def to(s, t0, t1, ease="s", **ch):
        """stay as you are until t0, arrive at t1"""
        for k, v in ch.items():
            K = s.tr.setdefault(k, [[s.t_first, s.c[k], "s"]])
            if s.soft and t0 < K[-1][0] - 1e-6:
                s.cut(k, t0)
            if t0 > K[-1][0] + 1e-6:
                s._put(k, t0, s.c[k], "lin")
            s._put(k, t1, v, ease)
        return s

    def mark(s, t, kind, x=0.0, y=0.0, **o):
        """a contact that wants an effect or a sound on that exact frame: (seconds from t0, kind, stage x, height)"""
        s.marks.append(dict(t=round(t, 3), kind=kind, x=x, y=y, **o))

    def side(s, sd):
        """sd = 1: this Take; sd = -1: the same Take in a mirror, so that a movement written to the right goes to the left"""
        return s if sd > 0 else Mirror(s)

    def held(s):
        """the hands that are busy with the thing they hold: ("rh", "lh"), one of them, or none"""
        import puppet as PU
        p = s.c["prop"]
        if not p:
            return ()
        if p in PU.TOOLS or "+" in p or p in BOTH:
            return ("rh", "lh")
        return ("rh",) if not s.c["prop_hand"] else ("lh",)

    # ------------------------------------------------------------ a long tool in two hands
    def grip(s, t, lower, d, gap=.46):
        """both hands take a long tool: lower = the hand at its top end (stage x, height), d = the direction of the blade end in degrees
        (0 = along the stage line, 90 = up). The left hand is the top-end hand (prop_hand 0)."""
        s.tool = [float(lower[0]), float(lower[1]), float(d), gap]
        r = math.radians(d)
        s.key(t, lw=[round(lower[0], 3), round(lower[1], 3)], rw=[round(lower[0] + gap * math.cos(r), 3), round(lower[1] + gap * math.sin(r), 3)])
        return s

    def swing(s, t0, t1, lower, d, ease="s"):
        """turn the tool to direction d while its top-end hand goes to `lower`. The tool turns through the angle,
        so the hands keep their distance and the blade travels on an arc (never through the body)."""
        x0, y0, d0, gap = s.tool
        E = dict(lin=lambda u: u, s=lambda u: u * u * (3 - 2 * u), out=lambda u: 1 - (1 - u) ** 2, **{"in": lambda u: u * u})[ease]
        n = max(2, int(round((t1 - t0) * 30)))
        s.key(t0, "lin", lw=[round(x0, 3), round(y0, 3)], rw=[round(x0 + gap * math.cos(math.radians(d0)), 3), round(y0 + gap * math.sin(math.radians(d0)), 3)])
        for i in range(1, n + 1):
            u = E(i / n)
            x, y, r = x0 + (lower[0] - x0) * u, y0 + (lower[1] - y0) * u, math.radians(d0 + (d - d0) * u)
            s.key(t0 + (t1 - t0) * i / n, "lin", lw=[round(x, 3), round(y, 3)], rw=[round(x + gap * math.cos(r), 3), round(y + gap * math.sin(r), 3)])
        s.tool = [float(lower[0]), float(lower[1]), float(d), gap]
        return s

    def tip(s, L=1.015):
        x, y, d, _ = s.tool
        return x + L * math.cos(math.radians(d)), y + L * math.sin(math.radians(d))

    def last(s, k):
        return s.tr[k][-1][0] if k in s.tr else 0.0

    # ------------------------------------------------------------ walking with planted feet
    def walk(s, t, x1, per=.30, stride=.46, lift=.10, bob=.030, lean=.07, arms=.10, knee=None, look=True, side=.045, dust=None, up=-.02):
        """the root goes to x1 (metres on the stage line); each foot lifts, travels and is planted, and stays there.
        per = seconds a step; stride = longest distance the root covers in a step; up = height of the swinging hands. Returns the time it stands again."""
        x0, y0 = s.c["root"]
        D = abs(x1 - x0)
        if D < .02:
            return t
        sg = 1 if x1 >= x0 else -1
        n = max(2, int(math.ceil(D / stride)) + 1)
        L = D / (n - 1)
        lead, trail = ("rf", "lf") if sg > 0 else ("lf", "rf")
        adv = [L / 2] + [L] * (n - 2) + [L / 2]
        kn = knee if knee is not None else sg
        free = [h for h in ("rh", "lh") if h not in s.held()]     # a hand that carries something does not swing
        s.key(t, knee=[kn, kn], toe=[sg, sg])
        if look:
            s.to(t, t + .14, look=[.62 * sg, .8 * sg, 0])
        s.to(t, t + per * .7, lean=s.c["lean"] + sg * lean)
        r = x0
        for i in range(n):
            ta, tb = t + i * per, t + (i + 1) * per
            f = (lead, trail)[i % 2]
            own = s.foot if f == "rf" else -s.foot
            a = s.c[f][0]
            r1 = r + sg * adv[i]
            b = r1 + sg * L / 2 + own * side / s.foot if i < n - 2 else x1 + own
            s.to(ta, tb, "lin", root=[r1, y0])
            s.to(ta + per * .04, ta + per * .30, "lin", **{f: [a + (b - a) * .20, lift * .78]})
            s.to(ta + per * .30, ta + per * .62, "lin", **{f: [a + (b - a) * .70, lift]})
            s.to(ta + per * .62, ta + per * .93, "lin", **{f: [b, 0]})
            if dust:
                s.mark(ta + per * .93, dust, b, 0)
            sw = -.018 * (1 if f == "rf" else -1)                 # the hips ride over the standing foot
            s.to(ta, ta + per * .5, "out", hip=[sw, bob * .25])
            s.to(ta + per * .5, tb, "in", hip=[0, -bob])
            if arms and free:
                q = sg * arms * (1 if f == "rf" else -1) * (.6 if i in (0, n - 1) else 1)
                s.to(ta, tb, "s", **{h: [(.25 if h == "rh" else -.25) - q, up + abs(q) * .35] for h in free})
            r = r1
        te = t + n * per
        s.to(te - per * .8, te + .10, "back", lean=s.c["lean"] - sg * lean)
        s.to(te, te + .14, "out", hip=[0, 0])
        if arms and free:
            s.to(te, te + .16, "back", **{h: [.25 if h == "rh" else -.25, -.02] for h in free})
        s.key(te, knee=[1, -1], toe=[1, -1])
        return te

    def out(s):
        return dict(axis=s.axis, tracks={k: [[round(q[0], 4), q[1], q[2]] for q in v] for k, v in s.tr.items()})

    def P(s, p, t=0.0):
        """a world point [x, y, z] as [stage x, height]: where this person has to put a hand or a foot to cover it in the picture at t seconds.
        Works for a camera that is given by "on": [x, y, z] and "span"; for any other camera use the channels rt / lt, which aim in the finished picture."""
        c = s.cam or {}
        if not (isinstance(c.get("on"), list) and len(c["on"]) == 3 and not isinstance(c["on"][0], str) and "span" in c):
            raise SystemExit("this movement needs a camera with \"on\": [x, y, z] and \"span\" in its shot, or give it \"node\" / \"rt\" targets")
        return AIM.on(c, s.at, p, t, scale=s.scale)


BOTH = ("weldkit", "weldkit_lit", "ladle_pan", "boxcam", "book_open")      # one-hand things whose second hand has a place of its own


_SWAP = {"rf": "lf", "rh": "lh", "rw": "lw", "rt": "lt", "rk": "lk", "ru": "lu"}
_SWAP.update({v: k for k, v in _SWAP.items()})


def _mir(k, v):
    """the value of a channel as a mirror shows it"""
    if k in ("root", "hip", "rf", "lf", "rh", "lh", "rw", "lw"):
        return [-v[0], v[1]]
    if k in ("lean", "arch", "tilt", "prop_ang"):
        return -v
    if k == "look":
        return [-v[0], -v[1], v[2]]
    if k in ("knee", "toe"):
        return [-v[1], -v[0]]
    if k == "bend":
        return [-q if abs(q) == 2 else q for q in (v[1], v[0])]
    if k == "prop_hand":
        return 1 - v
    if k in ("finger", "behind"):
        return [1 - q for q in v]
    if k == "prop_end" and v and len(v) == 2 and not isinstance(v[0], str):
        return [-v[0], v[1]]
    return v


class _Seen:
    """the present values of a Take in the mirror"""
    def __init__(s, a):
        s.a = a

    def __getitem__(s, k):
        return _mir(k, s.a.c[_SWAP.get(k, k)])

    def get(s, k, d=None):
        return s[k] if _SWAP.get(k, k) in s.a.c else d


class Mirror(Take):
    """writes to another Take what a mirror shows: x and right / left change places"""
    def __init__(s, a):
        s.a, s.c, s.foot, s.scale, s.d, s.len = a, _Seen(a), a.foot, a.scale, a.d, a.len
        s.tr, s.soft, s.t_first = {}, a.soft, a.t_first

    def _put(s, k, t, v, ease):
        s.a._put(_SWAP.get(k, k), t, _mir(k, list(v) if isinstance(v, tuple) else v), ease)

    def to(s, t0, t1, ease="s", **ch):
        s.a.to(t0, t1, ease, **{_SWAP.get(k, k): _mir(k, v) for k, v in ch.items()})
        return s

    def at_time(s, k, t):
        return _mir(k, s.a.at_time(_SWAP.get(k, k), t))

    def last(s, k):
        return s.a.last(_SWAP.get(k, k))

    def mark(s, t, kind, x=0.0, y=0.0, **o):
        s.a.mark(t, kind, -x, y, **{k: -v if k in ("vx", "src") else v for k, v in o.items()})

    def held(s):
        return tuple(_SWAP[h] for h in s.a.held())

    def P(s, p, t=0.0):
        x, y = s.a.P(p, t)
        return [-x, y]


# ------------------------------------------------------------------ contacts -> effects and sounds
GROUND = {                                                        # what flies up from under a boot: colour, dust colour, share of lumps
    "snow": dict(color="#f8fbff", grain="#f8fbff", k=1.0),
    "dust": dict(color="#b08d63", grain="#d9bd92", k=.6),
    "grass": dict(color="#7d9a45", grain="#a9b56a", k=.35),
    "leaves": dict(color="#c9772f", grain="#d9a050", k=.6),
}
SPARK = dict(shape="ball", color="#ffd36a", glow=1.0, gravity=9)


def effects(a, ground=None, fly=True):
    """the marks of a Take as effects and sounds of its shot. ground: "snow", "dust", "grass", "leaves" or None (a hard floor: sounds only)."""
    ax, at = a.axis, a.at
    G_ = GROUND.get(ground)
    W = lambda x, y=0.0, d=0.0: [round(at[0] + (ax[0] * x - ax[1] * d) * a.scale, 3), round(at[1] + y * a.scale, 3), round(at[2] + (ax[1] * x + ax[0] * d) * a.scale, 3)]
    V = lambda vx, vy, vd=0.0: [round(ax[0] * vx - ax[1] * vd, 3), vy, round(ax[1] * vx + ax[0] * vd, 3)]
    fx, sfx = [], []
    snd = lambda kind, t, gain, **o: sfx.append(dict(kind=kind, at=round(max(0, t), 3), gain=gain, **o))

    def kick(t, on, n, seed, **o):
        if G_ and n * G_["k"] >= 1:
            fx.append(dict(dict(kind="kick", at=round(t, 3), on=on, n=int(n * G_["k"]), seed=seed, color=G_["color"], grain=G_["grain"]), **o))

    def snow(t, on, n, seed, **o):                                # the thing itself is snow, whatever the ground is
        fx.append(dict(dict(kind="kick", at=round(t, 3), on=on, n=n, seed=seed), **o))
    for m in a.marks:
        t, k, x, y = m["t"], m["kind"], m["x"], m["y"]
        if t >= a.len:
            continue
        sd = int(t * 100)
        if k == "step":
            kick(t, W(x, .02), 6, sd, speed=.7, r=.028, puffs=2, pr=.11)
            snd("step", t, m.get("gain", -15))
        elif k == "stomp":
            kick(t, W(x, .05, .06), 8, 5, speed=.9, r=.03, puffs=2, pr=.13)
            snd("step", t, -8)
        elif k == "dig":
            kick(t, W(x, y if y > .5 else .06, .06), 18, 3, speed=1.7, r=.046, puffs=4, pr=.22, side=V(-.8, .5))
            snd("thud", t, -9)
            snd("puff", t, -11)
        elif k == "throw":                                        # a shovel-load leaves the blade
            q = dict(kind="toss", at=t, on=W(x, y, .05), v=V(m.get("vx", -3.3), m.get("vy", 2.3)), n=48, r=.058, seed=7)
            if G_ and ground != "snow":
                q.update(color=G_["color"], color2=G_["grain"], grain=G_["grain"], emit=.05)
            fx.append(q)
            snd("swish", t - .06, -9)
            snd("patter", t + .62, -13, dur=.5)
        elif k == "spray":                                        # a spinning tyre throws the ground at somebody; src = stage x of the tyre's foot
            src = m.get("src", x + 1.2)
            fx.append(dict(kind="spray", at=round(t - .14, 3), until=round(t + .62, 3), on=W(src, .10, .10), v=V(-4.6, 3.3), n=170, r=.040, reach=abs(src - x) + .05, hit=.6, seed=9))
            for i, dt in enumerate((.0, .10, .22, .36)):
                snow(t + dt, W(x - .25 + .1 * (i % 2), .75 + .28 * (i % 3), .12), 7, 11 + i, speed=1.1, r=.036, puffs=1, pr=.15, side=V(-1.2, .3))
            snd("hiss", t - .14, -9, dur=.8)
            snd("patter", t, -9, dur=.6)
        elif k == "snowface":                                     # a load of snow lands on somebody: lumps burst off, never a cloud over the face
            snd("thud", t, m.get("gain", -9))
            snow(t, W(x, y, .10), 34, sd, speed=1.9, r=.040, puffs=0)
        elif k == "wipe":                                         # a mitten strokes loose snow off
            snd("swish", t, m.get("gain", -16))
            for i in range(3):
                snow(t + i * m.get("dur", .5) / 3, W(x, y - .05 * i, .06), 7, sd + i, speed=.6, r=.022, puffs=0)
        elif k == "slide":                                        # a body ploughs along the ground
            snd("swish", t, m.get("gain", -9))
            for i in range(4):
                kick(t + i * .05, W(x + .12 * i, .05), 16, sd + i, speed=1.6, r=.042, puffs=4, pr=.2, side=V(1.2, .6, .2))
        elif k == "thud":
            snd("thud", t, m.get("gain", -8))
            kick(t, W(x, .04), 16, sd, speed=1.5, r=.04, puffs=4, pr=.2)
        elif k == "tap":
            snd("tick", t, -9)
        elif k == "pat":
            snd("thud", t, m.get("gain", -17))
        elif k == "knock":
            snd("tick", t, -7)
            snd("thud", t, -15)
        elif k == "clang":
            snd("clang", t, m.get("gain", -9))
            fx.append(dict(kind="burst", at=t, on=W(x, y, .08), n=16, speed=2.6, spread=[.9, .9, .6], up=.5, r=.020, life=.28, **SPARK))
        elif k == "clink":                                        # chain links pulled tight: a sound, nothing flies
            snd("clang", t, m.get("gain", -11))
        elif k == "chop":                                         # an axe in wood: chips
            snd("hit", t, m.get("gain", -8), dur=.35)
            snd("thud", t, -13)
            fx.append(dict(kind="burst", at=t, on=W(x, y, .06), n=14, speed=2.2, spread=[1, .8, .6], up=1.1, r=.035, life=.6, color="#e2b878"))
        elif k == "clunk":                                        # a lever, a latch
            snd("tick", t, -7)
            snd("thud", t, -12)
        elif k == "rustle":                                       # a rake in leaves or grass
            snd("puff", t, m.get("gain", -18), dur=.25)
            kick(t, W(x, .03), 8, sd, speed=.8, r=.03, puffs=0)
        elif k == "wet":                                          # a brush on a wall, a hand in mud
            snd("swish", t, m.get("gain", -20))
        elif k == "write":                                        # a pen goes over paper for dur seconds
            q = 0.0
            while q < m.get("dur", .5):
                snd("scribble", t + q, m.get("gain", -17))
                q += .55
        elif k == "pour":                                         # water runs from a can for dur seconds
            snd("patter", t, m.get("gain", -17), dur=m.get("dur", 1.0))
            for i in range(max(1, int(m.get("dur", 1.0) / .12))):
                fx.append(dict(kind="burst", at=round(t + i * .12, 3), on=W(x, y, .05), n=9, speed=.45, spread=[1, .3, .6], up=.1, r=.022, life=.5, shape="drop", color="#cfe6f2"))
        elif k in ("hit", "creak"):
            snd(k, t, m.get("gain", -10 if k == "hit" else -13))
        elif k in ("slip", "swish"):
            snd("swish", t, -12)
        elif k == "weld":
            for i in range(4):
                fx.append(dict(kind="burst", at=round(t + i * .06, 3), on=W(x, y, .10), n=22, speed=3.2, spread=[.8, .7, .7], up=.6, r=.018, life=.42, **SPARK))
            snd("hiss", t, -13, dur=.3)
        elif k == "flash":                                        # a camera's flash bulb
            fx.append(dict(kind="burst", at=t, on=W(x, y, .1), n=1, speed=.001, spread=[0, 0, 0], up=1, r=.13, life=.13, shape="ball", color="#fffdf0", glow=1.0))
            fx.append(dict(kind="burst", at=t, on=W(x, y, .1), n=16, speed=3.4, spread=[1, 1, .4], up=.2, r=.022, life=.14, shape="ball", color="#fff3c0", glow=1.0))
            snd("pop", t, -10)
        elif k == "breath":                                       # breath in the cold
            fx.append(dict(kind="puffs", at=t, on=W(x, y, .12), n=3, speed=.35, r=.07, life=.7, up=.12, color="#f6f9ff", alpha=.30))
        elif k == "splash":
            fx.append(dict(kind="burst", at=t, on=W(x, y), n=40, speed=3.0, spread=[1, .6, 1], up=1.4, r=.05, life=.8, shape="drop", color="#cfe6f2"))
            snd("splash", t, -9)
        else:
            raise SystemExit(f"no contact called '{k}' (see effects in lib/takes.py)")
    return (fx if fly else []), sfx


# ------------------------------------------------------------------ plan.json -> tracks
def begin(a, spec, moves):
    """what is already in the hand on the first frame: the tool of the first movement that needs one"""
    import actions
    import puppet as PU
    if "prop" in spec.get("start", {}) or "prop" in a.tr:
        return
    for q in moves:
        name = q.get("do")
        if name in ("pick_up", "take"):
            return
        thing = actions.tool_of(name, q)
        if thing:
            b = a.side(-1 if q.get("side", 1) in ("left", -1) else 1)
            b.key(a.t_first, prop=thing, prop_hand=actions.MOVES[name].hand)
            h = b.held()
            keep = lambda k: k not in spec.get("start", {})
            if len(h) == 2 and thing in PU.TOOLS:
                b.key(a.t_first, **{k: v for k, v in actions.CARRY.items() if keep(k)})
            elif keep("rh"):
                b.key(a.t_first, rh=[.30, .10])
            return


def settle(a, t):
    """somebody is called to the next movement in the middle of this one: everything stops where it is, feet in the air come down"""
    for k in list(a.tr):
        if a.tr[k][-1][0] > t + 1e-6:
            a.cut(k, t)
    a.marks = [m for m in a.marks if m["t"] <= t + .02]
    x, y = a.c["root"]
    g = min(a.c["rf"][1], a.c["lf"][1], y)
    if y - g < .5 and y > g + .02 and a.c["sit"] < .1:            # caught in the air
        a.to(t, t + .10, "in", root=[x, round(g if g < y - .02 else y, 4)])
    for f in ("rf", "lf"):
        if .01 < a.c[f][1] - a.c["root"][1] < .5:
            a.to(t, t + .09, "in", **{f: [a.c[f][0], a.c["root"][1]]})


def after_cut(a, last, p):
    """the pose somebody had at the end of the shot before, as the start of this one (they stand at this shot's own `at`)"""
    T = last.len
    x, y = last.at_time("root", T)
    for k in last.tr:
        v = last.at_time(k, T)
        if k in ("root", "rf", "lf", "rw", "lw") or (k == "prop_end" and v and len(v) == 2):
            v = [round(v[0] - x, 4), round(v[1] - y, 4)]
        if k in ("rf", "lf") and v[1] < .4:
            v = [v[0], 0.0]
        a.c[k] = v
        a.tr[k] = [[a.t_first, v, "s"]]


def expand(plan, shots, clock, ground=lambda s: None):
    """replaces every "move" of the plan by keyed movement and adds its effects and sounds to the shot. shots = the plan's shots with their start and end times.
    On a person: "start": {channel: value} the first pose    "carry_on": true  starts in the pose they had at the end of the shot before
    "together": true  people with the same movement do it in step (else each one starts a little after the other, as people do)"""
    import actions
    before = {}
    for raw, s in zip(plan["shots"], shots):
        now, same = {}, {}
        for c in raw.get("cast", []):
            if "move" not in c:
                continue
            who = f"shot {s['id']}, {c.get('id', c['who'])}"
            p = c.get("at")
            if not isinstance(p, list):
                raise SystemExit(f'{who}: "move" needs "at": [x, z] or [x, y, z] in metres')
            moves = [dict(q) for q in (c["move"] if isinstance(c["move"], list) else [c["move"]])]
            for q in moves:
                name = q.get("do")
                if name not in actions.MOVES:
                    import difflib
                    near = difflib.get_close_matches(str(name), actions.MOVES, 3)
                    raise SystemExit(f"{who}: no movement called '{name}'" + (f"; did you mean {', '.join(near)}?" if near else "") + "  List: python tools/catalog.py moves")
                for k in ("at", "until", "peak", "pull"):         # times may be cues
                    if k in q and not (k == "pull" and name != "steer"):
                        q[k] = q[k] if isinstance(q[k], (int, float)) and q[k] < 0 else clock.at(q[k], s["t0"]) - s["t0"]
            cam = raw.get("cam", {})
            a = Take(c.get("stage", cam.get("az", 0)), **c.get("start", {}))
            a.at, a.scale, a.cam, a.len, a.who, a.soft = (p if len(p) == 3 else [p[0], 0, p[1]]), c.get("scale", 1.0), cam, s["t1"] - s["t0"], c["who"], True
            a.d = (plan.get("_cast") or {}).get(c["who"], {})
            wait_ = 0.0
            if not c.get("together"):                             # a group never moves like one machine
                key = (moves[0]["do"], round(moves[0].get("at", 0), 2))
                wait_ = (0, .13, .07, .21, .16, .27, .10)[same.get(key, 0) % 7]
                same[key] = same.get(key, 0) + 1
            t = min([0.0] + [q["at"] for q in moves if "at" in q])
            a.t_first = t
            for K in a.tr.values():
                K[0][0] = t
            if c.get("carry_on"):
                me = c.get("id", c["who"])
                if me not in before:
                    raise SystemExit(f'{who}: "carry_on" needs the same person with a "move" in the shot before')
                after_cut(a, before[me], p)
            begin(a, c, moves)
            for i, q in enumerate(moves):
                name = q.pop("do")
                if "at" in q:
                    n = q.pop("at") + wait_
                    if n < t - .03:
                        settle(a, n)
                    t = n
                elif i == 0:
                    t += wait_
                try:
                    t = actions.MOVES[name](a, t, **q) or t
                except TypeError as e:
                    if "argument" not in str(e):
                        raise
                    raise SystemExit(f"{who}, movement '{name}': {e}. Its settings: {actions.usage(name)}")
                except SystemExit as e:
                    raise SystemExit(f"{who}, movement '{name}': {e}")
            if t < a.len - .5 and c.get("idle", True):            # nobody stands frozen at the end of a shot
                (actions.ride if "ride" in c else actions.wait)(a, t)
            if a.t_first < 0:                                     # began before the shot: cut it at the first frame
                for K in a.tr.values():
                    if K[0][0] < 0:
                        i = max(j for j, q in enumerate(K) if q[0] <= 1e-6)
                        if K[i][0] < -1e-6 and i + 1 < len(K):
                            K[:i + 1] = resume(a, K, i)
                        else:
                            K[:i + 1] = [[0.0, K[i][1], K[i][2]]]
                a.marks = [m for m in a.marks if m["t"] >= 0]
            now[c.get("id", c["who"])] = a
            c.pop("move")
            c["acting"] = a.out()
            c.setdefault("fidget", False)
            c.setdefault("react", False)
            fx, sfx = effects(a, c.get("ground_kind", raw.get("underfoot", ground(raw))), fly="ride" not in c)
            for f in fx:
                if len(p) == 2:
                    f["land"] = True                              # its height is measured from the ground of the place
            if c.get("contacts", True):
                raw["fx"] = raw.get("fx", []) + fx
                raw["sfx"] = raw.get("sfx", []) + sfx
        before = now


def resume(a, K, i):
    """a key movement that is under way at second 0: its rest as small steps, so that it goes on along the same curve"""
    k = next(k for k, v in a.tr.items() if v is K)
    if k in AC.STEP or isinstance(K[i][1], (str, tuple)) or k in ("rt", "lt", "prop_end"):
        return [[0.0, K[i][1], "lin"]]
    e, out, n = K[i + 1][0], [], 0
    while n / 30 < e - 1e-3:
        out.append([round(n / 30, 4), a.at_time(k, n / 30), "lin"])
        n += 1
    K[i + 1][2] = "lin"
    return out
