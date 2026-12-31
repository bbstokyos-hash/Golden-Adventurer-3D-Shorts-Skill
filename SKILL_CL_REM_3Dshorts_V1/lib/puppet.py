"""Drawn character rig.

draw(design, state) returns a list of flat shapes in metres, origin between the feet, y up.
Shape: dict(p=[[x,y],...], c="#rrggbb") plus optional
  a  opacity            k  clip polygon (shape only shows inside it)
  r  radial gradient    [cx, cy, r0, r1, colour]  base colour inside r0, to `colour` at r1
  l  linear gradient    [x0, y0, x1, y1, colour]  base colour at point 0, to `colour` at point 1
Both renderers only fill these shapes, so a character is identical in either one.
"""
import math
import numpy as np

INK = "#1d1320"
HEAD = (0.300, 0.298)          # half width, half height in metres
BODY_W, BODY_H, LEG = 0.212, 0.58, 0.72
LIMB = 0.036                   # arm / leg line width
OUT = 0.030                    # average outline width

FACES = {  # eyes, lid (1 open .. 0 shut), brow angle (+ angry), brow lift, mouth, one brow higher
    "calm":    ("lid", .66, 0, .004, "flat"),      "deadpan": ("lid", .50, .02, -.010, "line"),
    "smug":    ("lid", .52, .10, .004, "smirk", .026), "happy": ("arc", 1, -.15, .020, "smile"),
    "grin":    ("lid", .72, .24, .002, "teeth", .012), "laugh": ("arc", 1, -.10, .028, "laugh"),
    "angry":   ("lid", .62, .48, -.022, "frown"), "shout":  ("lid", .80, .50, -.014, "shout"),
    "shock":   ("ring", 1, -.18, .040, "oh"),     "worry":  ("ring", 1, -.42, .026, "wave"),
    "sad":     ("lid", .56, -.48, .012, "frown"), "think":  ("lid", .62, .12, .012, "side", .030),
    "strain":  ("squeeze", 1, .38, -.012, "grid"), "sleep": ("shut", 0, 0, .004, "flat"),
    "awe":     ("dot", 1, -.22, .034, "oh"),      "wink":   ("wink", .72, .06, .010, "smirk", .020),
    "proud":   ("shut", 0, -.10, .022, "smile"),  "doubt":  ("lid", .48, .22, -.006, "side", .034),
}
# hand targets (right, left) in body units: x sideways from centre, y up from the hips
POSES = {
    "rest":   ((.25, -.02), (-.25, -.02)),  "hips":  ((.205, .12), (-.205, .12)),
    "point":  ((.62, .52), (-.25, -.02)),   "up":    ((.46, 1.02), (-.46, 1.02)),
    "hold":   ((.16, .26), (-.10, .24)),    "carry": ((.30, .22), (.04, .20)),
    "think":  ((.12, .56), (-.14, .20)),    "shrug": ((.50, .34), (-.50, .34)),
    "wave":   ((.52, .92), (-.25, -.02)),   "cross": ((-.15, .25), (.15, .30)),
    "push":   ((.52, .40), (.42, .30)),     "down":  ((.34, .02), (.10, .0)),
    "raise":  ((.30, .88), (-.22, .10)),    "grab":  ((.46, .20), (.36, .10)),
    "offer":  ((.50, .30), (-.22, .0)),     "face":  ((.20, .70), (-.20, .70)),
    "salute": ((.24, .86), (-.25, -.02)),   "behind": ((.12, .10), (-.12, .10)),   "plead": ((.13, .36), (.03, .34)),
    "fists":  ((.34, .40), (-.34, .40)),    "run":   ((.34, .42), (-.30, .10)),
    "cower":  ((.18, .80), (-.18, .80)),    "shield": ((.36, .78), (.10, .62)),    "reach": ((.62, .62), (.50, .46)),
    "press":  ((.12, .16), (-.04, .18)),    "binoc": ((.135, .70), (-.135, .70)),    "flail": ((.58, .86), (-.60, .62)),
    "steer":  ((.36, .34), (.22, .22)),     "belly": ((.14, .14), (-.14, .14)),    "wipe":  ((.10, .84), (-.25, -.02)),
}


def _ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def elbow(d, hx, hy, i, prop=None):
    """which way an elbow points (-1 to 1) for a hand at hx, hy in body units; worked out on the body itself, so bending over changes nothing"""
    sd, tall = 1 if i == 0 else -1, d.get("tall", 1)
    sm = lambda q: min(1, max(0, q)) ** 2 * (3 - 2 * min(1, max(0, q)))
    vx, vy = hx - sd * BODY_W * d.get("wide", 1) * .74, hy * tall - BODY_H * tall * .82
    low = sm((-.45 * abs(vx) - .05 - vy) / .14 + .5)
    crossing = sm((-hx * sd - .02) / .10) * sm((.05 - vy) / .12 + .5)
    chin = 0 if prop == "binoculars" else sm((.22 - abs(hx)) / .07) * sm((hy - .42) / .10)
    return sd * (2 * max(low, crossing, chin) - 1)


def _keys(u, K):
    """K = [(phase, right hand, left hand, lean, crouch), ...]; eased in between, last key joins the first"""
    K = K + [(1.0, *K[0][1:])]
    for a, b in zip(K, K[1:]):
        if a[0] <= u < b[0]:
            k = _ease((u - a[0]) / (b[0] - a[0]))
            mix = lambda p, q: tuple(x + (y - x) * k for x, y in zip(p, q))
            return dict(hands=(mix(a[1], b[1]), mix(a[2], b[2])), lean=a[3] + (b[3] - a[3]) * k, crouch=a[4] + (b[4] - a[4]) * k)


def work(kind, u, t):
    """whole-body work that repeats; u = 0..1 through one go. Contact is at u = HIT[kind]."""
    if kind == "swing":                                           # sledge or axe: 8 frames up, hold, 2 to 3 frames down, settle
        s = _keys(u, [(0, (.56, .04), (.34, .26), .50, .42), (.10, (.54, .10), (.33, .30), .46, .36), (.27, (.44, .92), (.24, .72), .08, .10), (.42, (-.40, 1.14), (-.24, .90), -.26, .0), (.60, (-.46, 1.12), (-.28, .92), -.32, .0), (.65, (.36, 1.02), (.14, .84), .10, .16), (.70, (.60, .02), (.36, .24), .56, .46), (.80, (.57, .08), (.35, .28), .50, .40)])
        if .62 < u < .78:
            s["smear"] = (1.5 * (1 - abs(u - .70) / .08),)
        return {**s, "stance": 1.1, "tilt": -.10 + .2 * s["lean"], "past": True}
    if kind == "dig":
        s = _keys(u, [(0, (.42, -.06), (.14, .34), .62, .55), (.22, (.44, -.16), (.18, .28), .74, .70), (.50, (.46, .34), (.14, .24), .20, .12), (.57, (.36, .86), (.16, .58), -.04, .04), (.64, (-.06, 1.04), (.10, .72), -.20, .0), (.73, (.38, .80), (.18, .58), .02, .08), (.86, (.44, .30), (.16, .40), .34, .3)])
        return {**s, "stance": .9, "past": True}
    if kind == "crank":
        a = 2 * math.pi * u
        return dict(hands=((.46 + .13 * math.cos(a), .30 + .15 * math.sin(a)), (.40 + .13 * math.cos(a), .24 + .15 * math.sin(a))), lean=.34 + .12 * math.cos(a), crouch=.25 - .12 * math.sin(a), stance=.8)
    if kind == "push":                                            # shoulder to something heavy, feet slipping
        a = 2 * math.pi * u
        return dict(hands=((.50, .62 + .02 * math.sin(a * 2)), (.44, .40)), lean=.62 + .05 * math.sin(a), crouch=.30 + .06 * math.cos(a), feet=((-.10 + .10 * math.sin(a), max(0, .07 * math.cos(a))), (-.44 - .10 * math.sin(a), max(0, -.07 * math.cos(a)))), knee=(1, 1), toe=(1, 1), sway=.16)
    if kind == "pull":
        a = 2 * math.pi * u
        return dict(hands=((.52, .34), (.42, .26)), lean=-.44 - .10 * math.sin(a), crouch=.42 + .08 * math.sin(a), stance=1.0)
    if kind == "run":                                             # on the spot: for running with a moving camera
        a = 2 * math.pi * u
        f = lambda o: (.36 * math.cos(a + o) + .02, max(0, -math.sin(a + o)) * .26)
        return dict(hands=((.24 - .30 * math.cos(a), .20 + .15 * abs(math.cos(a))), (.08 + .30 * math.cos(a), .20 + .15 * abs(math.cos(a)))), lean=.34, crouch=.10, bob=.07 * abs(math.sin(a)), feet=(f(0), f(math.pi)), knee=(1, 1), toe=(1, 1))
    if kind == "flail":
        a = 2 * math.pi * u
        return dict(hands=((.50 + .08 * math.sin(a), .80 + .26 * math.cos(a)), (-.50 + .08 * math.sin(a), .80 - .26 * math.cos(a))), lean=.10 * math.sin(a), crouch=.06 + .06 * math.cos(a * 2), stance=.5, tilt=.16 * math.sin(a + .6))
    if kind == "crouchwalk":
        a = 2 * math.pi * u
        f = lambda o: (.24 * math.cos(a + o), max(0, -math.sin(a + o)) * .12)
        return dict(hands=((.34, .70), (.20, .52)), lean=.40, crouch=.55, bob=.03 * abs(math.sin(a)), feet=(f(0), f(math.pi)), knee=(1, 1), toe=(1, 1))
    if kind == "blow":                                            # fills the chest, then blows out a candle
        s = _keys(u, [(0, (.20, .10), (-.20, .10), .0, .0), (.45, (.26, .20), (-.26, .20), -.26, .0), (.62, (.16, .20), (-.16, .20), .34, .12), (.90, (.16, .18), (-.16, .18), .34, .12)])
        return {**s, "stance": .4}
    a = 2 * math.pi * u
    if kind == "pour":                                            # a jug almost too heavy for him: he leans over the water, knees giving and pushing back
        return dict(hands=((.48, .20), (.22, .40)), lean=.05 + .075 * math.sin(a), crouch=.20 + .13 * math.sin(a + 1.0), stance=.95, tilt=.07 + .05 * math.sin(a - .6), sway=-.05 + .03 * math.sin(a + .4))
    if kind == "lug":                                             # carries it: leans back against the weight, rocks from foot to foot
        return dict(hands=((.40, .20), (.16, .10)), lean=-.20 + .05 * math.sin(a), crouch=.12 + .07 * abs(math.sin(a)), stance=.75, tilt=.03 * math.sin(a), sway=-.05 + .045 * math.sin(a))
    if kind == "lugwalk":                                         # the same with short heavy steps
        f = lambda o: (.24 * math.cos(a + o) - .05, max(0, -math.sin(a + o)) * .15)
        return dict(hands=((.40, .20), (.16, .10)), lean=-.13 + .05 * math.sin(2 * a), crouch=.15, bob=.045 * abs(math.sin(a)), feet=(f(0), f(math.pi)), knee=(-1, -1), toe=(1, 1), sway=-.04 + .03 * math.sin(a))
    if kind == "haulstep":                                        # drags something very heavy one slow step at a time: the planted foot stays where it is
        f = lambda o: (.155 * math.cos(a + o) - .16, max(0, -math.sin(a + o)) * .11)
        return dict(hands=((.50, .36), (.40, .28)), lean=.34 + .07 * math.sin(2 * a), crouch=.34 + .06 * math.cos(2 * a), feet=(f(0), f(math.pi)), knee=(-1, -1), toe=(1, 1), sway=.02)
    if kind == "shakejug":                                        # shakes the last drop out
        return dict(hands=((.44, .50), (.22, .62)), lean=.02 + .10 * math.sin(a), crouch=.10 + .12 * abs(math.sin(a)), stance=.8, tilt=.10 * math.sin(a + 1))
    raise SystemExit(f"no work called {kind}; there are: swing dig crank push pull run flail crouchwalk blow pour lug lugwalk haulstep shakejug")


HIT = dict(swing=.70, dig=.22)


def _n(seed, t, f=1.0):
    """smooth noise -1..1"""
    return (math.sin(t * f * 1.9 + seed * 1.7) + math.sin(t * f * 3.1 + seed * 4.3) * .6 + math.sin(t * f * .83 + seed * 9.1)) / 2.6


def ring(cx, cy, rx, ry, n=64, sq=2.0, wob=None):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    x = np.sign(c) * np.abs(c) ** (2 / sq) * rx
    y = np.sign(s) * np.abs(s) ** (2 / sq) * ry
    if wob is not None:
        k = 1 + wob[0] * np.cos(a * 2 + wob[1]) + wob[0] * .7 * np.cos(a * 3 + wob[1] * 2.3)
        x, y = x * k, y * k
    return np.stack([x + cx, y + cy], 1)


def rot(p, ang, o=(0, 0)):
    p = np.asarray(p, float)
    c, s = math.cos(ang), math.sin(ang)
    return (p - o) @ np.array([[c, s], [-s, c]]) + o


def grow(p, w, seed=0, vary=.38):
    """outline: push a closed polygon outwards; always thinner at the upper left and heavier at the lower right, like a brush line"""
    p = np.asarray(p, float)
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    L = np.hypot(d[:, 0], d[:, 1]) + 1e-9
    nrm = np.stack([d[:, 1], -d[:, 0]], 1) / L[:, None]
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        nrm = -nrm
    a = np.linspace(0, 2 * np.pi, len(p), endpoint=False)
    k = 1 + vary * (1.15 * (nrm[:, 0] * .62 - nrm[:, 1] * .78) + .12 * np.sin(2 * a + seed))      # thin where the light comes from, heavy at the lower right
    return p + nrm * (w * k)[:, None]


def stroke(pts, w0, w1=None):
    """tapered line as a closed polygon with round ends"""
    p = np.asarray(pts, float)
    w1 = w0 if w1 is None else w1
    d = np.gradient(p, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9
    nn = np.stack([-d[:, 1], d[:, 0]], 1) / L
    w = np.linspace(w0, w1, len(p))[:, None] / 2
    a0 = math.atan2(-nn[0, 1], -nn[0, 0])
    a1 = math.atan2(nn[-1, 1], nn[-1, 0])

    def cap(c, r, a):
        return [c + r * np.array([math.cos(a - k), math.sin(a - k)]) for k in np.linspace(0, math.pi, 7)[1:-1]]
    return np.vstack([p + nn * w, cap(p[-1], w[-1, 0], a1), (p - nn * w)[::-1], cap(p[0], w[0, 0], a0)])


def curve(a, b, c, n=14):
    t = np.linspace(0, 1, n)[:, None]
    a, b, c = map(np.asarray, (a, b, c))
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c


def joint(a, b, l1, l2, bend):
    """two-bone reach: returns (elbow, hand), hand clamped to reach"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = b - a
    d = float(np.hypot(*v)) + 1e-9
    m = (l1 + l2) * .995
    if d > m:
        b = a + v / d * m
        d, v = m, b - a
    x = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - x * x, 0))
    u = v / d
    return a + u * x + np.array([-u[1], u[0]]) * h * bend, b


def _rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def shade(hexc, k):
    v = [x * k if k <= 1 else x + (255 - x) * (k - 1) for x in _rgb(hexc)]
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, round(x)))) for x in v)


def mixc(a, b, k):
    return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * k)) for x, y in zip(_rgb(a), _rgb(b)))


class Pen:
    def __init__(s):
        s.o = []

    def fill(s, p, c, **k):
        d = dict(p=np.round(np.asarray(p), 4).tolist(), c=c)
        for a, v in k.items():
            if v is not None:
                d[a] = np.round(np.asarray(v), 4).tolist() if a == "k" else v
        s.o.append(d)

    def inked(s, p, c, w=OUT, seed=0, **k):
        s.fill(grow(p, w, seed), INK)
        s.fill(p, c, **k)

    def line(s, pts, w, c=INK, w1=None, **k):
        s.fill(stroke(pts, w, w1), c, **k)


# ---------------------------------------------------------------- face
def spl(pts, n=40):
    """smooth open line through the given points"""
    p = np.asarray(pts, float)
    g = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    m = len(p) - 1
    for i in range(m):
        a, b, c, d = g[i:i + 4]
        t = np.linspace(0, 1, max(3, n // m), endpoint=i == m - 1)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out)


def _mouth(P, shape, x, y, s):
    """s = width scale"""
    w = .052 * s
    dark, tongue, tooth = "#2a1320", "#d4566a", "#fffdf8"
    if shape == "flat":                                          # a small closed mouth: a lens, not a line
        P.fill(np.vstack([curve((x - w * .62, y), (x - w * .1, y + .016), (x + w * .62, y + .002), 10), curve((x + w * .62, y + .002), (x, y - .020), (x - w * .62, y), 10)]), INK)
    elif shape == "line":
        P.line(curve((x - w, y + .002), (x, y - .004), (x + w, y + .002)), .014, INK, .011)
    elif shape == "side":
        P.line(curve((x - w * .3, y - .008), (x + w * .5, y + .012), (x + w * 1.2, y + .002)), .016, INK, .009)
    elif shape == "smirk":
        P.line(spl([(x - w * .8, y - .004), (x + w * .1, y - .020), (x + w * .9, y + .006), (x + w * 1.2, y + .030)], 18), .010, INK, .016)
        P.line(curve((x + w * 1.02, y + .040), (x + w * 1.28, y + .034), (x + w * 1.34, y + .016)), .009, INK, .005)
    elif shape == "smile":
        P.line(curve((x - w * 1.1, y + .016), (x, y - .050), (x + w * 1.1, y + .016)), .015, INK, .015)
        for sd in (-1, 1):
            P.line(curve((x + sd * w * .92, y + .024), (x + sd * w * 1.14, y + .022), (x + sd * w * 1.26, y + .008)), .009, INK, .004)
    elif shape == "frown":
        P.line(curve((x - w * .95, y - .020), (x, y + .032), (x + w * .95, y - .020)), .015, INK, .013)
    elif shape == "wave":
        t = np.linspace(-1, 1, 26)
        P.line(np.stack([x + t * w * 1.1, y + .011 * np.sin(t * 6.4)], 1), .014)
    elif shape == "oh":
        P.fill(ring(x, y - .008, .027 * s, .034 * s, 30, 2.2, (.03, 1)), INK)
        P.fill(ring(x + .001, y - .019, .016 * s, .014 * s), tongue)
    elif shape in ("laugh", "shout", "open", "teeth", "grid"):
        h = {"laugh": .088, "shout": .092, "open": .046, "teeth": .050, "grid": .060}[shape] * s
        W = {"laugh": 1.55, "shout": 1.15, "open": .80, "teeth": 1.70, "grid": 1.05}[shape] * w
        t = np.linspace(0, np.pi, 18)
        if shape == "grid":
            m = ring(x, y - .006, W, h * .60, 40, 4.6, (.015, 2))
        elif shape == "shout":
            u = np.linspace(0, 2 * np.pi, 44, endpoint=False)     # wider at the top, leaning a little
            m = np.stack([x + np.cos(u) * W * (1 + .16 * np.sin(u)) + .006 * np.sin(u), y - h * .12 + np.sin(u) * h * .64], 1)
        else:
            up = np.stack([x - W * np.cos(t), y + (.014 if shape != "open" else .004) - .014 * np.sin(t)], 1)
            lo = np.stack([x + W * np.cos(t), y + .004 - h * np.sin(t) ** .75], 1)
            m = np.vstack([up, lo])
        P.fill(grow(m, .0125, 1, .18), INK)
        P.fill(m, dark)
        if shape in ("laugh", "shout"):
            cut = y - h * (.10 if shape == "laugh" else -.26)
            P.fill(ring(x + .004, y - h * (.84 if shape == "laugh" else .74), W * .60, h * .34), tongue, k=m)
            P.fill([[x - W * 1.3, y + h], [x + W * 1.3, y + h], [x + W * 1.3, cut], [x - W * 1.3, cut]], tooth, k=m)
            P.line([(x - W * 1.3, cut), (x + W * 1.3, cut)], .006, k=m)
        elif shape == "open":
            P.fill(ring(x, y - h * .95, W * .62, h * .36), tongue, k=m)
        else:
            mid = y - h * .42 if shape == "teeth" else y - .006
            P.fill(m, tooth)
            for q in np.linspace(-.66, .66, 5 if shape == "teeth" else 4):
                P.line([(x + q * W, y - h), (x + q * W * 1.04, y + h)], .0065, k=m)
            P.line([(x - W, mid), (x + W, mid)], .0065, k=m)


def _face(P, d, st, seed):
    """small features close together, sliding over the head towards whatever the person looks at"""
    f = st["face"]
    eyes, lid, ang, lift, mouth, odd = f["eyes"], f["lid"], f["ang"], f["lift"], f["mouth"], f.get("odd", 0)
    yaw = 0                                                      # drawn straight on; draw() turns the whole face with the head
    cx = st.get("gx", 0) * .014 + .006 * math.sin(seed)
    cy = (-.052 if d.get("hat") else -.036) + st.get("pitch", 0) * .06 + st.get("gy", 0) * .026
    glasses, gc = d.get("glasses"), d.get("glasses_c", INK)
    sp = {"ring": .070, "dot": .070}.get(eyes, .080)
    sp = (.080 if glasses else sp) * (1 - .10 * abs(yaw))
    lid = lid * (1 - st.get("blink", 0))
    ey = cy + .030
    if d.get("cheeks"):
        for sd in (-1, 1):
            P.fill(ring(cx + sd * .128, ey - .078, .034, .022), "#f08f86", a=.45)
    for sd in (-1, 1):
        far = 1 - .14 * max(0, sd * yaw)                         # the far eye narrows on a turn
        x, y = cx + sd * sp, ey
        gx, gy = st.get("gx", 0) * .010, st.get("gy", 0) * .010
        if glasses:
            P.fill(ring(x, y, .066 * far, .064), "#e9f3fb", a=.85)
        if eyes == "ring" and lid > .35:
            r = .048
            P.fill(ring(x, y, (r + .012) * far, r + .013, 40, 2.0, (.02, seed + sd)), INK)
            P.fill(ring(x, y, r * far, r), "#fffefb")
            P.fill(ring(x + gx * 1.7, y + gy * 1.6, .0150, .0165), INK)
        elif eyes == "arc":
            P.line(curve((x - .044, y - .014), (x + sd * .004, y + .060), (x + .044, y - .014)), .016, INK, .016)
        elif eyes == "squeeze":
            P.line([(x + sd * .036, y + .032), (x - sd * .030, y + .002), (x + sd * .036, y - .030)], .015)
        elif eyes == "wink" and sd > 0:                          # one eye squeezed shut in a happy bow
            P.line(curve((x - .042, y - .010), (x, y + .024), (x + .042, y - .010)), .018)
        elif eyes == "shut" or lid < .16:
            P.line(curve((x - .042, y + .004), (x, y - .012), (x + .042, y + .004)), .015)
        elif eyes == "dot":
            P.fill(ring(x + gx, y + gy * .5, .0265 * far, .037 * max(.2, min(1, lid * 1.4)), 36), INK)
        else:                                                    # heavy lid: the pupil hangs from a straight line
            ry, a = .043, ang * sd * .45
            top = y + ry * (2 * min(lid, 1) - 1) * .92
            e = ring(x + gx, y + gy * .4 - .002, .0315 * far, ry, 44)
            line = lambda q: top + math.tan(a) * (q - x)
            e[:, 1] = np.minimum(e[:, 1], line(e[:, 0]))
            P.fill(e, INK)
            i, o = x - sd * .042 * far, x + sd * .054 * far
            P.line([(i, line(i)), (x, line(x) + .003), (o, line(o) - .003)], .018, INK, .014)
        if glasses:
            o = ring(x, y, .066 * far, .064, 44, 2.0 if glasses != "square" else 3.6, (.012, seed + sd))
            P.line(np.vstack([o, o[:3]]), .0145, gc)
            P.line(curve((x - .040, y + .022), (x - .034, y + .040), (x - .012, y + .046)), .007, "#ffffff", .003, a=.9)
        hi = lift + (odd if sd > 0 else -odd * .35)
        bw, by = .060 * far, y + .088 + hi + (.012 if glasses else 0)
        b = rot(curve((x - sd * bw, by - .006), (x - sd * .004, by + .020), (x + sd * bw * 1.08, by - .004), 16), ang * sd * .85, (x, by))
        P.line(b, .036 * d.get("brows", 1), d.get("brow_c", INK), .020)
    if glasses:
        P.line(curve((cx - .026, ey + .012), (cx, ey + .026), (cx + .026, ey + .012)), .012, gc)
        for back in (-1, 1):                                     # the arms of the glasses run to the ears
            P.line(np.linspace((cx + back * (sp + .064), ey + .012), (back * HEAD[0] * .985, ey + .030), 12), .012, gc)
    c = d.get("beard_c", d.get("hair_c", "#3b2a22"))
    mo, bd = d.get("moustache"), d.get("beard")
    big = (st.get("viseme") or mouth) in ("laugh", "shout", "teeth", "grid")
    mx, my = cx + yaw * .010, ey - (.098 if not mo else .112) - (.004 if big else 0)
    if bd == "goatee":
        _beard(P, d, bd, c, mx, my, seed)
    _mouth(P, st.get("viseme") or mouth, mx, my, d.get("mouth", 1) * (.95 if mo else 1))
    if mo:
        y = ey - .062
        lo, hi = shade(c, .62), shade(c, 1.35)
        if mo == "brush":
            q = np.vstack([spl([(mx - .104, y - .040), (mx - .084, y + .002), (mx - .040, y + .026), (mx, y + .014), (mx + .040, y + .026), (mx + .084, y + .002), (mx + .104, y - .040)], 36),
                           spl([(mx + .104, y - .040), (mx + .058, y - .030), (mx, y - .016), (mx - .058, y - .030), (mx - .104, y - .040)], 24)])
            P.inked(q, c, .012, seed, l=[0, y + .03, 0, y - .04, lo])
            for u in np.linspace(-.080, .080, 11):
                P.line(curve((mx + u * .55, y + .020), (mx + u * .9, y + .004), (mx + u * 1.1, y - .028)), .006, hi if int(u * 999) % 3 == 0 else lo, .002, k=q)
        elif mo == "walrus":
            q = np.vstack([spl([(mx - .118, y - .070), (mx - .108, y - .010), (mx - .050, y + .028), (mx, y + .016), (mx + .050, y + .028), (mx + .108, y - .010), (mx + .118, y - .070)], 36),
                           spl([(mx + .118, y - .070), (mx + .066, y - .034), (mx, y - .020), (mx - .066, y - .034), (mx - .118, y - .070)], 24)])
            P.inked(q, c, .012, seed, l=[0, y + .03, 0, y - .07, lo])
            for u in np.linspace(-.10, .10, 13):
                P.line(curve((mx + u * .5, y + .020), (mx + u * .9, y - .004), (mx + u * 1.08, y - .050)), .006, lo, .002, k=q)
        else:                                                    # curled, waxed ends
            for sd in (-1, 1):
                q = [(mx + sd * .004, y + .006), (mx + sd * .046, y - .012), (mx + sd * .096, y - .020), (mx + sd * .130, y + .008), (mx + sd * .118, y + .034)]
                if eyes == "ring" and lid > .35:                  # wide eyes reach lower: the waxed ends stay under them, or they look like spectacles
                    q = [(mx + sd * .004, y + .001), (mx + sd * .046, y - .022), (mx + sd * .102, y - .034), (mx + sd * .148, y - .018), (mx + sd * .150, y + .010)]
                P.line(spl(q, 26), .040, INK, .012)
                P.line(spl(q, 26), .020, c, .003)


def _beard(P, d, kind, c, mx, my, seed):
    hw, hh = HEAD
    lo, hi = shade(c, .66), shade(c, 1.3)
    if kind == "goatee":
        q = np.vstack([spl([(mx - .040, my - .030), (mx, my - .022), (mx + .040, my - .030)], 10), spl([(mx + .040, my - .030), (mx + .030, my - .085), (mx + .004, my - .125), (mx - .028, my - .085), (mx - .040, my - .030)], 24)])
        P.inked(q, c, .011, seed)
        for u in (-.018, 0, .018):
            P.line([(mx + u, my - .036), (mx + u * .5, my - .095)], .006, lo, .002, k=q)
        return


def _fullbeard(P, d, deg, seed):
    """covers the jaw from ear to ear; it sits on the ball like the hair does"""
    c = d.get("beard_c", d.get("hair_c", "#3b2a22"))
    lo, hi = shade(c, .66), shade(c, 1.3)
    my = (-.052 if d.get("hat") else -.036) / HEAD[1] - .24
    lon = np.linspace(-80, 80, 81)
    y = np.interp(np.abs(lon), [0, 8, 18, 34, 56, 80], [my + .07, my + .12, my + .09, -.40, -.34, -.02]) + .016 * np.sin(lon * .9)

    def side(l, y0):                                              # down to the chin along one line of the ball
        q = globe(np.full(18, l), np.linspace(y0, -.985, 18), 0)[0]
        return q * (1 + (.06 + .03 * (np.arange(18) % 3 == 1)) * np.clip(abs(l) / 90, 0, 1) ** 4)[:, None] * [1, 1.03]
    for v, yy in seen(lon, y, (deg + 180) % 360 - 180):
        q = np.vstack([globe(v, yy, 0)[0], side(v[-1], yy[-1]), side(v[0], yy[0])[::-1]])
        P.inked(q, c, OUT * .8, seed, l=[-.1, -.02, .12, -HEAD[1], lo])
        for n, w in enumerate(np.arange(-74, 75, 8.0) + (deg + 180) % 360 - 180):
            if v[0] + 4 < w < v[-1] - 4:
                P.line(globe(np.full(8, w), np.linspace(float(np.interp(w, v, yy)) - .05, -.96, 8), 0)[0], .008, hi if n % 4 == 1 else lo, .002, k=q)


# ---------------------------------------------------------------- hair
TURN = 40.0                                                      # degrees the head turns for yaw 1; 4.5 is the back of the head


def wrap(q, deg, flat=.80):
    """turn a drawing that lies on the front of the round head by deg; what goes round the side folds into the edge.
    flat: smallest radius used high up, so a thing on a hat turns like a thing on a drum"""
    q = np.array(q, float)
    r = HEAD[0] * np.sqrt(np.maximum(flat * flat, 1 - np.minimum(1, (q[:, 1] / HEAD[1]) ** 2)))
    lon = np.degrees(np.arcsin(np.clip(q[:, 0] / r, -1, 1))) + (deg + 180) % 360 - 180
    q[:, 0] = r * np.sin(np.radians(np.clip(lon, -90, 90)))
    return q


def globe(lon, y, deg, k=1.0):
    """a point of the head: lon degrees from the nose (to the right), y height in head units; gives x, y in metres and how far it faces us"""
    lon, y = np.asarray(lon, float) + deg, np.asarray(y, float)
    r = np.sqrt(np.maximum(0, 1 - np.minimum(1, y * y)))
    return np.stack([HEAD[0] * k * r * np.sin(np.radians(lon)), HEAD[1] * k * y], -1), r * np.cos(np.radians(lon))


def seen(lon, y, deg):
    """the parts of a line round the head that face us, each running left to right, cut exactly at the edge of the head"""
    out = []
    for turn in (-720, -360, 0, 360, 720):
        v = np.asarray(lon, float) + deg + turn
        if v.max() <= -89 or v.min() >= 89:
            continue
        a, b = [], []
        for i in range(len(v)):
            for e in (-90.0, 90.0):
                if i and (v[i - 1] < e) != (v[i] < e):
                    a.append(e)
                    b.append(y[i - 1] + (e - v[i - 1]) / (v[i] - v[i - 1]) * (y[i] - y[i - 1]))
            if -90 <= v[i] <= 90:
                a.append(v[i])
                b.append(y[i])
        if len(a) > 2:
            out.append((np.array(a), np.array(b)))
    return out


FRINGE = {  # hairline over the face from the right temple to the left one, in head units; then the parting (x, depth)
    "short": ([(.74, .44), (.46, .64), (.10, .58), (-.30, .68), (-.72, .44)], (.16, .30)),
    "swoop": ([(.78, .46), (.50, .70), (.14, .50), (-.30, .34), (-.78, .16)], (.46, .34)),
    "bowl": ([(.80, .26), (.40, .42), (0, .40), (-.40, .42), (-.80, .26)], None),
    "slick": ([(.76, .44), (.42, .74), (0, .70), (-.42, .58), (-.78, .34)], (.40, .28)),
    "bun": ([(.84, .06), (.52, .50), (.10, .72), (-.36, .54), (-.84, .06)], (.10, .40)),
    "long": ([(.84, .02), (.56, .48), (.18, .72), (-.36, .46), (-.84, .00)], (.18, .42)),
    "wild": ([(.78, .42), (.55, .62), (.40, .50), (.20, .68), (0, .52), (-.22, .68), (-.42, .50), (-.58, .62), (-.80, .40)], None),
    "curly": ([(.80, .30), (.40, .48), (0, .44), (-.40, .50), (-.80, .28)], None),
    "spiky": ([(.76, .44), (.58, .60), (.44, .42), (.22, .62), (.04, .40), (-.18, .62), (-.38, .40), (-.56, .58), (-.76, .42)], None),
}
NAPE = {"bun": -.10, "long": -.97, "bowl": -.80, "slick": -.97, "swoop": -.97, "curly": -.97, "wild": -.97}      # how low the hair ends at the back


def _hairline(h, nape=None):
    """the lower edge of the hair all the way round the ball: degrees from the nose, height (bald: upper edge, lower edge).
    One line for every view, so hair can never be anywhere else than where it grows. nape: how low it ends at the back (a design's own "nape")"""
    nape = NAPE.get(h, -.54) if nape is None else nape
    if h == "bald":
        lon = np.linspace(64, 296, 100)
        u = np.abs(lon - 180)
        return lon, np.interp(u, [0, 60, 92, 116], [.12, .20, .46, .40]), np.interp(u, [0, 70, 96, 116], [-.44, -.42, -.30, .02]) + .020 * (np.arange(100) % 3)
    f = np.array(FRINGE[h][0][::-1], float)                       # from the left temple to the right one
    lon = np.degrees(np.arcsin(np.clip(f[:, 0] / np.sqrt(1 - f[:, 1] ** 2), -.95, .95)))
    lon = lon * 52 / np.abs(lon[[0, -1]]).max()                   # temples 52 degrees from the nose
    side = {"long": nape * .8, "bowl": -.30}.get(h, -.12)
    pts = np.stack([lon, f[:, 1]], 1)
    if h in ("wild", "spiky"):
        m = np.vstack([np.linspace(a, b, 6)[:-1] for a, b in zip(pts, pts[1:])] + [pts[-1:]])
    else:
        m = spl(pts, 60)
    if h in ("curly", "bowl"):
        m[:, 1] += (.055 if h == "curly" else .020) * np.abs(np.sin(np.linspace(0, 1, len(m)) * 21))
    rest = [(59, side + .10), (63, side + .01), (70, side - .03), (78, side + .5 * min(0, nape - side) * .3), (86, side + .5 * min(0, nape - side)), (96, min(side, nape) * .95), (112, nape)]      # in front of the ear, round it, down to the neck
    r_ = np.array([(56, m[-1, 1] - .16)] + rest)
    l_ = np.array([(360 - a, b) for a, b in [(56, m[0, 1] - .16)] + rest])[::-1]
    t = np.linspace(0, 1, 85)                                     # soft locks on the neck: five round tips, the middle ones longest
    j = np.minimum((t * 5).astype(int), 4)
    ragged = np.stack([118 + 124 * t, nape - np.array([.07, .13, .10, .14, .06])[j] * (1 - np.abs((t * 5 - j) * 2 - 1) ** 2.2) * (h != "long")], 1)
    q = np.vstack([m, r_, ragged, l_])                            # goes once round
    return q[:, 0], q[:, 1], None


def _hair(P, d, seed, layer, deg=0, head=None):
    h, c = d.get("hair"), d.get("hair_c", "#4a3326")
    hw, hh = HEAD
    hi, lo = shade(c, 1.30), shade(c, .60)
    if not h or h == "none" or d.get("hat") in WINDOW:            # a hood covers all of it
        return
    if h not in FRINGE and h != "bald":
        raise SystemExit(f"no hair called {h}; there are: bald none " + " ".join(FRINGE))
    D = (deg + 180) % 360 - 180
    sn, cs = math.sin(math.radians(D)), math.cos(math.radians(D))
    away = cs < -.25                                              # we look at the back of the head

    def bun():
        x, y = -sn * .13 + .012 * cs, hh * (1.20 + .14 * min(0, cs + .25))
        P.inked(ring(x, y, .108, .092, 40, 2.1, (.03, seed)), c, OUT, seed, l=[x - .08, y + .06, x + .08, y - .03, lo])
        for k in (.35, .65, .95):
            P.line(ring(x, y - .006, .100 * k, .080 * k, 30)[2:17], .010, lo, .004)

    def curtain():
        q = np.vstack([spl([(-hw * .9, hh * .5), (-hw * 1.20, -hh * .1), (-hw * 1.12, -hh * .95), (-hw * .96, -hh * 1.30)], 20), spl([(-hw * .96, -hh * 1.30), (-hw * .5, -hh * 1.18), (0, -hh * 1.24), (hw * .5, -hh * 1.18), (hw * .96, -hh * 1.30)], 20),
                       spl([(hw * .96, -hh * 1.30), (hw * 1.12, -hh * .95), (hw * 1.20, -hh * .1), (hw * .9, hh * .5)], 20)])
        q[:, 0] -= sn * hw * .22 * np.clip(.3 - q[:, 1] / hh, 0, 1)      # it hangs from the back of the head
        P.inked(q, shade(c, .84), OUT, seed, l=[-.1, 0, .15, -.3, lo])
        for u in np.linspace(-1, 1, 12):
            P.line(curve((u * hw * .95, hh * .1), (u * hw * 1.14 - sn * hw * .18, -hh * .5), (u * hw * .96 - sn * hw * .22, -hh * 1.22)), .010, lo, .003, k=q)
    if layer == "under":
        if not away and h == "bun":
            bun()
        if not away and h == "long":
            curtain()
        return
    if away and h == "long":
        curtain()
    rim = lambda q, a0, a1, k: P.line(np.stack([np.cos(np.radians(np.linspace(a0, a1, 16))) * hw * k, np.sin(np.radians(np.linspace(a0, a1, 16))) * hh * k], 1), .004, hi, .016, k=q, a=.9)
    lon, low, low2 = _hairline(h, d.get("nape"))
    if h == "bald":                                               # a band round the back, from ear to ear
        for (v, y0), (_, y1) in zip(seen(lon, low, D), seen(lon, low2, D)):
            bulge = np.stack([1 + .10 * np.clip((np.abs(v) - 62) / 24, 0, 1), np.ones(len(v))], 1)
            a, b = globe(v, y0, 0)[0] * bulge, globe(v, y1, 0)[0] * bulge
            end = lambda i: [[a[i, 0] + math.copysign(.016, v[i]) * (abs(v[i]) > 88), (a[i, 1] + b[i, 1]) / 2]]
            q = np.vstack([a, end(-1), b[::-1], end(0)])
            P.inked(q, c, OUT * .9, seed)
            for i, l in enumerate(np.arange(70, 292, 9.0)):
                w = (l + D + 180) % 360 - 180
                if v[0] < w < v[-1]:
                    t0, t1 = float(np.interp(w, v, y0)), float(np.interp(w, v, y1))
                    P.line(globe([w, w, w], [t0 - .03, (t0 + t1) / 2, t1 + .05], 0)[0] * [1 + .10 * np.clip((abs(w) - 62) / 24, 0, 1), 1], .010, hi if i % 4 == 1 else lo, .003, k=q)
        if not away:
            P.line(curve((-.11, hh * .74), (-.07, hh * .86), (.02, hh * .90)), .005, "#ffffff", .016, a=.95)
        return
    part = FRINGE[h][1]
    snug = .045 if d.get("hat") else 0                           # a hat presses the hair flat
    lon2 = np.concatenate([lon - 360, lon, lon + 360, [lon[0] + 720]])      # three times round: every view is one unbroken run
    low2 = np.concatenate([low, low, low, low[:1]])
    sel = (lon2 + D > -120) & (lon2 + D < 120)
    v, y = seen(lon2[sel], low2[sel], D)[0]
    lowq = globe(v, y, 0)[0] * np.stack([1 + .06 * np.clip((np.abs(v) - 70) / 20, 0, 1), np.ones(len(v))], 1)
    ed = lambda q: math.degrees(math.asin(max(-1, min(1, q))))
    A = np.radians(np.linspace(ed(y[-1]), 180 - ed(y[0]), 84))
    z = np.degrees(A)
    k = 1.075 + .012 * np.sin(A * 5 + seed) + .05 * np.exp(-((z - 90) / 42) ** 2)
    if h in ("swoop", "slick"):
        k = k + .045 * np.exp(-((z - 90 - 28 * cs) / 26) ** 2)
    if h == "curly":
        k = 1.13 + .060 * np.abs(np.sin(A * 6.5 + seed)) + .05 * np.sin(np.clip(A, 0, np.pi))
    if h in ("wild", "spiky"):
        i = np.arange(84) % 8
        k = (1.07 if h == "wild" else 1.10) + np.where(i == 3, .17, np.where(i == 4, .12, np.where(i == 2, .08, np.where(i == 5, .04, 0)))) * np.clip(np.sin(A) + .35, 0, 1)
    k = k - snug
    q = np.vstack([np.stack([np.cos(A) * hw * k, np.sin(A) * hh * k], 1), lowq])
    if head is not None:
        P.fill(q + [.008, -.026], "#7d6fae", a=.26, k=head)      # hair throws a soft shadow on the face
    P.inked(q, c, OUT, seed, l=[-.14, hh * 1.1, .20, hh * .05, lo])
    if h == "curly":
        for i in range(70):
            w, y_ = (i * 137.5 + D) % 360 - 180, .98 - 1.4 * ((i * .37) % 1)
            if abs(w) < 84 and y_ > np.interp(w, v, y) + .08:
                g = globe([w], [y_], 0, 1.02)[0][0]
                P.line(rot(ring(g[0], g[1], .030 * max(.45, math.cos(math.radians(w))), .026, 20)[1:13], i, g), .010, [lo, hi, lo][i % 3], .004, k=q)
    else:
        crown = np.array([-sn * .12 * hw, hh * 1.06])             # locks fall from the crown to the hairline
        for i, l in enumerate(np.arange(0, 360, 12.0)):
            w = (l + D + 180) % 360 - 180
            if abs(w) < 84:
                yb = float(np.interp(w, v, y))
                e, m = globe([w], [yb + .02], 0)[0][0], globe([w], [min(.92, yb + (1 - yb) * .62)], 0, 1.03)[0][0]
                P.line(curve(crown + (e - crown) * [.10, .03], m, e), .013 if i % 3 else .009, [lo, lo, hi][i % 3], .005, k=q, a=.9)
                if i % 4 == 2:
                    P.line(curve(e, m * .55 + e * .45, m), .012, INK, .002, k=q)
        if part and not d.get("hat"):
            w = (ed(part[0]) + D + 180) % 360 - 180
            if abs(w) < 80:
                P.line(curve(globe([w], [.99], 0, 1.04)[0][0], globe([w], [.97 - part[1] * .4], 0, 1.02)[0][0], globe([w], [1.0 - part[1]], 0)[0][0]), .016, INK, .004, k=grow(q, OUT * .6))
    rim(q, 104, 152, 1.035)
    if away and h == "bun":
        bun()


# ---------------------------------------------------------------- hats
# ---------------------------------------------------------------- clothes and props
def _prof(v):
    """half width of the body at height v (0 hips .. 1 neck), as a share of its full half width"""
    return 1.07 - .20 * v - .16 * v * v


def _prop(P, kind, x, y, ang):
    """things held in the hand; (x,y) is the grip"""
    grip = {"jar": (0, .10), "mug": (-.125, 0), "clipboard": (-.06, .15), "toyboat": (0, .10), "binoculars": (-.12, .02), "cigar": (0, .02)}.get(kind, (0, 0))
    T = lambda p: rot(np.asarray(p, float) + grip, ang) + [x, y]
    box = lambda x0, y0, x1, y1: T([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if kind not in PROPS:
        raise SystemExit(f"nobody can hold a {kind}; there are: " + ", ".join(PROPS))
    if PROPS[kind]:
        PROPS[kind](P, T)
    elif kind in TOOLS:
        TOOLS[kind](P, T)
    elif kind == "toyboat":
        P.line(T([(0, .02), (0, .20)]), .012)
        P.inked(T([[.012, .19], [.012, .05], [.105, .05]]), "#fff6e2", .009)
        P.inked(T([[-.012, .16], [-.012, .05], [-.085, .05]]), "#f3c64b", .009)
        P.inked(T([[-.15, .02], [.17, .02], [.12, -.075], [-.11, -.075]]), "#d8402f", .012)
        P.fill(T([[-.145, .0], [.165, .0], [.16, -.018], [-.14, -.018]]), "#fff6e2")
    elif kind == "jar":
        P.inked(T(ring(0, .03, .085, .105, 40, 4)), "#d9eef5", .011)
        for i in range(46):
            q = (math.cos(i * 2.4) * .062 * ((i % 7) / 7 + .12), -.055 + (i // 5) * .0135)
            P.fill(T(ring(*q, .011, .011, 12)), ["#ffffff", "#fff3d8", "#ffe7ef"][i % 3])
            P.fill(T(ring(q[0] + .003, q[1] - .003, .0055, .0055, 8)), "#c9c3da", a=.6)
        P.inked(T(ring(0, .148, .070, .022, 30, 4)), "#c98b3c", .009)
    elif kind == "ticket":
        P.inked(box(-.02, -.05, .20, .06), "#fff1cf", .010)
        P.fill(box(-.02, .025, .20, .06), "#d8402f")
        P.line(T([(.02, 0), (.12, 0)]), .008, "#55405a")
        P.line(T([(.02, -.024), (.09, -.024)]), .008, "#55405a")
        P.line(T([(.155, -.045), (.155, .02)]), .005, "#55405a")
    elif kind == "clipboard":
        P.inked(box(-.09, -.13, .11, .13), "#8a5a34", .011)
        P.fill(box(-.07, -.11, .09, .10), "#fffaf0")
        for v in (.06, .03, 0, -.03, -.06):
            P.line(T([(-.05, v), (.07, v)]), .006, "#8b86a0")
        P.inked(box(-.03, .10, .05, .145), "#b9c0cc", .008)
    elif kind == "mug":
        P.line(T(ring(.075, .0, .035, .040, 20)), .014)
        P.inked(box(-.05, -.06, .06, .065), "#f2efe6", .010)
        P.fill(box(-.05, -.01, .06, .02), "#2f6fb0")
    elif kind == "hose":
        for w, c in ((.088, INK), (.060, "#e8902c")):
            P.line(T(curve((-.50, -.60), (-.20, .02), (.155, .02), 20)), w, c)
        P.inked(T([[.13, -.055], [.27, -.04], [.27, .08], [.13, .095]]), "#b9c0cc", .012)
    elif kind == "note":
        P.inked(box(-.01, -.04, .15, .045), "#8fc98a", .009)
        P.fill(T(ring(.07, .002, .024, .024, 18)), "#5c9a62")
    elif kind == "wrench":
        P.line(T([(-.05, -.10), (.05, .16)]), .040, INK)
        P.line(T([(-.05, -.10), (.05, .16)]), .022, "#aeb6c4")
        P.inked(T(ring(.06, .19, .045, .045, 20)), "#aeb6c4", .010)


    elif kind == "radio":                                        # telephone handset on a curly wire
        P.line(T(np.stack([.02 + .018 * np.sin(np.linspace(0, 44, 90)), np.linspace(-.12, -.46, 90)], 1)), .012)
        P.line(T(curve((0, -.13), (-.05, 0), (0, .14), 14)), .062, INK)
        P.line(T(curve((0, -.13), (-.05, 0), (0, .14), 14)), .040, "#2c2a36")
        for y_ in (-.14, .15):
            P.inked(T(ring(.026, y_, .046, .038, 20, 2.6)), "#2c2a36", .010)
    elif kind == "binoculars":
        for sd in (-1, 1):
            P.inked(T([[sd * .070 - .048, -.05], [sd * .070 + .048, -.05], [sd * .070 + .058, .075], [sd * .070 - .058, .075]]), "#3b3a48", .012)
            P.inked(T(ring(sd * .070, -.004, .058, .054, 24)), "#23222c", .010)
            P.fill(T(ring(sd * .070, -.004, .040, .038, 20)), "#ff9a3c")
            P.fill(T(ring(sd * .070 - .012, .010, .014, .010, 12)), "#fff3c8")
        P.line(T([(-.03, .03), (.03, .03)]), .026)
    elif kind == "cigar":
        P.line(T([(0, 0), (.13, .03)]), .036, INK)
        P.line(T([(0, 0), (.115, .027)]), .020, "#8a5429")
        P.line(T([(.115, .027), (.135, .031)]), .022, "#ff8a2a")
    elif kind == "match":
        P.line(T([(0, -.02), (.02, .13)]), .020, INK)
        P.line(T([(0, -.02), (.02, .13)]), .009, "#e8c98f")
        P.inked(T([[.02, .12], [.052, .16], [.022, .25], [-.012, .165]]), "#ffb02e", .010)
        P.fill(T([[.02, .135], [.034, .16], [.022, .20], [.006, .16]]), "#fff3b0")
    elif kind == "candle_out":                                   # just blown out: a glowing wick and a thread of smoke
        P.inked(box(-.05, -.10, .05, .12), "#f7a8b8", .011)
        for v in (-.06, 0, .06):
            P.line(T([(-.05, v), (.05, v + .035)]), .014, "#fff6f0")
        P.line(T([(0, .12), (.004, .155)]), .010)
        P.line(spl(T([(.004, .16), (.03, .22), (-.02, .30), (.03, .39), (.0, .48)]), 30), .020, "#e9e4f2", .004, a=.85)
    elif kind == "candle":
        P.inked(box(-.05, -.10, .05, .12), "#f7a8b8", .011)
        for v in (-.06, 0, .06):
            P.line(T([(-.05, v), (.05, v + .035)]), .014, "#fff6f0")
        P.line(T([(0, .12), (.004, .155)]), .010)
        P.inked(T([[0, .145], [.042, .20], [.006, .32], [-.036, .20]]), "#ffa52a", .011)
        P.fill(T([[.002, .165], [.020, .20], [.006, .255], [-.014, .20]]), "#fff3b0")


def _handle(P, T, a, b, w=.034, c="#b5793f"):
    P.line(T([(0, a), (0, b)]), w + .022, INK)
    P.line(T([(0, a), (0, b)]), w, c)
    P.line(T([(-w * .22, a + .03), (-w * .22, b - .03)]), w * .22, shade(c, 1.4), a=.9)


def _shovel(P, T):
    """long tools lie along +y from the lower hand (0, 0)"""
    _handle(P, T, -.16, .74)
    P.inked(T([[-.085, .70], [.085, .70], [.105, .90], [.055, 1.02], [0, 1.06], [-.055, 1.02], [-.105, .90]]), "#9aa6b5", .013)
    P.line(T([(0, .72), (0, .94)]), .014, "#5d6878", .004)
    P.line(T([(-.06, .74), (-.074, .90), (-.04, .98)]), .010, "#e9f0f8", .003)


def _sledge(P, T):
    _handle(P, T, -.14, .82)
    P.inked(T([[-.17, .76], [.17, .76], [.17, .94], [-.17, .94]]), "#6f7888", .015)
    P.fill(T([[-.17, .88], [.17, .88], [.17, .93], [-.17, .93]]), "#a7b2c2")
    P.line(T([(-.11, .77), (-.11, .93)]), .008)
    P.line(T([(.11, .77), (.11, .93)]), .008)


def _wrench2(P, T):
    _handle(P, T, -.12, .70, .042, "#c5432d")
    P.inked(T([[-.05, .68], [.05, .68], [.12, .80], [.12, .96], [.05, .97], [.04, .86], [-.04, .86], [-.05, .97], [-.12, .96], [-.12, .80]]), "#9aa6b5", .014)


def _flag(P, T):
    _handle(P, T, -.16, .90, .026)
    P.inked(T(np.vstack([spl([(0, .88), (.16, .93), (.32, .84), (.50, .90)], 20), spl([(.48, .60), (.32, .54), (.16, .62), (0, .56)], 20)])), "#d8402f", .012)


def _fork(P, T):
    """pitchfork"""
    _handle(P, T, -.30, .80, .030)
    for x in (-.085, 0, .085):
        q = T(spl([(0, .78), (x * .9, .84), (x, .94), (x * 1.04, 1.12)], 16))
        P.line(q, .040, INK, .020)
        P.line(q, .018, "#b9c4d2", .008)


TOOLS = {"pitchfork": _fork, "shovel": _shovel, "sledge": _sledge, "bigwrench": _wrench2, "flag": _flag}      # held with both hands
PROPS = {k: None for k in ("toyboat", "jar", "ticket", "clipboard", "mug", "hose", "note", "wrench", "radio", "binoculars", "cigar", "match", "candle", "candle_out", *TOOLS)}    # extra ones: name -> f(P, T)
LAYERS = []                                                       # modules that add to the drawing (held things, details on clothes); a change in them redraws the people


# ---------------------------------------------------------------- layers
# A layer is a module in LAYERS with HOOKS = {place: function}. It gives only the places it needs; nothing of this file is ever replaced.
#   wants(d, st) -> bool            does the layer take part in this drawing at all (left out: always)
#   before(d, st) -> (d, st)        first of all, people and animals: the design and state to draw with (give back copies, never change what you were given)
#   animal(d, st, shapes) -> shapes the finished drawing of an animal, facing left, before it is turned round
#   under(P, G)                     figure, metres: behind everything else
#   limb(P, G, kind, i, line, w0, w1)   after each "leg" or "arm": its middle line and its width at both ends
#   foot(P, G, i, ankle, toe)       after each foot; toe = 1 when it points to our right, -1 to our left
#   hand(P, G, i, at, r)            after the dark ball of each hand (P.o[-1] is that ball), also when it is drawn again over a held thing
#   prop(P, G, kind, hand)          after a held thing, before the hand that holds it
#   clothes(C)                      on the body, after outfit and "wear", under the wardrobe's soft shine (C: wardrobe.Cloth)
#   trim(C)                         on the body, over that shine
#   body(C)                         on the body, over the figure's own shade; what is not clipped may stand out beyond the body (a collar)
#   head_under(P, G)                head, metres from its middle: behind the head and the hair that hangs down
#   face(P, G)                      on the face, drawn straight on: it is turned with the head and cut at its edge (front views only)
#   head(P, G)                      over skin and face, under the hair that lies on the head
#   hair(P, G)                      over the hair, under the hat
#   hat(P, G, first)                with the hat: P.o[first:] is the hat itself; also called for a hat that is drawn on its own
#   top(P, G)                       over hat and "wear": the last thing on the head
#   over(P, G)                      figure: the last thing of all, before a tumble and the mirror turn
# P is the pen of that part. G (class Fig) says who is drawn and, as the drawing goes on, where the parts are.
class Fig:
    """what a layer is told about the figure being drawn. Always there: d design, st state, seed, deg (where the head points: 0 at us,
    90 to our right, 180 away), view of the head and bview of the body ("front" / "back"), head (its outline, in head space), mark.
    Light: sx = the side it comes from (1 our right, -1 our left, as drawn before the mirror turn), sun = its direction, tone = colour of the shade, lit = colour of the light.
    From `under` on: t, phi (turn of the body), yaw, tall, bW, bH, leg, lw (limb width), sit, hip, toB (body space -> figure space).
    From the arms on: arms = [(shoulder, elbow, hand), ...] right then left, behind. From the head on: hc (its middle), hl (its tilt).
    mark holds shapes of the rig a layer may want to change: body_shade, body_strip, head_shadow, face_shade, face_bounce;
    and hat_badge = (from, to): where the badge of the hat lies in P.o of the hat place (empty without one)."""
    seed, deg, phi, view, bview, head, sx, tone, lit = 1, 0.0, 0.0, "front", "front", None, -1, "#8fb4ee", "#ffe6c0"
    sun = np.array([-.6, .8])

    def __init__(s, d, st, layers):
        s.d, s.st, s.layers, s.mark = d, st, layers, {}

    def call(s, name, *a):
        for h in s.layers:
            if name in h:
                h[name](*a)


def _layers(d, st):
    """the hook tables of the layers that take part in this drawing"""
    out = []
    for m in LAYERS:
        h = getattr(m, "HOOKS", None)
        if h and ("wants" not in h or h["wants"](d, st)):
            out.append(h)
    return out


def _animal(d, st):
    if d["kind"] == "sheep":
        return sheep(d, st)
    if d["kind"] == "camel":
        return camel(d, st)
    import animals
    return animals.KINDS[d["kind"]](d, st)


# ---------------------------------------------------------------- whole figure
def _map(shapes, f, ang=None):
    """move shapes (and their clips and gradients) with point function f"""
    for s in shapes:
        for key in ("p", "k"):
            if key in s:
                s[key] = np.round(f(np.asarray(s[key])), 4).tolist()
        if "r" in s:
            c = f(np.array([s["r"][:2]]))[0]
            s["r"] = [float(c[0]), float(c[1])] + s["r"][2:]
        if "fl" in s:
            e = f(np.array([s["fl"][:2], s["fl"][2:4]]))
            s["fl"] = [float(v) for v in e.ravel()] + s["fl"][4:]
        if "fr" in s:
            c = f(np.array([s["fr"][:2]]))[0]
            s["fr"] = [float(c[0]), float(c[1])] + s["fr"][2:]
        if "l" in s:
            e = f(np.array([s["l"][:2], s["l"][2:4]]))
            s["l"] = [float(v) for v in e.ravel()] + [s["l"][4]]


WINDOW = ("hood", "knight", "cowl", "balaclava")        # hats that cover the whole head


SOLID = ("cow", "calf", "camel3", "horse3")                       # animals with real bodies, see solids.py


def draw(d, st):
    """d: design dict. st: state for this frame: t, face, hands + optional view, yaw, gx, gy, blink, viseme,
    lean, arch, tilt, sit, crouch, bob, sway, stretch, feet, finger, prop, prop_ang, prop_hand, prop_top, behind, flip, flush.
    Design settings a layer may add: skirt [hang, flare] (see wardrobe.SKIRT), nape (see NAPE). State a layer may add: no_legs."""
    if d.get("kind") in SOLID:
        import solids
        return solids.draw(d, st)
    Ls = _layers(d, st) if LAYERS else ()
    for h in Ls:
        if "before" in h:
            d, st = h["before"](d, st)
    if d.get("kind"):
        if not any("animal" in h for h in Ls):
            return _animal(d, st)
        o = _animal(d, dict(st, flip=1))
        for h in Ls:
            if "animal" in h:
                o = h["animal"](d, st, o)
        if st.get("flip", 1) < 0:
            _map(o, lambda q: q * [-1, 1])
        return o
    fig = Fig(d, st, Ls) if Ls else None
    P = Pen()
    seed, t, view = d.get("seed", 1), st["t"], st.get("view", "front")
    deg = st.get("yaw", 0) * TURN                                # where the head points: 0 at us, 90 to the side, 180 away
    if view == "back" and abs(deg) < 100:
        deg = 180 - deg
    phi = math.copysign(np.interp(abs(deg), [0, 45, 180, 315, 360], [0, 16, 180, 344, 360]), deg)      # the body follows, later
    view = "front" if math.cos(math.radians(deg)) > 0 else "back"
    yaw = max(-1, min(1, math.sin(math.radians(deg)) / math.sin(math.radians(TURN))))
    tall = d.get("tall", 1)
    bH, bW, leg = BODY_H * tall, BODY_W * d.get("wide", 1), LEG * d.get("legs", 1)
    sit, lw = st.get("sit", 0), LIMB * d.get("limb", 1)
    lean = st.get("lean", 0) + .010 * _n(seed, t, 1.1)
    arch = st.get("arch", 0) + lean * .16 + .004 * _n(seed + 11, t, .8)      # the body bends, it is not a stiff pill
    sq = 1 + st.get("stretch", 0)
    hip = np.array([st.get("sway", 0) + .007 * _n(seed + 3, t, .9), leg * (1 - .80 * sit) - st.get("crouch", 0) * .26 + st.get("bob", 0)])
    hip = hip + [-.30 * math.sin(lean) * (1 - sit), -.10 * abs(math.sin(lean)) * (1 - sit)]     # bending over pushes the hips back
    ux, uy = math.sin(lean), math.cos(lean)
    br = (1 + .012 * math.sin(t * 2.1 + seed)) / math.sqrt(sq)   # breathing

    def toB(q):                                                  # body space to figure space
        q = np.asarray(q, float)
        y = q[:, 1] * sq
        x = q[:, 0] * br + arch * np.clip(y / bH, 0, 1.2) ** 2
        return hip + np.stack([ux * y + uy * x, uy * y - ux * x], 1)
    B = lambda x, y: toB([(x, y)])[0]
    if fig:
        L_ = st.get("light") or {}
        g_ = np.array(L_.get("dir") or (-.6, .8), float)
        g_ = g_ / (np.hypot(*g_) + 1e-9)
        fl_ = -1 if st.get("flip", 1) < 0 else 1
        fig.__dict__.update(seed=seed, t=t, deg=deg, phi=phi, yaw=yaw, view=view, bview="front" if math.cos(math.radians(phi)) > 0 else "back", tall=tall, bW=bW, bH=bH, leg=leg, lw=lw, sit=sit,
                          hip=hip, toB=toB, sx=(-1 if g_[0] <= 0 else 1) * fl_, sun=g_ * [fl_, 1], tone=L_.get("shade", "#8fb4ee"), lit=L_.get("c", "#ffe6c0"))
        fig.call("under", P, fig)
    # legs
    so = st.get("stance", 0)                                     # feet apart, front foot further out
    feet = st.get("feet") or ((.105 + .28 * sit + .24 * so, 0), (-.105 - .28 * sit - .20 * so, 0))
    kn_ = st.get("knee") or (1, -1)
    turn = 1 if yaw > .35 else -1 if yaw < -.35 else 0
    for i, ft_ in enumerate(() if st.get("no_legs") else feet):
        if ft_ is None:                                           # a leg on the far side of a machine
            continue
        (fx, fy), sd = ft_, 1 if i == 0 else -1
        h0 = B(sd * bW * .40, .02)
        kn, ank = joint(h0, (fx, fy + .016), leg * .506, leg * .506, kn_[i])
        A_ = spl([h0, h0 * .5 + kn * .5 + (kn - (h0 + ank) / 2) * .10, kn, kn * .5 + ank * .5 + (kn - (h0 + ank) / 2) * .10, ank], 26)
        P.line(A_, lw * 1.22, d.get("leg_c", INK), lw * 1.06)
        if fig:
            fig.call("limb", P, fig, "leg", i, A_, lw * 1.22, lw * 1.06)
        s_ = st["toe"][i] if st.get("toe") else (turn or sd)
        P.line(curve(ank + [-s_ * .012, 0], ank + [s_ * .05, .006], ank + [s_ * .100, -.004], 10), lw * 1.20, INK, lw * 1.04)
        if fig:
            fig.call("foot", P, fig, i, ank, s_)
    # arms
    AR, up_ = [], []
    for i, (hx, hy) in enumerate(st.get("hands") or POSES["rest"]):
        sd = 1 if i == 0 else -1
        s0 = B(sd * bW * .74 + yaw * .012, bH * .82)
        e = B(hx, hy * tall)
        held = 0.0
        if st.get("grip") and st["grip"][i]:                      # holds on to something in the world
            held = float((st.get("grip_w") or (st.get("grip_k", 1),) * 2)[i])
            e = e + (np.array(st["grip"][i], float) - e) * held
        v = e - s0
        sm = lambda q: min(1, max(0, q)) ** 2 * (3 - 2 * min(1, max(0, q)))
        low = sm((-.45 * abs(v[0]) - .05 - v[1]) / .14 + .5)      # which way the elbow points; it swings over, it never snaps
        crossing = sm((-hx * sd - .02) / .10) * sm((.05 - v[1]) / .12 + .5)
        chin = 0 if st.get("prop") == "binoculars" else sm((.22 - abs(hx)) / .07) * sm((hy - .42) / .10)
        bend = sd * (2 * max(low, crossing, chin) - 1) * st.get("bend", (1, 1))[i]
        al = .315 * d.get("arms", 1)
        if st.get("one_rule") and d.get("line") and not held:      # bold people: the same rule before and after a hold, so nothing swings over at the grip
            bend = sd * (1 - 2 * sm((math.degrees(math.atan2(v[0] * sd, -v[1])) - 118) / 46))
        if st.get("elbow"):                                       # the rig says it: over time, so it swings round and never snaps
            b_ = st.get("bend", (1, 1))[i]
            bend = st["elbow"][i] * (1 if abs(b_) == 2 else b_)
        if st.get("hang") and st["hang"][i]:                      # bend 3: this elbow hangs down, whatever the hand does
            bend = min((1, -1), key=lambda q: joint(s0, e, al, al, q)[0][1])
            if st["hang"][i] == 2:                                # bend 4: hangs too, and swings over softly when the hand passes under the shoulder
                bend = bend * min(1.0, abs(float(v[0])) / .08)
        if held:                                                  # working arms: the elbow hangs down; it swings over when the arm passes the upright, it never snaps
            far = float(np.hypot(*v))
            if d.get("line"):                                     # bold people: outward and low (0 = the arm hangs, 90 = straight out to its own side)
                want = sd * (1 - 2 * sm((math.degrees(math.atan2(v[0] * sd, -v[1])) - 118) / 46))
            else:
                ux_ = v[0] / (far + 1e-9)
                want = -math.copysign(sm(abs(ux_) / .22), ux_)
            if abs(st.get("bend", (1, 1))[i]) == 2:               # bend 2 or -2: this side is kept while it holds (a gripping hand that goes on to the hip)
                want = st["bend"][i] / 2
            bend += (want - bend) * held
            if v[1] > .6 and held > .5:                           # hangs from it: arms go straight up behind the head and stretch a little
                al = max(al, min(far * .505, al * 2.2))
                up_.append(i)
            else:                                                 # the hand really reaches what it holds: the arm grows a little for it
                al = al + (max(al, min(far * .512, al * 1.6)) - al) * held
        AR.append((s0, *joint(s0, e, al, al, bend)))
    behind = tuple(st.get("behind", ())) + tuple(up_)                                # arm indexes drawn behind the body
    if math.cos(math.radians(phi)) < 0 and not st.get("hands_back"):                  # seen from behind, what is in front of the belly is hidden by the back
        behind += tuple(i for i, (hx, hy) in enumerate(st.get("hands") or POSES["rest"]) if i not in behind and hy > .05 and abs(hx) < bW * 1.75 + .02 and not (st.get("grip") and st["grip"][i]))
    behind = tuple(dict.fromkeys(behind))
    if fig:
        fig.arms, fig.behind = AR, behind

    def hand(i):
        s0, el, h1 = AR[i]
        r = lw * 1.18
        if i in st.get("finger", ()):
            v = (h1 - el) / (np.hypot(*(h1 - el)) + 1e-9)
            P.line([h1, h1 + v * .085], lw * .74, INK, lw * .56)
        P.fill(ring(h1[0], h1[1], r, r * .96, 24, 2.0, (.04, seed + i)), INK)
        if fig:
            fig.call("hand", P, fig, i, h1, r)
        P.line(ring(h1[0], h1[1], r * .52, r * .50, 24)[6:13], .006, "#8d84ad", .003)

    def arm(i):
        s0, el, h1 = AR[i]
        m = (s0 + h1) / 2
        A_ = spl([s0, s0 * .5 + el * .5 + (el - m) * .12, el, el * .5 + h1 * .5 + (el - m) * .12, h1], 26)
        P.line(A_, lw * 1.06, INK, lw * .84)
        if fig:
            fig.call("limb", P, fig, "arm", i, A_, lw * 1.06, lw * .84)
        hand(i)
    prop, ph = st.get("prop"), st.get("prop_hand", 0)

    def prop_():
        h1 = AR[ph][2]
        if prop in TOOLS:                                         # the tool runs from one hand through the other
            h2 = AR[1 - ph][2]
            v = h1 - h2
            g_ = math.atan2(-v[0], v[1]) if np.hypot(*v) > .03 else st.get("prop_ang", 0)
            for k_, a_ in enumerate(st.get("smear", ())):         # where a fast tool was a moment ago
                R0, R1 = .55, 1.02
                w_ = np.linspace(g_, g_ + a_, 14)
                q_ = np.vstack([np.stack([-np.sin(w_) * R1, np.cos(w_) * R1], 1), np.stack([-np.sin(w_[::-1]) * R0, np.cos(w_[::-1]) * R0], 1)]) + h2
                P.fill(q_, "#ffffff", a=.34)
            _prop(P, prop, h2[0], h2[1], g_)
            hand(1 - ph)
        else:
            _prop(P, prop, h1[0], h1[1], st.get("prop_ang", 0))
        if fig:
            fig.call("prop", P, fig, prop, ph)
        hand(ph)
    for i in behind:
        arm(i)
    far = prop and math.cos(math.radians(phi)) < 0 and ph in behind and not st.get("prop_top")      # what these hands hold is behind the body too
    if far:
        prop_()
    # body: narrow shoulders, round hips
    n = 72
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cs, sn = np.cos(a), np.sin(a)
    v = .5 + .54 * np.sign(sn) * np.abs(sn) ** (2 / 3.1)
    body = np.stack([np.sign(cs) * np.abs(cs) ** (2 / 3.1) * bW * _prof(np.clip(v, 0, 1)), v * bH], 1)
    hang, flare = WR.skirt(d)
    if hang:
        b_ = np.linspace(0, 1, 14)
        top = body[v > .25]
        top = top[np.argsort(np.arctan2(top[:, 1] - bH * .25, top[:, 0]))]
        w = bW * (1.06 + flare * b_ ** .8)
        hem = np.linspace(-1, 1, 17)
        low = leg * hang
        body = np.vstack([top, np.stack([-w, -b_ * low], 1), np.stack([hem * w[-1], -low - .014 * np.abs(np.sin(hem * 7))], 1), np.stack([w[::-1], -b_[::-1] * low], 1)])
    Q = Pen()
    Q.inked(body, d["body_c"], OUT * 1.02, seed, l=[-bW * .62, bH * .7, bW * 1.2, bH * .2, shade(d["body_c"], .70)])
    G = st.get("light") or {}
    gd = np.array(G.get("dir") or (-.6, .8), float)
    sx = -1 if gd[0] <= 0 else 1                                  # which side the light comes from
    sx *= -1 if st.get("flip", 1) < 0 else 1
    tone_ = G.get("shade", "#8fb4ee")
    WR.clothes(Q, d, body, "front" if math.cos(math.radians(phi)) > 0 else "back", phi, fig)
    bw_ = bW * (1.0 + flare * .5)
    Q.fill(body, shade(mixc(tone_, "#20142a", .62), 1), k=body, fl=[-sx * bw_ * .25, 0, -sx * bw_ * 1.05, 0, 0.0, .58 * (.45 + .55 * min(1.3, G.get("face", .7) / .7))])
    sh_ = np.array([[sx * bw_ * .86, bH * .90], [sx * bw_ * .52, bH * .92], [sx * bw_ * .60, bH * .10], [sx * bw_ * .95, bH * .06]] if not hang else [[sx * bw_ * .86, bH * .90], [sx * bw_ * .52, bH * .92], [sx * bw_ * .74, -leg * hang * .97], [sx * bw_ * 1.12, -leg * hang * .97]])
    Q.fill(np.vstack([np.linspace(p_, q_, 8)[:-1] for p_, q_ in zip(sh_, np.roll(sh_, -1, 0))]), "#ffffff", k=body, fl=[sx * bw_ * .80, 0, sx * bw_ * .50, 0, .50, 0.0])
    Q.fill(body, "#20101c", k=body, fl=[0, bH * .84, 0, bH * 1.06, 0.0, .42])       # the head throws a shadow on the shoulders
    if fig:
        fig.mark.update(body_shade=Q.o[-3], body_strip=Q.o[-2], head_shadow=Q.o[-1])
        fig.call("body", WR.Cloth(Q, d, body, fig.bview, phi, fig))
    if hang:
        w0_, low_ = bW * 1.06, leg * hang
        room_ = max(.05, float(hip[1]) - .012)                    # how far the cloth can hang before it lies on the ground
        fit_ = min(1.0, room_ / low_)
        wide_ = 1 + .85 * min(1, sit) + .35 * (1 - fit_)          # what cannot hang spreads out over the knees

        def toS(q):                                               # a skirt hangs from the hips; only its waist bends with the body
            q = np.asarray(q, float)
            y = np.minimum(q[:, 1], 0)
            k_ = np.clip(-y / (low_ * .55), 0, 1)
            k_ = (k_ * k_ * (3 - 2 * k_))[:, None]
            down = np.stack([hip[0] + q[:, 0] * (1 + (wide_ - 1) * np.sqrt(np.clip(-y / low_, 0, 1))), hip[1] + y * fit_], 1)
            return toB(q) * (1 - k_) + down * k_
        _map(Q.o, toS)
    else:
        _map(Q.o, toB)
    P.o += Q.o
    # head
    hl = st.get("tilt", 0) + lean * .5 + .020 * _n(seed + 7, t, 1.3) + d.get("habit", .045 * (1 if seed % 2 else -1)) * (1 - abs(yaw)) + yaw * .05
    hc = B(yaw * .030, bH * .965) + np.array([math.sin(hl), math.cos(hl)]) * (HEAD[1] * .92) + [0, .004 * math.sin(t * 2.1 + seed)]
    Q = Pen()
    skin = d.get("skin", "#fff7e8")
    gl_ = np.array([abs(gd[0]) * sx, gd[1]], float) / (np.hypot(*gd) + 1e-9)
    ax = -gl_ + [0, -.35]                                         # the shade falls away from the real light, a little downwards
    ax = ax / (np.hypot(*ax) + 1e-9)
    head = ring(0, 0, HEAD[0] * d.get("head_w", 1), HEAD[1], 80, 2.0, (.006, seed))
    if fig:
        fig.head, fig.hc, fig.hl = head, hc, hl
        fig.call("head_under", Q, fig)
    _hair(Q, d, seed, "under", deg)
    Q.inked(head, skin, OUT * 1.12, seed)
    fa = float(np.clip(G.get("face", .7), 0, 1))                  # how much of the face is turned from the light: .2 lit from the camera's side, 1 against the light
    cut = .085 + .30 * (.7 - fa) + .02 * math.sin(seed)
    blk = ring(0, 0, HEAD[0], HEAD[1], 80, 2.0)
    e0, e1 = ax * (cut - .02), ax * (cut + .085)                  # a soft edge, so the face reads as round and the expression stays clear
    Q.fill(blk, mixc(tone_, "#ffffff", .10), k=head, fl=[*e0, *e1, 0.0, .30 + .42 * fa])
    Q.fill(blk, mixc(tone_, "#ffffff", .62), k=head, fl=[*(ax * .20), *(ax * .31), 0.0, .75])      # light thrown back up from the ground
    if fig:
        fig.mark.update(face_shade=Q.o[-2], face_bounce=Q.o[-1])
    Q.fill(blk, "#6b4a52", k=head, fr=[0, 0, HEAD[0] * .80, HEAD[0] * 1.02, 0.0, .34])
    if st.get("soot"):                        # blackened by the blast, clean where the eyes were squeezed shut
        Q.fill(head, "#5a4a50", a=.62 * st["soot"], k=head)
        for i in range(16):
            a_, r_ = i * 2.4 + seed, .05 + .24 * ((i * .618) % 1)
            Q.fill(ring(math.cos(a_) * r_, math.sin(a_) * r_, .045 + .04 * ((i * .37) % 1), .034, 16), "#2c222c", a=.22 * st["soot"], k=head)
        for sd in (-1, 1):
            Q.fill(wrap(ring(sd * .078, .0, .066, .060, 28), deg), skin, a=.92, k=head)
    if d.get("hat") in WINDOW:                                    # the face shows through a window
        WR.hat(Q, d, view, seed, deg, head, fig)
    if view == "front":
        if d.get("stubble"):
            for i in range(90):
                a_, r = i * 2.399, .14 * math.sqrt((i % 45) / 45)
                Q.fill(wrap(ring(math.cos(a_) * r * 1.15, -.135 + math.sin(a_) * r * .62, .0036, .0036, 6), deg), "#857a90", k=head)
        if d.get("freckles"):
            for i in range(10):
                Q.fill(wrap(ring((-1 if i % 2 else 1) * (.115 + .022 * math.cos(i * 2.1)), -.060 + .020 * math.sin(i * 2.7), .0052, .0046, 8), deg), "#c98a63", k=head)
        if st.get("flush"):
            Q.fill(head, "#e0453a", a=.55 * st["flush"])
        if d.get("beard") and d["beard"] != "goatee":
            _fullbeard(Q, d, deg, seed)
        F = Pen()
        _face(F, d, st, seed)
        if fig:
            fig.call("face", F, fig)
        _map(F.o, lambda q: wrap(q, deg))
        for s in F.o:
            s["k"] = s.get("k") or grow(head, OUT * (3 if d.get("beard") or d.get("moustache") else .5)).round(4).tolist()
        Q.o += F.o
    if fig:
        fig.call("head", Q, fig)
    _hair(Q, d, seed, "over", deg, head)
    if fig:
        fig.call("hair", Q, fig)
    if d.get("hat") not in WINDOW:
        n0 = len(Q.o)
        WR.hat(Q, d, view, seed, deg, head, fig)
        _map(Q.o[n0:], lambda q: q + [0, .030])
        for q_ in list(Q.o[n0:]):                                 # one clear facet of shade and a shine on each big piece
            z_ = np.asarray(q_["p"])
            if q_["c"] == INK or len(z_) < 24 or np.ptp(z_[:, 0]) < .25 or np.ptp(z_[:, 1]) < .05 or q_.get("a", 1) < 1:
                continue
            c0 = z_.mean(0)
            Q.fill(z_, "#2a1030", k=q_.get("k", z_), fl=[c0[0] - sx * .060, c0[1], c0[0] - sx * .078, c0[1] - .004, 0.0, .34])
    if d.get("wear"):
        WR.wear_head(Q, d, st, view, deg, head)
    if fig:
        fig.call("top", Q, fig)
    _map(Q.o, lambda q: rot(q, -hl) + hc)
    over = [i for i in (1, 0) if i not in behind]
    high = [i for i in over if AR[i][2][1] > hc[1] - HEAD[1] * 1.04]   # raised hands pass in front of the head
    if st.get("past"):                                            # a big swing goes past the head on the far side, so the face stays clear
        high = []
    if view == "back" and not st.get("prop"):                    # seen from behind, hands at the face are on the far side
        high = []
    for i in over:
        if i not in high:
            arm(i)
    if prop and not far and not st.get("prop_top") and ph not in high:
        prop_()
    P.o += Q.o
    for i in high:
        arm(i)
    if prop and not far and (st.get("prop_top") or ph in high):
        prop_()
    if fig:
        fig.call("over", P, fig)
    if st.get("spin"):                                            # tumbling round the middle of the body
        c_ = np.array([0, leg * .9])
        _map(P.o, lambda q: rot(q, st["spin"], c_))
    if st.get("flip", 1) < 0:
        _map(P.o, lambda q: q * [-1, 1])
    return P.o


def camel(d, st):
    """side-on camel, 2.2 m at the head, facing left (flip = -1 turns it)"""
    P = Pen()
    t, seed, bob = st["t"], d.get("seed", 1), st.get("bob", 0) * .7
    c = d.get("body_c", "#d9a35c")
    lo, hi, y0 = shade(c, .66), shade(c, 1.25), 1.18 + bob
    feet = st.get("feet")
    for i, x in enumerate((-.34, .36, -.22, .50)):                # far legs first, darker
        dx, dy = feet[(i + i // 2) % 2] if feet else (0, 0)
        dx = (dx - (.095 if (i + i // 2) % 2 == 0 else -.095)) * 1.1 if feet else 0
        kn = np.array([x + dx * .45 + (.03 if x > 0 else -.03), .60 + dy * .7 + bob])
        ft = np.array([x + dx, .04 + dy])
        L_ = spl([(x, y0 - .12), kn, ft], 20)
        col = lo if i < 2 else c
        P.line(L_, .120 + .030, INK, .070 + .030)
        P.line(L_, .120, col, .066)
        P.fill(grow(ring(kn[0], kn[1], .050, .060, 20), .006), shade(col, .84))
        P.inked(ring(ft[0] - .02, ft[1] - .005, .082, .046, 24, 2.4), shade(col, .74), .014, seed + i)
    tail = spl([(.66, y0 + .10), (.82, y0 - .06 + .02 * math.sin(t * 3)), (.78 + .05 * math.sin(t * 3.4), y0 - .42)], 16)
    P.line(tail, .050, INK, .032)
    P.line(tail[-4:], .060, INK, .040)
    nod = .030 * _n(seed + 2, t, 1.3) + st.get("pitch", 0) * .06
    hd = np.array([-1.16, y0 + .82 + nod])
    neck = spl([(-.46, y0 - .02), (-.78, y0 - .10), (-.98, y0 + .22), tuple(hd + [.10, -.06])], 30)
    P.line(neck, .30 + .054, INK, .17 + .054)
    a = np.linspace(0, 2 * np.pi, 110, endpoint=False)
    br = 1 + .010 * math.sin(t * 2.0 + seed)
    hump = .34 * np.exp(-((np.degrees(a) - 88) / 24) ** 2)
    body = np.stack([np.cos(a) * .68, y0 + np.sin(a) * (.31 + hump) * br], 1)
    P.inked(body, c, OUT * 1.1, seed, l=[-.2, y0 + .5, .15, y0 - .35, lo])
    P.line(neck, .30, c, .17)
    P.line(neck + [.045, -.03], .050, lo, .020, a=.7)
    for i in range(16):                                           # shaggy hair on the hump and the throat
        u = i / 15
        x = -.30 + .60 * u
        yb = y0 + .60 - 1.25 * x * x
        P.line(curve((x, yb), (x + .02, yb - .07), (x + .05, yb - .10)), .016, lo if i % 3 else hi, .003, k=body)
    if d.get("saddle_c"):
        s_ = d["saddle_c"]
        q = np.vstack([spl([(-.34, y0 + .52), (-.04, y0 + .70), (.30, y0 + .54)], 20), spl([(.40, y0 + .02), (.36, y0 - .16), (-.34, y0 - .16), (-.42, y0 + .04)], 24)])
        P.inked(q, s_, OUT * .9, seed, l=[0, y0 + .5, 0, y0 - .2, shade(s_, .7)])
        for k, col in ((.10, "#f3c64b"), (.0, "#2f6f86"), (-.09, "#f7efe0")):
            P.line([(-.42, y0 + k), (.42, y0 + k)], .036, col, k=q)
        for x in np.linspace(-.32, .34, 10):
            P.line([(x, y0 - .15), (x + .01, y0 - .25)], .016, "#f3c64b")
    h = np.vstack([spl([(.14, .10), (.02, .17), (-.14, .12), (-.30, .04), (-.40, -.04), (-.40, -.13), (-.26, -.17), (-.06, -.14), (.10, -.10)], 60)]) + hd
    P.inked(h, c, OUT, seed, l=[float(hd[0] - .1), float(hd[1] + .1), float(hd[0]), float(hd[1] - .18), lo])
    for k, sd in ((.10, 1), (.02, .6)):
        P.inked(rot(ring(0, 0, .030, .070, 20), -.5 * sd) + hd + [k, .19], shade(c, .9 if sd < 1 else 1), .016, seed)
    bl = st.get("blink", 0)
    e = hd + [-.07, .075]
    P.fill(ring(*e, .042, .040), INK)
    P.fill(ring(*e, .032, .032 * max(.1, 1 - bl)), "#fffefb")
    P.fill(ring(e[0] - .010, e[1] - .004, .015, .018 * max(.1, 1 - bl)), INK)
    P.fill(np.vstack([ring(e[0], e[1] + .004, .046, .044, 30)[1:15]]), c)
    P.line(curve(e + [-.048, .004], e + [0, .022], e + [.046, .010]), .014)
    ch = .012 * math.sin(t * 6.5)
    P.line(spl([hd + [-.39, -.07], hd + [-.28, -.10 + ch], hd + [-.14, -.085]], 14), .013, INK, .005)
    P.fill(ring(*(hd + [-.36, -.005]), .013, .009, 12), INK)
    P.line(spl([hd + [.06, .13], hd + [-.02, -.02], hd + [-.04, -.15]], 10), .022, d.get("rein_c", "#b5383a"))
    P.line(spl([hd + [-.24, .06], hd + [-.22, -.05], hd + [-.22, -.165]], 10), .020, d.get("rein_c", "#b5383a"))
    if st.get("flip", 1) < 0:
        _map(P.o, lambda q: q * [-1, 1])
    return P.o


def sheep(d, st):
    """side-on sheep, about 1.1 m tall, facing left (flip = -1 turns it)"""
    P = Pen()
    t, seed, bob = st["t"], d.get("seed", 1), st.get("bob", 0)
    wool, dark, y0 = d.get("body_c", "#fbf5ea"), d.get("skin", "#4a3d4c"), .64 + bob
    feet = st.get("feet")
    for i, x in enumerate((-.24, -.12, .16, .28)):
        dx, dy = (feet[i % 2] if feet else (0, 0))
        dx = (dx - (.095 if i % 2 == 0 else -.095)) * .6 if feet else 0
        P.line([(x, y0 - .10), (x + dx, .02 + dy)], .050, INK)
        P.line([(x + dx, .07 + dy), (x + dx - .012, .02 + dy)], .064, INK)
    a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    k = 1 + .065 * np.abs(np.sin(a * 5.5 + seed))
    br = 1 + .012 * math.sin(t * 2.3 + seed)
    body = np.stack([np.cos(a) * .43 * k * br, y0 + .06 + np.sin(a) * .29 * k], 1)
    P.inked(body, wool, OUT, seed, r=[-.08, y0 + .18, .14, .48, mixc(wool, "#a596bd", .60)])
    for q in ((-.12, .14), (.10, .20), (.22, .02), (-.02, -.02), (.02, .10)):
        c = ring(q[0], y0 + .06 + q[1], .07, .055, 24)
        P.line(c[2:14], .011, mixc(wool, "#8d7fa3", .7))
    P.inked(ring(.45, y0 + .13, .07, .06, 20), wool, OUT * .8, seed)
    hy = .030 * _n(seed + 2, t, 1.6) + st.get("pitch", 0) * .05
    h = np.array([-.46, y0 + .20 + hy])
    for sd in (-1, 1):
        P.inked(rot(ring(0, 0, .095, .042, 24), sd * .35, (0, 0)) + h + [.02 + sd * .15, .07], dark, OUT * .6, seed)
    P.inked(ring(h[0], h[1] - .03, .135, .185, 40, 2.3), dark, OUT * .9, seed, l=[float(h[0] - .1), float(h[1]), float(h[0] + .16), float(h[1]), shade(dark, .7)])
    top = np.stack([np.cos(a) * .135, np.sin(a) * .085], 1) * (1 + .10 * np.abs(np.sin(a * 4)))[:, None] + h + [.01, .15]
    P.inked(top, wool, OUT * .8, seed)
    bl = st.get("blink", 0)
    for sd in (-1, 1):
        e = h + [sd * .060, .025]
        P.fill(ring(*e, .041, .041 * max(.12, 1 - bl)), "#fffefb")
        P.fill(ring(e[0] + sd * .004 - .008, e[1], .014, .015 * max(.12, 1 - bl)), INK)
    talk = st.get("viseme") not in (None, "flat") or st["face"]["mouth"] in ("oh", "shout", "laugh")
    if talk:
        P.fill(ring(h[0], h[1] - .115, .036, .032), "#1a0f18")
        P.fill(ring(h[0], h[1] - .128, .022, .014), "#d4566a")
    else:
        P.line(curve(h + [-.045, -.11], h + [0, -.125], h + [.045, -.11]), .011, "#16101a")
    if st.get("flip", 1) < 0:
        _map(P.o, lambda q: q * [-1, 1])
    return P.o


def face(name, **over):
    e, l, a, b, m, *o = FACES[name]
    f = dict(eyes=e, lid=l, ang=a, lift=b, mouth=m, odd=o[0] if o else 0)
    f.update(over)
    return f


# ---------------------------------------------------------------- light on people
def relight(im, ppm, g):
    """im: straight-alpha BGRA of one person. g = dict(c=colour, dir=(x, y) towards the light, k=strength, shade=colour, s=strength).
    The figure is treated as softly rounded: the side that faces the light takes its colour, the other side the shade."""
    import cv2
    a = im[..., 3].astype(np.float32) / 255
    f = im[..., :3].astype(np.float32) / 255
    ink = np.clip((f.max(2) - .16) / .22, 0, 1)                  # the drawn line stays dark
    dx, dy = float(g["dir"][0]), float(g["dir"][1])
    n = math.hypot(dx, dy) + 1e-6
    dx, dy = dx / n, -dy / n                                     # pictures run downwards
    solid = (a > .5).astype(np.uint8)
    fill_ = cv2.morphologyEx((solid * ((f.max(2) > .30).astype(np.uint8))), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    d = cv2.distanceTransform(fill_, cv2.DIST_L2, 3) / ppm
    h = np.sqrt(np.clip(1 - (1 - np.clip(d / .15, 0, 1)) ** 2, 0, 1)).astype(np.float32)
    h = cv2.GaussianBlur(h, (0, 0), max(.8, .016 * ppm))
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) * ppm * .15 / 8
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) * ppm * .15 / 8
    q = -(gx * dx + gy * dy) / np.sqrt(1 + gx * gx + gy * gy)    # -1 away from the light, 1 towards it
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]].astype(np.float32)
    ext = (xx / im.shape[1] - .5) * dx + (yy / im.shape[0] - .5) * dy           # and a soft fall-off over the whole figure
    lit = np.clip(q * 1.25 + ext * .55 - .10, 0, 1)
    dark = np.clip(-q * .9 - ext * .9 + .06, 0, 1)
    if g.get("step"):                                             # the ink look: one clear edge between light and shade
        lit, dark = np.clip((lit - .36) / .06, 0, 1) * .62, np.clip((dark - .40) / .06, 0, 1) * .85
    lc, sc = (np.array(_rgb(g[k])[::-1], np.float32) / 255 for k in ("c", "shade"))
    f = f * (1 - (dark * g.get("s", .4) * ink)[..., None] * (1 - sc))
    m = (lit * g.get("k", .5) * ink)[..., None]
    f = f * (1 - m * .35) + (f * .55 + .45) * lc * m
    im[..., :3] = np.clip(f * 255 + .5, 0, 255).astype(np.uint8)
    return im


# ---------------------------------------------------------------- raster
def raster(shapes, win, ppm, ss=3):
    """win = (x0,y0,x1,y1) metres, ppm = pixels per metre. Returns straight-alpha RGBA uint8, y down.
    Drawn ss times larger with hard edges, then averaged down; solid shapes go straight onto the canvas."""
    import cv2
    if len(shapes) == 1 and any(k in shapes[0] for k in ("beast", "camel3d", "horse3d")):
        import solids
        return solids.paint(shapes[0], win, ppm)
    W, H = max(1, int(round((win[2] - win[0]) * ppm))), max(1, int(round((win[3] - win[1]) * ppm)))
    S, w, h = ppm * ss, W * ss, H * ss
    im = np.zeros((h, w, 4), np.uint8)
    px = lambda p: (np.asarray(p, float) - [win[0], win[3]]) * [S, -S]
    q16 = lambda p: [np.round(p * 16).astype(np.int32)]

    def mask(p, x0, y0, n, m):
        o = np.zeros((m, n), np.uint8)
        cv2.fillPoly(o, q16(p - [x0, y0]), 255, cv2.LINE_8, 4)
        return o
    for s in shapes:
        p, c, a = px(s["p"]), _rgb(s["c"]), s.get("a", 1)
        if a >= 1 and "k" not in s and "r" not in s and "l" not in s:
            cv2.fillPoly(im, q16(p), (*c, 255), cv2.LINE_8, 4)
            continue
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        n, m_ = int(x1 - x0), int(y1 - y0)
        m = mask(p, x0, y0, n, m_)
        if "fl" in s or "fr" in s:                                # a tint whose strength fades across the shape
            if "k" in s:
                m = cv2.bitwise_and(m, mask(px(s["k"]), x0, y0, n, m_))
            yy, xx = np.mgrid[0:m_:2, 0:n:2].astype(np.float32)
            if "fl" in s:
                A, E = px([s["fl"][0:2]])[0] - [x0, y0], px([s["fl"][2:4]])[0] - [x0, y0]
                v, a0, a1 = E - A, *s["fl"][4:6]
                g = ((xx - A[0]) * v[0] + (yy - A[1]) * v[1]) / (v @ v)
            else:
                cx, cy, r0, r1, a0, a1 = s["fr"]
                o = px([[cx, cy]])[0] - [x0, y0]
                g = (np.hypot(xx - o[0], yy - o[1]) / S - r0) / (r1 - r0)
            g = np.clip(g, 0, 1)
            g = g * g * (3 - 2 * g)
            al_ = cv2.resize((a0 + (a1 - a0) * g).astype(np.float32), (n, m_), interpolation=cv2.INTER_LINEAR)[..., None] * a
            R = im[y0:y1, x0:x1]
            b = R.astype(np.float32)
            b[..., :3] += (np.float32(c) - b[..., :3]) * al_
            cv2.copyTo(np.clip(b + .5, 0, 255).astype(np.uint8), m, R)
            continue
        if "k" in s:
            m = cv2.bitwise_and(m, mask(px(s["k"]), x0, y0, n, m_))
        R = im[y0:y1, x0:x1]
        if "r" in s or "l" in s:                                  # gradients are smooth: worked out at a third of the size
            yy, xx = np.mgrid[0:m_:3, 0:n:3].astype(np.float32)
            if "r" in s:
                cx, cy, r0, r1, c2 = s["r"]
                o = px([[cx, cy]])[0] - [x0, y0]
                g = (np.hypot(xx - o[0], yy - o[1]) / S - r0) / (r1 - r0)
            else:
                A, E = px([s["l"][0:2]])[0] - [x0, y0], px([s["l"][2:4]])[0] - [x0, y0]
                v, c2 = E - A, s["l"][4]
                g = ((xx - A[0]) * v[0] + (yy - A[1]) * v[1]) / (v @ v)
            g = np.clip(g, 0, 1)[..., None]
            f = np.array([*c, 255], np.float32) * (1 - g) + np.array([*_rgb(c2), 255], np.float32) * g
            col = cv2.resize(f.astype(np.float32), (n, m_), interpolation=cv2.INTER_LINEAR)
        else:
            col = np.empty((m_, n, 4), np.float32)
            col[:] = (*c, 255)
        if a < 1:
            b = R.astype(np.float32)
            t = np.where(b[..., 3:] > 0, b, np.float32([*c, 0]))     # nothing below: keep the shape's own colour
            col = np.dstack([t[..., :3] + (col[..., :3] - t[..., :3]) * a, t[..., 3] + (255 - t[..., 3]) * a])
        cv2.copyTo(np.clip(col + .5, 0, 255).astype(np.uint8), m, R)
    al = im[..., 3:].astype(np.uint16)
    im[..., :3] = ((im[..., :3].astype(np.uint16) * al + 127) // 255).astype(np.uint8)
    o = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    o[..., :3] = np.clip(o[..., :3] * 255 / np.maximum(o[..., 3:], 1), 0, 255)
    return o.round().astype(np.uint8)


import wardrobe as WR  # noqa: E402  (at the end: the wardrobe draws with the pen and curves above)

HATS, OUTFITS = WR.HATS, WR.OUTFITS
