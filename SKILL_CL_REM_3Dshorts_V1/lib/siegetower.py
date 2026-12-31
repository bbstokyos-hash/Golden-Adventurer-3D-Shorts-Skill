"""A nine-storey ancient siege tower, 40 m high, on eight solid wheels, built part by part. Original, made by code.

mats(S)                                                    materials, prefix "tw_" (called by siege_tower itself; safe to call twice)
siege_tower(S, at=(70, 0, 0), yaw=180, node="tower")         the tower; returns its key points in the tower's own metres
roll_keys(x0, x1, t0=0, dur=4, ...)                        plan keys: the tower rolls along world x and every wheel turns by exactly distance / radius
rest_keys(x, ...)                                          plan keys that park the tower at world x with the wheels turned as far as that way is long
shutter_keys(i, open, at, dur)                             plan keys that open or shut the front shutter number i (0 = shut, 65 = wide open)
PUSH, PUSH_HANDS, CAPSTAN, DIM, SHUTTERS                   standing points, hand points, sizes, the rest angle of every front shutter
push_world(i, x, z=0, yaw=180)                             world place (x, z) of standing point i when the tower stands at world x
push_grip(i)                                               the "grip" entry for pusher i: both hands on the bar
wheel_angle(i, x)                                          the angle of wheel i when the tower stands at world x (rolled from X_REF = 70 without slipping)

The tower's own axes: +x is its front (the side with the ports and the bridge), y up, +z its right side, zero on the ground under the middle.
With yaw 180 the front looks towards world -x, and the tower's -z side looks towards world +z.
Moving parts (children of `node`; a child's keys are in the tower's own metres and degrees):
  node                the whole tower: pos in world metres, rot [roll, yaw, pitch]
  node_w0 .. node_w7  the wheels, axle along z: w0..w3 on the -z side from front to back, w4..w7 on the +z side from front to back.
                      They turn with rot [0, 0, a]; rolling forward (towards the tower's +x) makes a fall. Use roll_keys().
  node_sh0 .. sh20    the shutters of the front ports, hinged on their top edge, numbered from the lowest storey up and from the tower's
                      right (-u) to its left. rot [-(TILT + open), 90, 0]; use shutter_keys().
  node_bridge         the fighting bridge in the middle port of the second storey, hinged at the wall-walk height (y 9.1). At rest it stands
                      raised: rot [0, 0, 76]. rot [0, 0, 0] lays it out flat in front of the tower (then hide node_bridge_rope).
  node_bridge_rope    the two ropes that hold the raised bridge: hide with pos [0, -80, 0]
  node_cap            the capstan on the first deck at the back: spins on y, rot [0, a, 0]
"""
import math

import cv2
import numpy as np

import tex as T
from kit import Mesh, box, cyl, extrude, lathe, sag, sheet, sphere, tube

TV = "a"                                                          # raise after changing a painted surface, so it is painted again

# ---------------------------------------------------------------- sizes
R_W, T_W = 1.8, .80                                               # wheel: radius and thickness
WX = (7.2, 2.4, -2.4, -7.2)                                       # the four axles, front to back
WZ = 8.6                                                          # middle of a wheel, from the tower's centre line
DECK = 2.6                                                        # the first deck
HS = (5.2, 4.6, 4.3, 4.1, 3.9, 3.7, 3.5, 3.3, 3.1)                # the nine storeys
FL = [DECK]
for _h in HS:
    FL.append(round(FL[-1] + _h, 3))                              # floor heights; FL[9] = 38.3 is the roof deck
HW0, HW1 = 7.8, 4.4                                               # half width of the body at the first deck and at the roof deck
SLOPE = (HW0 - HW1) / (FL[9] - FL[0])
TILT = math.degrees(math.atan(SLOPE))                             # how far every wall leans inwards (5.4 degrees)
BELT = .46                                                        # height of the timber belt at every floor
FR = .22                                                          # width of a port frame
BRIDGE_Y, BRIDGE_L = FL[1] + 1.3, 4.6
CAP_AT = (-5.2, DECK + .02, 0.0)
PH = (0, 37, 81, 14, 55, 9, 66, 28)                               # rest angle of each wheel, so that they do not look like copies
X_REF = 70.0                                                      # world x at which the wheels stand at their rest angle
DIM = dict(high=FL[9] + 1.2, mast_top=FL[9] + 7.4, base=2 * (WZ + T_W / 2), wheel_r=R_W, wheel_w=T_W, axles=WX, wheel_z=WZ, deck=DECK, floors=tuple(FL), half0=HW0, half1=HW1,
           tilt=TILT, bridge_y=BRIDGE_Y, bridge_len=BRIDGE_L, front=9.0, back=-16.4)


def hw(y):
    """half width of the body at height y"""
    return HW0 - SLOPE * (y - FL[0])


# ---------------------------------------------------------------- people places
_BARS = (-10.4, -12.3, -14.2, -16.1)                              # the cross bars behind the tower
_BARZ = (-6.6, -4.25, -3.05, -1.25, 1.25, 3.05, 4.25, 6.6)
BAR_Y = 1.05
PUSH = [(bx - .46, 0.0, z) for z in _BARZ for bx in _BARS]        # standing points, the -z side first (with yaw 180 that is the side towards world +z); facing +x
PUSH_HANDS = [((bx, BAR_Y, z - .2), (bx, BAR_Y, z + .2)) for z in _BARZ for bx in _BARS]          # the two places on the bar for the hands of each
CAPSTAN = [(CAP_AT[0] + 2.0 * math.cos(a), DECK + .02, 2.0 * math.sin(a)) for a in np.radians(np.arange(8) * 45 + 22.5)]   # on the first deck, round the capstan
SHUTTERS = []                                                     # filled by siege_tower(): the rest opening (degrees) of each front shutter


def push_grip(i, node="tower"):
    """the "grip" of pusher i: both hands on the cross bar in front of standing point i"""
    a, b = PUSH_HANDS[i]
    return [[node, list(a)], [node, list(b)]]


def push_world(i, x, z=0.0, yaw=180.0):
    """world (x, z) of standing point i for a tower standing at world (x, z)"""
    a = math.radians(yaw)
    p = PUSH[i]
    return (round(x + p[0] * math.cos(a) + p[2] * math.sin(a), 3), round(z - p[0] * math.sin(a) + p[2] * math.cos(a), 3))


# ---------------------------------------------------------------- plan keys
def _after(cue, s):
    if isinstance(cue, (int, float)):
        return round(cue + s, 3)
    import re
    m = re.match(r"^(.*?)([+-]\d*\.?\d+)?$", cue)
    d = float(m.group(2) or 0) + s
    return m.group(1) if abs(d) < .005 else f"{m.group(1)}{d:+.2f}"


def wheel_angle(i, x, yaw=180.0):
    """the angle of wheel i (degrees about z) when the tower stands at world x: it has rolled from X_REF without slipping"""
    return PH[i] - math.degrees((x - X_REF) * math.cos(math.radians(yaw)) / R_W)


def rest_keys(x, node="tower", z=0.0, y=0.0, yaw=180.0, tilt=(0.0, 0.0)):
    """the tower standing at world x (and z), its wheels turned as far as the way from X_REF is long. tilt = (roll, pitch) in degrees"""
    out = {node: [dict(at=-5, pos=[round(x, 3), round(y, 3), round(z, 3)], rot=[tilt[0], yaw, tilt[1]])]}
    for i in range(8):
        out[f"{node}_w{i}"] = [dict(at=-5, rot=[0, 0, round(wheel_angle(i, x, yaw), 2)])]
    return out


def roll_keys(x0, x1, t0=0, dur=4.0, node="tower", z=0.0, yaw=180.0, ease="linear", y0=0.0, y1=None, tilt0=(0.0, 0.0), tilt1=None, steps=None):
    """The tower rolls along world x from x0 to x1, starting at the cue t0 and taking dur seconds; every wheel turns by exactly distance / radius.
    Tower and wheels get the same times and the same ease, so they never slip against each other.
    y0, y1 = height of the tower's zero (below 0 = sunk into mud); tilt0, tilt1 = (roll, pitch) degrees: pitch below 0 dips the front,
    roll above 0 leans the top towards the tower's +z side (with yaw 180 that is towards world -z).
    steps = a number: the way is cut into that many linear pieces that follow `ease` given as a function u -> 0..1 (for a start-and-stop of your own)"""
    y1 = y0 if y1 is None else y1
    tilt1 = tilt0 if tilt1 is None else tilt1
    P = lambda u: [round(x0 + (x1 - x0) * u, 3), round(y0 + (y1 - y0) * u, 3), round(z, 3)]
    Rr = lambda u: [round(tilt0[0] + (tilt1[0] - tilt0[0]) * u, 2), yaw, round(tilt0[1] + (tilt1[1] - tilt0[1]) * u, 2)]
    W = lambda i, u: [0, 0, round(wheel_angle(i, x0 + (x1 - x0) * u, yaw), 2)]
    out = {node: [dict(at=-5, pos=P(0), rot=Rr(0))]}
    for i in range(8):
        out[f"{node}_w{i}"] = [dict(at=-5, rot=W(i, 0))]
    if steps and callable(ease):
        us = [ease(k / steps) for k in range(steps + 1)]
        for k in range(steps):
            a, d = _after(t0, dur * k / steps), round(dur / steps, 3)
            out[node].append(dict(at=a, dur=d, pos=P(us[k + 1]), rot=Rr(us[k + 1]), ease="linear"))
            for i in range(8):
                out[f"{node}_w{i}"].append(dict(at=a, dur=d, rot=W(i, us[k + 1]), ease="linear"))
        return out
    out[node].append(dict(at=t0, dur=dur, pos=P(1), rot=Rr(1), ease=ease))
    for i in range(8):
        out[f"{node}_w{i}"].append(dict(at=t0, dur=dur, rot=W(i, 1), ease=ease))
    return out


def shutter_keys(i, open=65.0, at=0, dur=.6, node="tower", ease="smooth"):
    """front shutter i swings to `open` degrees (0 = shut flat on the wall)"""
    return {f"{node}_sh{i}": [dict(at=at, dur=dur, rot=[round(-(TILT + open), 2), 90, 0], ease=ease)]}


# ---------------------------------------------------------------- small helpers
def _join(ms):
    ms = [m for m in ms if m is not None and len(m.v)]
    off = np.cumsum([0] + [len(m.v) for m in ms[:-1]])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + k for m, k in zip(ms, off)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]), [e for m in ms for e in m.e])


def _flip(m):
    return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _both(m):
    return _join([m, _flip(m)])


def Zx(m):
    """turns a shape built along y so that it points along +z"""
    return m.move(rot=(90, 0, 0))


def Xx(m):
    """turns a shape built along y so that it points along +x"""
    return m.move(rot=(0, 0, -90))


def _R(d, hint=(1, 0, 0)):
    """3 x 3 whose middle column is the direction d; its first column stays as near to `hint` as it can"""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    h = np.asarray(hint, float)
    x = h - d * (h @ d)
    if np.linalg.norm(x) < 1e-5:
        h = np.array([0, 0, 1.])
        x = h - d * (h @ d)
    x /= np.linalg.norm(x)
    return np.stack([x, d, np.cross(x, d)], 1)


def _xf(m, R, t=(0, 0, 0)):
    t = np.asarray(t, float)
    return Mesh(m.v @ R.T + t, m.i, m.n @ R.T, m.uv, [np.asarray(e) @ R.T + t for e in m.e])


def beam(p, q, w, t=None, bevel=.03, hint=(1, 0, 0)):
    """a squared timber from p to q. Lying beams: w = across, t = height. Standing beams: w along x (or `hint`), t along z"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return _xf(box(w, float(np.linalg.norm(q - p)), w if t is None else t, bevel), _R(q - p, hint), p)


def pole(p, q, r, seg=8):
    return tube([p, q], r, seg)


def rope(path, r=.03, seg=6):
    return tube(path, r, seg)


def _frames(n):
    n = np.asarray(n, float).reshape(-1, 3)
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    a = np.where(np.abs(n[:, 1:2]) < .9, [[0., 1., 0.]], [[1., 0., 0.]])
    x = np.cross(a, n)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return np.stack([x, n, np.cross(x, n)], 2)


def _inst(mesh, pts, nrm, s=1.0):
    """copies of a mesh (built pointing along y) at pts, each pointing along its own direction"""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if not len(pts):
        return None
    R = _frames(np.broadcast_to(np.asarray(nrm, float), pts.shape))
    s = np.broadcast_to(np.asarray(s, float), (len(pts),))
    V = np.einsum("kij,vj->kvi", R, mesh.v) * s[:, None, None] + pts[:, None, :]
    N = np.einsum("kij,vj->kvi", R, mesh.n)
    I = mesh.i[None] + (np.arange(len(pts)) * len(mesh.v))[:, None, None]
    return Mesh(V.reshape(-1, 3), I.reshape(-1, 3), N.reshape(-1, 3), np.tile(mesh.uv, (len(pts), 1)))


def _ring(c, r, n=14, axis="z"):
    a = np.linspace(0, 2 * np.pi, n + 1)
    o = {"z": (np.cos(a), np.sin(a), a * 0), "x": (a * 0, np.cos(a), np.sin(a)), "y": (np.cos(a), a * 0, np.sin(a))}[axis]
    return np.asarray(c, float) + np.stack(o, 1) * r


STUD = Mesh([[1, 0, 1], [1, 0, -1], [-1, 0, -1], [-1, 0, 1], [0, .9, 0]], [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]).flat()     # a nail head, 4 triangles
DOME = lathe([(1, 0), (.74, .5), (.02, .8)], 5)                   # a round bolt head, 20 triangles
DOME7 = lathe([(1, 0), (.74, .5), (.02, .8)], 7)
DOME8 = lathe([(1, 0), (.92, .28), (.62, .62), (.02, .8)], 7)     # a rounder one for the wheels, seen from an arm's length
INK = dict(keep_ink=True, edge=0)


class Face:
    """one wall of the leaning body: u runs to the viewer's right, y is the height, out is metres away from the wall"""

    def __init__(s, yaw):
        s.yaw = yaw
        a = math.radians(yaw)
        s.r, s.n = np.array([math.cos(a), 0, -math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)])
        s.up = np.array([0, 1., 0]) * math.cos(math.radians(TILT)) - s.n * math.sin(math.radians(TILT))    # up along the wall
        s.nn = s.n * math.cos(math.radians(TILT)) + np.array([0, 1., 0]) * math.sin(math.radians(TILT))     # square out of the wall

    def p(s, u, y, out=0.0):
        return s.r * u + s.n * (hw(y) + out) + np.array([0, y, 0])

    def rot(s, rz=0.0, open=0.0):
        return (-TILT - open, s.yaw, rz)


FRONT, SIDE_R, SIDE_L, BACK = Face(90), Face(180), Face(0), Face(270)      # SIDE_R is the -z side, SIDE_L the +z side


def _ports(front, k):
    """the ports of storey k on a wall: sill, head, [(u, width)], where its posts stand (share of the half width)"""
    if front:
        if k < 4:
            w, h, s = (2.2, 1.9, 1.8, 1.7)[k], (2.2, 2.4, 1.8, 1.7)[k], FL[k] + (1.5, 1.3, 1.3, 1.25)[k]
            fr, pf = (-.58, 0, .58), (-.29, .29)
        else:
            w = h = (1.5, 1.5, 1.4, 1.3, 1.2)[k - 4]
            s, fr, pf = FL[k] + 1.1, (-.36, .36), (0,)
    elif k < 4:
        w = h = 1.3
        s, fr, pf = FL[k] + (2.0, 1.7, 1.6, 1.5)[k], (-.46, .46), (0,)
    else:
        w = h = 1.1
        s, fr, pf = FL[k] + 1.2, (0,), (-.5, .5)
    ym = s + h / 2
    return s, s + h, [(f * hw(ym), w) for f in fr], pf


# ---------------------------------------------------------------- painted surfaces
def tex_wood(base="#b9813f", n=1024, seed=3, across=False, knots=5):
    """sawn timber, the grain running up the picture (or across it): streaks, a few knots, checks and adze marks"""
    r = np.random.default_rng(seed)
    b = T.rgb(base)
    a = cv2.resize(np.asarray(T.noise(n // 16, 4, seed, 3, w=n), np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    c = cv2.resize(np.asarray(T.noise(n // 32, 3, seed + 1, 2, w=n), np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    st = np.clip(a * .6 + c * .4, 0, 1)[..., None]
    im = b * .66 * (1 - st) + np.minimum(b * 1.24, 255) * st
    big = (T.noise(n, 3, seed + 2, 3) - .5)[..., None]
    im = np.ascontiguousarray(im * (1 + .22 * big), np.float32)
    for _ in range(knots):
        c0 = tuple(int(q) for q in r.integers(60, n - 60, 2))
        for q in range(4, 0, -1):
            cv2.ellipse(im, c0, (q * 5, q * 12), 0, 0, 360, tuple(float(v) * (.86 - q * .07) for v in b), 2, cv2.LINE_AA)
        cv2.ellipse(im, c0, (4, 8), 0, 0, 360, tuple(float(v) * .38 for v in b), -1, cv2.LINE_AA)
    for _ in range(16):                                           # checks: dark splits along the grain
        c0 = r.integers(0, n, 2)
        cv2.line(im, (int(c0[0]), int(c0[1])), (int(c0[0] + r.integers(-5, 6)), int(c0[1] + r.integers(50, 300))), tuple(float(v) * .36 for v in b), int(r.integers(2, 4)), cv2.LINE_AA)
    for _ in range(26):                                           # pale adze marks across the grain
        c0 = r.integers(0, n, 2)
        cv2.line(im, (int(c0[0]), int(c0[1])), (int(c0[0] + r.integers(14, 44)), int(c0[1] + r.integers(-3, 4))), tuple(min(255., float(v) * 1.22) for v in b), 2, cv2.LINE_AA)
    im = cv2.GaussianBlur(im, (0, 0), .7)
    return T.done(np.rot90(im).copy() if across else im)


def tex_hide(base="#8a5a34", patch=None, n=512, seed=1, hair=1.0, rope="#d8b67c"):
    """one stretched hide, hair side out: a darker spine, hair lying downwards, a dry rim pierced for the lacing"""
    r = np.random.default_rng(seed)
    b = T.rgb(base)
    f = T.noise(n, 4, seed, 4)
    im = b * (.80 + .40 * f)[..., None]
    if patch:
        m = np.clip((T.noise(n, 3, seed + 7, 3) - .52) * 9, 0, 1)[..., None]
        im = im * (1 - m) + T.rgb(patch) * (.9 + .2 * f[..., None]) * m
    s = T.strokes(n, int(2600 * hair), 30, 2, math.pi / 2, .22, seed + 3)
    im = im * (1 + .20 * s)[..., None]
    x = np.linspace(-1, 1, n, dtype=np.float32)
    im *= (1 - .20 * np.exp(-(x / .11) ** 2))[None, :, None]
    u = (np.arange(n) + .5) / n
    d = np.minimum(np.minimum(u[None, :], 1 - u[None, :]), np.minimum(u[:, None], 1 - u[:, None]))
    im *= (1 - .34 * np.clip(1 - d / .085, 0, 1) ** 1.3)[..., None]
    im = np.ascontiguousarray(im, np.float32)
    k, o = 11, int(n * .052)
    rc, dk = tuple(float(v) for v in T.rgb(rope)), tuple(float(v) * .30 for v in b)
    for i in range(k):                                            # lacing: holes and slanting rope stitches round the rim
        t = int((i + .5) / k * n)
        for (px, py, dx, dy) in ((t, o, 16, -int(o * 1.6)), (t, n - o, 16, int(o * 1.6)), (o, t, -int(o * 1.6), 16), (n - o, t, int(o * 1.6), 16)):
            cv2.circle(im, (px, py), 6, dk, -1, cv2.LINE_AA)
            cv2.line(im, (px + 2, py + 2), (px + dx + 2, py + dy + 2), dk, 7, cv2.LINE_AA)
            cv2.line(im, (px, py), (px + dx, py + dy), rc, 5, cv2.LINE_AA)
    for _ in range(5):                                            # scars and scrapes
        c0 = r.integers(40, n - 40, 2)
        cv2.line(im, (int(c0[0]), int(c0[1])), (int(c0[0] + r.integers(-30, 31)), int(c0[1] + r.integers(20, 70))), tuple(float(v) * 1.25 for v in b), 2, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .6))


def tex_tyre(w=2048, h=256, seed=9):
    """a forged iron tyre, wrapped once round the wheel: hammer marks, rust, dried mud thrown up at both edges, eight welds"""
    r = np.random.default_rng(seed)
    im = np.ones((h, w, 3), np.float32) * np.array([74, 72, 84], np.float32) * (.80 + .40 * T.noise(h, 6, seed, 4, w=w))[..., None]
    ru = np.clip((T.noise(h, 5, seed + 1, 4, w=w) - .50) * 4, 0, 1)[..., None]
    im = im * (1 - .55 * ru) + np.array([132, 74, 44], np.float32) * .55 * ru
    v = np.abs(np.linspace(-1, 1, h, dtype=np.float32))[:, None]
    mud = np.clip((T.noise(h, 9, seed + 2, 4, w=w) * .9 + v ** 2 * .9 - .78) * 5, 0, 1)[..., None]
    im = im * (1 - .85 * mud) + np.array([150, 112, 70], np.float32) * (.8 + .3 * T.noise(h, 30, seed + 3, 2, w=w))[..., None] * .85 * mud
    im = np.ascontiguousarray(im, np.float32)
    for k in range(8):
        x = int((k + .5) / 8 * w)
        cv2.line(im, (x, 0), (x + int(r.integers(-6, 7)), h), (30, 28, 34), 5, cv2.LINE_AA)
        cv2.line(im, (x + 5, 0), (x + 5, h), (110, 108, 120), 2, cv2.LINE_AA)
    for _ in range(140):                                          # hammer dents
        c0 = (int(r.integers(0, w)), int(r.integers(0, h)))
        cv2.circle(im, c0, int(r.integers(3, 8)), tuple(float(q) for q in im[c0[1], c0[0]] * .78), -1, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .8))


def tex_endgrain(n=256, seed=4):
    """the sawn end of a beam: year rings and a split"""
    b = T.rgb("#d2a25e")
    im = np.ones((n, n, 3), np.float32) * b * (.9 + .2 * T.noise(n, 6, seed, 3))[..., None]
    im = np.ascontiguousarray(im, np.float32)
    c0 = (int(n * .46), int(n * .54))
    for q in range(3, int(n * .8), 9):
        cv2.circle(im, c0, q, tuple(float(v) * .70 for v in b), 2, cv2.LINE_AA)
    cv2.line(im, c0, (int(n * .95), int(n * .40)), tuple(float(v) * .34 for v in b), 3, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .7))


HIDES = (("tw_hide0", "#90592e", None, 1.0, 1), ("tw_hide1", "#aa5c30", None, 1.0, 2), ("tw_hide2", "#d2a662", None, .55, 3), ("tw_hide3", "#7c4c28", "#d8c196", .9, 4),
         ("tw_hide4", "#5c3c26", None, 1.3, 5), ("tw_hide5", "#c48a44", "#5e3c22", .9, 6))
HIDE_W = (.18, .18, .22, .16, .10, .16)                           # how often each hide is used
HAIR = ("tw_hair_d", "tw_hair_r", "tw_hair_l", "tw_hair_d", "tw_hair_d", "tw_hair_r")


def mats(S):
    if "tw_wood" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, f"tw_{name}_{TV}", fn, *a, **k)
    S.mat("tw_wood", "#ffffff", g("wood", tex_wood, "#b47a3c", 1024, 3), 1.5, .8, bump=.6)                # grain along a beam
    S.mat("tw_woodx", "#ffffff", g("woodx", tex_wood, "#b47a3c", 1024, 3, True), 1.5, .8, bump=.6)       # grain across: lying boards, round poles
    S.mat("tw_dkwood", "#ffffff", g("dkwood", tex_wood, "#7d5029", 1024, 5), 1.3, .85, bump=.6)
    S.mat("tw_dkwoodx", "#ffffff", g("dkwoodx", tex_wood, "#7d5029", 1024, 5, True), 1.3, .85, bump=.6)
    for i, c in enumerate(("#b07636", "#c48c48", "#9a6430")):                                            # the wheel planks
        S.mat(f"tw_wh{i}", "#ffffff", g(f"wh{i}", tex_wood, c, 1024, 11 + i, True, 3), 1.7, .8, bump=.7)
    S.mat("tw_pale", "#ffffff", g("pale", tex_wood, "#cf9c58", 1024, 7), 1.2, .8, bump=.5)               # fresh ash: ladders, bars, shafts
    S.mat("tw_palex", "#ffffff", g("palex", tex_wood, "#cf9c58", 1024, 7, True), 1.2, .8, bump=.5)
    S.mat("tw_planks", "#ffffff", g("planks", T.planks, "#a26f3a", 2048, 8, 31, "#4a2f1c"), 2.4, .85, bump=.6)
    S.mat("tw_backing", "#ffffff", g("backing", T.planks, "#6e4a2a", 1024, 10, 33, "#2c1b10"), 3.0, .9, bump=.5)
    S.mat("tw_inner", "#ffffff", g("inner", T.planks, "#8a5c32", 1024, 10, 35, "#3a2414"), 3.0, .95, bump=.4)
    S.mat("tw_endgrain", "#ffffff", g("endgrain", tex_endgrain), .5, .85)
    for name, base, patch, hair, seed in HIDES:
        S.mat(name, "#ffffff", g(name[3:], tex_hide, base, patch, 512, seed, hair), 1.0, .88, bump=.7)
    S.mat("tw_hair_d", "#2c1c12", rough=.95, leafy=True)
    S.mat("tw_hair_r", "#6e3a1c", rough=.95, leafy=True)
    S.mat("tw_hair_l", "#b08e58", rough=.95, leafy=True)
    S.mat("tw_iron", "#3d3b47", rough=.42, metal=.55)
    S.mat("tw_tyre", "#ffffff", g("tyre", tex_tyre), 1.0, .5, metal=.45, bump=.7)
    S.mat("tw_bronze", "#d09a3a", rough=.28, metal=.65)
    S.mat("tw_rope", "#c9a468", rough=.95)
    S.mat("tw_rope_d", "#8f6e42", rough=.95)
    S.mat("tw_dark", "#2a1b14", rough=.95)
    S.mat("tw_wine", "#96202f", rough=.5)
    S.mat("tw_purple", "#5e2c88", rough=.5)
    S.mat("tw_cloth_w", "#a8222f", rough=.9, wind=.30, root=True)
    S.mat("tw_cloth_p", "#6a32a0", rough=.9, wind=.30, root=True)
    S.mat("tw_mud", "#8e6a40", rough=.95)
    S.mat("tw_mud_d", "#523824", rough=.6)
    S.mat("tw_grease", "#17151a", rough=.16, metal=.3)
    S.mat("tw_leather", "#7b4a28", rough=.55)
    S.mat("tw_stone", "#a69c8e", rough=.9)
    S.mat("tw_clay", "#b9643a", rough=.8)
    S.mat("tw_horn", "#ffd98a", rough=.4, emit=.75)


# ---------------------------------------------------------------- hides
def _pillow(nx, ny, skirt=True, bulge=.07, seed=0):
    """one hide hanging from its top edge (the mesh's zero): 1 wide, 1 high, bulging out towards +z"""
    r = np.random.default_rng(seed)
    X, Y = np.meshgrid(np.linspace(-.5, .5, nx + 1), np.linspace(0, -1, ny + 1))
    Z = bulge * (1 - (2 * X) ** 4) * (1 - (2 * (Y + .5)) ** 4) * (.75 + .5 * r.random(X.shape))
    Y = Y.copy()
    Y[-1, 1:-1] += r.uniform(-.035, .02, nx - 1)
    m = sheet(np.stack([X, Y, Z], 2), flip=True)
    m.uv = np.stack([X + .5, Y + 1], 2).reshape(-1, 2)
    if not skirt:
        return m
    P = np.vstack([np.stack([X[0], Y[0], Z[0]], 1), np.stack([X[1:, -1], Y[1:, -1], Z[1:, -1]], 1), np.stack([X[-1, -2::-1], Y[-1, -2::-1], Z[-1, -2::-1]], 1),
                   np.stack([X[-2::-1, 0], Y[-2::-1, 0], Z[-2::-1, 0]], 1)])
    B = P * [1.0, 1.0, 0] + [0, 0, -.05]
    sk = sheet(np.array([P, B])).outward((0, -.5, -.02))
    sk.uv = np.clip(np.stack([np.r_[P[:, 0], B[:, 0]] + .5, np.r_[P[:, 1], B[:, 1]] + 1], 1), .01, .99)
    return _join([m, sk])


def _comb(n, seed=0, lo=.20, hi=.42):
    """a fringe of hair hanging from y = 0, 1 wide"""
    r = np.random.default_rng(seed)
    V, I = [], []
    for k in range(n):
        x = -.5 + (k + .5) / n + r.uniform(-.2, .2) / n
        w, L = r.uniform(.45, .8) / n, r.uniform(lo, hi) * (1.0 if k % 3 else .55)
        o = len(V)
        V += [[x - w, .03, 0], [x + w, .03, 0], [x + r.uniform(-.5, .5) / n, -L, r.uniform(.0, .05)]]
        I.append([o, o + 2, o + 1])
    return Mesh(V, I, np.tile([[0, .25, .97]], (len(V), 1)))


PIL_F = [_pillow(5, 4, True, .075, s) for s in (1, 2, 3)]         # fine hides for the storeys people stand next to: 76 triangles
PIL_C = [_pillow(3, 2, False, .07, s) for s in (4, 5)]            # coarse ones for the heights: 12 triangles
COMB_F = [_comb(26, s, .12, .34) for s in (1, 2)]
COMB_C = [_comb(8, s, .20, .40) for s in (3, 4)]


def _cut(lo, hi, blocked):
    """what is left of lo..hi after the blocked stretches are taken out"""
    out, a = [], lo
    for b0, b1 in sorted(blocked):
        if b1 <= a or b0 >= hi:
            continue
        if b0 - a > .35:
            out.append((a, b0))
        a = max(a, b1)
    if hi - a > .35:
        out.append((a, hi))
    return out


def _skin(S, name, F, front, seed):
    """hides, their backing boards, straps, nails, lacing and hair on one wall"""
    r = np.random.default_rng(seed)
    quads, straps, studs_p, lace = [], [], [], []
    pan = {}                                                      # (material, fine, variant) -> list of (at, rot, scale, colour)
    fr = {}
    for k in range(9):
        fine = k < 2
        ya, yb = FL[k] + BELT / 2, FL[k + 1] - BELT / 2
        sill, head, ports, pf = _ports(front, k)
        cuts = [ya, sill - FR, head + FR, yb]
        rows = []
        for a, b in zip(cuts, cuts[1:]):
            n = max(1, int(round((b - a) / 1.2)))
            rows += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
        for va, vb in rows:
            ym = (va + vb) / 2
            h = hw(ym) - .26
            blocked = [(f * hw(ym) - .17, f * hw(ym) + .17) for f in pf]
            if va >= sill - FR - .01 and vb <= head + FR + .01:
                blocked += [(u - w / 2 - FR, u + w / 2 + FR) for u, w in ports]
            for ua, ub in _cut(-h, h, blocked):
                quads.append((ua - .1, ub + .1, va - .05, vb + .05))
                straps.append((ua, ub, vb - .05))
                n = max(1, int(round((ub - ua) / 1.4)))
                w = (ub - ua) / n
                for i in range(n):
                    uc = ua + w * (i + .5)
                    hk = int(r.choice(len(HIDES), p=HIDE_W))
                    col = r.uniform(.86, 1.13) * np.array([1 + r.uniform(-.05, .07), 1.0, 1 - r.uniform(-.04, .08)])
                    out = .05 + .022 * ((i + len(straps)) % 2) + r.uniform(0, .005)
                    rot = (-TILT - r.uniform(.8, 2.6), F.yaw, r.uniform(-1.4, 1.4))
                    pan.setdefault((HIDES[hk][0], fine, int(r.integers(0, 3 if fine else 2))), []).append((F.p(uc, vb + .02, out), rot, (w * 1.05, (vb - va) * 1.09, 1.0), col))
                    fr.setdefault((HAIR[hk], fine, int(r.integers(0, 2))), []).append((F.p(uc, va - .11, out + .06), (-TILT - r.uniform(3, 9), F.yaw, r.uniform(-2, 2)), (w * 1.02, r.uniform(.8, 1.25), 1.0)))
                    if fine and i:
                        z0, zs = ua + w * i, []
                        for j in range(6):
                            zs.append(F.p(z0 + (.07 if j % 2 else -.07), vb - .16 - (vb - va - .26) * j / 5, .115))
                        lace.append(np.array(zs))
                ns = max(2, int((ub - ua) / .30)) if k < 3 else 0
                for i in range(ns):
                    studs_p.append(F.p(ua + (ub - ua) * (i + .5) / ns, vb - .05, .178))
    V, I = [], []
    for ua, ub, va, vb in quads:                                  # the boards under the hides
        o = len(V)
        V += [F.p(ua, va, -.02), F.p(ub, va, -.02), F.p(ub, vb, -.02), F.p(ua, vb, -.02)]
        I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    m = Mesh(V, I, np.tile(F.nn, (len(V), 1)), np.array([[q[0], q[1]] for ua, ub, va, vb in quads for q in ((ua, va), (ub, va), (ub, vb), (ua, vb))]))
    S.add(m.outward((0, 20, 0)), "tw_backing", node=name)
    S.add(_join([box(ub - ua, .08, .026, 0, base=False).move(tuple(F.p((ua + ub) / 2, v, .165)), F.rot()) for ua, ub, v in straps]), "tw_iron", node=name)
    S.scatter(STUD, "tw_bronze", np.array(studs_p), up=np.tile(F.nn, (len(studs_p), 1)), scale=.024, node=name, shadow=False)
    for (mat, fine, var), q in pan.items():
        S.scatter((PIL_F if fine else PIL_C)[var], mat, np.array([a[0] for a in q]), rot=np.array([a[1] for a in q]), scale=np.array([a[2] for a in q]), color=np.array([a[3] for a in q]), node=name)
    for (mat, fine, var), q in fr.items():
        S.scatter((COMB_F if fine else COMB_C)[var], mat, np.array([a[0] for a in q]), rot=np.array([a[1] for a in q]), scale=np.array([a[2] for a in q]), node=name, shadow=False)
    if lace:
        S.line(lace, .016, node=name, mat="tw_rope")


# ---------------------------------------------------------------- timber frame
def _frame(S, name):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    posts, straps, ends = [], [], []
    for k in range(9):                                            # corner posts, a little thinner on every storey
        w = .64 - .022 * k
        y0, y1 = FL[k] - (.2 if k == 0 else 0), FL[k + 1] + (.25 if k == 8 else 0)
        for sx in (-1, 1):
            for sz in (-1, 1):
                posts.append(beam((sx * (hw(y0) - .08), y0, sz * (hw(y0) - .08)), (sx * (hw(y1) - .08), y1, sz * (hw(y1) - .08)), w, w, .04))
    A(_join(posts), "tw_wood", ink=.05, **INK)
    lash, bolts = [], []
    for sx in (-1, 1):                                            # rope lashings and big bolt heads on the corner posts where people stand
        for sz in (-1, 1):
            for y in (3.6, 5.6, 9.4, 11.0):
                c = np.array([sx * (hw(y) - .08), y, sz * (hw(y) - .08)])
                for dy in (0, .07, .14):
                    lash.append(tube(c + [0, dy, 0] + np.array([(.35, 0, .35), (-.35, 0, .35), (-.35, 0, -.35), (.35, 0, -.35), (.35, 0, .35)]) * (1 - .0006 * y), .03, 5, caps=False))
            for y in (4.4, 6.6, 10.2):
                c = np.array([sx * (hw(y) - .08), y, sz * (hw(y) - .08)])
                bolts += [(c + [sx * .325, 0, 0], (sx, 0, 0)), (c + [0, 0, sz * .325], (0, 0, sz))]
    A(_join(lash), "tw_rope")
    A(_join([_inst(DOME7, [q[0]], q[1], .07) for q in bolts]), "tw_iron")
    belts, irons, studs = [], [], {}
    for k in range(10):                                           # a belt of squared beams at every floor; their ends cross at the corners
        y = FL[k]
        for i, F in enumerate((FRONT, SIDE_R, SIDE_L, BACK)):
            dy = .10 if i in (1, 2) else -.10
            L = 2 * hw(y) + (1.1 if i in (0, 3) else .9)
            belts.append(box(L, BELT, .34, .035, base=False).move(tuple(F.p(0, y + dy, .03)), F.rot()))
            for e in (-1, 1):
                ends.append(box(.02, BELT - .10, .24, 0, base=False).move(tuple(F.p(e * (L / 2 + .004), y + dy, .03)), F.rot()))
            if i < 3:
                irons.append(box(2 * hw(y) - .5, .11, .024, 0, base=False).move(tuple(F.p(0, y + dy, .212)), F.rot()))
                n = int(2 * hw(y) / .55)
                studs.setdefault(i, []).extend(F.p((j + .5) / n * (2 * hw(y) - .7) - hw(y) + .35, y + dy, .224) for j in range(n))
                for e in (-1, 1):                                 # iron corner straps
                    straps.append(box(.62, .30, .03, 0, base=False).move(tuple(F.p(e * (hw(y) - .22), y + dy, .236)), F.rot()))
    A(_join(belts), "tw_woodx", ink=.05, **INK)
    A(_join(ends), "tw_endgrain")
    A(_join(irons + straps), "tw_iron")
    for i, F in enumerate((FRONT, SIDE_R, SIDE_L)):
        q = np.array(studs[i])
        lo = q[:, 1] < FL[2] + 1
        S.scatter(DOME, "tw_bronze", q[lo], up=np.tile(F.nn, (int(lo.sum()), 1)), scale=.045, node=name, shadow=False)
        S.scatter(STUD, "tw_bronze", q[~lo], up=np.tile(F.nn, (int((~lo).sum()), 1)), scale=.042, node=name, shadow=False)
    mid = []
    for front, F in ((True, FRONT), (False, SIDE_R), (False, SIDE_L)):        # the posts that stand in the walls between the ports
        for k in range(9):
            ya, yb = FL[k] + BELT / 2 - .1, FL[k + 1] - BELT / 2 + .1
            for f in _ports(front, k)[3]:
                mid.append(beam(F.p(f * hw(ya), ya, -.02), F.p(f * hw(yb), yb, -.02), .30, .34, .03, hint=F.r))
    A(_join(mid), "tw_wood", ink=.035, **INK)


# ---------------------------------------------------------------- ports, shutters, engines
def _thrower(s=1.0):
    """a stone thrower looking out of a port; zero = the middle of the sill, z = outwards. The arms are returned apart: [(mesh, material)], [(mesh, material)]"""
    o, arms = [], []
    o.append((beam((0, .30, -1.55), (0, .98, .80), .22, .17, .02, hint=(1, 0, 0)), "tw_dkwood"))
    o.append((box(.26, .21, .20, .02, base=False).move((0, .965, .76), (-17, 0, 0)), "tw_bronze"))
    for sx in (-1, 1):
        o.append((box(.28, 1.0, .32, .03).move((sx * .56, .22, -.12)), "tw_wood"))
        o.append((cyl(.105, 1.0, seg=8).move((sx * .56, .22, .06)), "tw_rope_d"))
        for y in (.20, 1.20):
            o.append((cyl(.15, .07, seg=8).move((sx * .56, y, .06)), "tw_bronze"))
        arms.append((beam((sx * .56, .74, .06), (sx * 1.04, .80, -.34), .09, .09, .015), "tw_pale"))
    o.append((box(1.5, .14, .22, .02).move((0, .10, -.12)), "tw_wood"))
    o.append((box(1.5, .12, .22, .02).move((0, 1.20, -.12)), "tw_wood"))
    o.append((rope([(1.04, .80, -.34), (0, .52, -1.20), (-1.04, .80, -.34)], .022, 5), "tw_rope"))
    o.append((sphere(.14, 8, 5).move((0, .70, -1.12)), "tw_stone"))
    sc = lambda q: [(m.move(scale=s), mat) for m, mat in q]
    return sc(o), sc(arms)


def _bolter(s=1.0):
    """a bolt thrower: a slim stock with its bolt, two spring frames, a bow of two short arms"""
    o = [(beam((0, .30, -1.2), (0, .72, .70), .13, .11, .015), "tw_dkwood")]
    o.append((pole((0, .52, -.5), (0, .86, 1.0), .022, 5), "tw_pale"))
    o.append((lathe([(.02, -.02), (.045, 0), (.001, .16)], 5).move((0, .86, 1.0), (-76, 0, 0)), "tw_bronze"))
    for sx in (-1, 1):
        o.append((box(.18, .62, .22, .02).move((sx * .34, .28, -.05)), "tw_wood"))
        o.append((cyl(.10, .05, seg=7).move((sx * .34, .90, -.05)), "tw_bronze"))
        o.append((beam((sx * .34, .60, .0), (sx * .74, .64, -.26), .06, .06, .01), "tw_pale"))
    o.append((rope([(.74, .64, -.26), (0, .50, -.8), (-.74, .64, -.26)], .016, 4), "tw_rope"))
    return [(m.move(scale=s), mat) for m, mat in o]


def _shutter(w, h, seed, fine=True):
    """a shutter hanging from its hinge (the mesh's zero): thick boards, a stuffed hide outside, iron straps, painted rails"""
    r = np.random.default_rng(seed)
    W, H = w + .36, h + .30
    o = [(box(W, H, .10, .02).move((0, -H, 0)), "tw_dkwood")]
    o.append((box(W + .06, .17, .15, .025).move((0, -.17, 0)), "tw_wine"))
    o.append((box(W + .06, .17, .15, .025).move((0, -H, 0)), "tw_wine"))
    hk = int(r.choice(len(HIDES), p=HIDE_W))
    o.append((PIL_F[seed % 3].move((0, -.19, .05), scale=(W - .16, H - .40, 1.5)), HIDES[hk][0]))
    st = []
    for sx in (-.30, .30):
        o.append((box(.10, H - .1, .03, 0).move((sx * W, -H + .05, .078)), "tw_iron"))
        st += [(sx * W, -H + .05 + (H - .1) * (j + .5) / 4, .094) for j in range(4)]
        o.append((box(.12, H - .5, .06, .015).move((sx * W, -H + .25, -.075)), "tw_wood"))
        o.append((cyl(.06, .24, seg=7).move((sx * W - .12, -.03, .06), (0, 0, -90)), "tw_iron"))             # hinge barrel
    o.append((_inst(DOME if fine else STUD, st, (0, 0, 1), .034), "tw_bronze"))
    if fine:
        o.append((tube(_ring((0, -H + .02, .11), .09, 8, "x"), .016, 4, caps=False), "tw_bronze"))
    return o


def _niche(w, h, d=2.9):
    m = box(w + .04, h + .04, d, 0).move((0, -.02, -d / 2 - .03))
    return _flip(m)


def _port_frame(w, h, big=True):
    """the timber frame round a port; zero = the middle of the sill on the wall"""
    t, o = FR, []
    o.append(box(w + 2 * t + .36, t, .40, .03).move((0, -t, .02)))                                          # sill, with ears
    o.append(box(w + 2 * t + .16, t, .40, .03).move((0, h, .02)))
    for sx in (-1, 1):
        o.append(box(t, h + .02, .36, .03).move((sx * (w / 2 + t / 2), -.01, .02)))
    return _join(o)


def _ports_build(S, name, kp):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    r = np.random.default_rng(77)
    n_sh = 0
    SHUTTERS.clear()
    rest = [62, 8, 70, 55, 66, 12, 70, 58, 5, 64, 60, 68, 9, 72, 55, 10, 64, 7, 60, 66]
    for front, F in ((True, FRONT), (False, SIDE_R), (False, SIDE_L)):
        for k in range(9):
            sill, head, ports, pf = _ports(front, k)
            h = head - sill
            for j, (u, w) in enumerate(ports):
                at, rot = tuple(F.p(u, sill, 0)), F.rot()
                A(_port_frame(w, h), "tw_wood", at, rot, ink=.035 if k < 4 else .0, **INK)
                A(_niche(w, h), "tw_dark", at, rot, shadow=False)
                A(box(w, .05, 2.8, 0).move((0, -.02, -1.45)), "tw_planks", at, rot)
                door = front and k == 1 and j == 1
                if door:
                    kp["door"] = tuple(float(q) for q in F.p(u, sill, .3))
                    continue
                if front:
                    sh = f"{name}_sh{n_sh}"
                    op = rest[n_sh % len(rest)]
                    back = (0, 0, 0) if op > 30 else (0, 0, -1.15)          # behind a shut shutter the engine stands drawn back into the room
                    if k < 4:
                        body, arms = _thrower((1.0, .9, .82, .78)[k])
                        for m, mat in body + arms:
                            A(m.move(back), mat, at, rot)
                    else:
                        for m, mat in _bolter(.95):
                            A(m.move(back), mat, at, rot)
                    SHUTTERS.append(op)
                    S.node(sh, tuple(F.p(u, head + FR + .02, .26)), F.rot(open=op), parent=name)
                    for m, mat in _shutter(w, h, 100 + n_sh, k < 4):
                        S.add(m, mat, node=sh, **(dict(ink=.03, **INK) if mat in ("tw_dkwood", "tw_wine") and k < 3 else {}))
                    if op > 30:                                   # a prop holds the open shutter
                        H = h + .30
                        a = math.radians(op)
                        tip = np.array([0, -H * math.cos(a), H * math.sin(a)]) * .92
                        for sx in (-1, 1):
                            A(pole((sx * (w / 2 - .1), -h + .1, .16), (sx * (w / 2 - .1), tip[1] + .02, tip[2] + .2), .035, 5), "tw_pale", tuple(F.p(u, head + FR + .02, .1)), rot)
                    n_sh += 1
                else:
                    op = float(r.choice([3, 3, 4, 38, 50]))
                    if op > 20:
                        for m, mat in _bolter(.8):
                            A(m, mat, at, rot)
                    for m, mat in _shutter(w, h, 300 + k * 7 + j + int(F.yaw), False):
                        A(m, mat, tuple(F.p(u, head + FR + .02, .26)), F.rot(open=op))
    kp["shutters"] = n_sh


def _bridge(S, name, kp):
    """the fighting bridge: a narrow gangway of planks with rope rails and iron claws, hinged at the door sill"""
    b = name + "_bridge"
    at = tuple(float(q) for q in FRONT.p(0, BRIDGE_Y - .02, .34))
    S.node(b, at, (0, 0, 76), parent=name)
    L, W = BRIDGE_L, 1.5
    add = lambda m, mat, **k: S.add(m, mat, node=b, **k)
    add(_join([box(L, .09, .235, .012).move((L / 2, 0, z)) for z in np.linspace(-W / 2 + .12, W / 2 - .12, 6)]), "tw_woodx", ink=.03, **INK)
    add(_join([box(.12, .07, W + .1, .012).move((x, -.07, 0)) for x in np.linspace(.3, L - .3, 6)]), "tw_dkwood")
    add(_join([box(.07, .03, W - .1, 0).move((x, .09, 0)) for x in np.arange(.5, L - .2, .42)]), "tw_pale")              # treads
    for sz in (-1, 1):
        add(_join([pole((x, .05, sz * (W / 2 - .04)), (x, .95, sz * (W / 2 - .04)), .035, 6) for x in (.35, L / 2, L - .35)]), "tw_pale")
        add(rope(np.vstack([sag((.35, .93, sz * (W / 2 - .04)), (L / 2, .93, sz * (W / 2 - .04)), .10, 8), sag((L / 2, .93, sz * (W / 2 - .04)), (L - .35, .93, sz * (W / 2 - .04)), .10, 8)[1:]]), .022, 5), "tw_rope")
        add(_join([beam((L - .05, .0, sz * .45), (L + .32, -.02, sz * .45), .07, .05, .01, hint=(0, 0, 1)), beam((L + .30, .03, sz * .45), (L + .40, -.26, sz * .45), .07, .05, .01, hint=(0, 0, 1))]), "tw_iron")
        add(box(.5, .012, .10, 0).move((L - .3, .092, sz * .45)), "tw_iron")
    add(pole((0, -.02, -W / 2 - .12), (0, -.02, W / 2 + .12), .06, 8), "tw_iron")                                         # the hinge bar
    rn = b + "_rope"
    S.node(rn, (0, 0, 0), (0, 0, 0), parent=name)
    a = math.radians(76)
    tip = np.array(at) + np.array([math.cos(a), math.sin(a), 0]) * (L - .4)
    for sz in (-1, 1):
        top = FRONT.p(sz * 1.45, FL[3] - .12, .30)
        S.add(rope(sag(tip + [0, 0, sz * (W / 2 - .05)], top, .12, 10), .028, 5), "tw_rope", node=rn)
        S.add(box(.2, .3, .2, .03, base=False).move(tuple(top + [.06, 0, 0])), "tw_dkwood", node=rn)
    kp["bridge_hinge"] = at
    kp["bridge_tip_down"] = (at[0] + L, at[1], 0.0)


# ---------------------------------------------------------------- wheels
def _clod(seed, seg=8, rings=4):
    """a lump of earth about 1 across, no two alike"""
    r = np.random.default_rng(seed)
    m = sphere(1, seg, rings)
    k = np.round(m.v, 3)
    _, inv = np.unique(k, axis=0, return_inverse=True)
    j = r.uniform(.86, 1.12, inv.max() + 1)[inv.ravel()]
    return Mesh(m.v * j[:, None] * [1, 1, r.uniform(.8, 1.2)], m.i)


def _wheel_parts():
    """one wheel in its own space: the axle is z, +z is the outer face. List of (mesh, material, outlined)"""
    out = []
    Rw, D = R_W - .07, T_W - .08
    cuts = [-Rw, -1.04, -.35, .35, 1.04, Rw]
    for j, (a, b) in enumerate(zip(cuts, cuts[1:])):              # five thick planks, doweled edge to edge, no two from the same tree
        ys = np.linspace(a + .007, b - .007, 9)
        xr = np.sqrt(np.maximum(Rw ** 2 - ys ** 2, 4e-3))
        out.append((extrude([(x, y) for x, y in zip(xr, ys)] + [(-x, y) for x, y in zip(xr[::-1], ys[::-1])], D), ("tw_wh0", "tw_wh1", "tw_wh2", "tw_wh0", "tw_wh1")[j], .016))
    prof = [(1.69, -.385), (1.775, -.405), (1.80, -.38), (1.80, .38), (1.775, .405), (1.69, .385)]
    m = lathe(prof, 56)
    p = np.array(prof)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    m.uv = np.stack([m.uv[:, 0] / (p[:, 0].max() * 2 * np.pi), m.uv[:, 1] / L[-1]], 1)
    out.append((Zx(m), "tw_tyre", .016))
    cl, st = [], []
    for k in range(8):                                            # iron clamps that hold the tyre: over the tread and down both faces
        q = _join([box(.17, .04, .86, 0).move((0, 1.795, 0)), box(.15, .40, .05, .008).move((0, 1.42, .385)), box(.15, .40, .05, 0).move((0, 1.42, -.385))])
        cl.append(q.move(rot=(0, 0, k * 45 + 11)))
        a = math.radians(k * 45 + 11 + 90)
        st += [(math.cos(a) * rr, math.sin(a) * rr, .412) for rr in (1.50, 1.70)]
    out.append((_join(cl), "tw_iron", 0))
    a = np.radians(np.arange(16) * 22.5 + 3)
    out.append((_inst(DOME7, np.stack([1.745 * np.cos(a), 1.745 * np.sin(a), np.full(16, .402)], 1), (0, 0, 1), .026), "tw_iron", 0))
    out.append((_inst(DOME7, st, (0, 0, 1), .030), "tw_bronze", 0))
    bt, bl = [], []
    for sx in (-.62, .62):                                        # two battens across the planks
        h = 2 * math.sqrt(Rw ** 2 - sx ** 2) - .16
        bt.append(box(.26, h, .085, .022, base=False).move((sx, 0, D / 2 + .04)))
        bl += [(sx, y, D / 2 + .084) for y in (-1.25, -.70, -.12, .12, .70, 1.25)]
    out.append((_join(bt), "tw_dkwood", .014))
    out.append((_inst(DOME8, bl, (0, 0, 1), .045), "tw_iron", 0))
    out.append((box(.52, .34, .03, .008, base=False).move((-1.02, .72, D / 2 + .012), (0, 0, 14)), "tw_iron", 0))          # a patch plate on one plank
    out.append((_inst(DOME, [(-1.02 + dx, .72 + dy + dx * .25, D / 2 + .03) for dx in (-.2, .2) for dy in (-.11, .11)], (0, 0, 1), .03), "tw_bronze", 0))
    hub = [(.20, .30), (.58, .30), (.58, .405), (.52, .44), (.48, .60), (.43, .70), (.34, .745), (.19, .745)]
    out.append((Zx(lathe(hub, 20)), "tw_dkwoodx", .014))
    for z0, r0 in ((.43, .525), (.63, .468)):
        out.append((Zx(lathe([(r0 - .02, z0), (r0 + .028, z0), (r0 + .028, z0 + .075), (r0 - .03, z0 + .075)], 20)), "tw_iron", 0))
    out.append((Zx(lathe([(.17, 0), (.17, .22), (.15, .26), (.001, .27)], 14)).move((0, 0, .74)), "tw_dkwoodx", .010))    # the axle end
    out.append((Zx(lathe([(.075, 0), (.06, .03), (.001, .04)], 8)).move((0, 0, 1.005)), "tw_bronze", 0))
    out.append((Zx(lathe([(.17, 0), (.205, 0), (.205, .05), (.17, .05)], 14)).move((0, 0, .95)), "tw_iron", 0))
    out.append((box(.075, .58, .05, .01, base=False).move((0, 0, .885), (0, 0, 24)), "tw_iron", 0))                        # the linchpin
    g = [sphere(1, 7, 4).move((math.cos(t) * .21, math.sin(t) * .21, .752), scale=(.07, .05, .03)) for t in (4.2, 4.7, 5.2, 3.6, 1.2)]
    g.append(sphere(1, 7, 4).move((.03, -.33, .70), scale=(.045, .16, .03)))                                             # a run of grease down the hub
    g.append(Zx(lathe([(.172, 0), (.23, 0), (.215, .022), (.172, .03)], 14)).move((0, 0, .745)))
    out.append((_join(g), "tw_grease", 0))
    out.append((Zx(cyl(.50, .14, seg=16)).move((0, 0, -D / 2 - .14)), "tw_dkwood", 0))                                    # the inner collar, towards the frame
    r = np.random.default_rng(5)
    md, mw = [], []
    for k in range(20):                                           # clods of earth carried round on the tyre
        t = r.uniform(0, 2 * np.pi) if k > 9 else r.uniform(3.6, 5.6)
        zz = r.choice([-1, 1]) * r.uniform(.10, .40)
        s = r.uniform(.04, .09)
        q = _clod(k).move(scale=(s * r.uniform(1.2, 2.0), s * .62, s * r.uniform(1.0, 1.6)))
        q = (q.move((0, 1.80, zz)) if abs(zz) < .36 else q.move(rot=(90 * np.sign(zz), 0, 0)).move((0, r.uniform(1.70, 1.78), math.copysign(.405, zz)))).move(rot=(0, 0, math.degrees(t)))
        (mw if k % 4 == 0 else md).append(q)
    for k in range(14):                                           # and lumps of it dried on the planks near the rim: low domes, thick enough to catch the light
        t, rr, s = r.uniform(0, 2 * np.pi), r.uniform(1.0, 1.64) ** .5 * 1.28, r.uniform(.045, .085)
        n = 11
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rad = s * r.uniform(.85, 1.15, n) * (1 + .22 * np.sin(a * 2 + r.uniform(0, 6)))
        ring = lambda f, h: np.stack([np.cos(a) * rad * f * 1.4, np.sin(a) * rad * f, np.full(n, h)], 1)
        V = np.vstack([[[0, 0, s * .42]], ring(.6, s * .34), ring(1.0, 0.0)])
        I = [[0, 1 + j, 1 + (j + 1) % n] for j in range(n)]
        for j in range(n):
            j2 = (j + 1) % n
            I += [[1 + j, 1 + n + j, 1 + n + j2], [1 + j, 1 + n + j2, 1 + j2]]
        (mw if k % 3 == 0 else md).append(Mesh(V, I).move((rr, 0, D / 2 + .001)).move(rot=(0, 0, math.degrees(t))))
    out.append((_join(md), "tw_mud", 0))
    out.append((_join(mw), "tw_mud_d", 0))
    return out


def _wheels(S, name, kp):
    wp = _wheel_parts()
    for i in range(8):
        sd = -1 if i < 4 else 1
        w = f"{name}_w{i}"
        S.node(w, (WX[i % 4], R_W, sd * WZ), (0, 0, PH[i]), parent=name)
        turn = (lambda m: m) if sd > 0 else (lambda m: m.move(rot=(0, 180, 0)))
        for m, mat, ink in wp:
            S.add(turn(m), mat, node=w, **(dict(ink=ink, **INK) if ink else {}))
        kp[f"hub{i}"] = (WX[i % 4], R_W, sd * (WZ + .98))


# ---------------------------------------------------------------- the frame under the first deck
def _chassis(S, name, kp):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    ax, blocks, iron = [], [], []
    for x in WX:                                                  # four axle trees right across, round where the wheels sit
        ax.append(beam((x, R_W, -8.05), (x, R_W, 8.05), .58, .56, .05))
        for sz in (-1, 1):
            blocks.append(beam((x - .52, R_W + .26, sz * 7.62), (x + .52, R_W + .26, sz * 7.62), .62, .30, .03, hint=(0, 0, 1)))
            iron.append(box(.10, .64, .66, 0, base=False).move((x - .2, R_W, sz * 7.9)))
            iron.append(box(.10, .64, .66, 0, base=False).move((x + .2, R_W, sz * 7.9)))
    A(_join(ax), "tw_dkwood", ink=.03, **INK)
    A(_join([pole((x, R_W, sz * 8.0), (x, R_W, sz * (WZ - T_W / 2 + .02)), .20, 12) for x in WX for sz in (-1, 1)]), "tw_palex")
    A(_join(blocks), "tw_wood")
    A(_join(iron), "tw_iron")
    sills = [beam((-9.0, 2.16, z), (9.0, 2.16, z), .52, .56, .05, hint=(0, 0, 1)) for z in (-7.62, -3.8, 0, 3.8, 7.62)]
    A(_join(sills), "tw_wood", ink=.04, **INK)
    A(_join([box(.02, .46, .42, 0, base=False).move((sx * 9.012, 2.16, z)) for z in (-7.62, -3.8, 0, 3.8, 7.62) for sx in (-1, 1)]), "tw_endgrain")
    A(_join([beam((x, 2.50, -7.85), (x, 2.50, 7.85), .26, .16, .02) for x in np.linspace(-8.7, 8.7, 13)]), "tw_dkwood")       # joists
    A(box(18.0, .12, 15.9, .02).move((0, DECK - .12, 0)), "tw_planks")                                                     # the first deck
    kn = []
    for x in WX:                                                  # knees from the sills down to the axles
        for z in (-7.62, -3.8, 3.8, 7.62):
            for sx in (-1, 1):
                kn.append(beam((x + sx * 1.25, 2.0, z), (x + sx * .15, 1.55, z), .2, .2, .02, hint=(0, 0, 1)))
    A(_join(kn), "tw_wood")
    # the front beam, shod with iron, and the apron of hides that hangs from it
    A(beam((9.05, 2.32, -8.1), (9.05, 2.32, 8.1), .46, .62, .05), "tw_dkwood", ink=.045, **INK)
    A(_join([box(.03, .66, .16, 0, base=False).move((9.29, 2.32, z)) for z in np.linspace(-7.6, 7.6, 9)]), "tw_iron")
    A(_inst(DOME, [(9.305, 2.32 + dy, z) for z in np.linspace(-7.6, 7.6, 9) for dy in (-.2, .2)], (1, 0, 0), .04), "tw_bronze")
    r = np.random.default_rng(31)
    n = 11
    w = 15.6 / n
    for i in range(n):
        z = -7.8 + w * (i + .5)
        hk = int(r.choice(len(HIDES), p=HIDE_W))
        col = r.uniform(.8, 1.15) * np.ones(3)
        S.scatter(PIL_F[i % 3], HIDES[hk][0], [(9.30, 2.06, z)], rot=[(-r.uniform(1, 5), 90, r.uniform(-2, 2))], scale=[(w * 1.06, r.uniform(1.1, 1.3), 1.4)], color=[col], node=name)
        S.scatter(COMB_F[i % 2], HAIR[hk], [(9.36, .98 - r.uniform(0, .12), z)], rot=[(-6, 90, 0)], scale=[(w, .9, 1)], node=name, shadow=False)
    A(box(.06, 1.25, 15.7, 0).move((9.24, .86, 0)), "tw_dark")                                                             # nothing shows through the apron
    # things that hang under the deck: wedges on ropes, a grease pot with its brush, coils
    for i, (x, sz) in enumerate(((8.55, -1), (8.55, 1), (4.8, -1), (0.0, -1), (-4.8, 1), (0, 1))):
        z = sz * 7.98
        A(rope(sag((x - .25, 2.0, z), (x + .25, 2.0, z), .62 + .1 * (i % 2), 10), .022, 5), "tw_rope")
        wd = extrude([(-.34, 0), (.34, 0), (.34, .10), (-.34, .34)], .30)
        A(wd, "tw_pale", (x, 1.22 - .1 * (i % 2), z + sz * .05), (0, 0 if sz > 0 else 180, 78 + 9 * i), ink=.012, **INK)
    for sz in (-1, 1):
        x, z = 5.05, sz * 7.99
        A(rope([(x, 2.0, z), (x, 1.52, z)], .014, 4), "tw_rope_d")
        A(lathe([(.001, 0), (.11, 0), (.15, .10), (.14, .22), (.10, .27), (.12, .30), (.10, .30), (.085, .26), (.001, .26)], 10), "tw_clay", (x, 1.22, z), ink=.010, **INK)
        A(sphere(1, 8, 4).move(scale=(.085, .02, .085)), "tw_grease", (x, 1.49, z))
        A(pole((x + .02, 1.40, z), (x + .12, 1.72, z + sz * .04), .012, 4), "tw_pale")
        t = np.linspace(0, 4 * 2 * np.pi, 64)
        A(rope(np.stack([.30 * np.cos(t), .30 * np.sin(t), sz * .022 * t / 6.28], 1), .032, 5), "tw_rope", (-4.9, 1.62, z + sz * .05), ink=.010, **INK)
        A(pole((-4.9, 1.95, z), (-4.9, 1.95, z + sz * .28), .03, 5), "tw_dkwoodx")
    kp["front_beam"] = (9.28, 2.32, 0.0)


# ---------------------------------------------------------------- the open back: floors, stairs, rails, stores
def _stair(p0, p1, w=.85, axis="z"):
    """a flight of steps from p0 up to p1 running along z; w wide along x"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(3, int(round((p1[1] - p0[1]) / .27)))
    tr = [box(w, .05, abs(p1[2] - p0[2]) / n + .06, 0).move(tuple(p0 + (p1 - p0) * (i + .5) / n + [0, (p1[1] - p0[1]) / n / 2 - .05, 0])) for i in range(n)]
    st = [beam(p0 + [sx * w / 2, -.08, 0], p1 + [sx * w / 2, -.08, 0], .07, .26, .012, hint=(1, 0, 0)) for sx in (-1, 1)]
    rl = [beam(p0 + [-w / 2, .85, 0], p1 + [-w / 2, .85, 0], .06, .06, .01)]
    return _join(tr), _join(st + rl)


def _rail(p, q, h=1.0, step=1.3):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(1, int(round(np.linalg.norm(q - p) / step)))
    o = [beam(p + (q - p) * i / n, p + (q - p) * i / n + [0, h, 0], .09, .09, .012) for i in range(n + 1)]
    o += [beam(p + [0, hh, 0], q + [0, hh, 0], .07, .09, .012) for hh in (h * .52, h - .04)]
    return _join(o)


def _ladder(p, q, w=.5, hint=(1, 0, 0), step=.30):
    """a ladder from p up to q: every rung is a foot apart, so it tells the size of everything round it"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    R = _R(q - p, hint)
    L = float(np.linalg.norm(q - p))
    o = [beam(p + R[:, 0] * sx * w / 2, q + R[:, 0] * sx * w / 2, .065, .055, .01, hint=hint) for sx in (-1, 1)]
    n = int(L / step)
    o += [pole(p + R[:, 1] * (i + .7) * step - R[:, 0] * (w / 2 + .03), p + R[:, 1] * (i + .7) * step + R[:, 0] * (w / 2 + .03), .02, 5) for i in range(n)]
    return _join(o)


def _jar(h=.8, seg=10):
    q = np.array([(.001, 0), (.10, 0), (.13, .04), (.30, .42), (.32, .62), (.20, .82), (.13, .88), (.17, .97), (.17, 1.0), (.12, 1.0), (.10, .90), (.001, .86)])
    return lathe(q * [h, h], seg)


def _basket(seg=10):
    return lathe([(.001, 0), (.22, 0), (.30, .34), (.32, .36), (.28, .36), (.27, .30), (.001, .28)], seg)


def _back(S, name, kp):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    r = np.random.default_rng(12)
    posts, braces, rails, treads, strs, joists = [], [], [], [], [], []
    for k in range(9):
        ya, yb = FL[k], FL[k + 1]
        h0, h1 = hw(ya), hw(yb)
        for f in (-.34, .34):
            posts.append(beam(BACK.p(f * h0, ya, -.1), BACK.p(f * h1, yb, -.1), .34, .34, .03, hint=BACK.r))
        for sd in (-1, 1):                                        # crossed braces in the outer bays
            a0, a1, b0, b1 = sd * (.34 * h0 + .25), sd * (h0 - .45), sd * (.34 * h1 + .25), sd * (h1 - .45)
            braces.append(beam(BACK.p(a0, ya + .3, -.04), BACK.p(b1, yb - .3, -.04), .17, .12, .02, hint=BACK.r))
            braces.append(beam(BACK.p(a1, ya + .3, .06), BACK.p(b0, yb - .3, .06), .17, .12, .02, hint=BACK.r))
            # the two stairways, one in each outer bay, turning back on themselves from floor to floor
            lo, hi = sd * (.34 * h0 + .55), sd * (h1 - .85)
            if k % 2:
                lo, hi = hi, lo
            x = -h0 + 1.15
            t, s_ = _stair((x, ya + .05, lo), (x, yb + .05, hi))
            treads.append(t)
            strs.append(s_)
        if k:
            rails.append(_rail(BACK.p(-.34 * h0 + .2, ya + .08, -.1), BACK.p(.34 * h0 - .2, ya + .08, -.1)))
            A(box(2 * h0 - .5, .15, 2 * h0 - .5, .02).move((-.05, ya - .13, 0)), "tw_planks")                                # the floor of this storey
            joists += [beam((x, ya - .23, -h0 + .3), (x, ya - .23, h0 - .3), .2, .2, .02) for x in np.linspace(-h0 + 1.0, h0 - 1.0, 5)]
            for j in range(4):                                    # stores at the open edge
                u = r.uniform(-.30, .30) * h0
                at = tuple(BACK.p(u, ya + .02, -r.uniform(.5, 1.3)))
                c = int(r.integers(0, 4))
                if c == 0:
                    A(_jar(r.uniform(.7, .95)), "tw_clay", at)
                elif c == 1:
                    A(_basket(), "tw_rope_d", at)
                    A(_join([sphere(.085, 6, 4).move((r.uniform(-.14, .14), .33 + r.uniform(0, .06), r.uniform(-.14, .14))) for _ in range(7)]), "tw_stone", at)
                elif c == 2:
                    A(_join([pole((r.uniform(-.1, .1), .05 + .05 * q, -.6), (r.uniform(-.1, .1), .05 + .05 * q, .6), .022, 4) for q in range(6)]), "tw_pale", at, (0, r.uniform(0, 180), 0))
                else:
                    A(box(.6, .5, .6, .03), "tw_wood", at, (0, r.uniform(0, 90), 0))
    A(_join(posts), "tw_wood", ink=.04, **INK)
    A(_join(braces), "tw_dkwood")
    A(_join(rails), "tw_pale")
    A(_join(treads), "tw_planks")
    A(_join(strs), "tw_dkwood")
    A(_join(joists), "tw_dkwood")
    inner = []
    for F in (FRONT, SIDE_R, SIDE_L):                             # the inside of the three walls
        V = [F.p(-HW0, FL[0], -.30), F.p(HW0, FL[0], -.30), F.p(HW1, FL[9], -.30), F.p(-HW1, FL[9], -.30)]
        inner.append(Mesh(V, [[0, 2, 1], [0, 3, 2]], np.tile(-F.nn, (4, 1)), np.array([[-HW0, FL[0]], [HW0, FL[0]], [HW1, FL[9]], [-HW1, FL[9]]])))
    A(_join(inner), "tw_inner")
    # the walk behind the first deck, its rail and two ladders down to the ground
    A(_rail((-8.9, DECK, -7.4), (-8.9, DECK, -1.6)), "tw_pale")
    A(_rail((-8.9, DECK, 1.6), (-8.9, DECK, 7.4)), "tw_pale")
    for sz in (-1, 1):
        A(_ladder((-9.75, 0.02, sz * .95), (-9.02, DECK + 1.0, sz * .95), .52, hint=(0, 0, 1)), "tw_pale", ink=.014, **INK)
    for z, kind in ((-6.6, 0), (-5.9, 0), (-4.6, 1), (5.0, 2), (6.4, 0), (3.6, 3)):
        at = (-8.35, DECK, z)
        if kind == 0:
            A(_jar(r.uniform(.8, 1.0), 12), "tw_clay", at, ink=.012, **INK)
        elif kind == 1:
            t = np.linspace(0, 5 * 2 * np.pi, 80)
            A(rope(np.stack([np.cos(t) * (.36 - .004 * t), .04 + .012 * t, np.sin(t) * (.36 - .004 * t)], 1), .04, 6), "tw_rope", at, ink=.010, **INK)
        elif kind == 2:
            A(box(.75, .55, .6, .03), "tw_wood", at, (0, 12, 0), ink=.014, **INK)
            A(_join([box(.79, .07, .09, .01).move((0, y, sz * .30)) for y in (.08, .40) for sz in (-1, 1)]), "tw_iron", at, (0, 12, 0))
        else:
            A(lathe([(.001, 0), (.33, 0), (.38, .42), (.40, .44), (.35, .44), (.33, .06), (.001, .06)], 14), "tw_dkwood", at, ink=.012, **INK)
            A(_join([lathe([(.335 + .05 * y, 0), (.36 + .05 * y, 0), (.36 + .05 * y, .05), (.335 + .05 * y, .05)], 14).move((0, y, 0)) for y in (.08, .32)]), "tw_iron", at)
    kp["back_ladder"] = (-9.75, 0.0, .95)
    kp["back_deck"] = (-8.4, DECK, 0.0)


def _capstan(S, name, kp):
    c = name + "_cap"
    S.node(c, CAP_AT, (0, 0, 0), parent=name)
    add = lambda m, mat, **k: S.add(m, mat, node=c, **k)
    add(lathe([(.50, 0), (.52, .10), (.40, .16), (.34, .75), (.40, 1.25), (.50, 1.30), (.52, 1.62), (.44, 1.70), (.001, 1.72)], 16), "tw_dkwood", ink=.02, **INK)
    for y in (.12, 1.28, 1.60):
        add(lathe([(.50, 0), (.545, 0), (.545, .07), (.50, .07)], 16).move((0, y, 0)), "tw_iron")
    add(_join([pole((math.cos(a) * .4, 1.46, math.sin(a) * .4), (math.cos(a) * 2.5, 1.40, math.sin(a) * 2.5), .055, 7) for a in np.radians(np.arange(8) * 45)]), "tw_palex", ink=.012, **INK)
    t = np.linspace(0, 5 * 2 * np.pi, 90)
    add(rope(np.stack([np.cos(t) * .40, .30 + .075 * t / 6.28, np.sin(t) * .40], 1), .04, 5), "tw_rope")
    S.add(rope([(CAP_AT[0] + .4, DECK + .66, .1), (CAP_AT[0] + 4.6, DECK + .50, .3), (CAP_AT[0] + 4.9, FL[1] - .4, .3)], .04, 5), "tw_rope", node=name)
    S.add(box(.5, .3, .5, .04, base=False).move((CAP_AT[0] + 4.8, DECK + .45, .3)), "tw_dkwood", node=name)
    kp["capstan"] = CAP_AT


# ---------------------------------------------------------------- push bars
def _bars(S, name, kp):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    SY = BAR_Y - .15
    shafts, iron, lash = [], [], []
    for z in (-5.4, 0, 5.4):                                      # three long shafts run out behind, hung from the sills
        shafts.append(pole((-6.4, SY + .5, z), (-9.3, SY, z), .11, 10))
        shafts.append(pole((-9.3, SY, z), (-16.5, SY, z), .10, 10))
        iron.append(beam((-8.95, 1.9, z), (-8.95, SY - .16, z), .10, .16, .01))
        iron.append(Xx(lathe([(.10, 0), (.125, 0), (.125, .12), (.10, .12)], 10)).move((-16.52, SY, z)))
        for bx in _BARS:
            for dx in (-.05, .05):
                lash.append(tube(_ring((bx + dx, SY + .07, z), .15, 8, "x"), .022, 4, caps=False))
                lash.append(tube(_ring((bx, SY + .07, z + dx), .15, 8, "z"), .022, 4, caps=False))
    A(_join(shafts), "tw_palex", ink=.018, **INK)
    A(_join(iron), "tw_iron")
    A(_join(lash), "tw_rope")
    A(_join([pole((bx, BAR_Y, -7.35), (bx, BAR_Y, 7.35), .058, 8) for bx in _BARS]), "tw_palex", ink=.016, **INK)
    A(_join([sphere(.075, 7, 4).move((bx, BAR_Y, sz * 7.36)) for bx in _BARS for sz in (-1, 1)]), "tw_dkwood")
    ropes = []
    for sz in (-1, 1):                                            # stays from the shaft ends up to the deck, and one drag rope each side
        ropes.append(rope(sag((-16.4, SY + .08, sz * 5.4), (-8.9, DECK + 1.0, sz * 7.4), .55, 14), .03, 5))
        ropes.append(rope(sag((-16.4, SY + .08, sz * 5.4), (-8.9, DECK + 1.0, sz * 1.6), .65, 14), .03, 5))
    A(_join(ropes), "tw_rope")
    kp["bars"] = tuple((bx, BAR_Y, 0.0) for bx in _BARS)


# ---------------------------------------------------------------- what hangs on the sides
def _shield(seg=14, face="tw_wine"):
    """a round shield, its face towards +z: [(mesh, material)]"""
    o = [(Zx(lathe([(.40, .0), (.385, .035), (.30, .075), (.16, .105), (.001, .115)], seg)), face)]
    o.append((Zx(lathe([(.48, 0), (.48, .03), (.455, .050), (.40, .055), (.385, .035)], seg)), "tw_bronze"))
    o.append((Zx(lathe([(.09, .10), (.085, .13), (.05, .165), (.001, .175)], 8)), "tw_bronze"))
    o.append((_join([box(.035, .20, .012, 0).move((0, .11, .098)).move(rot=(0, 0, a)) for a in range(0, 360, 45)]), "tw_bronze"))
    return o


def _bucket():
    return [(lathe([(.001, 0), (.12, 0), (.155, .28), (.165, .30), (.14, .30), (.125, .05), (.001, .05)], 10), "tw_leather"),
            (tube(_ring((0, .30, 0), .155, 10, "x")[:6], .012, 4, caps=False), "tw_rope_d")]


def _dress(S, name, kp):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    r = np.random.default_rng(41)
    for F, sgn in ((SIDE_R, 1), (SIDE_L, -1)):
        # a long ladder lashed to the wall from the first deck to the third floor, a second one higher up
        A(_ladder(F.p(sgn * .80 * hw(FL[0] + .3), FL[0] + .3, .34), F.p(sgn * .80 * hw(FL[2] - .1), FL[2] - .1, .34), .5, hint=F.r), "tw_pale", ink=.02, **INK)
        A(_ladder(F.p(-sgn * .78 * hw(FL[2] + .3), FL[2] + .3, .34), F.p(-sgn * .78 * hw(FL[4] - .1), FL[4] - .1, .34), .5, hint=F.r), "tw_pale")
        # a row of shields under the second belt
        y = FL[1] - .95
        for j, u in enumerate(np.linspace(-.30, .30, 5) * hw(y) * 2 - sgn * .4):
            rz = r.uniform(-8, 8)
            for m, mat in _shield(18, "tw_wine" if j % 2 else "tw_purple"):
                A(m, mat, tuple(F.p(u, y, .14)), F.rot(rz), scale=1.15)
        # fire buckets on pegs, low enough to reach from the ground
        y = FL[0] + 1.25
        for u in np.linspace(-1.6, 1.6, 5) + sgn * -.2:
            A(pole(F.p(u, y + .42, 0), F.p(u, y + .42, .30), .022, 5), "tw_dkwoodx")
            for m, mat in _bucket():
                A(m, mat, tuple(F.p(u, y, .26)), (0, F.yaw + 90, 0), ink=.010 if mat == "tw_leather" else 0, **INK)
        # coils of rope on pegs
        for u in (sgn * -5.4, sgn * -6.3):
            t = np.linspace(0, 4 * 2 * np.pi, 60)
            A(rope(np.stack([np.cos(t) * .30, -.32 + np.sin(t) * .34, .02 * t / 6.28], 1), .034, 5), "tw_rope", tuple(F.p(u, FL[0] + 2.2, .14)), F.rot(), ink=.010, **INK)
            A(pole(F.p(u, FL[0] + 2.22, 0), F.p(u, FL[0] + 2.22, .30), .026, 5), "tw_dkwoodx")
        # water skins hung higher up, against fire
        for k in (4, 5, 6):
            for u in (-.84 * sgn, -.68 * sgn):
                y = FL[k] + 1.3
                A(sphere(1, 9, 6).move(scale=(.20, .34, .15)), "tw_leather", tuple(F.p(u * hw(y), y, .22)), F.rot(r.uniform(-10, 10)))
    # a lantern on an iron arm at each front corner
    for sz in (-1, 1):
        p = FRONT.p(sz * (hw(4.6) - .6), 4.9, .0)
        A(_join([beam(p, p + [.75, .12, 0], .05, .05, .008, hint=(0, 0, 1)), beam(p + [0, -.5, 0], p + [.55, .06, 0], .04, .04, .008, hint=(0, 0, 1))]), "tw_iron")
        q = p + [.72, -.42, 0]
        A(rope([p + [.72, .1, 0], q + [0, .40, 0]], .012, 4), "tw_iron")
        A(cyl(.105, .26, seg=8), "tw_horn", tuple(q), shadow=False)
        A(_join([lathe([(.12, .27), (.15, .27), (.14, .30), (.03, .46), (.001, .50)], 8), lathe([(.001, -.05), (.15, -.04), (.15, 0), (.13, 0)], 8)]), "tw_bronze", tuple(q), ink=.008, **INK)
        A(_join([pole((math.cos(a) * .125, -.02, math.sin(a) * .125), (math.cos(a) * .125, .28, math.sin(a) * .125), .010, 4) for a in np.radians(np.arange(6) * 60)]), "tw_bronze", tuple(q))
        kp["lantern" + ("R" if q[2] < 0 else "L")] = tuple(float(v) for v in q)


# ---------------------------------------------------------------- the top
def _pennant(L, h, tail=.45, n=12):
    """a long flag from its pole (the mesh's zero, flying towards -x): swallow tailed, still at the pole and freer towards its end"""
    s = np.linspace(0, 1, n + 1)
    t = np.linspace(-.5, .5, 5)
    Sx, Tt = np.meshgrid(s, t)
    cutin = np.clip((Sx - (1 - tail)) / tail, 0, 1) * (1 - np.abs(Tt) * 2) * tail * .9
    X = -(Sx - cutin) * L
    Y = Tt * h * (1 - .45 * Sx) - .10 * L * Sx ** 2
    Z = .06 * L * np.sin(Sx * 7.0) * Sx
    m = sheet(np.stack([X, Y, Z], 2))
    m.uv = np.stack([Tt + .5, Sx], 2).reshape(-1, 2)
    return _both(m)


def _top(S, name, kp):
    A = lambda m, mat, *a, **k: S.add(m, mat, *a, node=name, **k)
    y = FL[9]
    h = hw(y)
    A(box(2 * h + .3, .16, 2 * h + .3, .03).move((0, y - .08, 0)), "tw_planks")
    r = np.random.default_rng(9)
    par, caps = [], []
    for i, F in enumerate((FRONT, SIDE_R, SIDE_L, BACK)):         # a breastwork of boards with gaps to shoot through
        for u0, u1 in ((-h, -h * .56), (-h * .36, h * .36), (h * .56, h)) if i < 3 else ((-h, -h * .4), (h * .4, h)):
            par.append(box(u1 - u0, 1.25, .12, .02).move(tuple(F.p((u0 + u1) / 2, y + .08, -.0)), (0, F.yaw, 0)))
            caps.append(box(u1 - u0 + .1, .09, .22, .02).move(tuple(F.p((u0 + u1) / 2, y + 1.33, 0)), (0, F.yaw, 0)))
        if i < 3:
            for j, u in enumerate((-h * .78, -h * .18, h * .18, h * .78)):
                rz = r.uniform(-6, 6)
                for m, mat in _shield(16, "tw_purple" if (i + j) % 2 else "tw_wine"):
                    A(m, mat, tuple(F.p(u, y + .72, .17)), (0, F.yaw, rz), scale=1.1)
    A(_join(par), "tw_dkwood", ink=.035, **INK)
    A(_join(caps), "tw_wood")
    # the mast with its long streamer, and a small pennant at each corner
    A(_join([pole((0, y, 0), (0, y + 7.4, 0), .10, 8), box(.8, .5, .8, .04).move((0, y, 0))]), "tw_palex", ink=.03, **INK)
    A(sphere(.16, 10, 6), "tw_bronze", (0, y + 7.45, 0))
    A(_pennant(7.5, 2.2), "tw_cloth_w", (0, y + 6.2, 0), (0, 82, 0))
    A(_pennant(5.0, 1.2, .3), "tw_cloth_p", (0, y + 4.2, 0), (0, 96, 0))
    for sx in (-1, 1):
        for sz in (-1, 1):
            p = (sx * (h - .15), y + 1.2, sz * (h - .15))
            A(pole(p, (p[0], y + 4.2, p[2]), .045, 6), "tw_palex")
            A(_pennant(3.0, .95, .35, 8), "tw_cloth_p" if sx * sz > 0 else "tw_cloth_w", (p[0], y + 3.7, p[2]), (0, 90 + 7 * sx, 0))
    # what the crew of the top deck keeps to hand: stones in baskets, a heap of them, bolts, water jars, a tub, a coil, spare shields
    for (x, z), kind in (((2.6, 2.4), 0), ((2.9, 1.6), 0), ((-2.4, -2.9), 1), ((-3.0, 2.2), 2), ((-3.2, 2.9), 2), ((1.2, -3.0), 3), ((2.8, -1.6), 4), ((-1.0, 2.9), 5), ((.2, 3.3), 6)):
        at = (x * h / 4.4, y + .08, z * h / 4.4)
        if kind == 0:
            A(_basket(12), "tw_rope_d", at, scale=1.25)
            A(_join([sphere(.10, 6, 4).move((r.uniform(-.2, .2), .43 + r.uniform(0, .08), r.uniform(-.2, .2))) for _ in range(8)]), "tw_stone", at)
        elif kind == 1:
            A(_join([sphere(r.uniform(.10, .15), 7, 4).move((r.uniform(-.45, .45), .1 + .16 * (q % 3), r.uniform(-.45, .45))) for q in range(16)]), "tw_stone", at)
        elif kind == 2:
            A(_jar(r.uniform(.8, 1.0), 12), "tw_clay", at)
        elif kind == 3:
            A(_join([pole((r.uniform(-.12, .12), .04 + .05 * (q % 4), -.7), (r.uniform(-.12, .12), .04 + .05 * (q % 4), .7), .022, 4) for q in range(12)]), "tw_pale", at, (0, 70, 0))
            A(_join([box(.34, .03, .06, 0).move((0, .2, zz)) for zz in (-.4, .4)]), "tw_rope", at, (0, 70, 0))
        elif kind == 4:
            A(lathe([(.001, 0), (.40, 0), (.46, .50), (.48, .52), (.42, .52), (.40, .07), (.001, .07)], 14), "tw_dkwood", at)
            A(_join([lathe([(.405 + .06 * q, 0), (.435 + .06 * q, 0), (.435 + .06 * q, .05), (.405 + .06 * q, .05)], 14).move((0, q, 0)) for q in (.08, .38)]), "tw_iron", at)
        elif kind == 5:
            t = np.linspace(0, 5 * 2 * np.pi, 80)
            A(rope(np.stack([np.cos(t) * (.38 - .004 * t), .04 + .012 * t, np.sin(t) * (.38 - .004 * t)], 1), .04, 6), "tw_rope", at)
        else:
            for q, c in enumerate(("tw_wine", "tw_purple")):
                for m, mat in _shield(14, c):
                    A(m, mat, (at[0] + .1 * q, at[1] + .52, at[2] + .12 - .1 * q), (-14 - 6 * q, 180, 8 * q), scale=1.1)
    # a look-out's ladder up the mast
    A(_ladder((.14, y + .1, 0), (.14, y + 3.4, 0), .42, hint=(0, 0, 1)), "tw_pale")
    kp["top"] = (0.0, y, 0.0)
    kp["mast_top"] = (0.0, y + 7.45, 0.0)


# ---------------------------------------------------------------- the whole
def siege_tower(S, at=(70, 0, 0), yaw=180, node="tower"):
    """the siege tower, its front towards +x of its part `node`; returns key points in the tower's own metres"""
    mats(S)
    keep = S.into
    S.into = None
    S.node(node, at, (0, yaw, 0))
    kp = {}
    _chassis(S, node, kp)
    _wheels(S, node, kp)
    _frame(S, node)
    _skin(S, node, FRONT, True, 1)
    _skin(S, node, SIDE_R, False, 2)
    _skin(S, node, SIDE_L, False, 3)
    _ports_build(S, node, kp)
    _bridge(S, node, kp)
    _back(S, node, kp)
    _capstan(S, node, kp)
    _bars(S, node, kp)
    _dress(S, node, kp)
    _top(S, node, kp)
    S.into = keep
    a = math.radians(yaw)
    W = lambda p: (at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), at[1] + p[1], at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))
    for i in range(6):
        S.spot(f"{node}_push{i}", W(PUSH[i]), yaw)
    S.spot(node + "_front", W((11.5, 0, 0)), yaw)
    S.spot(node + "_wheel", W((7.2, 0, -10.6)), yaw)
    S.spot(node + "_top", W(kp["top"]), yaw)
    return kp
