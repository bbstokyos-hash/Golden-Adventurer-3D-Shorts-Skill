"""A wooden roller coaster at a seaside funfair of the 1930s: the front car goes over the crest and dives, and a hat, a bag of sweets and an ice cream float up.

The place is seacoaster(S). Without building it, these work at once:  run(s), coast(t), CREST, GAP, on_car(s, p, car), floating(t, t0), turning(t), train(t).
Metres, y up. The track runs along +x over the crest at x = 0 (rail 14 m high) and comes back behind it at z = -14; the funfair and the sea lie towards -z and -x.
Shore frame: d = metres from the crest towards the sea, a = metres along the shore (to the right seen from the crest); sea(d, a) gives (x, y, z), YAW turns a thing's front (+z) to the crest.
"""
import math

import cv2
import numpy as np

import groundwork as G
import highsky as HV
import looks
import snowkit as SK
import streams as ST
import tex as T
import wheels as W
from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, trs, tube

PI = math.pi
YAW = 30.0                                                       # the shore line is turned by this
SEA_Y = -2.4                                                     # still level of the sea
GAUGE = 1.10                                                     # middle of one rail to the middle of the other
GAP = 2.46                                                       # metres of track from one car to the next
DECK = -.202                                                     # top of the cross ties, below the rail top
Z_BACK = -14.0
FEET = -.62                                                      # where the posts carry the track, below the rail top


def _ss(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def sea(d, a, y=0.0):
    """a point given by its distance from the crest towards the sea (d) and along the shore (a)"""
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return (c * a - s * d, y, -s * a - c * d)


def _da(x, z):
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return -s * np.asarray(x, float) - c * np.asarray(z, float), c * np.asarray(x, float) - s * np.asarray(z, float)


# ---------------------------------------------------------------- the line of the track
def _line():
    """the whole closed circuit as a table: metres along the track, place, heading, slope and bank"""
    A, R = 104.0, 7.0
    arc = PI * R
    pts = [(0, 1.4), (17, 1.4), (54, 14.6), (56.6, 14.6), (66.6, 1.25), (69.6, 1.25), (81.4, 9.3), (83.4, 9.3), (92.2, 4.4), (A, 4.4), (A + arc, 3.8), (134, 3.5), (142, 6.8), (152, 2.2), (156, 2.2), (164, 5.4), (174, 1.9),
           (180, 1.9), (188, 3.8), (198, 1.4)]
    L = 2 * (A + arc)
    n = 10080
    h = np.arange(n) * L / n
    st = L / n
    f = np.fft.rfftfreq(n, st)
    soft = lambda q, sg: np.fft.irfft(np.fft.rfft(q) * np.exp(-2 * (PI * f * sg) ** 2), n)
    top = 14.6
    for _ in range(6):                                           # raise the drawn corner until the rounded crest is 14 m high
        p = [(a, top if b == 14.6 else b) for a, b in pts] + [(L, 1.4)]
        y = soft(np.interp(h, *zip(*p)), 1.65)
        top += 14.0 - y.max()
    k = np.where((h >= A) & (h < A + arc) | (h >= 2 * A + arc), 1 / R, 0.0)
    k = soft(k, 1.5)
    yaw = np.cumsum(k) * st
    yaw = yaw * 2 * PI / yaw[-1]
    yaw = yaw - yaw[2400]                                         # dead straight over the hills
    x, z = np.cumsum(np.cos(yaw)) * st, -np.cumsum(np.sin(yaw)) * st
    x, z = x - x[-1] * np.arange(n) / n, z - z[-1] * np.arange(n) / n
    top = int(np.argmax(y))
    x, z = x - x[top], z - z[top]
    y2, dy = np.r_[y, y[0]], np.diff(np.r_[y, y[0]])
    s = np.r_[0, np.cumsum(np.hypot(dy, st))]
    slope = np.degrees(np.arctan2(dy, st))
    w = lambda q: np.r_[q, q[0]]
    return dict(s=s, x=w(x), y=y2, z=w(z), yaw=np.r_[np.degrees(yaw), np.degrees(yaw[0]) + 360.0], pitch=w(slope), roll=w(-30 * k * R))


_T = _line()
LENGTH = float(_T["s"][-1])                                      # metres once round
CREST = float(_T["s"][int(np.argmax(_T["y"]))])                  # run(CREST) stands on the top of the first hill
_near = lambda a, b, f: float(_T["s"][int(np.flatnonzero((_T["s"] >= a) & (_T["s"] <= b))[0] + f(_T["y"][(_T["s"] >= a) & (_T["s"] <= b)]))])
LIFT = CREST - 39.0                                              # where the chain takes hold
VALLEY = _near(CREST, CREST + 28, np.argmin)                     # the bottom of the big drop
HILL2 = _near(CREST + 24, CREST + 48, np.argmax)                 # the top of the second hill


def _at(s):
    s = np.asarray(s, float)
    q = np.mod(s, LENGTH)
    g = lambda k: np.interp(q, _T["s"], _T[k])
    return np.stack([g("x"), g("y"), g("z")], -1), g("yaw"), g("pitch"), g("roll")


def run(s):
    """(pos, rot) of a car that has its origin (on the rails, between its wheels) at s metres along the track. Good for the whole circuit; the crest is run(CREST).
    rot = (bank, heading, slope) in degrees, applied Ry * Rx * Rz to a car whose nose is +x; slope is negative in the drop. The cars of the train stand at s, s - GAP, s - 2 * GAP"""
    a = .62
    (p, q), _, _, roll = _at(np.array([s - a, s + a]))[0], 0, 0, float(_at(s)[3])
    d = q - p
    yaw = math.degrees(math.atan2(-d[2], d[0]))
    pos = (p + q) / 2
    return tuple(round(float(v), 4) for v in pos), (round(roll, 3), round(yaw, 3), round(math.degrees(math.atan2(d[1], math.hypot(d[0], d[2]))), 3))


def _roll_table():
    """the ride by the energy law: the chain pulls at 2.3 m/s until the middle of the train is over the top, then height becomes speed"""
    mean = lambda s: float(np.mean([_at(s - k * GAP)[0][1] for k in range(3)]))
    s, v0, dt = CREST, 2.3, .01
    out, free, s0 = [s], None, s
    while s < CREST + 150 and len(out) < 4000:
        y = mean(s)
        if free is None and mean(s + .05) < y:
            free, s0 = y, s
        v = v0 if free is None else math.sqrt(max(1.2, v0 * v0 + 2 * 9.81 * (free - y) * .94 - .05 * (s - s0)))
        s += v * dt
        out.append(s)
    return np.array(out)


_ROLL = _roll_table()


def coast(t):
    """metres along the track of the FRONT car t seconds after it stands on the crest: slow over the top, then faster and faster, up the second hill. t < 0: still on the chain (2.3 m/s)"""
    if t < 0:
        return CREST + 2.3 * t
    return float(np.interp(t, np.arange(len(_ROLL)) * .01, _ROLL))


def on_car(s, p, car=0):
    """the place in the world of the point p of a car (its own metres: x to the nose, y up from the rail, z to the right) when the FRONT car is at s"""
    a, r = run(s - car * GAP)
    return tuple(round(float(v), 4) for v in (trs(a, r) @ [*p, 1])[:3])


def _frames(s):
    """places and the three directions (forward, up, right) of the track at many s"""
    P, yaw, pit, rol = _at(s)
    a, b, c = np.radians(yaw), np.radians(rol), np.radians(pit)
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    X = np.stack([ca * cc + sa * sb * sc, cb * sc, -sa * cc + ca * sb * sc], -1)
    Y = np.stack([-ca * sc + sa * sb * cc, cb * cc, sa * sc + ca * sb * cc], -1)
    Z = np.stack([sa * cb, -sb, ca * cb], -1)
    return P, X, Y, Z


# ---------------------------------------------------------------- painted surfaces
def tex_wood(base="#8a6644", dark="#4a3322", light="#b58c5e", n=1024, seed=1, paint=None, wear=.40, rings=9):
    """one timber, grain along the picture; with paint: brushed paint that has worn off here and there down to grey wood"""
    r = np.random.default_rng(seed)
    y = np.arange(n)[:, None] / n
    warp = T.noise(n, 2, seed + 1, 3)
    g = np.abs(((y * rings * 2 + warp * 5.0) % 1) - .5) * 2
    fine, coarse = SK._streak(n, seed + 2, 24, 170), SK._streak(n, seed + 3, 8, 40)
    t = np.clip(.46 + .34 * (fine - .5) + .30 * (coarse - .5) - .22 * np.clip(1 - g / .25, 0, 1), 0, 1)
    x = T.paint(base, dark, light, t).astype(np.float32)
    if paint:
        lay = T.rgb(paint) * (.955 + .055 * fine + .035 * (coarse - .5) - .035 * np.clip(1 - g / .16, 0, 1))[..., None]
        lay = lay * (1 - .07 * np.clip(T.noise(n, 5, seed + 4, 4) - .45, 0, 1))[..., None]
        chip = SK._streak(n, seed + 5, 5, 34) * .62 + T.noise(n, 7, seed + 6, 4) * .38
        k = np.clip((chip - (.86 - .20 * wear)) * 16, 0, 1)[..., None]
        rim = np.clip((np.roll(k, -3, 0) - k), 0, 1)              # the broken edge of the paint throws a thin line
        x = (x * .55 + 118 * .45) * k + lay * (1 - k)
        x = x * (1 - .45 * rim)
    x = T.done(x)
    for _ in range(26 if paint else 44):                          # long drying cracks
        a, b, L = r.integers(0, n), r.integers(0, n), int(r.integers(60, 420))
        c = T.hx(paint, .62) if paint else T.hx(dark, .75)
        q = [(int(a + L * u), int(b + 5 * math.sin(u * 3 + a))) for u in np.linspace(0, 1, 7)]
        cv2.polylines(x, [np.int32(q)], False, c, int(r.integers(1, 3)), cv2.LINE_AA)
    return x


def tex_paint(paint="#f6f2e6", seed=11, wear=.42):
    """painted timber; the paint is the first setting"""
    return tex_wood("#978a77", "#5f5446", "#b5a792", 1024, seed, paint, wear)


def tex_rail(n=512, seed=3):
    """the running strip of the rail: a bright rolled band in the middle, brown grease and dirt pushed to both sides. The picture's height is the rail's width"""
    v = np.abs(np.linspace(-1, 1, n))[:, None]
    f, b = SK._streak(n, seed, 6, 90), T.noise(n, 9, seed + 1, 4)
    k = _ss((v + .22 * (b - .5) - .44) / .20)[..., None]
    x = T.rgb("#d3dae2") * (.84 + .22 * f)[..., None] * (1 - k) + T.rgb("#4a3a2c") * (.72 + .55 * b)[..., None] * k
    return T.done(x)


def tex_grease(n=512, seed=9):
    """thick black-brown grease with wet lumps on a board"""
    a, b = T.noise(n, 7, seed, 4), T.noise(n, 22, seed + 1, 3)
    x = T.paint("#4b3524", "#17120f", "#8a6640", np.clip(.50 - .75 * (a - .42) + .25 * (b - .5), 0, 1))
    return T.done(x)


def tex_fair(n=2048, seed=21):
    """the trodden ground of the fair: pale sandy gravel with scuffs, foot marks, straw, and small paper scraps"""
    r = np.random.default_rng(seed)
    x = T.blotch("#d9c39a", "#b0946a", "#efdfbd", n, 6, seed, 5200, "#9b8465").astype(np.float32)
    x *= (.93 + .10 * T.noise(n, 3, seed + 1, 4))[..., None]
    x = T.done(x)
    for _ in range(900):                                          # shoe marks
        c, a = tuple(int(q) for q in r.integers(0, n, 2)), float(r.uniform(0, 360))
        cv2.ellipse(x, c, (int(r.integers(13, 18)), int(r.integers(5, 8))), a, 0, 360, T.hx("#bfa57a", r.uniform(.92, 1.05)), -1, cv2.LINE_AA)
    for _ in range(1500):                                         # pebbles
        c, k = tuple(int(q) for q in r.integers(4, n - 4, 2)), int(r.integers(2, 6))
        cv2.circle(x, (c[0] + 2, c[1] + 2), k, T.hx("#8f7a58"), -1, cv2.LINE_AA)
        cv2.circle(x, c, k, T.hx(("#e9e0cd", "#b9aa92", "#cdbb9c", "#a1998c")[int(r.integers(4))]), -1, cv2.LINE_AA)
    for _ in range(420):                                          # straw and scraps of paper
        c, a, L = r.integers(20, n - 20, 2), r.uniform(0, 6.28), r.uniform(10, 26)
        q = c + np.array([math.cos(a), math.sin(a)]) * L
        cv2.line(x, tuple(int(v) for v in c), tuple(int(v) for v in q), T.hx("#e6c873"), 3, cv2.LINE_AA)
    for _ in range(170):
        c, a = r.integers(20, n - 20, 2), r.uniform(0, 180)
        p = cv2.boxPoints(((float(c[0]), float(c[1])), (float(r.uniform(8, 18)), float(r.uniform(6, 12))), a))
        cv2.fillPoly(x, [np.int32(p + 3)], T.hx("#94805f"), cv2.LINE_AA)
        cv2.fillPoly(x, [np.int32(p)], T.hx(("#fff8ea", "#f0f2f4", "#e8604c", "#6fb3d8", "#f6cf4e", "#fff8ea")[int(r.integers(6))]), cv2.LINE_AA)
    return x


def tex_straw(n=1024, seed=5):
    """plaited straw: rows of braid running round the hat"""
    r = np.random.default_rng(seed)
    rows, cols = 10, 40
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    v = yy * rows
    k, f = np.floor(v), v % 1
    u = xx * cols + np.where(f < .5, f, 1 - f) * 1.7 + (k % 2) * .5
    s = u % 1
    sh = 1 - np.abs(s - .5) * 1.5
    tone = r.uniform(.86, 1.10, (rows, cols * 2))[k.astype(int) % rows, np.floor(u).astype(int) % (cols * 2)]
    e = np.clip(np.minimum(f, 1 - f) / .12, 0, 1)
    x = T.rgb("#edc873") * ((.70 + .42 * sh) * tone * (.52 + .48 * e))[..., None]
    return T.done(x)


def tex_leather(n=1024, seed=6, base="#c07b3e", dark="#7d4420", light="#e3a765"):
    """soft old leather: fine pores, creases and rubbed light places"""
    a, b, c = T.noise(n, 5, seed, 4), T.noise(n, 120, seed + 1, 2), T.noise(n, 26, seed + 2, 3)
    cre = np.clip(1 - np.abs(c - .5) / .05, 0, 1)
    return T.done(T.paint(base, dark, light, np.clip(.46 + .34 * (a - .5) + .16 * (b - .5) - .13 * cre, 0, 1)))


# ---------------------------------------------------------------- materials
def lin(h):
    """a colour as linear numbers: for the colours of scattered copies of a white mesh"""
    return (T.rgb(h) / 255.0) ** 2.2


def mats(S):
    if "rc_white" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "rc_" + name, fn, *a, **k)
    p = g("paintwood", tex_paint, "#f6f2e6", 11, .42)
    for n, c in (("rc_white", "#fffdf6"), ("rc_white2", "#ece8dc"), ("rc_white3", "#f7f0df")):
        S.mat(n, c, p, 1.25, .62, bump=.55)
    S.mat("rc_redwood", "#ffffff", g("redwood", tex_paint, "#d8392b", 12, .36), 1.25, .5, bump=.5)
    S.mat("rc_greenwood", "#ffffff", g("greenwood", tex_paint, "#2f7f6d", 14, .30), 1.25, .55, bump=.5)
    S.mat("rc_tie", "#ffffff", g("tie", tex_wood, "#8c6442", "#43291a", "#b98a5c", 1024, 13), .95, .78, bump=.85)
    S.mat("rc_lam", "#ffffff", g("lam", tex_wood, "#b9834c", "#6e4424", "#d9a970", 1024, 15), 1.1, .60, bump=.6)
    S.mat("rc_deck", "#ffffff", g("deck", tex_wood, "#b39a76", "#6d5840", "#d6c19c", 1024, 16), 1.1, .80, bump=.8)
    S.mat("rc_rail", "#ffffff", g("rail", tex_rail), 1.0, .22, .7, bump=.4)
    S.mat("rc_grease", "#ffffff", g("grease", tex_grease), .7, .24, .1, bump=1.0)
    S.mat("rc_leather", "#ffffff", g("leather", tex_leather), .55, .42, bump=.5)
    S.mat("rc_straw", "#ffffff", g("straw", tex_straw), 1.0, .72, bump=.8)
    S.mat("rc_ground", "#ffffff", g("fair1", tex_fair), 8.5, .95, bump=.5)
    for n, c, r, m in (("rc_iron", "#3b3c46", .42, .5), ("rc_bolt", "#5a5650", .36, .6), ("rc_steel", "#8e98a4", .34, .6), ("rc_brass", "#e9b045", .20, .8), ("rc_gold", "#f2be48", .24, .6), ("rc_red", "#d4241c", .30, .0), ("rc_redm", "#cf3426", .55, 0),
                       ("rc_cream", "#fbf0d6", .24, 0), ("rc_creamm", "#f8eed8", .65, 0), ("rc_dark", "#231f28", .8, 0), ("rc_lining", "#6e2320", .7, 0), ("rc_tint", "#ffffff", .62, 0), ("rc_tintg", "#ffffff", .22, .03), ("rc_skin", "#f3c39c", .7, 0),
                       ("rc_glass", "#5f93b4", .10, .3), ("rc_blue", "#2b6fb6", .35, 0), ("rc_teal", "#1f9a97", .4, 0), ("rc_yellow", "#f7bf2c", .42, 0), ("rc_green", "#2f8f5a", .45, 0), ("rc_navy", "#22345f", .5, 0), ("rc_conc", "#b9b2a6", .9, 0),
                       ("rc_pink", "#f7a3b4", .55, 0), ("rc_wafer", "#e2a24e", .7, 0), ("rc_waferd", "#c07c34", .75, 0), ("rc_choc", "#5a3020", .5, 0)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("rc_cloud", "#fffdf8", rough=1, emit=.34)
    S.mat("rc_bulb", "#ffe9b0", kind="flat", emit=1.25)
    S.mat("rc_lens", "#fff4d4", rough=.12, emit=.35)
    for n, a in (("red", "#dc3a2c"), ("blue", "#2f79c8"), ("green", "#2d9a68"), ("gold", "#f3b22c"), ("pink", "#ec6f8e")):
        S.mat("rc_st_" + n, "#ffffff", g("st_" + n, T.print_cloth, a, "#fff6e4", 512, 2), 1.0, .85)


# ---------------------------------------------------------------- timbers
def beams(A, B, w=.14, h=.14, up=(0., 1, 0), cut=.012, seed=1):
    """many straight timbers in one mesh, from the points A to the points B (n x 3). h is measured along `up`, w across it; cut = the planed edge (0: plain sharp edges, fewer triangles)"""
    A, B = np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)
    n = len(A)
    if not n:
        return None
    x = B - A
    L = np.linalg.norm(x, axis=1)
    k = L > 1e-4
    x = x / np.maximum(L, 1e-6)[:, None]
    u = np.broadcast_to(np.asarray(up, float), (n, 3)).copy()
    par = np.abs(np.einsum("ij,ij->i", x, u)) > .985
    u[par] = np.where(np.abs(x[par, :1]) < .9, [[1., 0, 0]], [[0, 0, 1.]])
    z = np.cross(x, u)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = np.cross(z, x)
    H, V_ = np.broadcast_to(np.asarray(h, float), n) / 2, np.broadcast_to(np.asarray(w, float), n) / 2
    c = cut
    if c > 0:
        C = np.array([(1, -1, 0, 1), (1, 1, 0, -1), (1, 1, -1, 0), (-1, 1, 1, 0), (-1, 1, 0, -1), (-1, -1, 0, 1), (-1, -1, 1, 0), (1, -1, -1, 0)], float)
    else:
        C = np.array([(1, -1, 0, 0), (1, 1, 0, 0), (-1, 1, 0, 0), (-1, -1, 0, 0)], float)
    m = len(C)
    cy, cz = C[None, :, 0] * H[:, None] + C[None, :, 2] * c, C[None, :, 1] * V_[:, None] + C[None, :, 3] * c       # n x m
    ring = cy[..., None] * y[:, None] + cz[..., None] * z[:, None]
    a, b = A[:, None] + ring, B[:, None] + ring
    r = np.random.default_rng(seed)
    ou, ov = r.uniform(0, 7, n), r.uniform(0, 7, n)
    j = np.r_[1:m, 0]
    side = np.stack([a, a[:, j], b[:, j], b], 2)                  # n x m x 4 x 3
    ln = np.linalg.norm(ring[:, j] - ring, axis=-1)
    run_ = np.cumsum(ln, 1) - ln
    U = np.stack([np.broadcast_to(ou[:, None], ln.shape), np.broadcast_to(ou[:, None], ln.shape), np.broadcast_to((ou + L)[:, None], ln.shape), np.broadcast_to((ou + L)[:, None], ln.shape)], -1)
    Vv = np.stack([run_, run_ + ln, run_ + ln, run_], -1) + ov[:, None, None]
    e = ring[:, j] - ring
    N = np.cross(e, x[:, None])
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    v1, n1, u1 = side.reshape(-1, 3), np.repeat(N.reshape(-1, 3), 4, 0), np.stack([U, Vv], -1).reshape(-1, 2)
    q = np.arange(n * m)[:, None] * 4
    t1 = np.vstack([np.hstack([q, q + 1, q + 2]), np.hstack([q, q + 2, q + 3])])
    v2 = np.concatenate([b, a], 0).reshape(-1, 3)
    n2 = np.concatenate([np.repeat(x, m, 0), np.repeat(-x, m, 0)], 0)
    u2 = np.concatenate([np.stack([cy, cz], -1)] * 2, 0).reshape(-1, 2)
    o = np.arange(2 * n)[:, None, None] * m + len(v1)
    fan = np.array([[0, i, i + 1] for i in range(1, m - 1)])
    t2 = np.where(np.arange(2 * n)[:, None, None] < n, fan[None], fan[None][..., ::-1]) + o
    return Mesh(np.vstack([v1, v2]), np.vstack([t1, t2.reshape(-1, 3)]), np.vstack([n1, n2]), np.vstack([u1, u2]))


def poles(P, w=.07, h=.07, up=(0., 1, 0), cut=.01, seed=1):
    """timbers end to end along a line of points"""
    P = np.asarray(P, float)
    return beams(P[:-1], P[1:], w, h, up, cut, seed)


def rod(s, y0, y1, z0, z1, faces="tb+-", vmap=False):
    """a flat-sided bar that follows the track: from y0 to y1 above the rail top, z0 to z1 across (+z = right). faces: t top, b bottom, + right, - left"""
    P, X, Y, Z = _frames(s)
    out = []
    for f in faces:
        p, q, n = {"t": ((y1, z1), (y1, z0), Y), "b": ((y0, z0), (y0, z1), -Y), "+": ((y0, z1), (y1, z1), Z), "-": ((y1, z0), (y0, z0), -Z)}[f]
        a, b = (P + Y * k[0] + Z * k[1] for k in (p, q))
        m = sheet(np.stack([a, b], 1))
        w = math.hypot(p[0] - q[0], p[1] - q[1])
        m.uv = np.stack([np.repeat(s, 2), np.tile([.01, .99] if vmap else [0, w], len(s))], 1)
        c = np.cross(m.v[m.i[0, 1]] - m.v[m.i[0, 0]], m.v[m.i[0, 2]] - m.v[m.i[0, 0]])
        i = m.i if c @ n[0] > 0 else m.i[:, ::-1]
        out.append(Mesh(m.v, i, np.repeat(n, 2, 0), m.uv))
    return W.join(out)


def steps_(a, b, near=.30, far=.9):
    """places along the track, closer together round the hills in front of the camera"""
    q, out = a, []
    while q < b:
        out.append(q)
        q += near if CREST - 14 < q < CREST + 42 else far * .85
    return np.array(out + [b])


# ---------------------------------------------------------------- the track
def _bolt(r=.022, h=.014):
    """a six-sided bolt head on a round washer, standing on y = 0"""
    return lathe([(r * 1.6, 0), (r * 1.5, h * .3), (r, h * .4), (.0005, h * 1.12)], 6).flat().outward()


def track(S):
    """rails, laminated beams, ties, the chain with its trough, walkways with handrails, arches with lamps and flags"""
    s = steps_(0, LENGTH)
    near = steps_(CREST - 13, CREST + 22)
    g = GAUGE / 2
    for z in (-g, g):
        S.add(rod(s, -.024, 0, z - .062, z + .062, "t", True), "rc_rail")
        S.add(rod(s, -.024, 0, z - .062, z + .062, "+-"), "rc_steel")
        for k, w in enumerate((.078, .074, .078, .086)):          # four layers of glued boards under the steel
            y1 = -.024 - k * .0445
            q = near if k else s
            S.add(rod(q, y1 - .0445, y1, z - w, z + w, "+-t" if k in (0, 3) else "+-"), "rc_lam")
        S.add(rod(s, -.202, -.026, z - .066, z + .066, "+-"), "rc_lam")
        S.add(rod(s, FEET, DECK - .14, z * 1.13 - .075, z * 1.13 + .075, "tb+-"), "rc_white2")
    # ties
    q = np.arange(.3, LENGTH, .60)
    P, X, Y, Z = _frames(q)
    long_ = np.arange(len(q)) % 4 == 0
    lift = (q > LIFT - 2) & (q < CREST - 5.6)
    zl = np.where(long_, -2.06, -1.12)
    zr = np.where(long_ & lift, 2.06, 1.12)
    c = Y * (DECK - .07)
    close = (q > CREST - 24) & (q < HILL2 + 8)                   # bevelled where a camera comes close, plain further round
    for w_, cut in ((close, .012), (~close, 0)):
        S.add(beams((P + c + Z * zl[:, None])[w_], (P + c + Z * zr[:, None])[w_], .19, .14, Y[w_], cut, 3), "rc_tie")
    b = _bolt()
    sel = np.abs(q - CREST - 1.5) < 10.5                              # square-headed bolts through beam and tie, near the camera
    for z in (-g - .115, -g + .115, g - .115, g + .115):
        S.scatter(b, "rc_bolt", (P + Y * DECK + Z * z)[sel], up=Y[sel], scale=1.15)
    qs = np.arange(CREST - 13, CREST + 16, .30)
    p2, _, y2, z2 = _frames(qs)
    for z in (-g, g):
        S.scatter(sphere(.012, 5, 3, .5), "rc_bolt", p2 + z2 * (z + .044) + y2 * .001, up=y2, shadow=False)
    # the lift: a boarded trough with a real chain in it, the toothed rack beside it
    a, e = LIFT - 3, CREST + .55
    t = np.arange(a, e + .01, .35)
    S.add(rod(t, DECK, DECK + .035, -.15, .15, "t"), "rc_grease")
    for z in (-1, 1):
        S.add(rod(t, DECK, -.045, z * .165 - .022, z * .165 + .022, "t+-"), "rc_lam")
        S.add(rod(t, -.045, -.038, z * .165 - .026, z * .165 + .026, "t+-"), "rc_steel")
    lk = W.join([beams([[-.062, 0, o]], [[.062, 0, o]], .009, .036, cut=0) for o in (-.030, .030)] + [cyl(.017, .075, seg=6).move((.045, 0, -.0375), (90, 0, 0)), cyl(.017, .075, seg=6).move((-.045, 0, -.0375), (90, 0, 0))])
    qc = np.arange(a, e, .098)
    pc, xc, yc, zc = _frames(qc)
    _, yw, pt, rl = _at(qc)
    wide = np.where(np.arange(len(qc)) % 2 == 0, 1.0, .74)
    plain = W.join([beams([[-.062, 0, o]], [[.062, 0, o]], .012, .040, cut=0) for o in (-.028, .028)])
    for me, w_ in ((lk, qc > CREST - 10), (plain, qc <= CREST - 10)):
        S.scatter(me, "rc_steel", (pc - yc * .105)[w_], rot=np.stack([rl, yw, pt], 1)[w_], scale=np.stack([np.ones(len(qc)) * 1.02, np.ones(len(qc)), wide], 1)[w_])
    qr = np.arange(LIFT - 1, CREST - .4, .16)
    pr, _, yr, _ = _frames(qr)
    _, yw, pt, rl = _at(qr)
    tooth = extrude([(-.075, 0), (.075, 0), (.075, .075), (-.075, .012)], .035)
    S.scatter(tooth, "rc_steel", pr + yr * DECK + _frames(qr)[3] * .31, rot=np.stack([rl, yw, pt], 1))
    # the wheel at the top where the chain dives down
    P0, X0, Y0, Z0 = (k[0] for k in _frames(np.array([e])))
    c0 = P0 - Y0 * .43 + X0 * .02
    S.node("sprocket", c0)
    N = 18
    prof = np.array([(math.cos(2 * PI * (k + o) / N) * rr, math.sin(2 * PI * (k + o) / N) * rr) for k in range(N) for o, rr in ((-.30, .285), (-.12, .335), (.12, .335), (.30, .285))])
    S.add(extrude(prof, .04), "rc_steel", node="sprocket")
    S.add(cyl(.035, .9, seg=10).move((0, 0, -.45), (90, 0, 0)), "rc_iron", node="sprocket")
    S.add(cyl(.09, .10, seg=12).move((0, 0, -.05), (90, 0, 0)), "rc_iron", node="sprocket")
    for z in (-.36, .36):
        S.add(box(.20, .20, .10, .02), "rc_iron", c0 + [0, -.10, z])
    # walkways: boards, stepped where it is steep
    def walk(s0, s1, side):
        qq, out, rr = s0, [], []
        while qq < s1:
            p_ = abs(float(_at(qq)[2]))
            out.append(qq)
            rr.append(p_ > 24)
            qq += .205 if p_ < 24 else max(.205, .26 / math.cos(math.radians(p_)) if p_ < 40 else .36)
        qq, rr = np.array(out), np.array(rr)
        pp, xx, yy, zz = _frames(qq)
        _, yw_, pt_, rl_ = _at(qq)
        tread = beams([[0, 0, -.41]], [[0, 0, .41]], .195, .04, (0, 1, 0), .006)
        r = np.random.default_rng(5 + side)
        S.scatter(tread, "rc_deck", pp + yy * (DECK + .021) + zz * (side * 1.56 + r.uniform(-.012, .012, len(qq)))[:, None], rot=np.stack([rl_, yw_, np.where(rr, 0, pt_)], 1),
                  color=np.repeat(r.uniform(.78, 1.10, (len(qq), 1)), 3, 1) * [1.02, 1, .96])
        for z in (1.18, 1.94):
            S.add(rod(np.arange(s0, s1, .5), DECK - .12, DECK - .002, side * z - .03, side * z + .03, "tb+-"), "rc_white2")

    def rail_(s0, s1, side, red=True, step=2.4, bev=.010):
        ps = np.arange(s0, s1 + .01, step)
        pp, xx, yy, zz = _frames(ps)
        foot = pp + yy * (DECK - .16) + zz * (side * 2.02)
        S.add(beams(foot, foot + np.c_[ps * 0, ps * 0 + 1.32, ps * 0], .085, .085, xx, bev, 7), "rc_white")
        fine = np.arange(s0, s1 + .01, .8)
        pf, _, yf, zf = _frames(fine)
        base = pf + yf * DECK + zf * (side * 2.02)
        S.add(poles(base + [0, 1.17, 0], .095, .055, cut=.012), "rc_redwood" if red else "rc_white")
        S.add(poles(base + [0, .66, 0] + zf * (side * -.055), .035, .085, cut=0), "rc_white3")
        S.add(poles(base + [0, .10, 0] + zf * (side * -.055), .030, .14, cut=0), "rc_white3")
        S.scatter(b, "rc_bolt", (foot + [0, .84, 0] - zz * (side * .075)), up=-zz * side, scale=.8)
        return ps, foot
    walk(LIFT - 2, VALLEY + 1, -1)
    walk(LIFT - 2, CREST - 5.6, 1)
    pl, footl = rail_(LIFT - 1.5, VALLEY + .6, -1)
    rail_(LIFT - 1.5, CREST - 6.2, 1)
    for s0, s1 in ((VALLEY + 1, LENGTH - 24), (0, LIFT - 2)):      # the rest of the circuit: one plank walk on the outer side
        qq = np.arange(s0, s1, .8)
        S.add(rod(qq, DECK, DECK + .04, -1.95, -1.15, "tb+-"), "rc_deck")
        rail_(s0 + 1, s1 - .5, -1, step=2.6, bev=0)
    # arches with lamps over the lift, the last one over the crest
    al = np.array([CREST - 1.35 - 5.4 * k for k in range(7)])
    pa, xa, ya, za = _frames(al)
    R = np.array([math.sin(t) for t in np.linspace(0, PI, 17)])
    C = np.array([-math.cos(t) for t in np.linspace(0, PI, 17)])
    bulbs = []
    for k in range(len(al)):
        base = pa[k] + ya[k] * DECK
        big = 1.18 if k == 0 else 1.0
        for sg in (-1, 1):
            f = base + za[k] * (sg * 2.17)
            S.add(beams([f - [0, .5, 0]], [f + [0, 2.45 * big, 0]], .15, .15, xa[k], .02, 20 + k), "rc_white")
            S.add(box(.24, .10, .24, .02), "rc_redm", f + [0, 2.45 * big - .06, 0])
            S.add(sphere(.10, 12, 8), "rc_gold", f + [0, 2.45 * big + .13, 0])
            t_ = .72
            S.add(beams([f + [0, 1.70 * big, 0]], [base + za[k] * (sg * 2.17 * math.cos(t_)) + [0, 2.45 * big + .98 * big * math.sin(t_) - .06, 0]], .06, .08, xa[k], .008, 30 + k), "rc_white")
        arc = base + np.outer(C * 2.17, za[k]) + np.outer(2.45 * big + R * .98 * big, [0, 1, 0])
        fl = np.stack([arc[:, 0], arc[:, 1], arc[:, 2]], 1)
        S.add(_hoop(fl, xa[k] * [1, 0, 1], .15, .17), "rc_redm")
        S.add(_hoop(fl, xa[k] * [1, 0, 1], .19, .05, .10), "rc_creamm")
        for sg in (-1, 1):
            i = np.linspace(0, 16, 12)
            q_ = np.stack([np.interp(i, np.arange(17), fl[:, j]) for j in range(3)], 1)
            n_ = xa[k] * [1, 0, 1]
            bulbs.append(q_ + n_ / np.linalg.norm(n_) * (sg * .115))
    B_ = np.vstack(bulbs)
    S.scatter(sphere(.048, 6, 3), "rc_bulb", B_, shadow=False)
    S.scatter(cyl(.034, .02, seg=6), "rc_brass", np.vstack([q * .82 + np.roll(q, 0, 0) * .18 for q in bulbs]), up=np.vstack([np.repeat([xa[j // 2] * (1 if j % 2 else -1)], 12, 0) for j in range(len(bulbs))]), shadow=False)
    # globe lamps on every third rail post down the drop and over the second hill
    lp = np.arange(CREST + 3.1, CREST + 47, 4.8)
    pp, xx, yy, zz = _frames(lp)
    f = pp + yy * DECK - zz * 2.17
    S.add(beams(f - [0, .3, 0], f + [0, 2.15, 0], .10, .10, xx, .012, 8), "rc_white")
    S.scatter(cyl(.09, .06, .06, 10), "rc_brass", f + [0, 2.15, 0])
    S.scatter(sphere(.13, 11, 7), "rc_lens", f + [0, 2.32, 0])
    S.scatter(cyl(.06, .05, .02, 10), "rc_brass", f + [0, 2.43, 0])
    # flags beside the crest
    for k, (q_, m, h) in enumerate(((CREST - 4.0, "rc_blue", 5.0), (CREST + 1.25, "rc_yellow", 5.6), (CREST - 9.4, "rc_redm", 5.0))):
        p_, _, y_, z_ = (v[0] for v in _frames(np.array([q_])))
        f = p_ + y_ * (DECK - .3) - z_ * 2.23
        S.add(tube([f, f + [0, h, 0]], [.045, .03], 8), "rc_creamm")
        S.add(sphere(.075, 10, 7), "rc_gold", f + [0, h + .05, 0])
        flag(S, f"flag{k}", f + [0, h - .1, 0], m, 1.5, .85)


def _hoop(P, axis, w, h, up=0.0):
    """a bent flat timber: w wide along axis, h thick, on the outside of the line P by `up`"""
    P = np.asarray(P, float)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.gradient(P, axis=0)
    o = np.cross(a, t)
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    if o[len(o) // 2, 1] < 0:
        o = -o
    c = [P + o * (up + i * h / 2) + a * (j * w / 2) for i, j in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
    out = []
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    for k in range(4):
        m = sheet(np.stack([c[k], c[(k + 1) % 4]], 1))
        m.uv = np.stack([np.repeat(L, 2), np.tile([0, w if k % 2 == 0 else h], len(P))], 1)
        v = m.v[m.i[0]]
        i = m.i if np.cross(v[1] - v[0], v[2] - v[0]) @ (o[0], a, -o[0], -a)[k] > 0 else m.i[:, ::-1]
        out.append(Mesh(m.v, i, None, m.uv))
    return W.join(out)


def flag(S, node, at, mat, L=1.4, H=.8, yaw=8, stripe=True):
    """a thick cloth flag blowing to the right; part <node> sways on y"""
    S.node(node, tuple(float(v) for v in at), (0, yaw, 0))
    u, v = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 6))
    z = .13 * np.sin(u * 7.5 + v * .9) * u ** .7
    f = lambda o: np.stack([.03 + u * L * (1 - .02 * v), -v * H * (1 - .22 * u) - .11 * u * H + .02 * np.sin(u * 9), z + o], 2)
    a = sheet(f(.008), flip=True)
    a = a if a.n[:, 2].mean() > 0 else Mesh(a.v, a.i[:, ::-1], -a.n, a.uv)
    b = sheet(f(-.008))
    b = b if b.n[:, 2].mean() < 0 else Mesh(b.v, b.i[:, ::-1], -b.n, b.uv)
    S.add(a, mat, node=node)
    S.add(b, mat, node=node)
    if stripe:                                                   # two cream stripes on both sides (never a disc: on red that looks like a party flag)
        for v0, v1 in ((.20, .34), (.62, .76)):
            u, v = np.meshgrid(np.linspace(.015, .985, 15), np.linspace(v0, v1, 3))
            z = .13 * np.sin(u * 7.5 + v * .9) * u ** .7
            for sg in (-1, 1):
                m = sheet(f(sg * .018))
                m = m if m.n[:, 2].mean() * sg > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
                S.add(m, "rc_creamm", node=node, shadow=False)


# ---------------------------------------------------------------- the timber work below
def trestle(S):
    """bents of posts, ledgers and crossed braces under the whole circuit, tied together along both sides"""
    h = np.r_[0, np.cumsum(np.hypot(np.diff(_T["x"]), np.diff(_T["z"])))]
    n = int(round(h[-1] / 2.36))
    s = np.interp(np.arange(n) * h[-1] / n, h, _T["s"])
    P, yaw, pit, rol = _at(s)
    _, X, Y, Z = _frames(s)
    a = np.radians(yaw)
    F, R = np.stack([np.cos(a), 0 * a, -np.sin(a)], 1), np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
    top = P + Y * FEET
    H = top[:, 1]
    LV = 2.25
    near = (np.abs(P[:, 0]) < 17) & (P[:, 2] > -4)
    G_ = {k: ([], []) for k in ("post", "ledge", "diag", "girt", "ldiag", "cap")}
    up = {k: [] for k in G_}
    bolts, bup, feet = [], [], []

    def put(k, p, q, u=(0, 1, 0)):
        G_[k][0].append(p)
        G_[k][1].append(q)
        up[k].append(u)
    wid = lambda i, y: 1.02 + .165 * max(H[i] - y, 0)
    ctr = top * [1, 0, 1]
    at = lambda i, z, y: ctr[i] + R[i] * z + [0, y, 0]
    for i in range(n):
        if H[i] < .45:
            continue
        for sg in (-1, 1):                                        # upright posts under the rails, leaning posts outside
            t_ = top[i] + Z[i] * (sg * .62)
            put("post", t_ * [1, 0, 1], t_, F[i])
            feet.append(t_ * [1, 0, 1])
            if H[i] > 2.2:
                o = P[i] + Y[i] * (DECK - .15) + Z[i] * (sg * 1.02)
                b = at(i, sg * wid(i, 0), 0)
                put("post", b, o, F[i])
                feet.append(b)
        cp = top[i] - [0, .10, 0]
        put("cap", cp - Z[i] * 1.12 + F[i] * .115, cp + Z[i] * 1.12 + F[i] * .115)
        lv = [0.0] + [LV * k for k in range(1, 9) if LV * k < H[i] - 1.0] + [H[i] - .15]
        for k, y in enumerate(lv[:-1]):
            w0, w1 = wid(i, y), wid(i, lv[k + 1])
            if H[i] <= 2.2:
                w0 = w1 = .62
            if k:
                put("ledge", at(i, -w0 - .16, y) + F[i] * .115, at(i, w0 + .16, y) + F[i] * .115)
                if near[i]:
                    for z in (-w0, -.62, .62, w0):
                        bolts.append(at(i, z, y) + F[i] * .150)
                        bup.append(F[i])
            y0, y1 = y + (.12 if k == 0 else 0), lv[k + 1]
            put("diag", at(i, -w0, y0) - F[i] * .115, at(i, w1, y1) - F[i] * .115)
            if H[i] > 3.2:
                put("diag", at(i, w0, y0) - F[i] * .175, at(i, -w1, y1) - F[i] * .175)
            if near[i]:
                for z, yy in ((-w0, y0), (w1, y1), (w0, y0), (-w1, y1)):
                    bolts.append(at(i, z * .985, yy + (.05 if yy == y0 else -.05)) - F[i] * .205)
                    bup.append(-F[i])
        j = (i + 1) % n                                           # to the next bent
        if H[j] < .45:
            continue
        m = min(H[i], H[j])
        ys = [LV * k for k in range(1, 9) if LV * k < m - .5]
        for sg in (-1, 1):
            side = lambda q, y: at(q, sg * (wid(q, y) if H[q] > 2.2 else .62), y)
            out = lambda q: R[q] * (sg * .115)
            for y in ys:
                put("girt", side(i, y) + out(i) - F[i] * .08, side(j, y) + out(j) + F[j] * .08)
                if near[i]:
                    bolts.append(side(i, y) + R[i] * (sg * .15))
                    bup.append(R[i] * sg)
            zs = [.12] + ys
            for k, y in enumerate(zs):
                yt = zs[k + 1] if k + 1 < len(zs) else None
                if yt is None:
                    if m - y > .9:
                        lo, hi = (i, j) if H[j] > H[i] else (j, i)
                        put("ldiag", side(lo, y) - out(lo) * 1.0, side(hi, min(H[hi] - .2, y + LV)) - out(hi) * 1.0)
                    continue
                p, q = (i, j) if (i + k) % 2 else (j, i)
                put("ldiag", side(p, y) - out(p), side(q, yt) - out(q))
                if near[i] or near[j] or k % 2 == 0:
                    put("ldiag", side(q, y) - out(q) * 1.5, side(p, yt) - out(p) * 1.5)
    tone = ("rc_white", "rc_white2", "rc_white3")
    size = dict(post=(.17, .17), ledge=(.055, .20), cap=(.06, .24), diag=(.05, .145), girt=(.055, .17), ldiag=(.05, .135))
    r = np.random.default_rng(3)
    for k, (A, B) in G_.items():
        A, B, U = np.array(A), np.array(B), np.array(up[k], float)
        d = (B - A) / np.linalg.norm(B - A, axis=1, keepdims=True)
        if k != "post":                                           # flat boards stand on edge in their own plane
            U = np.where(np.abs(d[:, 1:2]) > .97, F[0], U)
        near_ = np.minimum(np.hypot(A[:, 0] - 2, A[:, 2]), np.hypot(B[:, 0] - 2, B[:, 2])) < 17
        pick = r.integers(0, 3, len(A))
        for t in range(3):
            for nn, c in ((True, .012), (False, 0)):
                q = (pick == t) & (near_ == nn)
                if q.any():
                    S.add(beams(A[q], B[q], size[k][0], size[k][1], U[q], c, 40 + t), tone[t])
    bolts, bup = np.array(bolts), np.array(bup)
    c_ = np.hypot(bolts[:, 0] - 3, bolts[:, 1] - 13) < 9          # real heads near the crest, plain ones further off
    S.scatter(_bolt(.024, .017), "rc_bolt", bolts[c_], up=bup[c_], shadow=False)
    S.scatter(cyl(.034, .016, .026, 6), "rc_bolt", bolts[~c_], up=bup[~c_], shadow=False)
    S.scatter(box(.46, .26, .46, 0), "rc_conc", np.array(feet) - [0, .10, 0], rot=np.stack([np.zeros(len(feet))] * 3, 1))
    return dict(bents=len(P), timbers=sum(len(v[0]) for v in G_.values()), bolts=len(bolts))


# ---------------------------------------------------------------- the train
HIPS = ((-.30, .72, -.36), (-.30, .72, .36))                     # two riders in every car, in the car's own metres (z < 0 = left seat)
HANDS = ((.21, .985, -.52), (.21, .985, -.20), (.21, .985, .20), (.21, .985, .52))        # their hands on the lap bar
EYES = ((-.26, 1.45, -.36), (-.26, 1.45, .36))
SILL, FLOOR = .27, .30                                           # lower edge of the body, floor


def _plan(n=96):
    """the outline of a car seen from above: a round prow, straight sides, rounded back corners; from the middle of the prow round the right side and back"""
    a = np.linspace(0, PI / 2, 40)
    half = [np.c_[.22 + .90 * np.cos(a) ** (2 / 2.35), .84 * np.sin(a) ** (2 / 2.35)], [(-.70, .84)]]
    b = np.linspace(0, PI / 2, 12)[1:]
    half.append(np.c_[-.78 - .22 * np.sin(b), .62 + .22 * np.cos(b)])
    half.append([(-1.0, 0)])
    p = np.vstack(half)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    q = np.linspace(0, L[-1], n // 2 + 1)
    p = np.stack([np.interp(q, L, p[:, 0]), np.interp(q, L, p[:, 1])], 1)
    return np.vstack([p, (p * [1, -1])[-2:0:-1]])


def _rim(x):
    """height of the upper edge of a car's side: high back, low scooped sides, a slightly raised prow"""
    k = np.array([(-1.0, 1.33), (-.86, 1.34), (-.74, 1.30), (-.62, 1.16), (-.50, .97), (-.36, .85), (-.16, .795), (.15, .785), (.45, .80), (.72, .845), (.95, .885), (1.12, .90)])
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(k[:, 0], k[:, 1])(np.clip(x, -1, 1.12))


def _swell_(y):
    """how full the body is at a height: tucked in at the sill, widest at .55, drawn in a little at the top"""
    y = np.asarray(y, float)
    return 1 - .155 * np.clip((.56 - y) / .30, 0, 1) ** 1.8 - .045 * np.clip((y - .60) / .7, 0, 1) ** 1.4


class _Skin:
    """the painted shell of a car as a surface: at(i, y, out) = the point on the outline number i (a fraction is allowed), y above the rail, `out` metres off the paint"""

    def __init__(s):
        s.p = _plan()
        s.n = len(s.p)

    def at(s, i, y, out=0.0):
        i, y = np.broadcast_arrays(np.asarray(i, float) % s.n, np.asarray(y, float))
        q = np.vstack([s.p, s.p[:1]])
        f = lambda j: np.stack([np.interp(j % s.n, np.arange(s.n + 1), q[:, k]) for k in (0, 1)], -1)
        p, d = f(i), f(i + .5) - f(i - .5)
        d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12
        k = _swell_(y)[..., None]
        c = np.array([.05, 0])
        o = np.stack([d[..., 1], -d[..., 0]], -1)
        w = c + (p - c) * k + o * out
        return np.stack([w[..., 0], y, w[..., 1]], -1)

    def x(s, i):
        return np.interp(np.asarray(i, float) % s.n, np.arange(s.n + 1), np.r_[s.p[:, 0], s.p[0, 0]])


def _out(m, c=(0, .6, 0)):
    return m.outward(c)


def _inward(m, c=(0, .6, 0)):
    m = m.outward(c)
    return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _leaf_on(K, i0, i1, lo, hi, out, n=40, rows=4):
    """a raised plate that lies on the car's skin between two height curves lo(i), hi(i)"""
    i = np.linspace(i0, i1, n)
    a, b = lo(i), hi(i)
    v = np.linspace(0, 1, rows)[:, None]
    m = sheet(K.at(i[None] * np.ones((rows, 1)), a + (b - a) * v, out)).outward((0, .5, 0))
    return m


def _pleats(path, half, pitch=.118, puff=.024, per=6):
    """a stuffed, stitched cushion: the line `path` (x, y) drawn across the car with a groove every `pitch` metres"""
    p = W.crv(path, 3)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nn = np.stack([t[:, 1], -t[:, 0]], 1)
    k = int(round(2 * half / pitch))
    z = np.linspace(-half, half, k * per + 1)
    b = np.abs(np.sin(PI * (z + half) / (2 * half) * k)) ** .55 * puff - .010
    e = np.clip((half - np.abs(z)) / .03, 0, 1) ** .5              # rounded ends
    x = p[:, None, 0] + nn[:, None, 0] * (b * 1.0)[None] - (1 - e)[None] * nn[:, None, 0] * .03
    y = p[:, None, 1] + nn[:, None, 1] * (b * 1.0)[None] - (1 - e)[None] * nn[:, None, 1] * .03
    m = sheet(np.stack([x, y, np.broadcast_to(z, x.shape)], 2))
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    q = np.repeat(np.c_[nn, nn[:, 0] * 0], len(z), 0)
    if np.einsum("ij,ij->i", f, q[m.i[:, 0]]).sum() < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n)
    m.uv = np.stack([m.v[:, 2], np.repeat(np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))], len(z))], 1)
    return m


def car(S, node="car0", at=(0, 0, 0), rot=(0, 0, 0), front=True, number="1"):
    """one car of the train, nose to +x, its origin on the rails between its wheels. Parts: <node>_bar (lap bar, rot z 0 = shut, -70 = thrown open to the front), <node>_w0 / _w1 (front and back axle, spin on z)"""
    mats(S)
    S.node(node, at, rot)
    A = lambda m, mat, *q, **k: S.add(m, mat, *q, node=node, **k)
    K = _Skin()
    N = K.n
    i = np.arange(N + 1)
    x = K.x(i)
    top = _rim(x)
    v = np.linspace(0, 1, 15)[:, None]
    A(_out(sheet(K.at(i[None] * np.ones((15, 1)), SILL + (top - SILL) * v))), "rc_red")
    v = np.linspace(0, 1, 9)[:, None]
    A(_inward(sheet(K.at(i[None] * np.ones((9, 1)), FLOOR - .01 + (top - FLOOR + .01) * v, -.075))), "rc_lining")
    A(tube(K.at(i, top + .008, -.036), .047, 8, caps=False), "rc_leather")       # the padded roll along the edge, a gold bead under it
    A(tube(K.at(i, top - .040, .004), .012, 6, caps=False), "rc_gold")
    fl = K.at(i, np.full(N + 1, FLOOR), -.07)
    for y, mat, s_ in ((FLOOR, "rc_deck", 1), (SILL + .002, "rc_dark", -1)):
        c = np.vstack([[[0, y, 0]], fl[:-1] * [1, 0, 1] + [0, y, 0]])
        t = np.array([[0, 1 + k, 1 + (k + 1) % N] for k in range(N)])
        m = Mesh(c, t, uv=c[:, [0, 2]])
        A(m if m.n[0, 1] * s_ > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), mat)
    A(tube(K.at(i, np.full(N + 1, SILL + .005), .012), .024, 6, caps=False), "rc_gold")
    # the cream wave down each side, edged with gold, that meets at the prow
    e = N // 2 - 6
    mid = lambda j: .555 + .045 * np.sin(np.abs((j + N / 2) % N - N / 2) / e * 5.2 + .4) + .075 * _ss((np.abs((j + N / 2) % N - N / 2) - e * .62) / (e * .38))
    wid = lambda j: .108 * (1 - _ss((np.abs((j + N / 2) % N - N / 2) - e * .30) / (e * .72))) + .012
    lo, hi = (lambda j: mid(j) - wid(j)), (lambda j: mid(j) + wid(j) * .92)
    A(_leaf_on(K, -e, e, lo, hi, .007, 72, 5), "rc_cream", shadow=False)
    j = np.linspace(-e, e, 72)
    for f in (lo, hi):
        A(tube(K.at(j, f(j), .008), .0095, 5, False), "rc_gold", shadow=False)
    for o in (.070, .100):                                        # two fine lines run along under it
        A(tube(K.at(j[6:-6], lo(j[6:-6]) - o + .04 * _ss((np.abs(j[6:-6]) - 17) / 26), .003), .0055, 4, False), "rc_cream", shadow=False)
    # rays of a rising sun on the red above the wave, at the back quarters
    for sg in (-1, 1):
        c = sg * (N * .5 - 11.1)
        rays = []
        for a in np.linspace(12, 168, 9):
            q = np.linspace(.055, .055 + (.21 if int(round(a)) % 2 else .30), 5)
            u, w = np.cos(math.radians(a)) * q, np.sin(math.radians(a)) * q
            ii, yy = c - sg * u / .0545, .80 + w
            k = yy < _rim(K.x(ii)) - .075
            if k.sum() > 2:
                rays.append(tube(K.at(ii[k], yy[k], .003), np.linspace(.006, .013, 5)[k], 5))
        A(W.join(rays), "rc_gold", shadow=False)
        t = np.linspace(0, 2 * PI, 25)
        disc = sheet(K.at(c + np.outer(np.linspace(.01, 1, 4), np.cos(t)) * .046 / .0545, .80 + np.outer(np.linspace(.01, 1, 4), np.sin(t)) * .046, .012)).outward((0, .8, 0))
        A(disc, "rc_gold", shadow=False)
    # bench: one stuffed and stitched cushion from the seat's front edge over the back
    A(_pleats([(.02, .335), (.035, .47), (.045, .585), (.015, .640), (-.08, .665), (-.28, .652), (-.44, .640), (-.525, .665), (-.57, .76), (-.63, .95), (-.69, 1.14), (-.735, 1.255), (-.785, 1.305), (-.85, 1.300)], .728), "rc_leather")
    A(box(.50, .28, 1.44, .02), "rc_lining", (-.25, FLOOR, 0))
    A(W.join([sphere(.015, 6, 3, .6).move((x_, y_, z_), (0, 0, r_)) for x_, y_, r_ in ((-.16, .650, 0), (-.36, .640, 0), (-.605, .86, 75), (-.665, 1.05, 73)) for z_ in np.arange(-.614, .62, .1213 * 2)]), "rc_gold", shadow=False)
    # foot board, grab handles on the back of the seat
    A(beams([(.62, .36, -.60)], [(.62, .36, .60)], .30, .03, (-.5, .86, 0), .008), "rc_deck")
    A(tube([(.70, .47, -.62), (.70, .47, .62)], .020, 8), "rc_brass")
    for sg in (-1, 1):
        A(tube(W.crv([(-1.00, 1.10, sg * .52), (-1.09, 1.12, sg * .50), (-1.10, 1.12, sg * .30), (-1.09, 1.12, sg * .12), (-1.00, 1.10, sg * .10)], 5), .017, 8), "rc_brass")
    # frame, wheels, coupling
    A(box(1.84, .085, .11, .012), "rc_green", (0, SILL - .10, -.36))
    A(box(1.84, .085, .11, .012), "rc_green", (0, SILL - .10, .36))
    for x_ in (-.86, -.30, .30, .86):
        A(box(.10, .07, .78, .01), "rc_green", (x_, SILL - .095, 0))
    for k, x_ in enumerate((.62, -.62)):
        S.node(f"{node}_w{k}", (x_, .135, 0), parent=node)
        w = f"{node}_w{k}"
        for sg in (-1, 1):
            wh = W.zlathe([(.030, -.045), (.112, -.045), (.150, -.045), (.158, -.040), (.158, -.030), (.136, -.022), (.135, .040), (.128, .046), (.108, .046), (.100, .022), (.050, .018), (.044, .050), (.030, .056), (.001, .057)], 26)
            S.add(wh.move((0, 0, sg * (GAUGE / 2 + .002)), (0, 0 if sg > 0 else 180, 0)), "rc_steel", node=w)
            S.add(many(cyl(.017, .012, seg=8), [((math.cos(a) * .078, math.sin(a) * .078, sg * (GAUGE / 2 + .026)), (90, 0, 0), 1) for a in np.arange(5) * 2 * PI / 5]), "rc_dark", node=w, shadow=False)
        S.add(cyl(.032, 1.08, seg=10).move((0, 0, -.54), (90, 0, 0)), "rc_iron", node=w)
        for sg in (-1, 1):                                        # axle box, spring, guide wheel on the side of the beam
            A(box(.15, .13, .09, .015), "rc_iron", (x_, .075, sg * .40))
            A(beams([(x_, .10, sg * .62)], [(x_, -.09, sg * .70)], .07, .025, (1, 0, 0), .005), "rc_iron")
            A(beams([(x_, .12, sg * .42)], [(x_, .12, sg * .64)], .08, .03, (0, 1, 0), .005), "rc_iron")
            A(cyl(.062, .038, seg=16), "rc_steel", (x_, -.115, sg * .708))
    A(tube([(-.88, SILL - .06, 0), (-1.02, SILL - .06, 0), (-1.24, SILL - .055, 0)], .028, 8), "rc_iron")
    A(cyl(.055, .05, seg=12), "rc_iron", (-1.235, SILL - .08, 0))
    A(tube([(.88, SILL - .085, 0), (1.10, SILL - .085, 0), (1.225, SILL - .085, 0)], .024, 8), "rc_iron")
    # brass bumper round the prow
    q = np.linspace(-12.8, 12.8, 33)
    A(tube(K.at(q, np.full(33, .375), .060), .030, 8), "rc_brass")
    for q_ in (-9.4, -3.4, 3.4, 9.4):
        a, b = K.at(q_, .375, -.01), K.at(q_, .375, .055)
        A(tube([a, b], .020, 8), "rc_brass")
    if front:                                                     # the lamp, its bracket and a winged badge
        A(W.xlathe([(.001, -.17), (.05, -.165), (.09, -.13), (.118, -.06), (.128, .02)], 28), "rc_brass", (1.165, .735, 0))
        A(W.torus(.126, .017, 30, 9).move((0, 0, 0), (0, 90, 0)), "rc_gold", (1.19, .735, 0))
        A(W.xlathe([(.118, .0), (.105, .022), (.07, .040), (.035, .049), (.001, .052)], 26), "rc_lens", (1.185, .735, 0))
        A(tube([(1.10, .56, 0), (1.16, .58, 0), (1.17, .63, 0)], .026, 8), "rc_brass")
        A(tube([(1.06, .84, 0), (1.09, .865, 0), (1.12, .865, 0)], .016, 7), "rc_brass")
        for sg in (-1, 1):
            fe = []
            for k in range(5):
                L_ = 6.7 - k * 1.0
                q = np.linspace(2.75, 2.75 + L_, 7)
                fe.append(tube(K.at(sg * q, .770 - k * .034 + .040 * np.sin((q - 2.75) / L_ * 1.5), .010), np.interp(np.linspace(0, 1, 7), [0, .7, 1], [.014, .014, .004]), 6))
            A(W.join(fe), "rc_gold", shadow=False)
    else:
        q = np.linspace(-7, 7, 15)
        A(tube(K.at(q, .775 - .0009 * q * q, .006), np.interp(np.abs(q), [0, 7], [.022, .005]), 6), "rc_gold", shadow=False)
    # the lap bar, hinged at both sides low in front of the knees
    bar = f"{node}_bar"
    S.node(bar, (.50, .56, 0), parent=node)
    B = lambda m, mat, *q, **k: S.add(m, mat, *q, node=bar, **k)
    q = np.array([(0, 0, .70), (-.03, .10, .70), (-.13, .30, .70), (-.225, .395, .685), (-.275, .420, .62), (-.285, .425, .50), (-.285, .425, .25)])
    B(tube(W.crv(np.vstack([q, (q * [1, 1, -1])[::-1]]), 5), .0205, 10), "rc_brass")
    for sg in (-1, 1):
        B(tube([(-.285, .425, sg * .07), (-.285, .425, sg * .11), (-.285, .425, sg * .57), (-.285, .425, sg * .61)], [.027, .037, .037, .027], 12), "rc_leather")
        B(cyl(.050, .05, seg=16).move((0, 0, sg * .70 - .025), (90, 0, 0)), "rc_brass")
        A(box(.13, .15, .045, .012), "rc_brass", (.50, .485, sg * .742))
    B(cyl(.030, .06, seg=10).move((-.285, .395, 0)), "rc_gold")
    return dict(hips=HIPS, hands=HANDS, eyes=EYES, bar=bar)


def train(t=0.0, s=None):
    """where every car and axle is t seconds after the front car stood on the crest (or with the front car at s): {part: (pos, rot)}"""
    s = coast(t) if s is None else s
    out = {}
    for k in range(3):
        out[f"car{k}"] = run(s - k * GAP)
        for w in (0, 1):
            out[f"car{k}_w{w}"] = ((.62 - 1.24 * w, .135, 0), (0, 0, round(-math.degrees((s - k * GAP) / .135) % 360, 2)))
    return out


# ---------------------------------------------------------------- the things that float
def hat(S, node="hat", at=(0, -60, 0), rot=(0, 0, 0)):
    """straw boater, .42 m wide, .12 high, open below; origin in its middle, crown up"""
    mats(S)
    S.node(node, at, rot)
    prof = [(.0005, .092), (.116, .092), (.1195, .010), (.128, .001), (.196, .000), (.2085, .004), (.210, .009), (.206, .014), (.150, .016), (.137, .018), (.1315, .026), (.1290, .098), (.1235, .1065), (.110, .1085), (.0005, .1095)]
    m = lathe(prof, 56).move((0, -.055, 0))
    m.uv = np.stack([m.uv[:, 0] / (.210 * 2 * PI), m.uv[:, 1] / .125], 1)
    S.add(m, "rc_straw", node=node)
    S.add(W.torus(.2075, .0062, 72, 7).move((0, -.046, 0), (90, 0, 0)), "rc_straw", node=node)
    band = lambda y0, y1, o: lathe([(.1318 + o, y0), (.1330 + o, y0 + .002), (.1318 + o, y1 - .002), (.1305 + o, y1)], 56).move((0, -.055, 0))
    S.add(band(.021, .074, .0016), "rc_navy", node=node)
    S.add(band(.038, .057, .0034), "rc_redm", node=node)
    bow = []                                                     # the bow on its left side: two loops, a knot, two notched ends
    for sg in (-1, 1):
        t = np.linspace(0, 2 * PI, 15)
        q = np.stack([sg * (.036 - .034 * np.cos(t)), .010 * np.sin(t) * (1 + .4 * np.sin(t / 2)), .006 * np.sin(t / 2)], 1)
        bow.append(_ribbon(q, .036, .004))
        bow.append(_ribbon(np.array([(0, .003, 0), (sg * .020, .006, -.012), (sg * .045, .005, -.030), (sg * .068, .010, -.040)]), .026, .004))
    S.add(W.join(bow).move((0, -.007, .1375), (78, 0, 0)), "rc_navy", node=node)
    S.add(box(.020, .014, .034, .005).move((0, -.007, .1390), (78, 0, 0)), "rc_redm", node=node)
    return .42


def _ribbon(P, w, th):
    """a flat strip of cloth w wide (along z) and th thick through the points P (x, y, z)"""
    P = np.asarray(P, float)
    t = np.gradient(P, axis=0)
    n = np.cross([0, 0, 1.], t)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    c = [P + n * (i * th / 2) + np.array([0, 0, j * w / 2]) for i, j in ((1, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))]
    V = np.stack(c, 1)
    m = sheet(V)
    f = np.cross(m.v[m.i[0, 1]] - m.v[m.i[0, 0]], m.v[m.i[0, 2]] - m.v[m.i[0, 0]])
    m = m if f @ n[0] > 0 else Mesh(m.v, m.i[:, ::-1])
    for k, sg in ((0, -1), (-1, 1)):
        q = Mesh(V[k][:4], [[0, 1, 2], [0, 2, 3]])
        g = np.cross(q.v[1] - q.v[0], q.v[2] - q.v[0])
        m = m + (q if g @ t[k] * sg > 0 else Mesh(q.v, q.i[:, ::-1]))
    return m.flat()


def _arc(cx, cy, r, a0, a1, n=8, sy=1.0):
    a = np.radians(np.linspace(a0, a1, n))
    return [(cx + r * math.cos(v), cy + r * sy * math.sin(v)) for v in a]


GLYPH = {"S": (.60, [_arc(.30, .705, .205, 25, 270, 14) + _arc(.30, .295, .205, 90, -155, 14)]), "K": (.62, [[(.09, 0), (.09, 1)], [(.55, 1), (.13, .46)], [(.24, .60), (.57, 0)]]),
         "Y": (.62, [[(.05, 1), (.31, .50), (.57, 1)], [(.31, .55), (.31, 0)]]), "W": (.86, [[(.05, 1), (.23, .07), (.43, .80), (.63, .07), (.81, 1)]]),
         "O": (.70, [_arc(.35, .5, .265, 90, 450, 27, 1.55)]), "P": (.58, [[(.09, 0), (.09, 1)], [(.09, .91), (.30, .91)] + _arc(.30, .68, .23, 88, -88, 11) + [(.09, .45)]]),
         "E": (.54, [[(.09, 0), (.09, 1)], [(.09, .91), (.50, .91)], [(.09, .50), (.44, .50)], [(.09, .09), (.50, .09)]]), "T": (.58, [[(.03, .91), (.55, .91)], [(.29, .91), (.29, 0)]]),
         "R": (.60, [[(.09, 0), (.09, 1)], [(.09, .91), (.30, .91)] + _arc(.30, .69, .22, 88, -88, 11) + [(.09, .47)], [(.30, .47), (.53, 0)]]),
         "I": (.18, [[(.09, 0), (.09, 1)]]), "C": (.62, [_arc(.36, .5, .265, 48, 312, 20, 1.55)]), " ": (.30, [])}


def _word(text, h, depth):
    """a word in raised block letters with bevelled edges, facing +z, its middle at the origin, its back at z = 0; light enough for signs (about 100 triangles a letter)"""
    x, out = 0.0, []
    w = .172
    sec = np.array([(.5, 0), (.5, .6), (.36, 1), (-.36, 1), (-.5, .6), (-.5, 0)])
    for ch in text:
        adv, strokes = GLYPH[ch]
        for q in strokes:
            q = np.array(q, float)
            d = np.diff(q, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            m = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            k = 1 / np.clip(np.r_[1, np.einsum("ij,ij->i", m[1:-1], d[1:]), 1], .55, 1)
            nn = np.stack([-m[:, 1], m[:, 0]], 1) * k[:, None]
            V = np.stack([np.concatenate([q + nn * (s * w), np.full((len(q), 1), z * depth / h)], 1) for s, z in sec], 1)
            V[..., 0] += x
            a = sheet(V)
            f_ = lambda m_: m_ if (m_.n[:, 2] > .3).sum() >= (m_.n[:, 2] < -.3).sum() else Mesh(m_.v, m_.i[:, ::-1])
            out.append(f_(a).flat())
            for e, sg in ((0, -1), (-1, 1)):
                c = Mesh(V[e], [[0, j, j + 1] for j in range(1, 5)]).flat()
                g = np.array([*(d[e] * sg), 0])
                out.append(c if c.n[0] @ g > 0 else Mesh(c.v, c.i[:, ::-1], -c.n, c.uv))
        x += adv + .13
    m = W.join(out)
    return Mesh((m.v - [(x - .13) / 2, .5, 0]) * h, m.i, m.n, m.uv)


def bag(S, node="sweets", at=(0, -60, 0), rot=(0, 0, 0)):
    """striped paper bag, .25 m high, .19 wide, open and pinked at the top, a few sweets showing; origin in its middle"""
    mats(S)
    S.node(node, at, rot)
    r = np.random.default_rng(8)
    sec = W.dense(W.rpoly([(-.088, -.048), (.088, -.048), (.088, .048), (-.088, .048)], .022, 6), .0072, True)
    n = len(sec) // 2 * 2
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([sec, sec[:1]]), axis=0), axis=1))]
    u = np.linspace(0, L[-1], n + 1)
    q = np.vstack([sec, sec[:1]])
    sec = np.stack([np.interp(u, L, q[:, k]) for k in (0, 1)], 1)
    ys = np.r_[-.125, -.121, np.linspace(-.105, .110, 12)]
    k1, k2, k3 = r.uniform(0, 6, 3)

    def skin(o, up):
        V = []
        for y in list(ys) + [.122]:
            h = (y + .125) / .25
            w = 1.0 + .10 * h ** 2 - .05 * math.sin(h * 5) - (.10 if y < -.124 else 0)
            c = sec * [w, w * (1 + .16 * h)]
            d = np.hypot(c[:, 0], c[:, 1])[:, None]
            t = np.arctan2(sec[:, 1], sec[:, 0])
            crease = .0040 * np.sin(t * 4 + h * 7 + k1) * np.sin(h * 11 + t * 2 + k2) + .0025 * np.sin(t * 9 + h * 16 + k3)
            c = c * (1 + ((crease * (.3 + h))[:, None] - o) / d)
            yy = np.full(n + 1, y) + (np.where(np.arange(n + 1) % 2 == 0, .009, 0) if y > .12 else 0) + .006 * np.sin(t * 2 + 1) * h
            V.append(np.stack([c[:, 0], yy, c[:, 1]], 1))
        m = sheet(np.array(V))
        m.uv = np.stack([np.tile(np.arange(n + 1) / n * 14, len(V)), np.repeat(np.arange(len(V)) / 9, n + 1)], 1)
        return m.outward((0, 0, 0)) if up else _inward(m, (0, 0, 0))
    a = skin(0, True)
    S.add(a, "rc_st_pink", node=node)
    S.add(skin(.0022, False), "rc_creamm", node=node)
    lo = a.v[:n + 1]
    c = np.vstack([[[0, -.125, 0]], lo[:-1]])
    m = Mesh(c, [[0, 1 + k, 1 + (k + 1) % n] for k in range(n)])
    S.add(m if m.n[0, 1] < 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "rc_creamm", node=node)
    # a round label with raised letters on both sides
    for z, y_ in ((1, 0), (-1, 180)):
        S.add(cyl(.040, .006, .0385, 40).move((0, -.010, z * .0505), (90 if z > 0 else -90, 0, 0), (1.55, 1, 1.0)), "rc_cream", node=node)
        S.add(W.torus(.0385, .0016, 40, 5).move((0, -.010, z * .0565), (0, 0, 0), (1.55, 1, 1)), "rc_redm", node=node, shadow=False)
        S.add(_word("SWEETS", .0225, .003), "rc_redm", (0, -.010, z * .0565), (0, y_, 0), node=node, shadow=False)
    for k, (x, y, z, s_) in enumerate(((-.046, .086, .004, 1.1), (.012, .095, -.014, 1.15), (.055, .080, .014, 1.05), (-.012, .086, .010, 1.0), (.030, .070, -.022, 1.0), (-.058, .066, -.018, 1.0))):
        _sweet(S, node, k, (x, y, z), (r.uniform(-30, 30), r.uniform(0, 180), r.uniform(-30, 30)), s_)
    return .25


SWEETS = (("rc_redm", "rc_creamm"), ("rc_yellow", "rc_creamm"), ("rc_green", "rc_creamm"), ("rc_blue", "rc_creamm"), ("rc_pink", "rc_redm"), ("rc_teal", "rc_yellow"), ("rc_creamm", "rc_redm"))


def _sweet(S, node, k, at=(0, 0, 0), rot=(0, 0, 0), s=1.0):
    """one striped boiled sweet in a twisted wrapper, .075 m long"""
    a, b = SWEETS[k % len(SWEETS)]
    t = np.linspace(0, PI, 11)
    x, r = -.0195 * np.cos(t), .0178 * np.sin(t) ** .72 + .0025
    n = 24
    ang = np.linspace(0, 2 * PI, n + 1)
    V = np.stack([np.repeat(x[:, None], n + 1, 1), r[:, None] * np.cos(ang + x[:, None] * 26), r[:, None] * np.sin(ang + x[:, None] * 26)], 2)
    m = sheet(V).outward((0, 0, 0))
    col = np.tile(np.arange(n) // 3 % 2, 10)
    col = np.r_[col, col]
    ends, folds = [], []
    for sg in (-1, 1):
        w = np.linspace(0, 1, 4)[:, None]
        g = np.linspace(0, 2 * PI, 25)[None]
        f = np.where(np.arange(25) % 3 < 2, 1.0, .66)[None]
        rr = (.0030 + .0190 * w ** 1.25) * (1 - (1 - f) * w)
        xx = sg * (.0182 + .0205 * w - .0045 * (1 - f) * 3 * w)
        q = sheet(np.stack([np.broadcast_to(xx, rr.shape), rr * np.cos(g + 1.2 * w), rr * np.sin(g + 1.2 * w) * .82], 2))
        ends.append(q + Mesh(q.v, q.i[:, ::-1], -q.n, q.uv))
        ends.append(W.torus(.0042, .0018, 8, 4).move((sg * .0195, 0, 0), (0, 90, 0)))
    for mat, i in ((a, m.i[col == 0]), (b, m.i[col == 1])):
        S.add(Mesh(m.v, i, m.n, m.uv), {"rc_redm": "rc_red", "rc_creamm": "rc_cream"}.get(mat, mat), at, rot, s, node=node)
    S.add(W.join(ends), a, at, rot, s, node=node)


def cone(S, node="cone", at=(0, -60, 0), rot=(0, 0, 0)):
    """ice cream cone of waffle with raised ribs and a paper cuff, .205 m high; origin .11 above its tip. The scoop is its own part, at rest .118 above this origin"""
    mats(S)
    S.node(node, at, rot)
    R0, R1, H = .008, .053, .190
    S.add(lathe([(.0005, -.110), (R0 * .8, -.108), (R0, -.103), (R1, -.110 + H), (R1 + .003, -.108 + H), (R1 + .001, -.104 + H), (R1 - .004, -.106 + H), (.020, -.02), (.0005, -.03)], 40), "rc_wafer", node=node)
    ribs = []
    for sg in (-1, 1):
        for k in range(9):
            t = np.linspace(.03, .985, 13)
            r = R0 + (R1 - R0) * t
            a = k * 2 * PI / 9 + sg * 2.6 * t ** .8
            ribs.append(tube(np.stack([np.cos(a) * r, -.106 + H * t, np.sin(a) * r], 1), .0021, 4, caps=False))
    S.add(W.join(ribs), "rc_waferd", node=node)
    for y, k in ((.052, .0034), (.080, .0040)):
        r = R0 + (R1 - R0) * (y + .110) / H
        S.add(W.torus(r, k, 40, 7).move((0, y, 0), (90, 0, 0)), "rc_waferd", node=node)
    cuff = lathe([(.0165, -.077), (.0180, -.077), (.0425, .028), (.0450, .034), (.0415, .030), (.0165, -.074)], 40)
    cuff.uv = np.stack([cuff.uv[:, 0] / (.045 * 2 * PI) * 9, cuff.uv[:, 1] * 4], 1)
    S.add(cuff, "rc_st_blue", node=node)
    return .30


def scoop(S, node="scoop", at=(0, -60, 0), rot=(0, 0, 0)):
    """ball of strawberry ice with a ragged skirt, chocolate sauce and a cherry, .13 m wide; origin in the middle of the ball"""
    mats(S)
    S.node(node, at, rot)
    n, m_ = 48, 26
    th, ph = np.meshgrid(np.linspace(-PI / 2 + .02, PI / 2 - .001, m_), np.linspace(0, 2 * PI, n + 1), indexing="ij")
    P = np.stack([np.cos(th) * np.cos(ph), np.sin(th), -np.cos(th) * np.sin(ph)], 2)
    wrap = lambda f: np.concatenate([f[:, :-1], f[:, :1]], 1)
    bump = wrap(ST._n3(P * .06 + 3, .020, 3) - .5) * .0075 + wrap(ST._n3(P * .06 + 7, .008, 4) - .5) * .0050
    skirt = np.exp(-((np.degrees(th) + 38) / 13) ** 2) * (.0085 + .0060 * np.sin(ph * 5 + 1) * np.sin(ph * 3) + .003 * np.sin(ph * 11))
    r = .058 + bump + skirt
    r = np.where(th < -.95, r * .90, r)
    S.add(sheet(P * r[..., None]).outward((0, 0, 0)), "rc_pink", node=node)
    g = np.random.default_rng(4)                                 # bits of strawberry
    d = g.normal(size=(26, 3))
    d[:, 1] = np.abs(d[:, 1]) * .9 - .25
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    S.add(many(sphere(1, 6, 4), [(v * .0575, tuple(g.uniform(0, 180, 3)), (.0045, .003, .006)) for v in d]), "rc_redm", node=node, shadow=False)
    a = np.linspace(0, 2 * PI, 49)                                # chocolate sauce running down in tongues
    low = .55 + .38 * (.5 + .5 * np.sin(a * 6 + .5)) + .16 * np.sin(a * 3 + 2)
    rows = []
    for t in np.linspace(0, 1, 9):
        e = t * low
        rows.append(np.stack([np.sin(e) * np.cos(a), np.cos(e), -np.sin(e) * np.sin(a)], 1) * (.0665 - .0055 * t ** 6))
    S.add(sheet(np.array(rows)).outward((0, 0, 0)), "rc_choc", node=node)
    S.add(sphere(.0165, 16, 11).move((.004, .0765, 0)), "rc_red", node=node)
    S.add(tube(W.crv([(.004, .090, 0), (.008, .108, .004), (.020, .121, .008)], 4), .0014, 5), "rc_green", node=node)
    return .13


# where each thing starts, in the metres of the front car, how it drifts back (x), aside (z) and how fast it rises and turns (degrees per second round x, y, z)
FLOATS = {"hat": ((-.24, 2.02, .40), (-.10, .10), .95, (24, 40, -55)), "sweets": ((.14, 1.14, -.20), (.02, .32), .84, (35, 25, 60)), "cone": ((.10, 1.17, .60), (.10, .10), .86, (-30, 20, 70)),
          "scoop": ((.10, 1.288, .60), (.04, .02), 1.30, (60, 30, 40))}
_g = np.random.default_rng(12)
for _k in range(14):
    FLOATS[f"sweet{_k}"] = ((.14 + float(_g.uniform(-.05, .05)), 1.22 + .010 * _k, -.20 + float(_g.uniform(-.04, .04))), (float(_g.uniform(-.55, .40)), float(_g.uniform(-.25, .78))), float(_g.uniform(.80, 1.75)), tuple(float(v) for v in _g.uniform(-220, 220, 3)))


def floating(t, t0=.9, late=None):
    """{part: (pos, rot)} of the hat, the sweets, the cone and its scoop t seconds after the front car stood on the crest. They sit in the front car until t0, then stay behind while the car falls away
    under them: they rise off the seat, drift apart and turn slowly. late = {name: seconds later}; the scoop leaves its cone .25 s after the cone by itself"""
    late = {"scoop": .25, "cone": .05, "sweets": .05, **{f"sweet{k}": .12 + .035 * k for k in range(14)}, **(late or {})}
    s = coast(t)
    _, r = run(s)
    out = {}
    for k, (p, dr, up, sp) in FLOATS.items():
        q = max(0.0, t - t0 - late.get(k, 0))
        e = q * q / (q + .35)                                     # starts softly
        if k == "scoop" and q == 0:                               # still on the cone
            c = out["cone"]
            m = trs(c[0], c[1]) @ [0, .118, 0, 1]
            out[k] = (tuple(round(float(v), 4) for v in m[:3]), c[1])
            continue
        w = np.array(on_car(s, (p[0] + dr[0] * e, p[1] + up * .35 * e, p[2] + dr[1] * e))) + [0, up * .65 * e, 0]
        lean = 1 - math.exp(-e * 1.2)                             # upright things no longer follow the tilt of the car
        out[k] = (tuple(round(float(v), 4) for v in w), (round(sp[0] * e, 2), round(r[1] + sp[1] * e, 2), round(r[2] * (1 - lean) + sp[2] * e, 2)))
    return out


def things(S):
    """all the floating things, parked out of sight at y = -60"""
    hat(S)
    bag(S)
    cone(S)
    scoop(S)
    for k in range(14):
        S.node(f"sweet{k}", (0, -60, 0))
        _sweet(S, f"sweet{k}", k)


# ---------------------------------------------------------------- the funfair
def _two(m):
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _gores(prof, n, seg=None, two=False):
    """a turned shape for the striped cloths: n stripes round it (every picture holds two)"""
    p = np.asarray(prof, float)
    m = lathe(p, seg or n * 2)
    m.uv = np.stack([m.uv[:, 0] / (max(p[:, 0].max(), .01) * 2 * PI) * n / 2, m.uv[:, 1] * .2], 1)
    return _two(m) if two else m


def _scallop(r, y, h, n, k=6):
    """hanging edge of a round roof: n rounded tongues"""
    a = np.linspace(0, 2 * PI, n * k + 1)
    d = h * (.45 + .55 * np.abs(np.sin(a * n / 2)) ** .6)
    V = np.stack([np.stack([np.cos(a) * q, w, -np.sin(a) * q], 1) for q, w in ((r, a * 0 + y), (r + .02, y - d))])
    m = sheet(V)
    m.uv = np.stack([np.tile(a / (2 * PI) * n / 2, 2), np.repeat([0, .3], len(a))], 1)
    return _two(m)


def _gem(r, low=True):
    """the smallest round lump: eight faces (four when only seen from above), for flowers and leaves far away"""
    v = np.array([(1, 0, 0), (0, 0, -1), (-1, 0, 0), (0, 0, 1), (0, 1, 0), (0, -1, 0)], float) * r
    return Mesh(v, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]][:8 if low else 4], v / r)


def _bx(w, h, d, base=True):
    return box(w, h, d, 0, base)


def _pennant(R, at, h=1.6, mat="rc_redm", L=.9, part=None):
    x, y, z = at
    R.add(tube([(x, y, z), (x, y + h, z)], .035, 5), "rc_creamm", part=part)
    R.add(sphere(.08, 7, 5), "rc_gold", (x, y + h + .05, z), part=part)
    q = np.linspace(0, 1, 6)
    H_ = .52 * (1 - q)
    c = np.stack([x + .03 + q * L, y + h - .32 - q * .08, z + .09 * np.sin(q * 6)], 1)
    V = np.stack([c + np.c_[q * 0, H_ / 2, q * 0 + .012], c - np.c_[q * 0, H_ / 2, q * 0 - .012]])
    m = sheet(V)
    m2 = Mesh(m.v - [0, 0, .024], m.i[:, ::-1], -m.n, m.uv)
    if m.n[0, 2] < 0:
        m, m2 = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), Mesh(m2.v, m2.i[:, ::-1], -m2.n, m2.uv)
    R.add(m + m2, mat, part=part)


def helter(S, at, yaw=0):
    """helter-skelter: a striped wooden lighthouse 14.5 m high with a slide winding two and a half times round it"""
    R = W.Rec()
    r = lambda y: 2.55 - .085 * y
    R.add(_gores([(r(0) + .25, 0), (r(.5) + .25, .5), (r(.55), .55), (r(4), 4), (r(8), 8), (r(10.6), 10.6)], 16, 32), "rc_st_red")
    for y in (.55, 3.0, 5.6, 8.2, 10.45):
        R.add(lathe([(r(y) + .02, y - .10), (r(y) + .10, y - .07), (r(y) + .10, y + .07), (r(y) + .02, y + .10)], 32), "rc_gold")
    R.add(lathe([(1.7, 10.5), (2.45, 10.72), (2.5, 10.9), (.3, 10.9)], 32), "rc_creamm")                         # balcony
    a = np.arange(14) * 2 * PI / 14
    R.add(many(_bx(.07, .9, .07), [((math.cos(k) * 2.36, 10.9, math.sin(k) * 2.36), (0, -math.degrees(k), 0), 1) for k in a]), "rc_blue")
    for y in (11.35, 11.8):
        R.add(W.torus(2.36, .045, 28, 5), "rc_gold" if y > 11.5 else "rc_blue", (0, y, 0), (90, 0, 0))
    R.add(cyl(1.15, 2.5, seg=16), "rc_creamm", (0, 10.9, 0))
    R.add(many(_bx(.12, 2.5, .12), [((math.cos(k) * 1.62, 10.9, math.sin(k) * 1.62), (0, -math.degrees(k), 0), 1) for k in np.arange(8) * PI / 4]), "rc_redm")
    R.add(_gores([(2.25, 13.25), (1.5, 13.75), (.75, 14.6), (.12, 15.6), (.001, 15.7)], 16, 32, True), "rc_st_blue")
    R.add(_scallop(2.25, 13.27, .38, 16), "rc_st_blue")
    R.add(sphere(.24, 12, 8), "rc_gold", (0, 15.75, 0))
    _pennant(R, (0, 15.8, 0), 2.1, "rc_redm", 1.5)
    t = np.linspace(0, 1, 92)                                     # the slide
    ang = PI / 2 + t * 2 * PI * 2.55
    y = 10.5 * (1 - t) ** 1.02 + .55
    base = np.array([r(v) for v in np.minimum(y, 10.6)])

    def turn_(r0, y0, r1, y1):
        c = [np.stack([np.cos(ang) * (base + p), y + q, -np.sin(ang) * (base + p)], 1) for p, q in ((r0, y0), (r1, y0), (r1, y1), (r0, y1), (r0, y0))]
        m = sheet(np.stack(c, 1))
        mid = (c[0] + c[2]) / 2
        f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
        o = m.v[m.i].mean(1) - np.repeat(mid[None, :-1], 1, 0).reshape(-1, 3)[np.tile(np.repeat(np.arange(91), 4), 2)]
        return (m if np.sum(f * o) > 0 else Mesh(m.v, m.i[:, ::-1])).flat()
    R.add(turn_(.0, -.10, 1.05, .0), "rc_yellow")
    R.add(turn_(1.0, -.16, 1.09, .42), "rc_blue")
    R.add(turn_(.97, .40, 1.12, .47), "rc_creamm")
    k = np.arange(4, 91, 4)
    R.add(beams(np.stack([np.cos(ang[k]) * (base[k] - .05), y[k] - 1.0, -np.sin(ang[k]) * (base[k] - .05)], 1), np.stack([np.cos(ang[k]) * (base[k] + 1.0), y[k] - .12, -np.sin(ang[k]) * (base[k] + 1.0)], 1), .09, .09, cut=0), "rc_creamm")
    R.add(box(1.15, 2.2, .3, .05), "rc_blue", (0, .4, r(1) - .05))              # door, windows, mats
    R.add(box(1.4, .16, .5, .03), "rc_gold", (0, 2.62, r(2) - .05))
    for a_, y_ in ((-70, 5.0), (30, 6.6), (100, 8.9), (-20, 9.3)):
        q = math.radians(a_)
        rr = r(y_)
        R.add(cyl(.42, .16, seg=14).move((0, 0, rr - .10), (90, 0, 0)).move((0, y_, 0), (0, a_, 0)), "rc_gold")
        R.add(cyl(.30, .18, seg=14).move((0, 0, rr - .08), (90, 0, 0)).move((0, y_, 0), (0, a_, 0)), "rc_glass")
    W.put(S, R, at, yaw, None)


def _beast(ears=.10, leap=0.0, neck=.78):
    """a horse (or with long ears a donkey) 1.5 m long standing on y = 0, nose to +x; leap = legs drawn up as on a merry-go-round"""
    q = [tube([(-.62, .98, 0), (-.50, 1.02, 0), (-.25, .98, 0), (.05, .95, 0), (.30, 1.00, 0), (.46, 1.05, 0), (.52, 1.05, 0)], [.06, .20, .235, .22, .235, .20, .08], 9),
         tube([(.36, 1.06, 0), (.52, 1.28, 0), (.64, 1.28 + neck * .42, 0)], [.18, .13, .10], 7), tube([(.56, 1.34 + neck * .40, 0), (.70, 1.32 + neck * .38, 0), (.90, 1.15 + neck * .36, 0), (.96, 1.10 + neck * .36, 0)], [.09, .115, .075, .055], 7)]
    for x, z, sg in ((.36, .12, 1), (.36, -.12, 1), (-.44, .12, -1), (-.44, -.12, -1)):
        f = leap * (1 if z > 0 else .7)
        q.append(tube([(x, .92, z), (x + f * .30 * sg, .52 + f * .14, z), (x + f * (.10 if sg > 0 else -.52), .06 + f * .22, z), (x + f * (.14 if sg > 0 else -.56) + .02, .0 + f * .20, z)], [.105, .062, .045, .06], 5))
    for z in (-1, 1):
        q.append(tube([(.62, 1.42 + neck * .40, z * .05), (.60 - ears * .3, 1.44 + neck * .40 + ears, z * .09)], [.035, .008], 4))
    return W.join(q)


def _mane():
    return W.join([tube([(.30, 1.22, 0), (.44, 1.42, 0), (.56, 1.70, 0), (.66, 1.74, 0)], [.05, .075, .07, .03], 5), tube([(-.60, 1.05, 0), (-.74, .98, 0), (-.80, .66, 0), (-.78, .48, 0)], [.05, .07, .06, .01], 5)])


def carousel(S, at, yaw=0, node="carousel"):
    """merry-go-round, 11.6 m wide, 8 m high; part `carousel` turns on y (platform, horses, roof)"""
    B = W.Rec()
    for k, (r, y) in enumerate(((6.1, 0), (5.8, .22))):
        B.add(cyl(r, .22, seg=32), ("rc_creamm", "rc_redm")[k], (0, y, 0))
    W.put(S, B, at, yaw, None)
    S.node(node, at, (0, yaw, 0))
    A = lambda m, mat, *q, **k: S.add(m, mat, *q, node=node, **k)
    A(cyl(5.55, .14, seg=36), "rc_deck", (0, .46, 0))
    A(W.torus(5.55, .05, 36, 5), "rc_gold", (0, .60, 0), (90, 0, 0))
    A(_gores([(1.55, .6), (1.55, 1.2), (1.35, 1.3), (1.35, 3.6), (1.7, 4.3), (1.7, 4.9)], 12, 24), "rc_st_gold")
    A(many(cyl(.34, .06, seg=12), [((math.cos(a) * 1.33, 2.4, -math.sin(a) * 1.33), (0, math.degrees(a), -90), 1) for a in np.arange(8) * PI / 4]), "rc_glass")
    A(_gores([(5.75, 4.85), (4.2, 5.55), (2.4, 6.45), (1.0, 7.35), (.75, 7.6)], 20, 40, True), "rc_st_red")
    A(lathe([(.72, 7.5), (.80, 7.6), (.72, 8.1), (.95, 8.2), (.6, 8.6), (.12, 9.1), (.001, 9.15)], 16), "rc_gold")
    R = W.Rec()
    _pennant(R, (0, 9.1, 0), 1.6, "rc_blue", 1.2)
    n = 16
    for k in range(n):
        a = (k + .5) * 2 * PI / n
        d = math.degrees(a)
        w = 2 * 5.75 * math.sin(PI / n) * 1.01
        P = lambda m, mat: R.add(m.move((5.72, 0, 0), (0, 90, 0)).move(rot=(0, d, 0)), mat)
        P(box(w, .85, .10, .02).move((0, 4.35, 0)), "rc_redm" if k % 2 else "rc_creamm")
        P(box(w, .10, .16, .02).move((0, 5.16, 0)), "rc_gold")
        P(cyl(.27, .05, seg=14).move((0, 4.80, .05), (90, 0, 0)), "rc_gold")
        P(cyl(.20, .07, seg=14).move((0, 4.80, .05), (90, 0, 0)), "rc_glass" if k % 2 else "rc_blue")
        t = np.linspace(-1, 1, 9)
        P(sheet(np.stack([np.stack([t * w / 2, 0 * t + 4.36, 0 * t + .055], 1), np.stack([t * w / 2, 4.24 - .20 * np.sqrt(1 - t * t), 0 * t + .055], 1)])).outward((0, 4.3, -9)), "rc_gold")
    for m, mat, _, _ in R.p:
        S.add(m, mat, node=node)
    a = np.arange(48) * 2 * PI / 48
    S.scatter(sphere(.055, 6, 4), "rc_bulb", np.stack([np.cos(a) * 5.86, a * 0 + 4.36, -np.sin(a) * 5.86], 1), node=node, shadow=False)
    hz, mn = _beast(.10, .9), _mane()
    col = [lin(c) for c in ("#fffaf0", "#f7e2bd", "#3a3338", "#d9b48a", "#fffaf0", "#b9c0c8", "#8d5637", "#fff2dc")]
    pts, rot, sc = [], [], []
    for r, m, up in ((4.75, 9, 0), (3.25, 7, 1)):
        for k in range(m):
            b = k * 2 * PI / m + up * .3
            pts.append((math.cos(b) * r, .72 + .35 * (.5 + .5 * math.sin(k * 2.4 + up)), -math.sin(b) * r))
            rot.append((0, math.degrees(b) + 90, 0))
            sc.append(.86)
    pts, rot = np.array(pts), np.array(rot)
    j = np.arange(len(pts))
    S.scatter(hz, "rc_tintg", pts, rot=rot, scale=.86, color=np.array([col[k % 8] for k in j]), node=node)
    S.scatter(mn, "rc_tint", pts, rot=rot, scale=.86, color=np.array([lin(("#c98a3c", "#6d3a22", "#f2e6cf")[k % 3]) for k in j]), node=node)
    sad = W.join([sphere(1, 9, 5).move((-.10, 1.17, 0), (0, 0, 0), (.26, .07, .20)), W.torus(.238, .022, 14, 4).move((-.10, .97, 0), (0, 90, 0))])
    S.scatter(sad, "rc_tint", pts, rot=rot, scale=.86, color=np.array([lin(("#d8301f", "#2468b4", "#e9a81e", "#1f8f62")[k % 4]) for k in j]), node=node)
    S.scatter(cyl(.035, 4.3, seg=6), "rc_brass", pts * [1, 0, 1] + [0, .6, 0], node=node)


def bigwheel(S, at, yaw=0, node="wheel", R=9.6, hub=12.6, n=12):
    """big wheel with 12 gondolas. Part `wheel` turns on z; the gondolas gond0 .. gond11 hang on it and must turn by the same angle the other way (see turning)"""
    B = W.Rec()
    for z in (-1.75, 1.75):
        for x in (-5.2, 5.2):
            B.add(beams([(x, 0, z * 1.35)], [(math.copysign(.18, x), hub, z)], .34, .34, (0, 0, 1), .03), "rc_white")
            for k in range(1, 5):
                y = hub * k / 5.4
                xx = x + (math.copysign(.18, x) - x) * y / hub
                if x > 0:
                    B.add(beams([(-xx, y, z * (1.35 - .35 * y / hub))], [(xx, y, z * (1.35 - .35 * y / hub))], .10, .20, (0, 1, 0), 0), "rc_white2")
            B.add(box(.9, .5, .9, .04), "rc_conc", (x, 0, z * 1.35))
        for k in range(3):
            y0, y1 = hub * (.2 + k) / 4.2, hub * (1.1 + k) / 4.2
            f = lambda y: 5.2 - 5.02 * y / hub
            g = lambda y: z * (1.35 - .35 * y / hub)
            B.add(beams([(-f(y0), y0, g(y0)), (f(y0), y0, g(y0))], [(f(y1), y1, g(y1)), (-f(y1), y1, g(y1))], .07, .14, (0, 0, 1), 0), "rc_white3")
        B.add(box(.7, .5, .3, .04), "rc_redm", (0, hub - .25, z))
    B.add(box(8.5, .5, 5.2, .04), "rc_redwood", (0, 0, 0))
    B.add(box(2.4, 2.2, 1.6, .05), "rc_greenwood", (4.6, .5, 2.6))
    B.add(_gores([(1.9, 2.7), (.2, 3.5), (.001, 3.52)], 8, 16, True), "rc_st_red", (4.6, 0, 2.6))
    W.put(S, B, at, yaw, None)
    M = trs(at, (0, yaw, 0))
    S.node(node, tuple((M @ [0, hub, 0, 1])[:3]), (0, yaw, 0))
    A = lambda m, mat, **k: S.add(m, mat, node=node, **k)
    a = np.arange(n) * 2 * PI / n
    for z in (-1.15, 1.15):
        A(W.torus(R, .10, 48, 5).move((0, 0, z)), "rc_white")
        A(W.torus(R * .62, .07, 36, 4).move((0, 0, z)), "rc_redm")
        A(W.torus(R * .22, .07, 20, 4).move((0, 0, z)), "rc_redm")
        c = np.stack([np.cos(a), np.sin(a), a * 0], 1)
        A(beams(c * .5 + [0, 0, z * .55], c * R + [0, 0, z], .10, .13, (0, 0, 1), 0), "rc_white")
        b = a + PI / n
        d = np.stack([np.cos(b), np.sin(b), b * 0], 1)
        for sg in (-1, 1):
            e = np.stack([np.cos(b + sg * PI / n), np.sin(b + sg * PI / n), b * 0], 1)
            A(beams(d * R * .62 + [0, 0, z], e * R + [0, 0, z], .05, .07, (0, 0, 1), 0), "rc_blue")
        A(cyl(.75, .22, seg=20).move((0, 0, z * .55 - .11), (90, 0, 0)), "rc_gold")
        q = np.arange(48) * 2 * PI / 48
        S.scatter(sphere(.085, 6, 4), "rc_bulb", np.stack([np.cos(q) * R, np.sin(q) * R, q * 0 + z + math.copysign(.12, z)], 1), node=node, shadow=False)
    A(cyl(.26, 3.9, seg=14).move((0, 0, -1.95), (90, 0, 0)), "rc_iron")
    c = np.stack([np.cos(a), np.sin(a), a * 0], 1)
    A(beams(c * R - [0, 0, 1.2], c * R + [0, 0, 1.2], .12, .12, (0, 1, 0), 0), "rc_iron")
    A(beams(c * R * .62 - [0, 0, 1.15], c * R * .62 + [0, 0, 1.15], .08, .08, (0, 1, 0), 0), "rc_white")
    for k in range(n):
        g = S.node(f"gond{k}", tuple(c[k] * R), (0, 0, 0), parent=node)
        col = ("rc_red", "rc_blue", "rc_yellow", "rc_teal")[k % 4]
        G1 = lambda m, mat, **q: S.add(m, mat, node=g, **q)
        G1(lathe([(.30, -2.05), (.62, -1.95), (.82, -1.55), (.86, -1.18), (.80, -1.16), (.76, -1.5), (.001, -1.7)], 14), col)
        G1(W.torus(.84, .045, 16, 5).move((0, -1.16, 0), (90, 0, 0)), "rc_gold")
        G1(beams([(x, -1.2, z) for x, z in ((-.7, 0), (.7, 0), (0, -.7), (0, .7))], [(x, -.12, z) for x, z in ((-.7, 0), (.7, 0), (0, -.7), (0, .7))], .05, .05, cut=0), "rc_creamm")
        G1(_gores([(1.05, -.20), (.6, .02), (.10, .22), (.001, .24)], 8, 16, True), ("rc_st_red", "rc_st_blue", "rc_st_gold", "rc_st_green")[k % 4])
    return dict(hub=tuple(S.nodes[node]["at"]), R=R)


def swingboats(S, at, yaw=0, n=3):
    """n swing boats side by side in one striped frame; parts swing0 .. (rot z, -38 .. 38)"""
    B = W.Rec()
    w = 1.9
    H_ = 5.0
    for k in range(n + 1):
        z = (k - n / 2) * w
        B.add(beams([(-1.7, 0, z), (1.7, 0, z)], [(-.05, H_, z), (.05, H_, z)], .15, .15, (0, 0, 1), .01), "rc_white")
        B.add(beams([(-1.15, 1.7, z)], [(1.15, 1.7, z)], .07, .15, (0, 1, 0), 0), "rc_redwood")
    B.add(beams([(0, H_, -n / 2 * w - .3)], [(0, H_, n / 2 * w + .3)], .2, .24, (0, 1, 0), .02), "rc_redwood")
    t = np.linspace(-n / 2 * w - .3, n / 2 * w + .3, 13)
    roof = sheet(np.stack([np.stack([t * 0 + x, t * 0 + y, t], 1) for x, y in ((-1.5, 5.15), (-.75, 5.65), (0, 5.95), (.75, 5.65), (1.5, 5.15))])).outward((0, 0, 0))
    roof.uv = np.stack([roof.v[:, 2] * 1.1, roof.v[:, 0]], 1)
    B.add(_two(roof), "rc_st_green")
    for z in (-n / 2 * w - .3, n / 2 * w + .3):
        _pennant(B, (0, 5.9, z), 1.2, "rc_yellow", .8)
    W.put(S, B, at, yaw, None)
    M = trs(at, (0, yaw, 0))
    for k in range(n):
        g = S.node(f"swing{k}", tuple((M @ [0, H_ - .15, (k - (n - 1) / 2) * w, 1])[:3]), (0, yaw, (24, -17, 30)[k % 3]))
        u = np.linspace(-1, 1, 15)
        hw = .52 * (1 - np.abs(u) ** 2.6) + .02
        yb, yt = -3.95 + .75 * np.abs(u) ** 2.4, -3.15 + .55 * np.abs(u) ** 2.2
        rows = [np.stack([u * 1.55 * f, yb + (yt - yb) * v, hw * g_ * 1], 1) for f, v, g_ in ((1.04, 1, -1), (1.0, .55, -.98), (.93, .15, -.72), (.88, 0, 0), (.93, .15, .72), (1.0, .55, .98), (1.04, 1, 1))]
        hull = sheet(np.array(rows)).outward((0, -3.2, 0))
        S.add(hull, ("rc_red", "rc_blue", "rc_yellow")[k % 3], node=g)
        S.add(Mesh(hull.v * [.97, 1, .93] + [0, .04, 0], hull.i[:, ::-1], -hull.n), "rc_creamm", node=g)
        for r_ in (rows[0], rows[-1]):
            S.add(tube(r_, .045, 5), "rc_gold", node=g)
        S.add(beams([(-1.15, -3.0, -.3), (-1.15, -3.0, .3), (1.15, -3.0, -.3), (1.15, -3.0, .3)], [(0, 0, -.25), (0, 0, .25), (0, 0, -.25), (0, 0, .25)], .055, .055, (0, 0, 1), 0), "rc_creamm", node=g)
        S.add(many(_bx(.35, .06, .8), [((-.85, -3.35, 0), (0, 0, 0), 1), ((.85, -3.35, 0), (0, 0, 0), 1)]), "rc_deck", node=g)


def tent(R, at, r=6.0, h=3.0, top=7.5, stripe="rc_st_red", n=20, flag_="rc_blue"):
    """round marquee with a sagging striped roof, a scalloped edge, guy ropes and an open front"""
    x, y, z = at
    T0 = lambda m, mat: R.add(m, mat, (x, y, z))
    wall = lathe([(r * .97, 0), (r * .97, h)], 40, arc=322)
    wall.uv = np.stack([wall.uv[:, 0] / (r * .97 * 2 * PI) * n / 2, wall.uv[:, 1] * .2], 1)
    T0(_two(wall).move(rot=(0, -71, 0)), stripe)
    s = np.linspace(0, 1, 8)
    T0(_gores(np.c_[r * 1.06 * (1 - s) + .12 * s, h + (top - h) * (.62 * s + .38 * s ** 2.6)], n, 40, True), stripe)
    T0(_scallop(r * 1.06, h + .02, .5, n), stripe)
    T0(lathe([(.30, top - .15), (.34, top), (.12, top + .4), (.001, top + .45)], 10), "rc_gold")
    _pennant(R, (x, y + top + .3, z), 1.7, flag_, 1.3)
    a = np.arange(n // 2) * 4 * PI / n
    T0(many(tube([(0, 0, 0), (1.9, -h, 0)], .018, 3), [((math.cos(b) * r * 1.05, h, -math.sin(b) * r * 1.05), (0, math.degrees(b), 0), 1) for b in a]), "rc_creamm")
    T0(many(_bx(.09, .45, .09), [((math.cos(b) * (r * 1.05 + 1.85), 0, -math.sin(b) * (r * 1.05 + 1.85)), (0, 0, 14), 1) for b in a]), "rc_deck")


def stall(R, at, yaw, stripe, seed=1, w=3.6):
    """open stall with a striped pitched roof, a panelled counter, shelves of prizes and a name board"""
    r = np.random.default_rng(seed)
    M = trs(at, (0, yaw, 0))
    A = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0): R.add(m.move(p, q), mat, at, (0, yaw, 0))
    d = 2.6
    A(many(_bx(.12, 2.75, .12), [((sx * w / 2, 0, sz * d / 2), (0, 0, 0), 1) for sx in (-1, 1) for sz in (-1, 1)]), "rc_white")
    A(_bx(w + .1, 1.0, .5), "rc_redwood" if seed % 2 else "rc_greenwood", (0, 0, d / 2 - .1))
    A(box(w + .3, .08, .75, .02), "rc_creamm", (0, 1.0, d / 2 - .05))
    k = max(3, int(w / .75))
    A(many(_bx(w / k - .14, .62, .05), [(((i + .5 - k / 2) * w / k, .19, d / 2 + .15), (0, 0, 0), 1) for i in range(k)]), "rc_creamm")
    A(_bx(w, 2.7, .08), ("rc_redwood", "rc_blue", "rc_greenwood")[seed % 3], (0, 0, -d / 2))
    n = 5                                                        # the back is seen from the ride: skirting, battens and a row of cream lozenges
    A(many(_bx(.09, 2.2, .05), [(((i - n / 2) * w / n, .42, -d / 2 - .06), (0, 0, 0), 1) for i in range(n + 1)]), "rc_creamm")
    A(many(_bx(w + .06, .16, .07), [((0, y, -d / 2 - .06), (0, 0, 0), 1) for y in (.30, 2.46)]), "rc_creamm")
    A(_bx(w + .04, .30, .05), "rc_navy", (0, 0, -d / 2 - .05))
    A(many(_bx(.30, .30, .05).move((0, -.15, 0)), [(((i + .5 - n / 2) * w / n, 1.45, -d / 2 - .05), (0, 0, 45), (.9, 1, 1)) for i in range(n)]), "rc_yellow")
    for sx in (-1, 1):
        A(_bx(.06, 2.3, d), "rc_creamm", (sx * w / 2, .4, 0))
        A(many(_bx(.05, 1.9, .16), [((sx * (w / 2 + .04), .5, z), (0, 0, 0), 1) for z in (-.9, -.3, .3, .9)]), ("rc_redm", "rc_blue", "rc_green")[seed % 3])
    A(many(_bx(w - .1, .06, .42), [((0, y, -d / 2 + .28), (0, 0, 0), 1) for y in (1.15, 1.7, 2.2)]), "rc_white2")
    t = np.linspace(-w / 2 - .35, w / 2 + .35, 7)
    roof = sheet(np.stack([np.stack([t, t * 0 + y, t * 0 + z], 1) for z, y in ((-d / 2 - .3, 2.62), (0, 3.65), (d / 2 + .75, 2.52))])).outward((0, 0, 0))
    roof.uv = np.stack([roof.v[:, 0] * 1.15, roof.v[:, 2]], 1)
    A(_two(roof), stripe)
    t = np.linspace(-w / 2 - .35, w / 2 + .35, int(w * 1.15) * 12 + 1)
    val = sheet(np.stack([np.stack([t, t * 0 + 2.53, t * 0 + d / 2 + .75], 1), np.stack([t, 2.36 - .16 * np.abs(np.sin((t + w / 2 + .35) * PI * 2.3)), t * 0 + d / 2 + .77], 1)]))
    val.uv = np.stack([val.v[:, 0] * 1.15, val.v[:, 1]], 1)
    A(_two(val), stripe)
    A(box(w * .72, .62, .10, .02), "rc_gold", (0, 3.0, d / 2 + .52))
    A(box(w * .72 - .16, .46, .12, .02), "rc_redm" if seed % 2 else "rc_blue", (0, 3.08, d / 2 + .53))
    A(many(_bx(.17, .20, .05), [((x, 3.21, d / 2 + .61), (0, 0, 0), 1) for x in np.linspace(-w * .27, w * .27, 7)]), "rc_creamm")
    n = int(w * 7)
    P = np.stack([r.uniform(-w / 2 + .2, w / 2 - .2, n), np.array([1.21, 1.76, 2.26])[r.integers(0, 3, n)] + .12, r.uniform(-.1, .1, n) - d / 2 + .28], 1)
    for i, mat in enumerate(("rc_yellow", "rc_pink", "rc_teal", "rc_redm")):
        q = np.arange(n) % 4 == i
        A(many(sphere(.13, 6, 4) if i % 2 else cyl(.10, .24, seg=6).move((0, -.12, 0)), [(p, (0, 0, 0), 1) for p in P[q]]), mat)


def dolls(S, P, yaw, seed=1, up=None):
    """distant holiday people as small solid rounded dolls, 1.6 m tall: P n x 3 places, yaw n degrees. Only for places more than 20 m from the camera"""
    r = np.random.default_rng(seed)
    P, yaw = np.asarray(P, float), np.asarray(yaw, float)
    n = len(P)
    f = r.uniform(.86, 1.10, n)
    child = r.random(n) < .22
    f = np.where(child, f * .68, f)
    rot = np.stack([yaw * 0, yaw, yaw * 0], 1)
    girl = r.random(n) < .5
    tops = np.array([lin(c) for c in ("#e2453a", "#f4c33c", "#3b86c9", "#fff4e0", "#2f9a72", "#ef8fa6", "#6d5a9c", "#f4efe2", "#8fc5dc", "#d9762c", "#3d4a6b", "#ffffff")])
    low = np.array([lin(c) for c in ("#3d3f55", "#7b6a55", "#c9b48c", "#efe6d2", "#54606c", "#8b4a36")])
    top = tops[r.integers(0, len(tops), n)]
    a = lathe([(.14, .56), (.20, .80), (.235, 1.02), (.001, 1.19)], 7)
    arms = W.join([tube([(0, 1.08, z * .20), (.05, .86, z * .30), (.13, .72, z * .25)], [.07, .055, .06], 3, False) for z in (-1, 1)])
    legs = W.join([tube([(0, .62, z * .09), (.02 * z, .0, z * .10)], [.095, .075], 5) for z in (-1, 1)])
    skirt = lathe([(.30, .26), (.24, .55), (.17, .80)], 7) + tube([(0, .32, .08), (0, 0, .08)], .055, 4) + tube([(0, .32, -.08), (0, 0, -.08)], .055, 4)
    head = sphere(.205, 7, 4).move((0, 1.375, 0))
    S.scatter(W.join([a, arms]), "rc_tint", P, rot=rot, scale=f, color=top)
    S.scatter(legs, "rc_tint", P[~girl], rot=rot[~girl], scale=f[~girl], color=low[r.integers(0, len(low), n)][~girl])
    S.scatter(skirt, "rc_tint", P[girl], rot=rot[girl], scale=f[girl], color=(top * .9 + .06)[girl])
    S.scatter(head, "rc_skin", P, rot=rot, scale=f, color=np.repeat(r.uniform(.86, 1.05, (n, 1)), 3, 1))
    k = r.integers(0, 4, n)
    straw = lathe([(.30, 1.44), (.31, 1.46), (.19, 1.48), (.17, 1.60), (.001, 1.61)], 9)
    bowl = lathe([(.235, 1.42), (.20, 1.50), (.13, 1.585), (.001, 1.61)], 8)
    S.scatter(straw, "rc_tint", P[k < 2], rot=rot[k < 2], scale=f[k < 2], color=np.array([lin(c) for c in ("#f0d48a", "#fff3d8", "#e9c471")])[r.integers(0, 3, n)][k < 2])
    S.scatter(bowl, "rc_tint", P[k >= 2], rot=rot[k >= 2], scale=f[k >= 2], color=np.array([lin(c) for c in ("#6b4326", "#33262a", "#c98a3c", "#a5532c", "#d8433a")])[r.integers(0, 5, n)][k >= 2])


# ---------------------------------------------------------------- the shore, the town, the sky
PROM, BEACH, TIDE = 57.0, 65.5, 88.0                              # metres from the crest to the promenade, the beach wall and the water's edge
PIER_A = -45.0


def _wave(a):
    """how far the water's edge swings in and out along the beach"""
    a = np.asarray(a, float)
    return 1.6 * np.sin(a * .05 + 1) + .8 * np.sin(a * .13)


def _beach_y(d, a):
    k = np.clip((np.asarray(d, float) - BEACH) / (TIDE + _wave(a) - BEACH), 0, 2.2)
    return -1.05 + (SEA_Y + 1.05) * k ** 1.15 + .10 * (G.vn(np.asarray(a, float), np.asarray(d, float), 5.0, 4) - .5) * (k < 1)


def land(x, z):
    """height of the ground: 0 in the fair, .16 on the promenade, the falling beach below it"""
    d, a = _da(x, z)
    return np.where(d < PROM, 0.0, np.where(d < BEACH, .16, _beach_y(d, a)))


def _sheet_da(D, A_, y, uv=1.0):
    """a ground sheet over a grid in the shore frame"""
    d, a = np.meshgrid(D, A_, indexing="ij")
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    h = y(d, a) if callable(y) else d * 0 + y
    m = G._up(sheet(np.stack([c * a - s * d, h, -s * a - c * d], 2)))
    u, v = a.ravel(), d.ravel()
    m.uv = np.stack([u + 1.6 * np.sin(v * .13), v + 1.9 * np.sin(u * .11 + 1)], 1)
    return m


LAWNS = [((-26, -47), 7.5, 0), ((36, -28), 6.5, 1), ((42, -47.5), 7, 0), ((-2, -52), 5.5, 0), ((54, -26), 5, 1), ((18.5, -21.5), 3.9, 1), ((-10, -23.5), 2.6, 1)]      # (x, z), radius, with a flower bed


def grounds(S):
    """fair ground, grass, promenade, sand"""
    r = np.random.default_rng(31)
    G.mats(S)
    ST._need(S, "sand", "sandwet", "foam")
    gx = np.r_[-420, -300, -200, np.arange(-130, 131, 6.0), 200, 300, 420]
    lim = np.r_[-420., -300, -200, -140, np.arange(-100, PROM - 2, 6.0), PROM - .5]
    S.add(_sheet_da(lim, gx, lambda d, a: -.03 - 1.5 * np.clip((np.hypot(d, a) - 300) / 100, 0, 1)), "turf", shadow=False)
    # the trodden fair ground lies on the grass with a wandering edge
    n = 122
    x, z = np.meshgrid(np.linspace(-80, 84, n), np.linspace(-108, 34, n))
    d, a = _da(x, z)
    w = 5.0 * (G.vn(x, z, 7.0, 3) - .5) + 2.0 * (G.vn(x, z, 2.3, 5) - .5)
    f = np.maximum.reduce([np.abs(x) - 70 + w, d - PROM + .4, z - 9.5 + w * .5, -(z + 100)])
    for (cx, cz), q, _ in LAWNS:
        f = np.maximum(f, q + w * .55 - np.hypot(x - cx, (z - cz) * 1.25))
    f = np.maximum(f, 3.1 + .5 * w - np.abs(z))                   # rough grass under the timbers
    m = G._up(sheet(np.stack([x, x * 0 + .012, z], 2)))
    m = ST._cut(m, -f.ravel())[0]
    m.uv = m.v[:, [0, 2]] @ np.array([[.86, .51], [-.51, .86]])
    S.add(m, "rc_ground", shadow=False)
    from scipy.interpolate import RegularGridInterpolator
    fi = RegularGridInterpolator((z[:, 0], x[0]), f, bounds_error=False, fill_value=9)
    green = lambda px, pz: fi(np.stack([np.ravel(pz), np.ravel(px)], 1)).reshape(np.shape(px)) > .12
    k = 9000                                                      # tufts on the green, thicker along its edges
    px, pz = r.uniform(-78, 82, k), r.uniform(-96, 14, k)
    v = fi(np.stack([pz, px], 1))
    q = (v > .1) & (v < 9) & (_da(px, pz)[0] < PROM - 1) & (r.random(k) < np.where(v < 1.0, 1, .45))
    P = np.stack([px, px * 0, pz], 1)[q]
    ms = [G._clump(300 + j, 5, .20, .03, .07, .5, 2) for j in range(3)]
    for j, me in enumerate(ms):
        u = np.arange(len(P)) % 3 == j
        l = r.uniform(.8, 1.15, u.sum())
        S.scatter(me, "blade", P[u], rot=np.stack([l * 0, r.uniform(0, 360, u.sum()), l * 0], 1), scale=np.where(np.abs(P[u][:, 2]) < 4, 2.3, 1.5) * r.uniform(.8, 1.3, u.sum()), color=np.stack([l * 1.05, l, l * .8], 1), shadow=False)
    # promenade
    S.add(_sheet_da(np.array([PROM, BEACH - .5]), np.arange(-200, 201, 8.0), .16), "rc_paving", shadow=False)
    S.add(_sheet_da(np.arange(BEACH, TIDE + 14, 1.6), np.r_[np.arange(-260, -150, 10.), np.arange(-150, 151, 3.0), np.arange(160, 270, 10.)], _beach_y), "aq_sand", shadow=False)
    R = W.Rec()
    for a0 in np.arange(-200, 200, 20.0):
        R.add(box(20, .34, .5, .03), "rc_conc", (a0 + 10, -.02, -(BEACH - .25)))
        R.add(_bx(20, 1.5, .4), "rc_wall", (a0 + 10, -1.46, -(BEACH - .30)))
        R.add(_bx(20, .30, .3), "rc_conc", (a0 + 10, -.12, -(PROM - .05)))
    W.put(S, R, (0, 0, 0), YAW, None)
    return green


def _along(P, yaw=0.0):
    """points (a, y, d) of the shore frame -> places in the world and their turn"""
    P = np.asarray(P, float).reshape(-1, 3)
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    a, y, d = P.T
    return np.stack([c * a - s * d, y, -s * a - c * d], 1), np.stack([a * 0, np.broadcast_to(np.asarray(yaw, float), len(a)) + YAW, a * 0], 1)


def seafront(S):
    """railing, lamps, benches, flower beds, bathing huts, deck chairs, sunshades, donkeys on the beach"""
    r = np.random.default_rng(41)
    gap = lambda a: np.abs(a - PIER_A) > 4.6
    a = np.arange(-160, 161, 2.0)
    a = a[gap(a)]
    P, rot = _along(np.c_[a, a * 0 + .30, a * 0 + BEACH - .28])
    S.scatter(lathe([(.075, 0), (.045, .10), (.045, .95), (.03, 1.12), (.001, 1.14)], 5), "rc_creamm", P)
    R = W.Rec()
    for y in (.62, .95, 1.24):
        for a0, a1 in ((-160, PIER_A - 5), (PIER_A + 5, 160)):
            R.add(beams([(a0, y, -(BEACH - .28))], [(a1, y, -(BEACH - .28))], .05, .05, cut=0), "rc_teal" if y > 1 else "rc_creamm")
    W.put(S, R, (0, 0, 0), YAW, None)
    a = np.arange(-154, 160, 11.0)
    a = a[gap(a)]
    P, rot = _along(np.c_[a, a * 0 + .16, a * 0 + PROM + 1.4])
    post = lathe([(.20, 0), (.20, .25), (.11, .40), (.075, .8), (.06, 3.4), (.10, 3.5), (.05, 3.65)], 8) + tube([(-.62, 3.75, 0), (-.40, 3.58, 0), (0, 3.62, 0), (.40, 3.58, 0), (.62, 3.75, 0)], .035, 5)
    S.scatter(post, "rc_navy", P, rot=rot)
    S.scatter(many(sphere(.20, 6, 5), [((x, y, 0), (0, 0, 0), 1) for x, y in ((-.62, 3.98), (.62, 3.98))]), "rc_lens", P, rot=rot)
    a2 = np.arange(-150, 150, 11.0)
    P, rot = _along(np.c_[a2, a2 * 0 + .16, a2 * 0 + PROM + 4.6])
    S.scatter(many(_bx(1.8, .05, .10), [((0, .44, z), (0, 0, 0), 1) for z in (-.2, -.05, .1)] + [((0, .6 + .16 * k, .22 + .03 * k), (0, 0, 0), 1) for k in range(2)]) + many(_bx(.06, .5, .5), [((-.8, 0, 0), (0, 0, 0), 1), ((.8, 0, 0), (0, 0, 0), 1)]), "rc_green", P, rot=rot)
    # flower beds between the lamps
    a3 = np.arange(-148.5, 150, 11.0)
    a3 = a3[gap(a3)]
    P, rot = _along(np.c_[a3, a3 * 0 + .16, a3 * 0 + PROM + 1.4])
    S.scatter(box(5.2, .26, 1.3, .03), "rc_conc", P, rot=rot)
    fa = np.repeat(a3, 34) + r.uniform(-2.45, 2.45, 34 * len(a3))
    fd = PROM + 1.4 + r.uniform(-.55, .55, len(fa))
    P, _ = _along(np.c_[fa, fa * 0 + .44, fd])
    S.scatter(_gem(.17, False), "rc_leafs", P + [0, .02, 0], rot=np.stack([fa * 0, fa * 77 % 90, fa * 0], 1), scale=r.uniform(.8, 1.5, len(P)), shadow=False)
    i = r.random(len(P)) < .7
    cols = np.array([lin(c) for c in ("#e8362a", "#ffd23c", "#fff6ea", "#f27da0", "#e8362a")])
    S.scatter(_gem(.09, False), "rc_tint", P[i] + [0, .16, 0], color=cols[((fa[i] * .9 + fd[i] * 2).astype(int)) % 5], shadow=False)
    # bathing huts along the foot of the wall
    a = np.r_[np.arange(-34, 72, 2.7), np.arange(-120, -56, 2.7)]
    n = len(a)
    P, rot = _along(np.c_[a, _beach_y(a * 0 + BEACH + 2.0, a) + .12, a * 0 + BEACH + 2.2], 180)
    w = 2.0
    pr = extrude([(-w / 2, 0), (w / 2, 0), (w / 2, 1.9), (0, 2.75), (-w / 2, 1.9)], 2.0)
    pal = np.array([lin(c) for c in ("#e8584a", "#4fa3d1", "#f6c544", "#fff4df", "#62b78c", "#f09ab0", "#3c6fb0")])
    k = np.arange(n) % 7
    S.scatter(pr, "rc_tint", P, rot=rot, color=pal[k])
    S.scatter(many(_bx(.26, 1.72, .04), [((x, .1, 1.01), (0, 0, 0), 1) for x in (-.72, .72)]) + many(_bx(.82, 1.65, .05), [((0, .1, 1.01), (0, 0, 0), 1)]), "rc_tint", P, rot=rot, color=pal[(k + 3) % 7] * .5 + .5)
    S.scatter(W.join([box(1.45, .09, 2.3, 0, True).move((sg * .58, 2.30, 0), (0, 0, -sg * 40.4)) for sg in (-1, 1)]), "rc_tint", P, rot=rot, color=np.array([lin(c) for c in ("#fff4e4", "#c9463a", "#3f5f8f")])[k % 3])
    # deck chairs, sunshades, wind screens
    n = 130
    a, d = r.uniform(-110, 100, n), r.uniform(BEACH + 6, TIDE - 3.5, n)
    P, rot = _along(np.c_[a, _beach_y(d, a), d], 180 + r.uniform(-50, 50, n))
    fr = beams([(-.3, 0, -.45), (.3, 0, -.45), (-.27, 0, .45), (.27, 0, .45)], [(-.3, .52, .5), (.3, .52, .5), (-.27, 1.0, -.55), (.27, 1.0, -.55)], .05, .05, cut=0)
    t = np.linspace(0, 1, 6)
    cl = sheet(np.stack([np.stack([t * 0 + x, 1.0 - .52 * t - .30 * np.sin(PI * t), -.55 + 1.05 * t], 1) for x in (-.27, .27)]))
    S.scatter(fr, "rc_deck", P, rot=rot)
    S.scatter(_two(cl), "rc_tint", P, rot=rot, color=pal[r.integers(0, 7, n)])
    n = 46
    a, d = r.uniform(-115, 105, n), r.uniform(BEACH + 7, TIDE - 3, n)
    P, rot = _along(np.c_[a, _beach_y(d, a), d], r.uniform(0, 360, n))
    rot[:, 2] = r.uniform(-14, 14, n)
    sh = _gores([(1.25, 1.75), (.8, 2.05), (.06, 2.25), (.001, 2.27)], 8, 16, True)
    for j, m in enumerate(("rc_st_red", "rc_st_blue", "rc_st_gold", "rc_st_green")):
        q = np.arange(n) % 4 == j
        S.scatter(sh, m, P[q], rot=rot[q])
    S.scatter(cyl(.03, 2.4, seg=5), "rc_creamm", P - [0, .1, 0], rot=rot)
    for k in range(7):                                            # donkeys in a row
        p, q = _along([(6 + k * 1.7, 0, TIDE - 7)], 0)
        p[0, 1] = float(_beach_y(TIDE - 7, 6 + k * 1.7))
        S.add(_beast(.24, 0, .55), "rc_donkey", p[0], (0, YAW + 160, 0), .82)
        S.add(sphere(1, 8, 5).move((-.10, 1.12, 0), (0, 0, 0), (.30, .10, .24)), ("rc_redm", "rc_blue", "rc_yellow")[k % 3], p[0], (0, YAW + 160, 0), .82)


def water(S):
    """the bay: real swells near the pier, whitecaps, the surf on the sand, running out to the horizon"""
    surf, tint, crest = ST._sea_mats(S, "turquoise", .22)
    D = np.r_[np.arange(TIDE - 6, 176, 2.3), 181, 190, 200]
    A_ = np.r_[-200, -186, -172, -161, -152, np.arange(-144, 131, 2.9), 138, 148, 162, 180, 200]
    d, a = np.meshgrid(D, A_, indexing="ij")
    k = _ss((d - TIDE - 2) / 26) * (1 - _ss((d - 145) / 50)) * (1 - _ss((np.abs(a) - 110) / 60))
    raw = ST._sea_h(a, d, 1.0, 5, 1e6)[1]
    y = SEA_Y + raw * .34 * k - .5 * _ss((TIDE - 1 - d) / 5)
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    m = G._up(sheet(np.stack([c * a - s * d, y, -s * a - c * d], 2)))
    keep = np.ones(len(m.i), bool)
    u, v = (.83 * a - .56 * d).ravel(), (.56 * a + .83 * d).ravel()
    m.uv = np.stack([u + 2.6 * np.sin(v * .067 + 1) + 1.6 * np.sin(u * .11 + v * .05), v + 2.8 * np.sin(u * .059 + 2)], 1)
    S.add(m, surf, shadow=False)
    # the far water is a round ring that climbs softly to a level horizon; its waves grow with the distance, so no pattern repeats out there
    rr, az = np.meshgrid(188 * (418 / 188) ** np.linspace(0, 1, 18), np.radians(np.linspace(-83, 83, 84)), indexing="ij")
    df, af = rr * np.cos(az), rr * np.sin(az)
    yf = SEA_Y - .22 + 9.9 * np.clip((rr - 285) / 133, 0, 1) ** 1.5 - 14 * _ss((78 - df) / 22)
    g = G._up(sheet(np.stack([c * af - s * df, yf, -s * af - c * df], 2)))
    p, q = (az * 188).ravel(), (np.log(rr / 188) * 188).ravel()
    g.uv = np.stack([.83 * p - .56 * q + 3.4 * np.sin(q * .06 + p * .021), .56 * p + .83 * q + 3.4 * np.sin(p * .043 + 2)], 1)
    S.add(g, surf, shadow=False)
    raw, k = raw.ravel()[:], k.ravel()
    M = G._up(sheet(np.stack([c * a - s * d, y, -s * a - c * d], 2)))
    M.uv = np.stack([k * 0 + .5, np.clip(.5 + .5 * raw * k, .02, .98)], 1)
    M.v = M.v + [0, .012, 0]
    live = (k[M.i].max(1) > .05) & keep
    S.add(ST._pick(M, live), tint, shadow=False)
    cap = _ss((G.vn(a, d, 13.0, 8) * .6 + G.vn(a, d, 5.0, 9) * .4 - .48).ravel() / .2)
    vv = np.clip((raw - .22) / .50, 0, 1) * cap * _ss(k * 1.6)
    f = Mesh(M.v + [0, .015, 0], M.i, M.n, np.stack([(a.ravel() * .9 + d.ravel() * .2) / 3.4, np.clip(vv, .004, .985)], 1))
    S.add(ST._pick(f, (vv[f.i].max(1) > .06) & keep), crest, shadow=False)
    # surf: three lace lines on the sand and in the shallows, one low breaker
    q = np.arange(-150, 151, 2.0)
    for j, (o, w, mat) in enumerate(((-1.6, 2.6, "aq_foamline"), (2.0, 2.0, "aq_foamline"), (5.5, 2.2, "aq_foamline"), (10.5, 2.6, "aq_foamline"))):
        e = TIDE + _wave(q) + o + 1.6 * (G.vn(q, q * 0 + 9 * j, 9.0, 6) - .5)
        t = np.linspace(0, 1, 5)
        dd = e[None] + t[:, None] * w
        yy = np.maximum(_beach_y(dd, np.broadcast_to(q, dd.shape)) + .05, SEA_Y + .07 + .012 * j)
        g = sheet(np.stack([c * q[None] - s * dd, yy, -s * q[None] - c * dd], 2))
        g = G._up(g)
        g.uv = np.stack([np.broadcast_to(q / 4.2 + j * .3, dd.shape), np.broadcast_to(np.clip(t, .01, .99)[:, None], dd.shape)], 2).reshape(-1, 2)
        S.add(g, mat, shadow=False)
    wet = _sheet_da(np.linspace(0, 1, 5), np.arange(-150, 151, 3.0), 0)
    dd = (TIDE + _wave(np.arange(-150, 151, 3.0)))[None] - 3.4 + np.linspace(0, 1, 5)[:, None] * 5
    aa = np.broadcast_to(np.arange(-150, 151, 3.0), dd.shape)
    g = G._up(sheet(np.stack([c * aa - s * dd, _beach_y(dd, aa) + .022, -s * aa - c * dd], 2)))
    g.uv = np.stack([aa, dd], 2).reshape(-1, 2)
    S.add(g, "aq_sandwet", shadow=False)
    return lambda d_, a_: SEA_Y


def _dome(r, h, n=8, seg=24):
    """an onion-flat dome with its ribs: (skin, ribs)"""
    t = np.linspace(0, PI / 2, 9)
    p = np.stack([r * np.cos(t) ** .85 + .001, h * np.sin(t)], 1)
    ribs = [tube(np.stack([(p[:, 0] + .03) * math.cos(a), p[:, 1] + .02, -(p[:, 0] + .03) * math.sin(a)], 1), .05 * max(1, r / 3), 4, caps=False) for a in np.arange(n) * 2 * PI / n]
    return lathe(p, seg), W.join(ribs)


def pier(S):
    """iron pier with a planked deck, railings, lamps, kiosks and a white pavilion with a big teal dome and four small ones"""
    R = W.Rec()
    a0, y0 = PIER_A, .55
    A = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0): R.add(m.move(p, q), mat, (a0, y0, 0))      # local: x along the shore, z = -d
    d0, d1, d2 = BEACH - 2.0, 126.0, 158.0
    deck = _bx(9.0, .22, d1 - d0)
    deck.uv = deck.v[:, [2, 0]]
    A(deck, "rc_deck", (0, -.22, -(d0 + d1) / 2))
    head = _bx(30, .24, d2 - d1)
    head.uv = head.v[:, [2, 0]]
    A(head, "rc_deck", (0, -.24, -(d1 + d2) / 2))
    A(_bx(9.0, .5, 2.4), "rc_conc", (0, -.6, -d0 - .4))
    for x0, x1, da, db, xs in ((-4.5, 4.5, d0 + 4, d1, (-3.8, 0, 3.8)), (-15, 15, d1 + 1.5, d2 - 1, (-14, -7, 0, 7, 14))):
        for dd in np.arange(da, db, 6.4):
            A(many(cyl(.17, 5.2, seg=7), [((x, -5.5, -dd), (0, 0, 0), 1) for x in xs]), "rc_ironp")
            A(_bx(x1 - x0 - .4, .34, .24), "rc_ironp", (0, -.58, -dd))
            for x, xx in zip(xs[:-1], xs[1:]):
                A(beams([(x, -2.7, -dd), (xx, -2.7, -dd)], [(xx, -.6, -dd), (x, -.6, -dd)], .06, .09, cut=0), "rc_ironp")
        for x in (x0 + .15, x1 - .15):
            A(_bx(.22, .40, db - da + 5), "rc_ironp", (x, -.62, -(da + db) / 2))
    rl = []                                                       # railings
    for p, q in (((-4.4, d0 + 1), (-4.4, d1)), ((4.4, d0 + 1), (4.4, d1)), ((-4.4, d1 + .1), (-14.9, d1 + .1)), ((4.4, d1 + .1), (14.9, d1 + .1)), ((-14.9, d1), (-14.9, d2 - .1)), ((14.9, d1), (14.9, d2 - .1)), ((-14.9, d2 - .1), (14.9, d2 - .1))):
        n = max(2, int(math.hypot(p[0] - q[0], p[1] - q[1]) / 2.1))
        t = np.linspace(0, 1, n + 1)[:, None]
        c = np.c_[p[0] + (q[0] - p[0]) * t, t * 0, -(p[1] + (q[1] - p[1]) * t)]
        A(beams(c, c + [0, 1.12, 0], .08, .08, cut=0), "rc_creamm")
        for y in (.4, .75, 1.08):
            rl.append((c[0] + [0, y, 0], c[-1] + [0, y, 0]))
    A(beams([k[0] for k in rl], [k[1] for k in rl], .055, .055, cut=0), "rc_creamm")
    for dd in np.arange(d0 + 6, d1, 12):                          # lamps
        for x in (-4.1, 4.1):
            A(tube([(x, 0, -dd), (x, 3.3, -dd)], [.09, .05], 6), "rc_teal")
            A(sphere(.24, 8, 6), "rc_lens", (x, 3.5, -dd))
    for k, dd in enumerate((82, 104)):                            # kiosks
        for x in (-2.9, 2.9):
            A(cyl(1.25, 2.3, seg=8), "rc_creamm", (x, 0, -dd))
            A(cyl(1.28, .7, seg=8), ("rc_teal", "rc_redm")[k], (x, 0, -dd))
            A(_gores([(1.75, 2.25), (.9, 2.75), (.25, 3.3), (.001, 3.35)], 8, 16, True), ("rc_st_red", "rc_st_blue")[k], (x, 0, -dd))
            _pennant(R, (a0 + x, y0 + 3.3, -dd), .9, "rc_yellow", .6)
    # the pavilion
    dm, w, D_ = 143.0, 20.0, 18.0
    P = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0): A(m, mat, (p[0], p[1], p[2] - dm), q)
    P(_bx(w, 5.2, D_), "rc_creamm")
    P(box(w + .9, .35, D_ + .9, .05), "rc_white3", (0, 5.1, 0))
    P(_bx(w - 2, 1.0, D_ - 2), "rc_teal", (0, 5.4, 0))
    for sz in (-1, 1):
        for x in np.linspace(-w / 2 + 1.7, w / 2 - 1.7, 8):
            P(box(1.35, 2.7, .12, .02), "rc_glass", (x, 1.1, sz * D_ / 2))
            P(cyl(.68, .13, seg=14).move((0, 0, -.065), (90, 0, 0)), "rc_glass", (x, 3.8, sz * D_ / 2))
            P(box(.16, 3.9, .3, .02), "rc_white3", (x + 1.17, .5, sz * D_ / 2))
    for sx in (-1, 1):
        for z in np.linspace(-D_ / 2 + 1.7, D_ / 2 - 1.7, 7):
            P(box(.12, 2.7, 1.35, .02), "rc_glass", (sx * w / 2, 1.1, z))
            P(cyl(.68, .13, seg=14).move((-.065, 0, 0), (0, 0, -90)), "rc_glass", (sx * w / 2, 3.8, z))
    P(cyl(5.4, 2.4, seg=24), "rc_creamm", (0, 6.2, 0))
    P(many(_bx(.7, 1.3, .1), [((math.sin(b) * 5.42, 6.8, math.cos(b) * 5.42), (0, math.degrees(b), 0), 1) for b in np.arange(16) * PI / 8]), "rc_glass")
    P(cyl(5.8, .35, seg=24), "rc_gold", (0, 8.5, 0))
    a_, b_ = _dome(5.4, 4.8, 16, 32)
    P(a_, "rc_teal", (0, 8.85, 0))
    P(b_, "rc_gold", (0, 8.85, 0))
    P(lathe([(.9, 0), (.9, 1.1), (1.1, 1.2), (.7, 1.9), (.1, 2.7), (.001, 2.75)], 12), "rc_gold", (0, 13.4, 0))
    _pennant(R, (a0, y0 + 16.0, -dm), 2.6, "rc_redm", 2.0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p = (sx * w / 2, 0, sz * D_ / 2)
            P(cyl(1.7, 7.4, seg=12), "rc_creamm", p)
            P(cyl(1.95, .3, seg=12), "rc_gold", (p[0], 7.3, p[2]))
            a_, b_ = _dome(1.75, 2.0, 8, 16)
            P(a_, "rc_teal", (p[0], 7.6, p[2]))
            P(b_, "rc_gold", (p[0], 7.6, p[2]))
            _pennant(R, (a0 + p[0], y0 + 9.5, p[2] - dm), 1.4, ("rc_yellow", "rc_blue")[(sx + sz) // 2 % 2], 1.1)
    W.put(S, R, (0, 0, 0), YAW, None)


def _house(kind):
    """one tall seaside house 6.2 m wide, 9 deep, front to +z: {material: mesh}; the wall (rc_tint) takes a colour of its own"""
    w, d, h = 6.2, 9.0, 8.6 + .5 * (kind % 2)
    q = {}

    def A(m, mat):
        q[mat] = q[mat] + m if mat in q else m
    A(_bx(w, h, d), "rc_tint")
    rise = 2.7
    for sg in (-1, 1):                                            # roof with its ridge along the street
        L = math.hypot(d / 2 + .3, rise)
        A(_bx(w + .02, .16, L).move((0, h + rise / 2 - .08, sg * (d / 4 + .15)), (sg * math.degrees(math.atan2(rise, d / 2 + .3)), 0, 0)), "rc_tiles")
    g = extrude([(-d / 2, 0), (d / 2, 0), (0, rise - .1)], w - .04).move((0, h - .02, 0), (0, 90, 0))
    A(g, "rc_tint2")
    A(_bx(w + .1, .26, .5).move((0, h - .12, d / 2 + .1)), "rc_creamm")
    bx = -1.35 if kind % 2 else 1.35                              # bay window over all floors
    bay = extrude([(-1.35, 0), (1.35, 0), (.80, .95), (-.80, .95)], h - .9).move((0, 0, 0), (90, 0, 0))
    bay = Mesh(bay.v - [0, bay.v[:, 1].min(), 0], bay.i, bay.n, bay.uv).outward()
    A(bay.move((bx, 0, d / 2)), "rc_creamm")
    A(cyl(1.35, 1.5, .02, 4).move((bx, h - .9, d / 2 + .2), (0, 45, 0), (1.0, 1, .75)), "rc_tiles")
    win = []
    for f in range(3):
        y = 1.0 + f * 2.62
        win.append(((bx, y, d / 2 + .97), 1.25, 1.55))
        if f:
            win.append(((-bx, y, d / 2), 1.15, 1.55))
        for x in (-1.7, 1.7):
            win.append(((x, y, -d / 2), 1.15, 1.55))
    win.append(((-.5 * (1 if bx < 0 else -1) * -2.0, h + .55, -999), .0, .0))
    for (x, y, z), ww, hh in win:
        if z < -900:
            continue
        sg = 1 if z > 0 else -1
        A(_bx(ww + .26, hh + .26, .10).move((x, y - .13, z)), "rc_creamm")
        A(_bx(ww, hh, .14).move((x, y, z)), "rc_glass")
        A(_bx(.07, hh, .18).move((x, y, z)), "rc_creamm")
        if sg > 0:
            A(_bx(ww, .07, .18).move((x, y + hh / 2, z)), "rc_creamm")
            A(_bx(ww + .4, .10, .30).move((x, y - .20, z + sg * .06)), "rc_creamm")
    A(_bx(1.1, 2.3, .16).move((-bx, .45, d / 2)), "rc_navy")
    A(_bx(1.6, .16, 1.0).move((-bx, 2.95, d / 2 + .45)), "rc_creamm")
    A(many(_bx(.12, 2.5, .12), [((-bx + s_ * .7, .45, d / 2 + .85), (0, 0, 0), 1) for s_ in (-1, 1)]), "rc_creamm")
    A(_bx(1.7, .45, 1.2).move((-bx, 0, d / 2 + .5)), "rc_conc")
    A(_bx(.8, 2.1, 1.5).move((w / 2 - .4, h + rise - 1.3, 0)), "rc_brick")
    A(many(cyl(.13, .5, seg=5), [((w / 2 - .4, h + rise + .8, z), (0, 0, 0), 1) for z in (-.45, 0, .45)]), "rc_tiles")
    return q


def _tree_mesh(seed):
    """a round summer tree about 7 m high: (crown, trunk)"""
    r = np.random.default_rng(seed)
    v, t = ST._ico(1)
    out = []
    for k in range(4):
        a = k * 2 * PI / 3 + r.uniform(-.3, .3)
        c = np.array([math.cos(a) * 1.35, 4.2 + r.uniform(-.4, .5), math.sin(a) * 1.35]) if k < 3 else np.array([0, 5.5, 0])
        R_ = r.uniform(1.65, 2.0)
        f = 1 + .34 * (ST._n3(v * 1.0 + k * 3 + seed, .42, seed) - .5) + .22 * (ST._n3(v + k * 5, .20, seed + 3) - .5)
        out.append(Mesh(v * (R_ * f)[:, None] * [1, .88, 1] + c, t))
    return W.join(out), tube([(0, 0, 0), (.05, 1.6, 0), (0, 3.8, 0)], [.24, .17, .14], 6)


def town(S):
    """rows of tall houses behind the fair and along the sea front, trees between them, hills behind, chalk cliffs with a lighthouse at both ends of the bay"""
    r = np.random.default_rng(51)
    rows = []                                                     # (x, z, yaw)
    for k in range(17):
        rows.append((82, -56 + k * 6.2, -90))
    for k in range(20):
        rows.append((-62 + k * 6.2, 60, 180))
    for a in np.r_[np.arange(-168, -84, 6.2), np.arange(88, 170, 6.2)]:
        x, _, z = sea(49, a)
        rows.append((x, z, 180 + YAW))
    Q = np.array(rows, float)
    n = len(Q)
    P, rot = np.stack([Q[:, 0], Q[:, 0] * 0 - .02, Q[:, 1]], 1), np.stack([Q[:, 2] * 0, Q[:, 2], Q[:, 2] * 0], 1)
    pal = np.array([lin(c) for c in ("#fff3dc", "#f3c9b4", "#f5dd9a", "#bfd9e4", "#f7ede0", "#e8a99a", "#cfe0c0", "#fbe6cd")])
    pick = (np.arange(n) * 5 + r.integers(0, 2, n)) % 8
    for kind in (0, 1):
        q = np.arange(n) % 2 == kind
        for mat, m in _house(kind).items():
            if mat == "rc_tint2":
                S.scatter(m, "rc_tint", P[q], rot=rot[q], color=pal[pick[q]])
            else:
                S.scatter(m, mat, P[q], rot=rot[q], color=pal[pick[q]] if mat == "rc_tint" else None)
    W3 = W.Rec()
    for d in (46.3, 49.0, 51.7):
        for y in (1.0, 3.6, 6.2):
            x_, _, z_ = sea(d, 88 - 3.12)
            for (hh, ww, th, mat) in ((1.75, 1.35, .08, "rc_creamm"), (1.5, 1.1, .12, "rc_glass"), (1.5, .07, .16, "rc_creamm")):
                W3.add(_bx(th, hh, ww if mat != "rc_creamm" or hh > 1.6 else .07), mat, (x_, y - (.13 if hh > 1.6 else 0), z_), (0, YAW, 0))
    W.put(S, W3, (0, 0, 0), 0, None)
    T0 = []                                                       # trees
    for k in range(26):
        T0.append((74 + r.uniform(-1.5, 1.5), -62 + k * 4.6))
    for k in range(20):
        T0.append((97 + r.uniform(-3, 3), -60 + k * 6 + r.uniform(-2, 2)))
    for k in range(20):
        T0.append((-62 + k * 5.6 + r.uniform(-1, 1), 46 + r.uniform(-2.5, 2.5)))
    for a, d in ((-70, 30), (-74, 38), (-66, 44), (72, 26), (78, 36), (70, 45), (64, 50), (-78, 22), (84, 20), (60, 14), (66, 5), (-80, 46), (80, 48)):
        x, _, z = sea(d, a)
        T0.append((x, z))
    for _ in range(24):                                           # up the hill behind the town
        T0.append((r.uniform(124, 190), r.uniform(-90, 120)))
    T0 = np.array([q for q in T0 if not (36 < q[0] < 92 and 6 < q[1] < 58)])     # the corner where a camera may stand stays open
    sc = r.uniform(.8, 1.35, len(T0))
    sc[-24:] *= 1.5
    P = np.stack([T0[:, 0], np.where(T0[:, 0] > 122, (T0[:, 0] - 122) * .11, 0) - .05, T0[:, 1]], 1)
    for k in range(3):
        q = np.arange(len(T0)) % 3 == k
        c, tr = _tree_mesh(60 + k)
        l = r.uniform(.8, 1.15, q.sum())
        S.scatter(c, "rc_leafs", P[q], rot=np.stack([l * 0, r.uniform(0, 360, q.sum()), l * 0], 1), scale=sc[q], color=np.stack([l * 1.05, l, l * .8], 1))
        S.scatter(tr, "rc_tie", P[q], scale=sc[q])
    # rolling land on the inland side
    for k, (r0, r1, h, mat) in enumerate(((150, 250, 24, "rc_hill1"), (235, 345, 46, "rc_hill2"), (320, 415, 72, "rc_hill3"))):
        a = np.radians(np.linspace(62, 238, 90))
        t = np.linspace(0, 1, 12)[:, None]
        R_ = r0 + (r1 - r0) * t
        X, Z = np.sin(a) * R_, -np.cos(a) * R_
        e = _ss((np.degrees(a) - 62) / 22) * _ss((238 - np.degrees(a)) / 22)
        H_ = h * np.sin(PI * .5 * np.minimum(1, t * 1.3)) * (.22 + .95 * G.vn(X, Z, 78, 20 + k)) * e - 1.0
        m = G._up(sheet(np.stack([X, H_, Z], 2)))
        m.uv = m.v[:, [0, 2]]
        S.add(m, mat, shadow=False)
        if k < 2:
            i = r.integers(0, len(m.v), 36)
            q = m.v[i] + np.c_[r.uniform(-4, 4, 36), np.zeros(36) - .6, r.uniform(-4, 4, 36)]
            l = r.uniform(.75, 1.05, 36)
            S.scatter(Mesh(*[x for x in (ST._ico(1)[0] * [1, .85, 1], ST._ico(1)[1])]), "rc_leafs", q, scale=r.uniform(2.4, 5.2, 36), color=np.stack([l, l, l * .8], 1), shadow=False)
    # chalk headlands
    for sg, (a0, a1, dmax, h) in ((-1, (150, 430, 215, 34)), (1, (170, 430, 150, 26))):
        u = np.linspace(0, 1, 74)
        a = a0 + (a1 - a0) * u
        edge = 58 + (dmax - 58) * _ss(u * 2.2) + 9 * (G.vn(a, a * 0, 16, 7) - .5) + 4 * (G.vn(a, a * 0 + 5, 5, 8) - .5)
        top = h * _ss(u * 2.6) * (.75 + .5 * G.vn(a, a * 0 + 9, 40, 9)) + .4
        prof = np.array([(5.0, -.16), (3.2, .02), (2.5, .22), (1.5, .45), (1.1, .68), (.4, .86), (-.6, 1.0)])
        V = []
        for k, (o, f) in enumerate(prof):
            jag = 3.4 * (G.vn(a * 1.0, a * 0 + k * .6, 4.2, 11) - .5) * (1 if k < 6 else .4)
            V.append(np.stack([sg * a, SEA_Y * (1 - f) + top * f, -(edge + o + jag)], 1))
        for k, o in enumerate((8, 24, 60, 120)):
            V.append(np.stack([sg * a, top * (1.05 + .10 * k) * (1 - .25 * k / 3) + (G.vn(a, a * 0 + 20 * k, 22, 12) - .5) * 3 * _ss(u * 3), -(edge - o)], 1))
        m = sheet(np.array(V))
        Y_ = trs((0, 0, 0), (0, YAW, 0))[:3, :3]
        m = Mesh(m.v @ Y_.T, m.i)
        m = m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
        c = m.i.max(1) < 7 * len(a)
        S.add(ST._pick(m, c), "rc_chalk", shadow=False)
        g = ST._pick(m, ~c)
        g.uv = g.v[:, [0, 2]]
        S.add(g, "rc_hill1", shadow=False)
        k = 31 if sg < 0 else 26
        p = Y_ @ np.array([sg * a[k], top[k] * 1.02, -(edge[k] - 9)])
        R = W.Rec()
        if sg < 0:                                                # the lighthouse
            R.add(lathe([(2.6, -1), (2.1, 5), (1.7, 12)], 16), "rc_creamm")
            R.add(lathe([(2.36, 3), (2.10, 6)], 16) + lathe([(2.0, 8.4), (1.84, 11)], 16), "rc_redm")
            R.add(cyl(2.3, .3, seg=16), "rc_redm", (0, 12, 0))
            R.add(cyl(1.25, 2, seg=12), "rc_lens", (0, 12.3, 0))
            R.add(lathe([(1.6, 14.2), (.9, 15.2), (.001, 15.7)], 14), "rc_redm")
            W.put(S, R, tuple(p), 0, None)


def sky(S):
    """big solid heaped clouds and gulls on the wing"""
    r = np.random.default_rng(61)

    def heap(w, h, n=6):
        q = []
        for i in range(n):
            x = (i / (n - 1) - .5) * w * .74 + r.uniform(-.05, .05) * w
            e = max(.22, 1 - (2.1 * x / w) ** 2) ** .7 * r.uniform(.70, 1.0)
            k = h * e * .56
            q.append((x, h * e * .40, r.uniform(-.10, .10) * w, k))
            for _ in range(11):
                a, b = r.uniform(0, 6.28), r.uniform(.10, 1.40)
                q.append((x + k * math.cos(b) * math.cos(a), h * e * .40 + k * .96 * math.sin(b), q[-1][2] * .3 + k * .8 * math.cos(b) * math.sin(a), k * r.uniform(.24, .46)))
        q = np.array(q)
        lo, hi = np.min(q[:, :3] - q[:, 3:] * 1.25, 0), np.max(q[:, :3] + q[:, 3:] * 1.25, 0)
        lo[1] = -h * .12
        N = np.array([36, 18, 15])
        st = (hi - lo) / (N - 1)
        X = np.stack(np.meshgrid(*[lo[k] + st[k] * np.arange(N[k]) for k in range(3)], indexing="ij"), -1)
        kk = 27.0 / h
        f = -np.log(np.sum(np.exp(-kk * (np.linalg.norm(X[..., None, :] - q[:, :3], axis=-1) - q[:, 3])), -1)) / kk
        f = np.log(np.exp(kk * 1.5 * f) + np.exp(-kk * 1.5 * (X[..., 1] - h * .02))) / (kk * 1.5)
        for a in range(3):
            g = np.moveaxis(f, a, 0)
            g[0], g[-1] = np.maximum(g[0], .01 * h), np.maximum(g[-1], .01 * h)
        return SK.nets(f, lo, st)
    shapes = [heap(1.0, .34), heap(1.0, .42, 5), heap(1.0, .28, 7)]
    spots = [[], [], []]
    for k, (az, el, w, R_) in enumerate(((-62, 13, 88, 310), (-27, 10, 92, 320), (10, 13, 84, 300), (56, 12, 90, 310), (84, 9, 88, 330), (118, 15, 92, 290),
                                        (158, 11, 96, 310), (204, 12, 92, 310), (-54, 25, 74, 250), (-118, 28, 80, 240))):
        a, R_, w = math.radians(az), R_ * .60, w * .60
        spots[k % 3].append(((math.sin(a) * R_, 15 + R_ * math.tan(math.radians(el)), -math.cos(a) * R_), (0, -az + r.uniform(-16, 16), 0), w))
    for k, (x, y, z, yaw, s) in enumerate(((-9, 17.5, -9, 150, 1.0), (5.5, 11.5, -13, 200, 1.0), (-17, 13.5, -21, 120, 1.0), (17, 19.5, -21, 160, 1.0), (22, 12, -9, 185, 1.0), (-24, 19, -13, 140, 1.0))):
        n = S.node(f"gull{k}", (x, y, z), (0, yaw, (-12, 9, -6, 12, -9, 7)[k]))
        _gull(S, n, .95 * s, .24 + .10 * (k % 3))
    a = r.uniform(0, 360, 26)
    P = np.stack([r.uniform(-75, 40, 26), r.uniform(9, 30, 26), r.uniform(-125, -45, 26)], 1)
    w = [sphere(.10, 6, 4).move(scale=(2.3, .9, .9))]
    for sg in (-1, 1):
        w.append(_two(sheet(np.array([[(.10 + .04 * math.sin(t * PI) - .26 * t * t, .15 * math.sin(t * 2.2), sg * (.04 + .82 * t)), (-.09 - .20 * t * t, .15 * math.sin(t * 2.2), sg * (.04 + .82 * t))] for t in np.linspace(0, 1, 5)]))))
    S.scatter(W.join(w), "rc_creamm", P, rot=np.stack([r.uniform(-20, 20, 26), a, a * 0], 1), scale=1.25, shadow=False)


def _gull(S, n, s, lift):
    """a gliding herring gull, 1.5 m across, solid wings with dark tips"""
    A = lambda m, mat: S.add(m.move(scale=s), mat, node=n)
    A(tube([(-.36, .02, 0), (-.24, .01, 0), (-.05, -.01, 0), (.12, .01, 0), (.22, .05, 0), (.30, .06, 0), (.35, .05, 0)], [.03, .07, .115, .105, .07, .068, .03], 12), "rc_cream")
    A(tube([(.33, .055, 0), (.40, .050, 0), (.44, .030, 0)], [.026, .020, .004], 7), "rc_yellow")
    for z in (-1, 1):
        A(sphere(.014, 6, 4).move((.315, .085, z * .050)), "rc_dark")
        t = np.linspace(0, 1, 11)
        zz, yy = .06 + .74 * t, .035 + lift * np.sin(np.minimum(t * 1.35, 1.0) * PI * .62) - .06 * t ** 3
        le, te = .090 + .060 * np.sin(t * PI) - .25 * t ** 2.2, -.090 - .010 * np.sin(t * PI) - .15 * t ** 1.8 + .06 * t ** 5
        th = .020 * (1 - t) + .004
        for a_, b_, mat in ((0, 9, "rc_gullw"), (8, 11, "rc_dark")):
            q = slice(a_, b_)
            mid = le * .45 + te * .55
            L = lambda x, o: np.stack([x[q], yy[q] + o[q], z * zz[q]], 1)
            m = sheet(np.array([L(te, th * 0), L(mid, th), L(le, th * .6), L(le, -th * .4), L(mid, -th * .3), L(te, th * 0)]))
            A(_closed(m), mat)
    A(_closed(sheet(np.array([[(-.30, .03, -.045), (-.50, .025, -.13)], [(-.30, .042, 0), (-.52, .032, 0)], [(-.30, .03, .045), (-.50, .025, .13)], [(-.30, .016, 0), (-.50, .018, 0)], [(-.30, .03, -.045), (-.50, .025, -.13)]]))), "rc_cream")


def _closed(m):
    """turns a closed skin the right way out by its volume"""
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    o = m.v.mean(0)
    return m if np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - o).sum() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _yacht():
    """a small sailing boat 6 m long: {material: mesh}"""
    u = np.linspace(-1, 1, 9)
    hw = 1.0 * (1 - np.clip(u, 0, 1) ** 2) * (1 - .25 * np.clip(-u, 0, 1) ** 2) + .02
    hull = sheet(np.array([np.stack([u * 3 * f, u * 0 + y + .25 * np.abs(u) ** 2 * (y > .3), hw * g], 1) for f, y, g in ((1.03, .75, -1), (.98, .1, -.8), (.9, -.4, 0), (.98, .1, .8), (1.03, .75, 1))])).outward((0, 1, 0))
    deck = sheet(np.array([np.stack([u * 3 * 1.02, u * 0 + .62 + .25 * u ** 2, hw * g], 1) for g in (-1, 1)]))
    deck = deck if deck.n[:, 1].mean() > 0 else Mesh(deck.v, deck.i[:, ::-1], -deck.n)

    def sail(p, q, r_, b):
        s, t = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6), indexing="ij")
        P = np.array(p) * (1 - s)[..., None] * (1 - t)[..., None] + np.array(q) * (t * (1 - s))[..., None] + np.array(r_) * s[..., None]
        P[..., 2] += b * np.sin(PI * t) * (1 - s) * np.sin(PI * np.minimum(s + .25, 1))
        return _two(sheet(P))
    return {"rc_tintg": hull, "rc_deck": deck, "rc_creamm": sail((-2.6, 1.5, 0), (.35, 1.4, 0), (.4, 8.2, 0), .6) + sail((.6, 1.1, 0), (3.0, 1.0, 0), (.5, 6.6, 0), .5), "rc_tie": tube([(.45, .4, 0), (.42, 8.5, 0)], .06, 5) + tube([(-2.7, 1.4, 0), (.45, 1.35, 0)], .05, 5)}


def boats(S):
    """yachts, rowing boats and a paddle steamer in the bay"""
    r = np.random.default_rng(71)
    A_ = np.array([(-96, 118), (-14, 128), (8, 112), (30, 148), (58, 122), (84, 168), (-70, 196), (-120, 230), (2, 214), (46, 238), (110, 205), (-30, 262), (-160, 150), (24, 176)], float)
    P, rot = _along(np.c_[A_[:, 0], A_[:, 0] * 0 + SEA_Y - .10, A_[:, 1]], r.uniform(-35, 35, len(A_)) + np.where(np.arange(len(A_)) % 2 == 0, 180, 0))
    P[:, 1] += 9.9 * np.clip((np.hypot(A_[:, 0], A_[:, 1]) - 285) / 133, 0, 1) ** 1.5
    rot[:, 0] = r.uniform(4, 9, len(A_))
    cols = np.array([lin(c) for c in ("#d8382c", "#2a6fb0", "#fff4e2", "#22816e", "#f0b430")])
    for mat, m in _yacht().items():
        S.scatter(m, mat, P, rot=rot, scale=1.15, color=cols[np.arange(len(P)) % 5] if mat == "rc_tintg" else None, shadow=False)
    # the paddle steamer
    x, _, z = sea(212, -26)
    n = S.node("steamer", (x, SEA_Y, z), (0, YAW - 8, 0))
    R = W.Rec()
    u = np.linspace(-1, 1, 25)
    hw = 3.3 * np.clip(1 - np.abs(u) ** 3.2, 0, 1) ** .6 + .03
    sec = lambda f, y, g: np.stack([u * 24 * f, u * 0 + y + .9 * u ** 2 * (y > 1), hw * g], 1)
    R.add(sheet(np.array([sec(f, y, g) for f, y, g in ((1.03, 2.6, -1), (1.0, .8, -.94), (.97, -1, -.6), (.97, -1, .6), (1.0, .8, .94), (1.03, 2.6, 1))])).outward((0, 1, 0)), "rc_navy")
    R.add(sheet(np.array([sec(1.035, y, g) + [0, 0, .04 * np.sign(g)] for y, g in ((2.65, -1.0), (2.15, -.99))])).outward((0, 2, 0)) + sheet(np.array([sec(1.035, y, g) + [0, 0, .04 * np.sign(g)] for y, g in ((2.65, 1.0), (2.15, .99))])).outward((0, 2, 0)), "rc_gold")
    dk = sheet(np.array([sec(1.02, 2.4, g) for g in (-1, 1)]))
    R.add(dk if dk.n[:, 1].mean() > 0 else Mesh(dk.v, dk.i[:, ::-1], -dk.n), "rc_deck")
    R.add(_bx(27, 2.3, 4.2), "rc_creamm", (-1, 2.5, 0))
    R.add(_bx(29, .2, 6.0), "rc_deck", (-1, 4.8, 0))
    R.add(_bx(9, 2.0, 3.4), "rc_creamm", (4, 5, 0))
    R.add(_bx(10, .2, 4.2), "rc_white2", (4, 7.0, 0))
    for sg in (-1, 1):
        R.add(many(_bx(1.1, .9, .1), [((k, 3.2, sg * 2.1), (0, 0, 0), 1) for k in np.arange(-13, 12, 2.0)]), "rc_glass")
        R.add(cyl(3.5, 2.0, seg=24).move((0, 0, -1), (90, 0, 0)), "rc_creamm", (-1, 1.5, sg * 4.1))
        R.add(W.torus(3.5, .16, 24, 5), "rc_gold", (-1, 1.5, sg * 5.1))
        R.add(many(_bx(.25, 3.1, .12), [((-1, 1.5, sg * 5.12), (0, 0, math.degrees(a)), 1) for a in np.linspace(-PI / 2, PI / 2, 7)]), "rc_redm")
    for x_ in (-4.5, 1.5):
        R.add(cyl(.95, 5.4, .85, 14), "rc_yellow", (x_, 5, 0), (0, 0, 5))
        R.add(cyl(.90, 1.1, .86, 14), "rc_dark", (x_ - .47, 10.3, 0), (0, 0, 5))
    for x_ in (-17, 15):
        R.add(tube([(x_, 2.4, 0), (x_ - .8, 13, 0)], [.16, .08], 6), "rc_tie")
        _pennant(R, (x_ - .8, 12.8, 0), 1.3, "rc_redm", 1.8)
    for m, mat, _, _ in R.p:
        S.add(m, mat, node=n, shadow=False)
    q = []                                                        # its smoke, solid puffs drifting back
    for k in range(9):
        q.append(((-5 - k * 2.4, 12.4 + k * .95 + r.uniform(-.3, .3), r.uniform(-.5, .5)), (0, r.uniform(0, 360), 0), .8 + k * .28))
    f = 1 + .3 * (ST._n3(ST._ico(1)[0] + 3, .5, 4) - .5)
    S.add(many(Mesh(ST._ico(1)[0] * f[:, None], ST._ico(1)[1]), q), "rc_smoke", node=n, shadow=False)


# ---------------------------------------------------------------- everything together
def station(S):
    """boarding platform under a striped roof at the foot of the lift, the name of the ride on the side of the first hill"""
    R = W.Rec()
    s = np.array([LIFT - 13.5, LIFT - 2.2])
    x0, x1 = float(_at(s[0])[0][0]), float(_at(s[1])[0][0])
    y = 1.4 + DECK
    for z in (2.2, -2.9):
        d = 2.6 if z > 0 else 1.6
        zc = z + (d / 2 if z > 0 else -d / 2)
        p = box(x1 - x0, .16, d, .02)
        p.uv = p.v[:, [0, 2]]
        R.add(p, "rc_deck", ((x0 + x1) / 2, y - .10, zc))
        R.add(_bx(x1 - x0, y - .1, .12), "rc_greenwood", ((x0 + x1) / 2, 0, zc + (d / 2 if z > 0 else -d / 2)))
        for x in np.linspace(x0 + .3, x1 - .3, 6):
            R.add(box(.18, 3.3, .18, .02), "rc_white", (x, y, zc + (d / 2 - .2 if z > 0 else -d / 2 + .2)))
    t = np.linspace(x0 - .8, x1 + .8, 15)
    roof = sheet(np.stack([np.stack([t, t * 0 + yy, t * 0 + zz], 1) for zz, yy in ((-5.2, 4.3), (-2.4, 5.2), (0, 5.7), (2.4, 5.2), (5.4, 4.3))])).outward((0, -9, 0))
    roof.uv = np.stack([roof.v[:, 0] * .8, roof.v[:, 2]], 1)
    R.add(_two(roof), "rc_st_red")
    for x in (x0, (x0 + x1) / 2, x1):
        _pennant(R, (x, 5.6, 0), 1.6, ("rc_blue", "rc_yellow")[int(x) % 2], 1.1)
    for k in range(5):
        R.add(box(1.8, .26, .36, .02), "rc_deck", (x0 + 2, y - .26 - k * .26, 5.0 + k * .34))
    W.put(S, R, (0, 0, 0), 0, None)
    # the name in raised letters, lit by bulbs, on brackets off the outer posts
    w, h, c = 9.4, 1.55, (-9.4, 8.05, 2.42)
    S.add(box(w, h, .10, .02), "rc_redm", c)
    for yy in (-.02, h - .10):
        S.add(box(w + .16, .12, .20, .02), "rc_gold", (c[0], c[1] + yy, c[2]))
    for sg in (-1, 1):
        S.add(box(.12, h, .20, .02), "rc_gold", (c[0] + sg * w / 2, c[1], c[2]))
    S.add(_word("SKY SWOOPER", .98, .10), "rc_cream", (c[0], c[1] + h / 2, c[2] + .05))
    b = np.linspace(-w / 2 + .3, w / 2 - .3, 20)
    S.scatter(sphere(.055, 7, 4), "rc_bulb", np.vstack([np.c_[c[0] + b, b * 0 + c[1] + yy, b * 0 + c[2] + .14] for yy in (.04, h - .04)]), shadow=False)
    S.add(beams([(x, c[1] + yy, 1.2) for x in (-13, -9.4, -5.8) for yy in (.25, 1.2)], [(x, c[1] + yy, c[2] - .02) for x in (-13, -9.4, -5.8) for yy in (.25, 1.2)], .10, .10, cut=0), "rc_white")


def fence(S):
    """white pickets along the near side of the ride, with an opening at the steps of the station"""
    gate = float(_at(LIFT - 13.5)[0][0]) + 2
    p = extrude([(-.045, 0), (.045, 0), (.045, .92), (0, 1.0), (-.045, .92)], .022)
    line = lambda x: 6.6 + .25 * np.sin(x * .1)
    for a, b in ((gate - 6.0, gate - 1.25), (gate + 1.25, 63)):
        x = np.arange(a, b, .235)
        S.scatter(p, "rc_white", np.stack([x, x * 0 + .06, line(x)], 1))
        xs = np.linspace(a, b, max(2, int(round((b - a) / 2.35)) + 1))
        q = np.stack([xs, xs * 0, line(xs) - .07], 1)
        S.add(beams(q, q + [0, 1.12, 0], .10, .10, (1, 0, 0), .01), "rc_white")
        for y in (.30, .78):
            S.add(poles(q + [0, y, .025], .035, .07, cut=0), "rc_white3")


def people(S):
    """about 330 distant dolls: in the lanes of the fair, on the promenade, the pier, the beach and in the queue"""
    r = np.random.default_rng(81)
    P, Y = [], []

    def add(d, a, y, yaw, n, sd, sa):
        dd, aa = d + r.normal(0, 1, n) * sd, a + r.normal(0, 1, n) * sa
        q, ro = _along(np.c_[aa, dd * 0 + (y if not callable(y) else y(dd, aa)), dd], np.broadcast_to(yaw, n) + r.uniform(-60, 60, n))
        k = q[:, 2] < -20
        P.append(q[k])
        Y.append(ro[k, 1])
    for d, a, n, sd, sa in ((46, -22, 22, 1.8, 8), (46, 6, 26, 1.8, 9), (47, 32, 18, 1.8, 8), (37, 2, 16, 3, 3), (31, 5, 10, 2, 3), (39, 13, 14, 2, 4), (40, -34, 14, 2, 5), (30, 28, 12, 2.5, 3), (52, -40, 10, 2, 4), (30, 52, 12, 2.5, 4), (36, -14, 12, 2.4, 3), (29, 6, 9, 1.0, 6), (26, 21, 12, 3, 3), (34, 21, 8, 3, .8), (47, 3, 12, 1.5, 16), (33, 32, 8, 2, 4)):
        add(d, a, 0, r.choice([0, 90, 180, -90], n), n, sd, sa)
    n = 52
    a, d = r.uniform(-90, 90, n), r.uniform(PROM + 2.6, BEACH - 1.2, n)
    q, ro = _along(np.c_[a, a * 0 + .16, d], r.choice([0, 180], n) + r.uniform(-20, 20, n))
    P.append(q), Y.append(ro[:, 1])
    n = 42
    a, d = r.uniform(-85, 75, n), r.uniform(BEACH + 5, TIDE + .5, n)
    q, ro = _along(np.c_[a, _beach_y(d, a), d], r.uniform(0, 360, n))
    P.append(q), Y.append(ro[:, 1])
    n = 30
    a, d = PIER_A + r.uniform(-3.6, 3.6, n), r.uniform(BEACH + 3, 106, n)
    q, ro = _along(np.c_[a, a * 0 + .55, d], r.choice([90, -90], n) + r.uniform(-30, 30, n))
    P.append(q), Y.append(ro[:, 1])
    P, Y = np.vstack(P), np.concatenate(Y)
    keep = np.ones(len(P), bool)                                  # nobody stands inside a tent or a ride
    for (d, a), rad in SOLID:
        x, _, z = sea(d, a)
        keep &= np.hypot(P[:, 0] - x, P[:, 2] - z) > rad
    dolls(S, P[keep], Y[keep] - 90, 5)
    return int(keep.sum())



def _bench(S, at, yaw):
    """a park bench 1.7 m long, seat .45 high: painted slats with rounded edges on two scrolled iron frames; the sitter looks to +z"""
    A = lambda m, mat: S.add(m, mat, at, (0, yaw, 0))
    A(W.join([box(1.7, .035, .085, .010).move((0, .43, -.18 + .105 * k)) for k in range(5)]), "rc_greenwood")
    A(W.join([box(1.7, .095, .032, .010).move((0, .56 + .125 * k, -.245 - .040 * k), (-15, 0, 0)) for k in range(3)]), "rc_greenwood")
    q = []
    for x in (-.70, .70):
        q += [tube(W.crv([(x, 0, .30), (x, .20, .20), (x, .41, .27)], 4), .024, 6), tube(W.crv([(x, 0, -.34), (x, .22, -.20), (x, .42, -.21), (x, .66, -.30), (x, .92, -.38)], 4), .024, 6),
              tube([(x, .41, .27), (x, .41, -.21)], .022, 6), tube(W.crv([(x, .41, .27), (x, .58, .30), (x, .66, .20), (x, .65, -.05), (x, .64, -.28)], 4), .022, 6), W.torus(.06, .012, 14, 5).move((x, .53, .16), (0, 90, 0))]
    A(W.join(q), "rc_iron")


def garden(S):
    """the corner in front of the second hill, where a camera may stand on the ground: gravel path, mown grass, a round bed of geraniums, a bench, a lamp, a pay box and barrels of flowers"""
    r = np.random.default_rng(91)
    path = np.array([(84, 17.0), (74, 18.5), (64, 17.5), (54, 14.5), (44, 12.8), (30, 12.2), (10, 12.0), (-20, 12.2), (-48, 12.0)], float)
    p = W.crv(path, 8)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nn = np.stack([-t[:, 1], t[:, 0]], 1)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    w = 1.7 + .25 * np.sin(L * .7) + .15 * np.sin(L * 1.9)
    V = np.stack([np.c_[p + nn * (w * k)[:, None], L * 0 + .022 + .012 * (1 - k * k)] for k in (-1, -.5, 0, .5, 1)], 1)[..., [0, 2, 1]]
    m = G._up(sheet(V))
    m.uv = m.v[:, [0, 2]]
    S.add(m, "rc_ground", shadow=False)
    dist = lambda x, z: np.min(np.hypot(np.ravel(x)[:, None] - p[None, ::2, 0], np.ravel(z)[:, None] - p[None, ::2, 1]), 1).reshape(np.shape(x))
    bed = np.array([57.0, 22.5])
    ok = lambda x, z: (dist(x, z) > 1.72) & (np.hypot(x - bed[0], z - bed[1]) > 1.75)
    G.lawn(S, ok, None, box=(38, 80, 8.2, 42), n=2050, h=.20, seed=6, focus=(66, 34), fall=13.0, under=False)
    G.flowers(S, G.sprinkle(ok, (44, 78, 19, 42), 60, 3), ("daisy", "dandelion", "clover"), s=1.3, seed=2)
    S.add(W.torus(1.7, .10, 40, 6).move((bed[0], .07, bed[1]), (90, 0, 0)), "rc_conc")
    S.add(sphere(1.66, 24, 8, .26).move((bed[0], 0, bed[1])), "soil")
    n = 118
    a, q = np.arange(n) * 2.39996, 1.52 * np.sqrt((np.arange(n) + .5) / n)
    P = np.c_[bed[0] + np.cos(a) * q, .42 * np.sqrt(np.clip(1 - (q / 1.66) ** 2, 0, 1)) + .06, bed[1] + np.sin(a) * q]
    S.scatter(sphere(.20, 8, 4, .62), "rc_leafs", P, rot=np.c_[a * 0, a * 57, a * 0], scale=r.uniform(.8, 1.2, n))
    c = np.where((q < .62)[:, None], lin("#ffd23c"), np.where((q < 1.1)[:, None], lin("#e8291f"), lin("#fff4ea")))
    v, i_ = ST._ico(1)
    bl = Mesh(v * (.112 * (1 + .5 * (ST._n3(v + 4, .45, 6) - .5)))[:, None] * [1, .82, 1], i_)
    S.scatter(bl, "rc_tint", P + [0, .14, 0], rot=np.c_[a * 0, a * 9, a * 0], color=c, scale=r.uniform(.9, 1.3, n))
    _bench(S, (62.6, 0, 20.6), 168)
    _bench(S, (51.0, 0, 17.6), 158)
    R = W.Rec()                                                   # the pay box
    R.add(cyl(1.15, 2.75, seg=8), "rc_creamm")
    R.add(cyl(1.20, .95, seg=8), "rc_redm")
    R.add(cyl(1.26, .09, seg=8), "rc_gold", (0, .95, 0))
    R.add(box(1.0, .85, .10, .02), "rc_glass", (0, 1.15, 1.06))
    R.add(box(1.15, .07, .42, .02), "rc_deck", (0, 1.04, 1.18))
    R.add(_gores([(1.75, 2.75), (1.0, 3.25), (.35, 3.9), (.001, 4.0)], 8, 24, True), "rc_st_red")
    R.add(_scallop(1.75, 2.77, .26, 8), "rc_st_red")
    R.add(sphere(.17, 12, 8), "rc_gold", (0, 4.08, 0))
    _pennant(R, (0, 4.1, 0), 1.2, "rc_blue", .8)
    R.add(box(1.5, .36, .08, .02), "rc_navy", (0, 1.98, 1.13))
    W.put(S, R, (43.5, 0, 16.6), 28, None)
    M = trs((43.5, 0, 16.6), (0, 28, 0)) @ [0, 2.16, 1.17, 1]
    S.add(_word("TICKETS", .23, .03), "rc_cream", tuple(M[:3]), (0, 28, 0))
    for x, z in ((46.2, 17.2), (41.0, 15.6), (67.5, 21.2), (52.6, 11.2), (60.2, 13.2)):      # tubs of flowers
        S.add(lathe([(.30, 0), (.40, .28), (.38, .52), (.34, .52), (.30, .44), (.001, .46)], 14), "rc_tie", (x, 0, z))
        for y in (.12, .40):
            S.add(W.torus(.372 if y < .2 else .400, .014, 18, 4).move((x, y, z), (90, 0, 0)), "rc_iron")
        a, q = r.uniform(0, 6.28, 22), .34 * np.sqrt(r.random(22))
        P = np.c_[x + np.cos(a) * q, .56 + .18 * (1 - q / .34) + r.uniform(0, .05, 22), z + np.sin(a) * q]
        S.scatter(_gem(.12), "rc_leafs", P - [0, .05, 0], rot=np.c_[a * 20, a * 57, a * 11])
        S.scatter(_gem(.075), "rc_tint", P + [0, .07, 0], rot=np.c_[a * 33, a * 9, a * 40], color=np.array([lin(("#f27da0", "#ffd23c", "#e8291f")[int(x) % 3])]))
    for x, z in ((70.0, 15.4), (48.0, 10.4), (25.0, 9.6), (4.0, 9.6), (-18.0, 9.6)):        # lamps along the path
        S.add(lathe([(.17, 0), (.17, .22), (.09, .34), (.06, .7), (.05, 3.1), (.10, 3.18), (.12, 3.30), (.05, 3.36)], 10), "rc_navy", (x, 0, z))
        S.add(sphere(.20, 14, 10), "rc_lens", (x, 3.55, z))
        S.add(cyl(.09, .10, .03, 10), "rc_navy", (x, 3.74, z))


WHEEL, HELTER, ROUND, SWING = (47.5, -33.0), (37.0, -5.0), (32.5, 13.5), (30.5, 27.0)      # (d, a) of the rides
TENT, TENT2 = (43.0, 41.0), (41.0, -17.5)
SOLID = [((36, 52), 3.8), (WHEEL, 5.2), (HELTER, 4.4), (ROUND, 6.8), (SWING, 4.2), (TENT, 9.6), (TENT2, 6.6)]
N_SOLID = len(SOLID)


def _wagon(R, at, yaw, a, b, seed=1):
    """a showman's living wagon 5 m long with a bowed roof, carved gold trim, shutters and spoked wheels"""
    M = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0): R.add(m.move(p, q).move(rot=(0, yaw, 0)).move(at), mat)
    prof = [(-1.05, 0), (1.05, 0), (1.22, 1.75), (.9, 2.1), (.45, 2.3), (0, 2.36), (-.45, 2.3), (-.9, 2.1), (-1.22, 1.75)]
    M(extrude(prof, 4.8), a, (0, .95, 0), (0, 90, 0))
    t = np.linspace(-1, 1, 9)
    M(_two(sheet(np.stack([np.stack([t * 0 + x, 3.36 - .62 * np.abs(t) ** 2.2, t * 1.42], 1) for x in (-2.75, 2.75)])).outward((0, -9, 0))), "rc_creamm")
    for sg in (-1, 1):
        M(_bx(4.86, .10, .06), "rc_gold", (0, 1.55, sg * 1.13))
        M(_bx(4.86, .12, .06), "rc_gold", (0, 2.62, sg * 1.235))
        for x in (-1.35, .15, 1.65):
            M(_bx(.70, .78, .05), "rc_glass", (x, 1.74, sg * 1.185))
            for s_ in (-1, 1):
                M(_bx(.20, .86, .07), b, (x + s_ * .47, 1.70, sg * 1.19))
        for x in (-1.6, 1.6):
            M(W.torus(.52, .055, 18, 4), b, (x, .55, sg * 1.02))
            M(beams([(0, 0, 0)] * 8, [(math.cos(k * PI / 4) * .5, math.sin(k * PI / 4) * .5, 0) for k in range(8)], .06, .05, (0, 0, 1), 0), "rc_yellow", (x, .55, sg * 1.02))
            M(cyl(.12, .16, seg=8).move((0, 0, -.08), (90, 0, 0)), "rc_gold", (x, .55, sg * 1.02))
    M(_bx(.8, 1.75, .06), b, (2.43, 1.0, 0), (0, 90, 0))
    M(many(_bx(.7, .07, .26), [((0, .25 * k, 0 - .27 * k), (0, 0, 0), 1) for k in range(4)]), "rc_deck", (3.35, .1, 0), (0, 90, 0))
    M(tube([(-1.6, 3.2, .5), (-1.6, 3.95, .5)], .08, 6), "rc_dark")
    M(lathe([(.16, 3.9), (.02, 4.1)], 6), "rc_dark", (-1.6, 0, .5))


def _bandstand(R, at):
    """an eight-sided bandstand 7 m wide with iron pillars and a pointed roof"""
    M = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0): R.add(m.move(p, q).move(at), mat)
    M(cyl(3.6, .9, seg=8), "rc_wall", (0, -.02, 0))
    M(cyl(3.75, .14, seg=8), "rc_conc", (0, .88, 0))
    a = np.arange(8) * PI / 4 + PI / 8 * 0
    c = np.stack([np.cos(a) * 3.35, a * 0 + 1.0, np.sin(a) * 3.35], 1)
    M(beams(c, c + [0, 2.75, 0], .13, .13, cut=0), "rc_teal")
    d = np.roll(c, -1, 0)
    for y, w in ((.35, .05), (.95, .08), (2.45, .16)):
        M(beams((c + [0, y, 0])[:-1] if y < 2 else c + [0, y, 0], (d + [0, y, 0])[:-1] if y < 2 else d + [0, y, 0], w, .07, cut=0), "rc_creamm" if y < 2 else "rc_gold")
    M(_gores([(4.1, 3.6), (2.5, 4.5), (1.0, 5.3), (.9, 5.4)], 8, 8, True), "rc_st_green")
    M(cyl(.8, .7, seg=8), "rc_creamm", (0, 5.35, 0))
    M(_gores([(1.15, 6.0), (.4, 6.7), (.001, 7.2)], 8, 8, True), "rc_st_green")
    M(sphere(.18, 8, 6), "rc_gold", (0, 7.25, 0))
    for k in range(6):                                            # chairs and music stands
        b = k * PI / 5 + .1
        M(_bx(.42, .46, .42), "rc_redm", (math.cos(b) * 1.9, 1.02, -math.sin(b) * 1.9), (0, math.degrees(b), 0))


def fair(S):
    """rides, tents, stalls and bunting between the coaster and the sea"""
    del SOLID[N_SOLID:]
    helter(S, sea(*HELTER), YAW - 6)
    carousel(S, sea(*ROUND), 0)
    bigwheel(S, sea(*WHEEL), YAW + 24)
    swingboats(S, sea(*SWING), YAW + 62)
    R = W.Rec()
    tent(R, sea(*TENT), 7.2, 3.0, 8.2, "rc_st_blue", 24, "rc_redm")
    tent(R, sea(*TENT2), 4.2, 2.5, 6.0, "rc_st_gold", 16, "rc_blue")
    tent(R, sea(36, 52), 3.0, 2.2, 5.0, "rc_st_red", 12, "rc_yellow")
    k = 0
    st = ("rc_st_red", "rc_st_blue", "rc_st_gold", "rc_st_green", "rc_st_pink")
    for d, yaw, As in ((52.5, 0, (-22, -17, -12, -6.5, -1.5, 3.5, 9, 14, 19, 24.5, 30)), (41.0, 180, (3.0, 7.6, 24.2, 28.6))):
        for a in As:
            stall(R, sea(d, a), YAW + yaw, st[k % 5], k + 1, 3.4 + .5 * (k % 3))
            SOLID.append(((d, a), 2.7))
            k += 1
    for k, (d, a, y_, c, b) in enumerate(((26, 60, 74, "rc_greenwood", "rc_redm"), (34, 62.5, 80, "rc_redwood", "rc_teal"), (42.5, 60, 96, "rc_blue", "rc_yellow"), (41, -25.5, 20, "rc_teal", "rc_redm"))):
        _wagon(R, sea(d, a), YAW + y_, c, b, k)
        SOLID.append(((d, a), 3.4))
    _bandstand(R, sea(24.5, 48))
    SOLID.append(((24.5, 48), 4.2))
    W.put(S, R, (0, 0, 0), 0, None)
    # festoons of flags over the lane
    fl, cols = [], []
    cord = []
    r = np.random.default_rng(9)
    H_ = 5.4
    for a in np.arange(-24, 34, 7.2):
        p, q = np.array(sea(50.4, a, H_)), np.array(sea(42.8, a + 3.6, H_))
        for u in (p, q):
            S.add(tube([u * [1, 0, 1], u + [0, .3, 0]], [.075, .05], 6), "rc_creamm")
            S.add(sphere(.12, 7, 5), "rc_gold", u + [0, .36, 0])
        q2 = np.array(sea(50.4, a + 7.2, H_))
        for a_, b_ in ((p, q), (q, q2)):
            t = np.linspace(0, 1, 13)[:, None]
            c = a_ + (b_ - a_) * t - [0, 1, 0] * (4 * t * (1 - t)) * .9
            cord.append(tube(c, .018, 3, False))
            m = (c[1:] + c[:-1]) / 2
            fl.append(m)
            cols.append(np.full(len(m), math.degrees(math.atan2(-(b_ - a_)[2], (b_ - a_)[0]))))
    S.add(W.join(cord), "rc_creamm")
    fl, cols = np.vstack(fl), np.concatenate(cols)
    tri = extrude([(-.24, 0), (0, -.52), (.24, 0)], .018)
    pal = np.array([lin(c) for c in ("#e2382c", "#ffd040", "#2f78c4", "#fff6e6", "#2f9a68")])
    S.scatter(tri, "rc_tint", fl, rot=np.stack([cols * 0 + r.uniform(-14, 14, len(cols)), cols, cols * 0], 1), color=pal[np.arange(len(fl)) % 5])


def lanes(S):
    """paved lanes between the rides, flower beds on the lawns ringed with white stones, an ice cream cart, crates and barrels"""
    r = np.random.default_rng(101)
    w3 = lambda q: [(sea(d, a)[0], sea(d, a)[2]) for d, a in q]
    ways = [(w3([(46.8, -44), (46.8, -30), (46.6, -10), (46.9, 10), (46.8, 30)]), 2.1), (w3([(46.8, 20.4), (38, 20.6), (30, 20.2), (22, 17.5)]) + [(-2, -24.8), (-14, -20.6), (-28, -20.4), (-40, -20.8)], 1.55),
            ([(-4, -25.2), (6, -25.4), (16, -28.2), (27, -35.5), (40, -38), (56, -36), (74, -35)], 1.55)]
    lines = [W.crv(np.array(q, float), 14) for q, _ in ways]
    for j, (_, w) in enumerate(ways):
        p = lines[j]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        d = np.gradient(p, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        n = np.stack([-d[:, 1], d[:, 0]], 1)
        for o0, o1, y, mat in ((-w, w, .045 + .006 * j, "rc_paving"), (-w - .22, -w, .062, "rc_conc"), (w, w + .22, .062, "rc_conc")):
            m = G._up(sheet(np.stack([np.stack([p[:, 0] + n[:, 0] * o, L * 0 + y, p[:, 1] + n[:, 1] * o], 1) for o in (o0, o1)])))
            m.uv = np.stack([np.tile(L, 2), np.repeat([o0, o1], len(L))], 1)
            if mat == "rc_conc":                                  # the kerb is left out where another lane joins
                c = m.v[m.i].mean(1)
                for i, o in enumerate(lines):
                    if i != j:
                        o = np.stack([np.interp(np.linspace(0, len(o) - 1, 400), np.arange(len(o)), o[:, z]) for z in (0, 1)], 1)
                        m = ST._pick(m, np.min(np.hypot(c[:, 0:1] - o[None, :, 0], c[:, 2:3] - o[None, :, 1]), 1) > ways[i][1] + .16)
                        c = m.v[m.i].mean(1)
            S.add(m, mat, shadow=False)
    cols = [lin(c) for c in ("#e8291f", "#ffd23c", "#fff4ea", "#f27da0", "#8a5cc0")]
    for k, ((cx, cz), q, bed) in enumerate(LAWNS):
        if not bed:
            continue
        b = np.linspace(0, 2 * PI, int(q * 13), endpoint=False)   # white stones just inside the edge of the grass
        rad = np.full(len(b), q * .72)
        P = np.stack([cx + np.cos(b) * rad, b * 0 + .05, cz + np.sin(b) * rad / 1.25], 1)
        S.scatter(_gem(.19, False), "rc_creamm", P, rot=np.stack([b * 0, r.uniform(0, 90, len(b)), b * 0], 1), scale=r.uniform(.8, 1.2, len(b)))
        n = int(q * 22)                                          # a band of flowers inside them
        b, o = r.uniform(0, 2 * PI, n), r.uniform(.50, .67, n) * q
        P = np.stack([cx + np.cos(b) * o, b * 0 + .10, cz + np.sin(b) * o / 1.25], 1)
        S.scatter(_gem(.24, False), "rc_leafs", P, rot=np.stack([b * 0, b * 50, b * 0], 1), scale=r.uniform(.8, 1.3, n), shadow=False)
        S.scatter(_gem(.15, False), "rc_tint", P + [0, .20, 0], color=np.array([cols[int(i) % 5] for i in (o / q - .5) * 17.6 + k]), shadow=False)
        S.add(lathe([(.9, 0), (.95, .35), (.62, .45), (.30, .6), (.24, 1.2), (.75, 1.45), (.85, 1.62), (.6, 1.6), (.001, 1.5)], 12), "rc_conc", (cx, 0, cz))      # a stone urn in the middle
        b = np.arange(16) * 2.4
        P = np.stack([cx + np.cos(b) * .55 * np.sqrt(b / 38), 1.62 + .25 * (1 - b / 38), cz + np.sin(b) * .55 * np.sqrt(b / 38)], 1)
        S.scatter(_gem(.26), "rc_leafs", P)
        S.scatter(_gem(.17), "rc_tint", P + [0, .16, 0], color=np.array([cols[k % 5]]))
    R = W.Rec()
    at, yaw = (6.0, 0, -29.6), -25                                # the ice cream cart
    A = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0): R.add(m.move(p, q), mat, at, (0, yaw, 0))
    A(box(1.7, .85, .95, .06), "rc_blue", (0, .45, 0))
    A(box(1.8, .10, 1.05, .03), "rc_creamm", (0, 1.30, 0))
    A(box(1.3, .42, .06, .02), "rc_creamm", (0, .68, .48))
    A(box(1.3, .42, .06, .02), "rc_creamm", (0, .68, -.48))
    for x in (-.35, .35):
        A(lathe([(.24, 1.38), (.22, 1.52), (.05, 1.62), (.001, 1.70)], 10), "rc_gold", (x, 0, 0))
    for z in (-.6, .6):
        A(W.torus(.42, .05, 16, 4), "rc_redm", (0, .46, z))
        A(beams([(0, 0, 0)] * 6, [(math.cos(k * PI / 3) * .4, math.sin(k * PI / 3) * .4, 0) for k in range(6)], .05, .04, (0, 0, 1), 0), "rc_yellow", (0, .46, z))
    for x, z in ((-.8, -.45), (.8, -.45), (-.8, .45), (.8, .45)):
        A(cyl(.03, 1.2, seg=5), "rc_creamm", (x, 1.35, z))
    A(_gores([(1.35, 2.5), (.8, 2.85), (.12, 3.1), (.001, 3.12)], 8, 16, True), "rc_st_pink")
    A(_scallop(1.35, 2.52, .24, 8), "rc_st_pink")
    W.put(S, R, (0, 0, 0), 0, None)
    q = np.array([sea(d + r.uniform(-.3, .3), a + r.uniform(-1.0, 1.0)) for a in (5.3, 5.6, 26.4, 26.7, 0.2, -14, -9.2, 16.5, 22) for d in ((39.0, 40.2) if a in (5.3, 5.6, 26.4, 26.7, .2) else (55.2, 54.8))])
    j = np.arange(len(q)) % 3
    S.scatter(_bx(.62, .5, .5) + _bx(.40, .36, .40).move((.08, .5, .02), (0, 20, 0)), "rc_deck", q[j != 0], rot=np.stack([q[j != 0][:, 0] * 0, q[j != 0][:, 0] * 57 % 90, q[j != 0][:, 0] * 0], 1))
    S.scatter(lathe([(.24, 0), (.31, .40), (.24, .82), (.22, .78), (.001, .78)], 10), "rc_tie", q[j == 0])
    S.scatter(W.torus(.295, .018, 12, 4).move((0, .22, 0), (90, 0, 0)) + W.torus(.295, .018, 12, 4).move((0, .60, 0), (90, 0, 0)), "rc_iron", q[j == 0])


def turning(t, wheel_speed=9.0, carousel_speed=34.0):
    """{part: (pos, rot)} for everything that moves by itself in the fair at time t: big wheel (its gondolas stay upright), merry-go-round, swing boats, chain wheel, flags, gulls, steamer"""
    N, out = _REST, {}
    a = (wheel_speed * t) % 360
    p, q = N["wheel"]
    out["wheel"] = (p, (0, q[1], a))
    for k in range(12):
        out[f"gond{k}"] = (N[f"gond{k}"][0], (0, 0, -a + 2.5 * math.sin(t * 1.7 + k)))
    p, q = N["carousel"]
    out["carousel"] = (p, (0, (q[1] + carousel_speed * t) % 360, 0))
    for k in range(3):
        p, q = N[f"swing{k}"]
        out[f"swing{k}"] = (p, (0, q[1], 36 * math.sin(t * (1.75 + .07 * k) + k * 2.1)))
    p, _ = N["sprocket"]
    out["sprocket"] = (p, (0, 0, -math.degrees(2.3 * t / .32) % 360))
    for k in range(3):
        p, q = N[f"flag{k}"]
        out[f"flag{k}"] = (p, (0, q[1] + 11 * math.sin(t * 3.1 + k * 1.9), 3 * math.sin(t * 4.3 + k)))
    for k in range(6):
        p, q = N[f"gull{k}"]
        w = math.radians(q[1])
        v = 1.6 * t
        out[f"gull{k}"] = ((p[0] + math.cos(w) * v, p[1] + .5 * math.sin(t * .9 + k), p[2] - math.sin(w) * v), (q[0] + 8 * math.sin(t * .8 + k), q[1], q[2]))
    p, q = N["steamer"]
    out["steamer"] = ((p[0] + 1.6 * t * math.cos(math.radians(q[1])), p[1], p[2] - 1.6 * t * math.sin(math.radians(q[1]))), q)
    return out


def seacoaster(S):
    """the whole place: look "day". The front car stands a little over the crest"""
    S.room = [-90, 95, .3, 60, -150, 58]
    S.land = land
    HV.backdrop(S, ("pier",), 17)
    mats(S)
    g = lambda name, fn, *a, **k: T.get(S.texdir, "rc_" + name, fn, *a, **k)
    S.mat("rc_paving", "#ffffff", g("paving", T.slabs, "#dcc3a6", "#8d7860", 1024, 5, 33), 5.0, .85, bump=.4)
    S.mat("rc_wall", "#ffffff", g("wall", T.bricks, "#b9a88e", "#857660", 1024, 8, 34), 4.0, .9, bump=.5)
    S.mat("rc_brick", "#ffffff", g("brick", T.bricks, "#b4573c", "#d9c7a8", 1024, 12, 35), 2.4, .9)
    S.mat("rc_tiles", "#ffffff", g("tiles", T.shingles, "#a8543c", 1024, 12, 36), 3.4, .85, bump=.5)
    S.mat("rc_leafs", "#ffffff", g("leafs", T.blotch, "#5b9a38", "#2f6a26", "#a3cc56", 512, 26, 37), 1.6, .85, bump=.6, wind=.03)
    S.mat("rc_hill1", "#ffffff", g("hill1", T.blotch, "#86b552", "#5f9440", "#b5d273", 1024, 12, 38), 70.0, 1)
    S.mat("rc_hill2", "#ffffff", g("hill2", T.fields, 1024, 7, 39), 110.0, 1)
    S.mat("rc_hill3", "#7fae9a", rough=1)
    S.mat("rc_chalk", "#ffffff", g("chalk", T.strata, "#f1ead9", "#cfc3a8", "#fffaf0", 1024, 40), 26.0, .95, bump=.6)
    S.mat("rc_donkey", "#8f857d", rough=.9)
    S.mat("rc_smoke", "#d9d6d8", rough=1)
    S.mat("rc_ironp", "#3f6f78", rough=.5, metal=.2)
    S.mat("rc_gullw", "#c3cbd6", rough=.5)
    grounds(S)
    water(S)
    pier(S)
    seafront(S)
    town(S)
    boats(S)
    sky(S)
    fair(S)
    lanes(S)
    people(S)
    station(S)
    fence(S)
    garden(S)
    track(S)
    trestle(S)
    s = CREST + 2.0
    for k in range(3):
        p, r = run(s - k * GAP)
        car(S, f"car{k}", p, r, k == 0)
    things(S)
    for k, h in enumerate(HIPS):
        for j in range(3):
            S.spot(f"seat{j}{'LR'[k]}", on_car(s, h, j), 0)
    S.spot("ground_front", (64, 0, 40), 0)
    S.spot("promenade", sea(61, 10, .16), YAW)
    S.spot("pier", sea(100, PIER_A, .55), YAW + 180)
    _REST.clear()
    _REST.update({k: (tuple(float(x) for x in v["at"]), tuple(float(x) for x in v["rot"])) for k, v in S.nodes.items()})


_REST = {}
