"""A small modern physics lab, built for a short experiment on a bench.

    "set": "labroom", "look": "indoor"

The camera stands at +z and looks towards -z. A lab bench runs across the picture (top at y = .92, x from -1.7 to 1.7,
z from -.4 to .4). On it: a shallow tray of pale dry sand, a toy sledge with three weights (node lb_sled) pulled by a
string into a pull tester, a big dial gauge at the back (node lb_needle), a beaker of blue water (node lb_beaker).

Moving parts the plan can key (positions are the constants below):
    lb_sled    slides from SLED_AT (x = SLED_X0) to x = SLED_X1; its string shortens by sliding into the pull tester
    lb_heap    child of lb_sled: sand pushed up in front of the runners; parked at HEAP_DOWN, key it to HEAP_UP
    lb_wet     damp strip along the path, 4 mm above the sand; parked at WET_OFF, key it to WET_ON
    lb_needle  pointer of the dial; turn it about z: NEEDLE_REST (zero, left), NEEDLE_WET (green), NEEDLE_DRY (red)
    lb_beaker  stands at BEAKER_AT; lift and tip it
    lb_pulley  the little wheel the string runs over; give it "spin": [0, 0, PULLEY_SPIN] while the sledge moves
Spots: lb_sci, lb_sci2 (behind the bench, facing the camera).
"""
import math
import numpy as np
import cv2
import looks
import props as P
import tex as T
from kit import Mesh, box, cyl, lathe, sphere, sheet, ground, extrude, tube, sag
import kit
import pourwater as WA

# ---------------------------------------------------------------- measures (metres)
X0, X1, ZB, ZF, H = -3.4, 3.4, -1.9, 11.0, 3.2                     # room: side walls, back wall, how far walls and ceiling reach, height
DADO = 1.2                                                        # top of the tiled band on the walls
WX0, WX1, WY0, WY1 = 1.05, 2.55, 1.2, 2.45                        # window in the back wall
BX0, BX1, BY0, BY1 = -1.5, .7, 1.34, 2.5                          # whiteboard
BENCH_Y, BENCH_X0, BENCH_X1, BENCH_D = .92, -1.7, 1.7, .8
TRAY_X0, TRAY_X1, TRAY_Z, TRAY_D = -1.45, .25, .10, .46           # outer size of the sand tray: 1.7 x .46
SAND_Y = BENCH_Y + .042                                           # top of the sand
TRAY_MID = [round((TRAY_X0 + TRAY_X1) / 2, 3), SAND_Y, TRAY_Z]    # a point to aim the camera at
SLED_Z = TRAY_Z
SLED_X0, SLED_X1, SLED_Y = -1.22, -.07, SAND_Y                    # the sledge node: start, end, height (its origin lies on the sand)
SLED_AT = [SLED_X0, SLED_Y, SLED_Z]
SLED_END = [SLED_X1, SLED_Y, SLED_Z]
SLED_LEN = .29
HEAP_UP, HEAP_DOWN = [0, 0, 0], [0, -.30, 0]                      # lb_heap, in the sledge's own metres
HEAP_HALF = [0, -.030, 0]                                         # half grown
WET_ON, WET_OFF = [0, SAND_Y, SLED_Z], [0, SAND_Y - .30, SLED_Z]  # lb_wet
PULL_X0, PULL_X1 = .27, 1.66                                      # the pull tester: pulley block at its left end, motor at its right
STRING_Y = .052                                                   # height of the string over the sand
PULLEY_AT = [.305, SAND_Y + STRING_Y - .029, SLED_Z]
PULLEY_SPIN = -420                                                # degrees per second about z for a brisk pull
GAUGE_AT = [-.2, 1.46, -.28]                                      # middle of the dial (it is .5 across)
NEEDLE_AT = [GAUGE_AT[0], GAUGE_AT[1], GAUGE_AT[2] + .052]
NEEDLE_REST, NEEDLE_WET, NEEDLE_DRY, NEEDLE_MAX = 118, 62, -88, -118    # degrees about z: zero at the left, green, red, end stop
BEAKER_AT = [.50, BENCH_Y, -.25]
SCI_AT, SCI2_AT = (.45, 0, -.62), (-1.1, 0, -.7)
POUR_H = .20                                                      # lb_pour: how far the water falls from the tipped beaker to the sand
WET_SPOTS = 5                                                     # lb_wspot0.. : the first round wet spots, small to as wide as the strip; lb_wfront0/1: the round ends of the damp, they run left and right
WET_N = 48                                                        # lb_wet is laid in this many pieces, lb_wet0 (left) .. lb_wet8
SAND = "#b39d76"                                                  # the dry sand of the tray, for dust and thrown grains in the plan
WET = "#7d5236"
WATER = "#2f7fe0"


# ---------------------------------------------------------------- small helpers
def _hx(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def _join(ms):
    k = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + q for m, q in zip(ms, k)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


class _Bag:
    """collects pieces and adds them as one mesh per material and node, so the place stays a few dozen draws"""

    def __init__(s, S):
        s.S, s.d = S, {}

    def __call__(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, node=None, shadow=True):
        if mat not in s.S.mats:
            raise KeyError("unknown material " + mat)
        s.d.setdefault((mat, node, shadow), []).append(m.move(at, rot, scale))

    def flush(s):
        for (mat, node, sh), ms in s.d.items():
            s.S.add(_join(ms), mat, node=node, shadow=sh)
        s.d = {}


def _az(m):
    """a shape built round the y axis, turned so that its axis points at the camera (+z)"""
    return m.move(rot=(90, 0, 0))


def _ax(m):
    """the same, axis along +x"""
    return m.move(rot=(0, 0, -90))


def _pic(w, h):
    """a flat picture facing +z with the whole texture on it, centred on its bottom edge"""
    return Mesh([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, h, 0], [-w / 2, h, 0]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


def _disc(r, n=48):
    a = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    v = np.vstack([[0, 0, 0], np.stack([np.cos(a) * r, np.sin(a) * r, a * 0], 1)])
    uv = np.vstack([[.5, .5], np.stack([.5 + .5 * np.cos(a), .5 + .5 * np.sin(a)], 1)])
    return Mesh(v, np.array([[0, k + 1, (k + 1) % n + 1] for k in range(n)]), uv=uv)


def _sector(r0, r1, a0, a1, n=16):
    """outline of a piece of a ring; angles in degrees, counted anticlockwise from straight up (as the needle turns)"""
    a = np.radians(np.linspace(a0, a1, n))
    return np.vstack([np.stack([-np.sin(a) * r1, np.cos(a) * r1], 1), np.stack([-np.sin(a[::-1]) * r0, np.cos(a[::-1]) * r0], 1)])


def _ring(r, t, n=20, seg=6):
    """a closed hoop of round bar lying flat (axis y)"""
    a = np.linspace(0, 2 * math.pi, n + 1)
    return tube(np.stack([np.cos(a) * r, a * 0, np.sin(a) * r], 1), t, seg, caps=False)


def _surface(x0, x1, z0, z1, nx, nz, fn):
    x, z = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(z0, z1, nz))
    return sheet(np.stack([x, fn(x, z), z], 2), flip=True)


def _sand_h(x, z):
    """ripples of the loose sand; the lane the sledge runs in is raked flat"""
    k = np.clip((np.abs(z - SLED_Z) - .088) / .05, 0, 1)
    k = k * k * (3 - 2 * k)
    rip = .0036 * np.sin(x * 2 * np.pi / .062 + 1.4 * np.sin(z * 2 * np.pi / .33)) + .0013 * np.sin(x * 2 * np.pi / .023 + z * 37)
    return rip * k


# ---------------------------------------------------------------- painted textures (all our own drawings, no words)
def _tex_floor(n=1024, k=4, seed=3):
    """vinyl lab tiles in two blue-greys with terrazzo chips and dark joints"""
    r = np.random.default_rng(seed)
    s = n // k
    x = np.zeros((n, n, 3), np.float32)
    for a in range(k):
        for b in range(k):
            x[a * s:(a + 1) * s, b * s:(b + 1) * s] = np.array(_hx("#6f8a99" if (a + b) % 2 else "#8ea5ae"), np.float32) * r.uniform(.95, 1.05)
    x = T.done(x * (.92 + .16 * T.noise(n, 6, seed, 4))[..., None])
    for _ in range(3000):
        c = tuple(int(v) for v in r.integers(0, n, 2))
        cv2.circle(x, c, int(r.integers(1, 4)), (_hx("#b9c6c6"), _hx("#55697a"), _hx("#b3a384"))[int(r.integers(3))], -1, cv2.LINE_AA)
    for q in range(k + 1):
        p = min(q * s, n - 1)
        cv2.line(x, (p, 0), (p, n - 1), _hx("#44525c"), 7)
        cv2.line(x, (0, p), (n - 1, p), _hx("#44525c"), 7)
    return x


def _tex_ceil(n=1024, k=4, seed=4):
    """hung ceiling tiles with pin holes and a dark grid"""
    r = np.random.default_rng(seed)
    x = T.done(np.array(_hx("#a9b3b0"), np.float32) * (.93 + .12 * T.noise(n, 5, seed, 3))[..., None])
    for _ in range(5200):
        cv2.circle(x, tuple(int(v) for v in r.integers(0, n, 2)), 2, _hx("#7f8a88"), -1, cv2.LINE_AA)
    s = n // k
    for q in range(k + 1):
        p = min(q * s, n - 1)
        cv2.line(x, (p, 0), (p, n - 1), _hx("#6c7775"), 9)
        cv2.line(x, (0, p), (n - 1, p), _hx("#6c7775"), 9)
    return x


def _tex_tile(n=1024, k=8, seed=6):
    """glazed wall tiles: each a little different, a lit top edge and a grey joint"""
    r = np.random.default_rng(seed)
    s = n // k
    x = np.zeros((n, n, 3), np.float32)
    for a in range(k):
        for b in range(k):
            c = np.array(_hx("#a2b7b2"), np.float32) * r.uniform(.93, 1.05)
            x[a * s:(a + 1) * s, b * s:(b + 1) * s] = c
            x[a * s + 5:a * s + 11, b * s + 6:(b + 1) * s - 6] = c * 1.10
            x[(a + 1) * s - 12:(a + 1) * s - 6, b * s + 6:(b + 1) * s - 6] = c * .90
    x = T.done(x * (.96 + .08 * T.noise(n, 9, seed, 3))[..., None])
    for q in range(k + 1):
        p = min(q * s, n - 1)
        cv2.line(x, (p, 0), (p, n - 1), _hx("#7d8f8d"), 8)
        cv2.line(x, (0, p), (n - 1, p), _hx("#7d8f8d"), 8)
    return x


def _tex_ruler(w=512, h=64):
    """yellow measuring tape: ticks only"""
    x = np.full((h, w, 3), _hx("#e0b12a"), np.uint8)
    for k in range(10):
        p = int((k + .5) * w / 10)
        cv2.line(x, (p, 0), (p, h - 1), _hx("#231f22"), 12 if k % 5 == 0 else 5)
    return x


def _wobble(pts, r, amp=2.0, n=40):
    """a hand-drawn line through points"""
    p = np.asarray(pts, np.float32)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, t[-1], n)
    q = np.stack([np.interp(u, t, p[:, 0]), np.interp(u, t, p[:, 1])], 1)
    return np.int32(q + r.normal(0, amp, q.shape))


def _drop(x, c, s, col):
    cx, cy = c
    cv2.circle(x, (cx, cy), s, col, -1, cv2.LINE_AA)
    cv2.fillPoly(x, [np.int32([(cx - s + 1, cy - 2), (cx + s - 1, cy - 2), (cx, cy - int(s * 2.4))])], col, cv2.LINE_AA)


def _tex_board(w=1024, h=540, seed=5):
    """the whiteboard: pull force against water, a dip at 'a little water'. Marker drawing, pictures instead of words."""
    r = np.random.default_rng(seed)
    x = T.done(np.array(_hx("#a1acaa"), np.float32) * (.95 + .08 * T.noise(1024, 5, seed, 3)[:h, :w])[..., None])
    for _ in range(7):                                            # ghosts of wiped drawings
        p = r.uniform([40, 40], [w - 40, h - 40])
        cv2.polylines(x, [_wobble([p, p + r.normal(0, 90, 2), p + r.normal(0, 130, 2)], r, 6, 24)], False, _hx("#a0abb2"), 9, cv2.LINE_AA)
    ink, blue, red, green, sand = _hx("#272c36"), _hx("#1d5fc6"), _hx("#d2382a"), _hx("#2c9654"), _hx("#c99a4e")
    ox, oy, ex, ey = 130, 420, 770, 56
    cv2.polylines(x, [_wobble([(ox, oy), (ex + 30, oy)], r, 1.6)], False, ink, 8, cv2.LINE_AA)      # axes with arrow heads
    cv2.polylines(x, [_wobble([(ox, oy), (ox, ey - 16)], r, 1.6)], False, ink, 8, cv2.LINE_AA)
    cv2.fillPoly(x, [np.int32([(ex + 52, oy), (ex + 22, oy - 15), (ex + 22, oy + 15)])], ink, cv2.LINE_AA)
    cv2.fillPoly(x, [np.int32([(ox, ey - 38), (ox - 15, ey - 8), (ox + 15, ey - 8)])], ink, cv2.LINE_AA)
    um, f0, fm, f1 = .30, .74, .30, .97                           # where the dip is; force when dry, at the dip, when soaked
    u = np.linspace(0, 1, 60)
    f = np.where(u < um, fm + (f0 - fm) * ((um - u) / um) ** 2, fm + (f1 - fm) * (np.clip(u - um, 0, 1) / (1 - um)) ** 1.7)
    px, py = ox + 34 + u * (ex - ox - 60), oy - 14 - f * (oy - ey - 40)
    cv2.polylines(x, [np.int32(np.stack([px, py], 1) + r.normal(0, 1.2, (60, 2)))], False, blue, 12, cv2.LINE_AA)
    k = int(np.argmin(f))
    mx, my = int(px[k]), int(py[k])
    for a in range(ox + 12, mx - 44, 34):                         # dashed line from the lowest point to the force axis
        cv2.line(x, (a, my), (a + 18, my), green, 6, cv2.LINE_AA)
    for a in range(ox + 12, int(px[0]) + 60, 34):
        cv2.line(x, (a, int(py[0])), (a + 18, int(py[0])), _hx("#8a9299"), 5, cv2.LINE_AA)
    cv2.ellipse(x, (mx, my), (44, 38), 0, 0, 360, red, 7, cv2.LINE_AA)
    cv2.polylines(x, [_wobble([(mx + 150, my + 64), (mx + 52, my + 22)], r, 1.5, 12)], False, red, 7, cv2.LINE_AA)
    cv2.fillPoly(x, [np.int32([(mx + 40, my + 16), (mx + 72, my + 14), (mx + 58, my + 42)])], red, cv2.LINE_AA)
    for j in (6, 16, 28, 40, 52):                                 # points measured along the curve
        cv2.circle(x, (int(px[j]), int(py[j])), 9, ink, -1, cv2.LINE_AA)
    yb = oy + 56                                                  # under the water axis: dry (a dotted heap), then one, two, four drops
    cv2.ellipse(x, (int(px[2]) + 6, yb + 12), (30, 20), 0, 180, 360, sand, -1, cv2.LINE_AA)
    cv2.ellipse(x, (int(px[2]) + 6, yb + 12), (30, 20), 0, 180, 360, ink, 4, cv2.LINE_AA)
    for n_, j in ((1, k), (2, 36), (4, 56)):
        for q in range(n_):
            _drop(x, (int(px[j] + (q - (n_ - 1) / 2) * 30), yb + 8), 11, blue)
    sx, sy = 38, 92                                               # beside the force axis: a little sledge with an arrow
    cv2.polylines(x, [np.int32([(sx - 26, sy), (sx + 18, sy), (sx + 34, sy - 16)])], False, ink, 6, cv2.LINE_AA)
    cv2.rectangle(x, (sx - 20, sy - 26), (sx + 12, sy - 8), sand, -1)
    cv2.rectangle(x, (sx - 20, sy - 26), (sx + 12, sy - 8), ink, 4)
    cv2.arrowedLine(x, (sx + 40, sy - 20), (sx + 82, sy - 20), red, 6, cv2.LINE_AA, tipLength=.4)
    gx, gy = 880, 110                                             # right: two grains with a water bridge, and three in dry air
    for c in ((gx - 42, gy), (gx + 42, gy)):
        cv2.circle(x, c, 40, sand, -1, cv2.LINE_AA)
        cv2.circle(x, c, 40, ink, 5, cv2.LINE_AA)
    cv2.fillPoly(x, [np.int32([(gx - 16, gy - 26), (gx, gy - 12), (gx + 16, gy - 26), (gx + 16, gy + 26), (gx, gy + 12), (gx - 16, gy + 26)])], blue, cv2.LINE_AA)
    for c in ((gx - 52, gy + 150), (gx + 34, gy + 132), (gx - 2, gy + 216)):
        cv2.circle(x, c, 34, sand, -1, cv2.LINE_AA)
        cv2.circle(x, c, 34, ink, 5, cv2.LINE_AA)
    cv2.polylines(x, [_wobble([(gx - 96, gy + 70), (gx + 96, gy + 70)], r, 1.5, 14)], False, _hx("#8a9299"), 5, cv2.LINE_AA)
    return x


def _tex_dial(n=512):
    """the paper face of the dial: fine ticks, two thin rings and a small weight drawn at the bottom"""
    x = np.zeros((n, n, 3), np.uint8)
    c = n // 2
    cv2.circle(x, (c, c), c - 1, _hx("#b6af95"), -1, cv2.LINE_AA)
    ink = _hx("#2a2c33")
    for k in range(-125, 126, 5):
        a = math.radians(k)
        d = np.array([-math.sin(a), -math.cos(a)])
        p, q = c + d * c * (.60 if k % 25 else .56), c + d * c * .70
        cv2.line(x, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), ink, 3 if k % 25 else 5, cv2.LINE_AA)
    cv2.ellipse(x, (c, c), (int(c * .52), int(c * .52)), -90, -125, 125, ink, 3, cv2.LINE_AA)
    cv2.circle(x, (c, c), int(c * .95), _hx("#8d8468"), 4, cv2.LINE_AA)
    wy = int(c * 1.52)                                            # a hanging weight: what the dial measures
    cv2.fillPoly(x, [np.int32([(c - 26, wy + 24), (c + 26, wy + 24), (c + 17, wy - 14), (c - 17, wy - 14)])], ink, cv2.LINE_AA)
    cv2.circle(x, (c, wy - 24), 10, ink, 4, cv2.LINE_AA)
    return x


def _tex_scope(w=256, h=192, seed=8):
    """the screen of the data logger: a force trace that drops to about half"""
    r = np.random.default_rng(seed)
    x = np.full((h, w, 3), _hx("#0c2a22"), np.uint8)
    for a in range(0, w, 32):
        cv2.line(x, (a, 0), (a, h), _hx("#1c5a45"), 1)
    for a in range(0, h, 32):
        cv2.line(x, (0, a), (w, a), _hx("#1c5a45"), 1)
    u = np.arange(10, w - 8, 3)
    y = np.where(u < w * .46, 46, np.where(u < w * .56, 46 + (u - w * .46) / (w * .10) * 68, 114)) + r.normal(0, 2.4, len(u))
    cv2.polylines(x, [np.int32(np.stack([u, y], 1))], False, _hx("#8dffb0"), 3, cv2.LINE_AA)
    return cv2.addWeighted(x, 1, cv2.GaussianBlur(x, (0, 0), 4), .7, 0)


def _tex_poster(w=512, h=672, seed=9):
    """wall poster: loose dry grains above, grains held by little water bridges below"""
    r = np.random.default_rng(seed)
    x = np.zeros((h, w, 3), np.uint8)
    x[:] = _hx("#2b5f88")
    x[h // 2:] = _hx("#1f4a70")
    sand, ink, blue = _hx("#d1a55c"), _hx("#1c2330"), _hx("#7fd0f0")
    ip = lambda q: (int(q[0]), int(q[1]))
    for half in range(2):
        pts = []
        for _ in range(400):
            p = r.uniform([50, 46 + half * h / 2], [w - 50, h / 2 - 46 + half * h / 2])
            if all(np.hypot(*(p - q)) > (66 if half else 84) for q in pts):
                pts.append(p)
        if half:
            for a in pts:
                for b in pts:
                    if 0 < np.hypot(*(a - b)) < 96:
                        cv2.line(x, ip(a), ip(b), blue, 22, cv2.LINE_AA)
        for p in pts:
            cv2.circle(x, ip(p), 31, sand, -1, cv2.LINE_AA)
            cv2.circle(x, ip(p), 31, ink, 4, cv2.LINE_AA)
            cv2.ellipse(x, ip(p), (20, 20), 0, 200, 260, _hx("#f0d090"), 5, cv2.LINE_AA)
    cv2.rectangle(x, (8, 8), (w - 9, h - 9), _hx("#d9c48e"), 8)
    return x


def _tex_cork(n=512, seed=10):
    r = np.random.default_rng(seed)
    x = T.done(T.paint("#b98a52", "#9a6f3e", "#cda267", T.noise(n, 30, seed, 3)))
    for _ in range(1500):
        cv2.circle(x, tuple(int(v) for v in r.integers(0, n, 2)), int(r.integers(1, 4)), _hx("#7d5830"), -1, cv2.LINE_AA)
    return x


# ---------------------------------------------------------------- materials
def _tex_sand(n=1024):
    """fine sand at toy scale: no pebbles, only a grain of light and dark dots"""
    x = np.asarray(T.blotch(SAND, "#9a835c", "#c5b48e", n, 9, 21, 0), np.float32) * (.9 + .2 * T.noise(n, 300, 5, 2)[..., None])
    r = np.random.default_rng(6)
    for v in (1.16, .80):
        x[r.integers(0, n, 2600), r.integers(0, n, 2600)] *= v
    return T.done(x)


def mats(S):
    """every material of the lab; all names start with lb_. Safe to call twice."""
    P.mats(S)
    g = lambda n, f, *a, **k: T.get(S.texdir, "lb_" + n, f, *a, **k)
    S.mat("lb_sand", "#ffffff", g("sand_f", _tex_sand), .25, .95, bump=.22)
    S.mat("lb_wet_edge", "#a87f50", rough=.6)
    S.mat("lb_wet_dk", "#5c3b22", rough=.4)
    S.mat("lb_sand_red", "#ffffff", g("sand_red", T.blotch, "#c4764a", "#a55a36", "#d99468", 1024, 9, 22, 400, "#8f4c2c"), .5, .95, bump=.5)
    S.mat("lb_sand_grey", "#ffffff", g("sand_grey", T.blotch, "#9c988c", "#7f7b70", "#b6b2a4", 1024, 9, 23, 400, "#6a665c"), .5, .95, bump=.5)
    S.mat("lb_wet", "#ffffff", g("wet_c", T.blotch, "#8f653f", "#76512f", "#a2784c", 1024, 8, 24, 0), .5, .30, bump=.4)
    S.mat("lb_floor", "#ffffff", g("floor", _tex_floor), 2.4, .5, bump=.45)
    S.mat("lb_ceil", "#ffffff", g("ceil", _tex_ceil), 2.4, .95, bump=.4)
    S.mat("lb_tile", "#ffffff", g("tile_b", _tex_tile), 1.2, .35, bump=.55)
    S.mat("lb_wall", "#ffffff", g("wall", T.blotch, "#93b9b0", "#7fa69d", "#a6c8bf", 1024, 4, 27), 3.0, .92, bump=.3)
    S.mat("lb_top", "#ffffff", g("top", T.blotch, "#3a464e", "#2e383f", "#48565e", 1024, 9, 28, 260, "#5d6b72"), 1.0, .36, bump=.3)
    S.mat("lb_lam", "#ffffff", g("lam", T.blotch, "#2f6486", "#28587a", "#3a7195", 1024, 5, 29), 2.0, .55, bump=.2)
    S.mat("lb_front", "#ffffff", g("front", T.blotch, "#3d93a4", "#348696", "#4aa2b2", 1024, 5, 30), 2.0, .5, bump=.2)
    S.mat("lb_wood", "#ffffff", g("wood", T.planks, "#c98c4c", 1024, 6, 33, "#5a3418", False), .12, .7, bump=.5)
    S.mat("lb_wood_dk", "#ffffff", g("wood_dk", T.planks, "#96602f", 1024, 6, 34, "#3f2412", False), .12, .7, bump=.5)
    S.mat("lb_cork", "#ffffff", g("cork", _tex_cork), .6, .95, bump=.5)
    S.mat("lb_ruler", "#ffffff", g("ruler", _tex_ruler), .1, .6)
    S.mat("lb_board", "#ffffff", g("board_c", _tex_board), 1.0, .32)
    S.mat("lb_dial", "#ffffff", g("dial_c", _tex_dial), 1.0, .6)
    S.mat("lb_poster", "#ffffff", g("poster", _tex_poster), 1.0, .7)
    S.mat("lb_scope", "#ffffff", g("scope", _tex_scope), 1.0, kind="flat", emit=1.0)
    for n, c, r, m in (("lb_trim", "#56707d", .6, 0), ("lb_frame", "#4b616d", .5, .2), ("lb_sill", "#a3a9a4", .6, 0), ("lb_blind", "#d6a546", .8, 0),
                       ("lb_alu", "#a3adb4", .38, .5), ("lb_galv", "#8f9ca3", .45, .5), ("lb_steel", "#b4bcc4", .28, .7), ("lb_steel_dk", "#48545e", .4, .4),
                       ("lb_plastic_dk", "#2c3138", .6, 0), ("lb_instr", "#b3ae9b", .6, 0), ("lb_orange", "#e08a1e", .45, .1), ("lb_trunk", "#a6aca6", .6, 0),
                       ("lb_paper", "#c6c0aa", .9, 0), ("lb_rope", "#d8c08c", .95, 0), ("lb_string", "#cf3a2c", .8, 0), ("lb_gauge", "#1f4f78", .35, .3),
                       ("lb_green", "#2f9a50", .5, 0), ("lb_yellow", "#e0a81f", .5, 0), ("lb_red", "#cf3a28", .5, 0), ("lb_ink", "#23262c", .5, 0),
                       ("lb_needle", "#1b1d22", .4, .2), ("lb_seat", "#b4472e", .55, 0), ("lb_felt", "#2e62a8", .95, 0), ("lb_mark", "#cfd6d4", .6, 0),
                       ("lb_far", "#7f98b4", .9, 0), ("lb_cab_blue", "#2f6fc0", .5, 0), ("lb_cab_yel", "#e0b020", .5, 0), ("lb_cab_gry", "#3a4047", .6, 0), ("lb_cab_org", "#e07a28", .5, 0)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("lb_glass", "#bfe4ee", rough=.06, alpha=.26)
    S.mat("lb_pane", "#cfe9f4", rough=.05, alpha=.13)
    S.mat("lb_water", WATER, rough=.12, alpha=.9)
    S.mat("lb_glow", "#f0d8a2", kind="flat", emit=1.0)


# ---------------------------------------------------------------- the room
def _shell(S, B):
    W, zm, zl = X1 - X0, (ZB + ZF) / 2, ZF - ZB
    S.add(ground(W + 1.6, 14.4, 1).move((0, 0, 5.0)), "lb_floor")
    S.add(ground(W, zl + .4, 1).move((0, H, zm), (180, 0, 0)), "lb_ceil", shadow=False)
    B(box(W + .4, DADO, .24, 0), "lb_tile", (0, 0, ZB - .12))                                       # back wall, in four pieces round the window
    B(box(WX0 - X0 + .2, H - DADO, .24, 0), "lb_wall", ((WX0 + X0 - .2) / 2, DADO, ZB - .12))
    B(box(X1 + .2 - WX1, H - DADO, .24, 0), "lb_wall", ((X1 + .2 + WX1) / 2, DADO, ZB - .12))
    B(box(WX1 - WX0, H - WY1, .24, 0), "lb_wall", ((WX0 + WX1) / 2, WY1, ZB - .12))
    for x, sh in ((X0 - .1, True), (X1 + .1, False)):                                               # the sun comes in over the right wall
        B(box(.2, DADO, zl, 0), "lb_tile", (x, 0, zm), shadow=sh)
        B(box(.2, H - DADO, zl, 0), "lb_wall", (x, DADO, zm), shadow=sh)
    B(box(WX0 - .1 - X0, .04, .03, .008), "lb_trim", ((WX0 - .1 + X0) / 2, DADO - .01, ZB + .015))  # rail on top of the tiles, skirting
    B(box(X1 - WX1 - .1, .04, .03, .008), "lb_trim", ((X1 + WX1 + .1) / 2, DADO - .01, ZB + .015))
    B(box(W, .11, .025, .008), "lb_trim", (0, 0, ZB + .012))
    for x in (X0 + .015, X1 - .015):
        B(box(.03, .04, zl, .008), "lb_trim", (x, DADO - .01, zm))
        B(box(.025, .11, zl, .008), "lb_trim", (x, 0, zm))
    B(box(W, .06, .05, .01), "lb_trim", (0, H - .06, ZB + .025))                                    # cornice


def _window(S, B):
    wc, ww, wh = (WX0 + WX1) / 2, WX1 - WX0, WY1 - WY0
    for y in (WY0 - .03, WY1 - .03):                              # casing on the room side
        B(box(ww + .16, .07, .035, .008), "lb_frame", (wc, y, ZB + .017))
    for x in (WX0 - .045, WX1 + .045):
        B(box(.07, wh + .07, .035, .008), "lb_frame", (x, WY0 - .03, ZB + .017))
    z = ZB - .11                                                  # the sash sits deep in the wall
    for y in (WY0, WY1 - .05, 2.06):
        B(box(ww, .05, .05, .006), "lb_frame", (wc, y, z))
    for x in (WX0 + .025, WX1 - .025, wc):
        B(box(.05, wh, .05, .006), "lb_frame", (x, WY0, z))
    B(_pic(ww, wh), "lb_pane", (wc, WY0, z - .012), shadow=False)
    B(box(ww + .2, .04, .36, .012), "lb_sill", (wc, WY0 - .04, ZB - .04))
    slat = box(ww - .08, .004, .05, 0)                            # a blind, drawn half way down the top light
    for k in range(8):
        B(slat, "lb_blind", (wc, WY1 - .10 - k * .042, ZB - .045), (24, 0, 0))
    B(box(ww - .04, .05, .07, .008), "lb_frame", (wc, WY1 - .06, ZB - .045))
    B(box(ww - .08, .022, .03, .006), "lb_frame", (wc, WY1 - .10 - 8 * .042, ZB - .045))
    for x in (wc - .5, wc + .5):
        B(cyl(.0025, .40, seg=5), "lb_plastic_dk", (x, WY1 - .46, ZB - .022))
    B(cyl(.002, .62, seg=5), "lb_plastic_dk", (WX1 - .09, WY1 - .70, ZB - .02))
    B(sphere(.012, 8, 6), "lb_blind", (WX1 - .09, WY1 - .71, ZB - .02))
    # on the sill: a plant, two books and an hourglass
    px, py, pz = WX0 + .26, WY0, ZB + .04
    B(lathe([(.001, 0), (.06, 0), (.085, .12), (.092, .12), (.092, .14), (.075, .14), (.07, .125), (.001, .125)], 16), "clay", (px, py, pz))
    for k, (dx, dy, dz, r_) in enumerate(((0, .20, 0, .075), (-.07, .17, .02, .055), (.07, .18, -.01, .06), (.02, .27, .01, .05), (-.03, .25, -.03, .045))):
        B(sphere(r_, 10, 7, 1.25), ("leaf", "leaf_light", "leaf_dark")[k % 3], (px + dx, py + dy, pz + dz))
    B(box(.24, .04, .17, .006), "red", (WX1 - .55, WY0, ZB + .03), (0, 12, 0))
    B(box(.22, .035, .16, .006), "lb_felt", (WX1 - .54, WY0 + .04, ZB + .03), (0, -8, 0))
    hx_, hz_ = WX1 - .22, ZB + .05
    for y in (0, .15):
        B(cyl(.045, .012, seg=14), "wood_dark", (hx_, WY0 + y, hz_))
    for a in range(3):
        B(cyl(.004, .15, seg=5), "brass", (hx_ + .037 * math.cos(a * 2.094), WY0 + .006, hz_ + .037 * math.sin(a * 2.094)))
    B(lathe([(.034, .012), (.034, .04), (.006, .08), (.034, .12), (.034, .15)], 14), "lb_glass", (hx_, WY0, hz_), shadow=False)
    B(lathe([(.001, .014), (.030, .014), (.001, .05)], 12), "lb_sand", (hx_, WY0, hz_))
    # outside: a brick wing across the yard and a tree
    B(box(18, 5.3, 5, 0), "brick", (3.5, -3.3, -20))
    B(box(18.4, .3, 5.4, .05), "concrete", (3.5, 2.0, -20))
    for x, w_, h_ in ((-9, 9, 15), (2, 7, 11), (10, 10, 18), (21, 8, 13), (-22, 12, 12), (32, 9, 16)):   # hazy blocks far off, under the sky
        B(box(w_, h_ + 6, 8, 0), "lb_far", (x, -6, -70))
    B(box(240, 15, 6, 0), "lb_far", (0, -6, -76))                                                   # one long hazy ridge, so the pale horizon never shows
    B(box(13, 13, 6, 0), "concrete", (19.5, -3.3, -25))                                             # a taller plain block beside it, with rows of windows
    B(box(13.5, .4, 6.5, .05), "lb_cab_gry", (19.5, 9.7, -25))
    for k in range(6):
        for y in (-1.2, 1.0, 3.2, 5.4, 7.6):
            B(box(1.3, 1.2, .12, .02), "pane", (14.4 + k * 2.0, y, -21.96))
            B(box(1.5, .1, .2, .02), "lb_cab_gry", (14.4 + k * 2.0, y - .1, -21.92))
    for k in range(9):
        for y in (.45, -1.4):
            B(box(1.0, 1.25, .12, .02), "pane", (-3.7 + k * 1.8, y, -17.46))
            B(box(1.2, .1, .22, .02), "concrete", (-3.7 + k * 1.8, y - .1, -17.42))
            B(box(.07, 1.25, .16, 0), "concrete", (-3.7 + k * 1.8, y, -17.44))
            B(box(1.0, .07, .16, 0), "concrete", (-3.7 + k * 1.8, y + .7, -17.44))
    B(cyl(.2, 5.5, .12, seg=8), "trunk", (1.3, -3.6, -8.2))
    r = np.random.default_rng(43)
    for k in range(26):                                           # a crown of many leaf clumps, dark below and light on top
        a, d = r.uniform(0, 6.283), r.uniform(0, 1) ** .5
        x, y, z_ = 1.3 + 1.9 * d * math.cos(a), 1.35 + r.uniform(-.9, 1.0), -8.3 + .9 * d * math.sin(a)
        B(sphere(r.uniform(.42, .72), 14, 9, .8), "leaf_dark" if y < 1.1 or k % 3 == 0 else "leaf", (x, y, z_))
    for a, b in (((1.3, .2, -8.2), (.4, 1.3, -8.1)), ((1.3, .4, -8.2), (2.3, 1.5, -8.3))):
        B(tube([a, b], .07, 6), "trunk")


def _whiteboard(S, B):
    bc, bw, bh, z = (BX0 + BX1) / 2, BX1 - BX0, BY1 - BY0, ZB
    B(box(bw, bh, .02, 0), "lb_alu", (bc, BY0, z + .01))
    B(_pic(bw, bh), "lb_board", (bc, BY0, z + .026), shadow=False)
    for y in (BY0 - .03, BY1):
        B(box(bw + .06, .03, .045, .006), "lb_alu", (bc, y, z + .022))
    for x in (BX0 - .015, BX1 + .015):
        B(box(.03, bh, .045, .006), "lb_alu", (x, BY0, z + .022))
        for y in (BY0 - .034, BY1 - .004):
            B(box(.046, .042, .05, .008), "lb_plastic_dk", (x, y, z + .025))
    B(box(1.1, .014, .085, .004), "lb_alu", (bc, BY0 - .044, z + .06))                            # pen tray, markers, wiper
    B(box(1.1, .022, .006, .002), "lb_alu", (bc, BY0 - .044, z + .10))
    for k, m in enumerate(("blue", "red", "green", "lb_ink")):
        x = bc - .36 + k * .17
        B(_ax(cyl(.0095, .11, seg=10)), m, (x, BY0 - .02, z + .065))
        B(_ax(cyl(.0105, .032, seg=10)), "lb_plastic_dk", (x + .11, BY0 - .02, z + .065))
    B(box(.11, .03, .05, .008), "lb_felt", (bc + .4, BY0 - .03, z + .062))
    B(box(.115, .012, .054, .004), "lb_plastic_dk", (bc + .4, BY0 - .006, z + .062))
    for k, (x, y, rz) in enumerate(((BX1 - .25, BY1 - .42, -3), (BX1 - .22, BY1 - .78, 4))):       # two sheets held by magnets
        B(box(.21, .28, .003, 0), "lb_paper", (x, y, z + .030), (0, 0, rz))
        for dx, m in ((-.07, ("red", "yellow")[k]), (.07, ("blue", "green")[k])):
            B(_az(cyl(.02, .012, seg=12)), m, (x + dx, y + .255, z + .033))
        S.line([[(x - .075, y + .21 - j * .033, z + .0335), (x + (.075 if j % 3 else .03), y + .21 - j * .033, z + .0335)] for j in range(6)], .004, mat="lb_ink")


def _jar(B, at, r, h, sand, fill=.7, lid="lb_steel_dk"):
    B(cyl(r - .006, h * .8 * fill, seg=14), sand, (at[0], at[1] + .004, at[2]))
    B(lathe([(r, 0), (r, h * .78), (r * .78, h * .9), (r * .78, h)], 14), "lb_glass", at, shadow=False)
    B(cyl(r * .86, .022, seg=14), lid, (at[0], at[1] + h - .004, at[2]))
    B(box(r * .9, .04, .003, 0), "lb_paper", (at[0], at[1] + h * .28, at[2] + r + .001))


def _shelves(S, B):
    """open shelves on the back wall, left of the board: jars of sand, sieves, a meter, a microscope, files"""
    x0, x1, z, d = -2.85, -1.68, ZB, .28
    xc, w = (x0 + x1) / 2, x1 - x0
    B(box(w, 1.36, .014, 0), "wood_dark", (xc, 1.26, z + .007))
    for x in (x0 + .015, x1 - .015):
        B(box(.03, 1.36, d, .006), "wood", (x, 1.26, z + d / 2))
    ys = (1.30, 1.72, 2.14, 2.58)
    for y in ys:
        B(box(w - .06, .028, d - .01, .006), "wood", (xc, y, z + d / 2))
    for x in (x0 + .2, x1 - .2):                                  # steel brackets under the lowest board
        B(extrude([(0, 0), (.2, 0), (0, -.16)], .012), "lb_galv", (x, 1.30, z + .02), (0, -90, 0))
    y, zz = ys[0] + .028, z + d / 2 + .02
    for k, (m, f) in enumerate((("lb_sand", .8), ("lb_sand_red", .65), ("lb_sand_grey", .75), ("lb_wet", .55), ("lb_sand", .45))):
        _jar(B, (x0 + .14 + k * .215, y, zz), .068, .17 + .02 * (k % 2), m, f, ("lb_steel_dk", "brass")[k % 2])
    y = ys[1] + .028
    sieve = lathe([(.105, 0), (.105, .008), (.098, .008), (.098, .048), (.105, .048), (.105, .056), (.092, .056), (.092, .012), (.001, .012)], 20)
    for k in range(3):                                            # a stack of soil sieves
        B(sieve, ("brass", "lb_steel", "brass")[k], (x0 + .17, y + k * .056, zz))
    mx = xc - .02                                                 # a yellow hand meter with a little dial
    B(box(.17, .23, .075, .012), "lb_yellow", (mx, y, zz), (-8, 0, 0))
    B(box(.13, .08, .01, .004), "lb_plastic_dk", (mx, y + .125, zz + .055), (-8, 0, 0))
    B(_az(cyl(.03, .02, seg=14)), "lb_plastic_dk", (mx, y + .06, zz + .045), (-8, 0, 0))
    B(box(.008, .04, .006, 0), "lb_mark", (mx, y + .05, zz + .067), (-8, 0, 20))
    S.line([[(mx - .045, y + .15, zz + .060), (mx, y + .185, zz + .056), (mx + .045, y + .15, zz + .060)]], .004, mat="lb_mark")
    sx = x1 - .22                                                 # a microscope
    B(box(.15, .025, .19, .008), "lb_steel_dk", (sx, y, zz))
    B(tube([(sx, y + .02, zz - .07), (sx, y + .20, zz - .08), (sx, y + .27, zz - .03)], .017, 8), "lb_steel_dk")
    B(box(.11, .012, .11, .004), "lb_plastic_dk", (sx, y + .10, zz + .01))
    B(cyl(.021, .15, seg=10), "lb_steel", (sx, y + .16, zz + .005), (24, 0, 0))
    B(cyl(.013, .05, seg=8), "brass", (sx, y + .115, zz + .012))
    B(_ax(cyl(.022, .03, seg=10)), "lb_plastic_dk", (sx - .03, y + .07, zz - .075))
    y = ys[2] + .028                                              # files and a box
    x = x0 + .07
    for k in range(9):
        t = (.062, .05, .07)[k % 3]
        B(box(t, .29 - .03 * (k % 2), .21, .006), ("blue", "lb_red", "lb_yellow", "lb_green", "lb_felt")[k % 5], (x + t / 2, y, zz - .01), (0, 0, -9 if k == 8 else 0))
        B(box(t * .55, .07, .003, 0), "lb_paper", (x + t / 2 - (.022 if k == 8 else 0), y + .14, zz + .096))
        x += t + .006
    B(box(.30, .22, .23, .01), "sack", (x1 - .23, y, zz - .01))
    y = ys[3] + .028                                              # on top: rolled charts and a crate
    for k in range(3):
        B(_ax(cyl(.035, .62, seg=10)), ("lb_paper", "lb_felt", "lb_paper")[k], (x0 + .12, y + .036 + (.062 if k == 2 else 0), zz - .05 + (.075 * k if k < 2 else .037)))
    B(box(.34, .2, .24, .012), "wood", (x1 - .28, y, zz - .01))


def _services(S, B):
    """cable tray under the ceiling, trunking with sockets on the tiles, switch and stop button"""
    ty, z0, z1 = 2.84, ZB + .07, ZB + .37
    for z in (z0, z1):
        B(box(X1 - X0, .075, .012, .003), "lb_galv", (0, ty, z))
    k = int((X1 - X0) / .3)
    for i in range(k):
        B(box(.022, .014, z1 - z0, 0), "lb_galv", (X0 + .15 + i * .3, ty + .004, (z0 + z1) / 2))
    for x in np.arange(X0 + .5, X1, 1.16):
        for z in (z0 - .012, z1 + .012):
            B(cyl(.006, H - ty - .02, seg=6), "lb_galv", (x, ty + .02, z))
            B(box(.03, .03, .02, .004), "lb_galv", (x, ty + .02, z))
    xs = np.linspace(X0, X1, 46)
    for i, (m, r_) in enumerate((("lb_cab_blue", .016), ("lb_cab_yel", .013), ("lb_cab_gry", .019), ("lb_cab_org", .012), ("lb_cab_gry", .014))):
        zc = z0 + .045 + i * .052
        B(tube(np.stack([xs, ty + .02 + r_ + .004 * np.sin(xs * 3 + i), zc + .012 * np.sin(xs * 2.1 + i * 1.7)], 1), r_, 7), m)
    for x, m, r_, zc, yb in ((-1.61, "lb_cab_blue", .016, z0 + .045, 1.12), (-1.565, "lb_cab_gry", .014, z0 + .25, 1.12), (.86, "lb_cab_yel", .013, z0 + .097, 1.56), (.91, "lb_cab_gry", .014, z0 + .25, 1.86)):
        B(tube([(x, ty + .03, zc), (x, ty - .04, zc - .02), (x, ty - .16, ZB + .03), (x, ty - .4, ZB + .022), (x, yb, ZB + .022)], r_, 7), m)   # drops down the wall
    for x, ys in ((-1.588, (2.5, 2.1, 1.7, 1.36)), (.885, (2.5, 2.2, 1.95))):
        for y in ys:
            B(box(.10, .022, .042, .004), "lb_galv", (x, y, ZB + .021))
    xe = .98                                                      # trunking along the tiles with twin sockets
    B(box(xe - X0, .09, .052, .008), "lb_trunk", ((xe + X0) / 2, 1.05, ZB + .026))
    S.line([[(X0, 1.095, ZB + .0535), (xe, 1.095, ZB + .0535)]], .004, mat="lb_steel_dk")
    for i, x in enumerate(np.arange(X0 + .45, xe - .1, .62)):
        B(box(.16, .074, .010, .004), "lb_paper", (x, 1.058, ZB + .055))
        for dx in (-.04, .04):
            for ex, ey in ((-.012, .012), (.012, .012), (0, -.012)):
                B(box(.007, .011, .004, 0), "lb_ink", (x + dx + ex, 1.09 + ey, ZB + .064))
        if i in (2, 3, 6):                                        # some have a plug in, its lead hanging behind the bench
            B(box(.045, .045, .04, .008), "lb_plastic_dk", (x - .04, 1.073, ZB + .064))
            B(tube(sag((x - .04, 1.08, ZB + .10), (x + {2: .30, 3: -.45, 6: .35}[i], .55, -.45), .5, 12), .008, 6), "lb_cab_gry")
    x = .885                                                      # between board and window: emergency stop and light switch
    B(box(.12, .12, .06, .01), "lb_yellow", (x, 1.44, ZB + .03))
    B(_az(lathe([(.001, 0), (.022, 0), (.022, .02), (.044, .024), (.04, .042), (.001, .05)], 16)), "lb_red", (x, 1.50, ZB + .06))
    B(box(.09, .09, .014, .006), "lb_paper", (x, 1.76, ZB + .007))
    B(box(.03, .05, .012, .004), "lb_trunk", (x, 1.78, ZB + .016), (10, 0, 0))


def _ceiling(S, B):
    for x in (-.95, .95):                                         # two strip lights over the bench
        B(box(1.3, .055, .17, .014), "lb_steel_dk", (x, 2.74, .08))
        B(box(1.24, .016, .12, .004), "lb_glow", (x, 2.728, .08), shadow=False)
        for dx in (-.5, .5):
            B(cyl(.004, H - 2.79, seg=5), "lb_plastic_dk", (x + dx, 2.79, .08))
            B(cyl(.03, .02, seg=10), "lb_steel_dk", (x + dx, H - .02, .08))
        S.lamp((x, 2.25, .15), "#fff0d2", 3.2, 6.5)
    B(box(.62, .03, .62, .006), "lb_galv", (-2.1, H - .03, .9))   # air grille, smoke detector
    for k in range(6):
        B(box(.54, .008, .03, 0), "lb_steel_dk", (-2.1, H - .036, .65 + k * .1), (30, 0, 0))
    B(lathe([(.001, 0), (.07, .0), (.075, .035), (.001, .035)], 16), "lb_paper", (1.9, H - .035, .7))


# ---------------------------------------------------------------- the bench and what stands on it
def _bench(S, B):
    w = BENCH_X1 - BENCH_X0
    B(box(w - .10, .10, BENCH_D - .14, 0), "lb_plastic_dk", (0, 0, 0))
    B(box(w, .776, BENCH_D - .06, .006), "lb_lam", (0, .10, 0))
    B(box(w + .06, .045, BENCH_D + .04, .012), "lb_top", (0, BENCH_Y - .045, 0))
    zf = BENCH_D / 2 - .03 + .011
    bar_h, bar_v, post = _ax(cyl(.008, .17, seg=8)), cyl(.008, .17, seg=8), _az(cyl(.005, .03, seg=6))

    def handle(x, y, upright):
        if upright:
            B(bar_v, "lb_steel", (x, y - .085, zf + .04))
            for d in (-.06, .06):
                B(post, "lb_steel", (x, y + d, zf + .01))
        else:
            B(bar_h, "lb_steel", (x - .085, y, zf + .04))
            for d in (-.06, .06):
                B(post, "lb_steel", (x + d, y, zf + .01))

    def drawer(x, y, h_):
        B(box(.81, h_, .022, .007), "lb_front", (x, y, zf))
        handle(x, y + h_ - .055, False)
        B(box(.085, .034, .004, 0), "lb_paper", (x - .29, y + h_ - .072, zf + .012))
        B(box(.095, .044, .003, 0), "lb_steel", (x - .29, y + h_ - .077, zf + .0105))

    def doors(x, y, h_):
        for s in (-1, 1):
            B(box(.398, h_, .022, .007), "lb_front", (x + s * .206, y, zf))
            handle(x + s * .045, y + h_ - .16, True)

    for i in range(4):
        x = BENCH_X0 + .425 + i * .85
        if i == 0:
            for j in range(3):
                drawer(x, .125 + j * .247, .235)
        elif i == 3:
            drawer(x, .70, .16)
            doors(x, .125, .563)
        else:
            doors(x, .125, .735)
    for s in (-1, 1):                                             # plain end panels
        B(box(.016, .72, BENCH_D - .16, .006), "lb_front", (s * (w / 2 + .004), .13, 0))
    B(box(w - .02, .012, .03, .004), "lb_alu", (0, .862, zf - .002))                               # rail under the top, locks, feet
    lock = _az(cyl(.011, .006, seg=10))
    for x, y in ((-1.275 + .33, .31), (-1.275 + .33, .557), (-1.275 + .33, .804), (-.425, .80), (.425, .80), (1.275 + .33, .805), (1.275, .63)):
        B(lock, "lb_steel", (x, y, zf + .011))
        B(box(.003, .011, .002, 0), "lb_ink", (x, y - .0055, zf + .018))
    for x in np.linspace(BENCH_X0 + .12, BENCH_X1 - .12, 5):
        B(cyl(.022, .10, seg=8), "lb_steel_dk", (x, 0, BENCH_D / 2 - .10))
    cx, cy = -.62, .40                                            # clipboard with a run sheet, hung on a hook
    B(box(.23, .31, .008, .004), "wood_dark", (cx, cy, zf + .02), (4, 0, 0))
    B(box(.20, .26, .004, 0), "lb_paper", (cx, cy + .012, zf + .027), (4, 0, 0))
    B(box(.10, .03, .016, .004), "lb_steel", (cx, cy + .285, zf + .034), (4, 0, 0))
    B(_az(cyl(.006, .04, seg=6)), "lb_steel", (cx, cy + .325, zf + .008))
    S.line([[(cx - .075, cy + .235 - j * .03, zf + .0468 - j * .0021), (cx + (.075 if j % 3 else .02), cy + .235 - j * .03, zf + .0468 - j * .0021)] for j in range(7)], .004, mat="lb_ink")


def _tray(S, B):
    xc, w = (TRAY_X0 + TRAY_X1) / 2, TRAY_X1 - TRAY_X0
    y, t, rh = BENCH_Y, .018, .050
    B(box(w, .006, TRAY_D, 0), "lb_alu", (xc, y, TRAY_Z))
    for s in (-1, 1):
        B(box(w, rh, t, .004), "lb_alu", (xc, y, TRAY_Z + s * (TRAY_D - t) / 2))
        B(box(t, rh, TRAY_D - 2 * t, .004), "lb_alu", (xc + s * (w - t) / 2, y, TRAY_Z))
        for q in (-1, 1):                                         # corner blocks
            B(box(.034, rh + .006, .034, .006), "lb_steel_dk", (xc + s * (w / 2 - .012), y, TRAY_Z + q * (TRAY_D / 2 - .012)))
    zf = TRAY_Z + TRAY_D / 2
    for x in np.arange(TRAY_X0 + .2, TRAY_X1 - .1, .26):          # screw heads along the front rim
        B(_az(cyl(.006, .004, seg=6)), "lb_steel_dk", (x, y + .041, zf))
    B(box(w - .08, .024, .003, 0), "lb_ruler", (xc, y + .008, zf + .0015))                          # measuring tape on the front rim
    S.add(_surface(TRAY_X0 + t - .002, TRAY_X1 - t + .002, TRAY_Z - TRAY_D / 2 + t - .002, TRAY_Z + TRAY_D / 2 - t + .002, 170, 44,
                   lambda x, z: SAND_Y + _sand_h(x, z)), "lb_sand")
    r = np.random.default_rng(41)                                 # coarse grains and a few spilled ones on the bench
    for _ in range(260):
        x, z = r.uniform(TRAY_X0 + .05, TRAY_X1 - .05), TRAY_Z + r.choice([-1, 1]) * r.uniform(.11, .20)
        B(sphere(r.uniform(.0014, .0028), 5, 3, .7), "lb_sand", (x, SAND_Y + float(_sand_h(x, z)), z))
    for _ in range(40):
        x, z = r.uniform(TRAY_X0 - .1, TRAY_X0 + .5), zf + r.uniform(.02, .12)
        B(sphere(r.uniform(.003, .006), 6, 4, .6), "lb_sand", (x, BENCH_Y, z))


def _sled(S):
    """the toy sledge: two runners with turned-up noses, cross bars lashed on, a deck and three weights; nose to +x"""
    n = S.node("lb_sled", SLED_AT)
    B = _Bag(S)
    A = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0: B(m, mat, at, rot, scale, node=n)
    run = extrude([(-.135, -.005), (.072, -.005), (.108, .004), (.134, .022), (.150, .046), (.154, .064), (.140, .066), (.130, .044), (.110, .028),
                   (.084, .020), (-.135, .020), (-.143, .013), (-.143, .002)], .020)
    for z in (-.056, .056):
        A(run, "lb_wood_dk", (0, 0, z))
    for x in (-.105, -.02, .065):                                 # cross bars
        A(box(.022, .013, .145, .003), "lb_wood", (x, .020, 0))
        for z in (-.056, .056):                                   # rope lashings: three turns round bar and runner
            for d in (-.007, 0, .007):
                A(_ring(.0185, .0032, 12, 5).move(rot=(0, 0, 90)), "lb_rope", (x + d, .017, z))
    for z in (-.036, 0, .036):                                    # deck of three small planks
        A(box(.222, .009, .034, .002), "lb_wood", (-.02, .033, z))
    A(_az(cyl(.0065, .135, seg=8)), "lb_wood_dk", (.146, .055, -.0675))                             # tow bar between the noses
    wt = lathe([(.001, 0), (.027, 0), (.029, .004), (.029, .046), (.026, .051), (.012, .053), (.010, .063), (.016, .067), (.016, .074), (.001, .076)], 18)
    A(wt, "brass", (-.092, .042, 0))
    A(wt, "lb_steel", (-.02, .042, 0), scale=(1.12, 1.18, 1.12))
    A(wt, "brass", (.052, .042, 0))
    for x in (-.092, .052):                                       # a dark band round each brass weight
        A(cyl(.0295, .006, seg=18, cap=False), "lb_steel_dk", (x, .062, 0))
    A(cyl(.033, .006, seg=18, cap=False), "lb_steel_dk", (-.02, .068, 0))
    x1 = PULL_X0 + .13 - SLED_X0                                  # the string: from the tow bar into the tester; it rides with the sledge
    A(tube([(.146, STRING_Y + .003, 0), (x1, STRING_Y, 0)], .0030, 6), "lb_string")
    A(sphere(.0075, 8, 6), "lb_string", (.147, .056, 0))
    hp = S.node("lb_heap", HEAP_DOWN, parent=n)                   # sand pushed up in front of the runners

    def heap(x, z):
        u = (x - .214) / np.where(x < .214, .040, .042)
        return .064 * np.exp(-u * u - (z / .080) ** 2) * (1 + .09 * np.sin(z * 80 + x * 55)) - .004
    B(_surface(.11, .30, -.16, .16, 36, 34, heap), "lb_sand", node=hp)
    r = np.random.default_rng(42)
    for _ in range(120):
        x, z = r.uniform(.15, .28), r.uniform(-.12, .12)
        B(sphere(r.uniform(.0014, .0028), 5, 3, .7), "lb_sand", (x, float(heap(x, z)) + .001, z), node=hp)
    B.flush()


def _wet(S):
    """the damp strip: lies 4 mm above the sand along the whole lane, its edges ragged and dipping into the sand"""
    n = S.node("lb_wet", WET_OFF)
    x = np.linspace(TRAY_X0 + .016, TRAY_X1 - .016, 150)
    half = .088 + .010 * np.sin(x * 23) + .006 * np.sin(x * 61 + 1) + .004 * np.sin(x * 140)
    half2 = .088 + .009 * np.sin(x * 19 + 2) + .007 * np.sin(x * 53) + .004 * np.sin(x * 120 + 2)
    rows = np.array([np.stack([x, np.full_like(x, y), z], 1) for y, z in ((-.003, -half - .010), (.004, -half), (.0046, -half * .5), (.0048, x * 0), (.0046, half2 * .5), (.004, half2), (-.003, half2 + .010))])
    edge = np.array([np.stack([x, np.full_like(x, y), z], 1) for y, z in ((-.003, -half - .030), (.0018, -half - .020), (.0024, x * 0), (.0018, half2 + .020), (-.003, half2 + .030))])
    c = np.linspace(0, len(x) - 1, WET_N + 1).astype(int)
    for k in range(WET_N):                                        # pieces, so the damp can spread from the place the water lands
        q = S.node(f"lb_wet{k}", (0, 0, 0), parent=n)
        s = slice(c[k], c[k + 1] + 1)
        S.add(sheet(rows[:, s], flip=True), "lb_wet", node=q, shadow=False)
        S.add(sheet(edge[:, s], flip=True), "lb_wet_edge", node=q, shadow=False)      # half damp sand on both sides
        S.node(f"lb_groove{k}", (0, -.3, 0), parent=n)
        for z in (-.056, .056):                                   # the runners leave two shallow grooves: parts of their own, they come when the sledge has passed
            S.add(tube([(max(x[c[k]], TRAY_X0 + .05), .0035, z), (min(x[c[k + 1]], TRAY_X1 - .05), .0035, z)], .005, 6), "lb_wet_dk", node=f"lb_groove{k}", shadow=False)


def _wetround(S):
    """the round wet spots under the water and the two round fronts: built at x = 0, the plan puts them where the water lands"""
    a = np.linspace(0, 2 * np.pi, 49)

    def disc(rx, rz, y, seed, name, q):
        f = 1 + .07 * np.sin(3 * a + seed) + .05 * np.sin(7 * a + 2 * seed) + .03 * np.sin(13 * a + seed)
        r = lambda k, dy: np.stack([np.cos(a) * f * rx * k, a * 0 + y + dy, np.sin(a) * f * rz * k], 1)
        S.add(sheet(np.array([[(0, y + .0004, 0)] * 49, r(.6, .0003), r(1, 0)]), True) + sheet(np.array([[(0, y + .0004, 0)] * 49, r(.6, .0003), r(1, 0)]), False), name, node=q, shadow=False)
    for j in range(WET_SPOTS):
        u = (j + 1) / WET_SPOTS
        q = S.node(f"lb_wspot{j}", (0, -.3, 0), parent="lb_wet")
        disc(.022 + .070 * u + .015, .020 + .066 * u + .016, .0026, j, "lb_wet_edge", q)
        disc(.022 + .070 * u, .020 + .066 * u, .0042 + .0001 * j, j, "lb_wet", q)
    for j in range(2):
        q = S.node(f"lb_wfront{j}", (0, -.3, 0), parent="lb_wet")
        disc(.082, .108, .0025, 5 + j, "lb_wet_edge", q)
        disc(.066, .088, .0043, 5 + j, "lb_wet", q)


def _puller(S, B):
    """the pull tester right of the tray: the string runs over a little wheel into a long case, a motor block sits at the far end"""
    y, z = BENCH_Y, SLED_Z
    xa, xb = PULL_X0 + .09, PULL_X1 - .06
    B(box(xb - xa, .112, .12, .008), "lb_alu", ((xa + xb) / 2, y + .012, z))
    for x in (xa + .06, (xa + xb) / 2, xb - .06):
        for s in (-1, 1):
            B(box(.05, .012, .03, .003), "lb_plastic_dk", (x, y, z + s * .04))
    for s in (-1, 1):                                             # grooves and screws along both sides
        S.line([[(xa + .02, y + yy, z + s * .0612), (xb - .02, y + yy, z + s * .0612)] for yy in (.045, .09)], .005, mat="lb_steel_dk")
    for x in np.arange(xa + .1, xb, .2):
        B(_az(cyl(.007, .004, seg=6)), "lb_steel_dk", (x, y + .068, z + .06))
    B(box(xb - xa - .34, .004, .034, 0), "lb_ruler", ((xa + xb) / 2 - .09, y + .123, z))            # scale on top with a red rider
    B(box(.03, .022, .06, .004), "lb_red", (xa + .42, y + .124, z))
    B(box(.012, .13, .128, .004), "lb_steel_dk", (xa, y + .004, z))                                # end plate with the string hole
    B(_ax(cyl(.014, .006, seg=10)), "lb_ink", (xa - .0075, y + .042 + STRING_Y, z))
    for s in (-1, 1):                                             # pulley block: two cheeks, an axle and the wheel
        B(extrude([(0, 0), (.085, 0), (.085, .05), (.06, .105), (.02, .105), (0, .06)], .008), "lb_steel_dk", (PULL_X0, y, z + s * .024))
    B(box(.10, .012, .09, .003), "lb_steel_dk", (PULL_X0 + .042, y, z))
    B(_az(cyl(.006, .066, seg=8)), "lb_steel", (PULLEY_AT[0], PULLEY_AT[1], z - .033))
    n = S.node("lb_pulley", PULLEY_AT)
    B(_az(lathe([(.008, -.012), (.030, -.012), (.030, -.007), (.024, -.003), (.024, .003), (.030, .007), (.030, .012), (.008, .012)], 20)), "brass", node=n)
    for a in range(3):
        B(_az(cyl(.0045, .026, seg=6)), "lb_ink", (.015 * math.cos(a * 2.094), .015 * math.sin(a * 2.094), -.013), node=n)
    mx = xb + .01                                                 # motor block with cooling fins and a hand wheel
    B(box(.13, .15, .16, .012), "lb_orange", (mx, y + .004, z))
    for k in range(5):
        B(box(.012, .13, .172, .003), "lb_steel_dk", (mx - .044 + k * .022, y + .016, z))
    B(_az(lathe([(.001, 0), (.05, 0), (.055, .006), (.055, .016), (.05, .022), (.001, .022)], 20)), "lb_plastic_dk", (mx, y + .08, z + .08))
    B(_az(cyl(.009, .03, seg=8)), "lb_steel", (mx + .034, y + .10, z + .10))
    B(box(.20, .034, .10, .008), "lb_plastic_dk", (xb - .32, y + .124, z))                         # a little control desk on the case
    for dx, m in ((-.06, "lb_green"), (-.02, "lb_red")):
        B(cyl(.013, .014, seg=12), m, (xb - .32 + dx, y + .158, z + .012))
    B(cyl(.017, .02, seg=12), "lb_steel", (xb - .32 + .05, y + .158, z + .012))
    B(box(.08, .004, .03, 0), "lb_scope", (xb - .33, y + .158, z - .03), shadow=False)
    # lead from the motor along the back of the bench to the dial gauge
    gx, gz = GAUGE_AT[0], GAUGE_AT[2]
    B(tube([(mx, y + .05, z - .08), (mx - .02, y + .012, z - .2), (mx - .3, y + .009, z - .44), (.75, y + .009, -.365), (.2, y + .009, -.37), (gx + .17, y + .009, gz - .05), (gx + .14, y + .02, gz)], .008, 7), "lb_cab_gry")


def _gauge(S, B):
    """the big dial: a drum on a stand at the back of the bench, face to the camera; zones and ticks are raised metal"""
    gx, gy, gz = GAUGE_AT
    y = BENCH_Y
    B(box(.32, .036, .18, .012), "lb_steel_dk", (gx, y, gz))
    for sx in (-.12, .12):
        B(cyl(.016, .012, seg=8), "lb_steel", (sx + gx, y + .036, gz + .05))
    B(cyl(.03, gy - .27 - y - .02, .024, seg=14), "lb_steel", (gx, y + .03, gz))
    for yy in (y + .036, gy - .30):
        B(cyl(.04, .022, seg=14), "brass", (gx, yy, gz))
    B(_az(lathe([(.001, 0), (.245, 0), (.266, .012), (.272, .05), (.272, .076), (.001, .076)], 44)), "lb_gauge", (gx, gy, gz - .04))
    B(_az(lathe([(.272, .058), (.280, .064), (.280, .088), (.268, .098), (.256, .098), (.252, .090), (.252, .074)], 44)), "brass", (gx, gy, gz - .04))
    zf = gz + .036                                                # the face
    B(_disc(.253), "lb_dial", (gx, gy, zf + .003), shadow=False)
    for a0, a1, m in ((125, 22, "lb_green"), (20, -48, "lb_yellow"), (-50, -125, "lb_red")):       # low force = green, at the left
        B(extrude(_sector(.186, .228, a0, a1), .005), m, (gx, gy, zf + .0055))
    for k in range(11):
        a = 125 - k * 25
        B(box(.008, .036, .004, 0), "lb_ink", (gx - math.sin(math.radians(a)) * .145, gy + math.cos(math.radians(a)) * .145, zf + .005), (0, 0, a))
    for a in range(8):                                            # bezel screws
        B(_az(cyl(.008, .005, seg=6)), "lb_steel_dk", (gx + .266 * math.cos(a * .785 + .39), gy + .266 * math.sin(a * .785 + .39), gz + .056))
    B(_az(cyl(.026, .012, seg=14)), "brass", (gx, gy, zf + .003))
    n = S.node("lb_needle", NEEDLE_AT, (0, 0, NEEDLE_REST))
    B(extrude([(-.010, -.062), (.010, -.062), (.0065, 0), (.0028, .212), (-.0028, .212), (-.0065, 0)], .005), "lb_needle", node=n)
    B(_az(cyl(.019, .006, seg=14)), "lb_needle", (0, -.052, -.003), node=n)
    B(_az(cyl(.012, .010, seg=12)), "lb_red", (0, 0, 0), node=n)
    B(_ax(cyl(.012, .03, seg=8)), "brass", (gx + .27, gy - .08, gz))                               # socket for the lead
    B(tube([(gx + .14, y + .03, gz), (gx + .2, y + .2, gz + .01), (gx + .3, gy - .2, gz), (gx + .305, gy - .08, gz)], .008, 7), "lb_cab_gry")


def _beaker(S):
    n = S.node("lb_beaker", BEAKER_AT)
    B = _Bag(S)
    r, h = .066, .17
    w_ = S.node("lb_beaker_w", (0, 0, 0), parent=n)                # its water is a part of its own: it goes when the beaker has been poured out
    B(cyl(r - .004, .105, seg=18), "lb_water", (0, .006, 0), node=w_, shadow=False)
    A_, R_ = np.radians(72), r - .0045                            # the water while the beaker lies tipped by 72 degrees: level on top, lower and lower (lb_beaker_l0 .. l4)
    for q, lev in enumerate((.000, -.011, -.022, -.034, -.047)):
        rows, a = [], np.linspace(0, 2 * np.pi, 33)
        for yy in np.linspace(.0075, h - .004, 16):
            xm = (lev - yy * np.cos(A_)) / np.sin(A_)
            if xm < -R_ + .002:
                continue
            xm = min(xm, R_)
            zm = np.sqrt(max(0, R_ ** 2 - xm ** 2))
            px, pz = R_ * np.cos(a), R_ * np.sin(a)
            rows.append(np.stack([np.minimum(px, xm), a * 0 + yy, np.where(px > xm, np.clip(pz, -zm, zm), pz)], 1))
        S.node(f"lb_beaker_l{q}", (0, -900, 0), parent=n)
        if len(rows) > 1:
            cap_ = lambda w: np.tile(w.mean(0), (len(w), 1))
            g_ = np.array([cap_(rows[0])] + rows + [cap_(rows[-1])])
            B(sheet(g_, True), "lb_water", (0, 0, 0), node=f"lb_beaker_l{q}", shadow=False)
            B(sheet(g_, False), "lb_water", (0, 0, 0), node=f"lb_beaker_l{q}", shadow=False)
    WA.mats(S, T)
    S.node("lb_pour", (0, -900, 0))
    WA.pour(S, kit, "lb_pour", "lb_pour", POUR_H, .026, vx=.55, scale=.40, yaw=180, thin=True)
    B(lathe([(.001, 0), (r - .004, 0), (r, .006), (r, h - .008), (r + .005, h), (r + .002, h + .001), (r - .003, h - .008), (r - .003, .008), (.001, .006)], 20), "lb_glass", node=n, shadow=False)
    B(_ring(r + .003, .003, 20, 5), "lb_glass", (0, h, 0), node=n, shadow=False)
    a = np.radians(np.linspace(55, 125, 9))
    for k in range(5):                                            # measuring marks on the glass
        yy, q = .034 + k * .027, (a if k % 2 == 0 else a[2:7])
        B(tube(np.stack([np.cos(q) * (r + .001), q * 0 + yy, np.sin(q) * (r + .001)], 1), .0013, 4), "lb_mark", node=n, shadow=False)
    B.flush()


def _things(S, B):
    """the small furniture of the bench top: data logger, sample dishes, spray bottle, a block of weights, a desk lamp"""
    y, zb = BENCH_Y, -.26
    lx = -1.47                                                    # data logger with a green screen
    B(box(.30, .20, .19, .012), "lb_instr", (lx, y + .012, zb))
    for sx in (-.11, .11):
        B(box(.04, .014, .15, .003), "lb_plastic_dk", (lx + sx, y, zb))
    B(box(.27, .17, .008, .004), "lb_plastic_dk", (lx, y + .027, zb + .096))
    B(_pic(.13, .10), "lb_scope", (lx - .055, y + .08, zb + .1045), shadow=False)
    for i, (dx, dy) in enumerate(((.045, .15), (.095, .15), (.045, .10), (.095, .10))):
        B(_az(cyl(.017, .016, seg=12)), ("lb_trunk", "lb_trunk", "lb_orange", "lb_trunk")[i], (lx + dx, y + dy, zb + .100))
        B(box(.004, .017, .003, 0), "lb_ink", (lx + dx, y + dy, zb + .117), (0, 0, 40 * i - 50))
    for dx in (.035, .07, .105):
        B(_az(cyl(.008, .014, seg=8)), "brass", (lx + dx, y + .05, zb + .100))
    B(tube([(lx - .1, y + .21, zb), (lx - .09, y + .245, zb), (lx + .09, y + .245, zb), (lx + .1, y + .21, zb)], .008, 6), "lb_plastic_dk")
    B(tube([(lx + .07, y + .05, zb + .115), (lx + .2, y + .012, zb + .1), (lx + .6, y + .009, zb - .09), (GAUGE_AT[0] - .17, y + .009, zb - .08), (GAUGE_AT[0] - .15, y + .025, zb - .02)], .007, 6), "lb_cab_blue")
    dish = lathe([(.001, 0), (.062, 0), (.064, .02), (.060, .02), (.058, .005), (.001, .005)], 18)   # three sample dishes
    for k, (dx, m) in enumerate(((-.98, "lb_sand_red"), (-.83, "lb_sand_grey"), (-.905, "lb_wet"))):
        yy, zz = (y, zb + (.0 if k < 2 else .13)) if k < 3 else (y, zb)
        B(dish, "lb_glass", (dx, yy, zz), shadow=False)
        B(lathe([(.001, .004), (.057, .004), (.05, .014), (.001, .019)], 16), m, (dx, yy, zz))
    sx = -.86                                                     # spray bottle, away from the beaker
    B(lathe([(.001, 0), (.04, 0), (.043, .01), (.043, .10), (.03, .125), (.016, .135), (.016, .15)], 16), "lb_cab_blue", (sx, y, zb))
    B(cyl(.02, .022, seg=12), "lb_paper", (sx, y + .148, zb))
    B(box(.085, .034, .03, .006), "lb_paper", (sx - .022, y + .166, zb))
    B(_ax(cyl(.007, .016, seg=8)), "lb_orange", (sx - .08, y + .183, zb))
    B(box(.012, .055, .014, .003), "lb_orange", (sx - .035, y + .118, zb), (0, 0, -18))
    bx = .98                                                      # a wooden block with a set of brass weights
    B(box(.26, .032, .085, .006), "wood", (bx, y, zb))
    for k, r_ in enumerate((.026, .022, .019, .016, .013)):
        B(lathe([(.001, 0), (r_, 0), (r_, r_ * 1.5), (r_ * .5, r_ * 1.65), (r_ * .42, r_ * 2.0), (r_ * .62, r_ * 2.15), (.001, r_ * 2.3)], 14), "brass", (bx - .098 + k * .05 + (.004 * k), y + .028, zb))
    # desk lamp with a jointed arm, far right
    ax, az = 1.52, -.27
    B(lathe([(.001, 0), (.085, 0), (.09, .012), (.07, .026), (.02, .032), (.001, .032)], 18), "lb_steel_dk", (ax, y, az))
    p = [(ax, y + .03, az), (ax + .07, y + .30, az), (ax - .13, y + .52, az + .02)]
    for a, b in zip(p, p[1:]):
        B(tube([a, b], .011, 7), "lb_alu")
        B(tube([(a[0] + .018, a[1] + .01, a[2] + .016), (b[0] + .018, b[1] + .01, b[2] + .016)], .004, 5), "lb_steel")
    for q in p[1:]:
        B(_az(cyl(.02, .034, seg=10)), "lb_steel_dk", (q[0], q[1], q[2] - .017))
    hx_, hy_, hz_ = p[2]
    B(lathe([(.03, 0), (.09, -.10), (.097, -.10), (.04, .012), (.001, .02)], 18), "lb_orange", (hx_ - .02, hy_ - .01, hz_ + .01), (0, 0, 28))
    B(sphere(.034, 10, 7), "lb_glow", (hx_ - .045, hy_ - .06, hz_ + .01), shadow=False)


def _floor_things(S, B):
    sx, sz = -1.46, .86                                           # a lab stool, pushed under the left end of the bench front
    B(lathe([(.001, .60), (.16, .60), (.178, .615), (.178, .645), (.16, .665), (.001, .672)], 22), "lb_seat", (sx, 0, sz))
    B(cyl(.15, .014, seg=20), "lb_plastic_dk", (sx, .588, sz))
    B(cyl(.024, .34, seg=10), "lb_steel", (sx, .25, sz))
    B(cyl(.034, .20, seg=10), "lb_plastic_dk", (sx, .06, sz))
    B(_ring(.17, .011, 24, 6), "lb_steel", (sx, .29, sz))
    for a in range(5):
        c, s = math.cos(a * 1.2566), math.sin(a * 1.2566)
        B(box(.27, .03, .045, .008), "lb_steel", (sx + c * .145, .045, sz - s * .145), (0, math.degrees(a * 1.2566), 0))
        B(cyl(.022, .04, seg=8), "lb_plastic_dk", (sx + c * .27, 0, sz - s * .27))
        if a < 3:
            B(tube([(sx + c * .03, .27, sz - s * .03), (sx + c * .16, .29, sz - s * .16)], .008, 5), "lb_steel")
    bx, bz = 2.22, .12                                            # waste bin with crumpled paper
    B(lathe([(.001, 0), (.15, 0), (.19, .42), (.20, .42), (.20, .44), (.18, .44), (.145, .02), (.001, .02)], 18), "lb_steel_dk", (bx, 0, bz))
    for k, (dx, dz, r_) in enumerate(((0, 0, .08), (.07, .04, .06), (-.06, .05, .065), (.01, -.07, .055))):
        B(sphere(r_, 7, 5).flat(), "lb_paper", (bx + dx, .40 + .02 * k, bz + dz), (30 * k, 50 * k, 0))


def _side_walls(S, B):
    # left wall: tall sample cupboard in the corner, a poster, a fire extinguisher
    cx, cz, cw, cd, ch = X0 + .24, ZB + .50, .92, .48, 2.05
    B(box(cd, ch, cw, .01), "lb_lam", (cx, 0, cz))
    xf = X0 + cd + .011
    for s in (-1, 1):
        B(box(.022, .86, cw / 2 - .012, .007), "lb_front", (xf, .08, cz + s * cw / 4))
        B(box(.022, 1.06, cw / 2 - .012, .007), "lb_front", (xf, .96, cz + s * cw / 4))
        B(box(.01, .70, .10, .004), "pane", (xf + .012, 1.16, cz + s * (cw / 4 + .06)))
        B(box(.012, .76, .16, .004), "lb_steel_dk", (xf + .0095, 1.13, cz + s * (cw / 4 + .06)))
        for y in (.72, 1.2):
            B(cyl(.008, .17, seg=8), "lb_steel", (xf + .04, y, cz + s * .045))
            for d in (.03, .14):
                B(_ax(cyl(.005, .03, seg=6)), "lb_steel", (xf + .01, y + d, cz + s * .045))
        B(box(.004, .05, .12, 0), "lb_paper", (xf + .013, .76, cz + s * (cw / 4 + .04)))
    B(box(.36, .24, .40, .012), "sack", (cx, ch, cz - .2))
    B(box(.30, .18, .34, .012), "wood", (cx, ch, cz + .22), (0, 8, 0))
    pz = .35
    B(box(.86, 1.10, .03, .008), "lb_alu", (X0 + .015, 1.30, pz), (0, 90, 0))
    B(_pic(.78, 1.02), "lb_poster", (X0 + .036, 1.34, pz), (0, 90, 0), shadow=False)
    ex, ez = X0 + .12, 1.45
    B(lathe([(.001, 0), (.08, 0), (.08, .40), (.06, .46), (.025, .49), (.025, .52)], 16), "lb_red", (ex, .70, ez))
    B(box(.06, .05, .05, .008), "lb_plastic_dk", (ex, 1.22, ez))
    B(tube([(ex, 1.23, ez + .03), (ex + .03, 1.16, ez + .11), (ex + .01, .88, ez + .10)], .012, 6), "lb_plastic_dk")
    B(box(.03, .30, .16, .004), "lb_galv", (X0 + .02, .80, ez))
    B(box(.012, .30, .30, .004), "lb_red", (X0 + .008, 1.55, ez))
    gx, gz = X1 - .42, ZB + .30                                  # a gas bottle chained in the back right corner
    B(lathe([(.001, 0), (.115, 0), (.118, .02), (.118, 1.12), (.09, 1.25), (.04, 1.32), (.04, 1.38)], 18), "lb_green", (gx, 0, gz))
    B(cyl(.123, .05, seg=18, cap=False), "lb_steel_dk", (gx, .02, gz))
    B(cyl(.06, .12, seg=12), "lb_galv", (gx, 1.36, gz))
    B(box(.05, .06, .05, .008), "brass", (gx, 1.47, gz))
    B(_ax(cyl(.016, .12, seg=8)), "brass", (gx - .12, 1.50, gz))
    for dx in (-.10, -.19):
        B(_az(cyl(.04, .03, seg=14)), "lb_steel_dk", (gx + dx, 1.56, gz))
        B(_az(cyl(.033, .004, seg=14)), "lb_paper", (gx + dx, 1.56, gz + .03))
        B(box(.004, .026, .003, 0), "lb_red", (gx + dx, 1.56, gz + .035), (0, 0, 35 if dx < -.15 else -40))
    B(tube(sag((gx - .30, .95, ZB + .03), (gx + .30, .95, ZB + .03), .0, 12) + np.array([[0, 0, .43 * math.sin(math.pi * k / 11)] for k in range(12)]), .008, 5), "lb_galv")
    # right wall: a door with a round window, a cork board
    dz = .75
    B(box(.06, 2.08, .94, .008), "lb_front", (X1 - .02, 0, dz))
    for z in (dz - .51, dz + .51):
        B(box(.10, 2.14, .08, .008), "lb_frame", (X1 - .04, 0, z))
    B(box(.10, .08, 1.10, .008), "lb_frame", (X1 - .04, 2.10, dz))
    B(_ax(lathe([(.001, 0), (.17, 0), (.19, .006), (.19, .016), (.15, .016), (.15, .01), (.001, .01)], 20)), "lb_alu", (X1 - .066, 1.55, dz), (0, 180, 0))
    B(_ax(cyl(.15, .004, seg=20)), "pane", (X1 - .07, 1.55, dz), (0, 180, 0))
    B(tube([(X1 - .05, 1.02, dz - .36), (X1 - .11, 1.02, dz - .36), (X1 - .11, 1.02, dz - .24)], .011, 6), "lb_steel")
    kz = -.95
    B(box(.03, .86, 1.16, .008), "lb_alu", (X1 - .015, 1.32, kz))
    B(box(.012, .78, 1.08, 0), "lb_cork", (X1 - .034, 1.36, kz))
    r = np.random.default_rng(44)
    for k in range(7):
        y, z = 1.45 + (k % 2) * .34 + r.uniform(-.03, .03), kz - .42 + (k // 2) * .27 + r.uniform(-.02, .02)
        B(box(.004, .26, .19, 0), ("lb_paper", "lb_yellow", "lb_paper", "lb_cab_blue")[k % 4], (X1 - .042, y, z), (r.uniform(-6, 6), 0, 0))
        B(sphere(.012, 6, 4), "lb_red", (X1 - .048, y + .24, z))


# ---------------------------------------------------------------- the place
def labroom(S):
    """place builder: the whole lab. Look: indoor."""
    S.room = [X0 + .3, X1 - .3, .3, H - .25, ZB + .9, 10.5]
    mats(S)
    looks.dome(S, "indoor")
    B = _Bag(S)
    _shell(S, B)
    _window(S, B)
    _whiteboard(S, B)
    _shelves(S, B)
    _services(S, B)
    _ceiling(S, B)
    _bench(S, B)
    _tray(S, B)
    _puller(S, B)
    _gauge(S, B)
    _things(S, B)
    _floor_things(S, B)
    _side_walls(S, B)
    B.flush()
    _sled(S)
    _wet(S)
    _wetround(S)
    _beaker(S)
    S.spot("lb_sci", SCI_AT)
    S.spot("lb_sci2", SCI2_AT)
