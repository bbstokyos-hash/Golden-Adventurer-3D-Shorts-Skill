"""Place `icebreak`: the edge of a huge ice shelf seen from high above. A crack runs across it and one half drifts out to
sea. Original, made by code.

Axes: the open sea is west (-x), north is -z, the snow lies at about y = 0 (-1.5 to +3.6), the sea at SEA_Y (-14): the
shelf stands 14 m out of the water. One unit is a metre. The shelf is about 125 m (x) by 130 m (z); bergs, floes and a far
ice front stand round it out to 560 m. The crack runs north-south near x = 0 (list CRACK). Made to be looked at from above
(30 to 50 degrees down); from eye height the snow near the humps holds.
Looks (registered in index_icecamp.py): polarlow (what it was painted for: a warm sun low in the north-east, shadows fall to
the south-west), polar, polargrey.

SETTINGS (plan: "setup": {"icebreak": {...}}; peek.py: --opt '{...}')
    "state": "closed"     how the place stands when a shot keys nothing: "closed" (whole, default), "cracked" (the crack open
                          along its whole length) or "apart" (half_b 26 m away, torn edges)
    "poles": false        no bamboo poles on the two big drifts
    "colors": {"sh_rag": "#2a6fd6", ...}   another colour for a material below

THE PLACE
  Ground: S.land = "icebreak.height": height(x, z) is the snow while the shelf is whole (numbers or arrays). A person on
  half_b after it has drifted needs all three numbers: moved((x, height(x, z), z)).
  Moving parts (hidden = pos [0, -80, 0], shown = pos [0, 0, 0])
    half_a, half_b          the two halves; half_a (east) stays, half_b drifts west: pos [-m, 0, m * 6 / 26], rot [0, m * 4 / 26, 0]
                            for a gap of m metres; OPEN = the far end (26 m). drift(m, at, dur) writes one such key
    seam                    the thin blue line of the closed break (on half_a): shown; hide it as soon as half_b moves
    lip_a, lip_b            broken blocks along the torn edge of each half: hidden; show them when the halves part
    crack1, crack2, crack3  the open crack in three lengths, from the south (z 64) to the north (z -76): hidden. Each has
                            six pieces crack1_0 .. crack1_5 (south to north) that can appear one after the other
    side1_a .. side3_b      thin side cracks of each length on half a / b (they ride on their half): hidden; pieces _0 .. _5
    brash1, brash2, brash3  broken ice on the water of the gap; each turns about its own middle (BRASH) with rot [0, a, 0]
    pole_a, pole_b          the bamboo poles with a torn rag on the two big drifts (they ride on their half)
    floes, bergs            ice further out: drift them slowly with pos
  Ready keys
    keys(state, pos, rot)   "nodes" for a shot: "closed", "crack1" / "crack2" / "crack3" (the crack grown so far), "apart"
    grow(runs)              -> (nodes, when): the crack runs up piece by piece; runs = (begins at second, takes seconds) for
                            each length; when = the second every piece appears, by the names of tips()
    tips()                  -> {"tip1_0": (x, y, z), ...}: where the crack has got to with each piece (also standing points)
    drift(m, at, dur, ease) one key of half_b for a gap of m metres
    moved(p, pos, rot)      where a point of half_b lies after the drift
    When the painted crack gives way to the real gap, start the gap as wide as the crack (about 1.6 m) and cut on the change.
  Standing points: hump_a (11, 1.3, 6) and hump_b (-11, y, -11) the tops of the two big drifts; pole_a, pole_b the pole
    tips; hump_b_open, pole_b_open the same after the drift to OPEN; gap the water between the halves; tip1_0 .. tip3_5.
  Materials you may recolour: sh_rag (the rags on the poles), sh_bamboo, sh_sea, sh_core and sh_rim (the snow, near and
    far), sh_cut (the broken face), sh_coast (the old cliffs), sh_cap and sh_blue (broken pieces), sh_wcap (brash), sh_far.
  Camera positions that were looked at (camera x, y, z -> look-at x, y, z, lens in degrees)
    34.8, 70, 56.5                     -> 1, 0, -2             42   the crack running up the shelf
    -6.7, 32.2, 54.6                   -> -3, -2, 2            46   the gap opening, closer
    49.2, 107, 119.5                   -> -12, -6, -6          58   the whole shelf and the bergs
    25, 4.3, 22.7                      -> 11, 1.2, 6           40   eye height at the eastern drift
    84.8, 12.3, 24.9                   -> 0, -6, 10            44   over the broken face when apart
    7.3, 1.9, 11.1                     -> 4, 0.9, 2            40   a person on the snow
"""
import hashlib
import math
import os

import cv2
import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree

import looks                                                      # noqa: E402
import tex as T                                                   # noqa: E402
from kit import Mesh, cyl, many, sheet, tube                      # noqa: E402
import snowkit as K                                             # noqa: E402
from snowkit import _join                                       # noqa: E402
import icecamp as I                                                   # noqa: E402  painters and noise of the place `iceshelf`
from icecamp import _hash, _sast, _ss, _vn                            # noqa: E402

# ---------------------------------------------------------------- the plan of the place
LOOKS = ("polarlow", "polar", "polargrey")                        # registered in index_icecamp.py; polarlow is the one the place was painted for
SEA_Y = -14.0
HIDE = (0, -80, 0)                                                # key place of a part that is not to be seen
OPEN = dict(pos=(-26, 0, 6), rot=(0, 4, 0))                       # half_b at the end of its drift (tested)
HUMP_A, HUMP_B = (11.0, 0.0, 6.0), (-11.0, 0.0, -11.0)            # the two drifts, both halves closed
BRASH = {"brash1": (-11.6, SEA_Y, 23.0), "brash2": (-13.0, SEA_Y, -5.5), "brash3": (-14.6, SEA_Y, -34.0)}
STAGES = {"crack1": (64, 15), "crack2": (19, -14), "crack3": (-10, -76)}      # z from, z to
CORE = (-24.0, 24.0, -42.0, 30.0)                                 # x0 x1 z0 z1: seen close, painted fine
RIM = (-64.0, 80.0, -80.0, 64.0)
WIND = (.34, .94)                                                 # the wind blew this way (x, z): across the low sun, so its ridges read from above
SNOW = "#e1eaf8"                                                  # colder and lighter than K.SNOW_C: under a low orange sun that grey turns to sand; the glow in it keeps the shadows light blue

CRACK = [(5.0, -70), (-1.5, -59), (3.2, -48), (-2.6, -38), (.6, -29), (-2.8, -19), (1.8, -9), (-1.2, 0), (2.6, 9), (-.8, 19), (2.4, 29), (-2.2, 40), (1.0, 49), (-1.5, 58)]
COAST_A = [(-1.5, 58), (9, 54), (22, 57), (34, 48), (46, 46), (55, 34), (66, 25), (62, 9), (70, -5), (63, -21), (67, -37), (57, -51), (45, -62), (33, -61), (19, -70), (5, -70)]
COAST_B = [(5, -70), (-9, -65), (-22, -62), (-33, -53), (-45, -46), (-45, -32), (-54, -20), (-50, -5), (-55, 9), (-46, 22), (-48, 36), (-37, 47), (-25, 58), (-13, 55), (-1.5, 58)]
# crevasses: middle x, z, length, width, bearing (degrees from +z towards +x)
CREV = [(36, -34, 19, 1.15, 14), (41, -24, 12, .8, 22), (31.5, -19, 8, .5, 10), (42, 24, 13, .8, -24), (-34, -33, 14, .9, 28), (-38.5, -23, 9, .6, 34), (-35, 24, 15, .95, -12), (-30.5, 33, 8, .5, -20)]


# ---------------------------------------------------------------- lines
def _ragged(line, seed, lmin=.55, rough=((5.0, .13), (1.5, .10), (0, .055))):
    """breaks a line into an ever finer jagged one, as ice breaks"""
    r = np.random.default_rng(seed)
    p = np.array(line, float)
    while True:
        L = np.linalg.norm(np.diff(p, axis=0), axis=1)
        if L.max() <= lmin:
            return p
        out = [p[0]]
        for a, b, q in zip(p[:-1], p[1:], L):
            if q > lmin:
                k = next(v for m, v in rough if q >= m)
                n = np.array([-(b - a)[1], (b - a)[0]])
                out.append(a + (b - a) * r.uniform(.36, .64) + n * float(np.clip(r.normal(0, 1), -1.8, 1.8)) * k)
            out.append(b)
        p = np.array(out)


def _normals(p, closed=False, smooth=2):
    """unit normals of a line (to the right of its run, in x, z)"""
    q = np.vstack([p[-1:], p, p[:1]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = q[2:] - q[:-2]
    for _ in range(smooth):
        t = (np.vstack([t[:1], t[:-1]]) + 2 * t + np.vstack([t[1:], t[-1:]])) / 4
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def _area(p):
    return .5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _inside(poly, q):
    """which points lie inside a polygon"""
    a, b = poly, np.roll(poly, -1, 0)
    out = np.zeros(len(q), bool)
    for k in range(0, len(q), 4000):
        x, z = q[k:k + 4000, 0:1], q[k:k + 4000, 1:2]
        up = (a[None, :, 1] > z) != (b[None, :, 1] > z)
        xs = a[None, :, 0] + (z - a[None, :, 1]) / (b[None, :, 1] - a[None, :, 1] + 1e-12) * (b[None, :, 0] - a[None, :, 0])
        out[k:k + 4000] = (up & (x < xs)).sum(1) % 2 == 1
    return out


_G = {}


def _geo():
    """the outlines of both halves and the distance maps that shape the snow near them"""
    if "px" in _G:
        return _G
    c = _ragged(CRACK, 5, .5, ((6.0, .11), (1.6, .15), (0, .085)))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    n = _normals(c)                                               # N to S: the right-hand normal points west (-x)
    if n[:, 0].mean() > 0:
        n = -n
    end = np.minimum(s, s[-1] - s)
    g = .045 + .05 * _vn(s, s * 0, 1.7, 3) + .55 * np.clip(1 - end / 5.0, 0, 1) ** 2        # half the width of the hair crack
    ca, cb = c - n * g[:, None], c + n * g[:, None]
    A, B = _ragged(COAST_A, 21, .6), _ragged(COAST_B, 34, .6)
    A[0], A[-1], B[0], B[-1] = ca[-1], ca[0], cb[0], cb[-1]
    holes = []
    for k, (x, z, L, w, b) in enumerate(CREV):
        u = np.linspace(-.5, .5, int(L / .32))
        d = np.array([math.sin(math.radians(b)), math.cos(math.radians(b))])
        q = np.array([d[1], -d[0]])
        mid = .045 * L * np.sin(u * 5 + k) + .30 * (_vn(u * L, u * 0 + k, 1.1, 60) - .5)
        hw = w / 2 * np.clip(1 - (2 * u) ** 2, 0, 1) ** .6 * (.7 + .6 * _vn(u * L, u * 0 + k, .9, 61)) + .012
        P = [np.array([x, z]) + d * (v * L) + q * (m + o * h) for o in (1, -1) for v, m, h in (zip(u, mid, hw) if o > 0 else list(zip(u, mid, hw))[::-1])]
        holes.append(np.array(P))
    px, (x0, x1, z0, z1) = .1, RIM
    W, H = int(round((x1 - x0) / px)), int(round((z1 - z0) / px))
    ip = lambda p: np.int32(np.round((p - [x0, z0]) / px * 16))

    def dist(lines):
        m = np.full((H, W), 255, np.uint8)
        for q in lines:
            cv2.polylines(m, [ip(q)], False, 0, 1, cv2.LINE_8, 4)
        return cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32) * px
    _G.update(crack=c, s=s, n=n, ca=ca, cb=cb, A=A, B=B, polyA=np.vstack([ca, A[1:-1]]), polyB=np.vstack([cb[::-1], B[1:-1]]), holes=holes, px=px,
              d_coast=dist([A, B]), d_crack=dist([c]), d_hole=dist([np.vstack([h, h[:1]]) for h in holes]))
    return _G


def _samp(name, x, z):
    G = _geo()
    fx, fz = (np.asarray(x, float) - RIM[0]) / G["px"], (np.asarray(z, float) - RIM[2]) / G["px"]
    m = G[name]
    fx, fz = np.clip(fx, 0, m.shape[1] - 1.001), np.clip(fz, 0, m.shape[0] - 1.001)
    i, j = fx.astype(int), fz.astype(int)
    tx, tz = fx - i, fz - j
    return (m[j, i] * (1 - tx) + m[j, i + 1] * tx) * (1 - tz) + (m[j + 1, i] * (1 - tx) + m[j + 1, i + 1] * tx) * tz


# ---------------------------------------------------------------- the shape of the snow
def _st(x, z):
    """metres along the wind and across it (the +t side faces the sun)"""
    return x * WIND[0] + z * WIND[1], x * WIND[1] - z * WIND[0]


def _tongues(s, t, Ls, Lt, seed, gap=.3, edge=2.0):
    """wind-cut tongues of snow, 0..1: a steep nose, a crest that wanders, a sharp shadow side and a soft sunny side, thinning out to a tail"""
    out = np.zeros(np.shape(s))
    cj = np.floor(t / Lt).astype(np.int64)
    for dj in (-1, 0, 1):
        j = cj + dj
        off = _hash(j, j * 0 + 7, seed) * Ls
        ci = np.floor((s - off) / Ls).astype(np.int64)
        for di in (-1, 0):
            i = ci + di
            r1, r2, r3, r4, r5 = (_hash(i, j, seed + q) for q in (1, 2, 3, 4, 5))
            ds = s - (off + (i + .1 + .7 * r1) * Ls)
            u = ds / (Ls * (.45 + .95 * r3 ** 1.5))
            c = np.clip(u, 0, 1)
            dt = t - (j + .15 + .7 * r2) * Lt - (r4 - .5) * .34 * ds
            wd = Lt * (.34 + .40 * r4) * (.12 + .88 * np.clip(u / .42, 0, 1) ** .8) * (1 - .72 * c ** 1.3)
            q = dt / np.maximum(wd, 1e-3)
            flank = np.where(q < 0, _ss((1 + q) * edge), _ss(1 - q) ** 1.1)
            amp = np.where(_hash(i, j, seed + 6) < gap, 0.0, .30 + .70 * r5)
            out = np.maximum(out, amp * _ss(u / .26) * (1 - c) ** .8 * flank * (u > 0))
    return out


def _bare(x, z):
    """height of the snow: long swells, dunes, fields of wind-cut ridges with calm snow between, soft edges at the coast, a dip along every crevasse"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    dc, dk, dh = _samp("d_coast", x, z), _samp("d_crack", x, z), _samp("d_hole", x, z)
    calm = (.22 + .78 * _ss((dk - 1.0) / 5.0)) * (.30 + .70 * _ss((dc - .8) / 4.0)) * (.4 + .6 * _ss((dh - .5) / 2.5))
    y = 1.7 * (_vn(x, z, 41, 11) - .5) + .70 * (_vn(x, z, 17, 12) - .5) * calm + 2.6 * _ss((x - 22) / 42) + 1.0 * _ss((-x - 26) / 26)
    s, t = _st(x, z)                                              # bent a little, so no ridge lies quite like the next
    s, t = s + 5.0 * (_vn(x, z, 13, 15) - .5), t + 3.4 * (_vn(x, z, 16, 16) - .5) + .8 * (_vn(x, z, 4.6, 17) - .5)
    y = y + calm * .52 * _ss((_vn(s / 1.8, t, 23, 13) - .36) / .3) * _tongues(s, t, 29.0, 9.0, 31, .25, 1.5)        # long dunes
    f1 = _ss((_vn(s / 1.7, t, 12, 14) - .44) / .22)               # where the wind cut ridges
    f2 = _ss((_vn(s / 2.2, t, 8, 18) - .46) / .22)
    y = y + calm * (.29 * f1 * _tongues(s, t, 11.5, 3.3, 41, .38, 1.5) + .12 * np.maximum(f1 * .7, f2) * _tongues(s, t, 6.4, 2.0, 43, .35, 1.1))
    y = y - .60 * (1 - _ss(dc / 1.8)) ** 1.3 - .22 * np.exp(-(dh / .9) ** 2)
    return y


def _hump_h(k, x, z):
    """snow piled over something that is long gone: a nose to the wind, a crest, a long tail, flutes cut by the wind"""
    cx, _, cz = HUMP_A if k == "a" else HUMP_B
    s, t = _st(x - cx, z - cz)
    t = t + .5 * (_vn(x, z, 3.1, 93) - .5) + 1.7 * (_vn(s, s * 0 + 3, 3.4, 94) - .5) + .35 * np.sin(s * .8)
    bell = lambda q, sun, sh: np.exp(-np.where(q > 0, q / sun, q / sh) ** 2)          # the shadow side is the steeper one
    if k == "a":
        h = 1.62 * bell(t - .05 * s, 2.7, 1.75) * _ss((s + 4.6) / 4.2) * (1 - np.clip(s / 8.6, 0, 1)) ** 1.5
        h = h + .42 * bell(t + 2.6 - .10 * s, .9, .6) * _ss((s + 2.6) / 2.0) * (1 - np.clip(s / 7.5, 0, 1)) ** 1.2
    else:
        h = 1.38 * bell(t - .7, 2.3, 1.7) * _ss((s + 3.8) / 3.4) * (1 - np.clip(s / 6.6, 0, 1)) ** 1.4
        h = np.maximum(h, 1.05 * bell(t + 1.9 + .12 * s, 1.7, 1.2) * _ss((s + 1.4) / 2.4) * (1 - np.clip(s / 8.4, 0, 1)) ** 1.4)
    h = h * (.84 + .32 * _vn(s, s * 0 + 9, 2.1, 95)) * (1 + .20 * (_vn(s / 3.2, t, .95, 91) - .5)) + .10 * _tongues(s + 40, t + 40, 4.6, 1.3, 92, .2, 1.2) * _ss(h / .5)
    return h * h / (h + .11) * 1.07                               # runs out to nothing without a visible foot


def F(x, z):
    """height of the snow with the two humps on it"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    y = np.array(_bare(x, z))
    for k, at in (("a", HUMP_A), ("b", HUMP_B)):
        m = np.hypot(x - at[0], z - at[2]) < 10.5
        if m.any():
            if "base" + k not in _G:
                _G["base" + k] = float(_bare(np.array([at[0]]), np.array([at[2]]))[0])
            h = _hump_h(k, x[m], z[m])
            b = .8 * _ss(h / .5)
            y[m] = y[m] * (1 - b) + _G["base" + k] * b + h
    return y


def height(x, z):
    """the snow at x, z (numbers or arrays) while the shelf is whole. The place sets S.land to this"""
    one = np.ndim(x) == 0 and np.ndim(z) == 0
    x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)))
    y = F(x.ravel(), z.ravel()).reshape(x.shape)
    return float(y[0]) if one else y


def _slope(x, z, e=.09):
    gx, gz = (F(x + e, z) - F(x - e, z)) / (2 * e), (F(x, z + e) - F(x, z - e)) / (2 * e)
    N = np.stack([-gx, np.ones_like(gx), -gz], 1)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


# ---------------------------------------------------------------- painted surfaces
def _grid(box, w, h):
    x = box[0] + (np.arange(w) + .5) / w * (box[1] - box[0])
    z = box[2] + (np.arange(h) + .5) / h * (box[3] - box[2])
    return np.meshgrid(x, z)


def _tile(img, x, z, size):
    """a repeating picture sampled at world places"""
    n = img.shape[0]
    return cv2.remap(np.pad(img, ((0, 1), (0, 1)), mode="wrap"), ((x / size * n) % n).astype(np.float32), ((z / size * n) % n).astype(np.float32), cv2.INTER_LINEAR)


def _fine(x, z):
    """the finest wind work, metres: small sharp-nosed ridges, more in some places than in others, and grain; and its tone 0..1"""
    if "etch" not in _G:
        _G["etch"] = I._aniso(1024, 90, 34, 2.5), T.noise(1024, 5, 35, 3)
    grain, big = _G["etch"]
    hs, ts = [], []
    for i in range(0, x.shape[0], 128):                           # in strips: the pictures are large
        X, Z = x[i:i + 128], z[i:i + 128]
        s, t = _st(X, Z)
        k = .12 + .95 * _ss((_tile(big, s / 1.6, t, 47.0) - .36) / .34)
        s, t = s + 1.3 * (_vn(X, Z, 3.9, 61) - .5), t + 1.5 * (_vn(X, Z, 5.3, 62) - .5)
        a = _tongues(s, t, 3.4, 1.05, 63, .34, 2.4)
        b = _tongues(s + 11, t + 5, 1.5, .50, 64, .30, 2.0)
        g = _tile(grain, s, t, 7.0)
        hs.append(((.060 * a + .024 * b) * k + .007 * g).astype(np.float32))
        ts.append(np.clip(.42 + .5 * a * k + .25 * b * k + .3 * (g - .5), 0, 1).astype(np.float32))
    return np.vstack(hs), np.vstack(ts)


def tex_top(box, w, h, what):
    """the snow of the halves from above: blue in the hollows, white on the crests, glazed wind-scoured places"""
    X, Z = _grid(box, w, h)
    px = (box[1] - box[0]) / w
    if _G.get("fine", (None,))[0] != box:
        _G["fine"] = (box, *_fine(X, Z))
    _b, fine, ter = _G["fine"]
    if what == "n":
        return I._nmap(fine.astype(np.float32), px, 1.0)
    q = 4
    x, z = _grid(box, w // q, h // q)
    y = F(x, z).astype(np.float32)
    big = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    lo = cv2.GaussianBlur(y, (0, 0), .9 / (px * q), borderType=cv2.BORDER_REFLECT)
    cav = big(np.clip((y - lo) / .16, -1, 1))                     # + crest, - hollow
    glaze = big(_ss((_vn(x, z, 11, 81) * .7 + _vn(x, z, 4.2, 82) * .3 - .56) / .12))
    dc = big(_samp("d_coast", x, z))
    f = np.clip(.62 + .34 * cav + .22 * (ter - .5) - .13 * glaze - .10 * np.exp(-(dc / 2.2) ** 2), 0, 1)
    im = T.paint("#e9eef6", "#bccfeb", "#ffffff", f).astype(np.float32)
    sp = np.random.default_rng(9).random((h, w)) > .9992
    im[sp] = 255
    return T.done(im)


def _facets(w, h, count, seed, stretch=2.6):
    """a face broken into flat pieces: tone of every piece 0..1, how near its border, repeats sideways"""
    r = np.random.default_rng(seed)
    p = np.stack([r.uniform(0, w, count), r.uniform(0, h, count)], 1)
    tone = r.uniform(0, 1, count)
    q = np.vstack([p, p - [w, 0], p + [w, 0]]) / [1, stretch]
    X, Y = np.meshgrid(np.arange(0, w, 2.0), np.arange(0, h, 2.0))
    wx = 26 * (cv2.resize(T.noise(256, 6, seed + 1, 3), (X.shape[1], X.shape[0])) - .5)
    d, i = cKDTree(q).query(np.stack([(X + wx).ravel(), (Y / stretch).ravel()], 1), k=2)
    up = lambda a, m: cv2.resize(a.reshape(X.shape).astype(np.float32), (w, h), interpolation=m)
    return up(tone[i[:, 0] % count], cv2.INTER_LINEAR), np.clip(up(d[:, 1] - d[:, 0], cv2.INTER_LINEAR) / 6, 0, 1)


def tex_wall(kind="cut", w=2048, h=1024, seed=5):
    """the side of the shelf, 44 m long and as high as the cliff. cut: the fresh break, clear blue. coast: weathered, whiter.
    Years of snow in thin layers on top, pressed to blue ice below, broken into flat upright faces, veins of clear ice"""
    r = np.random.default_rng(seed)
    v = np.linspace(1, 0, h)[:, None] * np.ones((1, w), np.float32)
    wob = cv2.resize(T.noise(256, 3, seed, 3), (w, h)) - .5
    lay = v + wob * .05
    stops = {"cut": [(0, "#15507f"), (.10, "#1f6ea8"), (.34, "#3b95cc"), (.58, "#77bade"), (.74, "#b9d8ea"), (.86, "#dfe8ee"), (1, "#f2f4f4")],
             "coast": [(0, "#2a7fa6"), (.07, "#4f9fc6"), (.22, "#8cbfdc"), (.46, "#b5d1e4"), (.68, "#d5e2ec"), (.85, "#e6ecf0"), (1, "#f3f4f3")]}[kind]
    im = np.stack([np.interp(lay, [a for a, _ in stops], [T.rgb(c)[k] for _, c in stops]) for k in range(3)], 2).astype(np.float32)
    n = 150 if kind == "cut" else 110
    tone, bd = _facets(w, h, n, seed + 2)
    t2, b2 = _facets(w, h, n * 5, seed + 3, 1.8)
    im *= (.80 + .30 * tone + .13 * (t2 - .5))[..., None]
    im += (T.rgb("#e8f6ff") - im) * (.42 * (1 - _ss(bd / .16)) + .14 * (1 - _ss(b2 / .14)))[..., None]       # broken edges catch the light
    fl = K._streak(w, seed + 5, 9, 70).T[:h]                      # flutes run down the face
    im *= (.92 + .16 * fl)[..., None]
    for y in np.r_[r.uniform(.66, .985, 13), r.uniform(.3, .6, 2)]:                                             # the years: a thin dark line with dust above it
        d = (lay - y) * h
        g = _ss((cv2.resize(T.noise(256, 5, seed + int(y * 900), 3), (w, h)) - .30) / .3)       # a layer shows here and is lost there
        im *= (1 - .17 * g * np.exp(-(d / 2.0) ** 2) * (.4 + .6 * fl))[..., None]
        im += (T.rgb("#f6fafc") - im) * (.26 * g * np.exp(-((d - 4) / 2.6) ** 2))[..., None]
    for _ in range(9 if kind == "cut" else 4):                     # veins of clear, dark ice
        x, y, a = r.uniform(0, w), r.uniform(.1, .5) * h, math.pi / 2 + r.normal(0, .35)
        q = [(x, y)]
        for _j in range(14):
            a += r.normal(0, .16)
            q.append((q[-1][0] + math.cos(a) * 60, q[-1][1] + math.sin(a) * 60))
        m = np.zeros((h, w), np.uint8)
        for o in (-w, 0, w):
            cv2.polylines(m, [np.int32(np.array(q) + [o, 0])], False, 255, int(r.integers(4, 11)), cv2.LINE_AA)
        im += (T.rgb("#1f67a6") - im) * (cv2.GaussianBlur(m, (0, 0), 2.2).astype(np.float32) / 255 * .38)[..., None]
    fr = np.clip((cv2.resize(T.noise(512, 9, seed + 7, 4), (w, h)) - (.70 if kind == "cut" else .56)) * 3, 0, 1) * np.clip(v * 1.5 - .25, 0, 1)
    im += (T.rgb("#e2eaf0") - im) * (.45 * fr)[..., None]          # snow dust clinging to the ledges
    return T.done(im)


def _waves(n=1024, size=52.0, seed=3, wind=(-.55, -.83)):
    """a patch of sea that repeats: heights (m) and slopes from a wind-wave spectrum"""
    r = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, size / n) * 2 * np.pi
    kx, kz = np.meshgrid(k, k)
    kk = np.hypot(kx, kz)
    kk[0, 0] = 1
    c = (kx * wind[0] + kz * wind[1]) / kk
    lp = 2 * np.pi / 5.2                                          # longest waves about 5 m
    P = np.exp(-(lp / kk) ** 2 * 1.2) / kk ** 3.55 * (.10 + .90 * np.abs(c) ** 3) * np.exp(-(kk * .10) ** 2)
    P[0, 0] = 0
    H = np.sqrt(P) * np.fft.fft2(r.normal(0, 1, (n, n)))
    h, sx, sz = (np.real(np.fft.ifft2(q)) for q in (H, 1j * kx * H, 1j * kz * H))
    g = .15 / np.sqrt((sx ** 2 + sz ** 2).mean())
    return h * g, sx * g, sz * g


def tex_sea(what="c", n=1024):
    h, sx, sz = _waves(n)
    if what == "n":
        N = np.dstack([-sx, sz, np.ones_like(h)])                 # rows run towards +z, the picture's v runs towards -z
        N /= np.linalg.norm(N, axis=2, keepdims=True)
        return T.done((N * .5 + .5) * 255)
    q = h / h.std()
    big = T.noise(n, 3, 71, 3)
    im = T.paint("#1d5a86", "#123c62", "#4b9cc0", np.clip(.42 + .13 * q + .30 * (big - .5), 0, 1)).astype(np.float32)
    foam = _ss((q - 2.0) / .5) * _ss((T.noise(n, 60, 72, 3) - .45) / .2) * _ss((big - .35) / .3)
    im += (T.rgb("#c8dde4") - im) * (.75 * foam)[..., None]
    return T.done(im)


def tex_shoal(poly, box, px, seed):
    """the ice that goes on under water, seen through it: turquoise at the wall, fading out; slush and brash crumbs along the foot. RGBA"""
    w, h = int((box[1] - box[0]) / px), int((box[3] - box[2]) / px)
    m = np.full((h, w), 255, np.uint8)
    cv2.fillPoly(m, [np.int32((poly - [box[0], box[2]]) / px * 16)], 0, cv2.LINE_8, 4)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5) * px
    X, Z = _grid(box, w, h)
    a, b, c = _vn(X, Z, 11, seed), _vn(X, Z, 3.1, seed + 1), _vn(X, Z, .8, seed + 2)
    wide = 3.0 + 7.0 * a + 1.8 * (b - .5)
    k = np.clip(1 - d / wide, 0, 1)
    al = .86 * k ** 1.25 * (.82 + .30 * (b - .5) + .16 * (c - .5))
    im = T.paint("#217c97", "#114b6a", "#55b0ba", np.clip(k * 1.0 + .15 * (b - .5), 0, 1)).astype(np.float32)
    sl = _ss((c * .5 + _vn(X, Z, .35, seed + 3) * .5 - .40 - .42 * np.clip(d / (1.2 + 3.4 * a), 0, 1.3)) / .10)       # slush
    im += (T.rgb("#b9d3e2") - im) * sl[..., None]
    al = np.clip(np.maximum(al, .80 * sl), 0, 1) * _ss((13.5 - d) / 2)
    return np.dstack([T.done(im), T.done(al * 255)])


def tex_streaks(n=1536, size=460.0, seed=12):
    """long threads of slush and calm water drawn out by the wind over the open sea. RGBA"""
    X, Z = _grid((-size / 2, size / 2, -size / 2, size / 2), n, n)
    u, v = X * .83 + Z * .55, -X * .55 + Z * .83
    v = v + 26 * (_vn(u, v, 90, seed) - .5) + 9 * (_vn(u, v, 28, seed + 1) - .5)
    f = _vn(u / 7.5, v, 7.0, seed + 2) * .6 + _vn(u / 5, v, 2.6, seed + 3) * .4
    fld = _ss((_vn(X, Z, 70, seed + 4) - .40) / .3)
    th = np.clip((f - .60) / .16, 0, 1) * fld
    cr = _ss((_vn(X, Z, .9, seed + 5) * .5 + th * .75 - .62) / .12)     # crumbs inside the threads
    slick = _ss((_vn(u / 6, v, 15, seed + 6) * .7 + _vn(u / 3, v, 4, seed + 7) * .3 - .56) / .16) * .0
    a = np.clip(.34 * th + .60 * cr * th, 0, .9)
    im = np.zeros((n, n, 3), np.float32) + T.rgb("#bcd6e2")
    s_ = (slick * (1 - a))[..., None]
    al = a + slick * (1 - a)
    im = im * (1 - s_) + T.rgb("#4d8ba6") * s_
    edge = np.clip((size / 2 - np.maximum(np.abs(X), np.abs(Z))) / 40, 0, 1)
    return np.dstack([T.done(im), T.done(al * edge * 255)])


def tex_crack(n=256, h=2048, seed=8):
    """looking down into the open crack, 24 m of it. Across the picture from the west lip (u = 0) to the east lip: the sunlit top of the west wall,
    blue ice broken into upright pieces, then black-blue depth"""
    r = np.random.default_rng(seed)
    u = (np.arange(n) + .5) / n * np.ones((h, 1))
    sh, tn, y = np.zeros((h, 1)), np.ones((h, 1)), 0
    while y < h:
        k = int(8 * (1 + r.pareto(1.1)))
        sh[y:y + k], tn[y:y + k] = r.uniform(-.05, .08), r.uniform(.84, 1.10)
        y += k
    q = np.clip(u + sh, 0, 1)
    st = [(0, "#cfe0ee"), (.045, "#b4d3e8"), (.055, "#5c9fcd"), (.20, "#4184b8"), (.215, "#245f98"), (.36, "#1a4a80"), (.375, "#0e2c59"), (.60, "#0a1f45"), (.93, "#081836"), (.95, "#1d4a7c"), (1, "#3a71a6")]
    im = np.stack([np.interp(q, [a for a, _ in st], [T.rgb(c)[k] for _, c in st]) for k in range(3)], 2)
    return T.done(im * tn[..., None])


def tex_slush(w=512, h=896, seed=14):
    """slush and crumbs between the pieces of brash, 20 x 35 m, in torn patches. RGBA"""
    X, Z = _grid((-10, 10, -17.5, 17.5), w, h)
    d = np.hypot(X / 9.0, Z / 16.0) + 1.1 * (_vn(X, Z, 6.5, seed) - .5) + .5 * (_vn(X, Z, 2.2, seed + 1) - .5)
    c = _vn(X, Z, .55, seed + 2) * .5 + _vn(X, Z, .22, seed + 3) * .3 + _vn(X, Z, 1.6, seed + 4) * .2
    a = _ss((1.0 - d) / .5)
    al = a * (.16 + .74 * _ss((c - .60 + .12 * a) / .05)) * _ss((10 - np.abs(X)) / 1.5) * _ss((17.5 - np.abs(Z)) / 2)
    im = T.paint("#9dc3d8", "#6fa3c0", "#cfe0ea", np.clip(_vn(X, Z, .4, seed + 5), 0, 1))
    return np.dstack([T.done(im), T.done(al * .8 * 255)])


def tex_pan(n=768, seed=19):
    """the top of drifting ice, 5 m of it: thin blown snow over blue ice, hair cracks, melt spots"""
    a, b, c = T.noise(n, 5, seed, 4), T.noise(n, 17, seed + 1, 3), T.noise(n, 90, seed + 2, 2)
    im = T.paint("#dbeaf4", "#a3cce3", "#fbfdff", np.clip(.20 + .75 * _ss((a * .65 + b * .35 - .30) / .34) + .22 * (c - .5), 0, 1)).astype(np.float32)
    r = np.random.default_rng(seed)
    for _ in range(26):
        p, g = r.uniform(0, n, 2), r.uniform(0, 6.283)
        q = [p.copy()]
        for _j in range(int(r.integers(3, 9))):
            g += r.normal(0, .5)
            p = p + [math.cos(g) * 34, math.sin(g) * 34]
            q.append(p.copy())
        cv2.polylines(im, [np.int32(q)], False, (112, 168, 206), int(r.integers(1, 4)), cv2.LINE_AA)
    return T.done(im)


def tex_halo(n=128):
    """the foot of a floe seen through the water: turquoise at the ice (u = 0), fading outwards. RGBA"""
    u = (np.arange(n) + .5) / n * np.ones((16, 1))
    im = T.rgb("#3a94a8") + (T.rgb("#154f70") - T.rgb("#3a94a8")) * u[..., None] ** .8
    return np.dstack([T.done(im), T.done(255 * .60 * (1 - _ss(u)) ** 1.1)])


def tex_haze(h=256):
    """the haze that lies on the horizon. RGBA, thick at the foot"""
    v = np.linspace(1, 0, h)[:, None] * np.ones((1, 8))
    im = np.zeros((h, 8, 3)) + T.rgb("#d5e0ec")
    im = im + (T.rgb("#eee4d6") - im) * (v ** .7)[..., None]
    return np.dstack([T.done(im), T.done(255 * .94 * (1 - _ss(v)) * _ss(v / .10))])


_SRC = {}


def _pic(S, name, fn, *a):
    """paints a surface once; a new name whenever this file's painting code changes"""
    if not _SRC:
        t = open(os.path.abspath(__file__), encoding="utf8").read()
        _SRC["k"] = hashlib.md5((t[t.index("# ---------------------------------------------------------------- the plan of the place"):t.index("# ---------------------------------------------------------------- painted surfaces")] + t.split("- painted surfaces")[1].split("_SRC = {}")[0]).encode()).hexdigest()[:6]
    f = f"mapshelf_{name}_{_SRC['k']}.png"
    p = os.path.join(S.texdir, f)
    if not os.path.exists(p):
        os.makedirs(S.texdir, exist_ok=True)
        im = fn(*a)
        cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA if im.shape[2] == 4 else cv2.COLOR_RGB2BGR))
    return f


def mats(S):
    gl = _pic(S, "gloss", lambda: np.full((32, 32, 3), 236, np.uint8))
    for k, bx, w, h in (("core", CORE, 2048, 3072), ("rim", RIM, 2048, 2048)):
        S.mat("sh_" + k, SNOW, _pic(S, k, tex_top, bx, w, h, "c"), 1.0, .62, emit=.035)
        S.mats["sh_" + k].update(nrm=_pic(S, k + "_n", tex_top, bx, w, h, "n"), gls=gl, bump=1.7)
    S.mat("sh_cut", "#bcd9ef", _pic(S, "cut", tex_wall, "cut", 2048, 1024, 5), 1.0, .72, emit=.10, bump=.3)
    S.mat("sh_coast", "#b9d4ec", _pic(S, "coast", tex_wall, "coast", 2048, 1024, 15), 1.0, .72, emit=.12, bump=.4)
    S.mat("sh_sea", "#86b4dc", _pic(S, "sea", tex_sea, "c"), 52.0, .16, metal=.1, emit=.05, flow=(.0016, .0026))
    S.mats["sh_sea"].update(nrm=_pic(S, "sea_n", tex_sea, "n"), gls=gl, bump=1.8)
    S.mat("sh_streaks", "#ffffff", _pic(S, "streaks", tex_streaks), 1.0, kind="flat", alpha=.99)
    S.mat("sh_crack", "#ffffff", _pic(S, "crack", tex_crack), 1.0, kind="flat")
    S.mat("sh_slush", "#ffffff", _pic(S, "slush", tex_slush), 1.0, kind="flat", alpha=.99)
    S.mat("sh_haze", "#ffffff", _pic(S, "haze", tex_haze), 1.0, kind="flat", alpha=.99)
    S.mat("sh_cap", "#dbe4f2", rough=.7, emit=.08)                # snow lying on broken pieces
    S.mat("sh_blue", "#86b9dc", rough=.24, emit=.12)              # the broken sides of a piece
    S.mat("sh_pale", "#9fc6ec", rough=.4, emit=.12)
    S.mat("sh_wcap", "#e6f2fb", _pic(S, "pan", tex_pan), 5.0, .6, emit=.27, bump=.8)               # brash lies in the shade of the cliff: it must still read as ice
    S.mat("sh_wblue", "#7fbbdc", rough=.24, emit=.22)
    S.mat("sh_halo", "#ffffff", _pic(S, "halo", tex_halo), 1.0, kind="flat", alpha=.99)      # a floe's foot under water
    S.mat("sh_far", "#dbe3f0", rough=.9, emit=.08)                # snow on the far bergs
    S.mat("sh_far2", "#d3deee", rough=.9, emit=.22)               # the same behind more air
    S.mat("sh_coast2", "#b9cade", _pic(S, "coast", tex_wall, "coast", 2048, 1024, 15), 1.0, .5, emit=.26, bump=.8)
    S.mat("sh_seam", "#6c9bd0", kind="flat")                      # the hair crack while the shelf is whole
    S.mat("sh_bamboo", "#a9853c", rough=.6)
    S.mat("sh_joint", "#5e4720", rough=.7)
    S.mat("sh_rag", "#c4582f", rough=.95)


# ---------------------------------------------------------------- the two halves
def _uv_box(v, box):
    return np.stack([(v[:, 0] - box[0]) / (box[1] - box[0]), (box[3] - v[:, 2]) / (box[3] - box[2])], 1)


def _top_faces(S, V, N, tri, node):
    """a piece of snow surface, painted fine near the break and coarser further out"""
    c = V[tri].mean(1)
    near = (c[:, 0] > CORE[0] + .5) & (c[:, 0] < CORE[1] - .5) & (c[:, 2] > CORE[2] + .5) & (c[:, 2] < CORE[3] - .5)
    for mat, box, q in (("sh_core", CORE, tri[near]), ("sh_rim", RIM, tri[~near])):
        if len(q):
            u, i = np.unique(q, return_inverse=True)
            S.add(Mesh(V[u], i.reshape(-1, 3), N[u], _uv_box(V[u], box)), mat, node=node)


def _skin(S, poly, holes, node):
    """the snow surface of one half: points along its outline and its crevasses, a fine net near the break, a wider one further out"""
    r = np.random.default_rng(17)
    P = []
    ha, hb = np.array(HUMP_A)[[0, 2]], np.array(HUMP_B)[[0, 2]]
    dh = lambda q: np.minimum(np.linalg.norm(q - ha - [.4, 1.2], axis=1), np.linalg.norm(q - hb - [.4, 1.2], axis=1))
    for box, c in ((CORE, .23), (RIM, .37), ((-18, 18, -18, 14), .13)):
        R = math.hypot(box[1] - box[0], box[3] - box[2]) / 2 + 1
        a, b = np.meshgrid(np.arange(-R, R, c * 1.22), np.arange(-R, R, c * .86))
        a[1::2] += c * .61
        q = np.stack([(a * WIND[0] + b * WIND[1]).ravel() + (box[0] + box[1]) / 2, (a * WIND[1] - b * WIND[0]).ravel() + (box[2] + box[3]) / 2], 1)
        q = q[(q[:, 0] > box[0]) & (q[:, 0] < box[1]) & (q[:, 1] > box[2]) & (q[:, 1] < box[3])]
        if c > .3:
            q = q[~((q[:, 0] > CORE[0]) & (q[:, 0] < CORE[1]) & (q[:, 1] > CORE[2]) & (q[:, 1] < CORE[3]))]
        elif c > .2:
            q = q[dh(q) > 6.6]
        else:
            q = q[dh(q) <= 6.6]
        P.append(q + r.uniform(-.05, .05, q.shape) * c)
    P = np.vstack(P)
    G = _geo()
    m = np.zeros(G["d_coast"].shape, np.uint8)
    ip = lambda p: np.int32(np.round((p - [RIM[0], RIM[2]]) / G["px"] * 16))
    cv2.fillPoly(m, [ip(poly)], 1, cv2.LINE_8, 4)
    for h in holes:
        cv2.fillPoly(m, [ip(h)], 0, cv2.LINE_8, 4)
    ij = np.clip(((P - [RIM[0], RIM[2]]) / G["px"]).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
    ok = (m[ij[:, 1], ij[:, 0]] > 0) & (_samp("d_coast", *P.T) > .33) & (_samp("d_crack", *P.T) > .30) & (_samp("d_hole", *P.T) > .22)
    edge = np.vstack([poly] + list(holes))
    A = np.vstack([edge, P[ok]])
    tri = Delaunay(A).simplices.astype(np.int64)
    rim = (tri < len(edge)).sum(1) >= 2                           # only triangles on the outline can lie outside
    c = A[tri[rim]].mean(1)
    good = _inside(poly, c)
    for h in holes:
        good &= ~_inside(h, c)
    keep = np.ones(len(tri), bool)
    keep[rim] = good
    tri = tri[keep]
    a, b, c = (A[tri[:, k]] for k in range(3))
    up = (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
    tri[up < 0] = tri[up < 0][:, ::-1]
    V = np.stack([A[:, 0], F(A[:, 0], A[:, 1]), A[:, 1]], 1)
    _top_faces(S, V, _slope(A[:, 0], A[:, 1]), tri, node)


def _carve(m, k=.62):
    """light on a carved face: mostly flat pieces, a little rounding"""
    f = m.flat()
    n = f.n * k + m.n[m.i.ravel()] * (1 - k)
    f.n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    f.uv = m.uv[m.i.ravel()]
    return f


COAST_PROF = [(1, 0), (.985, .16), (.95, .22), (.90, .05), (.80, -.15), (.70, -.05), (.60, .05), (.50, -.10), (.41, .10), (.33, .30), (.26, .45), (.19, .30), (.12, .15), (.065, -.35), (.02, -.95), (-.03, -.80), (-.10, .4)]
CUT_PROF = [(1, 0), (.985, -.02), (.94, -.08), (.88, .02), (.81, -.12), (.74, -.02), (.66, .08), (.58, -.06), (.50, .10), (.42, .02), (.34, .20), (.27, .10), (.20, .28), (.13, .20), (.07, .05), (.02, -.35), (-.03, -.25), (-.10, .4)]


def _wall(S, line, out, mat, node, seed, prof, rough=1.0, top=None, shadow=True, cap=0.0, span=44.0, sea=SEA_Y):
    """a cliff under a line of the outline: upright columns of different depth, ledges, an undercut at the water; out = unit normals away from the ice"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    top = F(line[:, 0], line[:, 1]) if top is None else top
    end = _ss(np.minimum(s, s[-1] - s) / 1.6)
    # columns: every few metres the face jumps in or out; the jump lines lean
    rows = []
    for v, o in prof:
        y = sea + v * (top - sea)
        ss = s + .9 * np.sin(v * 5 + seed) + 1.6 * (v - .5) * np.sin(s * .11 + seed)
        c1, c2 = ss / 3.4, ss / 1.25 + 7
        w1 = c1 + .35 * np.sin(c1 * 2.1 + seed)
        i1, i2 = np.floor(w1), np.floor(c2)
        hop = lambda i, f, q: _hash(i, i * 0 + q, seed) * (1 - _ss((f - .86) / .14)) + _hash(i + 1, i * 0 + q, seed) * _ss((f - .86) / .14)
        big = hop(i1, w1 - i1, int(v * 3.3 + 9)) - .5             # a column is broken into three storeys
        sml = hop(i2, c2 - i2, int(v * 6.4 + 40)) - .5
        lean = (_vn(s, s * 0 + v * 9, 9.0, seed + 3) - .5) * 1.5
        k = _ss((1 - v) / .10) * end * rough                      # the top line stays where the snow ends
        d = o * end * (rough if v < .97 else 1) + k * (1.05 * big + .42 * sml + lean * (1 - v))
        rows.append(np.stack([line[:, 0] + out[:, 0] * d, y, line[:, 1] + out[:, 1] * d], 1))
    m = sheet(np.array(rows))
    m.uv = np.stack([np.tile(s / span, len(prof)), np.repeat(np.clip([v for v, _ in prof], 0, .998), len(s))], 1)
    fn = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]]).reshape(-1, 3)
    o3 = np.stack([out[:, 0], out[:, 0] * 0, out[:, 1]], 1)
    if np.sum(fn * np.tile(o3, (len(prof), 1))[m.i[:, 0]]) < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    m = _carve(m)
    S.add(m, mat, node=node, shadow=shadow)
    if shadow:                                                    # where a column overhangs its neighbour the back shows too
        S.add(Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), mat, node=node, shadow=False)


def _crevasse(S, h, node):
    """the inside of a crevasse: two blue walls that meet in the dark"""
    n = len(h) // 2
    a, b = h[:n], h[n:][::-1]
    mid = (a + b) / 2
    L = np.linspace(0, 1, n)
    sd = 1 if a[n // 2, 0] < b[n // 2, 0] else -1                 # the west wall catches the sun
    deep = -9 * np.sin(np.pi * np.clip(L, .02, .98)) ** .5
    for q, o in ((a, 1), (b, -1)):
        top = F(q[:, 0], q[:, 1])
        rows, uv = [], []
        for v in np.linspace(0, 1, 7):
            p = q + (mid - q) * v ** 1.6 * .9
            rows.append(np.stack([p[:, 0], top + deep * v, p[:, 1]], 1))
            uv.append(np.stack([np.full(n, (.10 if o * sd > 0 else .34) + .50 * v ** .38), L * .4], 1))
        m = sheet(np.array(rows))
        m.uv = np.vstack(uv)
        c = np.array([mid[:, 0].mean(), -4, mid[:, 1].mean()])
        if np.sum(m.n * (c - m.v)) < 0:
            m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
        S.add(m, "sh_crack", node=node)


# ---------------------------------------------------------------- broken pieces
_CH = {}


def _chunk(k, flat=.45):
    """one of a few broken slabs, about 1 m in radius: (snowy top, blue sides)"""
    key = (k, flat)
    if key not in _CH:
        r = np.random.default_rng(900 + k)
        n = int(r.integers(4, 7))
        a = (np.arange(n) + r.uniform(-.28, .28, n)) / n * 2 * np.pi + r.uniform(0, 6)
        R = r.uniform(.74, 1.12, n)
        sq = r.uniform(.60, .95)
        ring = lambda q, y, dy: np.stack([np.cos(a) * R * q, y + r.uniform(-dy, dy, n), np.sin(a) * R * q * sq], 1)
        P = np.vstack([ring(r.uniform(.86, .94), flat, .02), ring(1.0, flat * .74, .06), ring(r.uniform(.80, .95), -flat * .8, .08)])
        q = ConvexHull(P)
        tri = q.simplices.astype(np.int64)
        f = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
        fl = np.sum(f * q.equations[:, :3], 1) < 0
        tri[fl] = tri[fl][:, ::-1]
        up = q.equations[:, 1] > .55
        _CH[key] = Mesh(P, tri[up]).flat(), Mesh(P, tri[~up]).flat(), P[n:2 * n][:, [0, 2]]
    return _CH[key]


def _halo(p, w, y=0.0):
    """a soft rim round the closed outline p (x, z), w metres wide"""
    n = _normals(p, True, 1)
    if np.sum(n * (p - p.mean(0))) < 0:
        n = -n
    c = lambda q: np.vstack([q, q[:1]])
    if len(p) < 9:                                                # a small piece: the same outline, larger
        n = p - p.mean(0)
        n = n / np.linalg.norm(n, axis=1).mean()
    m = sheet(np.array([np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1) for q in (c(p.mean(0) + (p - p.mean(0)) * .80), c(p + n * .35 * w), c(p + n * w))]))
    m.uv = np.stack([np.repeat([.004, .35, .996], len(p) + 1), np.tile(np.linspace(0, 1, len(p) + 1), 3)], 1)
    return m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _pieces(S, items, node, flat=.45, cap="sh_cap", side="sh_blue", shadow=True, kinds=9):
    """items: (place, rot, scale) of broken pieces"""
    by = {}
    for k, q in enumerate(items):
        by.setdefault(k % kinds, []).append(q)
    A, B = [], []
    for k, q in by.items():
        t, s = _chunk(k, flat)[:2]
        A.append(many(t, q))
        B.append(many(s, q))
    if A:
        S.add(_join(A), cap, node=node, shadow=shadow)
        S.add(_join(B), side, node=node, shadow=shadow)


def _foot(S, line, out, node, seed, n):
    """rubble at the foot of a cliff: heaps of fallen blocks in the water, lone pieces between them"""
    r = np.random.default_rng(seed)
    it = []
    heaps = r.integers(6, len(line) - 6, max(3, n // 26))
    for k in range(n):
        if r.random() < .62:
            c = int(np.clip(r.choice(heaps) + r.normal(0, 3.2), 0, len(line) - 1))
            o, big = abs(r.normal(0, 1.5)) + .1, 1.0
        else:
            c, o, big = int(r.integers(0, len(line))), abs(r.normal(0, 3.6)) + .5, .62
        q = min(2.1, .32 * (1 + r.pareto(2.3))) * big
        y = SEA_Y + max(0, 1.0 - o) * r.uniform(.2, 1.1) * big - q * .10
        p = line[c] + out[c] * o
        it.append(((p[0], y, p[1]), (r.normal(0, 13), r.uniform(0, 360), r.normal(0, 13)), (q, q * r.uniform(.7, 1.2), q)))
    _pieces(S, it, node, .40, "sh_wcap", "sh_wblue")


def halves(S):
    G = _geo()
    S.node("half_a", (0, 0, 0))
    S.node("half_b", (0, 0, 0))
    ha = [h for h in G["holes"] if h[:, 0].mean() > 0]
    hb = [h for h in G["holes"] if h[:, 0].mean() < 0]
    for node, poly, cut, coast, holes, sd in (("half_a", G["polyA"], G["ca"], G["A"], ha, 3), ("half_b", G["polyB"], G["cb"], G["B"], hb, 8)):
        _skin(S, poly, holes, node)
        o = -1 if node == "half_a" else 1                         # the break of half_a looks west, that of half_b east
        nc = _normals(cut, smooth=9)
        nc = nc if nc[:, 0].mean() * o > 0 else -nc               # smooth, so neighbouring columns never cross
        nk = _normals(coast, smooth=9)
        c = poly.mean(0)
        if np.sum(nk * (coast - c)) < 0:
            nk = -nk
        _wall(S, cut, nc, "sh_cut", node, sd, CUT_PROF, .85)
        _wall(S, coast, nk, "sh_coast", node, sd + 20, COAST_PROF, 1.15)
        for h in holes:
            _crevasse(S, h, node)
        if o < 0:                                                 # the thin blue line of the closed seam: a thread of ice just under the snow
            i = slice(8, -8)
            a, b = cut[i] - nc[i] * .10, G["cb"][i] + nc[i] * .03
            m = sheet(np.array([np.stack([q[:, 0], F(q[:, 0], q[:, 1]) - .035, q[:, 1]], 1) for q in (a, b)]))
            S.node("seam", (0, 0, 0), parent="half_a")
            S.add(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_seam", node="seam", shadow=False)
        _foot(S, coast, nk, node, sd + 40, 420)
        _foot(S, cut, nc, node, sd + 60, 130)
        x0, z0 = poly.min(0) - 15
        x1, z1 = poly.max(0) + 15
        bx, y = (x0, x1, z0, z1), SEA_Y + (.10 if node == "half_a" else .17)
        nm = "sh_shoal_" + node[-1]
        S.mat(nm, "#ffffff", _pic(S, nm[3:], tex_shoal, poly, bx, .11, 30 + sd), 1.0, kind="flat", alpha=.99)
        S.add(Mesh([(x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), nm, node=node, shadow=False)


# ---------------------------------------------------------------- the two humps
def humps(S, poles=True):
    """the two big drifts (they are part of the snow) get their standing points hump_a, hump_b; poles = a leaning bamboo
    pole with a torn rag in each (parts pole_a, pole_b, standing points at their tips)"""
    for k, at in (("a", HUMP_A), ("b", HUMP_B)):
        node = "pole_" + k
        X, Z = np.meshgrid(at[0] + np.arange(-6, 6, .1), at[2] + np.arange(-6, 6, .1))
        h = _hump_h(k, X, Z)
        # the pole: bamboo with dark joints, leaning, a torn rag of its flag
        j = np.unravel_index(np.argmax(h), h.shape)
        b = np.array([X[j], height(X[j], Z[j]), Z[j]])
        S.spot("hump_" + k, (float(b[0]), float(b[1]), float(b[2])))
        if not poles:
            continue
        S.node(node, (0, 0, 0), parent="half_" + k)
        d, L = ((.30, 1, .02), 3.7) if k == "a" else ((-.40, 1, -.10), 3.3)
        d = np.array(d, float) / np.linalg.norm(d)
        u = np.linspace(-.25, 1, 9)
        bend = np.array([.10, 0, .06]) if k == "a" else np.array([-.05, 0, .10])
        P = [b + d * L * q + bend * max(q, 0) ** 2 for q in u]
        S.add(tube(P, [.080 - .026 * max(q, 0) for q in u], 7), "sh_bamboo", node=node)
        for q in (.16, .33, .50, .66, .82):
            p = b + d * L * q + bend * q * q
            S.add(tube([p - d * .03, p + d * .03], .094 - .026 * q, 7), "sh_joint", node=node)
        tip = b + d * L * .97 + bend * .94
        wx, wz = WIND
        rows = []
        for a_ in np.linspace(0, 1, 9):
            ln = 1.05 if k == "a" else .72
            q = tip + np.array([wx, 0, wz]) * a_ * ln + np.array([wz, 0, -wx]) * .10 * math.sin(a_ * 7) - np.array([0, .42 * a_ ** 1.4, 0])
            rag = .46 * (1 - .35 * a_) * (1 if a_ < .85 else .55)
            rows.append([q, q - d * rag * .5 + [0, -.03 * math.sin(a_ * 9), 0], q - d * rag])
        m = sheet(np.array(rows))
        S.add(m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_rag", node=node)
        S.spot("pole_" + k, tuple(float(q) for q in tip))


# ---------------------------------------------------------------- the crack that grows
def _along(line, s, q):
    return np.stack([np.interp(q, s, line[:, 0]), np.interp(q, s, line[:, 1])], 1)


CHUNKS = 6                                                         # the crack grows piece by piece: crack1_0 (south end) .. crack1_5 (north tip)


def _slit(S, p, n, wl, wr, node, lift=.06, s0=0.0):
    """a strip lying on the snow: the picture of an open crack, wl metres to the west of the line, wr to the east"""
    rows, uv = [], []
    s = s0 + np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for u in np.linspace(0, 1, 7):
        o = wl * (1 - u) - wr * u                                 # n points west
        q = p + n * o[:, None]
        rows.append(np.stack([q[:, 0], F(q[:, 0], q[:, 1]) + lift, q[:, 1]], 1))
        uv.append(np.stack([np.full(len(p), .004 + .992 * u), s / 24.0], 1))
    m = sheet(np.array(rows))
    m.uv = np.vstack(uv)
    if m.n[:, 1].mean() < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    S.add(m, "sh_crack", node=node, shadow=False)


def tips():
    """where the crack has got to when each of its pieces appears: {"tip1_0": (x, y, z), ... "tip3_5": ...}, .2 m above the
    snow. The place has the same points as standing points; throw chips of ice up there in the frame the piece appears"""
    G = _geo()
    c, s = G["crack"], G["s"]
    out = {}
    for node, (za, zb) in STAGES.items():
        i = np.where((c[:, 1] <= za) & (c[:, 1] >= zb))[0]
        q = np.arange(s[i[0]], s[i[-1]], .28)
        p = _along(c, s, q)
        for m in range(CHUNKS):
            j0 = int(round((len(q) - 1) * (1 - (m + 1) / CHUNKS)))
            out["tip%s_%d" % (node[-1], m)] = (round(float(p[j0][0]), 2), round(float(height(*p[j0])) + .2, 2), round(float(p[j0][1]), 2))
    return out


def cracks(S):
    """the open crack in three lengths (crack1 in the south .. crack3 in the north), each in six pieces that appear one after
    the other, thin side cracks on both halves, and the broken blocks along the torn edges (lip_a, lip_b)"""
    G = _geo()
    c, s, n = G["crack"], G["s"], G["n"]
    ns = _normals(c, smooth=6)
    ns = ns if ns[:, 0].mean() < 0 else -ns
    r = np.random.default_rng(77)
    lips = {"a": [], "b": []}
    for node, (za, zb) in STAGES.items():
        S.node(node, HIDE)
        for sd in "ab":
            S.node("side%s_%s" % (node[-1], sd), HIDE, parent="half_" + sd)
        for m in range(CHUNKS):
            S.node("%s_%d" % (node, m), (0, 0, 0), parent=node)
            for sd in "ab":
                S.node("side%s_%s_%d" % (node[-1], sd, m), (0, 0, 0), parent="side%s_%s" % (node[-1], sd))
        i = np.where((c[:, 1] <= za) & (c[:, 1] >= zb))[0]
        q = np.arange(s[i[0]], s[i[-1]], .28)                     # runs from north to south
        p, nn = _along(c, s, q), np.stack([np.interp(q, s, ns[:, k]) for k in (0, 1)], 1)
        taper = _ss((q - q[0]) / 8.0) ** .8                       # its northern end is a point
        if node == "crack3":
            taper = np.maximum(taper, .5)                         # the last piece runs out into the sea
        w = .13 + 1.05 * _vn(q, q * 0, 5.2, 5) ** 2.2 + .22 * _vn(q, q * 0, 1.9, 6)

        def jag(sd):                                              # angular lips: straight pieces between random corners
            rr = np.random.default_rng(sd + len(node) + int(q[0] * 7))
            kn = np.r_[q[0], q[0] + np.cumsum(rr.uniform(.22, .95, int((q[-1] - q[0]) / .4) + 4))]
            return .46 * (np.interp(q, kn, rr.uniform(0, 1, len(kn))) - .5)
        wl, wr = (np.clip(w + jag(7), .12, 2) * taper + .02, np.clip(w * .8 + jag(9), .10, 2) * taper + .02)
        nq = len(q)
        piece = lambda j: min(CHUNKS - 1, int((nq - 1 - j) / (nq - 1) * CHUNKS))            # q runs from the north tip to the south, the crack grows northward
        for m in range(CHUNKS):
            j0, j1 = int(round((nq - 1) * (1 - (m + 1) / CHUNKS))), int(round((nq - 1) * (1 - m / CHUNKS)))
            _slit(S, p[j0:j1 + 1], nn[j0:j1 + 1], wl[j0:j1 + 1], wr[j0:j1 + 1], "%s_%d" % (node, m), s0=.28 * j0)
        # side cracks: thin, they leave the main one at a slant and die out
        for _ in range(int((q[-1] - q[0]) / 5.5)):
            k = int(r.integers(0, len(q)))
            sg = 1 if r.random() < .5 else -1
            L = r.uniform(2.5, 8.5) * (.4 + .6 * taper[k])
            t = np.array([-nn[k][1], nn[k][0]]) * (1 if r.random() < .7 else -1)
            d = nn[k] * sg * r.uniform(.5, 1.0) + t * r.uniform(.5, 1.2)
            d /= np.linalg.norm(d)
            e = _ragged([p[k], p[k] + d * L * .5 + nn[k] * r.normal(0, .5), p[k] + d * L], int(r.integers(1, 9999)), .45)
            own = np.float32(G["polyB"] if sg > 0 else G["polyA"]).reshape(-1, 1, 2)
            far = np.array([cv2.pointPolygonTest(own, (float(q_[0]), float(q_[1])), True) for q_ in e])
            bad = np.where(far < .16)[0]                          # it begins where the snow of its own half begins: nothing may hang over the gap
            e = e[(bad.max() + 1) if len(bad) else 0:]
            if len(e) < 5:
                continue
            m_ = _normals(e)
            m_ = m_ if m_[:, 0].mean() < 0 else -m_
            tw = np.linspace(1, 0, len(e)) ** .7 * r.uniform(.05, .16) + .012
            _slit(S, e, m_, tw, tw, "side%s_%s_%d" % (node[-1], "b" if sg > 0 else "a", piece(k)), .05)     # n points west: that is half_b's side
        it = {"a": [], "b": []}
        by = {}
        k = 0.0
        while k < q[-1] - q[0]:                                   # blocks and slabs along both lips
            k += r.exponential(.055)
            j = min(int(k / .28), len(q) - 1)
            if (taper[j] < .25 and r.random() < .7) or float(_vn(np.array([q[j]]), np.array([4.0]), 3.6, 78)[0]) < r.uniform(.05, .75):
                continue
            side = "b" if r.random() < .5 else "a"
            sg = 1 if side == "b" else -1
            z_ = min(.72, .085 * (1 + r.pareto(1.55))) * (.5 + .5 * taper[j])
            o = (wl[j] if sg > 0 else wr[j]) + z_ * .55 + abs(r.normal(0, .60)) * (1 if z_ < .3 else .30)
            x, z = p[j] + nn[j] * sg * o + r.normal(0, .1, 2)
            up = z_ > .34
            tilt = (r.normal(0, 12), r.uniform(0, 360), (r.uniform(8, 26) if up else r.normal(0, 14)))
            it[side].append(((x, height(x, z) + z_ * (.16 if up else .10), z), tilt, (z_, z_ * r.uniform(.55, 1.0), z_)))
            by.setdefault(piece(j), []).append(it[side][-1])
        for sd in "ab":
            lips[sd] += it[sd]
        for m, q_ in by.items():
            _pieces(S, q_, "%s_%d" % (node, m), .34, side="sh_pale")
    for sd in "ab":
        S.node("lip_" + sd, HIDE, parent="half_" + sd)
        _pieces(S, lips[sd], "lip_" + sd, .34, side="sh_pale")


# ---------------------------------------------------------------- the sea and what floats on it
def brash(S):
    for k, (name, at) in enumerate(BRASH.items()):
        S.node(name, at)
        r = np.random.default_rng(300 + k)
        out, sz = np.zeros((0, 3)), np.sort(np.clip(.15 * (1 + r.pareto(1.35, 760)), .13, 2.5))[::-1]
        for q in sz:                                              # big pieces first, none on top of another, thick and thin places
            for _ in range(30):
                x, z = r.uniform(-9.6, 9.6), r.uniform(-16.5, 16.5)
                d = math.hypot(x / 9.6, z / 16.5) + 1.0 * (float(_vn(np.array([x + 50 * k]), np.array([z]), 7.0, 41)[0]) - .5)
                if d > r.uniform(.45, 1.05):
                    continue
                if not len(out) or (np.hypot(out[:, 0] - x, out[:, 1] - z) > (out[:, 2] + q) * .84).all():
                    out = np.vstack([out, [x, z, q]])
                    break
        big, sml = [], []
        for x, z, q in out:
            e = 3 if q > .8 else 9
            (big if q > .7 else sml).append(((x, .02 - q * .03, z), (r.normal(0, e), r.uniform(0, 360), r.normal(0, e)), (q, q * min(1.0, .5 + .22 / q), q)))
        _pieces(S, big, name, .30, "sh_wcap", "sh_wblue")
        _pieces(S, sml, name, .46, "sh_wcap", "sh_wblue")
        hal = [_halo(_chunk(j % 9, .30)[2], .5 / q ** .6, .20 + .0006 * j).move((x, 0, z), (0, big[j][1][1], 0), (q, 1, q)) for j, (x, z, q) in enumerate(out[out[:, 2] > .7])]
        S.add(_join(hal), "sh_halo", node=name, shadow=False)
        a, b = 10.0, 17.5
        S.add(Mesh([(-a, .16, b), (a, .16, b), (a, .16, -b), (-a, .16, -b)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), "sh_slush", node=name, shadow=False)


def _outline(r, R, n=9, long_=1.3, lmin=2.0):
    a = np.sort(r.uniform(0, 6.283, n)) if n < 6 else (np.arange(n) + r.uniform(-.3, .3, n)) / n * 6.283
    p = np.stack([np.cos(a) * R * long_ * r.uniform(.78, 1.12, n), np.sin(a) * R / long_ * r.uniform(.78, 1.12, n)], 1)
    q = r.uniform(0, 3.14)
    p = p @ np.array([[math.cos(q), -math.sin(q)], [math.sin(q), math.cos(q)]])
    return _ragged(np.vstack([p, p[:1]]), int(r.integers(1, 9999)), lmin)[:-1]


def _slab(p, y):
    """a flat top on an outline (star-shaped): rings towards the middle, so the light can roll over the edge. y = height, or one height per point"""
    c = p.mean(0)
    V = np.array([np.stack([q[:, 0], np.full(len(q), y - d), q[:, 1]], 1) for q, d in ((c + (np.vstack([p, p[:1]]) - c) * k, d) for k, d in ((1, .35), (.94, .05), (.60, -.05), (.001, -.08)))])
    m = sheet(V)
    return m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _cap(p, H, cell):
    """the snow on a berg of any outline: a net of points inside it, height H(x, z), soft at the edge"""
    x0, z0 = p.min(0)
    x1, z1 = p.max(0)
    x, z = np.meshgrid(np.arange(x0, x1, cell), np.arange(z0, z1, cell))
    r = np.random.default_rng(3)
    q = np.stack([x.ravel(), z.ravel()], 1) + r.uniform(-.2, .2, (x.size, 2)) * cell
    d, _i = cKDTree(p).query(q)
    q = q[_inside(p, q) & (d > cell * .45)]
    d, _i = cKDTree(p).query(q)
    A = np.vstack([p, q])
    y = np.r_[H(p[:, 0], p[:, 1]) - .5, H(q[:, 0], q[:, 1]) - .5 * (1 - _ss(d / (cell * 1.6)))]
    tri = Delaunay(A).simplices.astype(np.int64)
    tri = tri[_inside(p, A[tri].mean(1))]
    a, b, c = (A[tri[:, k]] for k in range(3))
    up = (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
    tri[up < 0] = tri[up < 0][:, ::-1]
    return Mesh(np.stack([A[:, 0], y, A[:, 1]], 1), tri)


def sea(S):
    g = np.linspace(-610, 610, 17)
    X, Z = np.meshgrid(g, g)
    m = sheet(np.stack([X, X * 0 + SEA_Y, Z], 2), flip=True)
    m.uv = np.stack([m.v[:, 0], -m.v[:, 2]], 1)
    S.add(m, "sh_sea", shadow=False)
    q, y = 230.0, SEA_Y + .05
    S.add(Mesh([(-q, y, q), (q, y, q), (q, y, -q), (-q, y, -q)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), "sh_streaks", shadow=False)
    # floes: pans with snow on them, in loose fields; never in the way of the drifting half
    r = np.random.default_rng(55)
    S.node("floes", (0, 0, 0))
    A, B, C_, spots, tries = [], [], [], [], 0
    south = [(-34, 97, 5.2), (-24, 105, 2.2), (-47, 108, 1.6), (18, 92, 3.0), (31, 101, 7.0), (46, 95, 2.0), (12, 112, 1.5), (-8, 124, 4.0), (62, 112, 3.4), (-70, 96, 3.0), (-82, 112, 6.5), (40, 122, 1.8), (-58, 128, 2.4), (6, 138, 6.0), (24, 134, 2.0), (-30, 141, 3.0), (84, 92, 4.6)]
    while len(spots) < 200 and tries < 9000:
        tries += 1
        R, a = 60 + 330 * r.uniform(0, 1) ** 1.5, r.uniform(0, 6.283)
        x, z, q = south.pop(0) if south else (math.cos(a) * R, math.sin(a) * R, min(11, 1.1 * (1 + r.pareto(1.25))))
        if -104 - q < x < 78 + q and -86 - q < z < 76 + q or tries > 17 and float(_vn(np.array([x]), np.array([z]), 52, 57)[0]) < .46:
            continue
        if any(math.hypot(x - u, z - v) < (q + w) * 1.05 for u, v, w in spots):
            continue
        spots.append((x, z, q))
        p = _outline(r, q, 7, r.uniform(1.0, 1.35), max(.7, q * .3)) + [x, z]
        th = r.uniform(.35, .8)
        A.append(_slab(p, SEA_Y + th))
        c = np.vstack([p, p[:1]])
        sd = sheet(np.array([np.stack([c[:, 0], np.full(len(c), y_), c[:, 1]], 1) for y_ in (SEA_Y + th - .33, SEA_Y - .3)]))
        B.append(sd.outward((x, SEA_Y, z)).flat())
        C_.append(_halo(p, .9 + q * .16, SEA_Y + .16))
    S.add(_join(A), "sh_far", node="floes", shadow=False)
    S.add(_join(B), "sh_blue", node="floes", shadow=False)
    S.add(_join(C_), "sh_halo", node="floes", shadow=False)
    it = []
    for x, z, q in spots[:150]:
        for _ in range(int(r.integers(3, 9))):
            a, d, w = r.uniform(0, 6.283), q * r.uniform(1.15, 2.1) + .5, r.uniform(.15, .6)
            it.append(((x + math.cos(a) * d, SEA_Y + .02, z + math.sin(a) * d), (r.normal(0, 8), r.uniform(0, 360), r.normal(0, 8)), (w, w, w)))
    _pieces(S, it, "floes", shadow=False)


BERGS = [(-150, -205, 34, 15), (-262, -120, 46, 19), (-60, -330, 52, 17), (-330, -330, 60, 24), (-215, -420, 44, 20), (95, -262, 26, 13), (-420, -40, 58, 22), (-190, 60, 17, 9), (250, -330, 60, 21), (-150, 215, 30, 14), (210, 120, 32, 15),
         (330, -60, 48, 19), (60, 260, 36, 16), (-330, 190, 44, 18)]


def far(S):
    """tabular bergs, the long front of the shelf in the north, haze on the horizon"""
    S.node("bergs", (0, 0, 0))
    for k, (x, z, R, h) in enumerate(BERGS):
        r = np.random.default_rng(700 + k)
        p = _outline(r, R, int(r.integers(6, 12)), r.uniform(1.1, 1.7), 2.6) + [x, z]
        air = math.hypot(x, z) > 230
        lx, lz = math.cos(k * 2.1) * .20 / R, math.sin(k * 2.1) * .20 / R                # it leans a little

        def H(a, b):
            f1, f2 = _vn(a, b, R * .55, 70 + k), _vn(a, b, R * .17, 90 + k)
            return SEA_Y + h * (1 + (a - x) * lx + (b - z) * lz + .30 * (f1 - .5) + .10 * (f2 - .5))
        c = np.vstack([p, p[:1]])
        n = _normals(p, True)
        if np.sum(n * (p - p.mean(0))) < 0:
            n = -n
        top = H(c[:, 0], c[:, 1]) - .5
        _wall(S, c, np.vstack([n, n[:1]]), "sh_coast2" if air else "sh_coast", "bergs", 200 + k, COAST_PROF, 1.5, top, False)
        S.add(_cap(p, H, R / 9), "sh_far2" if air else "sh_far", node="bergs", shadow=False)
        S.add(_halo(p, 11.0, SEA_Y + .2), "sh_halo", node="bergs", shadow=False)
    # the shelf they came from: a long white cliff in the north and north-east
    line = _ragged([(-120, -560), (-30, -500), (60, -515), (150, -455), (240, -470), (330, -400), (400, -330), (470, -250), (480, -140), (560, -60)], 91, 6.0)
    n = _normals(line)
    n = n if np.sum(n * -line) > 0 else -n
    s = np.arange(len(line))
    top = SEA_Y + 20 + 4 * np.sin(s * .09) + 2 * np.sin(s * .31)
    _wall(S, line, n, "sh_coast2", None, 260, COAST_PROF, 2.6, top, False)
    back = [np.stack([line[:, 0] + .59 * d, top * (1 - d / 200) + (SEA_Y + 20) * d / 200 + e, line[:, 1] - .81 * d], 1) for d, e in ((0, 0), (3, .5), (40, 1.5), (110, 4), (190, 6))]
    m = sheet(np.array(back))
    S.add(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_far2", shadow=False)
    a = np.linspace(0, 2 * np.pi, 73)
    V = np.array([np.stack([np.cos(a) * 578, np.full(73, y), np.sin(a) * 578], 1) for y in (SEA_Y - 1, 75)])
    m = sheet(V)
    m.uv = np.stack([np.tile(a / 6.283, 2), np.repeat([0, 1], 73)], 1)
    if np.sum(m.n[:, [0, 2]] * m.v[:, [0, 2]]) > 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    S.add(m, "sh_haze", shadow=False)


# ---------------------------------------------------------------- the place
def moved(p, pos=OPEN["pos"], rot=OPEN["rot"]):
    """where a point of half_b lies when the half has drifted (turn about y only)"""
    a = math.radians(rot[1])
    return p[0] * math.cos(a) + p[2] * math.sin(a) + pos[0], p[1] + pos[1], -p[0] * math.sin(a) + p[2] * math.cos(a) + pos[2]


def keys(state="closed", pos=OPEN["pos"], rot=OPEN["rot"], at=-5):
    """ready "nodes" for a shot. closed: nothing to do; crack1, crack2, crack3: the crack grown so far, with its side cracks;
    apart: half_b away (pos, rot), torn lips and side cracks shown, the seam and the painted crack gone"""
    show = lambda *k: {n: [dict(at=at, pos=[0, 0, 0])] for n in k}
    sides = lambda n: [f"side{k + 1}_{c}" for k in range(n) for c in "ab"]
    if state.startswith("crack"):
        n = int(state[5:])
        return show(*[f"crack{k + 1}" for k in range(n)], *sides(n))
    if state == "apart":
        return {"half_b": [dict(at=at, pos=list(pos), rot=list(rot))], "seam": [dict(at=at, pos=list(HIDE))], **show("lip_a", "lip_b", *sides(3))}
    return {}


def grow(runs=((.17, .34), (.66, .36), (1.17, .62)), at=-5):
    """ready "nodes" and times for a shot in which the crack runs up from the south in three rushes: runs = for crack1,
    crack2, crack3 (second it begins, seconds it takes). Returns (nodes, when): when = {"tip1_0": second, ...} says when
    each piece appears, to time chips of ice and sounds at the points of tips()"""
    nodes, when = {}, {}
    for i, (t0, dur) in enumerate(runs[:3]):
        for n in (f"crack{i + 1}", f"side{i + 1}_a", f"side{i + 1}_b"):
            nodes[n] = [dict(at=at, pos=[0, 0, 0])]
            for m in range(CHUNKS):
                nodes[f"{n}_{m}"] = [dict(at=at, pos=list(HIDE)), dict(at=round(t0 + dur * m / CHUNKS, 3), pos=[0, 0, 0])]
        for m in range(CHUNKS):
            when[f"tip{i + 1}_{m}"] = round(t0 + dur * m / CHUNKS, 3)
    return nodes, when


def drift(metres, at=0.0, dur=None, ease="smooth"):
    """one key of half_b for a gap `metres` wide, on the way to OPEN (26 m): half_b's "nodes" entry is a list of these"""
    k = dict(at=at, pos=[round(-metres, 2), 0, round(metres * OPEN["pos"][2] / -OPEN["pos"][0], 2)], rot=[0, round(metres * OPEN["rot"][1] / -OPEN["pos"][0], 2), 0])
    if dur:
        k.update(dur=dur, ease=ease)
    return k


def shelf_break(S):
    """the place `icebreak`; what it has and its settings are listed at the top of this file"""
    o = getattr(S, "opt", None) or {}
    S.room = [-420, 420, -60, 420, -420, 420]                      # the floor lies deep on purpose: the look point of a wide view may lie under the sea
    S.land = "icebreak.height"
    for k in LOOKS:
        looks.dome(S, k, 600.0)
    mats(S)
    halves(S)
    humps(S, o.get("poles", True) not in (False, None, 0, "no"))
    cracks(S)
    brash(S)
    sea(S)
    far(S)
    for k, q in tips().items():
        S.spot(k, q)
    S.spot("hump_b_open", moved(S.spots["hump_b"]["at"]))
    if "pole_b" in S.spots:
        S.spot("pole_b_open", moved(S.spots["pole_b"]["at"]))
    S.spot("gap", (OPEN["pos"][0] / 2, SEA_Y, -4))
    state = str(o.get("state", "closed"))
    if state not in ("closed", "cracked", "apart"):
        raise SystemExit(f"icebreak: \"state\" is closed, cracked or apart, not {state}")
    for n, k in keys({"closed": "closed", "cracked": "crack3", "apart": "apart"}[state]).items():      # how the place stands when a shot keys nothing
        S.nodes[n]["at"] = [float(q) for q in k[0]["pos"]]
        if "rot" in k[0]:
            S.nodes[n]["rot"] = [float(q) for q in k[0]["rot"]]
    for k, c in (o.get("colors") or {}).items():                  # {"material": "#hex"}
        if k not in S.mats:
            raise SystemExit(f"icebreak: no material called {k}; those that can be recoloured: " + ", ".join(sorted(q for q in S.mats if q.startswith("sh_"))))
        S.mats[k]["color"] = c


PLACES = {"icebreak": shelf_break}
