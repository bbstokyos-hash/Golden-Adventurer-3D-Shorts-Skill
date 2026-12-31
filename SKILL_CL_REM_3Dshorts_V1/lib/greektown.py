"""An ancient Greek town on the inner side of the city wall (citywall.py). Original, made by code. Own materials start with "gt_".

  inside(S)      everything on the city side of the wall (x < 1.2). It never calls O._base: the place that uses it does.

AXES: the wall's inner face is x = 1.2 and runs along z from -70 to 70. The street lies beside it, x -3.0 .. 1.2 paved with limestone
slabs (tops at y = .035), a gutter x -3.3 .. -3.0, a raised footpath x -3.85 .. -3.3 (top .16), then the houses (fronts look towards +x).
People stand at y = 0. Nothing higher than 6 cm stands in x -1.5 .. 1.2, z -2.5 .. 4 (the actors) nor in x -3.3 .. -1.0, z 0.5 .. 4.2 (the cart).
x > -1.0 is also kept free at z -25.5 .. -19.6 and 22.5 .. 29.5 (the wall towers may stand out there).

ALONG THE WALL (x -2.0 .. 1.2), from +z to -z
  z 12.6 .. 10.4   rack with five shipping amphorae            z 10 .. 8.9    sacks and baskets
  z 8.4 .. 7.0     two big store jars (pithoi)                 z 6.4 .. 4.7   stone water trough with a bronze spout
  z 4 .. -2.5      free (the hole is at z = 0)
  z -2.9 .. -6.6   timber scaffold of lashed poles, three plank floors (2.1, 4.05, 6.0 m), a hanging bucket, mortar tub, jars; the ladder leans on it at z = -5.7
  z -6.9 .. -8.4   spare wall blocks on skids, one on a mason's sledge with rope, sledge hammer, chisels, mallet, square; a plumb line hangs at z = -6.85
  z -8.6 .. -19.5  stone stairs to the wall walk (40 risers, top y = 9.0 at z = -19.1, landing to -19.5), 1.3 m wide (x -0.1 .. 1.2), a store door in its flank
  z -10.4 .. -13.2 market stall with a striped awning against the stair flank (x -2.0 .. -0.3), jars, sacks and baskets round it up to z = -17

THE TOWN (x < -3.85), house fronts on the street from +z to -z
  z 69.5 .. 29     five houses, lighter the further off        z 29 .. 21.6   ochre house with a balcony          lane z 21.6 .. 20.2 (washing)
  z 20.2 .. 13.5   white house, flat roof with a pergola       z 13.5 .. 8.2  rose house, two floors, balcony over the door
  z 8.2 .. 4.4     yard wall with a tiled gate; behind it a court with an old olive, a vine pergola, washing, and an ochre back wing
  z 4.4 .. -2.8    low white tavern: shop hatch with counter, jugs and a striped awning at z -0.3 .. -2.4, a bench by the door
  lane z -2.8 .. -4.3 (washing across it)
  z -4.3 .. -10.9  tall ochre house, gable to the street, open gallery upstairs, drying poles, a vine on its lane side
  z -10.9 .. -18.3 small paved square (x -10 .. -3.85): olive in a stone ring, two benches, the fountain house at its back (x -13.5 .. -10.3)
  z -19 .. -41.2   the stoa: ten fluted Doric columns on two steps (columns at x = -4.9), frieze with blue blocks, shop doors, tiled roof
  lane z -41.2 .. -43, then three more houses to z = -64, cypresses, and the temple rock
Behind the street row stand a second row (fronts about x = -12) and a third (x = -20) with yard walls, cypresses and olives: 31 houses in all,
of four kinds (tiled gable along the street, gable to the street, lean-to roof, flat earth roof with parapet).
THE ROCK: hill_h(x, z) gives its height; it rises from z = -72 to a flat top y = 19 (x -26 .. 0, z -122 .. -88) with a terrace wall at z = -84
and a temple of 6 x 11 columns at (-9.6, 19, -102.5), turned 24 degrees. Its east foot crosses the line of the wall (x up to 7) behind z = -75.
The far hills, sky, plain ground (y = -.02) and look come from citywall.base, not from here.

MOVING PARTS  gt_pig0 .. gt_pig7: pigeons (each a node at its feet; move or turn them);  gt_ladder: the ladder (node at its foot, leaning 15 degrees)
Cloth on the lines and poles moves by itself (materials with wind).
STANDING POINTS  gt_street (-1.8, 0, 6), gt_stairs_foot (-0.9, 0, -8.0), gt_stairs_top (0.55, 9.0, -19.3), gt_square (-7, 0.05, -14.5),
                 gt_stoa (-7.0, 0.34, -30.1: on the floor under the colonnade), gt_stall (-2.6, 0, -11.8), gt_scaffold1 (0.6, 2.11, -4.6: first plank floor)
OTHER PUBLIC HELPERS  pot, basket, sack, cypress, olive, vine, washing, pigeon, column, House (see each docstring); mats(S) registers the materials.
Small things further than 14.5 m from the opening cameras are built lighter and without outlines (see _near).
"""
import math

import numpy as np

import props as P
import land as L
import tex as T
from kit import Mesh, box, cyl, lathe, sphere, sheet, extrude, tube, sag, many, trs

XI = 1.2                                                          # the wall's inner face
PAVE_Y = .035                                                     # top of the paving slabs
NK = dict(keep_ink=True, edge=0)                                  # the lit style throws outlines away unless this is given
STAIR_Z0, STAIR_RUN, STAIR_RISE, STAIR_N = -8.6, .27, .225, 40    # the wall stairs: foot, depth and height of a step, risers
STAIR_X0 = -.1


def _rng(seed):
    return np.random.default_rng(abs(int(seed)))


def _clear(x, z, pad=0.0):
    """True where nothing may stand: the actors' strip, the cart's place and the two tower feet"""
    if -1.5 - pad < x and -2.5 - pad < z < 4 + pad:
        return True
    if -3.9 - pad < x < -1.0 + pad and .5 - pad < z < 4.2 + pad:
        return True
    if x > -1.0 - pad and (-25.5 - pad < z < -19.6 + pad or 22.5 - pad < z < 29.5 + pad):
        return True
    return False


# ---------------------------------------------------------------- small mesh tools
class QB:
    """collects flat four-cornered faces (corners counter-clockwise as seen from outside), uv in metres"""

    def __init__(s):
        s.V, s.U = [], []

    def quad(s, a, b, c, d, uv=None):
        s.V.append([a, b, c, d])
        if uv is None:
            a_, b_, d_ = (np.asarray(q, float) for q in (a, b, d))
            w, h = float(np.linalg.norm(b_ - a_)), float(np.linalg.norm(d_ - a_))
            uv = [(0, 0), (w, 0), (w, h), (0, h)]
        s.U.append(uv)
        return s

    def tri(s, a, b, c, uv=None):
        return s.quad(a, b, c, c, uv and [*uv, uv[-1]])

    def mesh(s):
        V = np.asarray(s.V, float).reshape(-1, 4, 3)
        n = np.cross(V[:, 1] - V[:, 0], V[:, 3] - V[:, 0])
        n2 = np.cross(V[:, 2] - V[:, 1], V[:, 3] - V[:, 1])
        n = np.where(np.linalg.norm(n, axis=1, keepdims=True) > 1e-9, n, n2)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        i = np.arange(len(V))[:, None] * 4
        I = np.vstack([i + [0, 1, 2], i + [0, 2, 3]])
        ok = np.linalg.norm(np.cross(V.reshape(-1, 3)[I[:, 1]] - V.reshape(-1, 3)[I[:, 0]], V.reshape(-1, 3)[I[:, 2]] - V.reshape(-1, 3)[I[:, 0]]), axis=1) > 1e-10
        return Mesh(V.reshape(-1, 3), I[ok], np.repeat(n, 4, 0), np.asarray(s.U, float).reshape(-1, 2))


def _jit(m, r, k=.01, y=1.0, uvoff=True):
    """a box or lathe with its corners knocked about a little: no two stones are alike"""
    key = np.round(m.v, 3)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    o = r.normal(0, k, (inv.max() + 1, 3))[inv.ravel()] * [1, y, 1]
    q = Mesh(m.v + o, m.i)
    q.uv = m.uv + (r.uniform(0, 1, 2) if uvoff else 0)
    return q


def _ring(R, r, seg=10, sides=5):
    a = np.linspace(0, 2 * np.pi, sides + 1)
    return lathe(np.stack([R + r * np.cos(a), r * np.sin(a)], 1), seg)


def _disc(R, y=0.0, seg=12):
    """a flat round face that looks up"""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = np.vstack([[[0, y, 0]], np.stack([np.cos(a) * R, np.full(seg, y), -np.sin(a) * R], 1)])
    return Mesh(V, [[0, 1 + k, 1 + (k + 1) % seg] for k in range(seg)])


def _lump(seed, seg=6, rings=4, rough=.16, squash=.7):
    r = _rng(seed)
    m = sphere(1, seg, rings, squash)
    return _jit(m, r, rough, 1.0).flat()


class Fr:
    """a frame of its own: parts are given in the object's metres, front towards +z, and land in the world at `at`, turned by `yaw`"""

    def __init__(s, S, at, yaw=0.0, ink=True, node=None):
        s.S, s.at, s.yaw, s.ink, s.node = S, tuple(float(q) for q in at), float(yaw), ink, node
        s.M = trs(s.at, (0, s.yaw, 0))

    def add(s, m, mat, p=(0, 0, 0), r=(0, 0, 0), ink=0.0, scale=1.0, shadow=True):
        ink = ink if s.ink else 0.0
        s.S.add(m.move(p, r, scale), mat, s.at, (0, s.yaw, 0), ink=ink, node=s.node, shadow=shadow, **(NK if ink else {}))

    def pt(s, p):
        return (s.M @ [*p, 1.0])[:3]

    def pts(s, p):
        p = np.asarray(p, float).reshape(-1, 3)
        return p @ s.M[:3, :3].T + s.M[:3, 3]

    def scatter(s, mesh, mat, at, rot=None, scale=1.0, color=None, shadow=True):
        at = np.asarray(at, float).reshape(-1, 3)
        if not len(at):
            return
        rot = np.zeros((len(at), 3)) if rot is None else np.broadcast_to(np.asarray(rot, float), (len(at), 3)).copy()
        rot[:, 1] += s.yaw
        s.S.scatter(mesh, mat, s.pts(at), rot, scale, color, node=s.node, shadow=shadow)

    def sub(s, p=(0, 0, 0), yaw=0.0):
        return Fr(s.S, s.pt(p), s.yaw + yaw, s.ink, s.node)


# ---------------------------------------------------------------- painters
def _t_plaster(base="#d9c9a8", n=1024, seed=1, stain="#8a7355"):
    """lime plaster: trowel marks, rain streaks under the eaves, damp at the foot, hair cracks"""
    x = T.blotch(base, "#%02x%02x%02x" % tuple(T.hx(base, .86)), "#%02x%02x%02x" % tuple(T.hx(base, 1.07)), n, 5, seed).astype(np.float32)
    st = np.clip(T.strokes(n, 260, 420, 16, np.pi / 2, .05, seed + 3), 0, 1) * T.noise(n, 9, seed + 4, 3)
    x = x + (T.rgb(stain) - x) * (st * .34)[..., None]
    x = x * (1 + .05 * T.strokes(n, 1500, 60, 7, .2, 1.2, seed + 5))[..., None]
    return T.cracks(T.done(x), n, 9, T.hx(base, .62), seed + 9, 26, 1)


def _t_ashlar(base="#c6b188", n=1024, rows=4, seed=1):
    """dressed limestone in courses: every block its own tone, a drafted edge, chisel strokes, chips"""
    r = _rng(seed)
    h = n // rows
    x = np.zeros((n, n, 3), np.float32)
    f = T.noise(n, 7, seed, 4) * .5 + T.noise(n, 60, seed + 1, 3) * .25 + .12 + T.strokes(n, 3200, 46, 5, .9, .25, seed + 2) * .13
    body = T.paint(base, "#%02x%02x%02x" % tuple(T.hx(base, .78)), "#%02x%02x%02x" % tuple(T.hx(base, 1.14)), np.clip(f, 0, 1))
    line = T.rgb("#%02x%02x%02x" % tuple(T.hx(base, .50)))
    x[:] = line
    for k in range(rows):
        cols = int(r.integers(2, 4))
        off = r.uniform(0, n)
        ws = r.uniform(.8, 1.2, cols)
        ws = np.r_[0, np.cumsum(ws / ws.sum())] * n
        for c in range(cols):
            x0, x1 = int(ws[c] + off) + 4, int(ws[c + 1] + off) - 4
            y0, y1 = k * h + 4, (k + 1) * h - 4
            tone = r.uniform(.84, 1.13) * np.array([1 + r.uniform(-.04, .05), 1, 1 - r.uniform(-.04, .07)])
            xs = np.arange(x0, x1) % n
            blk = body[y0:y1][:, xs] * tone
            hh, ww = blk.shape[:2]
            yy, xx = np.mgrid[0:hh, 0:ww]
            d = np.minimum(np.minimum(yy, hh - 1 - yy), np.minimum(xx, ww - 1 - xx)).astype(np.float32)
            blk = blk * (1 + .10 * np.clip(1 - d / 10, 0, 1) - .13 * np.clip(1 - np.abs(d - 16) / 3, 0, 1))[..., None]
            x[y0:y1][:, xs] = blk
    x = T.done(x)
    import cv2
    for _ in range(260):
        c, w = r.integers(0, n, 2), r.uniform(2, 5)
        cv2.circle(x, (int(c[0] + 2), int(c[1] + 2)), int(w), T.hx(base, 1.14), -1, cv2.LINE_AA)
        cv2.circle(x, (int(c[0]), int(c[1])), int(w), T.hx(base, .62), -1, cv2.LINE_AA)
    return T.cracks(x, n, 6, T.hx(base, .5), seed + 9, 30, 2)


def _t_pan(base="#b55f3c", n=512, seed=1):
    """the flat pan tiles between the round cover tiles: 3 columns and 2 rows a tile, each pan its own red, a step where they overlap, lichen"""
    r = _rng(seed)
    x = np.zeros((n, n, 3), np.float32)
    cw, rh = n / 3, n / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    for c in range(3):
        for k in range(2):
            q = ((xx // cw) == c) & ((yy // rh) == k)
            tone = r.uniform(.80, 1.16) * np.array([1 + r.uniform(-.05, .06), 1, 1 - r.uniform(-.05, .08)])
            x[q] = T.rgb(base) * tone
    u, v = (xx % cw) / cw, (yy % rh) / rh
    x *= (.84 + .30 * np.sin(u * np.pi) ** .7)[..., None]                       # a shallow trough
    x *= (1 - .42 * np.clip(1 - v / .07, 0, 1) + .12 * np.clip(1 - np.abs(v - .12) / .05, 0, 1))[..., None]   # the shadow under the tile above
    x *= (1 + .16 * (T.noise(n, 8, seed, 4) - .5) + .06 * T.strokes(n, 500, 60, 4, np.pi / 2, .2, seed + 4))[..., None]
    li = np.clip((T.noise(n, 11, seed + 6, 4) - .68) * 5, 0, 1)[..., None]
    x = x + (T.rgb("#b9ad6a") - x) * li * .7
    return T.done(x)


def _t_wicker(base="#b98d4e", n=512, seed=1):
    """basket work: flat rods woven over and under upright stakes"""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c, rw = n / 16, n / 12
    over = ((xx // c + yy // rw) % 2)
    a = np.abs(np.sin(((xx % c) + .5) / c * np.pi))
    b = np.abs(np.sin(((yy % rw) + .5) / rw * np.pi)) ** .6
    t = np.where(over > 0, .62 + .46 * a, .50 + .30 * a) * (.70 + .34 * b)
    x = T.rgb(base) * (t * (.86 + .28 * T.noise(n, 6, seed, 4)))[..., None]
    return T.done(x)


def _t_clay(base="#b8683f", n=512, seed=1, band="#3a2a26", bands=0):
    """fired clay turned on a wheel: fine rings, darker fire marks, sometimes painted bands"""
    yy = np.mgrid[0:n, 0:n][0].astype(np.float32)
    f = T.noise(n, 5, seed, 4) * .55 + .22 + .10 * np.sin(yy / n * np.pi * 2 * 46) + .12 * T.strokes(n, 500, 200, 4, 0, .04, seed + 1)
    x = T.paint(base, "#%02x%02x%02x" % tuple(T.hx(base, .70)), "#%02x%02x%02x" % tuple(T.hx(base, 1.20)), np.clip(f, 0, 1))
    for k in range(bands):
        y0 = (.30 + .19 * k) * n
        m = np.clip(1 - np.abs(yy - y0) / (n * (.045 if k == 1 else .014)), 0, 1) > .0
        x[m] = T.rgb(band) * (.9 + .2 * T.noise(n, 30, seed + 5, 2)[m])[..., None]
    return T.done(x)


def _t_cloth(a="#c98a2e", b="#e9dcc0", n=512, k=7, seed=1):
    """home-woven striped cloth, faded, with threads showing"""
    u = np.arange(n)
    s = ((u * k / n).astype(int) % 2)[None, :] * np.ones((n, 1), int)
    x = np.where(s[..., None] > 0, T.rgb(a), T.rgb(b)).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    th = .93 + .07 * np.sin(yy * 1.9) * np.sin(xx * 1.9)
    return T.done(x * (th * (.84 + .22 * T.noise(n, 5, seed, 4)) + .05 * T.strokes(n, 200, 80, 8, np.pi / 2, .2, seed + 3))[..., None])


def _t_rock(base="#b9a888", dark="#7d6c58", light="#dccdb0", n=1024, seed=7):
    """bare limestone crag: broken beds, dark clefts, dry stains"""
    f = np.clip(T.noise(n, 5, seed, 5) * .55 + .16 + .14 * T.strokes(n, 2600, 120, 9, .25, .5, seed + 2) + .18 * T.noise(n, 40, seed + 3, 3), 0, 1)
    x = T.paint(base, dark, light, f)
    x = x * (1 - .30 * np.clip(T.noise(n, 12, seed + 5, 3) * T.strokes(n, 700, 300, 14, np.pi / 2 - .3, .2, seed + 6), 0, 1))[..., None]
    return T.cracks(T.done(x), n, 30, T.hx(dark, .55), seed + 9, 44, 3)


def _t_bark(base="#6b5844", dark="#3a2e24", light="#917c64", n=512, seed=3):
    """old bark: long ragged fibres"""
    f = np.clip(T.noise(n, 6, seed, 4) * .5 + .25 + .32 * T.strokes(n, 1400, 90, 5, np.pi / 2, .18, seed + 1), 0, 1)
    return T.done(T.paint(base, dark, light, f))


def _t_scrub(n=1024, seed=5):
    """a dry hillside seen from far: pale earth, grey thyme, dark bushes"""
    f = np.clip(T.noise(n, 6, seed, 5) * .7 + .15 + .16 * T.noise(n, 50, seed + 1, 3), 0, 1)
    x = T.paint("#b3a070", "#7f8250", "#d6c698", f)
    b = np.clip((T.noise(n, 34, seed + 4, 3) - .62) * 6, 0, 1)[..., None]
    x = x + (T.rgb("#4f6b3c") - x) * b * .85
    return T.done(x)


def mats(S):
    """all materials of the town; safe to call more than once"""
    if "gt_lime" in S.mats:
        return
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    # stone and ground
    S.mat("gt_lime", "#ffffff", g("gt_lime", T.blotch, "#b89c6e", "#8f7552", "#cdb48a", 1024, 7, 11, 90, "#7c6648"), 1.5, .85, bump=.55)
    S.mat("gt_joint", "#ffffff", g("gt_joint", T.blotch, "#6a5a45", "#4a3d30", "#8a7658", 1024, 9, 12, 260, "#a5946f"), 1.4, .95, bump=.6)
    S.mat("gt_earth", "#ffffff", g("gt_earth", T.blotch, "#b0966c", "#8c7350", "#cdb488", 1024, 6, 13, 200, "#d9c8a0"), 4.0, .95, bump=.5)
    S.mat("gt_ashlar", "#ffffff", g("gt_ashlar", _t_ashlar, "#cba566", 1024, 4, 21), 2.4, .9, bump=.7)
    S.mat("gt_block", "#ffffff", g("gt_block", T.blotch, "#cdab72", "#a6844e", "#e0c68e", 1024, 9, 14, 70, "#8a6f46"), 1.3, .9, bump=.6)
    S.mat("gt_marble", "#ffffff", g("gt_marble", T.blotch, "#d9ccb0", "#bcae90", "#eae0c8", 1024, 6, 15, 30, "#a89a7c"), 2.2, .7, bump=.3)
    S.mat("gt_rock", "#ffffff", g("gt_rock", _t_rock), 9.0, .95, bump=.8)
    S.mat("gt_scrub", "#ffffff", g("gt_scrub", _t_scrub), 22.0, .95)
    S.mat("gt_gutter", "#7d745f", rough=.45)
    S.mat("gt_wet", "#4d4f44", rough=.5)
    S.mat("gt_dust", "#ffffff", g("gt_dust3", T.blotch, "#c0a473", "#b39768", "#c9ae7e", 256, 4, 17, 0), .5, 1.0)
    S.mat("gt_straw", "#c9a94e", rough=1)
    S.mat("gt_water", "#ffffff", g("gt_water", T.water, "#1f5f78", "#3a94a8", "#dff6f2", 1024, 31), 1.6, .12, bump=.4, flow=(.010, .006))
    S.mat("gt_mortar", "#d8d0bc", rough=.95)
    S.mat("gt_dark", "#2a211c", rough=1.0)
    # plaster in the town's colours (all stay darker than a face in the sun) and their painted base bands
    for k, c in (("w", "#d5c5a4"), ("o", "#c99b58"), ("r", "#c48a6c"), ("s", "#cdb287"), ("y", "#d4b672")):
        S.mat("gt_pl_" + k, "#ffffff", g("gt_pl_" + k, _t_plaster, c, 1024, 30 + ord(k)), 4.2, .95, bump=.25)
    S.mat("gt_dado_r", "#ffffff", g("gt_dado_r", _t_plaster, "#8f4332", 1024, 51, "#4a2a20"), 3.0, .95, bump=.25)
    S.mat("gt_dado_b", "#ffffff", g("gt_dado_b", _t_plaster, "#4f7d8f", 1024, 52, "#2f4650"), 3.0, .95, bump=.25)
    S.mat("gt_rubble", "#ffffff", g("gt_rubble", T.stones, ("#a8946e", "#8f7a5a", "#bda67c", "#77684f"), 1024, 14, 53, "#4a3d30"), 1.6, .95, bump=.8)
    # roofs
    S.mat("gt_pan", "#ffffff", g("gt_pan", _t_pan, "#ad5a39", 512, 3), 1.26, .85, bump=.5)
    S.mat("gt_pan_b", "#f2e6c9", g("gt_pan", _t_pan, "#ad5a39", 512, 3), 1.26, .85, bump=.5)
    S.mat("gt_pan_c", "#cfc0b4", g("gt_pan", _t_pan, "#ad5a39", 512, 3), 1.26, .85, bump=.5)
    S.mat("gt_tile", "#b65d3b", rough=.8)
    S.mat("gt_tile_far", "#ffffff", g("gt_tile_far", T.shingles, "#a9553a", 1024, 9, 61), 3.2, .85, bump=.7)
    # wood
    S.mat("gt_wood", "#ffffff", g("gt_wood", T.planks, "#a9875c", 1024, 6, 71, "#4a3524"), 1.5, .85, bump=.5)
    S.mat("gt_wood_dk", "#ffffff", g("gt_wood_dk", T.planks, "#6f4a30", 1024, 7, 72, "#2f1f16"), 1.5, .8, bump=.5)
    S.mat("gt_wood_new", "#ffffff", g("gt_wood_new", T.planks, "#cfa66c", 1024, 5, 73, "#6a4a2c"), 1.5, .8, bump=.4)
    S.mat("gt_blue", "#ffffff", g("gt_blue", T.planks, "#2f7c96", 1024, 6, 74, "#143c4a"), 1.4, .7, bump=.5)
    S.mat("gt_ox", "#ffffff", g("gt_ox", T.planks, "#7f2d27", 1024, 6, 75, "#3a1512"), 1.4, .7, bump=.5)
    S.mat("gt_green", "#ffffff", g("gt_green", T.planks, "#4f7a5a", 1024, 6, 76, "#22382a"), 1.4, .7, bump=.5)
    S.mat("gt_pole", "#b08e62", rough=.8)
    S.mat("gt_pole_dk", "#8a6a48", rough=.85)
    S.mat("gt_bark", "#ffffff", g("gt_bark2", _t_bark), .8, .95, bump=.7)
    # rope, cloth, basket, clay, metal
    S.mat("gt_rope", "#c3a46c", rough=.95)
    S.mat("gt_wicker", "#ffffff", g("gt_wicker", _t_wicker), .42, .9, bump=.7)
    S.mat("gt_sack", "#ffffff", g("gt_sack", T.sacks, "#bfa06c", 1024, 81), .7, .95, bump=.5)
    S.mat("gt_clay", "#ffffff", g("gt_clay", _t_clay, "#b8683f", 512, 1), .9, .55, bump=.3)
    S.mat("gt_clay_d", "#ffffff", g("gt_clay_d", _t_clay, "#93502f", 512, 2), .9, .5, bump=.3)
    S.mat("gt_clay_p", "#ffffff", g("gt_clay_p", _t_clay, "#cf9a64", 512, 3), .9, .6, bump=.3)
    S.mat("gt_clay_b", "#ffffff", g("gt_clay_b", _t_clay, "#c27a48", 512, 4, "#2c2422", 3), .62, .45, bump=.2)
    S.mat("gt_glaze", "#2b2523", rough=.25)
    S.mat("gt_bronze", "#b98a3a", rough=.35, metal=.7)
    S.mat("gt_iron", "#4a4a52", rough=.45, metal=.5)
    S.mat("gt_awn_a", "#ffffff", g("gt_awn_a", _t_cloth, "#a53e2a", "#bfae88", 512, 7, 1), 1.4, .9)
    S.mat("gt_awn_b", "#ffffff", g("gt_awn_b", _t_cloth, "#2f6682", "#bfae88", 512, 7, 2), 1.4, .9)
    S.mat("gt_awn_c", "#ffffff", g("gt_awn_c", _t_cloth, "#b98428", "#bdab84", 512, 9, 3), 1.4, .9)
    for k, c in (("w", "#d8cdb2"), ("y", "#d6a032"), ("r", "#b5422e"), ("b", "#34588f"), ("g", "#6f9a6a"), ("p", "#7a4a86")):
        S.mat("gt_cl_" + k, c, rough=.9, wind=.07, root=True, leafy=True)       # drying cloth: still at the line (uv v = 0), moves at the hem
    # food on the stall
    for k, c in (("pom", "#b5332c"), ("fig", "#5a3a5e"), ("olive", "#5f6f2f"), ("grape", "#6a3f7a"), ("bread", "#c99a58"), ("cheese", "#e0d2a0"), ("onion", "#c9a26a"), ("fish", "#9fb0b8")):
        S.mat("gt_f_" + k, c, rough=.5 if k != "bread" else .9)
    # plants
    for k, c in (("cyp_d", "#17402e"), ("cyp_m", "#2a6040"), ("cyp_l", "#557f48"), ("ol_d", "#4f6246"), ("ol_m", "#7f9168"), ("ol_l", "#b4c096"),
                 ("vn_d", "#35662f"), ("vn_m", "#5a9238"), ("vn_l", "#8fba4a"), ("weed_a", "#9aa24e"), ("weed_b", "#6c8a3a"), ("weed_c", "#b9b070")):
        S.mat("gt_" + k, c, rough=.85)
    # birds
    S.mat("gt_pig", "#7f8a9c", rough=.7)
    S.mat("gt_pig_d", "#4a5466", rough=.7)
    S.mat("gt_pig_w", "#e2e0d8", rough=.7)
    S.mat("gt_pig_n", "#5f8f7a", rough=.3, metal=.4)
    S.mat("gt_beak", "#d98a4a", rough=.6)
    S.mat("gt_hill_far", "#a9bfd0", rough=1)
    S.mat("gt_hill_mid", "#9fae9a", rough=1)
    S.mat("gt_paint_b", "#2f5f8f", rough=.7)
    S.mat("gt_paint_r", "#a3382b", rough=.7)
    S.mat("gt_gold", "#d9a93a", rough=.35, metal=.6)


# ---------------------------------------------------------------- the street
def _slab(seed, th=.07, bevel=.012, chip=True):
    """one paving stone, 1 x 1 m before it is stretched, top at y = 0: worn round, corners knocked off"""
    r = _rng(seed)
    m = box(1, th, 1, bevel)
    v = m.v.copy()
    if chip:
        key = np.round(v, 3)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        o = r.normal(0, .004, (inv.max() + 1, 3))[inv.ravel()]
        top = v[:, 1] > th * .5
        v[top] += o[top] * [1.5, .5, 1.5]
        for sx in (-1, 1):
            for sz in (-1, 1):
                if r.random() < .55:
                    q = top & (v[:, 0] * sx > .40) & (v[:, 2] * sz > .40)
                    v[q, 1] -= r.uniform(.006, .022)
                    v[q, 0] -= sx * r.uniform(.0, .03)
                    v[q, 2] -= sz * r.uniform(.0, .03)
    v[:, 1] -= th
    q = Mesh(v, m.i)
    q.uv = q.uv + r.uniform(0, 1, 2)
    return q


def _top(seed):
    """a far paving stone: only its top"""
    r = _rng(seed)
    m = sheet(np.array([[(-.5, 0, -.5), (-.5, 0, .5)], [(.5, 0, -.5), (.5, 0, .5)]])).outward((0, -99, 0))
    m.uv = m.v[:, [0, 2]] + r.uniform(0, 1, 2)
    return m


def _street(S):
    r = _rng(4)
    # the bed the slabs lie in shows only in the joints
    for z0, z1 in ((-70, 70),):
        m = sheet(np.array([[(-3.05, .012, z0), (-3.05, .012, z1)], [(XI + .02, .012, z0), (XI + .02, .012, z1)]]))
        m = m.outward((0, -99, 0))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "gt_joint", shadow=False)
    near = [_slab(k) for k in range(8)]
    far = [_top(20 + k) for k in range(3)]
    A = {k: ([], [], [], []) for k in range(len(near) + len(far))}
    corners = []
    z = 70.0
    while z > -69.95:
        d = float(r.uniform(.58, .92))
        d = min(d, z + 70)
        zc = z - d / 2
        isnear = -24 < zc < 17
        x = -2.99
        off = r.uniform(-.5, 0)
        first = True
        while x < XI - .05:
            w = float(r.uniform(.60, 1.30))
            if first:
                w = max(.35, w + off)
                first = False
            if XI - (x + w) < .34:
                w = XI - x
            g = .024 if isnear else .03
            k = int(r.integers(0, len(near))) if isnear else len(near) + int(r.integers(0, len(far)))
            cx = x + w / 2
            dust = np.clip((cx + 1.0) / 2.2, 0, 1)                    # paler and dustier towards the wall, darker and greener at the gutter
            tone = r.uniform(.75, 1.05) * (1 + .07 * dust)
            col = tone * np.array([1 + r.uniform(-.03, .05), 1, 1 - r.uniform(-.04, .08)]) * (np.array([.88, .87, .84]) if cx < -2.4 and r.random() < .6 else 1)
            if r.random() < .06:
                col = col * [.82, .80, .78]
            A[k][0].append((cx, PAVE_Y + r.normal(0, .003), zc))
            A[k][1].append((r.normal(0, .35), r.normal(0, .5) + (180 if r.random() < .5 else 0), r.normal(0, .35)))
            A[k][2].append((w - g, 1.0, d - g))
            A[k][3].append(col)
            corners.append((x, z))
            x += w
        z -= d
    for k, (at, rot, sc, col) in A.items():
        if at:
            S.scatter((near + far)[k], "gt_lime", np.array(at), np.array(rot), np.array(sc), np.array(col), shadow=False)
    # gutter: dished stones with a wet streak, and the kerb of the footpath
    prof = [(-.16, -.10), (-.16, .033), (-.10, .020), (-.03, .011), (.03, .011), (.10, .020), (.16, .033), (.16, -.10)]
    gs = extrude(prof, 1.0)
    gA, gS, gC, kA, kS, kC, kR = [], [], [], [], [], [], []
    z = 70.0
    while z > -69.95:
        d = min(float(r.uniform(.7, 1.2)), z + 70)
        gA.append((-3.15, 0, z - d / 2)); gS.append((1, 1, d - .02)); gC.append(r.uniform(.78, 1.05) * np.array([1, 1, .97]))
        z -= d
    S.scatter(gs, "gt_lime", np.array(gA), None, np.array(gS), np.array(gC), shadow=False)
    kerb = [_slab(40 + k, th=.20, bevel=.022) for k in range(4)] + [_slab(44, th=.20, bevel=0.0, chip=False)]
    z, K = 70.0, {k: ([], [], [], []) for k in range(5)}
    while z > -69.95:
        d = min(float(r.uniform(.9, 1.7)), z + 70)
        zc = z - d / 2
        if not (-2.9 > zc > -4.3 or 21.6 > zc > 20.2 or -41.8 > zc > -43.2):           # the lanes come out here
            k = int(r.integers(0, 4)) if -26 < zc < 19 else 4
            K[k][0].append((-3.575, .16 + r.normal(0, .004), zc)); K[k][1].append((r.normal(0, .3), r.normal(0, .4), r.normal(0, .3)))
            K[k][2].append((.55, 1.0, d - .022)); K[k][3].append(r.uniform(.82, 1.10) * np.array([1 + r.uniform(-.02, .04), 1, 1 - r.uniform(-.03, .06)]))
        z -= d
    for k, (at, rot, sc, col) in K.items():
        if not at:
            continue
        S.scatter(kerb[k], "gt_lime", np.array(at), np.array(rot), np.array(sc), np.array(col))
    for z0, z1 in ((9.5, 6.2), (-1.0, -6.5), (-9.0, -11.2)):            # standing water in the gutter
        zz = np.linspace(z0, z1, 12)
        wv = .035 + .018 * np.sin(zz * 3.1)
        m = sheet(np.array([np.stack([-3.15 - wv, 0 * zz + .019, zz], 1), np.stack([-3.15 + wv, 0 * zz + .019, zz], 1)])).outward((0, -99, 0))
        S.add(m, "gt_wet", shadow=False)
    # weeds in the joints, dry grass at the foot of the wall and along the kerb
    cs = np.array(corners)
    sel = cs[(r.random(len(cs)) < .10) | ((cs[:, 0] > .55) & (r.random(len(cs)) < .22))]
    sp = [(x + r.normal(0, .01), .012, z + r.normal(0, .01)) for x, z in sel if -30 < z < 24 and x > -2.9]
    P.tufts(S, [p for p in sp if not _clear(p[0], p[2])], .11, ("gt_weed_a", "gt_weed_b", "gt_weed_c"), 5, 7)
    P.tufts(S, [p for p in sp if _clear(p[0], p[2])], .05, ("gt_weed_a", "gt_weed_b"), 6, 5)
    zz = r.uniform(-34, 30, 150)
    foot = [(XI - r.uniform(.02, .10), .012, z) for z in zz if not (-19.5 < z < -8.6)]
    P.tufts(S, [p for p in foot if not _clear(p[0], p[2])], .20, ("gt_weed_a", "gt_weed_c", "gt_weed_b"), 7, 6)
    P.tufts(S, [p for p in foot if _clear(p[0], p[2])][::3], .07, ("gt_weed_a", "gt_weed_c"), 8, 5)
    P.tufts(S, [(-3.31 + r.normal(0, .015), .02, z) for z in r.uniform(-34, 30, 90)], .13, ("gt_weed_b", "gt_weed_a"), 9, 5)
    # chips of stone, pebbles and straw: thick where the masons work, thin elsewhere
    chip = [_jit(box(1, 1, 1, 0), _rng(60 + k), .16).flat() for k in range(3)]
    n = 520
    cx = np.concatenate([r.uniform(-1.6, 1.12, 170), r.uniform(-2.9, 1.12, n - 170)])
    cz = np.concatenate([r.normal(-6.4, 1.6, 170), r.uniform(-30, 24, n - 170)])
    ok = np.array([not _clear(a, b) or r.random() < .25 for a, b in zip(cx, cz)]) & ~((cx > STAIR_X0 - .05) & (cz < STAIR_Z0) & (cz > -19.6))
    cx, cz = cx[ok], cz[ok]
    s = r.uniform(.012, .05, len(cx)) * np.where(np.array([_clear(a, b) for a, b in zip(cx, cz)]), .5, 1)
    for k in range(3):
        q = np.arange(len(cx)) % 3 == k
        S.scatter(chip[k], "gt_block", np.stack([cx, PAVE_Y + s * .16, cz], 1)[q], r.uniform(0, 360, (q.sum(), 3)) * [.08, 1, .08], np.stack([s, s * .42, s * .72], 1)[q], r.uniform(.8, 1.2, (q.sum(), 1)) * [1, .98, .92], shadow=False)
    return corners


def _litter(S):
    """what lies about on a working street: drifts of dust at the wall and in the joints, pebbles, masons' chips, straw, broken pots.
    All of it is flat enough to walk over."""
    r = _rng(44)
    dome = _jit(lathe([(1.0, 0), (.66, .72), (.001, 1.0)], 7), r, .10)
    at, sc, col = [], [], []
    for z in r.uniform(-20, 18, 80):                                   # blown against the foot of the wall
        if -19.5 < z < -8.4:
            continue
        w = r.uniform(.10, .30)
        at.append((XI - w * .55, PAVE_Y - .002, z)); sc.append((w, r.uniform(.012, .028), w * r.uniform(1.5, 3.2))); col.append(r.uniform(.9, 1.1))
    for _ in range(34):                                                # thin drifts on the slabs and in the gutter side
        x, z = r.uniform(-2.9, 1.0), r.uniform(-16, 12)
        if abs(x + 2.4) < .9 and abs(z - 2.2) < 1.6:
            continue
        w = r.uniform(.10, .26)
        at.append((x, PAVE_Y - .003, z)); sc.append((w * r.uniform(1, 2), r.uniform(.006, .012), w)); col.append(r.uniform(.88, 1.08))
    for z in r.uniform(-16, 14, 30):                                   # along the kerb
        w = r.uniform(.08, .2)
        at.append((-3.30 + w * .3, .028, z)); sc.append((w, r.uniform(.012, .022), w * r.uniform(1.5, 3))); col.append(r.uniform(.8, 1.0))
    S.scatter(dome, "gt_dust", np.array(at), np.stack([np.zeros(len(at)), r.uniform(-14, 14, len(at)), np.zeros(len(at))], 1), np.array(sc), np.array(col)[:, None] * [1, .99, .96], shadow=False)
    # pebbles
    peb = [_lump(30 + k, 5, 3, .25, .55) for k in range(3)]
    n = 160
    px, pz = r.uniform(-2.95, 1.12, n), r.uniform(-18, 14, n)
    px[:50] = XI - np.abs(r.normal(0, .12, 50)) - .03
    ok = ~((px > STAIR_X0 - .05) & (pz < STAIR_Z0)) & ~((np.abs(px + 2.4) < .9) & (np.abs(pz - 2.2) < 1.6))
    sz = r.uniform(.010, .026, n) * np.where((px > -1.5) & (px < 1.0) & (pz > -2.5) & (pz < 4), .7, 1.25)
    for k in range(3):
        q = ok & (np.arange(n) % 3 == k)
        S.scatter(peb[k], "gt_block", np.stack([px, PAVE_Y + sz * .3, pz], 1)[q], r.uniform(0, 360, (q.sum(), 3)), sz[q], r.uniform(.62, 1.1, (q.sum(), 1)) * [1, .98, .93], shadow=False)
    # straw: a handful of stalks each
    V, I = [], []
    for k in range(7):
        a, Ls, o = r.uniform(0, 6.28), r.uniform(.10, .22), len(V)
        c, d = np.array([r.normal(0, .05), .003 + .002 * k, r.normal(0, .05)]), np.array([math.cos(a), 0, math.sin(a)])
        e = np.array([-d[2], 0, d[0]]) * .0035
        V += [c - d * Ls - e, c - d * Ls + e, c + d * Ls + e + [0, r.uniform(0, .01), 0], c + d * Ls - e]
        I += [[o, o + 2, o + 1], [o, o + 3, o + 2], [o, o + 1, o + 2], [o, o + 2, o + 3]]
    straw = Mesh(np.array(V), I, np.tile([0, 1.0, 0], (len(V), 1)), np.zeros((len(V), 2)))
    spots = [(-.55 + r.normal(0, .5), 5.6 + r.normal(0, .5)) for _ in range(12)] + [(-2.2 + r.normal(0, .5), -11.6 + r.normal(0, .8)) for _ in range(12)] + \
            [(-2.75 + r.normal(0, .2), z) for z in r.uniform(-8, 12, 22)] + [(r.uniform(-.4, 1.0), z) for z in r.uniform(6.6, 12, 12)] + [(r.uniform(-2.6, -1.7), z) for z in r.uniform(4.2, 8.5, 10)]
    spots = [(x, z) for x, z in spots if -2.95 < x < 1.1 and not (abs(x + 2.4) < .9 and abs(z - 2.2) < 1.6)]
    S.scatter(straw, "gt_straw", [(x, PAVE_Y, z) for x, z in spots], np.stack([np.zeros(len(spots)), r.uniform(0, 360, len(spots)), np.zeros(len(spots))], 1), r.uniform(.8, 1.5, len(spots)),
              r.uniform(.8, 1.15, (len(spots), 1)) * [1, 1, 1], shadow=False)
    # broken pots: bent sherds
    a = np.linspace(-.5, .5, 4)
    rows = [np.stack([np.sin(a) * .09 * k, np.cos(a) * .09 - .09 * math.cos(.5) + 0 * a, np.full(4, z)], 1) for z, k in ((-.045, .7), (0, 1.0), (.05, .6))]
    sh = P.both(sheet(np.array(rows)))
    spots = [(.75 + r.normal(0, .25), 6.4 + r.normal(0, .5)) for _ in range(7)] + [(.55 + r.normal(0, .3), 10.6 + r.normal(0, .6)) for _ in range(6)] + [(-.3 + r.normal(0, .4), -2.95 + r.normal(0, .12)) for _ in range(4)] + \
            [(-2.6 + r.normal(0, .25), -10.2 + r.normal(0, .5)) for _ in range(5)]
    spots = [(min(x, 1.1), z) for x, z in spots]
    S.scatter(sh, "gt_clay", [(x, PAVE_Y + .004, z) for x, z in spots], np.stack([r.uniform(-8, 8, len(spots)) + 180 * (r.random(len(spots)) < .4), r.uniform(0, 360, len(spots)), r.uniform(-8, 8, len(spots))], 1),
              r.uniform(.6, 1.5, len(spots)), r.uniform(.7, 1.15, (len(spots), 1)) * [1, 1, 1], shadow=False)


# ---------------------------------------------------------------- pots, baskets, sacks
POTS = {
    "amphora": ([(.001, 0), (.030, .0), (.036, .05), (.058, .13), (.125, .31), (.180, .48), (.193, .58), (.170, .70), (.105, .78), (.056, .825), (.050, .92), (.064, .95), (.070, .972), (.052, .978), (.040, .93)], .93),
    "pithos": ([(.001, 0), (.15, 0), (.18, .04), (.31, .26), (.40, .52), (.42, .70), (.37, .89), (.27, 1.01), (.245, 1.06), (.29, 1.10), (.305, 1.14), (.27, 1.155), (.225, 1.12)], 1.11),
    "hydria": ([(.001, 0), (.075, 0), (.086, .02), (.070, .045), (.120, .12), (.190, .24), (.200, .31), (.172, .385), (.085, .425), (.060, .47), (.085, .505), (.092, .515), (.070, .51), (.050, .47)], .47),
    "jug": ([(.001, 0), (.050, 0), (.055, .012), (.090, .08), (.105, .14), (.092, .20), (.050, .235), (.042, .27), (.060, .30), (.062, .305), (.045, .30), (.034, .26)], .262),
    "bowl": ([(.001, 0), (.10, 0), (.11, .02), (.20, .10), (.265, .165), (.275, .185), (.255, .188), (.19, .115), (.001, .045)], None),
    "stamnos": ([(.001, 0), (.11, 0), (.12, .02), (.16, .10), (.235, .26), (.245, .36), (.21, .45), (.15, .49), (.14, .52), (.165, .545), (.165, .56), (.06, .60), (.03, .62), (.045, .65), (.001, .66)], None),
}


def _near(F, p, d=14.5):
    """is this place close to where the opening cameras stand? Small things further off are built lighter and without outlines"""
    w = F.pt(p)
    return math.hypot(w[0] + 2.4, w[2] - 6.5) < d


def pot(F, kind, p=(0, 0, 0), r=(0, 0, 0), s=1.0, mat="gt_clay", ink=.008, seg=16, band=None):
    """a clay vessel standing at p (its foot); r tilts it (x, y, z degrees)"""
    prof, top = POTS[kind]
    if not _near(F, p):
        ink, seg = 0, min(seg, 10)
    R = trs(p, r, s)
    put = lambda m, mt, q=(0, 0, 0), rr=(0, 0, 0), ik=ink: F.add(m.move(q, rr).move(p, r, s), mt, ink=ik)
    put(lathe(prof, seg), mat)
    if top is not None:
        put(_disc(prof[-1][0] + .004, 0, seg), "gt_dark", (0, top, 0), ik=0)
    hs = 7 if seg >= 14 else 5
    if kind == "amphora":
        for sx in (-1, 1):
            put(tube([(sx * .052, .915, 0), (sx * .125, .93, 0), (sx * .150, .84, 0), (sx * .150, .72, 0)], .017, hs), mat)
    elif kind == "pithos":
        for y, rr in ((.52, .402), (.80, .405)):
            put(_ring(rr, .014, seg, 4), band or "gt_clay_d", (0, y, 0), ik=0)
    elif kind == "hydria":
        for sx in (-1, 1):
            put(tube([(sx * .185, .27, -.045), (sx * .245, .30, 0), (sx * .185, .27, .045)], .013, hs), mat)
        put(tube([(0, .50, -.075), (0, .52, -.135), (0, .42, -.175), (0, .34, -.165)], .014, hs), mat)
    elif kind == "jug":
        put(tube([(0, .295, -.050), (0, .31, -.105), (0, .22, -.125), (0, .15, -.100)], .010, hs), mat)
    elif kind == "stamnos":
        for sx in (-1, 1):
            put(tube([(sx * .225, .35, -.04), (sx * .275, .39, 0), (sx * .225, .35, .04)], .012, hs), mat)
    if band:
        yb = {"amphora": .58, "hydria": .31, "jug": .14, "stamnos": .36, "bowl": .165}.get(kind)
        if yb and kind != "pithos":
            rb = np.interp(yb, [q[1] for q in prof[:8]], [q[0] for q in prof[:8]])
            put(lathe([(rb + .002, -.022), (rb + .004, 0), (rb + .002, .022)], seg), band, (0, yb, 0), ik=0)


def basket(F, p=(0, 0, 0), s=1.0, fill=None, yaw=0, ink=.008, tall=False, seed=1):
    """a woven basket; fill = a food material heaped inside, or None"""
    r = _rng(seed)
    nr = _near(F, p)
    ink, sg = (ink, 16) if nr else (0, 10)
    h = .42 if tall else .27
    pr = [(.001, 0), (.15, 0), (.17, .015), (.205, h * .5), (.232, h - .01), (.247, h), (.232, h + .012), (.212, h - .01), (.19, h * .55), (.001, h * .5)]
    put = lambda m, mt, q=(0, 0, 0), rr=(0, 0, 0), ik=ink: F.add(m.move(q, rr).move(p, (0, yaw, 0), s), mt, ink=ik)
    put(lathe(pr, sg), "gt_wicker")
    put(_ring(.24, .016, sg, 5 if nr else 3), "gt_wicker", (0, h, 0), ik=0)
    for sx in (-1, 1):
        put(tube([(sx * .235, h, -.06), (sx * .275, h + .06, 0), (sx * .235, h, .06)], .011, 5), "gt_rope", ik=0)
    if fill:
        put(lathe([(.205, h * .55), (.12, h * .74), (.001, h * .78)], 12), fill, ik=0)
        n = 18 if nr else 10
        a, q = r.uniform(0, 6.283, n), np.sqrt(r.uniform(0, 1, n)) * .17
        sz = dict(gt_f_pom=.046, gt_f_fig=.032, gt_f_olive=.020, gt_f_grape=.022, gt_f_bread=.075, gt_f_onion=.036).get(fill, .03)
        at = np.stack([np.cos(a) * q, h * .78 + (1 - q / .17) * .05 + sz * .4, np.sin(a) * q], 1)
        if fill == "gt_f_bread":
            at, n = at[:6], 6
        if not nr:
            sz *= 1.25
        Mm = trs(p, (0, yaw, 0), s)
        F.scatter(sphere(1, *((7, 4) if nr else (5, 3)), .7 if fill == "gt_f_bread" else .95), fill, at @ Mm[:3, :3].T + Mm[:3, 3], r.uniform(0, 360, (n, 3)), sz * s * r.uniform(.85, 1.15, n), r.uniform(.8, 1.2, (n, 1)) * [1, 1, 1])


def sack(F, p=(0, 0, 0), yaw=0, s=1.0, lean=0, ink=.009, seed=1, lying=False):
    """a full grain sack tied at the neck"""
    r = _rng(seed)
    q = [(.001, 0), (.15, 0), (.22, .06), (.25, .22), (.235, .40), (.17, .54), (.075, .62), (.062, .65), (.10, .70), (.085, .72), (.001, .70)]
    if not _near(F, p):
        ink = 0
    m = lathe(q, 14 if ink else 9)
    a = np.arctan2(m.v[:, 2], m.v[:, 0])
    m.v = m.v * (1 + (.05 * np.sin(a * 4 + seed) + .04 * np.sin(m.v[:, 1] * 11 + a * 2))[:, None] * [1, 0, 1]) * [1, 1, .82]
    m = Mesh(m.v, m.i, uv=m.uv)
    rr = (90, yaw, 0) if lying else (lean, yaw, r.uniform(-4, 4))
    pp = (p[0], p[1] + (.2 * s if lying else 0), p[2])
    F.add(m.move((0, 0, 0), rr, s), "gt_sack", pp, ink=ink)
    F.add(_ring(.068, .012, 8, 4).move((0, .65, 0)).move((0, 0, 0), rr, s), "gt_rope", pp)


# ---------------------------------------------------------------- the masons' corner: scaffold, ladder, blocks, tools
def _pole(F, a, b, r0=.045, r1=None, mat="gt_pole", ink=.009, bend=.012, seed=1, seg=7):
    """a peeled pole from a to b, never quite straight"""
    r = _rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, 6)[:, None]
    p = a + (b - a) * t
    p[1:-1] += r.normal(0, bend, (4, 3))
    F.add(tube(p, np.linspace(r0, r1 or r0 * .85, 6), seg), mat, ink=ink)


def _lash(F, pts, axis="y", R=.066):
    """rope wound round a joint: three turns and a crossing"""
    ring = _ring(R, .012, 7, 3)
    at, rot = [], []
    for p in pts:
        for d, t in ((-.024, 0), (.024, 0), (0, 52)):
            if axis == "y":
                at.append((p[0], p[1] + d, p[2])); rot.append((t, 0, t * .6))
            elif axis == "z":
                at.append((p[0], p[1], p[2] + d)); rot.append((90 + t, 0, t * .5))
            else:
                at.append((p[0] + d, p[1], p[2])); rot.append((t * .5, 0, 90 + t))
    F.scatter(ring, "gt_rope", np.array(at), np.array(rot))


def _plank(F, a, b, w=.27, th=.045, mat="gt_wood", ink=.008, seed=1, sagk=.02):
    """a sawn board from a to b (points on its top middle line): it sags and its ends are never square"""
    r = _rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    Lh = float(np.hypot(b[0] - a[0], b[2] - a[2]))
    yaw = math.degrees(math.atan2(-(b[2] - a[2]), b[0] - a[0]))
    n = 5
    t = np.linspace(0, 1, n)
    xs = (t - .5) * Lh
    ys = -4 * t * (1 - t) * sagk
    q = QB()
    h = w / 2
    for k in range(n - 1):
        x0, x1, y0, y1 = xs[k], xs[k + 1], ys[k], ys[k + 1]
        q.quad((x0, y0, h), (x1, y1, h), (x1, y1, -h), (x0, y0, -h), [(x0, 0), (x1, 0), (x1, w), (x0, w)])
        q.quad((x0, y0 - th, -h), (x1, y1 - th, -h), (x1, y1 - th, h), (x0, y0 - th, h), [(x0, .3), (x1, .3), (x1, .3 + w), (x0, .3 + w)])
        q.quad((x0, y0 - th, h), (x1, y1 - th, h), (x1, y1, h), (x0, y0, h), [(x0, .6), (x1, .6), (x1, .6 + th), (x0, .6 + th)])
        q.quad((x1, y1 - th, -h), (x0, y0 - th, -h), (x0, y0, -h), (x1, y1, -h), [(x1, .7), (x0, .7), (x0, .7 + th), (x1, .7 + th)])
    e = r.uniform(-.03, .03, 2)
    q.quad((xs[0], -th, -h), (xs[0], -th, h), (xs[0] + e[0], 0, h), (xs[0] + e[0], 0, -h))
    q.quad((xs[-1], -th, h), (xs[-1], -th, -h), (xs[-1] + e[1], 0, -h), (xs[-1] + e[1], 0, h))
    m = q.mesh()
    m.uv = m.uv + r.uniform(0, 1, 2)
    F.add(m, mat, (a + b) / 2 + [0, (b[1] - a[1]) * 0, 0], (0, yaw, math.degrees(math.atan2(b[1] - a[1], Lh))), ink=ink)


def _scaffold(S):
    F = Fr(S, (0, 0, 0))
    r = _rng(21)
    ZS, XO, XN = (-2.95, -4.75, -6.55), .12, 1.00
    LV = (1.95, 3.90, 5.85)
    tops = {(XO, 0): 7.95, (XO, 1): 8.35, (XO, 2): 7.55, (XN, 0): 7.4, (XN, 1): 7.7, (XN, 2): 7.2}
    lash_y, lash_z, lash_x = [], [], []
    for (x, k), h in tops.items():                                 # standards on flat foot stones
        z = ZS[k]
        F.add(_jit(box(.34, .07, .30, .015), _rng(k * 7 + int(x * 10)), .008), "gt_block", (x, PAVE_Y, z), (0, r.uniform(-20, 20), 0), ink=.006)
        _pole(F, (x + r.normal(0, .02), PAVE_Y + .06, z), (x + r.normal(0, .03), h, z + r.normal(0, .03)), .052, .036, seed=k + int(x * 100), ink=.011)
    for li, y in enumerate(LV):                                    # ledgers along the wall, putlogs across, boards on top
        for x in (XO, XN):
            xl = x - .085
            _pole(F, (xl, y, ZS[0] + .32 + r.uniform(0, .1)), (xl, y + r.normal(0, .02), ZS[2] - .30 - r.uniform(0, .15)), .040, .034, "gt_pole_dk", seed=li * 9 + int(x * 10), ink=.009)
            lash_y += [(x - .04, y, z) for z in ZS]
        for k, z in enumerate(ZS):
            zz = z + .085
            out = -.42 if (li == 2 and k == 0) else XO - .30 - r.uniform(0, .08)
            _pole(F, (out, y + .078, zz), (XI - .02, y + .078, zz), .038, .034, seed=li * 5 + k, ink=.009)
            lash_z += [(XO, y + .05, zz - .04), (XN, y + .05, zz - .04)]
        yb = y + .078 + .040 + .045
        rows = (.26, .55, .84) if li < 2 else (.55, .84)
        for j, x in enumerate(rows):
            za, zb = ZS[0] + .28 + r.uniform(-.08, .12), ZS[2] - .25 - r.uniform(-.1, .14)
            if li == 1 and j == 0:
                zb = ZS[1] - .35                                         # a gap where the ladder comes up
            _plank(F, (x + r.normal(0, .008), yb, za), (x + r.normal(0, .008), yb + r.normal(0, .004), zb), .275, .045, "gt_wood" if (li + j) % 3 else "gt_wood_new", seed=li * 7 + j, sagk=.03)
    for y in (LV[1] + 1.05, LV[2] + 1.0):                           # guard poles
        _pole(F, (XO - .085, y, ZS[0] + .2), (XO - .085, y + .04, ZS[2] - .25), .032, .028, "gt_pole_dk", seed=int(y * 10), ink=.008)
        lash_y += [(XO - .04, y, z) for z in ZS]
    for (z0, y0, z1, y1) in ((ZS[0], .25, ZS[1], LV[1] - .1), (ZS[2], .3, ZS[1], LV[1] - .2), (ZS[1], LV[1] + .2, ZS[0], LV[2] + .8), (ZS[1], LV[1] + .15, ZS[2], LV[2] + .6)):   # braces
        _pole(F, (XO - .16, y0, z0), (XO - .16, y1, z1), .034, .030, seed=int(z0 * 10 + y1), ink=.008)
        lash_x += [(XO - .10, y0 + (y1 - y0) * .04, z0 + (z1 - z0) * .04), (XO - .10, y1 - (y1 - y0) * .04, z1 - (z1 - z0) * .04)]
    _lash(F, lash_y, "y")
    _lash(F, lash_z, "z", .062)
    _lash(F, lash_x, "x", .064)
    # the hoist: a putlog that sticks out, a wooden block, a rope, a bucket of mortar
    hx_, hy, hz = -.36, LV[2] + .078, ZS[0] + .085
    F.add(box(.07, .16, .11, .012), "gt_wood_dk", (hx_, hy - .25, hz), ink=.007)
    F.add(cyl(.045, .05, seg=10).move((0, -.025, 0), (90, 0, 0)), "gt_wood_new", (hx_, hy - .17, hz))
    F.add(tube([(hx_, hy - .02, hz), (hx_, hy - .10, hz)], .010, 5), "gt_rope")
    by = 1.38
    F.add(tube([(hx_ - .02, hy - .17, hz), (hx_ - .02, by + .34, hz)], .009, 5), "gt_rope", ink=.004)
    F.add(tube([(hx_ + .03, hy - .17, hz), (hx_ + .10, 3.2, hz - .05), (XO - .1, 1.0, hz - .1), (XO - .05, .9, hz - .08)], .009, 5), "gt_rope", ink=.004)
    F.add(_ring(.058, .012, 8, 4).move((0, 0, 0), (0, 0, 0)), "gt_rope", (XO - .0, .9, ZS[0] - .0))
    bk = lathe([(.001, 0), (.125, 0), (.135, .01), (.165, .26), (.172, .27), (.158, .27), (.130, .04), (.001, .04)], 12)
    F.add(bk, "gt_wood", (hx_ - .02, by, hz), ink=.008)
    for y in (.06, .21):
        F.add(_ring(.142 + y * .11, .008, 12, 4), "gt_iron", (hx_ - .02, by + y, hz))
    F.add(_disc(.14, .20), "gt_mortar", (hx_ - .02, by, hz))
    F.add(tube([(hx_ - .02 - .16, by + .26, hz), (hx_ - .02 - .09, by + .33, hz), (hx_ - .02, by + .345, hz), (hx_ - .02 + .09, by + .33, hz), (hx_ - .02 + .16, by + .26, hz)], .009, 5), "gt_rope")
    # on the floors: a water jar, a basket of chippings, a mason's hod, a cloak thrown over the guard pole
    pot(F, "hydria", (.80, LV[0] + .165, -5.9), (0, 40, 0), mat="gt_clay_d")
    pot(F, "jug", (.52, LV[0] + .165, -3.35), (0, 100, 0), mat="gt_clay_p")
    basket(F, (.70, LV[1] + .165, -3.6), .9, None, 20, seed=3)
    F.scatter(_lump(5), "gt_block", [(.70 + r.normal(0, .07), LV[1] + .165 + .20 + r.uniform(0, .06), -3.6 + r.normal(0, .07)) for _ in range(14)], r.uniform(0, 360, (14, 3)), r.uniform(.03, .06, 14))
    cz = np.linspace(-5.05, -5.75, 9)
    fold = .03 * np.sin(np.linspace(0, 9, 9))
    rows = []
    for dy, dx in ((-.62, -.10), (-.30, -.075), (-.05, -.06), (.012, -.03), (.012, .03), (-.10, .06), (-.42, .085)):
        rows.append(np.stack([XO - .085 + dx + fold * (dy < -.2), LV[1] + 1.07 + dy + 0 * cz, cz], 1))
    cm = sheet(np.array(rows))
    F.add(P.both(cm), "gt_awn_b", ink=0)
    # under the scaffold: the mortar tub with hoe and trowel, jars leaning on the wall, a basket of lime
    T0 = Fr(S, (.52, PAVE_Y, -3.72), 8)
    for sx in (-1, 1):
        T0.add(box(.045, .24, .56, .008), "gt_wood_dk", (sx * .47, 0, 0), (0, 0, sx * -7), ink=.008)
        T0.add(box(.94, .24, .045, .008), "gt_wood_dk", (0, 0, sx * .26), (sx * 7, 0, 0), ink=.008)
    T0.add(box(.92, .03, .52, .004), "gt_wood_dk", (0, 0, 0))
    mm = sheet(np.array([[(x, .155 + .02 * math.sin(x * 9 + z * 7), z) for x in np.linspace(-.44, .44, 7)] for z in np.linspace(-.235, .235, 5)])).outward((0, -9, 0))
    T0.add(mm, "gt_mortar")
    T0.add(tube([(-.2, .17, .05), (.55, .62, .30)], .017, 6), "gt_pole", ink=.006)
    T0.add(box(.16, .012, .11, .003), "gt_iron", (-.24, .165, .04), (0, 20, 18))
    pot(F, "amphora", (1.00, PAVE_Y + .02, -5.25), (0, 30, -14), mat="gt_clay")
    pot(F, "amphora", (1.01, PAVE_Y + .02, -5.62), (0, 80, -11), mat="gt_clay_p")
    pot(F, "amphora", (.60, PAVE_Y + .09, -6.05), (86, 200, 0), mat="gt_clay_d")
    basket(F, (.62, PAVE_Y, -4.9), 1.0, None, 50, tall=True, seed=5)
    F.add(lathe([(.205, .21), (.14, .31), (.001, .33)], 12), "gt_mortar", (.62, PAVE_Y, -4.9))
    # the plumb line
    px, pz = XI - .09, -6.86
    _pole(F, (XN - .1, LV[2] + .16, pz), (XI - .02, LV[2] + .16, pz), .022, .02, seed=77, ink=.006)
    F.add(tube([(px, LV[2] + .15, pz), (px, .52, pz)], .006, 4), "gt_rope")
    F.add(lathe([(.001, 0), (.022, .05), (.038, .13), (.032, .16), (.012, .175), (.012, .20), (.001, .20)], 10), "gt_bronze", (px, .33, pz), ink=.005)
    S.spot("gt_scaffold1", (.6, LV[0] + .165, -4.6))


def _ladder(S):
    S.node("gt_ladder", (-1.02, PAVE_Y, -5.70), (0, 0, -15.2))
    F = Fr(S, (0, 0, 0), node="gt_ladder")
    Lg = 4.72
    for k, z in enumerate((-.24, .24)):
        _pole(F, (0, 0, z), (0, Lg, z * .86), .036, .030, "gt_pole_dk", seed=90 + k, ink=.009, bend=.008)
    ys = np.arange(.32, Lg - .15, .31)
    for k, y in enumerate(ys):
        w = .24 - .034 * y / Lg + .05
        F.add(tube([(0, y, -w), (0, y, w)], .019, 6), "gt_pole", ink=.006)
    ring = _ring(.042, .008, 6, 4)
    at = [(0, y, sz * (.24 - .034 * y / Lg)) for y in ys for sz in (-1, 1)]
    S.scatter(ring, "gt_rope", np.array(at), np.tile([(90, 0, 40)], (len(at), 1)), node="gt_ladder")


def _blocks(S):
    """spare wall blocks (0.5 x 0.6 x 1.0 m, like the six in the hole) on timber skids; one on the sledge; the masons' tools"""
    F = Fr(S, (0, 0, 0))
    r = _rng(31)
    blk = lambda k: _jit(box(1.0, .6, .5, .022), _rng(300 + k), .006)
    for z in (-7.18, -8.02):                                        # skids
        F.add(box(1.25, .09, .10, .012), "gt_wood_dk", (.56, PAVE_Y, z), (0, r.uniform(-3, 3), 0), ink=.007)
    k = 0
    for (x, y, z, yaw) in ((.66, .125, -7.32, 1.5), (.63, .125, -7.87, -2), (.67, .735, -7.36, -3), (.60, .735, -7.92, 4), (.58, 1.345, -7.60, 13)):
        F.add(blk(k), "gt_block", (x, y, z), (0, yaw, 0), ink=.011)
        k += 1
    # the sledge with its block, rope and rollers
    G = Fr(S, (-.72, PAVE_Y, -7.62), 184)
    run = [(-.80, 0), (.62, 0), (.80, .10), (.80, .16), (.58, .10), (-.80, .10)]
    for sz in (-1, 1):
        G.add(extrude(run, .085).move((0, 0, sz * .21), (0, 90, 0)), "gt_wood_dk", ink=.008)
    for x in (-.55, 0, .5):
        G.add(box(.58, .06, .10, .01), "gt_wood", (0, .10, x), ink=.007)
    G.add(_jit(box(.5, .6, 1.0, .022), _rng(320), .006), "gt_block", (0, .16, -.08), (0, 2, 0), ink=.011)
    for sz in (-1, 1):
        G.add(tube([(sz * .21, .13, -.80), (sz * .12, .05, -1.05), (0, .03, -1.3)], .016, 6), "gt_rope", ink=.005)
    G.add(tube([(0, .03, -1.3), (.12, .02, -1.5), (-.08, .02, -1.72), (.14, .02, -1.92), (.36, .02, -1.86), (.40, .02, -1.66)], .016, 6), "gt_rope", ink=.005)
    G.add(tube([(-.26, .5, .2), (0, .78, .22), (.26, .5, .2)], .014, 6), "gt_rope")
    for k, z in enumerate((1.05, 1.32)):
        G.add(cyl(.055, 1.0, seg=10).move((0, 0, 0), (0, 0, 90)).move((.5, .055, z), (0, 4 * k - 3, 0)), "gt_pole", ink=.007)
    # tools on the block: chisels, a mallet, a bronze square; the sledge hammer leans on it
    ty = .16 + .6
    for k, (x, z, yaw) in enumerate(((-.10, .22, 20), (.02, .30, -35), (.12, .12, 70))):
        G.add(tube([(-.13, .012, 0), (.07, .012, 0), (.13, .006, 0)], [.012, .012, .004], 6).move((0, 0, 0), (0, yaw, 0)), "gt_iron", (x, ty, z), ink=.004)
    G.add(cyl(.062, .13, seg=10).move((0, -.065, 0), (90, 0, 0)), "gt_wood_new", (-.05, ty + .062, -.22), ink=.006)
    G.add(tube([(-.05, ty + .062, -.22), (.26, ty + .045, -.30)], .018, 6), "gt_wood", ink=.005)
    sq = extrude([(0, 0), (.30, 0), (.30, .035), (.035, .035), (.035, .22), (0, .22)], .008)
    G.add(sq.move((0, 0, 0), (90, 0, 0)), "gt_bronze", (.02, ty + .008, -.42), (0, 24, 0), ink=.004)
    G.add(tube([(-.32, 0, .58), (-.27, .92, .40)], .019, 6), "gt_wood", ink=.006)
    G.add(box(.20, .10, .10, .012), "gt_iron", (-.268, .86, .402), (11, 0, 3), ink=.007)
    G.add(tube([(.30, .012, .78), (.36, .012, 1.0)], [.011, .004], 6), "gt_iron", ink=.004)
    S.spot("gt_stairs_foot", (-.9, 0, -8.0))


def _stairs(S):
    F = Fr(S, (0, 0, 0))
    r = _rng(41)
    z0, run, rise, n = STAIR_Z0, STAIR_RUN, STAIR_RISE, STAIR_N
    top = rise * n
    zt = z0 - run * (n - 1)
    zl = zt - .42
    # the mass under the steps: its flank towards the street and its low front
    q = QB()
    x0, x1 = STAIR_X0, XI
    for k in range(n):
        za, zb = z0 - run * k, z0 - run * (k + 1) if k < n - 1 else zl
        y = rise * (k + 1)
        q.quad((x0, 0, zb), (x0, 0, za), (x0, y - .06, za), (x0, y - .06, zb), [(-zb, 0), (-za, 0), (-za, y - .06), (-zb, y - .06)])
        q.quad((x0, y - rise - .06, za), (x1, y - rise - .06, za), (x1, y - .06, za), (x0, y - .06, za), [(x0, y - rise), (x1, y - rise), (x1, y), (x0, y)])
    q.quad((x1, 0, zl), (x0, 0, zl), (x0, top - .06, zl), (x1, top - .06, zl), [(x1 + .7, 0), (x0 + .7, 0), (x0 + .7, top), (x1 + .7, top)])
    F.add(q.mesh(), "gt_ashlar")
    # treads: worn slabs, each its own stone
    tr = [_slab(70 + k, th=.065, bevel=.014) for k in range(5)]
    A = {k: ([], [], []) for k in range(5)}
    for k in range(n):
        zc = z0 - run * k - run / 2 + .012 if k < n - 1 else (zt + zl) / 2 + .012
        d = run + .035 if k < n - 1 else (zt - zl) + .03
        j = int(r.integers(0, 5))
        A[j][0].append(((x0 + x1) / 2 - .015, rise * (k + 1) + r.normal(0, .002), zc)); A[j][1].append((x1 - x0 + .03, 1, d)); A[j][2].append(r.uniform(.84, 1.10) * np.array([1 + r.uniform(-.02, .04), 1, 1 - r.uniform(-.03, .06)]))
    for j, (at, sc, col) in A.items():
        if at:
            S.scatter(tr[j], "gt_lime", np.array(at), None, np.array(sc), np.array(col))
    # a string course and two buttresses break the long flank
    for z in (-9.9, -13.7):
        ytop = rise * ((z0 - z) / run) - .35
        F.add(_jit(box(.62, ytop, .22, .03), _rng(int(-z * 10)), .006).move((0, 0, 0), (0, 90, 0)), "gt_block", (x0 - .10, 0, z), ink=.010)
        F.add(_jit(box(.74, .14, .30, .02), _rng(int(-z * 10) + 1), .006).move((0, 0, 0), (0, 90, 0)), "gt_block", (x0 - .12, ytop, z), ink=.008)
    # the store under the stairs: a plank door in a stone frame
    D = Fr(S, (x0, 0, -16.65), -90)
    for sx in (-1, 1):
        D.add(box(.16, 1.95, .16, .015), "gt_block", (sx * .56, 0, 0), ink=.008)
    D.add(box(1.5, .20, .18, .015), "gt_block", (0, 1.95, 0), ink=.008)
    D.add(box(1.3, .06, .34, .012), "gt_block", (0, 0, .08), ink=.006)
    for k, x in enumerate(np.linspace(-.38, .38, 5)):
        D.add(box(.185, 1.86, .045, .008), "gt_ox", (x, .06, .0 + .004 * (k % 2)), ink=.005)
    for y in (.42, 1.5):
        D.add(box(.96, .09, .03, .006), "gt_wood_dk", (0, y, .04), ink=.004)
    D.add(_ring(.05, .009, 10, 5).move((0, 0, 0), (90, 0, 0)), "gt_bronze", (.30, 1.0, .075))
    # a timber hand rail on the open side
    px = x0 + .07
    posts = [k for k in range(2, n, 5)] + [n - 1]
    tops = []
    for k in posts:
        z = z0 - run * k - run / 2
        y = rise * (k + 1)
        F.add(box(.075, .98, .075, .01), "gt_wood_dk", (px, y, z), ink=.007)
        tops.append((px, y + .95, z))
    for a, b in zip(tops[:-1], tops[1:]):
        _pole(F, a, b, .028, .028, "gt_pole_dk", seed=int(-a[2] * 10), ink=.007, bend=.004)
    S.spot("gt_stairs_top", (.55, top, zt - .2))


def _trough(S):
    """a stone water trough at the wall with a bronze spout, a bucket and a drinking bowl"""
    F = Fr(S, (.84, PAVE_Y, 5.55), 90)                             # its long side runs along the wall
    q = QB()
    w, d, h, t = 1.7, .62, .56, .10
    o = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
    i = [(-w / 2 + t, -d / 2 + t), (w / 2 - t, -d / 2 + t), (w / 2 - t, d / 2 - t), (-w / 2 + t, d / 2 - t)]
    for k in range(4):
        a, b = o[k - 1], o[k]
        q.quad((b[0], 0, b[1]), (a[0], 0, a[1]), (a[0], h, a[1]), (b[0], h, b[1]))
        c, e = i[k - 1], i[k]
        q.quad((a[0], h, a[1]), (c[0], h, c[1]), (e[0], h, e[1]), (b[0], h, b[1]))
        q.quad((c[0], h - .34, c[1]), (e[0], h - .34, e[1]), (e[0], h, e[1]), (c[0], h, c[1]))
    F.add(_jit(q.mesh(), _rng(5), .004), "gt_block", ink=.010)
    F.add(sheet(np.array([[(i[0][0], h - .09, i[0][1]), (i[1][0], h - .09, i[1][1])], [(i[3][0], h - .09, i[3][1]), (i[2][0], h - .09, i[2][1])]])).outward((0, -9, 0)), "gt_water", shadow=False)
    for x in (-.6, .6):
        F.add(_jit(box(.30, .10, .70, .02), _rng(int(x * 10) + 9), .006), "gt_block", (x, -.03, 0))
    F.add(tube([(0, .98, .36), (0, 1.0, .22), (0, .93, .12)], [.030, .028, .022], 8), "gt_bronze", ink=.005)
    F.add(sphere(.075, 10, 7), "gt_bronze", (0, .99, .34), ink=.006)
    F.add(tube([(0, .90, .12), (0, h - .08, .11)], .010, 5), "gt_water", shadow=False)
    pot(F, "bowl", (.76, h, 0), s=.5, mat="gt_clay_p", ink=.005)
    bk = lathe([(.001, 0), (.125, 0), (.135, .01), (.165, .26), (.172, .27), (.158, .27), (.130, .04), (.001, .04)], 12)
    F.add(bk, "gt_wood", (1.12, 0, .12), ink=.008)
    for y in (.06, .21):
        F.add(_ring(.142 + y * .11, .008, 12, 4), "gt_iron", (1.12, y, .12))
    F.add(tube([(1.12 - .16, .26, .12), (1.12 - .1, .20, .20), (1.12, .17, .24), (1.12 + .1, .20, .20), (1.12 + .16, .26, .12)], .009, 5), "gt_rope")


def _wallside(S):
    """the jars, sacks and baskets along the wall on the +z side of the hole, and round the stall beyond the stairs' foot"""
    F = Fr(S, (0, PAVE_Y, 0))
    r = _rng(51)
    pot(F, "pithos", (.70, 0, 7.25), (0, 30, 0), mat="gt_clay", ink=.011)
    pot(F, "pithos", (.74, 0, 8.12), (0, 140, 0), s=.86, mat="gt_clay_d", ink=.011)
    F.add(_jit(cyl(.25, .035, seg=14), _rng(3), .004), "gt_wood", (.74, 1.155 * .86 - .012, 8.12), ink=.006)       # a wooden lid
    pot(F, "jug", (.74, 1.155 * .86 + .022, 8.12), (0, 70, 0), mat="gt_clay_b", band="gt_glaze")
    sack(F, (.78, 0, 9.05), 20, 1.0, -8, seed=1)
    sack(F, (.36, 0, 9.35), 80, .95, 6, seed=2)
    sack(F, (.80, 0, 9.75), 140, 1.05, -10, seed=3)
    sack(F, (.55, .50, 9.45), 30, .9, 0, seed=4, lying=True)
    basket(F, (.20, 0, 8.72), 1.0, "gt_f_olive", 10, seed=6)
    basket(F, (-.10, 0, 9.85), .9, "gt_f_fig", 40, seed=7)
    # the amphora rack: two rails with holes, five jars standing in it
    R = Fr(S, (.86, PAVE_Y, 11.5), 90)
    for sx in (-1.08, 0, 1.08):
        for z in (-.22, .22):
            R.add(box(.07, .62, .07, .01), "gt_wood_dk", (sx, 0, z), ink=.007)
    for z in (-.22, .22):
        R.add(box(2.36, .07, .09, .01), "gt_wood", (0, .50, z), ink=.007)
        R.add(box(2.30, .06, .07, .01), "gt_wood", (0, .16, z), ink=.006)
    for k, x in enumerate(np.linspace(-.86, .86, 5)):
        pot(R, "amphora", (x, .10, r.normal(0, .01)), (r.normal(0, 3), r.uniform(0, 360), r.normal(0, 3)), mat=("gt_clay", "gt_clay_p", "gt_clay_d", "gt_clay", "gt_clay_b")[k], band="gt_glaze" if k == 4 else None)
    # round the stall and on to the tower: a heap that grew over the years
    pot(F, "pithos", (-.62, 0, -14.2), (0, 60, 0), s=.92, mat="gt_clay_p", ink=.010)
    pot(F, "amphora", (-.42, .02, -14.95), (0, 20, 15), mat="gt_clay", ink=.008)
    pot(F, "amphora", (-.40, .02, -15.3), (0, 200, 12), mat="gt_clay_d", ink=.008)
    pot(F, "stamnos", (-.95, 0, -15.0), (0, 0, 0), mat="gt_clay_b", band="gt_glaze")
    pot(F, "hydria", (-1.25, 0, -14.45), (0, 250, 0), mat="gt_clay")
    sack(F, (-.55, 0, -16.0), 10, 1.0, 9, seed=8)
    sack(F, (-.95, 0, -16.2), 120, .9, -5, seed=9)
    basket(F, (-1.35, 0, -15.75), 1.0, "gt_f_onion", 0, seed=10)
    basket(F, (-.55, 0, -17.6), 1.1, None, 30, tall=True, seed=11)
    pot(F, "hydria", (-.72, 0, -9.35), (0, 100, 0), mat="gt_clay_d")
    pot(F, "jug", (-.42, 0, -9.05), (0, 10, 0), s=1.2, mat="gt_clay_p")
    basket(F, (-.62, 0, -9.95), .95, "gt_f_pom", 0, seed=12)


def _awning(F, c, w, d, y0, y1, mat, sagk=.10, val=.16, n=9):
    """cloth stretched from a high edge (y1, at local z = c[2]) out to a low edge (y0, z = c[2] + d): it sags, and a cut edge hangs down in front"""
    xs = np.linspace(-w / 2, w / 2, n)
    ts = np.linspace(0, 1, 6)
    rows = []
    for t in ts:
        sg = 4 * t * (1 - t) * sagk
        rows.append(np.stack([c[0] + xs, y1 + (y0 - y1) * t - sg * (1 - .7 * np.abs(xs / (w / 2)) ** 2) + 0 * xs, c[2] + d * t + 0 * xs], 1))
    m = sheet(np.array(rows))
    m.uv = np.stack([np.tile(xs, len(ts)), np.repeat(ts * d, n)], 1)
    F.add(P.both(m), mat)
    e = rows[-1]
    v2 = e - [0, 1, 0] * (val * (.75 + .25 * np.cos(np.arange(n) * np.pi))[:, None]) + [0, 0, .015]
    m = sheet(np.array([e, v2]))
    m.uv = np.stack([np.tile(xs, 2), np.repeat([d, d + val], n)], 1)
    F.add(P.both(m), mat)
    F.add(tube(e, .014, 5), mat)


def _stall(S):
    """the market stall against the stairs' flank: its front looks towards the street (-x)"""
    F = Fr(S, (-1.12, PAVE_Y, -11.8), -90)
    r = _rng(61)
    w, d = 2.5, 1.5
    for sx in (-1, 1):                                              # trestles
        for sz in (-1, 1):
            F.add(tube([(sx * .95, 0, sz * .42 + .1), (sx * .95, .80, sz * .10 + .1)], .032, 6), "gt_pole_dk", ink=.007)
        F.add(box(.07, .06, .72, .008), "gt_wood_dk", (sx * .95, .36, .1), ink=0)
    for k, z in enumerate((-.22, .08, .38)):
        _plank(F, (-1.15 + r.uniform(-.04, .04), .845, z), (1.15 + r.uniform(-.04, .04), .845, z), .29, .045, "gt_wood" if k != 1 else "gt_wood_new", seed=k, sagk=.012)
    ph = {(-1, -1): 2.62, (1, -1): 2.62, (-1, 1): 2.12, (1, 1): 2.12}
    for (sx, sz), h in ph.items():
        _pole(F, (sx * 1.2, 0, sz * .70 + .05), (sx * 1.22, h, sz * .72 + .05), .036, .030, seed=int(sx * 3 + sz), ink=.009)
    for sz, h in ((-1, 2.55), (1, 2.05)):
        _pole(F, (-1.36, h, sz * .72 + .05), (1.36, h + .02, sz * .72 + .05), .028, .026, "gt_pole_dk", seed=int(sz + 5), ink=.007)
    _lash(F, [(sx * 1.21, h - .0, sz * .71 + .05) for (sx, sz), h in zip(ph.keys(), (2.55, 2.55, 2.05, 2.05))], "y", .05)
    _awning(F, (0, 0, -.72), 2.9, 1.62, 2.02, 2.60, "gt_awn_a", .10, .17, 11)
    # goods
    basket(F, (-.82, .85, .14), .95, "gt_f_pom", 0, seed=1)
    basket(F, (-.28, .85, .20), .95, "gt_f_fig", 30, seed=2)
    basket(F, (.26, .85, .16), .95, "gt_f_olive", 60, seed=3)
    basket(F, (.82, .85, .20), 1.0, "gt_f_bread", 10, seed=4)
    for k, x in enumerate((-.95, -.62, -.30)):
        pot(F, "jug", (x, .85, -.24), (0, 40 * k, 0), mat=("gt_clay_b", "gt_clay", "gt_clay_p")[k], band="gt_glaze" if k == 0 else None, ink=.006)
    pot(F, "stamnos", (.15, .85, -.22), s=.62, mat="gt_clay_b", band="gt_glaze", ink=.006)
    for k in range(3):                                              # cheeses
        F.add(cyl(.11, .06, .105, 12), "gt_f_cheese", (.62 + .03 * k, .85 + .062 * k, -.22 + .01 * k), (0, 30 * k, 0), ink=.005)
    # strings of onions and a bronze balance on the front pole
    for k, x in enumerate((-.9, -.55, .7)):
        n = 7
        at = [(x + .035 * math.sin(j * 2.4), 2.0 - .075 * j, .78 + .03 * math.cos(j * 2.4)) for j in range(n)]
        F.scatter(sphere(1, 8, 5, .9), "gt_f_onion" if k != 1 else "gt_f_pom", np.array(at), None, .040, r.uniform(.85, 1.15, (n, 1)) * [1, 1, 1])
        F.add(tube([(x, 2.05, .77), (x, 1.45, .78)], .006, 4), "gt_rope")
    bx = .15
    F.add(tube([(bx, 2.05, .77), (bx, 1.80, .77)], .005, 4), "gt_rope")
    F.add(tube([(bx - .26, 1.79, .77), (bx + .26, 1.81, .77)], .009, 6), "gt_bronze", ink=.004)
    for sx in (-1, 1):
        F.add(tube([(bx + sx * .25, 1.80, .77), (bx + sx * .25, 1.56, .77)], .004, 4), "gt_rope")
        F.add(lathe([(.001, 0), (.07, .012), (.085, .03)], 10), "gt_bronze", (bx + sx * .25, 1.53 + sx * .01, .77), ink=.004)
    # under and beside the table
    sack(F, (-.75, 0, .0), 10, .95, 4, seed=21)
    sack(F, (-.25, 0, -.1), 80, .9, -5, seed=22)
    pot(F, "amphora", (.55, .02, -.15), (0, 0, 10), mat="gt_clay_d")
    pot(F, "hydria", (1.55, 0, .55), (0, 30, 0), mat="gt_clay")
    basket(F, (-1.62, 0, .50), 1.1, "gt_f_grape", 0, tall=True, seed=5)
    F.add(box(.5, .30, .4, .012), "gt_wood", (.05, 0, .62), (0, 12, 0), ink=.008)               # a box stool
    S.spot("gt_stall", (-2.6, 0, -11.8), 90)


# ---------------------------------------------------------------- walls with real openings
class Face:
    """one outside wall of a building, from a to b ((x, z) in the building's frame; a is on the left as seen from outside).
    Things are put on it in its own measures: u along the wall, v up, out = metres out of the wall."""

    def __init__(s, F, a, b):
        s.a, s.b = np.asarray(a, float), np.asarray(b, float)
        s.L = float(np.hypot(*(s.b - s.a)))
        s.t = (s.b - s.a) / s.L
        s.n = np.array([-s.t[1], s.t[0]])
        s.F = F.sub((s.a[0], 0, s.a[1]), math.degrees(math.atan2(s.n[0], s.n[1])))
        s.holes = []

    def P(s, u, v, out=0.0):
        return (u, v, out)

    def put(s, m, mat, p=(0, 0, 0), r=(0, 0, 0), ink=0.0, **k):
        s.F.add(m, mat, p, r, ink=ink, **k)

    def wall(s, y0, y1, mat, dado=None, depth=.26, back="gt_dark", top=None, uo=0.0, reveal=None):
        """dado = (material, height). top = (u, v): the point of a gable or of a lean-to's side above y1"""
        us = sorted({0.0, s.L, *[q for h in s.holes for q in h[:2]]})
        vs = sorted({y0, y1, *[q for h in s.holes for q in h[2:4]], *([y0 + dado[1]] if dado else [])})
        us, vs = [u for u in us if -1e-6 <= u <= s.L + 1e-6], [v for v in vs if y0 - 1e-6 <= v <= y1 + 1e-6]
        W, D, R, B = QB(), QB(), QB(), QB()
        for i in range(len(us) - 1):
            for j in range(len(vs) - 1):
                uc, vc = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
                if any(h[0] < uc < h[1] and h[2] < vc < h[3] for h in s.holes):
                    continue
                q = D if dado and vc < y0 + dado[1] else W
                q.quad((us[i], vs[j], 0), (us[i + 1], vs[j], 0), (us[i + 1], vs[j + 1], 0), (us[i], vs[j + 1], 0),
                       [(us[i] + uo, vs[j]), (us[i + 1] + uo, vs[j]), (us[i + 1] + uo, vs[j + 1]), (us[i] + uo, vs[j + 1])])
        if top is not None:
            W.tri((0, y1, 0), (s.L, y1, 0), (top[0], top[1], 0), [(uo, y1), (s.L + uo, y1), (top[0] + uo, top[1])])
        for h in s.holes:
            u0, u1, v0, v1 = h[:4]
            dp = -depth
            R.quad((u0, v0, 0), (u0, v0, dp), (u0, v1, dp), (u0, v1, 0))
            R.quad((u1, v0, dp), (u1, v0, 0), (u1, v1, 0), (u1, v1, dp))
            R.quad((u0, v0, dp), (u0, v0, 0), (u1, v0, 0), (u1, v0, dp))
            R.quad((u0, v1, 0), (u0, v1, dp), (u1, v1, dp), (u1, v1, 0))
            if back:
                B.quad((u0, v0, dp), (u1, v0, dp), (u1, v1, dp), (u0, v1, dp))
        for q, m in ((W, mat), (D, dado[0] if dado else mat), (R, reveal or mat), (B, back)):
            if q.V:
                s.F.add(q.mesh(), m)

    def hole(s, u0, u1, v0, v1):
        s.holes.append((u0, u1, v0, v1))


def _door(fc, u, v0, w=1.05, h=2.1, mat="gt_blue", lod=2, stone=True, seed=1, ajar=0.0):
    """a plank door set back in its opening, with jambs, a lintel and a worn step"""
    r = _rng(seed)
    fc.hole(u - w / 2, u + w / 2, v0, v0 + h)

    def make():
        ink = .007 if lod >= 2 else 0
        n = 5 if lod >= 2 else 1
        bw = w / n
        if ajar:
            fc.put(box(w * .98, h - .02, .045, .006).move((w * .49, 0, 0), (0, ajar, 0)), mat, (u - w / 2, v0 + .01, -.15), ink=ink)
        else:
            for k in range(n):
                fc.put(box(bw - .008, h - .02, .045, .006), mat, (u - w / 2 + bw * (k + .5), v0 + .01, -.15 + .004 * (k % 2)), ink=0)
        if lod >= 2:
            for y in (.38, h - .42):
                fc.put(box(w - .06, .10, .028, .006), "gt_wood_dk", (u, v0 + y, -.115), ink=0)
            st = [(u - w / 2 + bw * (k + .5), v0 + y + .05, -.098) for k in range(n) for y in (.38, h - .42)]
            if not ajar:
                fc.F.scatter(sphere(.016, 6, 4), "gt_bronze", st)
                fc.put(_ring(.055, .010, 10, 4).move((0, 0, 0), (90, 0, 0)), "gt_bronze", (u + w * .28, v0 + 1.02, -.105))
        jm = "gt_block" if stone else "gt_wood_dk"
        if lod >= 1:
            for sx in (-1, 1):
                fc.put(box(.15, h + .02, .30, .012), jm, (u + sx * (w / 2 + .055), v0, -.105), ink=ink)
            fc.put(_jit(box(w + .50, .19, .32, .015), r, .004), jm, (u, v0 + h, -.10), ink=ink)
            fc.put(_jit(box(w + .36, v0 + .02 - .0, .42, .02), r, .005), "gt_block", (u, 0, .05), ink=ink)
    return make


def _shutter(fc, u0, u1, v0, v1, mat, state="open", lod=2, r=None):
    w, h = (u1 - u0) / 2, v1 - v0
    ang = {"open": (176, 176), "ajar": (118, 150), "half": (176, 96), "closed": (2, 2)}[state]
    out = .028 if state != "closed" else -.06
    for sx, hu, a in ((1, u0, ang[0]), (-1, u1, ang[1])):
        a = a + (r.uniform(-5, 5) if r is not None and 10 < a < 170 else 0)
        m = box(w - .012, h - .02, .034, .006).move((sx * w / 2, 0, 0))
        if lod >= 2:
            for y in (.12, h - .22):
                m = m + box(w - .06, .07, .022, .004).move((sx * w / 2, y, -.026))
                m = m + box(w - .06, .07, .022, .004).move((sx * w / 2, y, .026))
        fc.put(m.move((0, 0, 0), (0, -sx * a, 0)), mat, (hu, v0 + .01, out), ink=.006 if lod >= 2 else 0)


def _window(fc, u, v0, w=.8, h=1.1, shut="gt_blue", state="open", lod=2, bars=False, sill=True, seed=1):
    r = _rng(seed)
    fc.hole(u - w / 2, u + w / 2, v0, v0 + h)

    def make():
        ink = .006 if lod >= 2 else 0
        if sill and lod >= 1:
            fc.put(_jit(box(w + .22, .07, .36, .012), r, .004), "gt_block", (u, v0 - .07, -.08), ink=ink)
        if lod >= 1:
            fc.put(box(w + .26, .11, .16, .01), "gt_wood_dk", (u, v0 + h, -.04), ink=ink)
        if bars and lod >= 2:
            for x in np.linspace(-w / 2, w / 2, 5)[1:-1]:
                fc.put(tube([(u + x, v0, -.12), (u + x, v0 + h, -.12)], .017, 5), "gt_wood_dk")
            fc.put(tube([(u - w / 2, v0 + h * .5, -.12), (u + w / 2, v0 + h * .5, -.12)], .015, 5), "gt_wood_dk")
        if shut and lod >= 1:
            _shutter(fc, u - w / 2, u + w / 2, v0, v0 + h, shut, state, lod, r)
    return make


# ---------------------------------------------------------------- roofs of real tiles
def _tile(seg=4, L=.66, r0=.088, r1=.068):
    """one round cover tile lying along -z (its upper end), open side down, with its lower end closed"""
    a = np.linspace(0, np.pi, seg + 1)
    V = np.vstack([np.stack([r0 * np.cos(a), r0 * np.sin(a) * 1.05, 0 * a], 1), np.stack([r1 * np.cos(a), r1 * np.sin(a) * 1.05 + .012, 0 * a - L], 1), [[0, 0, 0]]])
    N = np.vstack([np.stack([np.cos(a), np.sin(a), 0 * a + .12], 1)] * 2 + [[[0, 0, 1]]])
    I = []
    for k in range(seg):
        I += [[k, seg + 1 + k, seg + 2 + k], [k, seg + 2 + k, k + 1]]
    m = Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True), np.vstack([np.stack([a * .1, 0 * a], 1), np.stack([a * .1, 0 * a + L], 1), [[0, 0]]]))
    c = np.vstack([[[0, 0, 0]], V[:seg + 1]])
    cap = Mesh(c, [[0, 1 + k, 2 + k] for k in range(seg)], np.tile([0, 0, 1.0], (seg + 2, 1)), np.zeros((seg + 2, 2)))
    return m + cap


_TILES = {}


def _tilem(lod):
    if lod not in _TILES:
        _TILES[lod] = _tile(4 if lod >= 2 else 2)
    return _TILES[lod]


ROOFS = (((1, 1, 1), "gt_pan"), ((1.07, 1.03, .88), "gt_pan_b"), ((.84, .82, .78), "gt_pan_c"), ((.95, .98, .95), "gt_pan"), ((1.0, .9, .82), "gt_pan_c"))    # tints of the cover tiles and the pans under them


def _roof_plane(F, x0, x1, ye, ze, yt, zt, lod=2, seed=1, tint=(1, 1, 1), under=True, far="gt_tile_far", pan="gt_pan"):
    """one slope in F's frame: the eave runs along x at (ye, ze), the top edge lies at (yt, zt) with zt < ze"""
    r = _rng(seed)
    dz, dy = ze - zt, yt - ye
    Ls = math.hypot(dz, dy)
    p = math.degrees(math.atan2(dy, dz))
    up, nr = np.array([0, dy / Ls, -dz / Ls]), np.array([0, dz / Ls, dy / Ls])
    xs = np.arange(x0 + .16, x1 - .04, .42)
    q = QB()
    u0 = -(.16 if lod >= 1 else 0)
    q.quad((x0, ye, ze), (x1, ye, ze), (x1, yt, zt), (x0, yt, zt), [(u0, 0), (x1 - x0 + u0, 0), (x1 - x0 + u0, Ls * 1.05), (u0, Ls * 1.05)])
    F.add(q.mesh(), pan if lod >= 1 else far)
    if under:
        q = QB()
        o = -nr * .075
        q.quad((x1, ye + o[1], ze + o[2]), (x0, ye + o[1], ze + o[2]), (x0, yt + o[1], zt + o[2]), (x1, yt + o[1], zt + o[2]))
        for xa, xb in ((x0, x0), (x1, x1)):                                # the two verges
            pts = [(xa, ye, ze), (xa, yt, zt), (xa, yt + o[1], zt + o[2]), (xa, ye + o[1], ze + o[2])]
            q.quad(*(pts if xa == x0 else pts[::-1]))
        q.quad((x0, ye + o[1], ze + o[2]), (x1, ye + o[1], ze + o[2]), (x1, ye, ze), (x0, ye, ze))
        F.add(q.mesh(), "gt_wood_dk")
    if lod < 1:
        return
    nt = max(1, int(round(Ls / .60)))
    tl = Ls / nt
    X, I = np.meshgrid(xs, np.arange(nt))
    X, I = X.ravel(), I.ravel()
    at = np.stack([X, ye + up[1] * I * tl + nr[1] * .012, ze + up[2] * I * tl + nr[2] * .012], 1)
    col = r.uniform(.74, 1.20, (len(X), 1)) * (1 + r.uniform(-.05, .05, (len(X), 3))) * np.asarray(tint)
    col[r.random(len(X)) < .05] *= [1.15, 1.12, .95]                      # a few pale new ones
    col[r.random(len(X)) < .05] *= [.70, .72, .72]
    F.scatter(_tilem(lod), "gt_tile", at, np.tile([p, 0, 0], (len(X), 1)), np.tile([1, 1, tl / .60], (len(X), 1)), col)
    if lod >= 2:
        ant = extrude([(-.085, 0), (.085, 0), (.085, .07), (.05, .115), (0, .135), (-.05, .115), (-.085, .07)], .035)
        F.scatter(ant, "gt_tile", np.stack([xs, 0 * xs + ye - .02, 0 * xs + ze + .012], 1), None, 1.0, r.uniform(.8, 1.15, (len(xs), 1)) * [1, 1, 1])
        raf = box(.075, .085, .40, .008)
        F.scatter(raf, "gt_wood_dk", np.stack([xs[:-1] + .21, 0 * xs[:-1] + ye - .185, 0 * xs[:-1] + ze - .16], 1), np.tile([p, 0, 0], (len(xs) - 1, 1)))
        F.add(box(x1 - x0, .085, .045, .008), "gt_wood_dk", ((x0 + x1) / 2, ye - .10, ze - .045))


def _ridge(F, x0, x1, y, lod, seed=1):
    r = _rng(seed)
    n = max(1, int(round((x1 - x0) / .6)))
    tl = (x1 - x0) / n
    at = [(x0 + tl * (k + 1), y + .02, 0) for k in range(n)]
    F.scatter(_tilem(max(lod, 1)), "gt_tile" if lod >= 1 else "gt_tile", np.array(at), np.tile([0, 90, 0], (n, 1)), np.tile([1.5, 1.35, tl / .60], (n, 1)), r.uniform(.78, 1.15, (n, 1)) * [1, 1, 1])


def _roof_gable(F, w, d, y, pitch=17.0, over=.42, og=.24, lod=2, seed=1, tint=(1, 1, 1), pan="gt_pan"):
    """two slopes, ridge along the frame's x; returns the height of the ridge above y"""
    tp = math.tan(math.radians(pitch))
    yr, ye = y + d / 2 * tp, y - over * tp
    for k, yaw in enumerate((0, 180)):
        _roof_plane(F.sub((0, 0, 0), yaw), -w / 2 - og, w / 2 + og, ye, d / 2 + over, yr, 0, lod, seed * 7 + k, tint, pan=pan)
    _ridge(F, -w / 2 - og, w / 2 + og, yr, lod, seed)
    return d / 2 * tp


# ---------------------------------------------------------------- houses
class House:
    """a plastered town house in its own frame: front towards +z, w along x, d deep. Openings first, then walls(), then a roof."""

    def __init__(s, S, at, yaw, w, d, h, wall="gt_pl_w", lod=2, seed=1, dado=None, plinth="gt_ashlar"):
        s.S, s.w, s.d, s.h, s.wall, s.lod, s.dado, s.plinth = S, w, d, h, wall, lod, dado, plinth
        s.F = Fr(S, at, yaw, ink=lod >= 2)
        s.r = _rng(seed)
        s.seed = seed
        a, b = w / 2, d / 2
        s.f = dict(front=Face(s.F, (-a, b), (a, b)), right=Face(s.F, (a, b), (a, -b)), back=Face(s.F, (a, -b), (-a, -b)), left=Face(s.F, (-a, -b), (-a, b)))
        s.todo = []

    def door(s, face, u, v0=.20, **k):
        s.todo.append(_door(s.f[face], u, v0, lod=s.lod, seed=s.seed + len(s.todo), **k))

    def window(s, face, u, v0, **k):
        s.todo.append(_window(s.f[face], u, v0, lod=s.lod, seed=s.seed + len(s.todo), **k))

    def walls(s, tops=None, heights=None):
        tops, heights = tops or {}, heights or {}
        for k, fc in s.f.items():
            fc.wall(0, heights.get(k, s.h), s.wall, s.dado, top=tops.get(k), uo=s.r.uniform(0, 4))
        for f in s.todo:
            f()
        if s.plinth and s.lod >= 1:                                    # a stone foot that stands out
            for k, fc in s.f.items():
                q = QB()
                us = sorted({0.0, fc.L, *[v for h in fc.holes if h[2] < .3 for v in h[:2]]})
                for i in range(len(us) - 1):
                    if any(h[0] <= (us[i] + us[i + 1]) / 2 <= h[1] and h[2] < .3 for h in fc.holes):
                        continue
                    a, b = us[i] - (.05 if i == 0 else 0), us[i + 1] + (.05 if i == len(us) - 2 else 0)
                    q.quad((a, 0, .05), (b, 0, .05), (b, .34, .05), (a, .34, .05), [(a, 0), (b, 0), (b, .34), (a, .34)])
                    q.quad((a, .34, .05), (b, .34, .05), (b, .40, 0), (a, .40, 0))
                if q.V:
                    fc.F.add(q.mesh(), s.plinth)

    def gable(s, pitch=17.0, axis="x", over=.42, tint=None):
        """tiled roof with two slopes. Call INSTEAD of walls(): it gives the two gable walls their points."""
        tp = math.tan(math.radians(pitch))
        tint, pan = ROOFS[s.seed % len(ROOFS)] if tint is None else (tint, "gt_pan")
        if axis == "x":
            s.walls({"left": (s.d / 2, s.h + s.d / 2 * tp), "right": (s.d / 2, s.h + s.d / 2 * tp)})
            _roof_gable(s.F, s.w, s.d, s.h, pitch, over, .24, s.lod, s.seed, tint, pan)
            return s.h + s.d / 2 * tp
        s.walls({"front": (s.w / 2, s.h + s.w / 2 * tp), "back": (s.w / 2, s.h + s.w / 2 * tp)})
        _roof_gable(s.F.sub((0, 0, 0), 90), s.d, s.w, s.h, pitch, over, .24, s.lod, s.seed, tint, pan)
        return s.h + s.w / 2 * tp

    def shed(s, pitch=13.0, over=.45, tint=None):
        """one slope falling towards the front"""
        tp = math.tan(math.radians(pitch))
        tint, pan = ROOFS[s.seed % len(ROOFS)] if tint is None else (tint, "gt_pan")
        hb = s.h + s.d * tp
        s.walls({"right": (s.d, hb), "left": (0, hb)}, {"back": hb})
        _roof_plane(s.F, -s.w / 2 - .24, s.w / 2 + .24, s.h - over * tp, s.d / 2 + over, hb + .10 * tp, -s.d / 2 - .10, s.lod, s.seed, tint, pan=pan)
        return hb

    def flat(s, par=.55, stuff=True):
        """flat earth roof behind a parapet"""
        s.walls()
        F, w, d, h, lod = s.F, s.w, s.d, s.h, s.lod
        ink = .008 if lod >= 2 else 0
        F.add(box(w + .16, .16, d + .16, .02), "gt_block", (0, h - .02, 0), ink=ink)
        t = .24
        for sx in (-1, 1):
            F.add(box(t, par, d, .02), s.wall, (sx * (w / 2 - t / 2), h + .14, 0))
            F.add(box(w - 2 * t, par, t, .02), s.wall, (0, h + .14, sx * (d / 2 - t / 2)))
        if lod >= 1:
            for sx in (-1, 1):
                F.add(box(t + .08, .06, d + .08, .012), "gt_block", (sx * (w / 2 - t / 2), h + .14 + par, 0), ink=ink)
                F.add(box(w - 2 * t - .0, .06, t + .08, .012), "gt_block", (0, h + .14 + par, sx * (d / 2 - t / 2)), ink=ink)
            F.add(tube([(w * .3, h + .10, d / 2 - .1), (w * .3, h + .06, d / 2 + .32)], .05, 6), "gt_clay_d")    # the rain spout
        m = sheet(np.array([[(-w / 2 + t, h + .15, -d / 2 + t), (-w / 2 + t, h + .15, d / 2 - t)], [(w / 2 - t, h + .15, -d / 2 + t), (w / 2 - t, h + .15, d / 2 - t)]])).outward((0, -99, 0))
        m.uv = m.v[:, [0, 2]]
        F.add(m, "gt_earth")
        return h + .14 + par


def _balcony(fc, u, y, w=2.2, dep=.85, lod=2, mat="gt_wood_dk", seed=1):
    """a timber balcony on beams that come out of the wall, with a railing of crossed laths"""
    r = _rng(seed)
    ink = .007 if lod >= 2 else 0
    for x in np.linspace(-w / 2 + .12, w / 2 - .12, 4 if lod >= 2 else 2):
        fc.put(box(.10, .13, dep + .25, .01), mat, (u + x, y - .21, dep / 2 - .10), ink=ink)
        if lod >= 2:
            fc.put(tube([(u + x, y - .22, dep * .7), (u + x, y - .75, .02)], .032, 5), mat)
    n = 5 if lod >= 2 else 1
    for k in range(n):
        dz = dep / n
        fc.put(box(w, .045, dz - .012, .006), "gt_wood", (u, y - .08, dz * (k + .5) + .01), ink=0)
    for x in (-w / 2 + .04, w / 2 - .04, 0):
        fc.put(box(.07, .95, .07, .008), mat, (u + x, y - .04, dep - .04), ink=ink)
    for x in (-w / 2 + .04, w / 2 - .04):
        fc.put(box(.06, .06, dep, .008), mat, (u + x, y + .86, dep / 2), ink=ink)
        fc.put(box(.045, .045, dep, .006), mat, (u + x, y + .40, dep / 2))
    fc.put(box(w + .08, .07, .08, .008), mat, (u, y + .88, dep - .04), ink=ink)
    fc.put(box(w, .05, .05, .006), mat, (u, y + .08, dep - .04))
    if lod >= 2:
        for sx in (-1, 1):
            a = u + sx * (w / 4)
            for q in (-1, 1):
                fc.put(tube([(a - q * w / 4 + q * .05, y + .12, dep - .04), (a + q * w / 4 - q * .05, y + .86, dep - .04)], .018, 4), mat)


def _steps(F, n, w=.95, rise=.2, run=.28, mat="gt_ashlar", lod=2, seed=1, rail=True):
    """a small solid stair in F's frame: it starts at the origin, climbs towards -z and stands against a wall on its +x side"""
    q = QB()
    r = _rng(seed)
    for k in range(n):
        za, zb, y = -run * k, -run * (k + 1), rise * (k + 1)
        q.quad((-w, 0, zb), (-w, 0, za), (-w, y, za), (-w, y, zb), [(-zb, 0), (-za, 0), (-za, y), (-zb, y)])
        q.quad((-w, y - rise, za), (0, y - rise, za), (0, y, za), (-w, y, za))
        q.quad((-w, y, za), (0, y, za), (0, y, zb), (-w, y, zb))
    F.add(q.mesh(), mat)
    if lod >= 2:
        tr = [_slab(90 + k, th=.05, bevel=.012) for k in range(3)]
        for j in range(3):
            ks = np.arange(j, n, 3)
            F.scatter(tr[j], "gt_lime", np.stack([0 * ks - w / 2 - .01, rise * (ks + 1) + .012, -run * ks - run / 2 + .012], 1), None, np.tile([w + .03, 1, run + .03], (len(ks), 1)), r.uniform(.84, 1.1, (len(ks), 1)) * [1, 1, .97])
    return rise * n, -run * n


def _yardwall(S, a, b, h=2.3, mat="gt_pl_s", lod=1, seed=1, gate=None):
    """a plastered yard wall from a to b (x, z) with a coping of tiles; gate = (metres along, width, door material)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    Lw = float(np.hypot(*(b - a)))
    yaw = math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0]))
    F = Fr(S, ((a[0] + b[0]) / 2, .0, (a[1] + b[1]) / 2), yaw, ink=lod >= 2)
    t = .34
    f1, f2 = Face(F, (-Lw / 2, t / 2), (Lw / 2, t / 2)), Face(F, (Lw / 2, -t / 2), (-Lw / 2, -t / 2))
    todo = []
    if gate:
        g, gw, gm = gate
        todo.append(_door(f1, g, .12, gw, 2.05, gm, lod, True, seed))
        f2.hole(Lw - g - gw / 2, Lw - g + gw / 2, .12, 2.17)
    f1.wall(0, h, mat, depth=t / 2 + .0, back=None, uo=seed)
    f2.wall(0, h, mat, depth=t / 2, back=None, uo=seed + 3)
    for f in todo:
        f()
    for sx in (-1, 1):
        F.add(box(t, h, .02, 0), mat, (sx * Lw / 2, 0, 0), (0, 90, 0))
    _roof_gable(F, Lw - .3, t, h, 24, .14, .15, min(lod, 1), seed)
    if gate and lod >= 1:                                                 # a small tiled roof over the gate
        G = F.sub((gate[0] - Lw / 2, 0, 0))
        _roof_gable(G, gate[1] + .7, t + .5, h + .25, 22, .2, .12, lod, seed + 5)
        for sx in (-1, 1):
            G.add(box(.16, h + .25, t + .12, .012), "gt_block", (sx * (gate[1] / 2 + .2), 0, 0), ink=.008)
    return F


# ---------------------------------------------------------------- plants
def cypress(S, at, h=8.0, seed=1, lod=2):
    """a cypress: a dense dark flame with small upright sprays all over it. About 6,500 triangles near (lod 2), 2,400 at lod 1, 900 at lod 0"""
    r = _rng(seed)
    x, y, z = at
    S.add(tube([(x, y - .1, z), (x + .006 * h, y + h * .14, z)], [h * .022, h * .016], 6), "gt_bark")
    prof = [(.001, .07), (.060, .11), (.088, .28), (.080, .52), (.052, .78), (.020, .93), (.001, 1.0)]
    lean = r.normal(0, .012, 2) * h
    core = lathe(prof, 8)
    cv = core.v * h
    cv[:, 0] += lean[0] * (cv[:, 1] / h) ** 2
    cv[:, 2] += lean[1] * (cv[:, 1] / h) ** 2
    S.add(_jit(Mesh(cv, core.i), r, h * .006), "gt_cyp_d", (x, y, z))
    n = {2: 10, 1: 6, 0: 3}[lod]
    cnt = {2: 48, 1: 30, 0: 22}[lod]
    size = h * {2: .034, 1: .046, 0: .070}[lod]
    ys, rs = [q[1] for q in prof], [q[0] for q in prof]
    for k in range(n):
        t = .10 + .86 * (k + .5) / n
        R = h * float(np.interp(t, ys, rs)) * 1.03 + size * .15
        hy = h * .86 / n * .70
        L.spray(S, (x + lean[0] * t * t, y + h * t, z + lean[1] * t * t), R, cnt, size, seed * 17 + k, ("gt_cyp_d", "gt_cyp_m", "gt_cyp_l"), squash=hy / R, down=-.75)


def olive(S, at, h=4.2, seed=1, lod=2):
    """an old olive: a short gnarled trunk that parts into three boughs, a loose silver-green crown with sky between the clumps.
    About 6,500 triangles near (lod 2), 2,000 at lod 1, 700 at lod 0"""
    r = _rng(seed)
    x, y, z = at
    ink = dict(ink=.010, **NK) if lod >= 2 else {}
    t = np.linspace(0, 1, 7)
    ph = r.uniform(0, 6)
    tp = np.stack([x + h * .030 * np.sin(t * 4 + ph) * t, y - .1 + h * .34 * t, z + h * .030 * np.cos(t * 3 + ph) * t], 1)
    S.add(tube(tp, h * np.interp(t, [0, .12, .5, 1], [.075, .052, .045, .040]) * (1 + .12 * np.sin(t * 19 + ph)), 8 if lod else 5), "gt_bark", **ink)
    top = tp[-1]
    nb = 3 if lod else 2
    per = {2: 4, 1: 2, 0: 2}[lod]
    cnt = {2: 40, 1: 22, 0: 12}[lod]
    size = h * {2: .036, 1: .050, 0: .075}[lod]
    for j in range(nb):
        a = j * 6.283 / nb + seed * 1.3 + r.uniform(-.3, .3)
        reach, rise = h * r.uniform(.22, .32), h * r.uniform(.30, .42)
        d = np.array([math.cos(a), 0, math.sin(a)])
        side = np.array([-d[2], 0, d[0]])
        q = np.linspace(0, 1, 5)
        bp = top - [0, h * .03, 0] + d * (reach * q ** 1.4)[:, None] + np.array([0, 1.0, 0]) * (rise * q ** .8)[:, None] + side * (h * .03 * np.sin(q * 3.1))[:, None]
        S.add(tube(bp, h * np.interp(q, [0, 1], [.034, .010]), 6 if lod else 4), "gt_bark", **(ink if lod >= 2 else {}))
        for m in range(per):
            c = bp[-1] + d * h * r.uniform(-.10, .14) + side * h * r.uniform(-.17, .17) + [0, h * r.uniform(-.06, .12), 0]
            if lod >= 2:
                S.add(tube([bp[3], (bp[3] + c) / 2 + [0, h * .02, 0], c], [h * .010, h * .006, h * .004], 4), "gt_bark")
            L.spray(S, c, h * r.uniform(.11, .15), cnt, size, seed * 13 + j * 7 + m, ("gt_ol_d", "gt_ol_m", "gt_ol_l"), squash=.70)
    L.spray(S, top + [0, h * .42, 0], h * .14, cnt, size, seed * 13 + 99, ("gt_ol_d", "gt_ol_m", "gt_ol_l"), squash=.6)


def vine(S, path, seed=1, R=.30, cnt=18, step=.55, trunk=.022):
    """a climbing vine along a list of points: a knotty stem and leaves in sprays"""
    r = _rng(seed)
    p = np.asarray(path, float)
    S.add(tube(p + r.normal(0, .012, p.shape), trunk, 5), "gt_bark")
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for k, s_ in enumerate(np.arange(step * .5, d[-1], step)):
        c = [np.interp(s_, d, p[:, j]) for j in range(3)]
        L.spray(S, np.array(c) + r.normal(0, .06, 3), R * r.uniform(.8, 1.2), cnt, R * .42, seed * 11 + k, ("gt_vn_d", "gt_vn_m", "gt_vn_l"), squash=.55, down=.3)


def pergola(S, F, x0, x1, z0, z1, y0, hgt=2.25, seed=1, lod=2):
    """posts and poles with a vine over them, in F's frame"""
    r = _rng(seed)
    ink = .008 if lod >= 2 else 0
    for x in (x0, x1):
        for z in (z0, z1):
            _pole(F, (x, y0, z), (x, y0 + hgt, z), .045, .04, "gt_pole_dk", ink, seed=int(abs(x * 7 + z * 3)))
        _pole(F, (x, y0 + hgt, z0 - .25), (x, y0 + hgt + .02, z1 + .25), .035, .03, "gt_pole_dk", ink, seed=int(abs(x * 5)))
    for x in np.linspace(x0 - .2, x1 + .2, max(3, int((x1 - x0) / .55))):
        _pole(F, (x, y0 + hgt + .06, z0 - .3), (x, y0 + hgt + .07, z1 + .3), .022, .02, "gt_pole", 0, seed=int(abs(x * 31)))
    a, b = F.pt((x0, y0, z1)), F.pt((x0, y0 + hgt, z1))
    path = [a, (a + b) / 2 + [.05, 0, .04], b]
    for k in range(5):
        path.append(F.pt((x0 + (x1 - x0) * (k + 1) / 5, y0 + hgt + .14, z1 + (z0 - z1) * ((k % 2) * .6 + .2))))
    vine(S, path, seed, .34 if lod else .5, 16 if lod >= 2 else 10, .50 if lod >= 2 else .9)


# ---------------------------------------------------------------- cloth on lines and poles
def _hang(S, a, b, w, drop, mat, seed=1, back=.35):
    """a cloth folded over a line: its top edge runs from a to b (world points), it hangs `drop` down in front and a little behind"""
    r = _rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    nx = np.array([-t[2], 0, t[0]])
    nx /= np.linalg.norm(nx) + 1e-9
    n = 9
    q = np.linspace(0, 1, n)
    base = a + (b - a) * q[:, None]
    rows, uv = [], []
    ph = r.uniform(0, 6)
    for v, off in ((-back, -.030), (-.06, -.018), (0, 0), (.06, .018), (.3, .03), (.6, .034), (1.0, .036)):
        f = .05 * min(1, abs(v) * 2.5) * np.sin(q * (9 + w * 4) + ph + v * 1.5)
        rows.append(base + nx * (off + f)[:, None] - np.array([0, 1.0, 0]) * (abs(v) * drop) + np.array([0, .008, 0]))
        uv.append(np.stack([q * w, np.full(n, abs(v))], 1))
    m = sheet(np.array(rows))
    m.uv = np.array(uv).reshape(-1, 2)
    S.add(m, mat)


def washing(S, a, b, seed=1, sagk=.22, cols="wyrbgw", big=True):
    """a line from a to b (world points) with cloths of home-dyed linen and wool on it"""
    r = _rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    Lw = float(np.linalg.norm(b - a))
    line = sag(a, b, sagk, 14)
    S.add(tube(line, .008, 4, False), "gt_rope")
    s = .35
    k = 0
    while s < Lw - .9:
        w = float(r.uniform(.55, 1.5 if big else .9))
        if s + w > Lw - .3:
            break
        p0 = np.array([np.interp(s / Lw, np.linspace(0, 1, 14), line[:, j]) for j in range(3)])
        p1 = np.array([np.interp((s + w) / Lw, np.linspace(0, 1, 14), line[:, j]) for j in range(3)])
        _hang(S, p0, p1, w, float(r.uniform(.55, 1.25)), "gt_cl_" + cols[(k + seed) % len(cols)], seed * 9 + k, back=r.uniform(.2, .5))
        s += w + r.uniform(.12, .5)
        k += 1


def drying_pole(fc, u, v, Lp=1.7, cols="yw", seed=1):
    """a pole that sticks out of a wall under a window, with cloth over it"""
    S = fc.F.S
    r = _rng(seed)
    a, b = fc.F.pt((u, v, -.05)), fc.F.pt((u, v + .10, Lp))
    S.add(tube([a, b], .020, 5), "gt_pole")
    s = .25
    for k, c in enumerate(cols):
        w = float(r.uniform(.45, .7))
        if s + w > Lp:
            break
        _hang(S, a + (b - a) * (s / Lp), a + (b - a) * ((s + w) / Lp), w, float(r.uniform(.6, 1.1)), "gt_cl_" + c, seed * 5 + k, back=.3)
        s += w + .08


# ---------------------------------------------------------------- pigeons
def pigeon(S, name, at, yaw=0, peck=False, seed=1):
    """a town pigeon standing on its node (the node is at its feet)"""
    S.node(name, at, (0, yaw, 0))
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), ink=0.0: S.add(m, mat, p, r, node=name, ink=ink, **(NK if ink else {}))
    tilt = -38 if peck else 0
    body = sphere(1, 8, 5)
    bm = Mesh(body.v * [.105, .068, .066], body.i)
    A(bm.move((0, 0, 0), (0, 0, tilt * .5)), "gt_pig", (0, .105, 0), ink=.006)
    hx_, hy = (.10, .175) if not peck else (.125, .075)
    A(sphere(.040, 7, 4), "gt_pig_d", (hx_, hy, 0), ink=.005)
    A(_ring(.036, .012, 7, 3).move((0, 0, 0), (0, 0, 60 + tilt)), "gt_pig_n", (hx_ - .028, hy - .032, 0))
    A(lathe([(.012, 0), (.001, .035)], 5).move((0, 0, 0), (0, 0, -90 + tilt)), "gt_beak", (hx_ + .034, hy - .004, 0))
    for sz in (-1, 1):
        A(Mesh(body.v * [.085, .034, .022], body.i).move((0, 0, 0), (0, sz * -8, tilt * .5 - 6)), "gt_pig_d", (-.025, .118, sz * .058))
        A(sphere(.007, 4, 2), "gt_dark", (hx_ + .020, hy + .012, sz * .030))
        A(tube([(.0, .07, sz * .025), (.005, .0, sz * .028), (.03, .0, sz * .03)], .006, 4), "gt_beak")
    tl = sheet(np.array([[(-.09, .10, -.03), (-.09, .10, .03)], [(-.20, .085 + (.04 if peck else 0), -.045), (-.20, .085 + (.04 if peck else 0), .045)]]))
    A(P.both(tl), "gt_pig_d")
    A(Mesh(body.v * [.03, .012, .05], body.i), "gt_pig_w", (-.03, .135, 0))


# ---------------------------------------------------------------- columns, the stoa, the fountain house, the temple
def column(h, r0, r1=None, flutes=16, lod=2, cap=True):
    """a Doric column standing on y = 0: fluted shaft with a swelling, a spreading cushion and a square slab on top. Returns a list of (mesh, material)"""
    r1 = r1 or r0 * .80
    hs = h * (.90 if cap else 1.0)
    rings = 5 if lod >= 2 else 3
    t = np.linspace(0, 1, rings)
    rr = r0 + (r1 - r0) * t + .02 * r0 * np.sin(np.pi * t)
    if lod >= 2:
        n = flutes * 2
        a = np.arange(n + 1) * 2 * np.pi / n
        k = np.where(np.arange(n + 1) % 2 == 0, 1.0, .925)
    else:
        n = 12 if lod else 8
        a = np.arange(n + 1) * 2 * np.pi / n
        k = np.ones(n + 1)
    V = np.array([np.stack([np.cos(a) * q * k, np.full(n + 1, y), -np.sin(a) * q * k], 1) for q, y in zip(rr, t * hs)])
    m = sheet(V)
    m.uv = np.stack([np.tile(a * r0, rings), np.repeat(t * hs, n + 1)], 1)
    out = [(m.flat() if lod >= 2 else m, "gt_marble")]
    if cap:
        e = lathe([(r1 * .98, hs - .02), (r1 * 1.02, hs), (r1 * 1.30, hs + (h - hs) * .42), (r1 * 1.50, hs + (h - hs) * .55), (r1 * 1.50, hs + (h - hs) * .58)], 16 if lod >= 2 else 8)
        out.append((e, "gt_marble"))
        out.append((box(r1 * 3.15, (h - hs) * .42, r1 * 3.15, .012).move((0, hs + (h - hs) * .58, 0)), "gt_marble"))
    return out


def _colonnade(F, pts, h, r0, lod=2, ink=.010):
    parts = column(h, r0, lod=lod)
    for m, mat in parts:
        F.add(many(m, [(p, (0, 0, 0), 1.0) for p in pts]), mat, ink=ink if lod >= 2 else 0)


def _entablature(F, x0, x1, y, z, dep=.62, lod=2, tri_step=None, back=False):
    """beam, a frieze with blue three-slit blocks, and a cornice that stands out; along x at z (its middle)"""
    w = x1 - x0
    c = (x0 + x1) / 2
    ink = .009 if lod >= 2 else 0
    F.add(box(w, .40, dep, .012), "gt_marble", (c, y, z), ink=ink)
    F.add(box(w + .04, .05, dep + .05, .008), "gt_paint_r", (c, y + .40, z))
    F.add(box(w, .40, dep - .04, .012), "gt_marble", (c, y + .45, z), ink=0)
    if tri_step:
        n = max(2, int(round(w / tri_step)) + 1)
        tg = box(.30, .40, .04, .006)
        if lod >= 2:
            for sx in (-.085, .085):
                tg = tg + box(.03, .34, .02, .003).move((sx, .03, .02))
        sp = [((x, y + .45, z + sz * (dep / 2 - .01)), (0, 0, 0), 1.0) for x in np.linspace(x0 + .17, x1 - .17, n) for sz in ((1, -1) if back else (1,))]
        F.add(many(tg, sp), "gt_paint_b")
    F.add(box(w + .30, .14, dep + .34, .015), "gt_marble", (c, y + .85, z), ink=ink)
    return y + .99


def _stoa(S):
    """the colonnade along the street: ten fluted columns, a deep shaded walk, shop doors in the back wall, a tiled roof"""
    w, d = 22.2, 5.6
    zc = -30.1
    F = Fr(S, (-7.27, 0, zc), 90)                                   # the lower step ends at x = -3.9, the columns stand at x = -4.89
    r = _rng(71)
    for k, (o, y) in enumerate(((.42, 0), (0, .17))):                # two steps all round the front
        F.add(box(w + .5 + 2 * o, .17, d + .3 + 2 * o, .02), "gt_marble", (0, y, 0), ink=.008)
    fy = .34
    cols = [(x, fy, d / 2 - .42) for x in np.linspace(-w / 2 + .5, w / 2 - .5, 10)]
    ch = 4.3
    _colonnade(F, cols, ch, .30, 2, ink=0)
    top = _entablature(F, -w / 2 + .12, w / 2 - .12, fy + ch, d / 2 - .42, .62, 1, 1.178)
    # back and end walls with shop doors, a painted base band inside
    H = House(S, F.pt((0, fy, -d / 2 + 1.0)), 90, w, 2.0, ch + .85, "gt_pl_w", 1, 72, ("gt_dado_r", 1.25), plinth=None)
    for k, u in enumerate(np.linspace(2.4, w - 2.4, 5)):
        H.door("front", u, .02, w=1.25, h=2.35, mat=("gt_blue", "gt_ox", "gt_green", "gt_wood_dk", "gt_blue")[k], ajar=(0, -38, 0, 0, 0)[k])
        H.window("front", u + 1.9 if k < 4 else u - 1.9, 2.55, w=.7, h=.6, shut=None, bars=True)
    H.walls()
    for x in np.linspace(-w / 2 + .5, w / 2 - .5, 10):               # ceiling beams from each column to the wall
        F.add(box(.20, .26, d - 1.6, .012), "gt_wood_dk", (x, fy + ch + .12, .35))
    # roof: one long slope to the street and a short one to the back
    yt = fy + ch + .85
    _roof_gable(F.sub((0, 0, -.15)), w + .5, d + .5, yt + .12, 15, .40, .26, 1, 73)
    for sx in (-1, 1):                                              # the gable ends are closed with boards
        q = QB()
        hh = (d + .5) / 2 * math.tan(math.radians(15))
        pts = [(sx * (w / 2 + .1), yt + .12, -d / 2 - .4), (sx * (w / 2 + .1), yt + .12, d / 2 + .1), (sx * (w / 2 + .1), yt + .12 + hh, -.15)]
        q.tri(*(pts if sx < 0 else pts[::-1]))
        F.add(q.mesh(), "gt_pl_w")
        F.add(box(.5, .85, d - .9, .012), "gt_marble", (sx * (w / 2 - .13), fy + ch, -.25))
    # life under the roof: a bench, jars, sacks, a trader's table, hanging baskets
    for k, x in enumerate((-8.4, -1.2, 5.6)):
        F.add(_jit(box(1.9, .12, .46, .02), _rng(700 + k), .005), "gt_marble", (x, fy + .40, -.45), ink=.008)
        for sx in (-.7, .7):
            F.add(_jit(box(.22, .40, .40, .02), _rng(710 + k), .005), "gt_block", (x + sx, fy, -.45), ink=.007)
    G = Fr(S, F.pt((0, fy, 0)), 90)
    pot(G, "pithos", (-5.2, 0, -.25), (0, 20, 0), mat="gt_clay_d", ink=.010)
    pot(G, "amphora", (-4.5, .02, -.52), (0, 0, 0), mat="gt_clay", ink=.008)
    pot(G, "amphora", (-4.15, .02, -.50), (0, 90, 0), mat="gt_clay_p", ink=.008)
    pot(G, "hydria", (3.3, 0, -.3), (0, 60, 0), mat="gt_clay_b", band="gt_glaze")
    sack(G, (9.0, 0, -.3), 30, 1.0, 5, seed=31)
    sack(G, (9.5, 0, .1), 100, .95, -6, seed=32)
    basket(G, (8.3, 0, .2), 1.0, "gt_f_grape", 0, seed=33)
    basket(G, (1.9, 0, -.2), 1.0, "gt_f_bread", 0, seed=34)
    for k, x in enumerate((-9.7, -2.9, 2.2, 7.4)):                    # cloth hung between the columns against the sun
        if k % 2 == 0:
            a, b = F.pt((cols[k * 2 + 1][0], fy + ch - .5, d / 2 - .42)), F.pt((cols[k * 2 + 2][0], fy + ch - .5, d / 2 - .42))
            _hang(S, a, b, 2.2, 1.5, "gt_cl_" + "rb"[k // 2], 80 + k, back=.1)
    S.spot("gt_stoa", tuple(F.pt((0, fy, .3))))
    return F


def _fountain(S):
    """the fountain house at the back of the small square: two columns between wall ends, a basin behind a low wall, three bronze spouts"""
    w, d, h = 4.6, 3.2, 3.0
    F = Fr(S, (-11.9, .0, -14.6), 90)
    r = _rng(75)
    for k, (o, y) in enumerate(((.36, 0), (0, .16))):
        F.add(box(w + .3 + 2 * o, .16, d + .3 + 2 * o, .02), "gt_marble", (0, y, 0), ink=.008)
    fy = .32
    # back and side walls of dressed stone
    q = QB()
    for (a, b) in (((-w / 2, d / 2), (-w / 2, -d / 2)), ((-w / 2, -d / 2), (w / 2, -d / 2)), ((w / 2, -d / 2), (w / 2, d / 2))):
        (ax, az), (bx, bz) = a, b
        Lw = math.hypot(bx - ax, bz - az)
        q.quad((bx, fy, bz), (ax, fy, az), (ax, fy + h, az), (bx, fy + h, bz), [(0, 0), (Lw, 0), (Lw, h), (0, h)])                 # outside
        tx, tz = (bx - ax) / Lw, (bz - az) / Lw
        nx, nz = -tz, tx                                                # inwards
        q.quad((ax + nx * .32, fy, az + nz * .32), (bx + nx * .32, fy, bz + nz * .32), (bx + nx * .32, fy + h, bz + nz * .32), (ax + nx * .32, fy + h, az + nz * .32), [(0, 0), (Lw, 0), (Lw, h), (0, h)])
    F.add(q.mesh(), "gt_ashlar")
    for sx in (-1, 1):                                              # wall ends as square pillars
        F.add(box(.40, h, .40, .015), "gt_marble", (sx * (w / 2 - .16), fy, d / 2 - .2), ink=.009)
        F.add(box(.50, .12, .50, .012), "gt_marble", (sx * (w / 2 - .16), fy + h - .12, d / 2 - .2), ink=0)
    _colonnade(F, [(-.78, fy, d / 2 - .26), (.78, fy, d / 2 - .26)], h, .22, 2)
    top = _entablature(F, -w / 2 - .02, w / 2 + .02, fy + h, d / 2 - .26, .56, 2, .78)
    for sx in (-1, 1):
        F.add(box(.42, .99, d - .5, .012), "gt_marble", (sx * (w / 2 - .16), fy + h, -.28))
    F.add(box(w, .99, .34, .012), "gt_marble", (0, fy + h, -d / 2 + .16))
    # the roof with its gable towards the square
    R = F.sub((0, 0, 0), 90)
    hh = _roof_gable(R, d + .5, w + .3, top, 16, .30, .28, 2, 76)
    for sz in (1, -1):
        q = QB()
        pts = [(-w / 2 - .1, top, sz * (d / 2 + .05)), (w / 2 + .1, top, sz * (d / 2 + .05)), (0, top + hh, sz * (d / 2 + .05))]
        q.tri(*(pts if sz > 0 else pts[::-1]))
        F.add(q.mesh(), "gt_paint_b" if sz > 0 else "gt_marble")
    F.add(sphere(.16, 10, 7), "gt_gold", (0, top + hh * .42, d / 2 + .09))                   # a gilt boss in the gable
    # basin, water, spouts
    F.add(_jit(box(w - .8, .92, .26, .02), _rng(5), .004), "gt_marble", (0, fy, d / 2 - .75), ink=.009)
    m = sheet(np.array([[(-w / 2 + .3, fy + .74, -d / 2 + .3), (-w / 2 + .3, fy + .74, d / 2 - .8)], [(w / 2 - .3, fy + .74, -d / 2 + .3), (w / 2 - .3, fy + .74, d / 2 - .8)]])).outward((0, -99, 0))
    m.uv = m.v[:, [0, 2]]
    F.add(m, "gt_water", shadow=False)
    for x in (-1.2, 0, 1.2):
        F.add(sphere(.13, 10, 7).move((0, 0, 0), (0, 0, 0), (1, 1, .6)), "gt_bronze", (x, fy + 1.75, -d / 2 + .36), ink=.006)
        F.add(tube([(x, fy + 1.72, -d / 2 + .40), (x, fy + 1.70, -d / 2 + .58)], [.035, .026], 6), "gt_bronze")
        F.add(tube([(x, fy + 1.69, -d / 2 + .58), (x, fy + 1.45, -d / 2 + .72), (x, fy + .76, -d / 2 + .80)], [.016, .014, .012], 5), "gt_water", shadow=False)
    pot(F, "hydria", (-.3, fy + .92, d / 2 - .75), (0, 30, 0), mat="gt_clay_b", band="gt_glaze")
    pot(F, "hydria", (1.75, .16, d / 2 + .25), (0, 200, 0), mat="gt_clay")
    pot(F, "jug", (1.35, .16, d / 2 + .32), (0, 80, 0), mat="gt_clay_p")
    return F


def hill_h(x, z):
    """height of the temple rock: a crag with a flat top (y = 19) behind the end of the street"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    cx, cz = -6.5, -104.0
    ex = (x - cx) / np.where(x > cx, 13.5, 31.0)
    ez = (z - cz) / np.where(z > cz, 32.0, 42.0)
    e = np.sqrt(ex * ex + ez * ez)
    n = .5 * np.sin(x * .31 + z * .17) + .3 * np.sin(x * .83 - z * .51 + 1) + .2 * np.sin(x * 1.9 + z * 1.3)
    e2 = e * (1 + .07 * n)
    t = np.clip((1 - e2) / (1 - .47), 0, 1)
    s = t * t * (3 - 2 * t)
    h = 19.0 * np.where(t >= 1, 1.0, s ** .62)
    h = h + np.where((t > 0) & (t < 1), (.9 * n + .5 * np.sin(z * .9 + x * .4)) * np.sin(np.pi * t) ** .8, 0)
    bed = 2.7                                                          # the rock lies in beds: ledges and small cliffs
    u = h / bed + .32 * np.sin(x * .21 - z * .13)
    fr = u - np.floor(u)
    st = np.clip((fr - .30) / .34, 0, 1)
    hb = (np.floor(u) + st * st * (3 - 2 * st) - .32 * np.sin(x * .21 - z * .13)) * bed
    h = np.where((t > 0) & (t < 1), h + (hb - h) * .8 * np.clip(t * 5, 0, 1) * np.clip((1 - t) * 6, 0, 1), h)
    h = np.maximum(h, 0)
    return float(h) if h.ndim == 0 else h


def _hill(S):
    """the rock behind the town with its terrace wall, the temple, cypresses, and pale hills far away"""
    r = _rng(81)
    X, Z = np.meshgrid(np.linspace(-40, 9, 58), np.linspace(-150, -70, 72))
    Y = hill_h(X, Z)
    m = sheet(np.stack([X, Y - .02 * (Y < .05), Z], 2)).outward((0, -9999, 0))
    m.uv = np.stack([m.v[:, 0] + m.v[:, 1] * .6, m.v[:, 2] + m.v[:, 1] * .8], 1)
    stp = np.abs(m.n[:, 1]) < .80
    S.add(m, "gt_rock")
    X2, Z2 = np.meshgrid(np.linspace(-26, 0, 14), np.linspace(-122, -88, 16))
    Y2 = hill_h(X2, Z2)
    top = sheet(np.stack([X2, np.where(Y2 > 18.9, 19.04, Y2 - .5), Z2], 2)).outward((0, -9999, 0))
    top.uv = top.v[:, [0, 2]]
    S.add(top, "gt_earth", shadow=False)
    # scrub on the gentler parts, loose rocks at the foot
    n = 150
    px, pz = r.uniform(-38, 8, n), r.uniform(-120, -71, n)
    py = hill_h(px, pz)
    ok = (py > .6) & (py < 18.5)
    rock = [_lump(k, 5, 3, .22, .7) for k in range(3)]
    for k in range(3):
        q = ok & (np.arange(n) % 3 == k)
        S.scatter(rock[k], "gt_rock", np.stack([px, py, pz], 1)[q], r.uniform(0, 360, (q.sum(), 3)), r.uniform(.5, 1.9, q.sum()), r.uniform(.8, 1.15, (q.sum(), 1)) * [1, 1, .96])
    sp = [(a, hill_h(a, b) + .05, b) for a, b in zip(r.uniform(-34, 6, 110), r.uniform(-100, -72, 110)) if .5 < hill_h(a, b) < 18.6]
    for k, (a, y, b) in enumerate(sp[:60]):
        L.spray(S, (a, y + .5, b), r.uniform(.7, 1.4), 9, .55, 900 + k, ("gt_ol_d", "gt_cyp_m", "gt_ol_m"), squash=.6)
    # the terrace wall along the front of the flat top, with a ramp stair
    for (x0, x1, z, y0, yt) in ((-20.0, -1.0, -84.0, 9.0, 19.3),):
        q = QB()
        q.quad((x0, y0, z), (x1, y0, z), (x1, yt, z), (x0, yt, z), [(0, 0), (x1 - x0, 0), (x1 - x0, yt - y0), (0, yt - y0)])
        q.quad((x0, yt, z), (x1, yt, z), (x1, yt, z - 6.5), (x0, yt, z - 6.5))
        q.quad((x1, y0, z), (x1, y0, z - 6.5), (x1, yt, z - 6.5), (x1, yt, z))
        q.quad((x0, y0, z - 6.5), (x0, y0, z), (x0, yt, z), (x0, yt, z - 6.5))
        S.add(q.mesh(), "gt_ashlar")
        for x in np.arange(x0 + 1.5, x1, 3.0):
            S.add(box(.8, yt - y0 + .2, .6, .03), "gt_block", (x, y0, z + .25))
        S.add(box(x1 - x0 + .4, .35, .7, .03), "gt_block", ((x0 + x1) / 2, yt, z + .1))
    # the temple: six columns by eleven on three steps, a painted frieze, a gable with a gilt disc
    T0 = Fr(S, (-9.6, 19.04, -102.5), 24, ink=False)
    tw, tl_, ch = 9.6, 19.0, 6.4
    for k in range(3):
        o = (2 - k) * .45
        T0.add(box(tw + 1.4 + 2 * o, .32, tl_ + 1.4 + 2 * o, .03), "gt_marble", (0, k * .32, 0))
    fy = .96
    cols = [(x, fy, sz * tl_ / 2) for x in np.linspace(-tw / 2, tw / 2, 6) for sz in (-1, 1)] + [(sx * tw / 2, fy, z) for z in np.linspace(-tl_ / 2, tl_ / 2, 11)[1:-1] for sx in (-1, 1)]
    _colonnade(T0, cols, ch, .52, 1)
    T0.add(box(tw - 2.6, ch, tl_ - 4.4, .03), "gt_pl_w", (0, fy, 0))                       # the closed inner room
    T0.add(box(1.9, 4.2, .2, .02), "gt_ox", (0, fy, tl_ / 2 - 2.15))
    ey = fy + ch
    for sz in (-1, 1):
        _entablature(T0, -tw / 2 - .55, tw / 2 + .55, ey, sz * tl_ / 2, 1.1, 1, 1.0, back=False) if sz > 0 else _entablature(T0.sub((0, 0, 0), 180), -tw / 2 - .55, tw / 2 + .55, ey, tl_ / 2, 1.1, 1, 1.0)
    for sx in (-1, 1):
        _entablature(T0.sub((0, 0, 0), sx * 90), -tl_ / 2 - .55, tl_ / 2 + .55, ey, tw / 2, 1.1, 1, 1.0)
    R = T0.sub((0, 0, 0), 90)
    hh = _roof_gable(R, tl_ + 1.6, tw + 1.5, ey + .99, 15, .30, .2, 0, 82)
    for sz in (1, -1):
        q = QB()
        zz = sz * (tl_ / 2 + .35)
        pts = [(-tw / 2 - .6, ey + .99, zz), (tw / 2 + .6, ey + .99, zz), (0, ey + .99 + hh, zz)]
        q.tri(*(pts if sz > 0 else pts[::-1]))
        T0.add(q.mesh(), "gt_paint_b")
        T0.add(box(tw + 1.7, .16, .5, .02), "gt_marble", (0, ey + .93, zz))
        for sx in (-1, 1):
            T0.add(box(.16, .16, (tw + 1.9) / 2 / math.cos(math.radians(15)), .02).move((0, 0, 0), (0, 90, 0)).move((0, 0, 0), (0, 0, -sx * 15)), "gt_marble", (sx * (tw + 1.5) / 4, ey + .99 + hh / 2 + .02, zz + sz * .12))
        T0.add(cyl(.62, .12, seg=14).move((0, 0, 0), (90, 0, 0)), "gt_gold", (0, ey + .99 + hh * .36, zz + sz * .16))
        T0.add(sphere(.3, 8, 6), "gt_gold", (0, ey + 1.2 + hh, zz))
    # an altar before it and cypresses round the top
    T0.add(box(2.2, 1.1, 1.2, .04), "gt_marble", (0, 0, tl_ / 2 + 4.2))
    for k, (a, b, hh_) in enumerate(((-21.5, -93, 9), (-18.6, -91.5, 7.5), (-1.6, -92.5, 8.5), (-22.5, -108, 10), (-2.0, -113, 9), (-13, -119, 8.5), (-23.5, -99, 7))):
        cypress(S, (a, hill_h(a, b) - .2, b), hh_, 300 + k, 0)
    for k, (a, b, hh_) in enumerate(((-27, -84, 8), (-30, -92, 9.5), (3.5, -82, 7), (-14, -78, 6.5), (-33, -104, 8), (-6, -75.5, 6), (-21, -76.5, 7.5))):
        cypress(S, (a, hill_h(a, b) - .2, b), hh_, 320 + k, 0)
    for k, (a, b) in enumerate(((-24, -80), (-10, -82), (0, -78), (-31, -86))):
        olive(S, (a, hill_h(a, b) - .1, b), 4.6, 340 + k, 0)



# ---------------------------------------------------------------- the town
XF = -3.85                                                         # the building line along the street


def _lot(z0, z1, d, setback=0.0):
    """centre and width of a house that fills the street front from z0 to z1 (z0 > z1), d deep"""
    return (XF - setback - d / 2, 0, (z0 + z1) / 2), z0 - z1


def _ground(S):
    """earth under the town, flagstones on the square, a paved strip in the lanes"""
    m = sheet(np.array([[(-95, .02, -72), (-95, .02, 75)], [(-3.28, .02, -72), (-3.28, .02, 75)]])).outward((0, -99, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, "gt_earth", shadow=False)
    r = _rng(91)
    fl = [_slab(120 + k, th=.06, bevel=.014, chip=False) for k in range(2)] + [_top(122), _top(123)]
    A = {k: ([], [], [], []) for k in range(4)}

    def pave(x0, x1, z0, z1, sx=(.7, 1.3), sz=(.6, .95), y=.05):
        z = z0
        while z > z1 + .05:
            dd = min(float(r.uniform(*sz)), z - z1)
            x = x1
            while x > x0 + .05:
                ww = min(float(r.uniform(*sx)), x - x0)
                k = int(r.integers(0, 2)) + (0 if z > -12.5 and x > -7.5 else 2)
                A[k][0].append((x - ww / 2, y + r.normal(0, .004), z - dd / 2)); A[k][1].append((r.normal(0, .5), r.normal(0, .8), r.normal(0, .5)))
                A[k][2].append((ww - .03, 1, dd - .03)); A[k][3].append(r.uniform(.80, 1.10) * np.array([1 + r.uniform(-.03, .05), 1, 1 - r.uniform(-.04, .07)]))
                x -= ww
            z -= dd
    pave(-10.0, XF + .0, -10.95, -18.25)                              # the square
    pave(-10.4, -3.30, -2.85, -4.25, (.5, .9), (.45, .7))              # lane 1
    pave(-10.4, -3.30, 21.55, 20.25, (.5, .9), (.45, .7))              # lane 0
    for k, (at, rot, sc, col) in A.items():
        if at:
            S.scatter(fl[k], "gt_lime", np.array(at), np.array(rot), np.array(sc), np.array(col), shadow=False)
    for (x0, x1, z0, z1) in ((-10.05, XF + .05, -10.9, -18.3), (-10.45, -3.25, -2.8, -4.3), (-10.45, -3.25, 21.6, 20.2)):
        m = sheet(np.array([[(x0, .034, z1), (x0, .034, z0)], [(x1, .034, z1), (x1, .034, z0)]])).outward((0, -99, 0))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "gt_joint", shadow=False)
    # stones, weeds and dry grass along house feet and in the yards
    n = 220
    px, pz = r.uniform(-24, -4.0, n), r.uniform(-45, 32, n)
    rock = [_lump(k + 10, 4, 2, .2, .6) for k in range(2)]
    for k in range(2):
        q = np.arange(n) % 2 == k
        S.scatter(rock[k], "gt_block", np.stack([px, 0 * px + .03, pz], 1)[q], r.uniform(0, 360, (q.sum(), 3)) * [.1, 1, .1], r.uniform(.03, .12, q.sum()), r.uniform(.75, 1.1, (q.sum(), 1)) * [1, 1, .95], shadow=False)
    return pave


def _dress_front(S, H, kind, seed):
    pass


def _houses(S):
    """the houses along the street and the rows behind them"""
    r = _rng(101)
    B = "gt_blue"
    # ---- the court house C1 (z 4.4 .. 8.2): street wall with a gate, a yard with an olive and a vine, a back wing
    _yardwall(S, (XF - .17, 8.2), (XF - .17, 4.4), 2.55, "gt_pl_s", 2, 3, gate=(1.75, 1.45, "gt_ox"))
    at, w = (-10.25, 0, 6.3), 3.8
    H = House(S, at, 90, w, 2.6, 5.3, "gt_pl_o", 2, 11, ("gt_dado_r", .95))
    H.door("front", 1.0, mat="gt_blue", w=.95)
    H.window("front", 2.75, 1.25, w=.7, h=.85, shut="gt_blue", state="ajar")
    H.window("front", 1.1, 3.35, w=.8, h=1.05, shut="gt_blue", state="open")
    H.window("front", 2.8, 3.35, w=.8, h=1.05, shut="gt_blue", state="half")
    H.flat()
    Y = Fr(S, (0, .02, 0))
    olive(S, (-6.2, .02, 6.9), 4.6, 5, 2)
    Y.add(_jit(cyl(.62, .30, .66, 12), _rng(8), .012), "gt_block", (-6.2, 0, 6.9), ink=.008)          # a stone ring round its foot
    pergola(S, Y, -8.75, -7.0, 4.85, 5.55, 0, 2.3, 12, 2)
    pot(Y, "pithos", (-8.4, 0, 7.75), (0, 50, 0), s=.9, mat="gt_clay")
    pot(Y, "amphora", (-7.75, .02, 7.95), (0, 0, 0), mat="gt_clay_p")
    pot(Y, "hydria", (-4.9, 0, 5.0), (0, 20, 0), mat="gt_clay_d")
    basket(Y, (-5.4, 0, 7.7), 1.0, "gt_f_olive", 10, seed=13)
    washing(S, (-8.9, 2.5, 7.95), (-4.4, 2.35, 7.75), 14, .16, "wyrbw")
    # ---- H1 (z 8.2 .. 13.5): two floors, rose, a balcony over the door
    at, w = _lot(13.5, 8.2, 6.4)
    H = House(S, at, 90, w, 6.4, 5.7, "gt_pl_r", 2, 12, ("gt_dado_b", .9))
    H.door("front", 1.3, mat="gt_ox")
    H.window("front", 3.6, 1.5, w=.6, h=.7, shut=None, bars=True)
    H.door("front", 2.65, 3.02, w=.95, h=1.95, mat="gt_blue", stone=False)
    H.window("front", .95, 3.5, w=.75, h=1.0, shut="gt_blue", state="open")
    H.window("front", 4.45, 3.5, w=.75, h=1.0, shut="gt_blue", state="ajar")
    H.window("right", 2.2, 3.5, w=.75, h=1.0, shut="gt_blue", state="open")
    H.window("right", 4.6, 3.5, w=.75, h=1.0, shut="gt_blue", state="closed")
    H.gable(17, "x")
    _balcony(H.f["front"], 2.65, 3.02, 2.5, .80, 2, seed=3)
    drying_pole(H.f["right"], 2.2, 3.35, 1.5, "yw", 3)
    # ---- H2 (z -2.8 .. 4.4): the low white tavern with a shop hatch and an awning
    at, w = _lot(4.4, -2.8, 5.4)
    H = House(S, at, 90, w, 5.4, 3.25, "gt_pl_w", 2, 13, ("gt_dado_b", 1.0))
    H.door("front", 2.2, mat="gt_blue")
    H.window("front", .75, 1.55, w=.55, h=.7, shut=None, bars=True)
    H.window("front", 3.65, 1.55, w=.55, h=.7, shut=None, bars=True)
    fc = H.f["front"]
    fc.hole(4.75, 6.75, 1.05, 2.35)                                     # the hatch
    H.window("right", 2.6, 1.35, w=.8, h=1.0, shut="gt_blue", state="open")
    H.shed(12)
    fc.put(_jit(box(2.3, .07, .62, .012), _rng(4), .004), "gt_wood", (5.75, 1.0, .05), ink=.008)       # counter board
    for sx in (-1, 1):
        fc.put(tube([(5.75 + sx * .95, 1.0, .30), (5.75 + sx * .95, .45, .02)], .028, 5), "gt_wood_dk")
    _shutter(fc, 4.75, 6.75, 1.05, 2.35, "gt_blue", "open", 2, _rng(7))
    _awning(fc.F, (5.75, 0, .05), 2.5, 1.0, 2.30, 2.72, "gt_awn_b", .06, .13, 9)
    for sx in (-1, 1):
        fc.put(tube([(5.75 + sx * 1.22, 2.30, 1.05), (5.75 + sx * 1.22, 1.62, .03)], .020, 5), "gt_pole_dk")
    pot(fc.F, "jug", (5.1, 1.07, .12), (0, 30, 0), mat="gt_clay_b", band="gt_glaze", ink=.006)
    pot(fc.F, "jug", (5.42, 1.07, .16), (0, 130, 0), mat="gt_clay", ink=.006)
    pot(fc.F, "bowl", (6.2, 1.07, .12), s=.6, mat="gt_clay_p", ink=.005)
    fc.put(_jit(box(1.5, .09, .36, .015), _rng(6), .004), "gt_wood", (.9, .52, .22), ink=.008)          # a bench by the door
    for sx in (-.6, .6):
        fc.put(box(.09, .36, .32, .01), "gt_wood_dk", (.9 + sx, .16, .22), ink=.006)
    cypress(S, (-11.0, .02, 2.4), 8.5, 21, 1)
    cypress(S, (-11.9, .02, .3), 6.8, 22, 1)
    # ---- lane 1 (z -4.3 .. -2.8): washing across it
    washing(S, (-5.2, 3.0, -2.86), (-5.6, 3.3, -4.22), 15, .10, "ryw", False)
    washing(S, (-7.6, 3.0, -2.86), (-7.3, 3.4, -4.22), 16, .10, "bwg", False)
    # ---- H3 (z -4.3 .. -10.9): the tall ochre house, gable to the street, an open gallery upstairs
    at, w = _lot(-4.3, -10.9, 6.6)
    H = House(S, at, 90, w, 6.6, 6.3, "gt_pl_o", 2, 14, ("gt_dado_r", 1.0))
    H.door("front", 4.9, mat="gt_green")
    H.window("front", 1.4, 1.5, w=.6, h=.75, shut=None, bars=True)
    H.window("front", 3.1, 1.5, w=.6, h=.75, shut=None, bars=True)
    fc = H.f["front"]
    fc.hole(1.1, 5.5, 3.45, 5.45)                                       # the gallery
    H.window("left", 2.2, 3.7, w=.8, h=1.1, shut="gt_green", state="open")
    H.window("left", 4.7, 3.7, w=.8, h=1.1, shut="gt_green", state="ajar")
    H.window("left", 4.9, 1.5, w=.6, h=.75, shut=None, bars=True)
    H.window("right", 3.2, 3.7, w=.8, h=1.1, shut="gt_green", state="open")
    H.gable(19, "z")
    for x in (1.1, 2.55, 4.05, 5.5):
        fc.put(box(.13, 2.0, .13, .012), "gt_wood_dk", (x, 3.45, -.09), ink=.008)
    fc.put(box(4.6, .10, .12, .01), "gt_wood_dk", (3.3, 4.32, -.09), ink=.007)
    for x in np.linspace(1.25, 5.35, 15):
        fc.put(box(.045, .85, .045, .006), "gt_wood_dk", (x, 3.47, -.09))
    drying_pole(fc, 2.0, 4.5, 1.6, "rw", 5)
    drying_pole(fc, 4.6, 4.5, 1.5, "bw", 6)
    drying_pole(H.f["left"], 2.2, 3.55, 1.25, "y", 7)
    vp = [H.F.pt(p) for p in ((-w / 2 - .06, .1, 3.1), (-w / 2 - .08, 1.4, 3.0), (-w / 2 - .08, 2.6, 2.6), (-w / 2 - .08, 3.3, 1.6), (-w / 2 - .08, 3.3, .2))]
    vine(S, vp, 31, .34, 16, .48)
    # ---- the square (z -10.9 .. -18.3) with an olive, benches and the fountain house at its back
    olive(S, (-6.6, .04, -12.6), 5.2, 9, 2)
    Y = Fr(S, (0, .05, 0))
    Y.add(_jit(cyl(.85, .34, .90, 14), _rng(9), .014), "gt_block", (-6.6, 0, -12.6), ink=.009)
    for k, (x, z, yw) in enumerate(((-5.0, -17.6, 0), (-8.2, -17.6, 0))):
        Y.add(_jit(box(1.8, .13, .48, .02), _rng(720 + k), .005), "gt_marble", (x, .42, z), (0, yw, 0), ink=.008)
        for sx in (-.65, .65):
            Y.add(_jit(box(.24, .42, .42, .02), _rng(730 + k), .005), "gt_block", (x + sx, 0, z), ink=.007)
    S.spot("gt_square", (-7, .05, -14.5))
    _yardwall(S, (-13.6, -10.9), (-9.9, -10.9), 2.4, "gt_pl_s", 1, 5)
    # ---- behind the stoa and beyond it
    at, w = _lot(-43.0, -50.0, 6.0)
    H = House(S, at, 90, w, 6.0, 5.6, "gt_pl_w", 1, 15, ("gt_dado_b", .9))
    H.door("front", 1.4, mat="gt_blue"); H.window("front", 4.6, 1.5, w=.6, h=.7, shut=None)
    for u in (1.3, 3.5, 5.6):
        H.window("front", u, 3.4, w=.8, h=1.05, shut="gt_blue", state="open")
    H.window("left", 3.0, 3.4, w=.8, h=1.05, shut="gt_blue", state="open")
    H.flat()
    pergola(S, H.F, -2.6, .4, -1.8, .6, 5.75, 2.1, 17, 1)
    at, w = _lot(-50.0, -57.5, 6.5)
    H = House(S, at, 90, w, 6.5, 5.9, "gt_pl_r", 1, 16, ("gt_dado_r", .9))
    H.door("front", 5.6, mat="gt_ox"); H.window("front", 2.0, 1.5, w=.6, h=.7, shut=None)
    for u in (1.4, 3.8, 6.2):
        H.window("front", u, 3.5, w=.8, h=1.05, shut="gt_ox", state="open")
    H.window("left", 3.2, 3.5, w=.8, h=1.05, shut="gt_ox", state="open")
    H.gable(17, "x")
    at, w = _lot(-57.5, -64.0, 5.5)
    H = House(S, at, 90, w, 5.5, 3.3, "gt_pl_y", 1, 17, None)
    H.door("front", 3.2, mat="gt_blue"); H.window("front", 1.2, 1.5, w=.6, h=.7, shut="gt_blue")
    H.window("left", 2.6, 1.4, w=.7, h=.9, shut="gt_blue")
    H.shed(12)
    # ---- towards +z
    at, w = _lot(20.2, 13.5, 6.0)
    H = House(S, at, 90, w, 6.0, 5.5, "gt_pl_w", 2, 18, ("gt_dado_r", .95))
    H.door("front", 5.3, mat="gt_blue"); H.window("front", 1.5, 1.5, w=.6, h=.7, shut=None, bars=True); H.window("front", 3.4, 1.5, w=.6, h=.7, shut=None, bars=True)
    for k, u in enumerate((1.3, 3.35, 5.4)):
        H.window("front", u, 3.4, w=.8, h=1.05, shut="gt_ox", state=("open", "ajar", "open")[k])
    H.window("right", 3.0, 3.4, w=.8, h=1.05, shut="gt_ox", state="open")
    H.flat()
    pergola(S, H.F, -2.4, .6, -2.2, .2, 5.65, 2.1, 19, 2)
    pot(H.F, "pithos", (2.3, 5.65, -1.6), s=.8, mat="gt_clay")
    at, w = _lot(29.0, 21.6, 6.4)
    H = House(S, at, 90, w, 6.4, 5.8, "gt_pl_o", 1, 19, ("gt_dado_r", .9))
    H.door("front", 1.5, mat="gt_ox"); H.window("front", 4.4, 1.5, w=.6, h=.7, shut=None, bars=True)
    H.door("front", 3.7, 3.05, w=.95, h=1.95, mat="gt_blue", stone=False)
    H.window("front", 1.5, 3.5, w=.75, h=1.0, shut="gt_blue"); H.window("front", 6.0, 3.5, w=.75, h=1.0, shut="gt_blue", state="ajar")
    H.window("right", 3.2, 3.5, w=.75, h=1.0, shut="gt_blue"); H.window("left", 3.2, 3.5, w=.75, h=1.0, shut="gt_blue")
    H.gable(17, "x")
    _balcony(H.f["front"], 3.7, 3.05, 2.4, .8, 1, seed=5)
    washing(S, (-5.0, 3.1, 21.55), (-5.3, 3.3, 20.25), 17, .10, "wyb", False)
    k = 0
    for (z0, z1, d, h, wall, roof, dado, sh) in ((36.5, 29.0, 6.0, 5.4, "gt_pl_w", "flat", ("gt_dado_b", .9), "gt_blue"), (44.0, 36.5, 6.2, 3.4, "gt_pl_s", "gx", None, "gt_ox"),
                                               (52.0, 44.0, 6.6, 6.0, "gt_pl_r", "gz", ("gt_dado_r", .9), "gt_green"), (60.0, 52.0, 6.0, 5.2, "gt_pl_w", "flat", None, "gt_blue"), (69.5, 60.0, 6.4, 5.6, "gt_pl_o", "gx", None, "gt_ox")):
        at, w = _lot(z0, z1, d)
        lod = 1 if z0 < 40 else 0
        H = House(S, at, 90, w, d, h, wall, lod, 40 + k, dado)
        H.door("front", w * .3, mat=sh)
        if h > 4:
            for u in (w * .2, w * .5, w * .8):
                H.window("front", u, 3.4, w=.8, h=1.05, shut=sh)
            H.window("right", d * .5, 3.4, w=.8, h=1.05, shut=sh)
        else:
            H.window("front", w * .7, 1.5, w=.6, h=.7, shut=sh)
        {"flat": H.flat, "gx": lambda: H.gable(17, "x"), "gz": lambda: H.gable(18, "z")}[roof]()
        k += 1
    # ---- the second row (fronts at x = -12.2, a back lane before them) and the third
    rows = [(31.0, 23.0, -12.2, 6.0, 5.6, "gt_pl_w", "gx", "gt_blue", 1), (22.0, 14.5, -12.6, 5.6, 3.3, "gt_pl_y", "shed", "gt_ox", 1), (13.2, 9.0, -12.9, 5.8, 5.9, "gt_pl_w", "gz", "gt_green", 1),
            (4.0, -3.6, -13.4, 6.0, 5.7, "gt_pl_r", "gx", "gt_ox", 1), (-4.6, -10.4, -11.6, 5.6, 3.4, "gt_pl_s", "gx", "gt_blue", 1), (-11.2, -18.4, -14.4, 6.2, 6.6, "gt_pl_w", "gx", "gt_blue", 1),
            (-19.2, -27.0, -11.2, 6.0, 5.6, "gt_pl_o", "flat", "gt_blue", 1), (-28.0, -36.0, -11.2, 6.4, 6.2, "gt_pl_w", "gx", "gt_ox", 1), (-37.0, -45.0, -11.4, 6.0, 5.4, "gt_pl_r", "gz", "gt_green", 1),
            (30.0, 22.0, -20.5, 6.0, 5.4, "gt_pl_o", "gx", "gt_blue", 0), (20.0, 12.0, -21.0, 6.0, 5.8, "gt_pl_w", "flat", "gt_blue", 0), (9.0, 1.5, -21.4, 6.4, 3.4, "gt_pl_s", "gx", "gt_ox", 0),
            (-2.0, -9.5, -20.6, 6.0, 6.2, "gt_pl_w", "gx", "gt_blue", 0), (-12.0, -20.0, -22.5, 6.2, 5.6, "gt_pl_r", "gx", "gt_ox", 0), (-23.0, -31.0, -19.5, 6.0, 5.8, "gt_pl_y", "gz", "gt_blue", 0),
            (-34.0, -42.0, -19.8, 6.4, 5.4, "gt_pl_w", "flat", "gt_blue", 0), (-46.0, -54.0, -12.0, 6.0, 5.6, "gt_pl_o", "gx", "gt_ox", 0), (-56.0, -63.0, -12.6, 6.0, 5.8, "gt_pl_w", "gx", "gt_blue", 0),
            (-47.0, -55.0, -20.5, 6.0, 6.0, "gt_pl_r", "gx", "gt_ox", 0), (42.0, 34.0, -12.4, 6.0, 5.6, "gt_pl_r", "gx", "gt_ox", 0), (54.0, 45.0, -12.0, 6.0, 5.4, "gt_pl_w", "flat", "gt_blue", 0)]
    for k, (z0, z1, xf, d, h, wall, roof, sh, lod) in enumerate(rows):
        w = z0 - z1
        H = House(S, (xf - d / 2, 0, (z0 + z1) / 2), 90, w, d, h, wall, lod, 60 + k, ("gt_dado_r" if k % 2 else "gt_dado_b", .9) if lod and k % 3 else None)
        H.door("front", w * (.3 if k % 2 else .7), mat=sh)
        if h > 4:
            for u in (w * .2, w * .5, w * .8):
                H.window("front", u, 3.4, w=.8, h=1.05, shut=sh, state=("open", "ajar", "open")[int(r.integers(0, 3))])
            H.window("right", d * .5, 3.4, w=.8, h=1.05, shut=sh)
            H.window("left", d * .5, 3.4, w=.8, h=1.05, shut=sh)
        else:
            H.window("front", w * (.7 if k % 2 else .3), 1.5, w=.6, h=.7, shut=sh)
        {"flat": H.flat, "gx": lambda: H.gable(17, "x"), "gz": lambda: H.gable(18, "z"), "shed": lambda: H.shed(12)}[roof]()
    # yard walls along the back lane and trees between the rows
    for k, (a, b) in enumerate((((-10.4, 4.4), (-10.4, 8.3)), ((-9.4, -2.8), (-10.4, 4.3)), ((-10.5, 13.4), (-10.5, 20.2)), ((-12.2, 22.5), (-12.2, 14.2)), ((-12.9, 8.6), (-13.4, 4.4)), ((-10.5, -42.9), (-10.5, -50.0)))):
        _yardwall(S, a, b, 2.2, "gt_pl_s", 1 if k < 5 else 0, 20 + k)
    for k, (x, z, hh, lod) in enumerate(((-16.5, 12.6, 9.5, 1), (-11.4, 21.3, 8.0, 1), (-17.5, 26.5, 9.0, 1), (-19.0, -1.0, 9.0, 1), (-18.2, -10.8, 8.5, 1), (-11.2, -27.5, 9.5, 1), (-17.8, -33.0, 8.0, 0), (-26.5, 5.0, 10.0, 0),
                                         (-27.5, 17.0, 9.0, 0), (-28.0, -14.0, 9.5, 0), (-11.5, -44.0, 9.0, 1), (-18.0, -45.5, 10.0, 0), (-4.6, -64.8, 8.5, 1), (-6.3, -66.6, 10.0, 1), (-9.2, -65.5, 7.5, 1), (-27.0, -40.0, 9.0, 0),
                                         (-11.2, 33.0, 8.5, 0), (-19.5, 38.0, 9.5, 0), (-12.0, 57.0, 9.0, 0), (-21.0, 50.0, 8.5, 0))):
        cypress(S, (x, .02, z), hh, 200 + k, lod)
    for k, (x, z, hh, lod) in enumerate(((-11.3, 10.9, 4.4, 1), (-11.0, -6.6, 4.0, 1), (-17.5, 6.0, 4.8, 0), (-17.0, -23.0, 4.5, 0), (-25.0, -4.0, 5.0, 0), (-12.5, -54.5, 4.4, 0), (-18.5, 20.0, 4.6, 0), (-26.0, 28.0, 5.0, 0),
                                         (-11.0, 44.0, 4.4, 0), (-25.5, -27.0, 4.8, 0))):
        olive(S, (x, .02, z), hh, 250 + k, lod)


def _pigeons(S):
    for k, (at, yaw, peck) in enumerate((((-2.3, PAVE_Y, -13.2), 200, True), ((-2.62, PAVE_Y, -13.55), 60, False), ((-1.95, PAVE_Y, -14.1), 310, True), ((.5, 9.0, -19.25), 170, False),
                                         ((XF - .6, 3.47, -1.5), 80, False), ((XF - .75, 3.505, -.9), 110, False), ((-6.9, .05, -15.6), 20, True), ((.15, PAVE_Y, 6.5), 200, True))):
        pigeon(S, f"gt_pig{k}", at, yaw, peck, k)


# ---------------------------------------------------------------- everything
ORDER = ["_street", "_litter", "_scaffold", "_ladder", "_blocks", "_stairs", "_trough", "_wallside", "_stall", "_ground", "_houses", "_stoa", "_fountain", "_hill", "_pigeons"]


def inside(S):
    """the whole city side of the wall"""
    mats(S)
    for name in ORDER:
        globals()[name](S)
    S.spot("gt_street", (-1.8, 0, 6))
