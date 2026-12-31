"""The ground and what lies on it: turf, thick grass, flowers, flower beds, gravel paths, cobbles, asphalt, clay road, kerbs, fences, walls,
a ring of stone posts with a chain, a marble tablet, things that come and go on the soil (leaves, frost, weeds, a vine, bark chips), and the place "park".

Metres, y up. H is a function (x, z) -> height that works on numpy arrays; None = flat at 0. `path` = a list of (x, z) points (corners are rounded);
`inside` = a function (x, z) -> True where something may grow. Every picture is close to neutral where a season has to change it, so the colour of
the material alone recolours it. Every block calls mats(S) itself. Triangles and seconds are measured, each block built alone.

BLOCKS
  terrain(S, H, x0, x1, z0, z1, mat="turf", step=1.0, node=None)             the base surface: 2 triangles a square metre at step 1
  lawn(S, inside, H, box=(-10, 10, -10, 10), n=40000, h=.22, seed=1, mat="blade", node=None, posts=None, focus=None, fall=12.0, straw=.012, under=True) -> clumps
        mown grass, blade by blade; n clumps inside box (x0, x1, z0, z1): 100 a square metre close to a camera, 15 far away. 10 triangles a clump: 417,000, .1 s
  meadow(S, inside, H, box=(-14, 14, -14, 14), n=24000, h=.50, ...)           long grass with seed heads: 357,000 triangles
  flowers(S, places, kind, H=None, s=1.25, seed=1, node=None)                kind: daisy, dandelion, poppy, blue, clover, violet, a list, or "mixed"; 85 triangles each
  sprinkle(inside, box, n, seed=1, clump=.6) -> n x 2 places                 loose groups for flowers()
  flower_bed(S, at, R=1.2, kinds="mixed", H=None, seed=1, node=None, n=None, s=1.7, edge=True, green=1.0) -> flowers      round (R) or oval (R=(rx, rz)): 16,000 triangles
  footpath(S, path, w=1.4, H=None, seed=1, node=None, color=None, grass=1.0, stones=1.0, clear=None)      gravel; top H + .055 (path_y): 700 triangles a metre, stones=0: 150
  on_path(path, w, margin=0.0) -> inside(x, z)                               the area of a path or road, to cut lawns out: lambda x, z: ~on_path(p, 1.4)(x, z)
  dirt_road(S, path, w, H=None, seed=1, node=None, grass=1.0, color=None)    clay cart track, w 2.8 to 4; ruts at H + .02 (clay_y): 3,800 triangles a metre
  cobbles(S, path, w, H=None, seed=1, node=None, weeds_=1.0, color=None) -> stones      stone setts; top H + .03 to .06 (cobble_y): 1,100 triangles a square metre
  asphalt(S, path, w, H=None, seed=1, node=None, patches=.10, cracks=1.0, color=None)   old road, w up to 7; top H + .02 to .075 (asphalt_y): 1,800 triangles a metre
  wear(S, path, w, top, seed=1, node=None, patches=.10, cracks=1.0, stains=True, inside=None)   mended patches, cracks, weeds, stains on any surface top(x, z, u)
  kerb(S, path, H=None, yellow=False, side=1, w=0.0, h=.15, seed=1, node=None, grass=1.0, color=None)      kerb stones: 1,000 triangles a metre
  leaves_along(S, path, H=None, n=600, side=1, w=0.0, wide=.34, top=.03, size=.15, seed=1, node=None)       leaves in the gutter: 26 triangles a leaf
  fallen_leaves(S, inside, box=(-6, 6, -6, 6), n=600, H=None, seed=1, node=None, size=.17, lift=.012, tilt=10.0) -> leaves      loose leaves in drifts
  rail_fence(S, path, h=1.0, rails=2, H=None, seed=1, node=None, gap=2.1, color=None) -> feet of the posts    timber posts and boards: 150 triangles a post
  low_wall(S, path, h=.5, H=None, seed=1, node=None, d=.24, color=None)       mossy concrete garden wall: 2,300 triangles a metre
  ring(S, at, R=2.44, node="ring", H=None, drop=.34, n=8, chain=True) -> feet of the posts      granite posts and a chain: 43,000 triangles (8 posts)
  tablet(S, at, yaw=0, H=None, node=None, w=.78, h=1.12, d=.15, lines=None)   marble slab; lines=None worn marks that spell nothing, () bare, or own rows of words
  bare_soil(S, at, R=2.25, node="soil", H=None, seed=1, roots=9)              round patch of earth, .05 high in the middle: 32,000 triangles
  leaf_carpet(S, at, R=2.2, node="leaves", n=950, H=None, seed=1, size=.21)   leaves that rise out of the soil
  frost(S, at, R=2.3, node="frost", H=None, seed=1, posts=2.44, snow=.52, n=8)                  thin snow, rime, caps on the posts of a ring (posts=None: none)
  weeds(S, at, R=2.2, node="weeds", n=170, H=None, seed=1, h=.62)             tall weeds: 26,000 triangles
  vine(S, post_at, node="vine", H=None, k=None, R=2.44, h=.95, n=210, seed=1, yaw=0.0, posts=8)   a creeper up one post of a ring
  mulch(S, at, R=1.1, node="mulch", H=None, seed=1, n=None)                   bed of bark chips: 23,000 triangles
  earth_ring(S, at, R=2.44, n=28, node="er", H=None, start=90.0, way=1, seed=1, wide=1.0)       a scratched circle in n pieces er0 ..; er_angle(k, n, start, way)
  tint(S, mat, color=None) -> material name                                  a copy of any material in another colour (this is what color= does)
  season_paint(season, at=-5, dur=0.0, trees=True, ground=True) -> "paint"    the colours of autumn or winter for a shot
  vn(x, z, size, seed=0)                                                      smooth noise 0..1, for own height functions

COMING AND GOING
  leaf_carpet, frost, weeds, vine, mulch, flower_bed (with node=) and every piece of earth_ring are moving parts with the pivot on the ground: a
  shot lets them appear with "nodes": {"weeds": [{"at": -5, "scale": [1, 0.001, 1]}, {"at": 1.0, "dur": 1.5, "scale": 1}]}, or leaves them out with
  "hide": ["frost"]. They wait a little under the ground, so nothing shows before. On a bare_soil they follow its dome; without one they lie on H.

SEASONS
  PAINT = colours of grass, turf and flowers in autumn and winter (trees.PAINT = the leaves). season_paint("winter") gives the whole "paint" of a
  shot; with at= and dur= the colours turn while the picture runs. Materials a plan may paint: turf (base surface), thatch (under the grass), blade
  (lawn), meadow, straw, weed, gw_stem and gw_white, gw_gold, gw_red, gw_blue, gw_pink, gw_violet, gw_purple (flowers), sett, asphalt, kerb, clay,
  soil, mulch, gw_gravel, gw_rail, granite, chain, marble, gw_wall, fallen, frost, vine.

PLACE park (index_green.py)       groundwork.park(S); ground park_h(x, z); looks day, morning, sunset, grey; 70 m across, the viewer stands in the south (+z)
  settings in the plan: "setup": {"park": {"season": "autumn", "tree": "old", "flowers": 1, "bench": true, "fence": true, "leaves": 1, "grow": false,
        "light": false, "seed": 1}}      season summer | autumn | winter; tree old | grown | none; light = half the grass, a lighter big tree
  layout: the big tree at (-8, -9.5); broad path PARK_WAY across at z about 2.6; narrow path PARK_SIDE from it to the gap in the fence at (7.3, -28);
        flower beds PARK_BEDS at (-3.6, -.6), (8.4, .5), (-6.2, 6.7); the young tree at PARK_SAP (7.5, -4.5); bench at (4.6, 1.0) facing +z; stump (5.8, 6.4)
  moving parts: bigtree, bigtree_a, _b, _c, _limb, _limbleaves; sapling; with grow: youngtree, growntree; tree1 .. tree6 with tree1_leaves ..;
        far_leaves, side_leaves (the woods); bed1, bed2, bed3; mulch; bed_soil; soil; leaves; bench; stump; hedge; snow. PARK_LEAVES = the leaf parts.
        park_winter(at=-5, dur=0.0, tree="old") -> {"paint", "hide", "nodes"}: put it into a shot and the summer park is in winter, with snow
  standing points: lawn (0, 0), front (0, 7), path, path_left, path_right, bench, seat (on the bench, .46 high), tree, bed, sapling, gate, far (0, -18)
  2.3 million triangles, built in 4 s once its pictures are painted (light: 1.6 million)
"""
import math
import numpy as np
import cv2
import tex as T
from kit import Mesh, sheet, sphere, lathe, tube, cyl, many, trs, box

R_POST = 2.44
CHAIN_Y = .80                                                     # height of the hooks above the foot of a post
SOIL = .05                                                        # how high the soil inside the ring rises in its middle
HALF = .150                                                       # half width of a post at its foot


# ---------------------------------------------------------------- helpers
def _flat(x, z):
    return np.zeros(np.broadcast(np.asarray(x, float), np.asarray(z, float)).shape)


def _place(at, H):
    """(x, y, z) of a point given as (x, z) or (x, y, z); with H the ground decides y"""
    at = [float(q) for q in at]
    x, z = at[0], at[-1]
    y = float(H(np.array([x]), np.array([z]))[0]) if H is not None else (at[1] if len(at) == 3 else 0.0)
    return np.array([x, y, z])


def _rel(at, H):
    """height of the ground round a place, measured from that place"""
    if H is None:
        return _flat
    return lambda x, z: H(np.asarray(x, float) + at[0], np.asarray(z, float) + at[2]) - at[1]


def vn(x, z, size, seed=0):
    """smooth value noise 0..1 at any point; size = metres from bump to bump"""
    g = np.random.default_rng(seed + 977).random((64, 64))
    x, z = np.asarray(x, float) / size + 31.7, np.asarray(z, float) / size + 17.3
    i, j = np.floor(x).astype(int), np.floor(z).astype(int)
    u, v = x - i, z - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    a, b, c, d = g[i % 64, j % 64], g[(i + 1) % 64, j % 64], g[i % 64, (j + 1) % 64], g[(i + 1) % 64, (j + 1) % 64]
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v


def tint(S, mat, color=None):
    """the name of a copy of the material `mat` in another colour ("#hex"; a material with a picture is multiplied by it). None = the material itself"""
    if not color:
        return mat
    name = f"{mat}_{color.lstrip('#')}"
    if name not in S.mats:
        S.mats[name] = dict(S.mats[mat], color=color)
    return name


def _up(m):
    """a ground sheet must look up"""
    a, b, c = (m.v[m.i[:, k]] for k in range(3))
    if np.cross(b - a, c - a)[:, 1].sum() < 0:
        return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv, m.e)
    return m


def _path(path, step=.12, smooth=3):
    """rounds the corners of a list of (x, z) points and walks along it: points, forward, right-hand side, metres walked, bend"""
    p = np.asarray(path, float)
    p = p[:, [0, -1]]
    for _ in range(smooth if len(p) > 2 else 0):
        q = np.empty((2 * len(p) - 2, 2))
        q[0::2], q[1::2] = p[:-1] * .75 + p[1:] * .25, p[:-1] * .25 + p[1:] * .75
        p = np.vstack([p[:1], q, p[-1:]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    p = np.stack([np.interp(k, s, p[:, 0]), np.interp(k, s, p[:, 1])], 1)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    r = np.stack([-t[:, 1], t[:, 0]], 1)                          # walking towards -z, this is +x
    a = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    return p, t, r, k, np.gradient(a) / max(np.gradient(k).mean(), 1e-9)


def _blade(p, a, h, w, lean, tri, col, fold=.35):
    """one curved blade: root at p, turned to a, tip bent over by lean. Texture column col (0..7), v = 0 at the root, 1 at the tip"""
    d, s, p = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]), np.asarray(p, float)
    u0, u1, um = (col + .1) / 8, (col + .9) / 8, (col + .5) / 8
    pt = lambda y, side, wd: p + [0, h * y, 0] + d * lean * y ** 1.7 + s * side * wd * w * .5
    nr = lambda y, side: d * (.10 + .55 * y * lean / max(h, .01)) + [0, .92, 0] + s * side * fold
    if tri == 2:
        V = [pt(0, 0, 0), pt(.44, 1, 1), pt(.44, -1, 1), pt(1, 0, 0) - [0, h * .10, 0]]
        N, U = [nr(0, 0), nr(.44, 1), nr(.44, -1), nr(1, 0)], [[um, .02], [u1, .45], [u0, .45], [um, .97]]
        I = [[0, 1, 2], [1, 3, 2]]
    elif tri == 3:
        V = [pt(0, 1, .55), pt(0, -1, .55), pt(.5, 1, 1), pt(.5, -1, 1), pt(1, 0, 0) - [0, h * .10, 0]]
        N, U = [nr(0, 1), nr(0, -1), nr(.5, 1), nr(.5, -1), nr(1, 0)], [[u1, .02], [u0, .02], [u1, .5], [u0, .5], [um, .97]]
        I = [[0, 2, 1], [1, 2, 3], [2, 4, 3]]
    else:
        V = [pt(0, 1, .5), pt(0, -1, .5), pt(.35, 1, 1), pt(.35, -1, 1), pt(.72, 1, .75), pt(.72, -1, .75), pt(1, 0, 0) - [0, h * .16, 0]]
        N = [nr(0, 1), nr(0, -1), nr(.35, 1), nr(.35, -1), nr(.72, 1), nr(.72, -1), nr(1, 0)]
        U = [[u1, .02], [u0, .02], [u1, .35], [u0, .35], [u1, .72], [u0, .72], [um, .97]]
        I = [[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5], [4, 6, 5]]
    N = np.array(N)
    return Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True), U)


def _join(ms):
    return many(ms[0], [((0, 0, 0), (0, 0, 0), 1.0)]) if len(ms) == 1 else _stack(ms)


def _stack(ms):
    k = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + q for m, q in zip(ms, k)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


def _clump(seed, nb=5, h=.22, w=.022, spread=.055, lean=.45, tri=2):
    """a tuft of nb blades that fan outwards"""
    r = np.random.default_rng(seed)
    out = []
    for k in range(nb):
        a = k * 6.283 / nb + r.uniform(-.6, .6)
        q = spread * r.uniform(.25, 1.0)
        hh = h * r.uniform(.62, 1.05)
        out.append(_blade((math.cos(a + .7) * q, -.01, math.sin(a + .7) * q), a, hh, w * r.uniform(.8, 1.25), hh * lean * r.uniform(.5, 1.3), tri, int(r.integers(0, 8))))
    return _stack(out)


def _lump(seed, seg=8, rings=5, rough=.16, squash=.7):
    """an uneven stone or clod about 1 m in radius"""
    r = np.random.default_rng(seed)
    m = sphere(1, seg, rings, squash)
    key = np.round(m.v, 3)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    j = r.normal(0, rough, (inv.max() + 1, 1))
    return Mesh(m.v * (1 + j[inv.ravel()]), m.i)


def _tilt(r, n, lean):
    """n directions, mostly up, leaning by about lean"""
    a, q = r.uniform(0, 6.283, n), np.abs(r.normal(0, lean, n))
    return np.stack([np.cos(a) * q, np.ones(n), np.sin(a) * q], 1)


# ---------------------------------------------------------------- painted surfaces
def _grain(n, seed, grit=1.0):
    f = T.noise(n, 6, seed, 5) * .5 + T.noise(n, 60, seed + 1, 3) * .3 + T.noise(n, 220, seed + 2, 2) * .2 * grit
    return f


def _turf(n=2048, seed=5):
    """grass seen from above, blade by blade, no flowers, no big blotches that would show the tile"""
    r = np.random.default_rng(seed)
    f = T.noise(n, 9, seed, 4)
    x = T.done(np.dstack([84 + 34 * f, 100 + 38 * f, 74 + 26 * f]))
    for k in range(6):
        for _ in range(8500):
            p = r.integers(0, n, 2)
            v = np.clip(.16 + .135 * k + .22 * (f[p[1], p[0]] - .5) + r.normal(0, .08), .08, 1)
            h = r.random()
            c = np.array([1, .98, .70]) * h + np.array([.76, .95, .90]) * (1 - h)
            c = np.clip(255 * (.44 + .60 * v) * c, 0, 255)
            a, L = r.uniform(0, 6.283), r.uniform(12, 34)
            m = p + np.array([math.cos(a), math.sin(a)]) * L * .5 + r.normal(0, 2.5, 2)
            q = p + np.array([math.cos(a), math.sin(a)]) * L
            cv2.polylines(x, [np.int32([p, m, q])], False, [int(u) for u in c], int(r.integers(2, 5)), cv2.LINE_AA)
    return x


def _bladetex(n=256):
    """8 blades side by side: dark cool roots, bright tips, one half of each blade lighter, a pale middle rib"""
    r = np.random.default_rng(3)
    v = np.linspace(1, 0, n)[:, None]
    x = np.zeros((n, n, 3), np.float32)
    for k in range(8):
        a, b = k * n // 8, (k + 1) * n // 8
        u = np.linspace(0, 1, b - a)[None, :]
        l = .30 + .62 * np.clip(v * 1.25, 0, 1) ** .85 + .06 * np.clip(v - .8, 0, 1) * 5 * r.uniform(0, 1)
        l = l * np.where(u < .5, 1.0, .84) + .12 * np.exp(-((u - .5) / .07) ** 2) * v
        h = r.uniform(.2, .8)
        c = np.array([1, .99, .74]) * h + np.array([.82, .98, .88]) * (1 - h)
        cool = np.array([.80, .98, 1.06])
        x[:, a:b] = (l[..., None] * (c * v[..., None] ** .5 + cool * (1 - v[..., None] ** .5))) * 255
    return T.done(x)


def _setts(n=1024, seed=11):
    """eight worn stone tops (2 across, 4 down), each with a pale trodden middle, dark dirty rims, pits, scratches and a little moss"""
    r = np.random.default_rng(seed)
    w, h = n // 2, n // 4
    X = np.zeros((n, n, 3), np.float32)
    g, g2 = _grain(n, seed), T.noise(n, 30, seed + 9, 4)
    for k in range(8):
        i, j = k // 2, k % 2
        yy, xx = np.mgrid[0:h, 0:w]
        u, v = (xx + .5) / w * 2 - 1, (yy + .5) / h * 2 - 1
        gg, mm = g[i * h:(i + 1) * h, j * w:(j + 1) * w], g2[i * h:(i + 1) * h, j * w:(j + 1) * w]
        d = np.maximum(np.abs(u) + (1 - np.abs(v)) * .0, np.abs(v)) + .10 * (mm - .5)
        d = np.maximum(d, 1 - (1 - np.abs(u)) * (w / h))
        rim = np.clip((d - .52) / .42, 0, 1) ** 1.4
        l = .74 + .30 * (gg - .5) + .12 * (1 - rim) - .40 * rim
        c = l[..., None] * np.array([1.0, .99, .97])
        moss = np.clip((rim * .9 + mm * .9 - 1.05) * 3, 0, 1)[..., None] * .75
        c = c * (1 - moss) + (l[..., None] * .9 + .08) * np.array([.62, .80, .36]) * moss
        X[i * h:(i + 1) * h, j * w:(j + 1) * w] = c * 255
    x = T.done(X)
    for _ in range(520):
        p, a = tuple(int(q) for q in r.integers(6, n - 6, 2)), r.uniform(1.5, 5.5)
        cv2.ellipse(x, (p[0] + 1, p[1] + 1), (int(a * 1.4), int(a)), r.uniform(0, 180), 0, 360, [int(q) for q in np.clip(x[p[1], p[0]] * 1.28, 0, 255)], -1, cv2.LINE_AA)
        cv2.ellipse(x, p, (int(a * 1.3), int(a * .9)), r.uniform(0, 180), 0, 360, [int(q) for q in x[p[1], p[0]] * .62], -1, cv2.LINE_AA)
    for _ in range(90):
        p, a, L = r.integers(20, n - 20, 2), r.normal(0, .5), r.uniform(14, 60)
        cv2.line(x, [int(q) for q in p], (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), [int(q) for q in np.clip(x[p[1], p[0]] * r.choice([.66, 1.22]), 0, 255)], 1, cv2.LINE_AA)
    return x


def _earth(base="#4a3527", dark="#2a1c17", light="#7a5a3d", moss=0.0, n=1024, seed=21, stones=900):
    """crumbly soil: clods with a lit and a dark side, grit, bits of straw, moss"""
    r = np.random.default_rng(seed)
    f = np.clip(_grain(n, seed) * .75 + .08, 0, 1)
    x = T.done(T.paint(base, dark, light, f))
    for _ in range(3800):
        p, a, k = r.integers(0, n, 2), r.uniform(2.5, 11) * r.uniform(.5, 1), r.uniform(.72, 1.35)
        c = T.rgb(base) * k
        ax, rot = (int(a * 8), int(a * r.uniform(5, 8))), float(r.uniform(0, 180))
        for d, q, s in ((1.8, c * .45, 1.05), (0, c, 1), (-1.6, c * 1.30, .55)):
            cv2.ellipse(x, [int((v + d) * 8) for v in p], (int(ax[0] * s), int(ax[1] * s)), rot, 0, 360, [int(min(255, v)) for v in q], -1, cv2.LINE_AA, 3)
    for _ in range(stones):
        p, a, k = r.integers(0, n, 2), r.uniform(1.5, 5), r.uniform(.8, 1.25)
        for d, q in ((1.4, T.rgb(dark) * .7), (0, (T.rgb(base) * .5 + np.array([168, 156, 140]) * .5) * k), (-1, (T.rgb(base) * .4 + np.array([205, 194, 176]) * .6) * k)):
            cv2.circle(x, [int((v + d) * 8) for v in p], int(a * 8 * (1 if d >= 0 else .5)), [int(min(255, v)) for v in q], -1, cv2.LINE_AA, 3)
    for _ in range(260):
        p, a, L = r.integers(0, n, 2), r.uniform(0, 6.28), r.uniform(12, 46)
        cv2.line(x, [int(q) for q in p], (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), [int(q) for q in np.array([190, 158, 100]) * r.uniform(.6, 1.1)], 2, cv2.LINE_AA)
    if moss:
        m = np.clip((T.noise(n, 8, seed + 7, 4) - (1 - moss)) * 5, 0, 1) * (.65 + .35 * T.noise(n, 120, seed + 8, 2))
        g = T.paint("#6f9a35", "#35581f", "#b3cf58", T.noise(n, 150, seed + 12, 3))
        x = T.done(x * (1 - m[..., None]) + g * m[..., None])
    return x


def _veins(n, cells, seed, w=None):
    """net of cracks 0..1 (1 = in a crack), wraps round"""
    w = w or n
    r = np.random.default_rng(seed)
    a, b = int(cells * w / n), cells
    P = (np.stack(np.meshgrid(np.arange(a), np.arange(b)), 2).reshape(-1, 2) + r.uniform(.05, .95, (a * b, 2))) / [a, b]
    m = np.full((n * 3 // 2, w * 3 // 2), 255, np.uint8)
    ids = []
    for q in P:
        for dx in (0, 1):
            for dy in (0, 1):
                X, Y = int((q[0] + dx) * w - w * .25), int((q[1] + dy) * n - n * .25)
                if 0 <= X < m.shape[1] and 0 <= Y < m.shape[0]:
                    m[Y, X] = 0
    _, lab = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    e = ((lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))).astype(np.float32)
    e = e[n // 4:n // 4 + n, w // 4:w // 4 + w]
    del ids
    return e


def _asphalt(n=2048, seed=31, base="#9c9994"):
    """old pale asphalt, 3.5 m square: a dense mix of small worn stones, nothing big enough to show the tile"""
    r = np.random.default_rng(seed)
    f = np.clip(T.noise(n, 14, seed, 4) * .40 + T.noise(n, 90, seed + 1, 3) * .30 + T.noise(n, 420, seed + 2, 2) * .30, 0, 1)
    x = T.done(T.paint(base, "#7f7b78", "#b5b0a8", f))
    m = 74000
    P, A, K = r.integers(0, n, (m, 2)), np.sort(r.uniform(1.15, 1.95, m) ** 2.1)[::-1], r.uniform(.70, 1.26, m)
    H_ = r.integers(0, 5, m)
    tone = np.array([[1.05, 1, .92], [.96, .99, 1.05], [1, 1, 1], [1.1, .98, .88], [.90, .93, .98]])
    for p, a, k, h in zip(P, A, K, H_):
        b = x[p[1], p[0]].astype(float)
        c = np.minimum(255, T.rgb(base) * tone[h] * k * .75 + b * .25)
        cv2.circle(x, [int((v + a * .35) * 8) for v in p], int(a * 8.6), [int(v) for v in b * .72], -1, cv2.LINE_AA, 3)
        cv2.circle(x, [int(v * 8) for v in p], int(a * 7), [int(v) for v in c], -1, cv2.LINE_AA, 3)
    return x


def _wear(n=1024, seed=35, tracks=(-.82, .82)):
    """what traffic leaves, 7 m across and 14 m along, see-through: dark tyre tracks, an oil line, damp patches, dust along the sides"""
    u = ((np.arange(n) + .5) / n * 7 - 3.5)[None, :] + (T.noise(n, 3, seed + 3, 3)[:, :1] - .5) * .24
    tr = sum(np.exp(-((u - t) / .19) ** 2) + .55 * np.exp(-((u - t * 1.18) / .10) ** 2) for t in tracks) * (.55 + .75 * T.noise(n, 9, seed + 4, 3))
    oil = np.exp(-(u / .15) ** 2) * np.clip(T.noise(n, 13, seed + 5, 3) * 2.0 - .8, 0, 1)
    damp = np.clip(T.noise(n, 5, seed + 6, 5) * 2.2 - 1.25, 0, 1)
    dark = np.clip(.34 * tr + .50 * oil + .30 * damp, 0, .62)
    dust = np.clip((np.abs(u) - 1.5) / .9, 0, 1) * np.clip(T.noise(n, 7, seed + 7, 4) * 1.6 - .35, 0, 1) * .55
    rim = np.clip((3.40 - np.abs(u)) * 3, 0, 1)
    a = np.clip(dark + dust, 0, .8)
    c = (T.rgb("#38343b") * dark[..., None] + T.rgb("#c4b08c") * dust[..., None]) / np.maximum(dark + dust, 1e-3)[..., None]
    return T.done(np.dstack([c, a * rim * 255]))


def _clay(n=2048, seed=41, span=5.0, rut=.72):
    """red clay over the full width (span metres across, 5 m along): damp ruts, dry crumbly crown, wheel lines, hoof marks, green middle"""
    r = np.random.default_rng(seed)
    f = np.clip(_grain(n, seed) * .85 + .05, 0, 1)
    x = T.paint("#b5613a", "#7c3a26", "#dc9661", f)
    u = (np.arange(n) + .5) / n * span - span / 2
    U = u[None, :] + (T.noise(n, 4, seed + 3, 3)[:, :1] - .5) * .12
    wet = sum(np.exp(-((U - t) / .17) ** 2) for t in (-rut, rut))
    x = x * (1 - .36 * wet * (.7 + .6 * T.noise(n, 10, seed + 4, 3)))[..., None]
    for t in (-rut, rut):
        for o in (-.10, -.05, 0, .055, .11):                      # lines pressed by the rims
            d = np.exp(-((U - t - o) / .010) ** 2) * np.clip(T.noise(n, 9, seed + int(o * 1000) + 60, 3) * 1.8 - .5, 0, 1)
            x = x * (1 - .34 * d)[..., None]
    x = T.done(x)
    for _ in range(5200):
        p, a, k = r.integers(0, n, 2), r.uniform(2, 9) * r.uniform(.4, 1), r.uniform(.8, 1.28)
        c = x[p[1], p[0]].astype(float) * k
        for d, q, s in ((1.8, c * .55, 1.0), (0, c, 1), (-1.4, c * 1.18, .5)):
            cv2.ellipse(x, [int((v + d) * 8) for v in p], (int(a * 8 * s), int(a * 6 * s)), float(r.uniform(0, 180)), 0, 360, [int(min(255, v)) for v in q], -1, cv2.LINE_AA, 3)
    e = cv2.dilate(_veins(n, 22, seed + 6), np.ones((2, 2), np.uint8)) * np.clip(T.noise(n, 5, seed + 8, 3) * 2.6 - 1.2, 0, 1) * (1 - np.clip(wet, 0, 1))
    x = x * (1 - .5 * cv2.GaussianBlur(e, (0, 0), .8))[..., None]
    m = np.clip((np.exp(-(U / .24) ** 2) + np.clip((np.abs(U) - 1.45) / .5, 0, 1)) * 1.5 + T.noise(n, 26, seed + 9, 4) * .9 - 1.15, 0, 1)
    g = T.paint("#558a28", "#31591a", "#8dbb42", T.noise(n, 170, seed + 10, 3))
    return T.done(x * (1 - m[..., None]) + g * m[..., None])


def _rocky(base="#a5a19b", n=1024, seed=51, specks=("#2f2d33", "#efe9dd", "#c79f8e"), nsp=9000, size=2.6, pits=140, stain=.25, lichen=0, contrast=1.0, moss=0.0, mix=.62):
    """granite, concrete: grain, coloured crystals, pits with a lit lip, rain stains, rosettes of lichen"""
    r = np.random.default_rng(seed)
    f = _grain(n, seed)
    x = T.rgb(base) * (.80 + .40 * f * contrast)[..., None]
    st = T.strokes(n, 260, 200, 16, math.pi / 2, .10, seed + 3)
    x = T.done(x * (1 - stain * np.clip(T.blur(st, 6) * 1.6, 0, 1))[..., None])
    cols = [T.rgb(c) for c in specks]
    for _ in range(nsp):
        p, c = r.integers(0, n, 2), cols[int(r.integers(len(cols)))] * r.uniform(.8, 1.15)
        a = r.uniform(.5, 1) * size
        c = c * mix + x[p[1], p[0]] * (1 - mix)
        cv2.ellipse(x, [int(v * 8) for v in p], (int(a * 8), int(a * r.uniform(4, 8))), float(r.uniform(0, 180)), 0, 360, [int(min(255, v)) for v in c], -1, cv2.LINE_AA, 3)
    for _ in range(pits):
        p, a, rot = [int(q) for q in r.integers(0, n, 2)], r.uniform(3, 11), float(r.uniform(0, 180))
        b = x[p[1], p[0]].astype(float)
        cv2.ellipse(x, (p[0] + 2, p[1] + 2), (int(a * 1.2), int(a * .8)), rot, 0, 360, [int(min(255, v)) for v in b * 1.25], -1, cv2.LINE_AA)
        cv2.ellipse(x, tuple(p), (int(a * 1.15), int(a * .75)), rot, 0, 360, [int(v) for v in b * .58], -1, cv2.LINE_AA)
    if moss:
        m = np.clip((T.noise(n, 7, seed + 17, 4) - (1 - moss)) * 4, 0, 1) * (.6 + .4 * T.noise(n, 110, seed + 18, 2))
        g = T.paint("#74963a", "#3d5a22", "#b3c95e", T.noise(n, 140, seed + 19, 3))
        x = T.done(x * (1 - m[..., None]) + g * m[..., None])
    for k in range(lichen):
        c0, R0 = r.uniform(0, n, 2), r.uniform(16, 70)
        col = T.rgb([("#b9c24e"), ("#8fb06a"), ("#e0b63c"), ("#c9d3a8")][k % 4])
        for _ in range(int(10 + R0 * .9)):
            a, d = r.uniform(0, 6.283), R0 * r.uniform(0, 1) ** .6
            p = (c0 + np.array([math.cos(a), math.sin(a)]) * d) % n
            q = col * r.uniform(.78, 1.16)
            s = r.uniform(3.5, 9)
            cv2.circle(x, [int((v + 1.5) * 8) for v in p], int(s * 8), [int(v) for v in x[int(p[1]), int(p[0])] * .7], -1, cv2.LINE_AA, 3)
            cv2.circle(x, [int(v * 8) for v in p], int(s * 8), [int(min(255, v)) for v in q], -1, cv2.LINE_AA, 3)
    return x


def _yellow(n=1024, seed=61):
    """traffic yellow worn through to the concrete"""
    b = _rocky("#b9b2a4", n, seed, ("#8d8577", "#ddd6c6"), 5000, 2.4, 90, .2).astype(np.float32)
    m = np.clip((T.noise(n, 11, seed + 1, 5) * .75 + T.noise(n, 90, seed + 2, 2) * .25 - .26) * 9, 0, 1)
    y = T.rgb("#f3b91f") * (.84 + .24 * T.noise(n, 26, seed + 3, 4))[..., None]
    lip = np.clip(T.blur(m, 1.2) - T.blur(np.roll(m, (3, 3), (0, 1)), 1.2), -1, 1)
    return T.done(b * (1 - m[..., None]) + y * m[..., None] + 46 * lip[..., None])


def _font(size):
    """a serif face for cut letters where the computer has one, else the skill's own"""
    from PIL import ImageFont
    for f in ("timesbd.ttf", "Times New Roman Bold.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf", T.FONT):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _marks(n, seed, rows=9):
    """rows of worn chisel marks, 0..1: they stand like lettering and spell nothing"""
    r = np.random.default_rng(seed)
    k = np.zeros((n, n), np.float32)
    h = int(n * .050)
    for i in range(rows):
        y0 = int(n * (.205 + .070 * i))
        W = n * min(.74, .046 * int(r.integers(10, 24)))
        x = (n - W) / 2
        while x < (n + W) / 2 - h * .5:
            w = h * r.uniform(.42, .78)
            if r.random() < .17:                                  # a gap between two groups of marks
                x += w * 1.1
                continue
            cx = [x, x + w / 2, x + w]
            cy = [y0, y0 + h / 2, y0 + h]
            for _ in range(int(r.integers(2, 5))):                # each mark: a few strokes between the corners and middles of its cell
                a, b = r.integers(0, 3, 2), r.integers(0, 3, 2)
                if a[0] == b[0] and a[1] == b[1]:
                    continue
                cv2.line(k, (int(cx[a[0]] * 8), int(cy[a[1]] * 8)), (int(cx[b[0]] * 8), int(cy[b[1]] * 8)), 1.0, max(2, int(h * r.uniform(.13, .20))), cv2.LINE_AA, 3)
            x += w + h * .22
    return k


def _marble(n=1024, seed=71, lines=None):
    """the face of the tablet, .8 m across and 1.2 m high on a square picture: grey veins, brown runs, moss at the top.
    lines: None = nine rows of worn marks that spell nothing, () = a bare face, or up to nine short rows of words in capitals, cut and worn"""
    r = np.random.default_rng(seed)
    x = T.paint("#ded8c8", "#b3ac9c", "#f3eee0", np.clip(_grain(n, seed) * .9, 0, 1))
    v = np.abs(T.noise(n, 3, seed + 1, 5) - .5)
    x = x * (1 - .26 * np.exp(-(v / .018) ** 2))[..., None]
    st = np.clip(T.blur(T.strokes(n, 90, 420, 26, math.pi / 2, .05, seed + 2), 7) * 1.5, 0, 1)[..., None]
    x = x * (1 - st * .5) + x * np.array([.72, .60, .42]) * st * .5
    top = np.linspace(1, 0, n)[:, None, None]
    m = np.clip((T.noise(n, 7, seed + 4, 4)[..., None] - .55) * 4, 0, 1) * np.clip(1.2 - np.abs(top - .02) * 3.2, 0, 1) ** 1
    x = T.done(x * (1 - m * .7) + T.rgb("#7c9247") * m * .7)
    if lines is None:
        k = _marks(n, seed + 5)
    else:
        from PIL import Image, ImageDraw
        im = Image.new("L", (n, n), 0)
        f = _font(84)
        for i, t in enumerate(list(lines)[:9]):                   # the picture is squeezed: .8 m across, 1.2 m high
            z = Image.new("L", (int(n * 2.2), 120), 0)
            w = ImageDraw.Draw(z).textlength(t, font=f)
            ImageDraw.Draw(z).text((0, 8), t, fill=255, font=f)
            z = z.crop((0, 0, int(w) + 2, 108))
            W = int(n * min(.74, .046 * len(t)))
            if W > 4:
                z = z.resize((W, int(n * .058)), Image.LANCZOS)
                im.paste(z, ((n - W) // 2, int(n * (.20 + .070 * i))))
        k = np.asarray(im, float) / 255
    k = k * np.clip(.55 + .9 * T.noise(n, 11, seed + 6, 3), .35, 1)      # worn here and there
    x = np.asarray(x, float)
    lit = np.roll(np.roll(k, 3, 0), 3, 1)
    x = x * (1 + .16 * np.clip(lit - k, 0, 1))[..., None] * (1 - .62 * k)[..., None]
    return T.done(x)


def _railwood(n=512, seed=85):
    """weathered grey-brown timber, the grain along u: long streaks, a few knots, checks"""
    f = T.noise(n, 3, seed, 3) * .35
    g = np.clip(.5 + T.strokes(n, 900, 240, 3, 0, .03, seed + 2) * .34 + (T.noise(n, 6, seed + 3, 3) - .5) * .5, 0, 1)
    x = T.paint("#9a8468", "#5f4c3a", "#cdb994", np.clip(g * .8 + f * .3, 0, 1))
    r = np.random.default_rng(seed)
    x = T.done(x)
    for _ in range(7):                                             # knots
        c, a = r.integers(20, n - 20, 2), int(r.uniform(5, 11))
        cv2.ellipse(x, [int(v) for v in c], (a * 2, a), 0, 0, 360, (70, 52, 40), -1, cv2.LINE_AA)
        cv2.ellipse(x, [int(v) for v in c], (a * 3, a + 5), 0, 0, 360, (112, 92, 70), 2, cv2.LINE_AA)
    for _ in range(26):                                            # drying checks along the grain
        c, L = r.integers(0, n, 2), int(r.uniform(30, 150))
        cv2.line(x, (int(c[0]), int(c[1])), (int(c[0] + L), int(c[1] + r.normal(0, 3))), (62, 48, 38), 1, cv2.LINE_AA)
    return x


def _leaftex(n=256, seed=81):
    """a dry oak leaf: pale veins, browner rim, spots. u across, v from stalk to tip"""
    r = np.random.default_rng(seed)
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    v = 1 - v
    f = T.noise(n, 7, seed, 4)
    d = np.abs(u - .5) * 2
    l = .80 + .28 * (f - .5) - .20 * d ** 2
    c = l[..., None] * np.array([1, .97, .92])
    y = np.minimum(1, np.exp(-(d / .045) ** 2) + sum(np.exp(-((v - (k + d * .16)) / .010) ** 2) * (d < .85) for k in (.12, .27, .42, .57, .72, .86)) * .7)
    c = c * (1 + .34 * y[..., None])
    x = T.done(c * 240)
    for _ in range(40):
        p = [int(q) for q in r.integers(0, n, 2)]
        cv2.circle(x, p, int(r.integers(1, 5)), [int(q) for q in x[p[1], p[0]] * .6], -1, cv2.LINE_AA)
    return x


def _iron(n=512, seed=91):
    f = np.clip(T.noise(n, 9, seed, 5), 0, 1)
    x = T.paint("#5a4a48", "#37333c", "#94573a", f)
    return T.done(x * (.86 + .28 * T.noise(n, 90, seed + 1, 2))[..., None])


def _petal(n=128):
    v = np.linspace(1, 0, n)[:, None, None]
    u = np.linspace(-1, 1, n)[None, :, None]
    l = .70 + .30 * np.clip(v * 1.6, 0, 1) - .10 * np.abs(np.sin(u * 9)) * (1 - v * .5)
    return T.done(l * np.array([1, .99, .98]) * 255 * np.ones((n, n, 1)))


def mats(S):
    """all materials of this file; safe to call more than once"""
    if "gw_moss" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "gw_" + name, fn, *a, **k)
    S.mat("turf", "#97cf45", g("turf2", _turf), 7.0, .95, bump=.6)
    S.mat("thatch", "#649432", g("turf2", _turf), 5.0, .98, bump=.6)
    bl = g("blade1", _bladetex)
    S.mat("blade", "#a0dc48", bl, 1.0, .75, wind=.035, root=True, leafy=True)
    S.mat("meadow", "#a3c84a", bl, 1.0, .8, wind=.07, root=True, leafy=True)
    S.mat("straw", "#e8cc83", bl, 1.0, .85, wind=.06, root=True, leafy=True)
    S.mat("weed", "#7db548", bl, 1.0, .8, wind=.045, root=True, leafy=True)
    S.mat("gw_stem", "#5f9a35", rough=.8, leafy=True)
    pt = g("petal1", _petal)
    for n, c in (("gw_white", "#fffaf0"), ("gw_gold", "#ffc81e"), ("gw_red", "#f03a22"), ("gw_blue", "#4c74f2"), ("gw_pink", "#f4a0c0"), ("gw_violet", "#8a4fd8"), ("gw_purple", "#c04fc4")):
        S.mat(n, c, pt, 1.0, .7, leafy=True)
    S.mat("gw_eye", "#f2a51c", rough=.8)
    S.mat("gw_dark", "#33213a", rough=.8)
    S.mat("sett", "#b4b6bd", g("sett1", _setts), 1.0, .62, bump=.8)
    S.mat("gw_joint", "#ffffff", g("joint2", _earth, "#5b4a3a", "#33281f", "#8a745a", .46, 1024, 22, 800), 1.6, .98, bump=.8)
    S.mat("gw_moss", "#86ad3f", g("mossy1", _earth, "#b8c0a0", "#6d7a5c", "#f2f4dc", 0, 512, 23, 0), .30, .98, bump=.9)
    S.mat("asphalt", "#ffffff", g("asphalt4", _asphalt), .5, .92, bump=.9)       # uv is metres / 7, so one picture covers 3.5 m
    S.mat("gw_wear", "#ffffff", g("wear2", _wear), 1.0, .85, alpha=.99)
    S.mat("gw_patch", "#ffffff", g("patch3", _asphalt, 1024, 33, "#77757a"), 1.75, .88, bump=.8)
    S.mat("gw_tar", "#45424a", rough=.5)
    S.mat("gw_crack", "#322c2b", rough=.98)
    S.mat("gw_lip", "#b9b3a8", rough=.95)
    S.mat("kerb", "#ffffff", g("conc1", _rocky, "#c0b8a8", 1024, 52, ("#8f8779", "#e6dfcf", "#a8937c"), 6500, 3.2, 150, .30, 0, 1.0, .10), 1.3, .9, bump=.8)
    S.mat("kerb_yellow", "#ffffff", g("kerby1", _yellow), 1.3, .8, bump=.7)
    S.mat("clay", "#ffffff", g("clay2", _clay), 1.0, .95, bump=.9)
    S.mat("gw_earth", "#ffffff", g("redearth1", _earth, "#a3552f", "#642c1c", "#d68a55", 0, 1024, 42, 500), 1.3, .97, bump=.9)
    S.mat("soil", "#ffffff", g("soil2", _earth, "#5e4432", "#2e1f19", "#93704d", 0, 1024, 24, 170), 1.3, .98, bump=.9)
    S.mat("mulch", "#d58a55", g("mossy1", _earth, "#b8c0a0", "#6d7a5c", "#f2f4dc", 0, 512, 23, 0), .30, .95, bump=.9)
    S.mat("gw_pebble", "#bdb4a6", rough=.85)
    S.mat("granite", "#ffffff", g("granite3", _rocky, "#a19d9d", 1024, 53, ("#45424c", "#efe9e0", "#c99c8c"), 26000, 2.5, 40, .14, 22, 1.35, .14, .55), 1.05, .85, bump=.5)
    S.mat("chain", "#ffffff", g("iron1", _iron), .35, .42, metal=.45, bump=.5)
    S.mat("gw_lichen", "#c3c850", g("mossy1", _earth, "#b8c0a0", "#6d7a5c", "#f2f4dc", 0, 512, 23, 0), .18, .95, bump=.9)
    S.mat("marble", "#ffffff", g("marble1", _rocky, "#d6d0c0", 1024, 72, ("#b0a998", "#f1ecde"), 2600, 3.0, 60, .45, 0, 1.1, .16), 1.0, .6, bump=.5)
    S.mat("gw_face", "#ffffff", g("face4", _marble), 1.0, .6, bump=.9)
    S.mat("gw_wall", "#ffffff", g("wall1", _rocky, "#b9b0a2", 1024, 54, ("#8b8274", "#ded6c5", "#a08a72"), 5200, 3.6, 170, .42, 0, 1.2, .30), 1.5, .92, bump=.8)
    lf = g("leaf1", _leaftex)
    S.mat("fallen", "#c8743a", lf, 1.0, .75, leafy=True)
    S.mat("frost", "#e3ecfb", g("frost1", _rocky, "#eef2fa", 1024, 55, ("#ffffff", "#cfdcf4"), 6000, 2.6, 0, .0), 1.2, .55, bump=.5)
    S.mat("vine", "#5da23c", lf, 1.0, .7, wind=.008, leafy=True)
    S.mat("gw_wood", "#7a5a40", rough=.95)
    S.mat("gw_gravel", "#ffffff", g("gravel1", _earth, "#d6c49e", "#a08c66", "#f4e8c8", 0, 1024, 26, 5200), 1.6, .95, bump=.8)
    S.mat("gw_rail", "#ffffff", g("rail1", _railwood), 1.0, .88, bump=.7)


# ---------------------------------------------------------------- 1, 2: the lawn
def terrain(S, H, x0, x1, z0, z1, mat="turf", step=1.0, node=None):
    """the base surface; the picture on it is bent and turned so that its repeat never lines up"""
    mats(S)
    H = H or _flat
    x, z = np.meshgrid(np.linspace(x0, x1, max(2, int(round((x1 - x0) / step)) + 1)), np.linspace(z0, z1, max(2, int(round((z1 - z0) / step)) + 1)))
    m = _up(sheet(np.stack([x, H(x, z), z], 2)))
    x, z = m.v[:, 0], m.v[:, 2]
    a, b = .83 * x - .56 * z, .56 * x + .83 * z
    m.uv = np.stack([a + 2.1 * np.sin(b * .19 + 1) + 1.0 * np.sin(a * .33 + b * .12), b + 2.3 * np.sin(a * .16 + 2) + .9 * np.sin(b * .37 - a * .10)], 1)
    S.add(m, mat, shadow=False, node=node)
    return m


def _sow(r, inside, box, n, focus, fall, edge=.16, want=1.3):
    """n places inside an area: denser along its edges and round the point focus"""
    x0, x1, z0, z1 = box
    X, Z, got = [], [], 0
    dist = lambda x, z: np.zeros(len(x)) if focus is None else np.hypot(x - focus[0], z - focus[-1]) / fall
    for _ in range(60):
        x, z = r.uniform(x0, x1, n * 2), r.uniform(z0, z1, n * 2)
        k = np.broadcast_to(np.asarray(inside(x, z), bool), x.shape) & (r.random(len(x)) < 1 / (1 + dist(x, z) ** 2))
        X.append(x[k])
        Z.append(z[k])
        got += int(k.sum())
        if got > n * want:
            break
    x, z = np.concatenate(X), np.concatenate(Z)
    L, out = np.zeros((len(x), 2)), np.zeros(len(x), bool)
    for a in np.arange(8) * math.pi / 4:
        d = np.array([math.cos(a), math.sin(a)]) * edge
        q = ~np.broadcast_to(np.asarray(inside(x + d[0], z + d[1]), bool), x.shape)
        L[q] += d / edge
        out |= q
    L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1)
    if len(x) > n:
        k = np.argsort(-r.random(len(x)) ** (1 / (1 + 1.5 * out)))[:n]
        x, z, L, out = x[k], z[k], L[k], out[k]
    return x, z, L, out, dist(x, z)


def _grow(S, x, z, L, out, dist, H, h, r, seed, mat, node, posts, meshes, base, patch=(.66, .80), lean=(.17, .13), warm=((1.32, 1.08, .56), (.72, .94, .98)), high=(.70, .55)):
    """plants the clumps: height, lean and colour drift slowly over the ground, so the lawn is never one flat green"""
    n = len(x)
    f1, f2, f3 = vn(x, z, 2.6, seed), vn(x, z, .75, seed + 1), vn(x, z, 7.5, seed + 2)
    s = h / base * (high[0] + high[1] * vn(x, z, 1.7, seed + 3)) * r.uniform(.78, 1.22, n) * (1 + .20 * out)
    if posts is not None:
        for p in posts:
            s *= 1 + .42 * np.exp(-(np.hypot(x - p[0], z - p[-1]) / .30) ** 2)
    far = np.clip((1 + dist ** 2) ** .36, 1, 2.6)
    a = 6.283 * vn(x, z, 3.4, seed + 4) * 1.6
    up = np.stack([np.cos(a) * lean[0] + r.normal(0, lean[1], n) + L[:, 0] * .52, np.ones(n), np.sin(a) * lean[0] + r.normal(0, lean[1], n) + L[:, 1] * .52], 1)
    t = np.clip(.5 + 1.0 * (f1 - .5) + .45 * (f2 - .5) + .6 * (f3 - .5) + r.normal(0, .15, n), 0, 1)[:, None]
    c = (np.array(warm[0]) * t + np.array(warm[1]) * (1 - t)) * (patch[0] + patch[1] * np.clip(.6 * f2 + .4 * f1 + r.normal(0, .12, n), 0, 1))[:, None]
    y = H(x, z)
    k = r.integers(0, len(meshes), n)
    for j, m in enumerate(meshes):
        q = k == j
        S.scatter(m, mat, np.stack([x, y - .008, z], 1)[q], up=up[q], spin=r.uniform(0, 360, int(q.sum())), scale=np.stack([s ** .45 * far, s * far ** .35, s ** .45 * far], 1)[q], color=c[q], node=node, shadow=False)


def _stalks(S, x, z, H, h, r, node, mat="straw", tint=None):
    """dry seed stalks with nodding heads: 21 triangles each"""
    if not len(x):
        return
    ms = []
    for k in range(3):
        q = np.random.default_rng(50 + k)
        ln = .10 + .10 * k
        st = _blade((0, 0, 0), 0, 1.0, .016, ln, 3, 2, .1)
        hd = []
        for j in range(9):                                        # a head of small spikelets, turn by turn round the stem
            y0 = .62 + .038 * j
            hd.append(_blade((ln * y0 ** 1.7, y0, 0), j * 2.5 + k, .092 - .004 * j, .021, .030 - .002 * j, 2, 2 + j % 5, .4))
        q = _stack([st] + hd)
        q.uv[:, 1] = np.clip(.45 + q.v[:, 1] * .5, .45, .97)
        ms.append(q)
    n, k = len(x), r.integers(0, 3, len(x))
    c = np.stack([r.uniform(.78, 1.12, n), r.uniform(.72, 1.05, n), r.uniform(.6, 1.0, n)], 1) if tint is None else tint
    for j in range(3):
        q = k == j
        sc = h * r.uniform(.75, 1.25, int(q.sum()))
        S.scatter(ms[j], mat, np.stack([x, H(x, z), z], 1)[q], up=_tilt(r, n, .13)[q], spin=r.uniform(0, 360, int(q.sum())), scale=np.stack([np.sqrt(sc), sc, np.sqrt(sc)], 1), color=c[q], node=node, shadow=False)


def _under(S, inside, H, box, node, step=.34):
    """a dark matted layer 2 cm above H where grass grows, so that no bright turf shows between the blades close to the camera"""
    nx, nz = (max(2, int((b - a) / step)) for a, b in (box[:2], box[2:]))
    X, Z = np.meshgrid(np.linspace(box[0], box[1], nx), np.linspace(box[2], box[3], nz))
    X, Z = X + .09 * np.sin(Z * 5 + X * 3), Z + .09 * np.sin(X * 5 - Z * 2)
    m = _up(sheet(np.stack([X, H(X, Z) + .020, Z], 2)))
    k = np.broadcast_to(np.asarray(inside(m.v[:, 0], m.v[:, 2]), bool), len(m.v))
    i = m.i[k[m.i].all(1)]
    if len(i):
        x, z = m.v[:, 0], m.v[:, 2]
        S.add(Mesh(m.v, i, m.n, np.stack([x * .8 - z * .6 + .8 * np.sin(z * .4), x * .6 + z * .8 + .8 * np.sin(x * .4)], 1)), "thatch", node=node, shadow=False)


def lawn(S, inside, H, box=(-10, 10, -10, 10), n=40000, h=.22, seed=1, mat="blade", node=None, posts=None, focus=None, fall=12.0, straw=.012, under=True):
    """thick grass on every point where inside(x, z) is True. posts = (x, z) places where it grows taller.
    focus = (x, z): plants thin out with the distance from there (half at `fall` metres) and get bigger, for lawns that run to the horizon.
    10 triangles a clump, 21 a straw stalk (straw = share of the clumps). under = a dark matted layer (material thatch) 2 cm above H"""
    mats(S)
    H, r = H or _flat, np.random.default_rng(seed)
    if under:
        _under(S, inside, H, box, node)
    x, z, L, out, dist = _sow(r, inside, box, n, focus, fall)
    ms = [_clump(100 + k, 5, .22, .024, .058, .50, 2) for k in range(5)]
    _grow(S, x, z, L, out, dist, H, h, r, seed, mat, node, posts, ms, .22)
    k = int(len(x) * straw)
    if k:
        w = vn(x, z, 1.5, seed + 9) + .25 * out + r.uniform(0, .25, len(x))
        q = np.argsort(-w)[:k * 3]
        q = q[r.permutation(len(q))[:k]]
        _stalks(S, x[q], z[q], H, h * 1.75, r, node)
    return len(x)


def meadow(S, inside, H, box=(-14, 14, -14, 14), n=24000, h=.50, seed=2, mat="meadow", node=None, posts=None, focus=None, fall=12.0, straw=.11, under=True):
    """long wild grass with seed heads, never mown: 12 triangles a clump, 21 a stalk; settings as for lawn (h = height of the grass, straw = share of
    seed stalks). under = lays a dark matted layer (material thatch) 2 cm above H below the grass, so that no bright turf shows between the long blades"""
    mats(S)
    H, r = H or _flat, np.random.default_rng(seed)
    if under:
        _under(S, inside, H, box, node)
    x, z, L, out, dist = _sow(r, inside, box, n, focus, fall, .22)
    ms = [_clump(200 + k, 4, .50, .030, .085, .62, 3) for k in range(5)]
    _grow(S, x, z, L, out, dist, H, h, r, seed, mat, node, posts, ms, .50, (.66, .66), (.30, .17), ((1.35, 1.05, .60), (.62, .92, .86)), (.55, .75))
    k = int(len(x) * straw)
    if k:
        w = vn(x, z, 2.4, seed + 9) + r.uniform(0, .45, len(x))
        q = np.argsort(-w)[:int(k * 2.2)]
        q = q[r.permutation(len(q))[:k]]
        _stalks(S, x[q], z[q], H, h * 1.5, r, node)
    return len(x)


# ---------------------------------------------------------------- 3: flowers
def _petals(n, r0, L, w, cup, y, off=0.0, tip=.35, seed=0, tri=2, wide=.6):
    """a ring of petals round +y; cup > 0 = they rise. tri=2 pointed, tri=4 broad and round"""
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = off + k * 6.283 / n + r.uniform(-.10, .10)
        d, s = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
        l, c = L * r.uniform(.88, 1.1), cup + r.uniform(-.10, .10)
        P = lambda t, q, lift=0.0: d * (r0 + l * t * math.cos(c)) + s * q * w * .5 + [0, y + l * t * math.sin(c) - l * .22 * t * t + lift, 0]
        if tri == 2:
            V, U, I = [P(0, 0), P(wide, 1), P(wide, -1), P(1, 0)], [[.5, .02], [.9, wide], [.1, wide], [.5, .97]], [[0, 1, 2], [1, 3, 2]]
        else:
            V, U = [P(0, .3), P(0, -.3), P(.6, 1, .01 * l), P(.6, -1, .01 * l), P(1, .5), P(1, -.5)], [[.6, .02], [.4, .02], [.95, .6], [.05, .6], [.75, .97], [.25, .97]]
            I = [[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]]
        N = np.array([d * -.25 * math.sin(c) + [0, 1, 0] + s * q * .25 for q in ((0, 1, -1, 0) if tri == 2 else (.3, -.3, 1, -1, .5, -.5))])
        out.append(Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True), U))
    return _stack(out)


def _knob(r, y, seg=7, sq=.6, rings=3):
    m = lathe([(r * math.cos(t), y + r * sq * math.sin(t)) for t in np.linspace(-.5, math.pi / 2 - .001, rings + 1)], seg)
    return m.outward()


def _stalk(h, bend=.05, r=.006):
    p = np.array([[0, 0, 0], [bend * .3, h * .5, 0], [bend, h, 0]])
    return tube(p, [r, r * .85, r * .7], 3, False)


def _foliage(h, n, L, w, seed=0, y=.02):
    r = np.random.default_rng(seed)
    return _stack([_blade((0, y, 0), k * 6.283 / n + r.uniform(-.4, .4), L * r.uniform(.5, .8), w, L * r.uniform(.6, 1), 3, 1) for k in range(n)])


def _flower(kind, seed=0):
    """parts of one flower with its head at 1 x stem height; list of (mesh, material)"""
    sh = lambda m, x=0.0, y=0.0, z=0.0, rx=0.0, rz=0.0: m.move((x, y, z), (rx, 0, rz))
    if kind == "daisy":
        h, t = .27, (10, 0, -14)
        return [(_stalk(h, .03), "gw_stem"), (_foliage(h, 3, .12, .03, seed), "gw_stem"),
                (_petals(12, .012, .046, .022, .12, 0, seed=seed).move((.03, h, 0), t), "gw_white"), (_knob(.018, -.002).move((.03, h + .002, 0), t), "gw_eye")]
    if kind == "dandelion":
        h = .25
        return [(_stalk(h, .02), "gw_stem"), (_foliage(h, 5, .17, .045, seed, .005), "gw_stem"),
                (_stack([_petals(13, .006, .038, .013, .20, 0, seed=seed), _petals(11, .004, .030, .013, .65, .004, .2, seed=seed + 1)]).move((.02, h, 0), (6, 0, -8)), "gw_gold"),
                (_knob(.013, .004, 6, .9, 2).move((.02, h, 0)), "gw_eye")]
    if kind == "poppy":
        h, t = .40, (12, 0, -16)
        return [(_stalk(h, .05), "gw_stem"), (_foliage(h, 4, .16, .025, seed), "gw_stem"),
                (_stack([_petals(4, .006, .062, .078, .42, 0, seed=seed, tri=4), _petals(3, .004, .050, .066, .85, .004, .8, seed=seed + 1, tri=4)]).move((.05, h, 0), t), "gw_red"),
                (_knob(.014, .012, 6, 1.1, 2).move((.05, h, 0), t), "gw_dark")]
    if kind == "blue":
        h, t = .36, (8, 0, -12)
        return [(_stalk(h, .04), "gw_stem"), (_foliage(h, 3, .15, .016, seed), "gw_stem"),
                (_stack([_petals(9, .008, .044, .026, .35, 0, seed=seed, wide=.8), _petals(6, .004, .026, .016, 1.0, .004, .3, seed=seed + 1)]).move((.04, h, 0), t), "gw_blue"),
                (_knob(.010, .010, 5, 1.2, 2).move((.04, h, 0), t), "gw_violet")]
    if kind == "clover":
        h = .25
        lv = _stack([_petals(3, .002, .036, .036, .25, 0, .4 * k, seed=seed + k, tri=4).move((math.cos(k * 2.1) * .05, .13 + .03 * k, math.sin(k * 2.1) * .05), (8, 0, 8)) for k in range(3)])
        return [(_stalk(h, .02), "gw_stem"), (lv, "gw_stem"),
                (_stack([_petals(9, .010, .024, .014, .15, .000, seed=seed), _petals(8, .008, .024, .014, .7, .008, .3, seed=seed + 1), _petals(5, .003, .024, .014, 1.25, .014, .1, seed=seed + 2)]).move((.02, h, 0)), "gw_pink")]
    if kind == "violet":
        h = .23
        lv = _stack([_petals(1, .012 + .008 * (k % 3), .046, .044, .50, .075 + .022 * (k % 3), k * 1.05 + .4, seed=seed + k, tri=4) for k in range(6)])
        return [(_stalk(h, .03), "gw_stem"), (lv, "gw_stem"),
                (_petals(5, .003, .030, .026, .15, 0, seed=seed, tri=4).move((.03, h, 0), (0, 0, -58)), "gw_violet"), (_knob(.006, .002, 5, 1, 2).move((.03, h, 0), (0, 0, -58)), "gw_eye")]
    raise KeyError(kind)


KINDS = ("daisy", "dandelion", "poppy", "blue", "clover", "violet")


def flowers(S, places, kind, H=None, s=1.25, seed=1, node=None):
    """places: (x, z) or (x, y, z) points. kind: one of KINDS, a list of them, or "mixed". s = size. 70 to 100 triangles each"""
    mats(S)
    p = np.asarray(places, float)
    if not len(p):
        return
    x, z = p[:, 0], p[:, -1]
    y = H(x, z) if H is not None else (p[:, 1] if p.shape[1] == 3 else np.zeros(len(p)))
    r = np.random.default_rng(seed)
    ks = KINDS if kind == "mixed" else (kind,) if isinstance(kind, str) else tuple(kind)
    pick = r.integers(0, len(ks), len(p)) if len(ks) == 1 else np.minimum((vn(x, z, 1.6, seed + 5) * 1.5 - .25 + r.normal(0, .12, len(p))).clip(0, .999) * len(ks), len(ks) - 1).astype(int)
    for j, k in enumerate(ks):
        for v in range(2):
            q = np.where((pick == j) & (np.arange(len(p)) % 2 == v))[0]
            if not len(q):
                continue
            up, sp, sc, l = _tilt(r, len(q), .16), r.uniform(0, 360, len(q)), s * r.uniform(.78, 1.25, len(q)), r.uniform(.82, 1.12, len(q))
            for m, mat in _flower(k, v * 7 + 1):
                S.scatter(m, mat, np.stack([x, y, z], 1)[q], up=up, spin=sp, scale=sc, color=np.stack([l, l * r.uniform(.94, 1.04, len(q)), l], 1), node=node, shadow=False)


def sprinkle(inside, box, n, seed=1, clump=.6):
    """n places (x, z) inside an area, in loose groups: for flowers(). clump 0 = even, 1 = tight groups"""
    r = np.random.default_rng(seed)
    x0, x1, z0, z1 = box
    out = np.zeros((0, 2))
    for _ in range(80):
        x, z = r.uniform(x0, x1, n * 4), r.uniform(z0, z1, n * 4)
        k = np.broadcast_to(np.asarray(inside(x, z), bool), x.shape) & (r.random(len(x)) < np.clip((vn(x, z, 1.9, seed + 3) - clump * .72) * 4, 0, 1) + .02)
        out = np.vstack([out, np.stack([x[k], z[k]], 1)])
        if len(out) >= n:
            break
    return out[:n]


# ---------------------------------------------------------------- 4: cobbles
def _strip(p, r, s, U, yf, skirt=.16):
    """a surface along a path: U = places across (metres to the right), yf(x, z, u) = height; its two sides go down into the ground"""
    U = np.asarray(U, float)
    x, z = p[:, :1] + r[:, :1] * U, p[:, 1:] + r[:, 1:] * U
    y = yf(x, z, np.broadcast_to(U, x.shape))
    if skirt:
        y = np.concatenate([y[:, :1] - skirt, y, y[:, -1:] - skirt], 1)
        x, z, U = np.concatenate([x[:, :1], x, x[:, -1:]], 1), np.concatenate([z[:, :1], z, z[:, -1:]], 1), np.r_[U[0] - .02, U, U[-1] + .02]
    m = sheet(np.stack([x, y, z], 2))
    m.uv = np.stack([np.broadcast_to(U, x.shape), np.broadcast_to(s[:, None], x.shape)], 2).reshape(-1, 2)
    return _up(m)


def cobble_y(H, x, z, u, w):
    """top of the paving: u = metres from the middle of the street, w = its width"""
    return H(x, z) + .030 + .030 * (1 - np.clip(np.abs(2 * u / w), 0, 1) ** 2)


def _sett(seed):
    """one stone, .30 x .12 m, worn round on top: 40 triangles, its own cell of the picture"""
    r = np.random.default_rng(seed)
    sx, sz = np.array([1, 1, .72, -.72, -1, -1, -.72, .72]), np.array([-.55, .55, 1, 1, .55, -.55, -1, -1])
    j = 1 + r.normal(0, .045, 8)
    rows, uv = [], []
    c, d = seed % 2, (seed // 2) % 4
    for y, kx, kz in ((-.050, .985, .97), (-.008, 1.0, 1.0), (.012, .90, .74)):
        X, Z = sx * .15 * kx * j, sz * .06 * kz * (1 + r.normal(0, .03, 8))
        rows.append(np.stack([X, y + r.normal(0, .0015, 8) * (y > -.04), Z], 1))
        q = 1.0 if y < .01 else .86
        uv.append(np.stack([(c + .5 + X / .15 * .46 * q / kx) / 2, 1 - (d + .5 + Z / .06 * .44 * (1.0 if y < .01 else .80) / kz) / 4], 1))
    V, U = np.vstack(rows + [[[r.normal(0, .02), .0175, 0]]]), np.vstack(uv + [[[(c + .5) / 2, 1 - (d + .5) / 4]]])
    I = []
    for a in (0, 8):
        for k in range(8):
            q = (k + 1) % 8
            I += [[a + k, a + 8 + k, a + 8 + q], [a + k, a + 8 + q, a + q]]
    I += [[16 + k, 24, 16 + (k + 1) % 8] for k in range(8)]
    m = Mesh(V, I, uv=U)
    top = m.i[-8:]
    a, b, e = (m.v[top[:, k]] for k in range(3))
    if np.cross(b - a, e - a)[:, 1].sum() < 0:
        m = Mesh(V, m.i[:, ::-1], uv=U)
    return m


def cobbles(S, path, w, H=None, seed=1, node=None, weeds_=1.0, color=None):
    """a street of long narrow stone setts (.30 x .12 m) in rows across, each stone modelled, with a lengthwise course along both sides, moss cushions,
    grit and small weeds in the joints (weeds_ = how many, 0 = none). path = its middle line ((x, z) points), w = width; color tints the stones.
    Tops at H + .03 (sides) to + .06 (middle): cobble_y. About 1,100 triangles a square metre. Returns the number of stones"""
    mats(S)
    sett = tint(S, "sett", color)
    H, rg = H or _flat, np.random.default_rng(seed)
    p, t, r, s, bend = _path(path, .30)
    S.add(_strip(p, r, s, np.linspace(-w / 2 - .06, w / 2 + .06, 13), lambda x, z, u: cobble_y(H, x, z, u, w) - .017), "gw_joint", node=node, shadow=False)
    P, T_, R, K, U, LX, LZ, OUT = [], [], [], [], [], [], [], []
    at = lambda q: [np.interp(q, s, a) for a in (p[:, 0], p[:, 1], t[:, 0], t[:, 1], bend)]
    row = .138
    half = w / 2 - .27                                            # one lengthwise course along each side
    for k in range(int(s[-1] / row)):
        q = (k + .5) * row
        g = rg.uniform(.265, .380, int(w / .26) + 6)
        c = -half - rg.uniform(0, .3) + np.cumsum(g) - g / 2
        ok = (c - g / 2 < half - .06) & (c + g / 2 > -half + .06)
        c, g = c[ok], g[ok]
        lo, hi = np.maximum(c - g / 2, -half), np.minimum(c + g / 2, half)
        c, g = (lo + hi) / 2, hi - lo
        U.append(c)
        LX.append(g - rg.uniform(.010, .020, len(g)))
        LZ.append(np.full(len(g), row - .013) * rg.uniform(.93, 1.03, len(g)))
        K.append(q + .012 * np.sin(c * 1.3 + k * .05) + rg.normal(0, .0035, len(c)))
        OUT.append(np.zeros(len(c)))
    for sd in (-1, 1):
        for c0 in (half + .075, half + .205):
            g = rg.uniform(.26, .36, int(s[-1] / .24))
            q = np.cumsum(g) - g / 2
            g, q = g[q < s[-1] - .1], q[q < s[-1] - .1]
            U.append(np.full(len(q), sd * c0) + rg.normal(0, .006, len(q)))
            K.append(q)
            LX.append(g - .015)
            LZ.append(np.full(len(q), .118))
            OUT.append(np.ones(len(q)))
    U, K, LX, LZ, OUT = (np.concatenate(a) for a in (U, K, LX, LZ, OUT))
    x, z, tx, tz, bd = at(K)
    rx, rz = -tz, tx
    x, z = x + rx * U, z + rz * U
    side = np.clip(np.abs(U) / (w / 2), 0, 1)
    sink = .016 * (vn(x, z, .9, seed) - .5) + rg.normal(0, .0042, len(x)) - .010 * (rg.random(len(x)) < .05)
    y = cobble_y(H, x, z, U, w) - .017 + sink
    yaw = np.degrees(np.arctan2(-rz, rx)) + rg.normal(0, 1.3, len(x)) + np.where(OUT > 0, 90, 0) + 180 * (rg.random(len(x)) < .5)
    e = .25                                                       # stones follow the slope of the hill
    nx, nz = -(H(x + e, z) - H(x - e, z)) / (2 * e), -(H(x, z + e) - H(x, z - e)) / (2 * e)
    ax, az = np.cos(np.radians(yaw)), -np.sin(np.radians(yaw))    # own x axis on the map
    camber = .12 * U / w * 2 * .5
    nx, nz = nx + rx * camber * .24, nz + rz * camber * .24
    slope_x, slope_z = nx * ax + nz * az, nx * -az + nz * ax
    rot = np.stack([np.degrees(slope_z) + rg.normal(0, 2.2, len(x)), yaw, -np.degrees(slope_x) + rg.normal(0, 1.1, len(x))], 1)
    LZ = np.where(OUT > 0, LZ, LZ * np.clip(1 + U * -bd, .7, 1.35))
    LX = np.where(OUT > 0, LX * np.clip(1 + U * -bd, .7, 1.35), LX)
    f = np.clip(.5 + 1.0 * (vn(x, z, 1.3, seed + 1) - .5) + rg.normal(0, .26, len(x)), 0, 1)[:, None]
    c = np.array([.62, .76, 1.02]) * (1 - f) + np.array([1.12, .98, .80]) * f
    c = c * (rg.normal(.92, .15, len(x)) + .16 * (vn(x, z, 3.1, seed + 2) - .5)).clip(.5, 1.3)[:, None]
    odd = rg.random(len(x))
    c[odd < .035] *= [1.15, .84, .80]
    c[odd > .965] *= [.62, .64, .72]
    tr = np.exp(-((np.abs(U) - .80) / .26) ** 2)[:, None]         # wheels keep two bands clean and pale
    c = c * (1 + .13 * tr)
    ms_ = np.clip((vn(x, z, 1.1, seed + 3) * .8 + side ** 3 * .55 - .62) * 3, 0, 1)[:, None] * .75
    c = c * (1 - ms_) + c * [.74, .98, .46] * ms_
    v = rg.integers(0, 8, len(x))
    for k in range(8):
        q = v == k
        S.scatter(_sett(k), sett, np.stack([x, y, z], 1)[q], rot[q], np.stack([LX / .30, rg.uniform(.9, 1.25, len(x)), LZ / .12], 1)[q], c[q], node=node, shadow=False)
    # moss cushions, grit and small weeds in the joints
    L_ = s[-1]
    def spots(n, power):
        q, u = rg.uniform(.05, L_ - .05, n), rg.uniform(0, 1, n) ** power
        u = np.where(rg.random(n) < .5, -1, 1) * u * (w / 2 - .02)
        q = (np.round(q / row) * row)                             # exactly on a joint between two rows
        a = at(q)
        X, Z = a[0] - a[3] * u, a[1] + a[2] * u
        return X, Z, u, np.degrees(np.arctan2(-a[2], -a[3]))
    n = int(L_ * w * 4.6)
    X, Z, u, yw = spots(n, .55)
    k = rg.random(n) < np.clip(vn(X, Z, 1.1, seed + 3) * 1.6 + np.abs(u / w * 2) ** 3 - .55, 0, 1)
    X, Z, u, yw = X[k], Z[k], u[k], yw[k]
    a = rg.uniform(.6, 1.5, len(X))
    S.scatter(_lump(7, 6, 2, .12, .5), "gw_moss", np.stack([X, cobble_y(H, X, Z, u, w) - .016, Z], 1), np.stack([0 * X, yw, 0 * X], 1), np.stack([a * .050, a * .024, a * .017], 1), rg.uniform(.6, 1.25, (len(X), 1)) * [[1, 1, .9]], node=node, shadow=False)
    n = int(L_ * w * 1.9 * weeds_)
    if n:
        X, Z, u, yw = spots(n, .42)
        a = rg.uniform(.22, .62, n)
        S.scatter(_clump(300, 5, .22, .020, .03, .8, 2), "blade", np.stack([X, cobble_y(H, X, Z, u, w) - .018, Z], 1), up=_tilt(rg, n, .2), spin=rg.uniform(0, 360, n), scale=np.stack([a ** .7, a, a ** .7], 1), color=rg.uniform(.6, 1.1, (n, 1)) * [[1.05, 1, .7]], node=node, shadow=False)
    n = int(L_ * 7)
    X, Z, u, yw = spots(n, .5)
    a = rg.uniform(.006, .016, n)
    S.scatter(_lump(8, 5, 3), "gw_pebble", np.stack([X, cobble_y(H, X, Z, u, w) - .012, Z], 1), np.stack([0 * X, rg.uniform(0, 360, n), 0 * X], 1), a, rg.uniform(.6, 1.15, (n, 3)) * .5 + rg.uniform(.3, .6, (n, 1)), node=node, shadow=False)
    return len(x)


# ---------------------------------------------------------------- 5: asphalt, kerb, gutter leaves
def asphalt_y(H, x, z, u, w):
    """top of the asphalt; u = metres from the middle, w = width"""
    q = np.clip(np.abs(2 * u / w), 0, 1)
    return H(x, z) + .020 + .055 * (1 - q ** 2) - .008 * np.exp(-((np.abs(u) - .82) / .22) ** 2)


def asphalt(S, path, w, H=None, seed=1, node=None, patches=.10, cracks=1.0, color=None):
    """a road of old pale asphalt along (x, z) points (its middle line), w wide (up to 7), with a crown and crumbled edges, and everything wear() puts on
    it: tyre tracks, mended patches (patches = how many a metre), open cracks with weeds (cracks = amount, 0 = none), grit along the sides.
    color tints the surface ("#8a8a90" = newer and darker). Top at H + .02 (sides) to + .075 (middle): asphalt_y"""
    mats(S)
    H = H or _flat
    p, t, r, s, _ = _path(path, .22)
    U = np.linspace(-1, 1, 23)
    x, z = p[:, :1] + r[:, :1] * U * w / 2, p[:, 1:] + r[:, 1:] * U * w / 2
    wob = np.stack([vn(s, 0 * s, .55, seed + k) + .5 * vn(s, 0 * s, .17, seed + 5 + k) - .75 for k in (0, 1)], 1) * .09
    x[:, [0, -1]] += r[:, :1] * wob * [-1, 1]
    z[:, [0, -1]] += r[:, 1:] * wob * [-1, 1]
    bump = lambda a, b: .010 * (vn(a, b, .9, seed + 9) - .5)
    V = np.stack([x, asphalt_y(H, x, z, np.broadcast_to(U * w / 2, x.shape), w) + bump(x, z), z], 2)
    V = np.concatenate([V[:, :1] - [0, .13, 0], V, V[:, -1:] - [0, .13, 0]], 1)
    m = sheet(V)
    uu = np.r_[-w / 2, U * w / 2, w / 2] / 7.0 + .5
    m.uv = np.stack([np.broadcast_to(uu, V.shape[:2]), np.broadcast_to(s[:, None] / 7.0, V.shape[:2])], 2).reshape(-1, 2)
    S.add(_up(m), tint(S, "asphalt", color), node=node, shadow=False)
    wear(S, path, w - .08, lambda a, b, u: asphalt_y(H, a, b, u, w) + bump(a, b), seed, node, patches, cracks)


def _wander(rg, q, u, a, n, step, ok):
    """an irregular crack: small steps, a slow turn and sudden kinks"""
    Q, turn = [(q, u)], 0.0
    for _ in range(n):
        turn = turn * .8 + rg.normal(0, .10)
        k = a + turn + rg.choice([-1, 1]) * rg.uniform(.15, .75)
        a += turn * .25
        q, u = q + math.cos(k) * step * rg.uniform(.6, 1.4), u + math.sin(k) * step * rg.uniform(.6, 1.4)
        if not ok(q, u):
            break
        Q.append((q, u))
    return Q


def wear(S, path, w, top, seed=1, node=None, patches=.10, cracks=1.0, stains=True, inside=None):
    """ages any road surface: tyre tracks and oil (a see-through layer), mended patches, open cracks with pale lips, crazed areas, weeds in
    the cracks, grit along the sides. path = middle of the road, w = width to cover, top(x, z, u) = height of the road there (u = metres to
    the right of the path). patches, cracks = amounts. inside(x, z) = optional: only there"""
    mats(S)
    rg = np.random.default_rng(seed)
    p, t, r, s, _ = _path(path, .22)
    at = lambda q: [np.interp(q, s, a) for a in (p[:, 0], p[:, 1], r[:, 0], r[:, 1])]
    good = lambda x, z: np.ones(np.shape(x), bool) if inside is None else np.broadcast_to(np.asarray(inside(x, z), bool), np.shape(x))

    def lay(q, u):
        a = at(q)
        X, Z = a[0] + a[2] * u, a[1] + a[3] * u
        return X, top(X, Z, u), Z
    if stains:
        m = _strip(p, r, s, np.linspace(-w / 2, w / 2, 17), lambda x, z, u: top(x, z, u) + .0035, 0)
        m.uv = np.stack([m.uv[:, 0] / 7.0 + .5, m.uv[:, 1] / 14.0 + seed * .37], 1)
        S.add(m, "gw_wear", node=node, shadow=False)
    n = int(s[-1] * patches + .5)
    for k in range(n):                                            # mended places: square cuts and round fills, a low slab with a thin tar seam
        cut = k % 2 == 0
        q0, u0 = (k + rg.uniform(.25, .75)) / n * s[-1], rg.uniform(-.30, .30) * w
        a, b = (rg.uniform(.30, .45), rg.uniform(.7, 1.1)) if cut else (rg.uniform(.35, .7), rg.uniform(.3, .55))
        b = min(b, w * .3)
        u0 = float(np.clip(u0, -w / 2 + b + .08, w / 2 - b - .08))
        th, e = np.linspace(0, 6.283, 49)[:-1], (14 if cut else 3)
        sq = 1 / (np.abs(np.cos(th)) ** e + np.abs(np.sin(th)) ** e) ** (1 / e) * (1 + (.012 if cut else .09) * np.sin(th * 3 + k) + rg.normal(0, .006 if cut else .016, 48))
        rows = []
        for f, dy in ((1.008, -.008), (1.0, .0055), (.97, .0085), (.6, .010), (.02, .010)):
            X, Y, Z = lay(np.clip(q0 + np.cos(th) * a * sq * f, 0, s[-1]), u0 + np.sin(th) * b * sq * f)
            rows.append(np.stack([X, Y + dy, Z], 1))
        G = np.stack(rows)
        if not good(G[0, :, 0], G[0, :, 2]).all():
            continue
        G = np.concatenate([G, G[:, :1]], 1)
        S.add(_up(sheet(G)), "gw_patch", node=node, shadow=False)
        pt = G[1] + [0, .0012, 0]
        S.add(_ribbon(pt, .009 * (1 + .6 * np.sin(np.arange(49) * 1.9)), .003), "gw_tar", node=node, shadow=False)
    C = []
    ok = lambda q, u: 0 < q < s[-1] and abs(u) < w / 2 - .03
    for k in range(int(s[-1] * .75 * cracks)):                    # long cracks along and across, each with two or three branches
        a = rg.choice([0, 0, 1.57]) + rg.normal(0, .25) + math.pi * int(rg.integers(2))
        base = _wander(rg, rg.uniform(0, s[-1]), rg.uniform(-.44, .44) * w, a, int(rg.integers(22, 60)), .055, ok)
        if len(base) < 10:
            continue
        C.append((base, .0058))
        for _ in range(int(rg.integers(2, 5))):
            q, u = base[int(rg.integers(2, len(base) - 2))]
            C.append((_wander(rg, q, u, a + rg.choice([-1, 1]) * rg.uniform(.6, 1.4), int(rg.integers(5, 18)), .05, ok), .0034))
    for k in range(int(s[-1] * .16 * cracks + .5)):               # crazed areas: a net of small plates near the sides
        q0, u0, R0 = rg.uniform(.5, s[-1] - .5), rg.choice([-1, 1]) * rg.uniform(.24, .42) * w, rg.uniform(.35, .75)
        N, d = {}, .125
        for i in range(-9, 10):
            for j in range(-9, 10):
                N[i, j] = np.array([q0 + (i + .5 * (j % 2)) * d, u0 + j * d * .87]) + rg.normal(0, d * .20, 2)
        for (i, j), a in N.items():
            o = j % 2
            for b in ((i + 1, j), (i + o, j + 1), (i + o - 1, j + 1)):
                if b in N and rg.random() < .56 and np.hypot(*(a - [q0, u0])) < R0 * (1 + .5 * (rg.random() - .5)) and ok(*a) and ok(*N[b]):
                    m = (a + N[b]) / 2 + rg.normal(0, .010, 2)
                    C.append(([tuple(a), tuple(m), tuple(N[b])], .0026))
    dark, lips, joints = [], [], []
    for Q, wd in C:
        if len(Q) < 3:
            continue
        Q = np.array(Q)
        X, Y, Z = lay(Q[:, 0], Q[:, 1])
        if not good(X, Z).all():
            continue
        g = np.stack([X, Y, Z], 1)
        f = np.full(len(Q), 1.0) if len(Q) == 3 else np.sin(np.linspace(.35, 2.95, len(Q))) ** .5 * rg.uniform(.55, 1.5, len(Q))
        dark.append(_ribbon(g + [0, .0060, 0], wd * f))
        if len(Q) > 3:
            lips.append(_ribbon(g + [0, .0048, 0], wd * f * 1.7 + .0015))
            joints.append(g[1:-1])
    if dark:
        S.add(_stack(dark), "gw_crack", node=node, shadow=False)
    if lips:
        S.add(_stack(lips), "gw_lip", node=node, shadow=False)
        g = np.vstack(joints)
        g = g[(rg.random(len(g)) < .16) & (vn(g[:, 0], g[:, 2], 1.3, seed + 3) > .45)]
        a = rg.uniform(.16, .46, len(g))
        if len(g):
            S.scatter(_clump(301, 5, .22, .020, .03, .9, 2), "blade", g, up=_tilt(rg, len(g), .25), spin=rg.uniform(0, 360, len(g)), scale=np.stack([a ** .7, a, a ** .7], 1), color=rg.uniform(.6, 1.1, (len(g), 1)) * [[1.05, 1, .7]], node=node, shadow=False)
    n = int(s[-1] * 26)
    q, u = rg.uniform(0, s[-1], n), np.sign(rg.normal(0, 1, n)) * (w / 2 - np.abs(rg.normal(0, .24, n)).clip(.03, w / 2))
    X, Y, Z = lay(q, u)
    k = good(X, Z)
    S.scatter(_lump(9, 5, 3), "gw_pebble", np.stack([X, Y + .003, Z], 1)[k], np.stack([0 * X, rg.uniform(0, 360, n), 0 * X], 1)[k], rg.uniform(.005, .016, n)[k], (rg.uniform(.55, 1.1, (n, 1)) * [[1, .98, .94]])[k], node=node, shadow=False)


def _ribbon(p, w, up=0.0):
    """a flat strip along 3D points lying on the ground, w = half width (one value or one per point), raised in the middle by up"""
    p = np.asarray(p, float)
    d = np.gradient(p, axis=0)
    d[:, 1] = 0
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    n = np.stack([-d[:, 2], 0 * d[:, 0], d[:, 0]], 1) * np.broadcast_to(np.asarray(w, float), len(p))[:, None]
    return _up(sheet(np.stack([p - n, p + [0, up, 0], p + n], 1)))


def _block(seed, L=.90, h=.30, d=.17, seg=(9, 4, 4)):
    """a cast concrete kerb stone with rounded, chipped edges; front at z=0, body towards +z, top at y=0"""
    r = np.random.default_rng(seed)
    nx, ny, nz = seg
    out = []
    sp = lambda n: np.unique(np.r_[0, .07, np.linspace(0, 1, n)[1:-1], .93, 1])
    X, Y, Z = sp(nx), sp(ny), sp(nz)
    for ax, k in ((0, 0), (0, 1), (1, 1), (2, 0), (2, 1)):
        A, B = {0: (Z, Y), 1: (X, Z), 2: (X, Y)}[ax]
        a, b = np.meshgrid(A, B)
        c = np.full_like(a, float(k))
        G = {0: (c, b, a), 1: (a, c, b), 2: (a, b, c)}[ax]
        out.append(sheet(np.stack(G, 2)))
    m = _stack(out)
    v = m.v.copy()
    q = np.abs(v - .5) * 2                                        # round the edges
    P = (v - [.5, .5, .5]) * [L, h, d]
    rad = .022
    I_ = np.array([L, h, d]) / 2 - rad
    core = np.clip(P, -I_, I_)
    e = P - core
    ln = np.linalg.norm(e, axis=1, keepdims=True)
    P = np.where(ln > 1e-6, core + e / np.maximum(ln, 1e-9) * np.minimum(ln, rad), P)
    for _ in range(int(r.integers(5, 9))):                        # chips along the upper front edge and at the ends
        c = np.array([r.uniform(-.5, .5) * L, h / 2, -d / 2]) if r.random() < .7 else np.array([r.choice([-.5, .5]) * L, h / 2, r.uniform(-.5, .5) * d])
        k = np.exp(-(np.linalg.norm((P - c) * [1, 1.2, 1.2], axis=1) / r.uniform(.03, .065)) ** 2)[:, None]
        P = P + ((np.array([c[0] * .9, 0, 0]) - c) * [.2, 1, 1]) * k * r.uniform(.10, .24)
    P += (np.stack([vn(P[:, 0] + P[:, 2] * 1.7, P[:, 1] + s_, .06, seed + s_) for s_ in (0, 1, 2)], 1) - .5) * .008
    del q
    P += [0, -h / 2, d / 2]
    key = np.round(m.v, 4)                                        # weld the six sides so that the edges shade round
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    M = Mesh(P[first], inv[m.i])
    cen = np.array([0, -h / 2, d / 2])
    a, b, c = (M.v[M.i[:, k]] for k in range(3))
    f = np.cross(b - a, c - a)
    bad = np.sum(f * ((a + b + c) / 3 - cen), 1) < 0
    M.i[bad] = M.i[bad][:, ::-1]
    return Mesh(M.v, M.i)


def kerb(S, path, H=None, yellow=False, side=1, w=0.0, h=.15, seed=1, node=None, grass=1.0, color=None):
    """a row of chipped cast-concrete kerb stones, each .9 m long and .17 m deep. path = the edge of the road; the stones stand on its `side` (1 =
    right-hand side when walking along the path, -1 = left). With w = street width, path may be the middle of the street and the row runs w/2 to that
    side. h = top above H; yellow=True = worn traffic paint; grass = how much grass leans over from behind (0 = none); color tints the stones"""
    mats(S)
    H, rg = H or _flat, np.random.default_rng(seed)
    p, t, r, s, _ = _path(path, .15)
    p = p + r * side * (w / 2)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(1, int(round(s[-1] / .92)))
    L = s[-1] / n
    q = (np.arange(n) + .5) * L
    f = lambda k: np.stack([np.interp(k, s, p[:, 0]), np.interp(k, s, p[:, 1])], 1)
    a, b, c = f(q - L / 2), f(q + L / 2), f(q)
    d = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
    c = (a + b) / 2 * .5 + c * .5
    ya, yb = H(a[:, 0], a[:, 1]), H(b[:, 0], b[:, 1])
    out = np.stack([-d[:, 1], d[:, 0]], 1) * side                 # away from the road = own +z
    yaw = np.degrees(np.arctan2(out[:, 0], out[:, 1]))
    fx = np.stack([np.cos(np.radians(yaw)), -np.sin(np.radians(yaw))], 1)
    sgn = np.sign(np.sum(fx * d, 1))
    pitch = np.degrees(np.arctan2((yb - ya) * sgn, L))
    at = np.stack([c[:, 0], (ya + yb) / 2 + h + rg.normal(0, .006, n), c[:, 1]], 1) + np.stack([out[:, 0], 0 * q, out[:, 1]], 1) * rg.normal(0, .006, (n, 1))
    rot = np.stack([rg.normal(0, 1.2, n), yaw + rg.normal(0, .6, n), pitch + rg.normal(0, .35, n)], 1)
    v = rg.integers(0, 5, n)
    col = rg.uniform(.84, 1.08, (n, 1)) * (1 + rg.normal(0, .025, (n, 3)))
    for k in range(5):
        S.scatter(_block(40 + k), tint(S, "kerb_yellow" if yellow else "kerb", color), at[v == k], rot[v == k], np.stack([np.full(n, (L - .012) / .90), np.ones(n), np.ones(n)], 1)[v == k], col[v == k], node=node)
    if grass:                                                     # grass from behind leans over the stones, little weeds in the joints
        m = int(s[-1] * 80 * grass)
        q = rg.uniform(0, s[-1], m)
        k = rg.random(m) < .25 + .9 * vn(q, 0 * q, .9, seed + 4)
        q = q[k]
        o = np.stack([np.interp(q, (np.arange(n) + .5) * L, out[:, j]) for j in (0, 1)], 1)
        x = f(q) + o * rg.uniform(.15, .23, (len(q), 1))
        y = H(x[:, 0], x[:, 1]) + rg.uniform(.03, .10, len(q))
        a = rg.uniform(.85, 1.5, len(q))
        S.scatter(_clump(302, 5, .22, .024, .05, .7, 2), "blade", np.stack([x[:, 0], y, x[:, 1]], 1), up=np.stack([-o[:, 0] * .75 + rg.normal(0, .2, len(q)), np.ones(len(q)), -o[:, 1] * .75 + rg.normal(0, .2, len(q))], 1), spin=rg.uniform(0, 360, len(q)),
                  scale=a, color=rg.uniform(.65, 1.15, (len(q), 1)) * [[1.1, 1.02, .68]], node=node, shadow=False)
        jt = np.arange(1, n) * L
        jt = jt[rg.random(len(jt)) < .5]
        x = f(jt)
        o = np.stack([np.interp(jt, (np.arange(n) + .5) * L, out[:, j]) for j in (0, 1)], 1)
        a = rg.uniform(.3, .7, len(jt))
        S.scatter(_clump(303, 5, .22, .022, .02, 1.0, 2), "blade", np.stack([x[:, 0] + o[:, 0] * .01, H(x[:, 0], x[:, 1]) + h - .05, x[:, 1] + o[:, 1] * .01], 1), up=np.stack([-o[:, 0], np.ones(len(jt)), -o[:, 1]], 1), scale=a, color=rg.uniform(.6, 1, (len(jt), 1)) * [[1, 1, .7]], node=node, shadow=False)


def _oakleaf(seed=0, rich=True):
    """a fallen oak leaf 1 m long with round lobes, bent along its rib; root at 0, lying along +x"""
    r = np.random.default_rng(seed)
    lob = [(.10, .06), (.20, .19), (.29, .20), (.36, .09), (.44, .27), (.55, .28), (.62, .12), (.70, .27), (.80, .25), (.86, .13), (.93, .13)]
    if not rich:
        lob = [(.12, .06), (.27, .21), (.37, .08), (.52, .29), (.62, .11), (.77, .27), (.88, .12)]
    cup, dr, tw = r.uniform(.35, 1.0), r.uniform(-.9, .9), r.uniform(-.5, .5)
    f = lambda x, w: np.array([x, .16 * math.sin(x * 3.0) * dr * .8 + abs(w) * cup * .55 + w * tw * (x - .3) + .02, w])
    mid = [0, .24, .40, .62, .86, 1.0]
    V, U, I = [], [], []
    for x in mid:
        V.append(f(x, 0))
        U.append([.5, .02 + .95 * x])
    for sd in (1, -1):
        b = len(V)
        for x, w in lob:
            w = w * r.uniform(.85, 1.15) * sd
            V.append(f(x + r.uniform(-.015, .015), w))
            U.append([.5 + w * 1.5, .02 + .95 * x])
        near = [int(np.argmin([abs(x - q) for q in mid])) for x, _ in lob]
        near[0], ch = 0, [b + k for k in range(len(lob))]
        for k in range(len(lob) - 1):
            I.append([near[k], ch[k], ch[k + 1]])
            if near[k + 1] != near[k]:
                I.append([near[k], ch[k + 1], near[k + 1]])
        if near[-1] != 5:
            I.append([near[-1], ch[-1], 5])
    m = Mesh(V, I, uv=np.clip(U, .02, .98))
    n = np.array(m.n)
    n[n[:, 1] < 0] *= -1
    n = n + [0, .8, 0]
    return Mesh(m.v, m.i, n / np.linalg.norm(n, axis=1, keepdims=True), m.uv)


_AUTUMN = np.array([[1.25, .98, .75], [1.15, .55, .38], [.85, .70, .62], [1.6, 1.7, 1.2], [1.45, .80, .45], [.66, .52, .50], [1.35, 1.5, 1.7], [1.75, 1.4, .6]])


def _leaves(S, x, y, z, r, size, node, mat="fallen", tilt=16.0, rich=.5, shadow=False):
    """lays oak leaves; size in metres"""
    n = len(x)
    if not n:
        return
    c = _AUTUMN[np.minimum((r.random(n) ** 1.3 * 8).astype(int), 7)] * r.uniform(.75, 1.15, (n, 1))
    rot = np.stack([r.normal(0, tilt, n) + 180 * (r.random(n) < .22), r.uniform(0, 360, n), r.normal(0, tilt, n)], 1)
    k = np.where(r.random(n) < rich, r.integers(0, 3, n), r.integers(3, 6, n))
    sc = size * r.uniform(.7, 1.25, n)
    for j in range(6):
        q = k == j
        S.scatter(_oakleaf(j + 1, j < 3), mat, np.stack([x, y, z], 1)[q], rot[q], sc[q], c[q], node=node, shadow=shadow)


def leaves_along(S, path, H=None, n=600, side=1, w=0.0, wide=.34, top=.03, size=.15, seed=1, node=None):
    """drifts of oak leaves lying in the gutter, on the road side of a kerb. Same path, side and w as kerb(). top = road surface above H there"""
    mats(S)
    H, r = H or _flat, np.random.default_rng(seed)
    p, t, rt, s, _ = _path(path, .15)
    q = r.uniform(0, s[-1], n * 4)
    q = q[r.random(len(q)) < np.clip(vn(q, 0 * q, 1.4, seed) * 1.9 - .5, .06, 1)][:n]
    n = len(q)
    d = np.abs(r.normal(0, wide * .5, n)) * (.6 + .8 * vn(q, 0 * q, .7, seed + 1)) + .02
    f = lambda a: np.interp(q, s, a)
    o = side * (w / 2 - d)
    x, z = f(p[:, 0]) + f(rt[:, 0]) * o, f(p[:, 1]) + f(rt[:, 1]) * o
    pile = .07 * np.exp(-(d / .12) ** 2) * vn(q, 0 * q, 1.4, seed)
    _leaves(S, x, H(x, z) + top + .008 + pile * r.random(n), z, r, size, node, tilt=20)


# ---------------------------------------------------------------- 6: clay road
def clay_y(H, x, z, u, w, seed=1):
    """surface of the clay road; the ruts are at u = -.72 and +.72 m (floor H + .02), the crown at H + .10"""
    a = np.abs(u)
    y = .075 + .030 * np.exp(-(u / .30) ** 2) - .062 * np.exp(-((a - .72) / .125) ** 4) + .016 * np.exp(-((a - .93) / .07) ** 2) + .012 * np.exp(-((a - .52) / .07) ** 2)
    y = y + .020 * (vn(x, z, .45, seed) - .5) + .012 * (vn(x, z, .13, seed + 1) - .5)
    e = np.clip((a - (w / 2 - .38)) / .38, 0, 1)
    return H(x, z) + y * (1 - e * e) - .015 * e


def dirt_road(S, path, w, H=None, seed=1, node=None, grass=1.0, color=None):
    """a rutted cart track of red clay along (x, z) points (its middle line): two wheel ruts 1.44 m apart, a grassy middle, ragged grassy edges,
    pebbles, hoof marks. w = width, about 2.8 to 4; grass = how much grass grows on it (0 = none); color tints the clay ("#b9a58c" = dull brown earth).
    Surface: clay_y (rut floors at H + .02, crown at H + .10); a wheel of radius r in a rut has its axle at H + .02 + r"""
    mats(S)
    H, rg = H or _flat, np.random.default_rng(seed)
    p, t, r, s, _ = _path(path, .16)
    U = np.unique(np.r_[np.linspace(-w / 2, w / 2, int(w / .10) + 1), .60, .66, .72, .78, .84, -.60, -.66, -.72, -.78, -.84])
    m = _strip(p, r, s, U, lambda x, z, u: clay_y(H, x, z, u, w, seed), .12)
    m.uv = np.stack([m.uv[:, 0] / 5.0 + .5, m.uv[:, 1] / 5.0], 1)
    S.add(m, tint(S, "clay", color), node=node, shadow=False)
    at = lambda q: [np.interp(q, s, a) for a in (p[:, 0], p[:, 1], r[:, 0], r[:, 1], t[:, 0], t[:, 1])]

    def lay(q, u):
        a = at(q)
        X, Z = a[0] + a[2] * u, a[1] + a[3] * u
        return X, clay_y(H, X, Z, u, w, seed), Z, np.degrees(np.arctan2(-a[5], a[4]))
    th = np.linspace(-2.45, 2.45, 13)                             # a horse shoe pressed into clay: raised rim, dark bed
    rim = np.stack([np.stack([.064 * q * np.cos(th) * 1.1, np.full(13, y), .058 * q * np.sin(th)], 1) for q, y in ((.70, -.004), (.90, .010), (1.10, .013), (1.40, -.006))])
    bed = np.vstack([[[0, .004, 0]], np.stack([.056 * np.cos(np.linspace(0, 6.283, 11)[:-1]), np.full(10, .003), .048 * np.sin(np.linspace(0, 6.283, 11)[:-1])], 1)])
    bed = _up(Mesh(bed, [[0, 1 + k, 1 + (k + 1) % 10] for k in range(10)]))
    n = int(s[-1] / .36)
    q = (np.arange(n) + .5) * .36 + rg.normal(0, .05, n)
    u = np.where(np.arange(n) % 2, .30, .42) * np.where((np.arange(n) // 2) % 2, 1, -1) + rg.normal(0, .035, n)
    X, Y, Z, yw = lay(q, u)
    sc, rot = rg.uniform(.9, 1.25, n), np.stack([0 * X, yw + rg.normal(0, 14, n), 0 * X], 1)
    S.scatter(_up(sheet(rim)), "gw_earth", np.stack([X, Y, Z], 1), rot, sc, rg.uniform(.8, 1.15, (n, 1)) * [[1, 1, 1]], node=node, shadow=False)
    S.scatter(bed, "gw_earth", np.stack([X, Y, Z], 1), rot, sc, np.full((n, 3), .38), node=node, shadow=False)
    n = int(s[-1] * 22)
    q, u = rg.uniform(0, s[-1], n), rg.uniform(-.5, .5, n) * (w - .3)
    u = np.where(np.abs(np.abs(u) - .72) < .13, np.sign(u) * (.72 + .20 * np.sign(np.abs(u) - .72)), u)
    X, Y, Z, _ = lay(q, u)
    a = rg.uniform(.006, .020, n) * (1 + 1.6 * (rg.random(n) < .06))
    for k in (0, 1):
        S.scatter(_lump(10 + k, 6, 3), ("gw_pebble", "gw_earth")[k], np.stack([X, Y + a * .2, Z], 1)[k::2], np.stack([0 * X, rg.uniform(0, 360, n), 0 * X], 1)[k::2], a[k::2] * (1 + .5 * k), rg.uniform(.65, 1.15, (n, 1))[k::2] * [[1, .95, .88]], node=node, shadow=False)
    if grass:
        n = int(s[-1] * 330 * grass)
        q, k = rg.uniform(0, s[-1], n), rg.random(n)
        sd = np.where(rg.random(n) < .5, -1, 1)
        u = np.where(k < .34, rg.normal(0, .13, n), sd * (w / 2 - np.abs(rg.normal(-.02, .17, n))))
        ok = (rg.random(n) < np.clip(vn(q, u, .55, seed + 6) * 2.4 - .35, 0, 1)) & (np.abs(np.abs(u) - .72) > .17)
        q, u, k = q[ok], u[ok], k[ok]
        X, Y, Z, _ = lay(q, u)
        a = np.where(k < .34, rg.uniform(.45, .85, len(q)), rg.uniform(.7, 1.35, len(q)))
        a4 = at(q)
        lean = np.where(k < .34, 0, -np.sign(u) * .35)
        up = np.stack([a4[2] * lean + rg.normal(0, .2, len(q)), np.ones(len(q)), a4[3] * lean + rg.normal(0, .2, len(q))], 1)
        S.scatter(_clump(304, 5, .22, .024, .055, .6, 2), "blade", np.stack([X, Y - .01, Z], 1), up=up, spin=rg.uniform(0, 360, len(q)), scale=a, color=rg.uniform(.62, 1.15, (len(q), 1)) * [[1.15, 1.02, .62]], node=node, shadow=False)


# ---------------------------------------------------------------- 7: the ring
def _post_frame(k, R, ground, n=8):
    """foot, turn (yaw, lean) of post k of n, seen from the middle of the ring"""
    r = np.random.default_rng(700 + k)
    a = math.radians((.5 + k) * 360 / n)
    x, z = math.cos(a) * R, math.sin(a) * R
    y = float(ground(np.array([x]), np.array([z]))[0])
    yaw = math.degrees(math.atan2(-math.cos(a), -math.sin(a)))
    return np.array([x, y, z]), (r.normal(0, 2.0), yaw + r.uniform(-7, 7), r.normal(0, 1.7)), .95 + r.uniform(-.035, .045)


def _taper(y, h):
    return HALF * (1.03 - .20 * np.clip(y / h, 0, 1))


def _post_mesh(k, h):
    """rough split granite: square with broken edges, tapering, uneven top; foot at y=0, .18 m more in the ground"""
    r = np.random.default_rng(720 + k)
    n = 24
    th = np.radians((np.arange(4)[:, None] * 90 + 45 + np.array([-45, -26, -10, -2.5, 8, 25])).ravel())
    sq = 1 / (np.abs(np.cos(th)) ** 11 + np.abs(np.sin(th)) ** 11) ** (1 / 11)
    ys = np.r_[-.18, 0, np.linspace(.09, h - .10, 9), h - .035, h - .008]
    rows = []
    for y in ys:
        a = _taper(max(y, 0), h) * sq
        rows.append(np.stack([np.cos(th) * a, np.full(n, y), np.sin(th) * a], 1))
    for f, d in ((.80, .012), (.42, .020)):
        a = _taper(h, h) * sq * f
        rows.append(np.stack([np.cos(th) * a, np.full(n, h + d), np.sin(th) * a], 1))
    G = np.array(rows)
    top = np.arange(len(G)) >= len(ys)
    d = np.stack([np.cos(th), 0 * th, np.sin(th)], 1)
    for j in range(len(G)):                                       # drill-split faces: broad hollows and small roughness
        q = th * .16
        f = .015 * (vn(q * 3 + k, np.full(n, G[j, 0, 1] * 3), .34, 730 + k) - .5) + .013 * (vn(np.cos(th) * .4 + k, np.sin(th) * .4 + G[j, :, 1], .07, 740 + k) - .5)
        G[j] += d * (f * (0 if top[j] else 1))[:, None]
        if top[j]:
            G[j, :, 1] += .018 * (vn(G[j, :, 0], G[j, :, 2], .10, 750 + k) - .5)
    P = G.reshape(-1, 3)
    for _ in range(11):                                           # pieces knocked off the edges
        a = math.pi / 4 + math.pi / 2 * int(r.integers(4))
        y = h if r.random() < .6 else r.uniform(.25, h)
        c = np.array([math.cos(a), 0, math.sin(a)]) * _taper(y, h) * 1.30 + [0, y, 0]
        w = np.exp(-(np.linalg.norm((P - c) * [1, .72, 1], axis=1) / r.uniform(.04, .085)) ** 2)[:, None]
        P = P + (np.array([0, y - .05, 0]) - c) * w * r.uniform(.14, .28)
    G = P.reshape(len(G), n, 3)
    G = np.concatenate([G, G[:, :1]], 1)
    m = sheet(G)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, 0], axis=0), axis=1))]
    m.uv = np.stack([np.broadcast_to(np.r_[th - th[0], 2 * math.pi] / (2 * math.pi) * 1.05 + k * .37, G.shape[:2]), np.broadcast_to(L[:, None] + k * .21, G.shape[:2])], 2).reshape(-1, 2)
    c = np.vstack([G[-1, :-1].mean(0)[None], G[-1, :-1]])
    cap = Mesh(c, [[0, 1 + q, 1 + (q + 1) % n] for q in range(n)])
    m, cap = m.outward((0, h * .4, 0)), _up(cap)
    cap.uv = cap.v[:, [0, 2]] + k * .3
    N = np.array(m.n).reshape(G.shape)                            # close the seam of the wrapped surface
    e = N[:, 0] + N[:, -1]
    N[:, 0] = N[:, -1] = e / np.linalg.norm(e, axis=1, keepdims=True)
    m.n = N.reshape(-1, 3)
    m = m + cap
    j = m.i.ravel()                                               # hewn stone: mostly flat facets, a little softened
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    f = np.repeat(f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12), 3, 0) * .68 + m.n[j] * .32
    return Mesh(m.v[j], np.arange(len(j)), f / np.linalg.norm(f, axis=1, keepdims=True), m.uv[j])


def _torus(R0, R1, r, seg=14, sides=6, long=0.0):
    """closed ring in the x-y plane; long = straight part along x (an oval chain link)"""
    a = np.linspace(0, 2 * math.pi, seg + 1)
    c = np.stack([np.cos(a) * R0 + np.sign(np.round(np.cos(a), 6)) * long / 2, np.sin(a) * R1, 0 * a], 1)
    d = np.stack([np.cos(a) * R1, np.sin(a) * R0, 0 * a], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b = np.linspace(0, 2 * math.pi, sides + 1)
    V = c[:, None] + (d[:, None] * np.cos(b)[None, :, None] + np.array([0, 0, 1.]) * np.sin(b)[None, :, None]) * r
    N = d[:, None] * np.cos(b)[None, :, None] + np.array([0, 0, 1.]) * np.sin(b)[None, :, None]
    m = sheet(V)
    m.uv = np.stack([np.broadcast_to(np.arange(seg + 1)[:, None] * (2 * math.pi * R0 + 2 * long) / seg, V.shape[:2]), np.broadcast_to(b * r, V.shape[:2])], 2).reshape(-1, 2)
    a_, b_, c_ = (m.v[m.i[:, k]] for k in range(3))
    f = np.sum(np.cross(b_ - a_, c_ - a_) * N.reshape(-1, 3)[m.i[:, 0]], 1).sum()
    return Mesh(m.v, m.i[:, ::-1] if f < 0 else m.i, N.reshape(-1, 3), m.uv)


def ring(S, at, R=R_POST, node="ring", H=None, drop=.34, n=8, chain=True):
    """n rough granite posts (.3 m thick, .95 m high) on a circle of radius R and one heavy iron chain from post to post, hooks .8 m up, hanging
    `drop` m deep on a 1.5 m span: round a tree, a well, a monument, a grave. chain=False = the posts alone. Moving parts: `node` (the whole ring, at its
    middle), node_p0.. (posts, pivot at the foot; post k stands at (k + .5) * 360 / n degrees), node_c0.. (the chain from post k to k+1, pivot at the
    middle of the line between its two hooks, own x along that line: a "swing" on rot x lets it sway). Returns the feet of the posts, [(x, y, z), ...]"""
    mats(S)
    at = _place(at, H)
    g = _rel(at, H)
    S.node(node, at)
    hooks = []
    for k in range(n):
        foot, (rx, ry, rz), h = _post_frame(k, R, g, n)
        p = S.node(f"{node}_p{k}", foot, (rx, ry, rz), parent=node)
        r = np.random.default_rng(760 + k)
        S.add(_post_mesh(k, h), "granite", node=p, ink=.012)
        # crusts of lichen that stand a little proud of the stone
        m = 26
        th, y = r.uniform(0, 6.283, m), h * r.uniform(.08, 1.0, m) ** .7
        q = r.integers(0, 4, m)
        th, y = th[q] + r.normal(0, .22, m), np.clip(y[q] + r.normal(0, .05, m), .03, h - .02)
        sq = 1 / (np.abs(np.cos(th)) ** 7 + np.abs(np.sin(th)) ** 7) ** (1 / 7) * _taper(y, h)
        out = np.stack([np.sign(np.cos(th)) * np.abs(np.cos(th)) ** 6, 0 * th, np.sign(np.sin(th)) * np.abs(np.sin(th)) ** 6], 1)
        a = r.uniform(.008, .022, m)
        tone = np.array([[1.3, 1.3, 1.0], [.85, 1.2, 1.2], [1.9, 1.35, .5], [1.4, 1.6, 2.6]])[(q + k) % 4] * r.uniform(.75, 1.15, (m, 1))
        S.scatter(_lump(12, 7, 3, .14, .5), "gw_lichen", np.stack([np.cos(th) * sq, y, np.sin(th) * sq], 1) - out * .002, up=out, spin=r.uniform(0, 360, m), scale=np.stack([a, a * .16 + .004, a * r.uniform(.7, 1.2, m)], 1), color=tone, node=p, shadow=False)
        M = trs(foot, (rx, ry, rz))
        ends = []
        for sd in (-1, 1):                                        # staple, plate and ring on the two sides where the chain hangs
            x = _taper(CHAIN_Y, h) - .004
            if chain:
                S.add(lathe([(.001, .014), (.030, .013), (.036, .006), (.037, -.012)], 10).outward((0, -.02, 0)), "chain", (sd * x, CHAIN_Y, 0), (0, 0, -90 * sd), node=p)
                S.add(_torus(.024, .024, .0095, 12, 6), "chain", (sd * (x + .028), CHAIN_Y, 0), (0, 0, 0), node=p)
            ends.append((M @ [sd * (x + .050), CHAIN_Y - .012, 0, 1])[:3])
        hooks.append(ends)
    link = _torus(.0335, .0335, .0125, 16, 6, .062)               # outside .154 x .092 m, bar .025 thick
    pitch = .104
    for k in range(n if chain else 0):
        A, B = hooks[k][1], hooks[(k + 1) % n][0]
        d = B - A
        L = float(np.linalg.norm(d))
        yaw, tilt = math.degrees(math.atan2(-d[2], d[0])), math.degrees(math.asin(d[1] / L))
        c = S.node(f"{node}_c{k}", (A + B) / 2, (0, yaw, tilt), parent=node)
        r = np.random.default_rng(780 + k)
        sag_ = drop * L / 1.5 * r.uniform(.90, 1.12)
        t = np.linspace(-1, 1, 400)
        C = np.stack([t * L / 2, sag_ * (t * t - 1) * (1 + .10 * (t * t - 1) * -1), 0 * t], 1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        m = int(round((s[-1] - .03) / pitch))
        q = (np.arange(m) + .5) / m * s[-1]
        x, y = np.interp(q, s, C[:, 0]), np.interp(q, s, C[:, 1])
        e = .03
        ang = np.degrees(np.arctan2(np.interp(q + e, s, C[:, 1]) - np.interp(q - e, s, C[:, 1]), np.interp(q + e, s, C[:, 0]) - np.interp(q - e, s, C[:, 0])))
        ms = [link.move((0, 0, 0), ((90 if j % 2 else 0) + r.normal(0, 9) + 12, 0, 0), (s[-1] / m / pitch, 1, 1)).move((x[j], y[j], 0), (0, 0, ang[j])) for j in range(m)]
        S.add(_stack(ms), "chain", node=c)
    return [tuple(_post_frame(k, R, g, n)[0] + at) for k in range(n)]


# ---------------------------------------------------------------- 8: tablet and garden wall
def tablet(S, at, yaw=0, H=None, node=None, w=.78, h=1.12, d=.15, lines=None):
    """thick old marble slab standing in the grass, w wide, h high, d thick, leaning a little, front towards +z at yaw 0, moss on its top, one upper
    corner broken off and lying at its foot. lines: None = rows of worn marks that spell nothing, () = a bare face, or up to nine short rows of
    words (capitals, about 22 letters a row), cut into the stone and worn. node = name of an own moving part (pivot at the foot), else fixed"""
    mats(S)
    face_ = "gw_face"
    if lines is not None:
        import hashlib
        face_ = "gw_face_" + hashlib.md5("\n".join(lines).encode("utf8")).hexdigest()[:8]
        if face_ not in S.mats:
            S.mat(face_, "#ffffff", T.get(S.texdir, face_, _marble, 1024, 71, tuple(lines)), 1.0, .6, bump=.9)
    at = _place(at, H)
    r = np.random.default_rng(800)
    P = [(-w / 2, -.15), (w / 2, -.15), (w / 2 - .005, h * .30), (w / 2, h * .62), (w * .40, h * .675), (w * .345, h * .76), (w * .27, h * .80), (w * .215, h * .905), (w * .14, h * .945), (w * .10, h * .985),
         (0, h), (-w * .22, h * .985), (-w * .36, h * .95), (-w * .455, h * .89), (-w / 2, h * .81), (-w / 2 + .006, h * .4)]
    Q = []
    for a, b in zip(P, P[1:] + P[:1]):                            # uneven edges
        k = max(1, int(math.dist(a, b) / .06))
        for j in range(k):
            Q.append(np.array(a) + (np.array(b) - a) * j / k + r.normal(0, .0028, 2))
    Q = np.array(Q)
    from kit import earclip
    e = np.roll(Q, -1, 0) - np.roll(Q, 1, 0)
    nn = np.stack([e[:, 1], -e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True)
    rows = [np.c_[Q - nn * q, np.full(len(Q), z)] for q, z in ((.016, d / 2), (.005, d / 2 - .006), (0, d / 2 - .020), (0, -d / 2 + .020), (.016, -d / 2))]
    G = np.array(rows)
    G[1:4] += (np.stack([vn(G[1:4, :, 1] * 2, G[1:4, :, 2] * 2, .09, 801), vn(G[1:4, :, 0] * 2, G[1:4, :, 2] * 2, .09, 802), 0 * G[1:4, :, 0]], 2) - [.5, .5, 0]) * [.010, .010, 0]
    side = sheet(np.concatenate([G, G[:, :1]], 1))
    side = Mesh(side.v, side.i, uv=np.stack([side.v[:, 0] + side.v[:, 2], side.v[:, 1]], 1)).outward((0, h * .45, 0))
    tr = np.array(earclip(Q))
    face = Mesh(G[0], tr, np.tile([0, 0, 1.], (len(Q), 1)), np.stack([Q[:, 0] / (w * .82 / .78) + .5, np.clip(Q[:, 1] / (h * 1.2 / 1.12) + .03, .0, 1)], 1))
    back = Mesh(G[-1], tr[:, ::-1], np.tile([0, 0, -1.], (len(Q), 1)))
    n = S.node(node, at, (0, yaw, 0)) if node else None
    M = lambda m, mat, p=(0, 0, 0), q=(0, 0, 0), **k: S.add(m.move(p, q), mat, (0, 0, 0) if n else at, (0, 0, 0) if n else (0, yaw, 0), node=n, **k)
    lean = (-4.0, 0, 1.6)
    M(side, "marble", q=lean, ink=.012)
    M(back, "marble", q=lean)
    M(face, face_, q=lean)
    c = _lump(803, 9, 6, .13, .55)                                # the broken corner
    c = c.move(scale=(.17, .13, .12)).flat()
    M(c, "marble", (w * .5 + .10, .045, .16), (14, 30, -12), ink=.010)
    M(_lump(804, 7, 5, .16, .6).move(scale=.05).flat(), "marble", (w * .5 - .06, .02, .22))
    k = 16
    x = r.uniform(-w / 2, w * .1, k)
    ye = np.interp(x, [-w / 2, -w * .455, -w * .36, -w * .22, 0, w * .1], [h * .81, h * .89, h * .95, h * .985, h, h * .985])
    a = r.uniform(.016, .04, k)
    m = many(_lump(13, 7, 3, .14, .5), [((x[j], ye[j] - .008, r.uniform(-.05, .05)), (0, r.uniform(0, 360), 0), (a[j] * 1.3, a[j] * .55, a[j])) for j in range(k)])
    M(m, "gw_moss", q=lean, shadow=False)


def low_wall(S, path, h=.5, H=None, seed=1, node=None, d=.24, color=None):
    """a mossy, chipped concrete garden wall along a curved path ((x, z) points, its middle line), h high and d thick, with a rounded coping, a joint
    every 2.2 m, moss on top and grass at its foot. color tints the concrete"""
    mats(S)
    wall = tint(S, "gw_wall", color)
    H, rg = H or _flat, np.random.default_rng(seed)
    p, t, r, s, _ = _path(path, .055)
    g = np.convolve(np.pad(H(p[:, 0], p[:, 1]), 12, mode="edge"), np.ones(25) / 25, "valid")      # the top runs smoothly over bumps
    jt = np.abs((s + .4) % 2.2 - 1.1) > 1.082                     # a groove at each joint

    def run(prof, mat, amp, chip, uv0):
        prof = np.asarray(prof, float)
        o, y = prof[:, 0], prof[:, 1]
        x3 = np.stack([np.stack([p[:, 0] + r[:, 0] * a, g + b, p[:, 1] + r[:, 1] * a], 1) for a, b in prof], 1)
        q = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]
        cen = np.array([0, y.mean()])
        dirn = prof - cen
        dirn /= np.linalg.norm(dirn, axis=1, keepdims=True) + 1e-9
        S_, Q_ = np.meshgrid(s, q, indexing="ij")
        n1 = amp * (vn(S_, Q_ + uv0, .16, seed + 3) - .5) + amp * .6 * (vn(S_, Q_ + uv0, .055, seed + 4) - .5)
        edge = np.r_[0, np.abs(np.diff(np.arctan2(*np.diff(prof, axis=0).T))), 0]
        c = -chip * np.clip((vn(S_ * 1.0, Q_ * .4 + uv0, .19, seed + 5) - .70) * 5, 0, 1) * np.clip(edge, 0, 1)
        c = c - np.where(jt[:, None], .020, 0)
        f = n1 + c
        x3[..., 0] += r[:, :1] * dirn[:, 0] * f
        x3[..., 2] += r[:, 1:] * dirn[:, 0] * f
        x3[..., 1] += dirn[:, 1] * f
        m = sheet(x3)
        m.uv = np.stack([S_, Q_ + uv0], 2).reshape(-1, 2)
        i = len(prof) // 2
        c0 = x3[len(s) // 2].mean(0)
        a, b, c_ = (m.v[m.i[:, k]] for k in range(3))
        mid = (len(s) // 2) * len(prof)
        near = (m.i[:, 0] >= mid) & (m.i[:, 0] < mid + len(prof))
        f_ = np.sum((np.cross(b - a, c_ - a) * ((a + b + c_) / 3 - c0))[near])
        if f_ < 0:
            m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
        S.add(m, mat, node=node)
        for e, sg in ((0, -1), (-1, 1)):                          # end faces
            E = np.vstack([x3[e].mean(0)[None], x3[e]])
            T_ = np.array([[0, 1 + k, 2 + k] for k in range(len(prof) - 1)])
            nrm = np.cross(E[T_[:, 1]] - E[0], E[T_[:, 2]] - E[0]).sum(0)
            fw = np.array([t[e, 0], 0, t[e, 1]]) * sg
            S.add(Mesh(E, T_ if nrm @ fw > 0 else T_[:, ::-1]), mat, node=node)
        return i
    b = d / 2
    lift = np.linspace(-.25, h - .085, 8)
    run([(-b * (1.10 - .12 * (y + .25)), y) for y in lift] + [(b * (1.10 - .12 * (y + .25)), y) for y in lift[::-1]], wall, .020, .02, 0.0)
    c = b + .045
    run([(-b * .9, h - .090), (-c + .008, h - .088), (-c, h - .070), (-c, h - .038), (-c + .012, h - .016), (-c * .62, h - .002), (0, h + .006), (c * .62, h - .002), (c - .012, h - .016), (c, h - .038), (c, h - .070), (c - .008, h - .088), (b * .9, h - .090)], wall, .010, .045, 1.9)
    n = int(s[-1] * 95)                                          # moss on the coping and at the foot
    q, k = rg.uniform(0, s[-1], n), rg.random(n)
    q = q[rg.random(n) < np.clip(vn(q, 0 * q, .8, seed + 8) * 2.4 - .75, .04, 1)]
    n, k = len(q), k[:len(q)]
    u = np.where(k < .72, rg.uniform(-c, c, n), np.sign(rg.normal(0, 1, n)) * (b * 1.08))
    f = lambda a: np.interp(q, s, a)
    y = f(g) + np.where(k < .72, h + .004 - .022 * (np.abs(u) / c) ** 3, rg.uniform(.02, .16, n))
    a = rg.uniform(.008, .024, n)
    rx, rz = f(r[:, 0]), f(r[:, 1])
    up = np.where((k < .72)[:, None], np.stack([rx * u, np.ones(n), rz * u], 1), np.stack([rx * np.sign(u), 0 * u, rz * np.sign(u)], 1))
    S.scatter(_lump(14, 6, 2, .13, .5), "gw_moss", np.stack([f(p[:, 0]) + rx * u, y, f(p[:, 1]) + rz * u], 1), up=up, spin=rg.uniform(0, 360, n), scale=np.stack([a * 1.25, a * .75, a], 1), color=rg.uniform(.8, 1.5, (n, 1)) * [[1.05, .96, .85]], node=node, shadow=False)
    n = int(s[-1] * 60)                                           # grass at its foot, both sides
    q, sd = rg.uniform(0, s[-1], n), np.where(rg.random(n) < .5, -1, 1)
    f = lambda a: np.interp(q, s, a)
    u = sd * (b + rg.uniform(.02, .12, n))
    x, z = f(p[:, 0]) + f(r[:, 0]) * u, f(p[:, 1]) + f(r[:, 1]) * u
    S.scatter(_clump(305, 5, .22, .024, .05, .55, 2), "blade", np.stack([x, H(x, z), z], 1), up=np.stack([f(r[:, 0]) * sd * .22, np.ones(n), f(r[:, 1]) * sd * .22], 1), spin=rg.uniform(0, 360, n), scale=rg.uniform(.8, 1.6, n), color=rg.uniform(.6, 1.1, (n, 1)) * [[1, 1, .7]], node=node, shadow=False)


# ---------------------------------------------------------------- 9: things that come and go
def soil_y(x, z, R, rel=_flat):
    """height of the bare soil inside a ring, measured from the place `at`: domed, SOIL m in the middle, lumpy, below the grass at its rim"""
    q = np.hypot(x, z) / R
    lum = .030 * (vn(x, z, .42, 901) - .5) + .016 * (vn(x, z, .13, 902) - .5)
    return rel(x, z) + (.022 + SOIL * (1 - q ** 2) + lum * np.clip(3 - 3 * q, 0, 1)) * np.clip((1.02 - q) * 9, -.5, 1)


def _soil_R(S, R=0.0):
    """radius of the last bare_soil() of this place: whatever lies on the soil follows its dome. Where no soil was laid: 2.25, or the thing's own radius if that is bigger"""
    return getattr(S, "gw_soil_R", max(2.25, R))


def _spot(S, at, H, node, under=0.0):
    at = _place(at, H)
    g = _rel(at, H)
    S.node(node, at - [0, under, 0])
    return at, (lambda x, z: g(x, z) + under)


def _disc(R, rim, seed, rings=26, seg=84):
    """polar grid with a ragged outline: x, z"""
    a = np.linspace(0, 2 * math.pi, seg + 1)
    k = 1 + rim * (vn(np.cos(a) * 3, np.sin(a) * 3, .7, seed) - .5) * 2 + rim * .7 * (vn(np.cos(a) * 3, np.sin(a) * 3, .22, seed + 1) - .5) * 2
    q = np.linspace(0, 1, rings) ** .8
    return np.outer(q * R, np.cos(a) * k), np.outer(q * R, np.sin(a) * k), np.outer(q, np.ones(seg + 1))


def _in_disc(r, n, R, power=.5):
    a, d = r.uniform(0, 6.283, n), R * r.uniform(0, 1, n) ** power
    return np.cos(a) * d, np.sin(a) * d


def bare_soil(S, at, R=2.25, node="soil", H=None, seed=1, roots=9):
    """a round patch of dark crumbly earth with clods, stones and `roots` broken root ends (0 = none): the ground under a big tree, a fresh bed, a place
    where something was dug out. Rises SOIL m (.05) above the ground in the middle. Whatever is laid on the soil afterwards (leaf_carpet, frost, weeds,
    mulch) follows its dome. Moving part: node (pivot on the ground at `at`)"""
    mats(S)
    at, g = _spot(S, at, H, node)
    S.gw_soil_R = R
    r = np.random.default_rng(seed + 910)
    x, z, q = _disc(R, .05, seed)
    y = soil_y(x, z, R, g)
    y[-1] = g(x[-1], z[-1]) - .05
    m = _up(sheet(np.stack([x, y, z], 2)))
    m.uv = m.v[:, [0, 2]]
    S.add(m, "soil", node=node, shadow=False)
    n = int(122 * R * R)
    x, z = _in_disc(r, n, R * .98, .48)
    a = r.uniform(.010, .034, n) * (1 + .9 * (r.random(n) < .07))
    for k in range(3):
        S.scatter(_lump(20 + k, 6, 3, .18, .75), "soil", np.stack([x, soil_y(x, z, R, g) + a * .15, z], 1)[k::3], np.stack([r.uniform(-30, 30, n), r.uniform(0, 360, n), 0 * x], 1)[k::3], a[k::3], r.uniform(.7, 1.45, (n, 1))[k::3] * [[1, .97, .93]], node=node)
    n = int(14 * R * R)
    x, z = _in_disc(r, n, R * .96)
    a = r.uniform(.012, .045, n)
    S.scatter(_lump(24, 7, 4, .13, .62), "gw_pebble", np.stack([x, soil_y(x, z, R, g) + a * .1, z], 1), np.stack([r.uniform(-12, 12, n), r.uniform(0, 360, n), 0 * x], 1), a, r.uniform(.6, 1.05, (n, 1)) * [[1, .96, .90]], node=node)
    for k in range(roots):                                        # root ends that come out of the soil, snapped off
        b, d = k * 6.283 / roots + r.uniform(-.3, .3), r.uniform(.25, .62) * R
        o, L, th = np.array([math.cos(b), math.sin(b)]), r.uniform(.30, .75), r.uniform(.018, .042)
        t = np.linspace(0, 1, 9)
        w = np.array([-o[1], o[0]]) * r.uniform(-.35, .35)
        px, pz = o[0] * (d + L * t) + w[0] * t * t, o[1] * (d + L * t) + w[1] * t * t
        up = .085 * np.sin(t * math.pi * .86) * r.uniform(.7, 1.6) - .035 + .05 * t
        P = np.stack([px, soil_y(px, pz, R, g) + up, pz], 1)
        S.add(tube(P, th * (1.15 - .45 * t) * (1 + .10 * np.sin(t * 19 + k)), 8, False), "bark" if "bark" in S.mats else "gw_wood", node=node, ink=.008)
        e = P[-1] - P[-2]
        e /= np.linalg.norm(e)
        c = _lump(30 + k, 8, 4, .16, .45).move(scale=th * .74)
        yaw, pit = math.degrees(math.atan2(e[0], e[2])), math.degrees(math.acos(np.clip(e[1], -1, 1)))
        S.mat("gw_break", "#d9b27c", rough=.9) if "gw_break" not in S.mats else None
        S.add(c.move(tuple(P[-1]), (pit, yaw, 0)), "gw_break", node=node)


def leaf_carpet(S, at, R=2.2, node="leaves", n=950, H=None, seed=1, size=.21):
    """a round carpet of n red-brown fallen oak leaves, R = its radius, size = length of a leaf. Its moving part `node` waits 6 cm under the ground:
    the leaves appear by scale y 0 to 1 (they rise out of the ground) or by pos y"""
    mats(S)
    at, g = _spot(S, at, H, node, .06)
    r, RS = np.random.default_rng(seed + 920), _soil_R(S, R)
    x, z = _in_disc(r, int(n * 1.6), R, .5)
    k = r.random(len(x)) < np.clip(vn(x, z, .8, seed + 921) * 1.5 + .15, 0, 1)
    x, z = x[k][:n], z[k][:n]
    pile = .055 * vn(x, z, .8, seed + 921) * r.random(len(x))
    _leaves(S, x, soil_y(x, z, RS, g) + .014 + pile, z, r, size, node, tilt=17, rich=.45, shadow=True)


def frost(S, at, R=2.3, node="frost", H=None, seed=1, posts=R_POST, snow=.52, n=8):
    """thin snow in ragged patches on the ground, rime on the clods, and caps of snow on the posts of a ring() round the same middle
    (posts = radius of that ring with n posts, None = no caps). R = radius of the patch; snow = share of it that is white (.3 to .9).
    Its moving part `node` appears by scale y 0 to 1"""
    mats(S)
    at, g = _spot(S, at, H, node, .05)
    r, RS = np.random.default_rng(seed + 930), _soil_R(S, R)
    x, z, q = _disc(R, .06, seed + 3, 46, 150)
    f = vn(x, z, .55, seed + 931) * .6 + vn(x, z, .19, seed + 932) * .28 + vn(x, z, .07, seed + 933) * .12
    th = np.quantile(f, 1 - snow)
    y = soil_y(x, z, RS, g) + np.clip((f - th) * .34, -.05, .034) - .06 * np.clip(q * 12 - 11, 0, 1)
    m = _up(sheet(np.stack([x, y, z], 2)))
    lo = (f - th).ravel()
    m = Mesh(m.v, m.i[(lo[m.i].max(1) > -.03)], m.n, m.v[:, [0, 2]])
    S.add(m, "frost", node=node, shadow=False)
    m = 700
    x, z = _in_disc(r, m, R)
    a = r.uniform(.006, .017, m)
    S.scatter(_lump(40, 6, 3, .2, .6), "frost", np.stack([x, soil_y(x, z, RS, g) + .014, z], 1), np.stack([0 * x, r.uniform(0, 360, m), 0 * x], 1), np.stack([a * 1.2, a, a], 1), r.uniform(.82, 1.05, (m, 1)) * [[1, 1, 1.02]], node=node, shadow=False)
    if posts:
        for k in range(n):
            foot, rot, h = _post_frame(k, posts, g, n)
            M = trs(foot, rot)
            w = _taper(h, h)
            t = np.linspace(0, 2 * math.pi, 21)
            sq = 1 / (np.abs(np.cos(t)) ** 6 + np.abs(np.sin(t)) ** 6) ** (1 / 6)
            rows = [np.stack([np.cos(t) * w * sq * c, np.full(21, h + b), np.sin(t) * w * sq * c], 1) for c, b in ((.93, -.020), (.99, .008), (.93, .034), (.66, .050), (.30, .056), (.01, .057))]
            G = np.array(rows)
            G[1:, :, 1] += .016 * (vn(G[1:, :, 0] + k, G[1:, :, 2], .10, seed + 934) - .5)
            G[:, :, :] = np.einsum("ij,abj->abi", M[:3, :3], G) + M[:3, 3]
            c = sheet(G).outward(M[:3, 3] + [0, h - .02, 0])
            S.add(c, "frost", node=node)


def _leafblade(L, w, droop, col=1):
    """a broad weed leaf, folded along its rib, 6 triangles"""
    V, U = [], []
    for t, q in ((0, .12), (.30, .80), (.65, 1.0), (1.0, .04)):
        y = L * (.62 * t - droop * t * t)
        for sd in (-1, 0, 1):
            V.append((L * t * .85, y + (.16 * w * q if sd else 0), sd * w * q * .5))
            U.append([(col + .5 + sd * .4) / 8, .25 + .7 * t])
    I = []
    for k in range(3):
        for c in (0, 1):
            a = k * 3 + c
            I += [[a, a + 1, a + 4], [a, a + 4, a + 3]]
    m = _up(Mesh(V, I, uv=U))
    n = m.n * [1, 1, 1] + [0, .5, 0]
    return Mesh(m.v, m.i, n / np.linalg.norm(n, axis=1, keepdims=True), m.uv)


def weeds(S, at, R=2.2, node="weeds", n=170, H=None, seed=1, h=.62):
    """a patch of tall weeds on left-alone ground: wild grass, dock, thistles, dandelions, golden rod, seed stalks. R = radius of the patch.
    Its moving part `node` has its pivot on the ground: the weeds grow by scale y 0 to 1. n = plants (tufts of grass come on top); h = height of the tall ones"""
    mats(S)
    at, g = _spot(S, at, H, node, .0)
    r = np.random.default_rng(seed + 940)
    RS = _soil_R(S, R)
    ground = lambda x, z: soil_y(x, z, RS, g) - .012

    def put(parts, x, z, sc, lean=.10):
        up, sp = _tilt(r, len(x), lean), r.uniform(0, 360, len(x))
        c = r.uniform(.72, 1.18, (len(x), 1))
        for m, mat, tint in parts:
            S.scatter(m, mat, np.stack([x, ground(x, z), z], 1), up=up, spin=sp, scale=sc, color=c * [tint], node=node)
    k = int(n * 5)
    x, z = _in_disc(r, k, R, .5)
    q = r.random(k) < np.clip(vn(x, z, .7, seed + 941) * 2.2 - .4, 0, 1)
    x, z = x[q], z[q]
    s = r.uniform(.55, 1.3, len(x)) * h / .62
    for j in range(3):
        S.scatter(_clump(210 + j, 5, .38, .028, .07, .55, 3), "weed", np.stack([x, ground(x, z), z], 1)[j::3], up=_tilt(r, len(x), .16)[j::3], spin=r.uniform(0, 360, len(x))[j::3], scale=s[j::3], color=(r.uniform(.6, 1.2, (len(x), 1)) * [[1.15, 1.02, .66]])[j::3], node=node, shadow=False)
    share = lambda f: _in_disc(r, max(3, int(n * f)), R * .95, .5)
    # dock: a rosette of broad leaves with a rusty spike
    lv = _stack([_leafblade(.30 * a, .105 * a, .28 + .10 * j).move((0, .01 + .012 * j, 0), (0, j * 138, 0)) for j, a in enumerate((1, .9, 1.05, .8, .95, .7, .6))])
    sp = _stack([_blade((0, .10 + .065 * j, 0), j * 2.4, .10, .045, .035, 2, 5) for j in range(7)])
    x, z = share(.22)
    put([(lv, "weed", (.80, .98, .72)), (_stalk(.50, .02, .010), "gw_stem", (1.3, .8, .5)), (sp, "straw", (.72, .36, .22))], x, z, r.uniform(.75, 1.35, len(x)))
    # thistle: spiny leaves up a stem, round green cups with purple brushes
    st = [_stalk(h, .03, .011)]
    lf = _stack([_blade((0, .05 + h * .09 * j, 0), j * 2.3, .10, .058, .20 - .012 * j, 3, 4, .5) for j in range(9)] + [_blade((0, .06 + h * .09 * j, 0), j * 2.3 + .5, .12, .030, .13, 2, 4, .5) for j in range(9)])
    heads, cups = [], []
    for a, b, y in ((.03, 0, h), (.10, .05, h * .84), (-.07, -.07, h * .78)):
        cups.append(_lump(41, 7, 4, .06, 1.0).move((a, y, b), scale=.026))
        heads.append(_stack([_petals(9, .008, .052, .014, .95, 0, seed=1), _petals(7, .004, .055, .014, 1.3, 0, .3, seed=2)]).move((a, y + .012, b)))
        st.append(tube([(.02, y - .16, 0), (a * .6, y - .08, b * .6), (a, y, b)], .006, 3, False))
    x, z = share(.13)
    put([(_stack(st), "gw_stem", (.9, 1, .9)), (lf, "weed", (.66, .88, .92)), (_stack(cups), "gw_stem", (.75, .95, .9)), (_stack(heads), "gw_purple", (1, 1, 1))], x, z, r.uniform(.75, 1.25, len(x)))
    # golden rod: leafy stem with a plume
    gr = _stack([_blade((0, .05 + h * .075 * j, 0), j * 2.4, .06, .030, .13 - .006 * j, 2, 3, .4) for j in range(12)])
    pl = _stack([_blade((.03 - .004 * j, h * (.80 + .028 * j), 0), j * 2.4, .07, .036, .13 - .012 * j, 2, 2, .5) for j in range(11)])
    x, z = share(.14)
    put([(_stalk(h * 1.05, .03, .008), "gw_stem", (1, 1, .9)), (gr, "weed", (.9, 1, .8)), (pl, "gw_gold", (1, .92, .8))], x, z, r.uniform(.8, 1.35, len(x)))
    # dandelions and their clocks
    x, z = share(.20)
    y = ground(x, z)
    j = r.random(len(x)) < .55
    flowers(S, np.stack([x, y, z], 1)[j], "dandelion", None, 1.35, seed + 5, node)
    ck = _stack([_petals(9, .002, .040, .010, c, 0, .3 * i, seed=i) for i, c in enumerate((-.5, .0, .5, 1.05))]).move((.02, .30, 0))
    j = ~j
    x, z = x[j], z[j]
    put([(_stalk(.30, .02), "gw_stem", (1.1, 1, .9)), (_foliage(.3, 5, .17, .045, 2, .005), "gw_stem", (1, 1, 1)), (ck, "gw_white", (.92, .95, .98))], x, z, r.uniform(.8, 1.25, len(x)))
    x, z = share(.42)
    _stalks(S, x, z, ground, h * 1.35, r, node)


def vine(S, post_at, node="vine", H=None, k=None, R=R_POST, h=.95, n=210, seed=1, yaw=0.0, posts=8):
    """a creeper that winds up one square post .3 m thick and h high. post_at = foot of the post (ring() returns them); k = number of that post in a
    ring of `posts` posts gives its exact turn and lean, otherwise use yaw. n = leaves. Its moving part `node` has its pivot at the foot: it grows by
    scale y 0 to 1"""
    mats(S)
    at = _place(post_at, H)
    rot = (0, yaw, 0)
    if k is not None:
        _, rot, h = _post_frame(k, R, _flat, posts)
    S.node(node, at, rot)
    r = np.random.default_rng(seed + 950)

    def skin(th, y, off):
        sq = 1 / (np.abs(np.cos(th)) ** 7 + np.abs(np.sin(th)) ** 7) ** (1 / 7) * _taper(y, h) + off
        return np.stack([np.cos(th) * sq, y, np.sin(th) * sq], -1)
    X, O = [], []
    for j, (a0, turns, top) in enumerate(((.4, 1.15, 1.0), (2.6, -.75, .92), (4.4, .9, .70), (1.6, -.4, .52))):
        t = np.linspace(0, 1, 46)
        th = a0 + turns * 6.283 * t + .22 * np.sin(t * 11 + j)
        y = h * top * t ** .9
        P = skin(th, y, .010)
        P[0] += [math.cos(a0) * .05, -.03, math.sin(a0) * .05]
        S.add(tube(P, .0095 * (1.2 - .75 * t), 5, False), "gw_wood", node=node)
        q = r.uniform(.02, 1, int(n * (.34, .28, .22, .16)[j]))
        tq = np.interp(q, t, th) + r.normal(0, .13, len(q))
        yq = np.clip(np.interp(q, t, y) + r.normal(0, .035, len(q)), .02, h + .02)
        X.append(skin(tq, yq, r.uniform(.010, .035, len(q))))
        o = np.stack([np.sign(np.cos(tq)) * np.abs(np.cos(tq)) ** 5, .30 + 0 * tq, np.sign(np.sin(tq)) * np.abs(np.sin(tq)) ** 5], 1)
        O.append(o + r.normal(0, .16, o.shape))
    X, O = np.vstack(X), np.vstack(O)
    m = X[:, 1] > h - .06                                         # some lie over the top
    X[m, 1] = h + r.uniform(-.016, .006, int(m.sum()))
    q = r.uniform(.72, 1, int(m.sum()))
    X[m, 0] *= q
    X[m, 2] *= q
    O[m] = O[m] * .9 + [0, .6, 0]
    A = [(0, .12), (.16, .46), (.36, .20), (.52, .34), (.66, .14), (1, 0)]           # ivy: three points and two shoulders
    V, U, I = [(0, .0, 0)], [[.5, .05]], []
    for sd in (1, -1):
        b = len(V)
        for x, w in A:
            V.append((x - .1, .03 + .20 * w - .10 * x * x, w * sd))
            U.append([.5 + w * sd * .9, .05 + .9 * x])
        I += [[0, b + q, b + q + 1] for q in range(len(A) - 1)]
    lf = _up(Mesh(V, I, uv=U))
    c = lf.i.copy()
    nn = np.array(lf.n)
    nn[nn[:, 1] < 0] *= -1
    lf = Mesh(lf.v, c, (nn + [0, .8, 0]) / np.linalg.norm(nn + [0, .8, 0], axis=1, keepdims=True), lf.uv)
    n = len(X)
    S.scatter(lf, "vine", X, up=O, spin=r.uniform(0, 360, n), scale=r.uniform(.055, .115, n), color=r.uniform(.6, 1.25, (n, 1)) * np.stack([r.uniform(.8, 1.2, n), np.ones(n), r.uniform(.6, .95, n)], 1), node=node)


def mulch(S, at, R=1.1, node="mulch", H=None, seed=1, n=None):
    """round bed of brown bark chips, heaped a little, as laid round a newly planted tree; R = its radius (keep it inside the bare_soil it lies on, if
    there is one). Its moving part `node` appears by scale y 0 to 1. n = number of chips (default by size)"""
    mats(S)
    at, g = _spot(S, at, H, node, .06)
    r, RS = np.random.default_rng(seed + 960), _soil_R(S, R)
    hp = lambda x, z: soil_y(x, z, RS, g) + .050 * np.clip(1 - (np.hypot(x, z) / R) ** 4, 0, 1) - .02 * np.clip(np.hypot(x, z) / R * 8 - 7, 0, 1) + .014 * (vn(x, z, .16, 961) - .5)
    x, z, q = _disc(R, .06, seed + 9, 16, 60)
    m = _up(sheet(np.stack([x, hp(x, z), z], 2)))
    m.uv = m.v[:, [0, 2]]
    S.add(Mesh(m.v, m.i, m.n, m.uv), "soil", node=node, shadow=False)
    dens = 620 / (1 + .23 * R * R)                                # a big bed gets fewer, larger chips
    n = n or int(dens * R * R)
    x, z = _in_disc(r, n, R * 1.03, .52)
    for k in range(4):
        c = _lump(50 + k, 6, 3, .20, .5)
        c = Mesh(c.v * [1, 1, .52] + [0, .14 * math.sin(k * 2), 0] * (c.v[:, :1] ** 2), c.i).flat()
        j = slice(k, None, 4)
        a = r.uniform(.030, .066, n)[j] * (620 / dens) ** .32
        S.scatter(c, "mulch", np.stack([x, hp(x, z) + r.uniform(.004, .022, n), z], 1)[j], np.stack([r.normal(0, 20, n), r.uniform(0, 360, n), r.normal(0, 16, n)], 1)[j], np.stack([a, a * .5, a * r.uniform(.7, 1.2, len(a))], 1), (r.uniform(.45, 1.3, (n, 1)) * np.stack([np.ones(n), r.uniform(.82, 1.05, n), r.uniform(.7, 1.0, n)], 1))[j], node=node)


# ---------------------------------------------------------------- 10: a furrow that is scratched while the picture runs
def earth_ring(S, at, R=R_POST, n=28, node="er", H=None, start=90.0, way=1, seed=1, wide=1.0):
    """a circle scratched into the grass: a furrow with earth thrown up on both sides, in n pieces <node>0 .. <node>(n-1), each its own moving part
    (pivot at the middle of its arc, on the ground, own x along the circle in the walking direction, own +z away from the middle when way = 1).
    Scale every piece to .001 before the shot and to 1 one after the other behind a stick or a plough, and the circle is drawn while the picture runs.
    R = radius; start = angle of piece 0 (degrees: 0 = +x, 90 = +z towards the camera, 180 = -x); way = 1 goes +z, -x, -z, +x; wide: 1 = .36 m across"""
    mats(S)
    at = _place(at, H)
    g = _rel(at, H)
    r = np.random.default_rng(seed + 970)
    prof = [(-.17, -.035), (-.125, .012), (-.085, .060), (-.050, .048), (-.022, -.002), (.0, -.012), (.022, -.002), (.052, .056), (.092, .078), (.140, .020), (.185, -.035)]
    dig = [4, 5, 6]
    for k in range(n):
        a = math.radians(start + way * 360 / n * k)
        c = np.array([math.cos(a) * R, 0, math.sin(a) * R])
        c[1] = float(g(c[:1], c[2:])[0])
        fw = np.array([-math.sin(a), 0, math.cos(a)]) * way       # walking direction = own x
        yaw = math.atan2(-fw[2], fw[0])
        nd = S.node(f"{node}{k}", at + c, (0, math.degrees(yaw), 0))
        own = np.array([math.sin(yaw), 0, math.cos(yaw)])         # own z on the map
        sg = 1 if own @ [math.cos(a), 0, math.sin(a)] > 0 else -1
        half = math.pi * R / n
        t = np.linspace(-1.14, 1.14, 12)                          # neighbours overlap a little
        fade = np.clip((1.16 - np.abs(t)) * 4.5, 0, 1) ** .6
        G = np.zeros((12, len(prof), 3))
        for i, q in enumerate(t):
            b = q * half / R
            for j, (u, y) in enumerate(prof):
                u = u * wide * (1 + .16 * math.sin(q * 5 + k * 1.7 + j))
                rr = R + u
                p = np.array([math.sin(b) * rr, 0, sg * (math.cos(b) * rr - R)])
                w = p[0] * fw + p[2] * own + c
                lump = .034 * (vn(np.array([w[0]]), np.array([w[2]]), .085, seed + 971)[0] - .5) * (j not in dig)
                G[i, j] = p + [0, (y * wide * (.75 + .5 * vn(np.array([k + q]), np.array([0.]), .8, seed + 972)[0]) + lump) * fade[i] - .03 * (1 - fade[i]) + float(g(w[:1], w[2:])[0]) - c[1], 0]
        m = _up(sheet(G))
        m.uv = m.v[:, [0, 2]] + [k * .53, k * .31]
        S.add(m, "gw_earth", node=nd, shadow=False)
        q = 26
        x = r.uniform(-1, 1, q) * half
        u = r.choice([-1, 1], q) * np.abs(r.normal(.10, .055, q)) * wide
        b = x / R
        P = np.stack([np.sin(b) * (R + u), .02 + .045 * np.exp(-((np.abs(u) - .09) / .05) ** 2) * r.uniform(.6, 1.2, q), sg * (np.cos(b) * (R + u) - R)], 1)
        w = P[:, :1] * fw + P[:, 2:] * own + c
        P[:, 1] += g(w[:, 0], w[:, 2]) - c[1]
        s = r.uniform(.010, .032, q)
        S.scatter(_lump(60 + k % 4, 6, 3, .18, .75), "gw_earth", P, np.stack([r.uniform(-30, 30, q), r.uniform(0, 360, q), 0 * x], 1), s, r.uniform(.6, 1.25, (q, 1)) * [[1, .96, .92]], node=nd)
        q = 5                                                     # torn sods of grass on the thrown-up earth
        x, u = r.uniform(-1, 1, q) * half, r.choice([-1, 1], q) * r.uniform(.12, .19, q)
        b = x / R
        P = np.stack([np.sin(b) * (R + u), np.full(q, .012), sg * (np.cos(b) * (R + u) - R)], 1)
        w = P[:, :1] * fw + P[:, 2:] * own + c
        P[:, 1] += g(w[:, 0], w[:, 2]) - c[1]
        S.scatter(_clump(306, 5, .22, .024, .05, .9, 2), "blade", P, up=_tilt(r, q, .6), spin=r.uniform(0, 360, q), scale=r.uniform(.5, .9, q), color=r.uniform(.6, 1.05, (q, 1)) * [[1.1, 1, .65]], node=nd, shadow=False)


def er_angle(k, n=28, start=90.0, way=1):
    """(angle in degrees, x, z) of piece k of earth_ring on a circle of radius 1: where the stick has to be when that piece appears"""
    a = math.radians(start + way * 360 / n * k)
    return math.degrees(a) % 360, math.cos(a), math.sin(a)



# ---------------------------------------------------------------- 11: garden blocks: footpath, flower bed, rail fence, fallen leaves
def on_path(path, w, margin=0.0):
    """a function inside(x, z) that is True within w / 2 + margin metres of a path ((x, z) points; corners are rounded as the roads and paths round
    them). For cutting lawns and flowers out: lawn(S, lambda x, z: ~on_path(way, 1.4)(x, z), ...)"""
    p = _path(path, .1)[0]
    pad = w / 2 + abs(margin) + 1.0
    lo, hi = p.min(0) - pad, p.max(0) + pad
    res = max(.04, float((hi - lo).max()) / 3000)
    nx, nz = int((hi[0] - lo[0]) / res) + 2, int((hi[1] - lo[1]) / res) + 2
    im = np.full((nz, nx), 255, np.uint8)
    cv2.polylines(im, [np.int32(np.round((p - lo) / res))], False, 0, 1)
    d = cv2.distanceTransform(im, cv2.DIST_L2, 5) * res

    def inside(x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        i, j = np.int64(np.round((z - lo[1]) / res)), np.int64(np.round((x - lo[0]) / res))
        ok = (i >= 0) & (i < nz) & (j >= 0) & (j < nx)
        return ok & (d[np.clip(i, 0, nz - 1), np.clip(j, 0, nx - 1)] < w / 2 + margin)
    return inside


def path_y(H, x, z, u, w):
    """surface of a footpath: H + .055 in its middle, H + .02 along its two edges, so that it lies on any turf without being cut into it"""
    e = np.clip(np.abs(u) / (w / 2), 0, 1)
    return H(x, z) + .055 - .035 * e ** 3 + .008 * (vn(x, z, .5, 61) - .5) * (1 - e ** 3)


def footpath(S, path, w=1.4, H=None, seed=1, node=None, color=None, grass=1.0, stones=1.0, clear=None):
    """a garden path of pale rolled gravel along (x, z) points (its middle line), w wide, a little higher in the middle, with loose pebbles on it
    (stones = how many, 0 = none) and tufts of grass that creep in from both edges (grass = how much, 0 = none). color tints the gravel
    ("#e0a890" = red, "#a9aab2" = grey chippings). clear(x, z) = True where no edge grass may grow: where another path joins, give
    on_path(other, its width). Surface: path_y, H + .055 in the middle. Cut the lawn out with on_path(path, w). About 260 triangles a metre"""
    mats(S)
    H, rg = H or _flat, np.random.default_rng(seed + 1100)
    p, t, r, s, _ = _path(path, .22)
    U = np.linspace(-w / 2, w / 2, max(5, int(w / .22) + 1))
    m = _strip(p, r, s, U, lambda x, z, u: path_y(H, x, z, u, w), .10)
    m.uv = np.stack([m.v[:, 0] * .83 - m.v[:, 2] * .56, m.v[:, 0] * .56 + m.v[:, 2] * .83], 1)      # never lined up with the path
    S.add(m, tint(S, "gw_gravel", color), node=node, shadow=False)
    f = lambda q, a: np.interp(q, s, a)

    def lay(q, u):
        X, Z = f(q, p[:, 0]) + f(q, r[:, 0]) * u, f(q, p[:, 1]) + f(q, r[:, 1]) * u
        return X, path_y(H, X, Z, u, w), Z
    n = int(s[-1] * w * 24 * stones)
    if n:
        q, u = rg.uniform(0, s[-1], n), np.clip(rg.normal(0, .42, n), -1, 1) * (w / 2 - .03)
        u = np.where(rg.random(n) < .45, np.sign(u) * (w / 2 - np.abs(rg.normal(0, .09, n)) - .02), u)      # most loose stones are kicked to the sides
        X, Y, Z = lay(q, u)
        a = rg.uniform(.007, .019, n) * (1 + 1.5 * (rg.random(n) < .05))
        c = rg.uniform(.7, 1.15, (n, 1)) * np.array([[1.0, .96, .86], [.9, .9, .92], [1.1, 1.0, .8]])[rg.integers(0, 3, n)]
        for k in (0, 1):
            S.scatter(_lump(10 + k, 6, 3), "gw_pebble", np.stack([X, Y + a * .22, Z], 1)[k::2], np.stack([0 * X, rg.uniform(0, 360, n), 0 * X], 1)[k::2], np.stack([a, a * .62, a * rg.uniform(.7, 1.2, n)], 1)[k::2], c[k::2], node=node, shadow=False)
    if grass:
        n = int(s[-1] * 150 * grass)
        q, sd = rg.uniform(0, s[-1], n), np.where(rg.random(n) < .5, -1, 1)
        u = sd * (w / 2 - np.abs(rg.normal(-.03, .10, n)))
        ok = rg.random(n) < np.clip(vn(q, sd * 3.0, .6, seed + 6) * 2.2 - .25, .1, 1)
        if clear is not None:
            X, Y, Z = lay(q, u)
            ok &= ~np.asarray(clear(X, Z), bool)
        q, u, sd = q[ok], u[ok], sd[ok]
        X, Y, Z = lay(q, u)
        lean = -sd * .40
        up = np.stack([f(q, r[:, 0]) * lean + rg.normal(0, .2, len(q)), np.ones(len(q)), f(q, r[:, 1]) * lean + rg.normal(0, .2, len(q))], 1)
        S.scatter(_clump(304, 5, .22, .024, .055, .6, 2), "blade", np.stack([X, Y - .012, Z], 1), up=up, spin=rg.uniform(0, 360, len(q)), scale=rg.uniform(.6, 1.2, len(q)), color=rg.uniform(.66, 1.1, (len(q), 1)) * [[1.12, 1.02, .66]], node=node, shadow=False)


def flower_bed(S, at, R=1.2, kinds="mixed", H=None, seed=1, node=None, n=None, s=1.7, edge=True, green=1.0):
    """a round flower bed: a low dome of dark crumbly earth (.07 m high), R = its radius or (rx, rz) for an oval, an edging of rough stones
    (edge=False = none), n flowers of the given kinds (one of KINDS, a list of them, or "mixed"; default 30 a square metre) of size s, and low green
    leaves between them (green = how many, 0 = none). node = name of an own moving part with its pivot on the ground: the bed can rise by scale y
    0 to 1. Returns the number of flowers. A bed of R 1.2: about 16,000 triangles"""
    mats(S)
    at = _place(at, H)
    g = _rel(at, H)
    rx, rz = (float(R[0]), float(R[1])) if isinstance(R, (tuple, list)) else (float(R), float(R))
    r = np.random.default_rng(seed + 1150)
    if node:
        S.node(node, at)
    o = np.zeros(3) if node else at
    dome = lambda x, z: g(x, z) + .020 + .070 * np.clip(1 - (x / rx) ** 2 - (z / rz) ** 2, 0, 1) ** .7 + .020 * (vn(x + at[0], z + at[2], .25, 1151) - .5)
    x, z, q = _disc(1.0, .04, seed + 3, 12, 56)
    x, z = x * rx, z * rz
    y = dome(x, z)
    y[-1] = g(x[-1], z[-1]) - .06
    m = _up(sheet(np.stack([x, y, z], 2)))
    m.uv = m.v[:, [0, 2]] + at[[0, 2]]
    S.add(m, "soil", o, node=node, shadow=False)
    k = int(110 * rx * rz)                                         # clods, so that the earth is not a smooth cushion
    a, d = r.uniform(0, 6.283, k), r.uniform(0, 1, k) ** .5 * .97
    x, z = np.cos(a) * d * rx, np.sin(a) * d * rz
    c = r.uniform(.014, .040, k)
    S.scatter(_lump(31, 6, 4, .22, .7), "soil", np.stack([x, dome(x, z) + c * .2, z], 1) + o, np.stack([r.normal(0, 14, k), r.uniform(0, 360, k), 0 * a], 1), np.stack([c, c * .7, c * r.uniform(.7, 1.2, k)], 1), r.uniform(.6, 1.15, (k, 1)) * [[1, .95, .9]], node=node)
    if edge:
        per = math.pi * (3 * (rx + rz) - math.sqrt((3 * rx + rz) * (rx + 3 * rz)))
        k = max(8, int(per / .19))
        a = (np.arange(k) + r.uniform(-.2, .2, k)) * 2 * math.pi / k
        x, z = np.cos(a) * (rx + .02), np.sin(a) * (rz + .02)
        c = r.uniform(.070, .105, k)
        yaw = np.degrees(-np.arctan2(np.cos(a) * rx, -np.sin(a) * rz))
        for j in range(3):
            w = slice(j, None, 3)
            S.scatter(_lump(40 + j, 9, 6, .13, .62).flat(), "granite", np.stack([x, g(x, z) + c * .34, z], 1)[w] + o, np.stack([r.normal(0, 7, k), yaw + r.normal(0, 9, k), r.normal(0, 7, k)], 1)[w], np.stack([c * r.uniform(1.0, 1.5, k), c * .8, c], 1)[w], r.uniform(.8, 1.12, (k, 1))[w] * [[1, .99, .95]], node=node)
    n = int(30 * math.pi * rx * rz) if n is None else int(n)
    a, d = r.uniform(0, 6.283, n), r.uniform(0, 1, n) ** .5 * .86
    x, z = np.cos(a) * d * rx, np.sin(a) * d * rz
    if n:
        flowers(S, np.stack([x, dome(x, z) - .005, z], 1) + o, kinds, None, s, seed, node)
    k = int(26 * math.pi * rx * rz * green)
    if k:
        a, d = r.uniform(0, 6.283, k), r.uniform(0, 1, k) ** .5 * .93
        x, z = np.cos(a) * d * rx, np.sin(a) * d * rz
        ms = [_join([_leafblade(L, w, dr, col) for L, w, dr, col in q]) for q in ([(.16, .05, .5, 1), (.13, .045, .7, 1), (.15, .05, .4, 1)], [(.11, .06, .6, 1), (.12, .055, .8, 1)])]
        ms = [_stack([b.move((0, 0, 0), (0, 360 * i / 5 + 20 * j, 0)) for i in range(5)]) for j, b in enumerate(ms)]
        for j, b in enumerate(ms):
            w = slice(j, None, 2)
            S.scatter(b, "weed", np.stack([x, dome(x, z), z], 1)[w] + o, up=_tilt(r, k, .2)[w], spin=r.uniform(0, 360, k)[w], scale=r.uniform(.8, 1.5, k)[w], color=r.uniform(.6, 1.05, (k, 1))[w] * [[.9, 1.0, .8]], node=node, shadow=False)
    return n


def rail_fence(S, path, h=1.0, rails=2, H=None, seed=1, node=None, gap=2.1, color=None):
    """a weathered timber fence from point to point of `path` ((x, z) points; the corners stay sharp): square posts with chamfered tops about every
    `gap` metres, h high, each leaning a little, and `rails` boards (1 to 4) nailed on the side that is on the right when walking along the path.
    color tints the grey-brown wood ("#ffffff" keeps it, "#f4f0e6" = bleached, "#7a4a34" = tarred brown). Returns the feet of the posts.
    About 150 triangles a post with its boards"""
    mats(S)
    wood = tint(S, "gw_rail", color)
    H, r = H or _flat, np.random.default_rng(seed + 1180)
    P = np.asarray(path, float)[:, [0, -1]]
    pts = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(1, int(round(np.hypot(*(b - a)) / gap)))
        pts += [a + (b - a) * (j + 1) / k for j in range(k)]
    pts = np.array(pts)
    y = H(pts[:, 0], pts[:, 1])
    n = len(pts)
    lean = r.normal(0, 1.6, (n, 2))
    top = h * r.uniform(.97, 1.04, n)
    post = box(.115, 1.0, .115, .012)
    post.uv = np.stack([post.v[:, 1], post.v[:, 0] + post.v[:, 2]], 1)      # the grain runs up the post
    post = post + Mesh([[-.058, 1, -.058], [.058, 1, -.058], [.058, 1, .058], [-.058, 1, .058], [0, 1.045, 0]], [[0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]]).flat()      # a pointed cap sheds the rain
    d = np.diff(pts, axis=0)
    yaw = np.degrees(np.arctan2(-d[:, 1], d[:, 0]))
    pyaw = np.r_[yaw, yaw[-1]]
    S.scatter(post, wood, np.stack([pts[:, 0], y - .05, pts[:, 1]], 1), np.stack([lean[:, 0], pyaw, lean[:, 1]], 1), np.stack([np.ones(n), top + .05, np.ones(n)], 1), r.uniform(.8, 1.1, (n, 1)) * [[1, .98, .95]], node=node)
    rails = int(max(1, min(4, rails)))
    hs = np.linspace(h * .86, h * .36, rails) if rails > 1 else np.array([h * .8])
    bd = box(1.0, .095, .028, .006, base=False)
    bd.uv = np.stack([bd.v[:, 0] * 2.0, bd.v[:, 1] + bd.v[:, 2]], 1)
    for j in range(n - 1):
        a, b = pts[j], pts[j + 1]
        L = float(np.hypot(*(b - a)))
        side = np.array([-d[j, 1], d[j, 0]]) / (L + 1e-9) * .072       # on the right-hand side of the walking direction
        for q, hh in enumerate(hs):
            ya, yb = y[j] + hh + r.normal(0, .012), y[j + 1] + hh + r.normal(0, .012)
            mid = np.array([(a[0] + b[0]) / 2 + side[0], (ya + yb) / 2, (a[1] + b[1]) / 2 + side[1]])
            S.add(bd, wood, mid, (0, yaw[j], math.degrees(math.atan2(yb - ya, L))), (L + .16, 1, 1), node=node, ink=.006)
    return [(float(a), float(b), float(c)) for a, b, c in zip(pts[:, 0], y, pts[:, 1])]


def fallen_leaves(S, inside, box=(-6, 6, -6, 6), n=600, H=None, seed=1, node=None, size=.17, lift=.012, tilt=10.0):
    """n red, yellow and brown oak leaves lying loose wherever inside(x, z) is True within box (x0, x1, z0, z1): gathered in drifts, thin between
    them. size = length of a leaf; lift = how high above H they lie (on a lawn of .22 m about .05). With a node they can be swept away or
    scaled in (pivot at the origin of the place). 30 triangles a leaf. Returns the number laid"""
    mats(S)
    H, r = H or _flat, np.random.default_rng(seed + 1190)
    x, z = r.uniform(box[0], box[1], n * 8), r.uniform(box[2], box[3], n * 8)
    k = np.broadcast_to(np.asarray(inside(x, z), bool), x.shape) & (r.random(len(x)) < np.clip(vn(x, z, 1.7, seed + 4) * 1.9 - .6, .04, 1))
    x, z = x[k][:n], z[k][:n]
    if node and node not in S.nodes:
        S.node(node, (0, 0, 0))
    _leaves(S, x, H(x, z) + lift, z, r, size, node, tilt=tilt)
    return len(x)


# ---------------------------------------------------------------- 12: seasons
PAINT = {                                                         # material -> colour; the leaf materials are in trees.PAINT
    "autumn": dict(blade="#b9cf4c", turf="#b3bb48", meadow="#c4bc58"),
    "winter": dict(blade="#e4e6de", turf="#e6ecf4", thatch="#cdd4dc", meadow="#dcdcc8", straw="#dedac6", weed="#c9c6b0", gw_stem="#a8a088", gw_gold="#c9c2a8", gw_white="#e2e4e0",
                   gw_violet="#bdb8b0", gw_purple="#bdb8b0", gw_red="#b89a80", gw_pink="#d0c8c0", gw_blue="#b8bcc0", gw_eye="#a89a80"),
}


def season_paint(season, at=-5, dur=0.0, trees=True, ground=True):
    """the "paint" of a shot that shows a place built in summer in another season: {material: [{"at", "color"}]} for the grass, turf and flowers
    of this file (ground) and the leaves of trees.py (trees). season: autumn or winter (summer and spring give {}). at=-5 = already so when the
    shot starts; with at inside the shot (seconds or a cue) and dur seconds the colours turn while the picture runs. A plan may only paint
    materials its place has: a place has all of them once it has called mats() of both files (trees=False if it has no trees.py material).
    Paint cannot take leaves off: for bare trees also hide their leaf parts"""
    if season not in ("summer", "spring", "autumn", "winter"):
        raise ValueError("season must be summer, spring, autumn or winter")
    c = dict(PAINT.get(season, {})) if ground else {}
    if trees:
        import trees as TR
        c.update(TR.PAINT.get(season, {}))
    return {m: [dict(at=at, color=v, **({"dur": dur} if dur else {}))] for m, v in c.items()}


# ---------------------------------------------------------------- 13: a ready place: the park
PARK_WAY = [(-36, 5.0), (-15, 3.3), (-4, 2.6), (4, 2.6), (15, 3.5), (36, 5.2)]       # the broad path across, 1.9 m wide
PARK_SIDE = [(1.4, 2.9), (2.5, -2.5), (4.2, -9.0), (6.6, -17.0), (7.5, -32.0)]       # the narrow path to the gap in the fence, 1.4 m wide
PARK_OAK = (-8.0, -9.5)                                           # the big tree
PARK_SAP = (7.5, -4.5)                                            # the young tree in its bed of bark
PARK_BEDS = (((-3.6, -.6), (1.3, 1.3), ("poppy", "daisy", "blue")), ((8.4, .5), (2.0, 1.0), ("violet", "daisy", "dandelion")), ((-6.2, 6.7), (1.0, 1.0), ("poppy", "daisy")))
PARK_LEAVES = ("bigtree_a", "bigtree_b", "bigtree_c", "bigtree_limbleaves", "tree1_leaves", "tree3_leaves", "tree4_leaves", "tree5_leaves", "tree6_leaves", "far_leaves", "side_leaves")      # "hide" these and the park's trees are bare (tree2, the magnolia, is evergreen)


def park_winter(at=-5, dur=0.0, tree="old"):
    """what a shot needs to show the park, built in summer, in winter: {"paint": ..., "hide": ..., "nodes": ...}, to be put into the shot
    (shot.update(park_winter())). Grass, flowers and evergreens lose their colour, the leaf parts of the trees are hidden, the snow comes up.
    at, dur: with a time inside the shot the colours turn and the snow rises in dur seconds (the leaves are gone for the whole shot: change from
    autumn to winter between two shots). tree = the park's own setting of that name"""
    hide = [k for k in PARK_LEAVES if not k.startswith("bigtree")] + {"old": [k for k in PARK_LEAVES if k.startswith("bigtree")], "grown": ["bigtree_leaves"], "none": []}[tree]
    snow = [dict(at=-5, pos=[0, 0, 0])] if not dur else [dict(at=-5, pos=[0, -.3, 0]), dict(at=at, dur=dur, pos=[0, 0, 0])]
    return dict(paint=season_paint("winter", at, dur), hide=hide, nodes=dict(snow=snow))


def park_h(x, z):
    """height of the park's ground: level within 9 m of its middle, soft swells further out, a low rise of 1.5 m at the back"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    f = np.clip((np.hypot(x, z) - 9) / 12, 0, 1)
    b = np.clip((-z - 15) / 24, 0, 1)
    return .55 * (vn(x, z, 17, 71) - .5) * f * f * (3 - 2 * f) + 1.5 * b * b * (3 - 2 * b)


def park(S):
    """a small park, 70 m across: a lawn with daisies, a broad gravel path across and a narrow one to the back, a very old oak, six smaller trees, a
    young tree in a bed of bark, three flower beds, bushes in blossom, a clipped hedge, a bench, a stump, a rail fence with long grass behind it,
    woods all round and two rows of far hills. Looks: day, morning, sunset, grey. Ground: park_h (level within 9 m of the middle).
    Settings (plan: "setup": {"park": {...}}): season summer | autumn | winter (default summer), tree old | grown | none (the big tree), flowers 0..2
    (how many, default 1), bench, fence (true / false), leaves 0..3 (fallen leaves under the big tree), grow true = two bigger trees wait unseen at
    the young tree's place for growth(), light true = half the grass and a lighter big tree, seed = another lawn.
    Moving parts: bigtree (+ _a _b _c _limb _limbleaves: see trees.old_oak), sapling, sapling_leaves, youngtree, growntree (with grow), tree1 .. tree6
    and tree1_leaves .. (maple, magnolia, myrtle, myrtle, oak, maple), far_leaves and side_leaves (the woods), bed1 .. bed3, mulch, bed_soil, soil,
    leaves, bench, stump, hedge, snow (waits 1.5 m under the ground; park_winter() gives a shot everything for winter). PARK_LEAVES = the leaf parts.
    Standing points: lawn (the middle), front, path, path_left, path_right, bench, seat (on the bench), tree, bed, sapling, gate, far"""
    import outdoors as O
    import props as P
    import trees as TR
    o = getattr(S, "opt", None) or {}
    season = {"spring": "summer"}.get(o.get("season", "summer"), o.get("season", "summer"))
    if season not in ("summer", "autumn", "winter"):
        raise ValueError("park: season must be summer, spring, autumn or winter")
    light, sd, fl = bool(o.get("light")), int(o.get("seed", 1)), float(o.get("flowers", 1)) * (season != "winter") * (.5 if season == "autumn" else 1)
    O._base(S, ("day", "morning", "sunset", "grey"), [-30, 30, .15, 50, -30, 30])
    mats(S)
    TR.mats(S)
    S.land = "groundwork.park_h"
    H = park_h
    for m, c in {**PAINT.get(season, {}), **{k: v for k, v in TR.PAINT.get(season, {}).items() if season == "winter"}}.items():
        S.mats[m]["color"] = c                                    # a place built in autumn or winter has that season's ground (and winter's evergreens)
    at3 = lambda x, z: (float(x), float(H(x, z)), float(z))
    way, side = on_path(PARK_WAY, 1.9), on_path(PARK_SIDE, 1.4)
    ox, oz = PARK_OAK
    big = o.get("tree", "old")

    def grass(x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        g = ~way(x, z) & ~side(x, z) & (np.hypot(x - PARK_SAP[0], z - PARK_SAP[1]) > 1.12)
        if big != "none":
            g &= np.hypot(x - ox, z - oz) > (2.5 if big == "old" else 1.5)
        for (bx, bz), (rx, rz), _ in PARK_BEDS:
            g &= ((x - bx) / (rx + .10)) ** 2 + ((z - bz) / (rz + .10)) ** 2 > 1
        return g
    # ground, grass, flowers
    terrain(S, H, -52, 52, -58, 42)
    terrain(S, lambda x, z: H(x, z) - .5, -150, 150, -130, 70, step=5)      # no stripe of sky under the woods
    def near(x, z):                                               # thick grass round the middle that thins out softly: no line shows where it ends
        x, z = np.asarray(x, float), np.asarray(z, float)
        q = np.hypot(x / 17.0, (z - 3) / 15.0)
        return np.abs(np.modf(np.sin(x * 127.1 + z * 311.7) * 43758.5453)[0]) < np.clip((1 - q) / .45, 0, 1)
    n = 30000 if light else 56000
    lawn(S, lambda x, z: grass(x, z) & (z > -28.0), H, box=(-36, 36, -28, 26), n=int(n * .45), h=.30, seed=sd + 1)
    lawn(S, lambda x, z: grass(x, z) & near(x, z), H, box=(-17, 17, -12, 18), n=n, seed=sd, focus=(0, 13), fall=14.0, under=False)
    meadow(S, lambda x, z: (z <= -28.4) & ~side(x, z), H, box=(-38, 38, -46, -28.4), n=int(n * .22), seed=sd + 2)
    stand = dict(lawn=(0, 0), front=(0, 7.0), bench=(4.6, 1.62), tree=(ox + 1.5, oz + 2.4), bed=(-3.6, 1.25), sapling=(7.5, -3.1), far=(0, -18.0))
    if fl:
        for kind, k, q in (("daisy", 260, 1), ("dandelion", 120, 2), ("violet", 90, 3), ("clover", 170, 4)):
            pl = sprinkle(grass, (-14.5, 14.5, -10.5, 14.5), int(k * fl), sd + q, .85)
            for x, z in stand.values():                           # no flower where somebody will stand
                pl = pl[np.hypot(pl[:, 0] - x, pl[:, 1] - z) > .8]
            flowers(S, pl, kind, H)
    footpath(S, PARK_WAY, 1.9, H, sd, stones=.5, clear=on_path(PARK_SIDE, 1.5))
    footpath(S, PARK_SIDE, 1.4, H, sd + 1, stones=.5, clear=on_path(PARK_WAY, 2.0))
    for k, ((bx, bz), R, kinds) in enumerate(PARK_BEDS):
        flower_bed(S, (bx, bz), R, kinds, H, sd + k, f"bed{k + 1}", n=None if fl == 1 else int(30 * math.pi * R[0] * R[1] * fl), green=float(season != "winter"))
    # the young tree in its bed, and the two it can grow into
    bare_soil(S, PARK_SAP, 1.15, "bed_soil", H, sd + 3, roots=0)
    mulch(S, PARK_SAP, 1.0, "mulch", H, sd)
    TR.sapling(S, at3(*PARK_SAP), "sapling", 1.5, 3, False, season)
    if o.get("grow"):
        TR.young_oak(S, at3(*PARK_SAP), "youngtree", 5.0, 12, season)
        TR.new_oak(S, at3(*PARK_SAP), "growntree", 18.0, 12, .5 if light else 1.0, season)
        for k in ("youngtree", "growntree"):
            S.nodes[k]["scale"] = [.001, .001, .001]              # unseen until a shot scales them up
    # the big tree, bare earth and old leaves under it
    if big == "old":
        TR.old_oak(S, at3(ox, oz), "bigtree", 4, .5 if light else 1.0, 16.0, season, ice=False)
    elif big == "grown":
        TR.new_oak(S, at3(ox, oz), "bigtree", 20.0, 12, .5 if light else 1.0, season)
    elif big != "none":
        raise ValueError("park: tree must be old, grown or none")
    if big != "none":
        bare_soil(S, (ox, oz), 2.6 if big == "old" else 1.6, "soil", H, sd, roots=0)
        k = int(float(o.get("leaves", 1)) * {"summer": 220, "autumn": 1500, "winter": 500}[season])
        fallen_leaves(S, lambda x, z: (way(x, z) | side(x, z) | grass(x, z)) & (np.hypot(x - ox, z - oz) < 12), (ox - 12, ox + 12, oz - 12, oz + 12), k, lambda x, z: H(x, z) + np.where(way(x, z) | side(x, z), .045, .09), sd, "leaves", lift=.02)
        if season != "winter":
            r = np.random.default_rng(sd + 40)
            a, d = r.uniform(0, 6.283, 22), r.uniform(1.8, 6.5, 22)
            TR.acorn_scatter(S, [(x, float(H(x, z)) + .05, z) for x, z in zip(ox + np.cos(a) * d, oz + np.sin(a) * d)])
    # smaller trees, bushes, hedge
    for k, (kind, x, z, h, q) in enumerate((("maple", 15.0, -9.0, 9.5, 2), ("magnolia", -19.0, -3.0, 8.5, 6), ("myrtle", 13.5, 6.8, 5.0, 4), ("myrtle", -16.5, 5.6, 4.6, 5), ("oak", 21.0, -19.0, 11.0, 3), ("maple", -1.0, -24.5, 10.0, 7))):
        S.node(f"tree{k + 1}", at3(x, z))
        S.node(f"tree{k + 1}_leaves", (0, 0, 0), parent=f"tree{k + 1}")
        TR.street_tree(S, (0, 0, 0), h, q, kind, f"tree{k + 1}", f"tree{k + 1}_leaves", season)
    bloom = season == "summer"
    for x, z, rr, q, b in ((-12.5, 1.2, 1.1, 1, "pink"), (-14.3, -.9, .8, 2, None), (11.6, 2.0, .9, 3, "#ff8a1e"), (13.3, .5, 1.2, 4, "pink"), (-2.4, -19.5, 1.0, 5, "white"), (12.0, -18.0, 1.1, 6, None), (-13.6, 8.8, .9, 7, "yellow"),
                           (14.6, 9.6, 1.0, 8, "violet"), (-22.0, -12.0, 1.3, 9, None), (24.0, -8.0, 1.2, 10, "white"), (5.4, -22.0, .9, 11, "pink")):
        TR.shrub(S, at3(x, z), rr, q, b if bloom else None, dense=1.0 if light else 1.6)      # fuller than the default: a big bush in full sun must not show its core
    q = np.linspace(0, 1, 12)
    S.node("hedge", (0, float(H(9.6 + 6.8 * q, -12.6 + 1.2 * q).min()) - .02, 0))
    S.into = "hedge"
    TR.hedge(S, (9.6, -12.6), (16.4, -11.4), 1.0, .8, sd, dense=.6 if light else 1.0)
    S.into = None
    # things to sit on, the fence, the woods, the hills
    if o.get("bench", True):
        S.node("bench", (4.6, 0, 1.0), (0, -6, 0))
        S.into = "bench"
        P.bench(S, (0, 0, 0), 0)
        S.into = None
    TR.stump(S, at3(5.8, 6.4), .34, .50, "stump", sd + 2)
    if o.get("fence", True):
        rail_fence(S, [(-38, -26.3), (-18, -27.8), (6.3, -28.2)], 1.05, 3, H, sd)
        rail_fence(S, [(8.5, -28.2), (20, -27.6), (38, -25.4)], 1.05, 3, H, sd + 1)
    S.node("far_back", (0, 1.4, 0))                               # the woods at the back stand on the rise
    S.node("far_leaves", (0, 0, 0), parent="far_back")
    S.node("far_side", (0, -.3, 0))                               # the ground swells under the woods at the sides: their trunks go a little into it
    S.node("side_leaves", (0, 0, 0), parent="far_side")
    S.into = "far_back"
    for k, pth in enumerate(([(-50, -37), (-32, -43), (-12, -44)], [(-14, -45), (4, -46), (22, -44)], [(20, -45), (36, -42), (52, -35)])):
        TR.tree_wall(S, pth, 12 + k % 2, sd + 10 + k, leafnode="far_leaves", season=season)
    S.into = "far_side"
    for k, pth in enumerate(([(-37, 22), (-38, 2), (-40, -20), (-46, -36)], [(38, 22), (39, 2), (41, -20), (48, -34)], [(-38, 30), (-14, 35), (14, 35), (38, 30)])):
        TR.tree_wall(S, pth, 11 + k % 2, sd + 20 + k, leafnode="side_leaves", season=season)
    S.into = None
    S.mat("gw_far1", "#6fa873" if season != "winter" else "#c9d6e2", rough=1)
    S.mat("gw_far2", "#86aecb" if season != "winter" else "#b9cbe0", rough=1)
    O.hills(S, "far1", "gw_far1", 5, 110, 190, 26, sharp=.7, y=-6)
    O.hills(S, "far2", "gw_far2", 23, 210, 330, 55, sharp=.5, y=-6)
    # a hand of snow: it waits under the ground unless the place is built in winter
    bare = 0 if big == "none" else 2.3 if big == "old" else 1.3

    def snow_top(x, z):
        f = vn(x, z, 1.1, 701) * .6 + vn(x, z, .34, 702) * .4 - .5
        y = np.where(way(x, z) | side(x, z) | (np.hypot(x - ox, z - oz) < bare), -.25, .095 + .08 * f)      # trodden paths and the earth under the big tree stay bare
        return H(x, z) + y
    S.node("snow", (0, 0 if season == "winter" else -1.5, 0))
    terrain(S, snow_top, -40, 40, -48, 34, mat="frost", step=.5, node="snow")
    # standing points
    pw = _path(PARK_WAY, .1)[0]
    on_way = lambda x: (float(x), float(np.interp(x, pw[:, 0], pw[:, 1])))
    stand.update(path=on_way(0), path_left=on_way(-9), path_right=on_way(10), gate=(7.3, -27.5))
    for k, (x, z) in stand.items():
        S.spot(k, (x, float(H(x, z)) + (.05 if k.startswith("path") or k == "gate" else 0), z))
    S.spot("seat", (4.6, .46, 1.02), 0)
