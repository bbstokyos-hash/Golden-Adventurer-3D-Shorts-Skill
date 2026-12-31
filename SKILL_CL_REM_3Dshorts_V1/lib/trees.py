"""Trees and bushes: oaks from a sapling to a very old tree, maple, myrtle, magnolia, background woods, bushes, hedges, ivy, stumps, acorns.

Metres, y up, ground y=0. A crown is built the way a real one is: limbs, branches that leave the limbs, thin branches that open into a clump,
twigs, and rosettes of modelled leaves at the ends. Leaves are S.scatter copies: the colour of a rosette comes from its place (bright outside and
on top, dark blue-green inside), the hue from its material. Every block calls mats(S) itself. Used by the place "park" (groundwork.py).

BLOCKS (S = the place; `at` = (x, y, z) of the foot; all sizes in metres; triangles and seconds measured, each block built alone)
  tree(S, at, kind="oak", age="grown", h=None, season="summer", seed=None, node=None, quality=1.0, leaf=None) -> {"node", "h", "wide"}
        the one way in. kind oak with age sapling (1.5 m high, .9 wide) | young (5 x 4.2) | garden (9 x 7.5, round) | grown (20 x 17) | old (16 x 22);
        kind maple (9 x 6), myrtle (5 x 3.6, pink blossom), magnolia (9 x 5.2, white flowers, evergreen). Its own moving part (tree1, tree2, ...
        or `node`), leaves on node_leaves (old: node_a, _b, _c)
  old_oak(S, at, node="oldoak", seed=4, quality=1.0, h=16.0, season="summer", leaf=None, ice=True) -> {"limb", "leaves", "wood", "twigs"}
        316,000 triangles, .3 s (quality .5: about 200,000). Parts: node, node_a/_b/_c (leaves 50/30/20 %), node_limb (a low limb that can break off,
        pivot at its joint), node_limbleaves, node_ice, node_ice2 (ice and icicles: hide them unless it is winter, or build with ice=False)
  new_oak(S, at, node="newoak", h=20.0, seed=12, quality=1.0, season="summer", leaf=None)      243,000 triangles, .3 s. Parts: node, node_leaves
  young_oak(S, at, node="youngoak", h=5.0, seed=12, season="summer", leaf=None)                59,000 triangles. Parts: node, node_leaves
  sapling(S, at, node="sapling", h=1.5, seed=3, ball=True, season="summer", leaf=None)         12,000 triangles. Parts: node, node_ball (root ball, .4 m, below the ground line)
  street_tree(S, at, h=9.0, seed=1, kind="oak", node=None, leafnode=None, season="summer", leaf=None)      21,000 triangles; fixed, or on existing parts
  tree_wall(S, path, h=11.0, seed=1, step=None, deep=1.6, mats2=("leaf_bg", "leaf_bg2"), shadow=False, leafnode=None, season="summer") -> number of trees
        light background trees along (x, z) points, for 20 m and further away: 13,000 triangles for 40 m
  shrub(S, at, r=.7, seed=1, bloom=None, mat="leaf_shrub", squash=.85, node=None, dense=1.0)   a bush 2 r wide, 1.5 r high: 4,500 triangles (r 1.2 in blossom: 12,000)
  hedge(S, a, b, h=1.1, w=.7, seed=1, mat="leaf_hedge", dense=1.0, leaf=.12)                    clipped, from a to b ((x, z)): 3,700 triangles a metre
  ivy_bank(S, a, b, h=.8, depth=None, seed=1, side=1, leaf=.17, dense=1.0, mat="leaf_ivy")      a bank under hanging ivy: 1,300 triangles a metre
  stump(S, at, r=.34, h=.72, node=None, seed=1, bark="bark_old")                               a sawn stump with year rings: 3,500 triangles
  acorn(S, at, node=None, s=1.0, rot=(0, 0, 0))                                                one acorn, 2.5 cm at s=1 (s=5 for a close picture): 3,100 triangles
  acorn_scatter(S, places, s=1.6, seed=1, node=None)                                           acorns on the ground: 155 triangles each
  leaf_mat(S, like="leaf_bg", color=None, season="summer") -> material name or None            a leaf material in an own colour, for mat= and mats2=
  growth(at, t0=0.0, dur=3.5, small="sapling", middle="youngoak", big="newoak") -> {node: keys}  the "nodes" of a shot in which a tree grows up

SEASONS
  At building: season="autumn" gives a tree its own yellow-brown leaf material (blossom is left off), season="winter" a bare tree (the magnolia keeps
  its leaves); "spring" is the same as summer. A place usually passes its own setting on: season=S.opt.get("season", "summer").
  While the picture runs: build in summer and give the shot a "paint" (colours of PAINT, or groundwork.season_paint(season), which also turns the
  grass); for bare trees also "hide" the leaf parts. Tested example (place park, see groundwork.py):
      {"id": "s2", "set": "park", "paint": {"leaf_old": [{"at": 0.6, "dur": 1.6, "color": "#a9772c"}], "leaf_bg": [{"at": 0.6, "dur": 1.6, "color": "#e0902c"}]}}
      {"id": "s3", "set": "park", "paint": groundwork.season_paint("winter"), "hide": list(groundwork.PARK_LEAVES)}
  Leaf materials: leaf_old (old oak), leaf_new (grown), leaf_young, leaf_sap (sapling), leaf_bg (oak, woods), leaf_bg2 (maple, myrtle, woods), leaf_mag,
  leaf_shrub, leaf_hedge, leaf_ivy; blossom: bloom_pink, bloom_white, bloom_red, bloom_violet, bloom_yellow. Other materials a plan may paint:
  bark_old, bark_new, bark_bg, bark_myrtle, oak_moss, oak_wood (sawn wood), oak_ice, acorn_nut, acorn_cap.

GROWING AND AGES
  Every tree of tree(), old_oak, new_oak, young_oak, sapling stands on a moving part with its pivot at the foot, so a shot can scale it:
      "nodes": {"tree1": [{"at": -5, "scale": 0.001}, {"at": 0.5, "dur": 2.0, "ease": "out", "scale": 1}]}        one tree rises out of the ground
      "nodes": trees.growth((7.5, 0, -4.5), 0.4, 3.2, "sapling", "youngtree", "growntree")                           three ages, one after the other
  growth() needs the three trees built at the same place; the two bigger ones wait scaled to .001. The next one always grows out from inside the
  one before. A thing that only appears (weeds, frost, a vine) grows best by scale [1, 0.001, 1] to 1. A tree can also fall: "rot" on its part.
  A view from above cannot see under a wide crown: show what happens at the foot of a big tree from eye height.

LIGHTER
  quality=.5 on old_oak, new_oak and tree(); dense=.5 on shrub, hedge and ivy_bank; a higher `step` on tree_wall; street_tree instead of new_oak
  for any tree further than 15 m away.
"""
import math
import re
import numpy as np
import tex as T
from kit import Mesh, box, cyl, lathe, sphere, tube, many, trs

_UP = np.array([0., 1., 0.])


# ---------------------------------------------------------------- painted surfaces
def _bark(base="#7d5c46", dark="#33222a", light="#b48f6c", n=1024, plates=4, breaks=5, seed=1, moss=None):
    """bark: `plates` upright plates across the tile, each with its own tone, broken here and there; grooves lie on whole plate numbers"""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    t2 = 2 * np.pi
    w = sum(np.sin(t2 * (y * k + a)) / k for k, a in zip((1, 2, 3, 5), r.random(4))) * .030
    u = (x + w * .5) * plates
    k = np.floor(u).astype(int) % plates
    f = u - np.floor(u)
    edge = np.minimum(f, 1 - f) * 2                                # 0 in the groove, 1 on the plate's middle
    body = np.clip(edge / .30, 0, 1) ** .7
    tone = np.array(r.uniform(-.10, .10, plates), np.float32)[k]
    br = np.zeros_like(x)
    for q in range(plates):                                        # cross cracks, each at its own height
        for b in r.random(breaks):
            sl = r.uniform(-.16, .16)
            d = np.abs((y - b - (f - .5) * sl + .012 * np.sin(f * 9 + q) + .5) % 1 - .5)
            br = np.maximum(br, (k == q) * np.exp(-(d / .0065) ** 2) * r.uniform(.5, 1))
    grain = T.strokes(n, 5200, 120, 5, math.pi / 2, .10, seed + 3) * .16 + T.strokes(n, 900, 260, 9, math.pi / 2, .06, seed + 4) * .12
    v = .14 + .46 * body + tone + grain * body + (T.noise(n, 9, seed + 5, 4) - .5) * .20 + .10 * np.clip(1 - np.abs(f - .34) / .16, 0, 1) - br * .42
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32))
    c = T.warm(c, 0) * (1 + ((T.noise(n, 5, seed + 8, 3) - .5) * .12)[..., None] * np.array([1.2, 0, -1.2], np.float32))
    if moss:
        m = np.clip((T.noise(n, 7, seed + 9, 5) - .55) * 5, 0, 1)[..., None] * .55
        c = c * (1 - m) + T.rgb(moss) * (.55 + .7 * v[..., None]) * m
    return T.done(c)


def _leafmap(n=512, seed=5, tints=((1.00, 1.00, 1.00), (1.06, 1.02, .84), (.84, .92, .92), (.95, 1.04, .90)), vein=1.0):
    """four leaves side by side in pale greys (the material gives the hue): darker foot, pale midrib and side veins, soft patches"""
    cv = T.cv2
    out = np.zeros((n, n, 3), np.float32)
    h = n // 2
    yy, xx = np.mgrid[0:h, 0:h].astype(np.float32) / h
    for q, c in enumerate(tints):
        v = 1 - yy                                                 # 0 at the stalk, 1 at the tip
        g = .74 + .20 * v + .06 * np.abs(xx - .5) * 2 + (T.noise(h, 5, seed + q, 3) - .5) * .12
        g -= .07 * (xx < .5)                                       # the two halves catch the light differently
        L = np.zeros((h, h), np.float32)
        for k in range(1, 7):
            a = .08 + k * .125
            for s in (-1, 1):
                p = np.array([[.5, a], [.5 + s * .20, a + .10], [.5 + s * .40, a + .17]])
                cv.polylines(L, [np.int32(np.c_[p[:, 0], 1 - p[:, 1]] * h * 8)], False, .55, 2, cv.LINE_AA, 3)
        cv.line(L, (h // 2, h), (h // 2, int(h * .05)), 1.0, 5, cv.LINE_AA)
        L = cv.GaussianBlur(L, (0, 0), .8)
        g = np.minimum(g + L * .20 * vein, 1.05)
        out[(q // 2) * h:(q // 2) * h + h, (q % 2) * h:(q % 2) * h + h] = g[..., None] * np.array(c, np.float32)
    return T.done(out * 236)


def _mossy(n=1024, seed=31):
    f = T.noise(n, 12, seed, 5) * .55 + T.noise(n, 70, seed + 1, 2) * .45
    c = T.paint("#5c8a2c", "#22451f", "#a9c74a", np.clip(f + T.strokes(n, 9000, 14, 4, 0, 3, seed + 2) * .18, 0, 1).astype(np.float32))
    return T.done(c)


def _soil(n=1024, seed=41):
    return T.blotch("#6b4530", "#3a231c", "#94684a", n, 7, seed, 160, "#a58468")


def _fibre(n=512, seed=51):
    f = .55 + .4 * T.strokes(n, 2600, 150, 4, math.pi / 2, .05, seed) + (T.noise(n, 6, seed, 3) - .5) * .3
    return T.done(T.paint("#d9a562", "#9a6335", "#f3d79c", np.clip(f, 0, 1).astype(np.float32)))


def _sack(n=1024, seed=61, k=44):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n * k
    a, b = x % 1, y % 1
    over = (np.floor(x) + np.floor(y)) % 2
    h = np.where(over > 0, np.sin(np.pi * a) * (.75 + .25 * np.sin(np.pi * b)), np.sin(np.pi * b) * (.75 + .25 * np.sin(np.pi * a)))
    r = np.random.default_rng(seed)
    v = .18 + .55 * h + (T.noise(n, 6, seed, 4) - .5) * .35 + r.uniform(-.12, .12, k)[np.floor(x).astype(int) % k] + r.uniform(-.12, .12, k)[np.floor(y).astype(int) % k]
    return T.done(T.paint("#c89e64", "#6d4a2c", "#ecd09a", np.clip(v, 0, 1).astype(np.float32)))


def _nut(n=512, seed=71):
    """v = 0 at the point, 1 under the cap: honey brown, darker streaks, pale shoulder under the cap"""
    y = 1 - np.mgrid[0:n, 0:n][0].astype(np.float32) / n
    g = np.random.default_rng(seed).random((5, 46)).astype(np.float32) * 2 - 1        # long soft streaks from cap to point
    s = T.cv2.resize(np.hstack([g, g[:, :6]]), (int(n * 52 / 46), n), interpolation=T.cv2.INTER_CUBIC)[:, :n]
    v = .48 + .20 * s + .34 * np.clip((y - .62) / .30, 0, 1) - .34 * np.clip((.16 - y) / .16, 0, 1) + (T.noise(n, 4, seed, 3) - .5) * .16
    return T.done(T.paint("#b8692a", "#5e2c14", "#ecb869", np.clip(v, 0, 1).astype(np.float32)))


def mats(S):
    """all materials of this module, made once"""
    if "leaf_old" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    lm = g("oak_leafmap2", _leafmap)
    S.mat("bark_old", "#ffffff", g("oak_bark_a5", _bark, "#9c7656", "#3d2730", "#e0b98c", 1024, 4, 2, 3), 1.0, .95, bump=.95)
    S.mat("bark_new", "#ffffff", g("oak_bark_b6", _bark, "#ab8a6c", "#4a343a", "#ecd2ac", 1024, 4, 3, 11), 1.0, .95, bump=.95)
    S.mat("bark_bg", "#ffffff", g("oak_bark_c5", _bark, "#94704f", "#3d2a2e", "#d0a67c", 512, 4, 2, 17), 1.0, .95, bump=.7)
    S.mat("bark_myrtle", "#c99a72", rough=.6)
    S.mat("bark_twig", "#70503c", rough=.95)
    S.mat("oak_moss", "#ffffff", g("oak_moss1", _mossy), .9, 1.0, bump=.8)
    S.mat("oak_soil", "#ffffff", g("oak_soil1", _soil), 1.4, 1.0, bump=.8)
    S.mat("oak_wood", "#ffffff", g("oak_fibre1", _fibre), .6, .85, bump=.6)
    S.mat("oak_ice", "#cfeeff", rough=.05, emit=.10, alpha=.50)
    S.mat("oak_icewhite", "#eefaff", rough=.25, emit=.06)
    for n, c, w in (("leaf_old", "#64ad2f", .05), ("leaf_new", "#7fc436", .05), ("leaf_young", "#86cb3a", .035), ("leaf_bg", "#62a836", .05), ("leaf_bg2", "#80bd3c", .05),
                    ("leaf_shrub", "#5aa83c", .02), ("leaf_hedge", "#4c9c3a", .012), ("leaf_ivy", "#4a9a40", .012)):
        S.mat(n, c, lm, 1.0, .95, wind=w, leafy=True)
    S.mat("leaf_sap", "#86c93c", g("oak_leafmap_big1", _leafmap, 1024, 25, ((1.0, 1.0, 1.0), (1.05, 1.02, .86), (.90, .96, .92), (.97, 1.04, .90)), 1.3), 1.0, .6, wind=.012, leafy=True)
    S.mat("leaf_mag", "#2f8a44", lm, 1.0, .66, wind=.03, leafy=True)
    S.mat("sap_rib", "#c3e27a", rough=.7)
    S.mat("sap_stem", "#8b6a45", rough=.85)
    S.mat("bloom_pink", "#f0609c", rough=.7, wind=.04, leafy=True)
    S.mat("bloom_white", "#fff6e6", rough=.6, wind=.03, leafy=True)
    S.mat("bloom_red", "#e2402f", rough=.6, wind=.02, leafy=True)
    S.mat("bloom_violet", "#8d6be0", rough=.6, wind=.02, leafy=True)
    S.mat("bloom_yellow", "#f7c62f", rough=.6, wind=.02, leafy=True)
    S.mat("oak_sack", "#ffffff", g("oak_sack1", _sack), .42, .95, bump=.8)
    S.mat("oak_rope", "#d9b06c", rough=.95)
    S.mat("acorn_nut", "#ffffff", g("oak_nut2", _nut), 1.0, .20)
    S.mat("acorn_cap", "#9b7440", rough=.85)
    S.mat("acorn_capd", "#5f4224", rough=.95)


SEASONS = ("summer", "spring", "autumn", "winter")
# material -> colour for a shot's "paint" (see season_paint in groundwork.py): the leaves of a whole place turn
PAINT = {
    "autumn": dict(leaf_old="#a9772c", leaf_new="#c08a2a", leaf_young="#d09a30", leaf_bg="#e0902c", leaf_bg2="#cf552c", leaf_shrub="#b5a63e", leaf_sap="#cf9a34", bloom_pink="#b0704c"),
    "winter": dict(leaf_old="#8a5a34", leaf_new="#8f6238", leaf_young="#94683c", leaf_bg="#8a6a45", leaf_bg2="#94603c", leaf_shrub="#6f7f4a", leaf_hedge="#5f7f48", leaf_ivy="#5c7a4c", leaf_sap="#9a6c3c",
                   bloom_white="#3c5a34", bloom_yellow="#3c5a34", bloom_pink="#8a6a45"),
}


def leaf_mat(S, like="leaf_bg", color=None, season="summer"):
    """the name of a leaf material: `like` itself in summer, an own copy in the autumn colour or in `color` ("#hex"), None in winter (bare).
    Use it for mat= of shrub, hedge and ivy_bank, for mats2= of tree_wall, or to give one tree its own colour"""
    mats(S)
    if season not in SEASONS:
        raise ValueError(f"season must be one of {', '.join(SEASONS)}")
    if season == "winter" and color is None:
        return None
    c = color or (PAINT["autumn"].get(like) if season == "autumn" else None)
    if c is None:
        return like
    name = f"{like}_{c.lstrip('#')}"
    if name not in S.mats:
        S.mats[name] = dict(S.mats[like], color=c)
    return name


# ---------------------------------------------------------------- curves and wood
def _spline(P, n):
    """smooth curve through the points, n samples evenly spread along it"""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for k in range(len(P) - 1):
        a, b, c, d = Q[k:k + 4]
        t = np.linspace(0, 1, 14, endpoint=False)[:, None]
        out.append(.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    X = np.vstack(out + [P[-1:]])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    s = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, X[:, k]) for k in range(3)], 1)


def _frames(p):
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    u = np.cross([0, 0, 1.] if abs(t[0][2]) < .8 else [1., 0, 0], t[0])
    U = []
    for d in t:                                                    # the ring is carried along, so the bark never twists by itself
        u = u - d * (u @ d)
        u = u / (np.linalg.norm(u) + 1e-12)
        U.append(u)
    U = np.array(U)
    return t, U, np.cross(t, U)


def _smooth(r, n, step, amp=1.0):
    """smooth random line of n values, one knot every `step` values, -amp..amp"""
    m = max(2, int(n / step) + 2)
    return np.interp(np.linspace(0, m - 1, n), np.arange(m), r.uniform(-amp, amp, m))


class _Bag:
    """collects pieces of one material into one mesh"""

    def __init__(s):
        s.V, s.N, s.U, s.I, s.o = [], [], [], [], 0

    def put(s, v, n, u, i):
        s.V.append(v)
        s.N.append(n)
        s.U.append(u)
        s.I.append(np.asarray(i) + s.o)
        s.o += len(v)

    def mesh(s):
        return Mesh(np.vstack(s.V), np.vstack(s.I), np.vstack(s.N), np.vstack(s.U)) if s.V else None


def _grid(V, uv, bag):
    """closed skin (last column = first) with smooth normals, outside facing out for rings that run along a curve"""
    R, C = V.shape[:2]
    dc = np.roll(V[:, :-1], -1, 1) - np.roll(V[:, :-1], 1, 1)
    dr = np.gradient(V[:, :-1], axis=0)
    n = np.cross(dc, dr)
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    n = np.concatenate([n, n[:, :1]], 1)
    q = np.arange(R * C).reshape(R, C)
    a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    bag.put(V.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))


def _pipe(bag, p, r, seg=7, plates=None, v0=0.0, knob=0.0, rng=None):
    """round branch; plates = how many bark plates go round it"""
    t, U, W = _frames(p)
    rr = np.broadcast_to(np.asarray(r, float), len(p))
    a = np.linspace(0, 2 * np.pi, seg + 1)
    k = np.ones((len(p), seg + 1))
    if knob and rng is not None:
        k[:, :-1] += rng.uniform(-knob, knob, (len(p), seg))
        k[:, -1] = k[:, 0]
    V = p[:, None] + (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None]) * (rr[:, None] * k)[..., None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    m = plates or max(2, int(round(2 * np.pi * rr.max() / .14)))
    _grid(V, np.stack([np.broadcast_to(np.linspace(0, m / 4, seg + 1), (len(p), seg + 1)), np.broadcast_to(((L + v0) / .75)[:, None], (len(p), seg + 1))], 2), bag)


_OFF = np.array([0, .13, .36, .66, .88])
_PRO = np.array([0, .74, 1.0, .93, .66])


def _ridged(p, r, K, depth, rng, twist=.10, step=9, wob=.20, brk=.5):
    """thick wood with real bark: K long plates with grooves between them, wandering, twisted a little and broken here and there.
    p: rows x 3, r: rows, or a function (row number, angles) -> radius. Returns the grid of points and the uv grid"""
    M = len(p)
    t, U, W = _frames(p)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    G = np.stack([k + _smooth(rng, M, step, wob) for k in range(K)], 1)            # where each groove runs
    G = np.concatenate([G, G[:, :1] + K], 1)
    deep = np.stack([.62 + _smooth(rng, M, step * .8, .38) for _ in range(K)], 1)  # how deep it is
    high = np.stack([.80 + _smooth(rng, M, step * .7, .30) for _ in range(K)], 1)
    for k in range(K):                                                             # cross breaks of the plates
        for _ in range(int(L[-1] * brk + rng.random())):
            j = int(rng.integers(1, M - 1))
            high[j, k] *= .25
    x, h, uu = [], [], []
    for k in range(K):
        w = G[:, k + 1] - G[:, k]
        d1 = deep[:, (k + 1) % K]
        for o, q in zip(_OFF, _PRO):
            x.append(G[:, k] + w * o)
            g = -(deep[:, k] * (1 - o) + d1 * o)
            h.append(g + q * (high[:, k] - g))
            uu.append(np.full(M, k + o))
    x.append(x[0] + K)
    h.append(h[0])
    uu.append(np.full(M, K))
    x, h, uu = np.stack(x, 1), np.stack(h, 1), np.stack(uu, 1)
    a = x / K * 2 * np.pi + twist * L[:, None]
    rr = r(np.arange(M), a) if callable(r) else np.asarray(r, float)[:, None] * np.ones_like(a)
    dd = depth if np.ndim(depth) == 0 else np.asarray(depth)[:, None]
    R = rr + h * dd
    V = p[:, None] + (np.cos(a)[..., None] * U[:, None] + np.sin(a)[..., None] * W[:, None]) * R[..., None]
    V[:, -1] = V[:, 0]
    return V, np.stack([uu / 4, np.broadcast_to((L / .75)[:, None], uu.shape)], 2), a, h


def _outline(bag, V, w, rows=2, keep=(1, 3)):
    """ink shell for a ridged skin, from every second row and the plates' shoulders only"""
    n = V.shape[1] - 1
    c = [k for k in range(n) if k % 5 in keep]
    j = np.unique(np.r_[np.arange(0, len(V), rows), len(V) - 1])
    X = V[j][:, c]
    m = X.mean(1, keepdims=True)
    X = m + (X - m) * (1 + w / (np.linalg.norm(X - m, axis=2, keepdims=True) + 1e-9))
    X = np.concatenate([X, X[:, :1]], 1)
    b = _Bag()
    _grid(X, np.zeros((*X.shape[:2], 2)), b)
    bag.put(b.V[0], b.N[0], b.U[0], b.I[0][:, ::-1])


def _sticks(bag, A, M, B, ra, rb, seg=4):
    """many bent thin branches at once: start, middle, end"""
    A, M, B = (np.asarray(q, float).reshape(-1, 3) for q in (A, M, B))
    if not len(A):
        return
    d = B - A
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    ref = np.where(np.abs(d[:, 1:2]) < .8, [[0, 1., 0]], [[1., 0, 0]])
    u = np.cross(ref, d)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(d, u)
    ra, rb = np.broadcast_to(ra, len(A)), np.broadcast_to(rb, len(A))
    V, N, UV = [], [], []
    for q, r, s in ((A, ra, 0), (M, ra * .6 + rb * .4, .5), (B, rb, 1)):
        for k in range(seg):
            a = 2 * np.pi * k / seg
            o = math.cos(a) * u + math.sin(a) * w
            V.append(q + o * r[:, None])
            N.append(o)
            UV.append(np.stack([np.full(len(A), k / seg * .5), np.full(len(A), s * .8)], 1))
    V, N, UV = np.stack(V, 1).reshape(-1, 3), np.stack(N, 1).reshape(-1, 3), np.stack(UV, 1).reshape(-1, 2)
    I = []
    for r in (0, 1):
        for k in range(seg):
            j = (k + 1) % seg
            a, b, c, e = r * seg + k, r * seg + j, (r + 1) * seg + j, (r + 1) * seg + k
            I += [[a, b, c], [a, c, e]]
    I = np.array(I)[None] + np.arange(len(A))[:, None, None] * seg * 3
    bag.put(V, N, UV, I.reshape(-1, 3))


# ---------------------------------------------------------------- leaves
# right half of a leaf: points (half width, height along the leaf), triangles; leaf length 1
_NEAR = ([(0, 0), (.17, .13), (.225, .235), (.09, .33), (.28, .395), (.34, .51), (.125, .60), (.265, .695), (.28, .81), (.16, .95), (0, 1.0)],
         [(0, 1, 2), (0, 2, 3), (3, 4, 5), (3, 5, 6), (0, 3, 6), (6, 7, 8), (6, 8, 9), (6, 9, 10), (0, 6, 10)])
_FAR = ([(0, 0), (.24, .22), (.12, .40), (.35, .68), (0, 1.0)], [(0, 1, 2), (2, 3, 4), (0, 2, 4)])
_WALL = ([(0, 0), (.36, .30), (.27, .74), (0, 1.0)], [(0, 1, 2), (0, 2, 3)])
_MAPLE = ([(0, .06), (.36, .02), (.22, .28), (.52, .56), (.20, .56), (0, 1.0)], [(0, 1, 2), (2, 3, 4), (0, 2, 4), (0, 4, 5)])
_WIDE = ([(0, 0), (.36, .30), (.36, .74), (0, 1.0)], [(0, 1, 2), (0, 2, 3)])
_OVAL = ([(0, 0), (.19, .28), (.19, .66), (0, 1.0)], [(0, 1, 2), (0, 2, 3)])
_IVY = ([(0, .02), (.24, -.10), (.44, .22), (.22, .42), (0, 1.0)], [(0, 1, 2), (0, 2, 3), (0, 3, 4)])
_PETAL = ([(0, 0), (.24, .45), (.17, .88), (0, 1.0)], [(0, 1, 2), (0, 2, 3)])


def _leaf(shape, D, up, L, at, tile=0, fold=.30, droop=.25, mix=.5, nup=_UP):
    """one leaf: grows from `at` along D, its face towards `up`. mix: how much of its own direction (not the crown's) shades it"""
    p, tr = np.array(shape[0], float), np.array(shape[1])
    D = np.asarray(D, float) / np.linalg.norm(D)
    X = np.cross(D, up)
    X /= np.linalg.norm(X) + 1e-12
    Z = np.cross(X, D)
    V, N, U, I = [], [], [], []
    for s in (1, -1):
        x, y = p[:, 0] * s, p[:, 1]
        z = fold * np.abs(x) - droop * y * y
        V.append(np.asarray(at) + (x[:, None] * X + y[:, None] * D + z[:, None] * Z) * L)
        n = Z - X * s * fold * 1.3 + D * droop * .8
        n = mix * n / np.linalg.norm(n) + (1 - mix) * np.asarray(nup, float)
        N.append(np.tile(n / np.linalg.norm(n), (len(p), 1)))
        U.append(np.stack([(tile % 2 + .5 + x * .92) / 2, (tile // 2 + .04 + .92 * np.clip(y, 0, 1)) / 2], 1))
        t = tr + len(p) * (0 if s > 0 else 1)
        I.append(t if s > 0 else t[:, ::-1])
    return Mesh(np.vstack(V), np.vstack(I), np.vstack(N), np.vstack(U))


def _join(ms):
    k = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + o for m, o in zip(ms, k)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


def _rosette(shape, n=5, seed=1, el=(4, 38), droop=.28, fold=.30, mix=.5, start=.10, size=(.8, 1.12)):
    """n leaves round a twig end that points along +y; leaf length about 1"""
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = math.radians(k * 360 / n + r.uniform(-20, 20))
        e = math.radians(r.uniform(*el) if k else el[1] + 18)
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        u = _UP + r.normal(0, .22, 3)
        out.append(_leaf(shape, d, u, r.uniform(*size), d * start + [0, r.uniform(-.08, .08), 0], k % 4, fold, droop, mix))
    return _join(out)


_RAMP = np.array([[.36, .62, .55], [.70, .92, .74], [1.08, 1.12, .88], [1.45, 1.28, .70]])


def _tone(t, r=None, vary=.10):
    """0 = deep inside, blue-green and dark; 1 = outside in the sun, warm and bright"""
    t = np.clip(t, 0, 1)
    c = np.stack([np.interp(t, [0, .32, .68, 1], _RAMP[:, k]) for k in range(3)], 1)
    if r is not None:
        c = c * (1 + r.normal(0, vary, (len(t), 1))) * (1 + r.normal(0, vary * .45, (len(t), 3)))
    return np.clip(c, .12, 1.5)


class _Tree:
    """grows a crown on given limbs"""

    def __init__(s, seed, centre, radii, leaf=.4, low=None):
        s.r = np.random.default_rng(seed)
        s.c, s.rad = np.array(centre, float), np.array(radii, float)
        s.leaf, s.low = leaf, low
        s.wood, s.twig = {}, {}
        s.P, s.D, s.R, s.O = [], [], [], []
        s.tips = []                                                # limb ends: each one gets its own clump
        s.L = []                                                   # leaves: owner, place, up, tone, size

    def bag(s, owner, thin=False):
        return (s.twig if thin else s.wood).setdefault(owner, _Bag())

    def bone(s, p, r, owner, frm=0.0):
        """points where branches may start"""
        t = _frames(p)[0]
        u = np.linspace(0, 1, len(p))
        k = u >= frm
        s.P.append(p[k])
        s.D.append(t[k])
        s.R.append(np.broadcast_to(np.asarray(r, float), len(p))[k])
        s.O += [owner] * int(k.sum())

    def clump(s, c, R, nter=6, ntwig=3, nleaf=55, squash=.74, bare=.45, thick=1.0, seg=7):
        """one leafy clump: a branch from the nearest limb, thin branches opening like a hand, twigs, rosettes"""
        r = s.r
        P, D, Rr = np.vstack(s.P), np.vstack(s.D), np.concatenate(s.R)
        v = c - P
        d = np.linalg.norm(v, axis=1)
        cs = np.sum(v * D, 1) / (d + 1e-9)
        k = int(np.argmin(d * (1 + .8 * np.maximum(0, .45 - cs)) + .45 * np.maximum(0, P[:, 1] - c[1])))
        o, a, dist = s.O[k], P[k], max(d[k], .05)
        r0 = min(Rr[k] * .72, (.030 + .016 * dist + .012 * R) * thick)
        m0 = D[k] * dist * .55 + v[k] * .35
        t = np.linspace(0, 1, max(4, min(10, int(dist / .45) + 3)))[:, None]
        h1, h2, h3, h4 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        p = a * h1 + m0 * h2 + c * h3 + (v[k] * .8 + _UP * .4 * dist) * h4
        w = np.sin(np.pi * t[:, 0]) * dist
        p = p + np.stack([_smooth(r, len(p), 2.6, .085) * w for _ in range(3)], 1)
        rr = np.linspace(r0, r0 * .42, len(p))
        rr[0] *= 1.35
        _pipe(s.bag(o), p, rr, seg)
        if dist > .8:
            s.bone(p, rr, o, .35)
        ph = r.uniform(0, 6.28)
        q = np.arange(nter)
        y = 1 - (q + .5) / nter * 1.45                             # directions from straight up to a little below level
        w = np.sqrt(np.maximum(0, 1 - y * y))
        f = np.stack([np.cos(q * 2.39996 + ph) * w, y, np.sin(q * 2.39996 + ph) * w], 1)
        A = p[np.clip((len(p) * r.uniform(.5, 1, nter)).astype(int), 1, len(p) - 1)]
        B = c + f * R * [.80, .80 * squash, .80]
        M = A * .45 + B * .55 + r.normal(0, .07, (nter, 3)) * R + [0, -.05 * R, 0]
        _sticks(s.bag(o, True), A, M, B, r0 * .40, r0 * .16, 4)
        g = np.repeat(q, ntwig)
        u = r.uniform(.35, 1, len(g))[:, None]
        A2 = np.where(u < .5, A[g] + (M[g] - A[g]) * u * 2, M[g] + (B[g] - M[g]) * (u * 2 - 1))
        e = f[g] + r.normal(0, .55, (len(g), 3))
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        B2 = A2 + e * R * r.uniform(.28, .5, (len(g), 1))
        _sticks(s.bag(o, True), A2, (A2 + B2) / 2 + r.normal(0, .03, A2.shape) * R, B2, r0 * .15, r0 * .07, 3)
        n = int(nleaf * 1.25)
        d3 = r.normal(0, 1, (n, 3))
        d3 /= np.linalg.norm(d3, axis=1, keepdims=True)
        d3 = d3[(d3[:, 1] > -.30) | (r.random(n) < bare)][:nleaf]
        n = len(d3)
        lump = 1 + .16 * np.sin(d3[:, 0] * 4 + ph) * np.cos(d3[:, 2] * 4 + ph * 2) + .10 * np.sin(d3[:, 1] * 6 + ph)
        x = c + d3 * [R, R * squash, R] * (r.uniform(.62, 1.04, n) * lump)[:, None]
        k2 = min(n, len(B2) + nter)                                # the first ones sit exactly on twig ends
        x[:k2] = np.vstack([B2, B])[:k2]
        up = d3 * .75 + _UP * .55 + r.normal(0, .30, (n, 3))
        up[:k2] = np.vstack([e, f])[:k2] * .6 + _UP * .5
        rho = np.linalg.norm((x - s.c) / s.rad, axis=1)
        rel = np.linalg.norm((x - c) / [R, R * squash, R], axis=1)
        tone = .34 + .30 * d3[:, 1] + .95 * (rho - .80) + .22 * (rel - .8) + .10 * (x[:, 1] - s.c[1]) / s.rad[1] + r.normal(0, .09, n)
        s.L.append((o, x, up, tone, s.leaf * r.uniform(.80, 1.18, n)))

    def shell(s, n, R, y0, inner=.62, bumps=.10, cands=2600, keep=None, top=1.0):
        """n clump centres spread evenly in the outer part of the crown; R = (small, big)"""
        r = s.r
        d = r.normal(0, 1, (cands, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        q = r.uniform(inner ** 3, 1, cands) ** (1 / 3)
        q *= 1 + bumps * np.sin(d[:, 0] * 5 + 1) * np.cos(d[:, 2] * 5) + bumps * .6 * np.sin(d[:, 1] * 7 + d[:, 0] * 3)
        x = s.c + d * q[:, None] * (s.rad - R[1] * .75)
        if keep is not None:
            x = x[keep(x)]
        x = x[x[:, 1] > y0]
        E = np.array(s.tips, float).reshape(-1, 3)
        x = np.vstack([E, x]) if len(E) else x
        got = list(range(len(E))) or [int(np.argmax(x[:, 1]))]
        D = np.min(np.linalg.norm(x[:, None] - x[got][None], axis=2), 1)
        while len(got) < min(n, len(x)):
            k = int(np.argmax(D * r.uniform(.86, 1, len(D))))
            got.append(k)
            D = np.minimum(D, np.linalg.norm(x - x[k], axis=1))
        x = x[got]
        P = np.vstack(s.P)
        near = np.array([np.linalg.norm(P - c, axis=1).min() for c in x])
        k = np.argsort(near)                                       # nearest to a limb first, the others can then branch from these
        return x[k], r.uniform(R[0], R[1], len(x))

    def leaves(s, S, mat, split, rose, glow=0.0, shade=1.0):
        """writes the leaves. split: {owner: [(node, share), ...]}; rose: function(points) -> list of (mask, mesh). mat None = a bare tree"""
        r, n = s.r, 0
        if mat is None:
            return 0
        for o in dict.fromkeys(q[0] for q in s.L):
            x, up, t, z = (np.concatenate([q[k] for q in s.L if q[0] == o]) for k in (1, 2, 3, 4))
            if s.low is not None:
                k = x[:, 1] - z * 1.05 > s.low(x)
                x, up, t, z = x[k], up[k], t[k], z[k]
            col = _tone(t + glow, r) * shade
            u = r.random(len(x))
            lo = 0.0
            for node, share in split[o]:
                g = (u >= lo) & (u < lo + share)
                lo += share
                off = np.asarray(s.off.get(o, (0, 0, 0)), float) if hasattr(s, "off") else 0
                for mask, meshes in rose(x):
                    j = r.integers(0, len(meshes), len(x))
                    for q, m in enumerate(meshes):
                        k = g & mask & (j == q)
                        if k.any():
                            S.scatter(m, mat, x[k] - off, scale=z[k], color=col[k], node=node, up=up[k], spin=r.uniform(0, 360, int(k.sum())))
                            n += int(k.sum()) * len(m.i)
        return n


def _roses(shape, n=5, k=3, seed=1, **kw):
    return [_rosette(shape, n, seed + q, **kw) for q in range(k)]


def _tris(bags):
    return sum(sum(len(i) for i in b.I) for b in bags)


def _jag(R, n=16, seed=1, up=.16, rings=3):
    """torn end of thick wood: a disc in the x-z plane with splinters standing along +y"""
    r = np.random.default_rng(seed)
    V, I = [], []
    for k in range(rings + 1):
        m = n
        a = np.linspace(0, 2 * np.pi, m, endpoint=False)
        q = R * (1 - k / (rings + .4))
        h = (r.uniform(.1, 1, m) * up * (1 if k else .25)) * (np.arange(m) % 2 * .8 + .2)
        V.append(np.stack([np.cos(a) * q, h, np.sin(a) * q], 1))
    for k in range(rings):
        for j in range(n):
            a, b, c, d = k * n + j, k * n + (j + 1) % n, (k + 1) * n + (j + 1) % n, (k + 1) * n + j
            I += [[a, c, b], [a, d, c]]
    V.append([[0, up * .5, 0]])
    for j in range(n):
        I.append([rings * n + j, (rings + 1) * n, rings * n + (j + 1) % n])
    return Mesh(np.vstack(V), I).flat()


def _aim(d):
    """degrees for S.add that turn +y into the direction d"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    return (math.degrees(math.acos(np.clip(d[1], -1, 1))), math.degrees(math.atan2(d[0], d[2])), 0)


def _icicles(S, spots, L, node, seed=1):
    """spots: n x 3 hanging points, L: lengths"""
    r = np.random.default_rng(seed)
    p = lathe([(.001, -1.0), (.26, -.62), (.52, -.16), (1.0, .06)], 6)
    m = Mesh(p.v * [1, 1, 1], p.i).outward()
    S.scatter(m, "oak_ice", spots, scale=np.stack([L * .085 + .012, L, L * .085 + .012], 1), rot=np.stack([r.uniform(-4, 4, len(spots)), r.uniform(0, 360, len(spots)), r.uniform(-4, 4, len(spots))], 1), node=node, shadow=False)


# ---------------------------------------------------------------- 1. the old oak
def old_oak(S, at=(0, 0, 0), node="oldoak", seed=4, quality=1.0, h=16.0, season="summer", leaf=None, ice=True):
    """a very old oak: 16 m tall, 22 m wide, a short huge trunk (1.5 m thick, roots like toes), nine bent limbs, moss, a root plate under the ground.
    h = height (the whole tree is scaled); season: summer, autumn (own leaf colour), winter (bare); leaf = own leaf colour "#hex";
    quality: 1 = full, .5 = a third fewer clumps and half the leaves; ice=False leaves the ice and icicles off the low limbs (their parts stay, empty).
    Moving parts: node (pivot at the foot), node_a / _b / _c (leaves in shares of 50, 30 and 20 %), node_limb (one low limb, pivot at its joint: turn it and it
    breaks off), node_limbleaves, node_ice, node_ice2 (ice on the tree and on the limb). Returns {"limb": joint (x, y, z), "leaves": triangles, "wood", "twigs"}"""
    mats(S)
    r = np.random.default_rng(seed)
    S.node(node, at, scale=h / 16.0)
    for k in "abc":
        S.node(node + "_" + k, (0, 0, 0), parent=node)
    low = lambda x: np.where(x[:, 0] < -1.5, 4.25, np.where(np.hypot(x[:, 0], x[:, 2]) > 3, 3.3, 3.0))
    Tr = _Tree(seed, (0, 5.6, 0), (11.2, 10.4, 11.2), .43, low)
    # trunk: low, thick, with roots that run out like toes
    ys = np.r_[np.linspace(-.22, .5, 15), np.linspace(.56, 2.5, 27), np.linspace(2.6, 3.55, 9)]
    path = np.stack([.10 * np.sin(ys * .9), ys, .07 * np.sin(ys * 1.3 + 1)], 1)
    ra = np.radians([18, 74, 128, 171, 226, 283, 333])
    amp = np.array([.95, .75, 1.0, .8, .95, .85, 1.0])

    def rad(j, a):
        y = np.maximum(ys, 0)[:, None]
        body = np.interp(ys, [0, 1.3, 2.4, 2.9, 3.3, 3.55], [.74, .72, .86, .80, .52, .06])[:, None]
        d = np.abs((a[..., None] - ra + np.pi) % (2 * np.pi) - np.pi)
        lobe = np.max(np.exp(-(d / .30) ** 2) * amp, -1)
        return body + np.exp(-y / .40) * (.16 + .74 * lobe) + .07 * lobe * np.exp(-y / 1.5)
    dep = np.interp(ys, [-.2, .3, 2.4, 3.55], [.050, .062, .055, .02])
    V, uv, ang, hh = _ridged(path, rad, 26, dep, r, .10, 9, .22, 1.6)
    main = Tr.bag("main")
    _grid(V, uv, main)
    ink = {"main": _Bag(), "limb": _Bag()}
    _outline(ink["main"], V[:-6], .024)
    # moss: a second skin that comes out of the bark only where moss grows
    nr = int(np.searchsorted(ys, 1.75))
    C = V.shape[1]
    a0 = ang[:nr]
    f = .5 + .28 * np.sin(a0 * 2 + 1.0) + .22 * np.sin(a0 * 5 + ys[:nr, None] * 2.2) + .20 * np.sin(a0 * 11 + ys[:nr, None] * 5) - ys[:nr, None] * .60 - .06 + .18 * hh[:nr]
    f = np.clip(f * 1.6, -.6, 1)
    f[:, -1] = f[:, 0]
    c0 = path[:nr, None]
    out = V[:nr] - c0
    ln = np.linalg.norm(out, axis=2, keepdims=True)
    mv = c0 + out * (1 + (f[..., None] * .034 - .010) / ln)
    b = _Bag()
    _grid(mv, np.stack([ang[:nr] * .9, np.broadcast_to(ys[:nr, None], (nr, C))], 2), b)
    m = b.mesh()
    k = (f.ravel()[m.i] > .05).any(1)
    S.add(Mesh(m.v, m.i[k], m.n, m.uv), "oak_moss", node=node)
    # under the ground: the torn root plate that shows when the tree goes over
    q = lathe([(1.66, -.16), (1.60, -.34), (1.30, -.56), (.8, -.72), (.02, -.78)], 26)
    q.v += np.random.default_rng(3).normal(0, .035, q.v.shape) * [1, 1, 1]
    S.add(Mesh(q.v, q.i[:, ::-1]).outward((0, 0, 0)), "oak_soil", node=node)
    A, M, B, w = [], [], [], []
    for k in range(20):
        a, e = k * 2.4, r.uniform(-75, -12)
        d = np.array([math.cos(a) * math.cos(math.radians(e)), math.sin(math.radians(e)), math.sin(a) * math.cos(math.radians(e))])
        s0 = np.array([math.cos(a) * r.uniform(.5, 1.45), -.45, math.sin(a) * r.uniform(.5, 1.45)])
        L = r.uniform(.4, 1.0)
        A.append(s0)
        M.append(s0 + d * L * .5 + r.normal(0, .06, 3))
        B.append(s0 + d * L + [0, -.1, 0])
        w.append(r.uniform(.04, .10))
    B = np.array(B)
    B[:, 1] = np.minimum(B[:, 1], -.35)
    M = np.array(M)
    M[:, 1] = np.minimum(M[:, 1], -.3)
    _sticks(main, A, M, B, np.array(w), np.array(w) * .25, 6)
    # limbs: azimuth (0 = +x, 90 = +z), distances and heights of the bends, thickness at the joint and at the end
    near = [  # nearly level ones, low
        ("limb", 36, (1.0, 2.5, 4.4, 6.3, 8.0, 9.3), (3.15, 3.75, 3.85, 4.75, 4.95, 6.0), .37, .10),
        ("main", 338, (1.0, 2.6, 4.7, 6.6, 8.3, 9.6), (3.0, 4.1, 4.25, 5.4, 5.6, 6.8), .40, .10),
        ("main", 284, (1.0, 2.4, 4.3, 6.1, 7.8, 9.2), (3.1, 4.2, 4.9, 4.9, 6.1, 6.6), .38, .10),
        ("main", 221, (1.0, 2.5, 4.4, 6.2, 8.1, 9.4), (3.0, 4.5, 4.9, 6.0, 6.0, 7.1), .39, .10),
        ("main", 173, (1.0, 2.7, 4.6, 6.7, 8.4, 9.7), (3.1, 4.6, 5.0, 5.0, 6.3, 6.9), .42, .10),
        ("main", 122, (1.0, 2.4, 4.2, 6.0, 7.6, 8.9), (3.2, 4.4, 5.2, 5.3, 6.5, 7.2), .37, .10)]
    high = [
        ("main", 72, (.55, 1.5, 2.3, 3.7, 4.4, 5.6), (3.5, 5.2, 7.3, 8.8, 10.9, 12.6), .40, .10),
        ("main", 196, (.50, 1.5, 2.0, 3.6, 4.2, 5.4), (3.6, 5.4, 7.7, 9.3, 11.6, 13.3), .42, .10),
        ("main", 312, (.55, 1.2, 2.5, 3.0, 4.6, 5.0), (3.5, 5.5, 7.2, 9.4, 11.0, 13.0), .40, .10)]
    joint, lows = None, []
    for q, (own, az, ds, hs, r0, r1) in enumerate(near + high):
        a = math.radians(az)
        zig = np.array([0, 1, -1, 1, -1, .6]) * (1 if q % 2 else -1) * r.uniform(5, 11)
        P = [(math.cos(a) * .26, 1.55, math.sin(a) * .26), (math.cos(a) * .48, 2.35 if q < 6 else 2.6, math.sin(a) * .48)]
        for d, h, z in zip(ds, hs, zig):
            b = a + math.radians(z)
            P.append((math.cos(b) * d, h, math.sin(b) * d))
        n = 46
        p = _spline(P, n)
        t = np.linspace(0, 1, n)
        rr = np.interp(t, [0, .10, .20, .34, .6, 1], [r0 * .90, r0 * 1.12, r0, r0 * .82, r0 * .55, r1])
        rr = rr * (1 + _smooth(r, n, 3.5, .09))
        V, uv, _, _ = _ridged(p, rr, 11, np.interp(t, [0, .3, 1], [.040, .034, .012]), r, .22, 7, .20, .9)
        if own == "limb":
            j = int(np.argmin(np.abs(np.hypot(p[:, 0], p[:, 2]) - 1.75)))      # the breaking point, clear of the trunk
            joint = p[j].copy()
            Tr.off = {"limb": joint}
            S.node(node + "_limb", tuple(round(float(q), 4) for q in joint), parent=node)
            S.node(node + "_limbleaves", (0, 0, 0), parent=node + "_limb")          # so that winter can take these leaves too
            _grid(V[:j + 1], uv[:j + 1], main)
            b = Tr.bag("limb")
            _grid(V[j:], uv[j:], b)
            _outline(ink["main"], V[4:j + 1], .022)
            _outline(ink["limb"], V[j:], .022)
            t0 = _frames(p)[0][j]
            S.add(_jag(rr[j] * .97, 18, 5, .22), "oak_wood", joint, _aim(t0), node=node)
            S.add(_jag(rr[j] * .97, 18, 6, .15), "oak_wood", (0, 0, 0), _aim(-t0), node=node + "_limb")
        else:
            _grid(V, uv, main)
            _outline(ink["main"], V[4:], .022)
        Tr.bone(p, rr, own, .30)
        Tr.tips.append(p[-1] + (p[-1] - p[-4]) * .4 + [0, .35, 0])
        if q < 6:
            lows.append((own, p, rr))
        # a few short dead or thin shoots straight from the limb
        for u in r.uniform(.3, .95, 5):
            k = int(u * (n - 1))
            d = r.normal(0, 1, 3) * [1, .4, 1] + [0, .6, 0]
            d /= np.linalg.norm(d)
            L = r.uniform(.5, 1.1)
            _sticks(Tr.bag(own), p[k], p[k] + d * L * .5 + r.normal(0, .06, 3), p[k] + d * L + [0, .1, 0], rr[k] * .22, rr[k] * .06, 5)
    # crown
    x, R = Tr.shell(int(84 * quality ** .5), (1.25, 1.75), 5.0, .60, .10, keep=lambda x: x[:, 1] - 1.0 > low(x) - .2)
    for c, q in zip(x, R):
        Tr.clump(c, q, 7, 3, int(45 * quality), .72, .40)
    near_, far_ = _roses(_NEAR, 5, 3, 21), _roses(_FAR, 5, 3, 31)
    rose = lambda p: [(p[:, 1] < 7.6, near_), (p[:, 1] >= 7.6, far_)]
    nl = Tr.leaves(S, leaf_mat(S, "leaf_old", leaf, season), {"main": [(node + "_a", .5), (node + "_b", .3), (node + "_c", .2001)], "limb": [(node + "_limbleaves", 1.01)]}, rose)
    # ice on the low limbs
    S.node(node + "_ice", (0, 0, 0), parent=node)
    S.node(node + "_ice2", (0, 0, 0), parent=node + "_limb")
    for q, (own, p, rr) in enumerate(lows):
        if q not in (0, 1, 4, 5) or not ice:
            continue
        nd, off = (node + "_ice2", joint) if own == "limb" else (node + "_ice", np.zeros(3))
        k0 = 14 if own == "limb" else 13
        if own == "limb":
            k0 = int(np.argmin(np.linalg.norm(p - joint, axis=1))) + 1
        b = _Bag()
        soft = np.clip(np.minimum(np.arange(len(p) - k0) / 3.0, (len(p) - 1 - k0 - np.arange(len(p) - k0)) / 2.0), 0, 1) ** .5
        _pipe(b, p[k0:] - off, rr[k0:] * (.93 + .10 * soft) + .022 * soft, 12, 4, knob=.035, rng=r)
        S.add(b.mesh(), "oak_ice", node=nd, shadow=False)
        b = _Bag()                                                 # a white crust along the top
        _pipe(b, p[k0:] - off + np.c_[np.zeros(len(p) - k0), rr[k0:] * .80, np.zeros(len(p) - k0)], (rr[k0:] * .34 + .012) * (.05 + .95 * soft) * r.uniform(.6, 1.15, len(p) - k0), 8, 4, knob=.12, rng=r)
        S.add(b.mesh(), "oak_icewhite", node=nd)
        m = 110
        u = np.sort(r.uniform(k0, len(p) - 1.01, m))
        i = u.astype(int)
        h = p[i] + (p[i + 1] - p[i]) * (u - i)[:, None]
        h = h + np.stack([r.normal(0, .3, m) * rr[i], -rr[i] * .98, r.normal(0, .3, m) * rr[i]], 1)
        _icicles(S, h - off, r.uniform(.10, .42, m) * (1 + 1.3 * (r.random(m) < .22)), nd, 60 + q)
    for own, b in Tr.wood.items():
        m = b.mesh()
        off = joint if own == "limb" else np.zeros(3)
        S.add(Mesh(m.v - off, m.i, m.n, m.uv), "bark_old", node=node + ("_limb" if own == "limb" else ""))
        m = ink[own].mesh()
        S.add(Mesh(m.v - off, m.i, m.n, m.uv), "ink", node=node + ("_limb" if own == "limb" else ""), shadow=False)
    for own, b in Tr.twig.items():
        m = b.mesh()
        off = joint if own == "limb" else np.zeros(3)
        S.add(Mesh(m.v - off, m.i, m.n, m.uv), "bark_twig", node=node + ("_limb" if own == "limb" else ""))
    return dict(limb=[round(float(q), 2) for q in joint], leaves=nl, wood=_tris(Tr.wood.values()), twigs=_tris(Tr.twig.values()))


# ---------------------------------------------------------------- 2. and 3. the grown oak, and the same tree young
def _straight(S, node, at, h, leafmat, holder, nlimb, nclump, R, nleaf, leaf, near_y, thin=1.0, K=16, rows=(46, 44), nter=6, ntwig=3, seed=12, bark="bark_new", squash=.74, low=None, inner=.60, leafn=5):
    """one straight stem with a leader; limbs level below, rising above; everything drawn at 20 m and scaled to h"""
    k = h / 20.0
    r = np.random.default_rng(seed)
    Tr = _Tree(seed, (0, 11.2, 0), (8.6, 8.9, 8.6), leaf / k, low)
    # crown outline: a broad egg, widest low down
    wide = lambda y: 8.5 * np.sqrt(np.clip(1 - ((y - 9.2) / np.where(y > 9.2, 11.2, 7.4)) ** 2, 0, 1))
    ys = np.r_[np.linspace(-.25, .6, 11), np.linspace(.7, 5.0, rows[0] - 11), np.linspace(5.3, 18.6, rows[1])]
    p = np.stack([.10 * np.sin(ys * .33) + .16 * np.sin(ys * .8) * np.clip((ys - 5) / 8, 0, 1), ys, .10 * np.sin(ys * .27 + 2) + .16 * np.cos(ys * .7) * np.clip((ys - 5) / 8, 0, 1)], 1)
    body = np.interp(ys, [0, 1.3, 4.5, 9, 14, 18.6], [.47, .44, .39, .27, .13, .03]) * thin
    ra = np.radians([10, 70, 135, 200, 262, 318])

    def rad(j, a):
        d = np.abs((a[..., None] - ra + np.pi) % (2 * np.pi) - np.pi)
        lobe = np.max(np.exp(-(d / .34) ** 2), -1)
        return body[:, None] + np.exp(-np.maximum(ys, 0)[:, None] / .42) * (.16 + .42 * lobe) * thin
    dep = np.interp(ys, [0, 1, 5, 12, 18.6], [.036, .034, .028, .012, .003])
    V, uv, _, _ = _ridged(p, rad, K, dep, r, .035, 9, .20, 1.3)
    b = Tr.bag("main")
    _grid(V, uv, b)
    Tr.bone(p, body, "main", .62)
    for q in range(nlimb):
        u = q / max(1, nlimb - 1)
        y = 4.55 + 11.6 * u ** 1.05
        a = q * 2.39996 + .5
        el = math.radians(np.interp(u, [0, .3, .65, 1], [3, 14, 34, 58]) + r.uniform(-4, 4))
        s0 = np.array([np.interp(y, ys, p[:, 0]), y, np.interp(y, ys, p[:, 2])])
        L = .9
        while L < 9 and wide(y + L * math.sin(el) + 1.3) * .86 > L * math.cos(el):
            L += .25
        d = np.array([math.cos(a) * math.cos(el), math.sin(el), math.sin(a) * math.cos(el)])
        sd = np.array([-math.sin(a), 0, math.cos(a)])
        z = r.uniform(-1, 1)
        P = [s0, s0 + d * L * .10 + [0, .10, 0], s0 + d * L * .35 + sd * L * .05 * z + [0, .02 * L, 0], s0 + d * L * .65 - sd * L * .05 * z + [0, -.01 * L, 0], s0 + d * L + sd * L * .04 * z + [0, .07 * L, 0]]
        n = 13 if thin == 1 else 9
        pp = _spline(P, n)
        r0 = np.interp(y, ys, body) * np.interp(u, [0, .5, 1], [.44, .50, .55])
        rr = np.interp(np.linspace(0, 1, n), [0, .10, .5, 1], [r0 * 1.5, r0, r0 * .66, r0 * .28])
        _pipe(b, pp, rr, 10 if thin == 1 else 7, knob=.05, rng=r)
        Tr.bone(pp, rr, "main", .30)
        Tr.tips.append(pp[-1] + (pp[-1] - pp[-2]) * .3)
        # short dead stub where an old limb was
        if q < 3 and thin == 1:
            yy, aa = y - r.uniform(.9, 1.5), a + 2.2
            d2 = np.array([math.cos(aa), .45, math.sin(aa)])
            _pipe(b, np.array([d2 * [.3, 0, .3] + [0, yy, 0], d2 * [.5, 0, .5] + [0, yy + .06, 0], d2 * [.72, 0, .72] + [0, yy + .16, 0]]), [.12, .085, .06], 8)
    keep = lambda x: (np.hypot(x[:, 0], x[:, 2]) < wide(x[:, 1]) * .97) & (np.hypot(x[:, 0], x[:, 2]) > wide(x[:, 1]) * inner)
    x, Rr = Tr.shell(nclump, R, 5.7, .45, .07, 3600, keep)
    tip = np.array([p[-1] + [0, .2, 0]])
    for c, q in zip(np.vstack([x, tip]), np.r_[Rr, R[0]]):
        Tr.clump(c, q, nter, ntwig, nleaf, squash, .42, 1.0 if thin == 1 else .9, 7 if thin == 1 else 5)
    if k != 1:                                                     # everything was built 20 m tall
        for bb in (*Tr.wood.values(), *Tr.twig.values()):
            bb.V = [v * k for v in bb.V]
        Tr.L = [(o, q * k, u, t, z * k) for o, q, u, t, z in Tr.L]
    nr, fr = _roses(_NEAR, leafn, 3, 41), _roses(_FAR, leafn, 3, 51)
    nl = Tr.leaves(S, leafmat, {"main": [(holder, 1.01)]}, lambda q: [(q[:, 1] < near_y, nr), (q[:, 1] >= near_y, fr)], .05 if thin == 1 else .17)
    S.add(b.mesh(), bark, node=node, ink=.018 if thin == 1 else .032 * k, keep_ink=True)
    S.add(Tr.twig["main"].mesh(), "bark_twig", node=node)
    return dict(leaves=nl, wood=_tris(Tr.wood.values()), twigs=_tris(Tr.twig.values()))


def new_oak(S, at=(0, 0, 0), node="newoak", h=20.0, seed=12, quality=1.0, season="summer", leaf=None):
    """a grown oak in its best years: one straight trunk (.95 m thick at h=20), a clear leader, a broad egg crown .85 h wide; the lowest leaves hang at .19 h.
    season: summer, autumn, winter (bare); leaf = own leaf colour; quality as for old_oak. Moving parts: node (pivot at the foot), node_leaves.
    Returns {"leaves": triangles, "wood", "twigs"}"""
    mats(S)
    S.node(node, at)
    S.node(node + "_leaves", (0, 0, 0), parent=node)
    k = h / 20
    low = lambda x: np.where(x[:, 0] < -1.5 * k, 4.3 * k, 3.7 * k)
    return _straight(S, node, at, h, leaf_mat(S, "leaf_new", leaf, season), node + "_leaves", 24, int(80 * quality ** .5), (1.15, 1.6), int(47 * quality), .39 * k, 9.0 * k, low=low, seed=seed)


def young_oak(S, at=(0, 0, 0), node="youngoak", h=5.0, seed=12, season="summer", leaf=None):
    """the same kind of tree when young: thin stem (.17 m at h=5), open crown .85 h wide, leaves of normal size. Settings and moving parts as for new_oak"""
    mats(S)
    S.node(node, at)
    S.node(node + "_leaves", (0, 0, 0), parent=node)
    return _straight(S, node, at, h, leaf_mat(S, "leaf_young", leaf, season), node + "_leaves", 15, 30, (1.25, 1.8), 15, .185, 99, thin=.74, K=7, rows=(22, 15), nter=5, ntwig=3, squash=.80, inner=.45, seed=seed)


# ---------------------------------------------------------------- 4. the sapling
_LOBES = [(0, 0), (.022, .05), (.07, .115), (.165, .15), (.225, .205), (.185, .265), (.085, .30), (.15, .345), (.275, .375), (.345, .45), (.295, .525), (.13, .555),
          (.20, .60), (.305, .645), (.335, .725), (.265, .79), (.12, .795), (.165, .85), (.175, .925), (.10, .985), (0, 1.0)]


def _bigleaf(sub=2, cup=.16, droop=.30, wave=.03, seed=0, tile=0):
    """an oak leaf to look at closely: seven round lobes, cupped, a raised midrib. Lies in x-y, faces +z, stalk at the origin; returns (leaf, rib)"""
    r = np.random.default_rng(seed)
    q = _spline(np.c_[np.array(_LOBES), np.zeros(len(_LOBES))], (len(_LOBES) - 1) * sub + 1)[:, :2]
    q[:, 0] = np.maximum(q[:, 0], 0)
    q[-1] = (0, 1.0)
    mid = np.clip(np.maximum.accumulate(np.clip(q[:, 1] - .42 * q[:, 0], 0, 1)), 0, 1)
    mid[-1] = 1
    f = lambda x, y: cup * np.abs(x) ** 1.2 * 1.6 - droop * y * y + wave * np.sin(y * 17 + x * 6) * np.abs(x) * 3
    ms = []
    for s in (1, -1):
        G = []
        for u in (0, .5, 1):
            x, y = q[:, 0] * u, mid + (q[:, 1] - mid) * u
            G.append(np.stack([x * s, y, f(x * s, y)], 1))
        V = np.array(G)
        n = np.cross(np.gradient(V, axis=0), np.gradient(V, axis=1)) * s
        n = n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9) + [0, .10, .5]
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        R, C = V.shape[:2]
        k = np.arange(R * C).reshape(R, C)
        a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
        I = np.vstack([np.stack([a, d, c], 1), np.stack([a, c, b], 1)])
        I = I if s > 0 else I[:, ::-1]
        uv = np.stack([(tile % 2 + .5 + V[..., 0] * 1.15) / 2, (tile // 2 + .04 + .92 * V[..., 1]) / 2], 2)
        ms.append(Mesh(V.reshape(-1, 3), I, n.reshape(-1, 3), uv.reshape(-1, 2)))
    y = np.linspace(-.13, .93, 6)
    rib = tube(np.stack([np.zeros(6), y, f(np.zeros(6), np.maximum(y, 0)) + .006 + .05 * np.minimum(y, 0)], 1), np.linspace(.016, .005, 6), 4)
    return _join(ms), Mesh(rib.v, rib.i, rib.n, rib.uv)


def sapling(S, at=(0, 0, 0), node="sapling", h=1.5, seed=3, ball=True, season="summer", leaf=None):
    """a sapling to look at closely: a crooked stem, two side twigs, 22 big lobed leaves, each one modelled; h = height (1.5: stem 4 cm thick, .9 m wide).
    Moving parts: node (pivot at the ground line: carry it, plant it, let it grow with scale), node_ball = its root ball in sackcloth with ropes, .4 m across,
    BELOW the ground line (hide it once the tree is planted, or build with ball=False). season: summer, autumn, winter (bare); leaf = own leaf colour.
    Returns {"leaves": number of leaves}"""
    mats(S)
    S.node(node, at)
    r = np.random.default_rng(seed)
    k = h / 1.5
    stem = _spline(np.array([(0, -.06, 0), (.012, .10, .01), (.065, .38, .02), (-.03, .68, -.015), (.045, .98, .02), (.0, 1.27, 0), (.03, 1.42, .01)]) * k, 19)
    w = np.linspace(.021, .0065, 19) * k
    w[:3] *= 1.35
    b = _Bag()
    _pipe(b, stem, w, 9, 2, knob=.06, rng=r)
    tw = []
    for y, az, L, el in ((.60, 172, .47, 42), (.86, 12, .40, 46)):             # exactly two side twigs, one to each side
        i = int(np.argmin(np.abs(stem[:, 1] - y * k)))
        a, e = math.radians(az), math.radians(el)
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        p = _spline([stem[i], stem[i] + d * L * .3 * k + [0, -.012 * k, 0], stem[i] + d * L * .65 * k + [0, .02 * k, 0], stem[i] + d * L * k + [0, .07 * k, 0]], 10)
        _pipe(b, p, np.linspace(.0105, .005, 10) * k, 7, 2)
        tw.append(p)
    S.add(b.mesh(), "sap_stem", node=node, ink=.005 * k, keep_ink=True)
    # leaves: (branch, place along it, azimuth, rise)
    put = []
    for p, us in ((tw[0], (.34, .55, .74, .9, 1, 1)), (tw[1], (.36, .60, .82, 1, 1, 1))):
        dr = math.degrees(math.atan2(p[-1][2] - p[0][2], p[-1][0] - p[0][0]))
        for j, u in enumerate(us):
            put.append((p, u, dr + (0 if j == len(us) - 1 else (62 if j % 2 else -62) * (1.25 - .5 * u)), (48 if j == len(us) - 1 else 12) + r.uniform(-8, 10), r.uniform(.86, 1.08)))
    for j, u in enumerate((.50, .70, .79, .86, .93, .97, 1, 1, 1, 1)):
        put.append((stem, u, j * 137.5 + 60, (8, 10, 14, 14, 20, 26, 34, 42, 40, 78)[j], r.uniform(.9, 1.1)))
    big = [_bigleaf(2, .14 + .05 * q, .12 + .08 * q, .03, q, q) for q in range(4)]
    LV, RV, col = [[] for _ in big], [], [[] for _ in big]
    for j, (p, u, az, el, z) in enumerate(put):
        o = np.array([np.interp(u * (len(p) - 1), np.arange(len(p)), p[:, q]) for q in range(3)])
        a, e = math.radians(az), math.radians(el)
        D = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        up = _UP * .62 + np.array([0, 0, 1.0]) + r.normal(0, .16, 3)            # leaves turn their faces up and a little to the front
        X = np.cross(D, up)
        X /= np.linalg.norm(X)
        R3 = np.stack([X, D, np.cross(X, D)], 1)
        s = .262 * z * k * (1.12 if el > 60 else 1)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R3 * s, o + D * .13 * s
        q = j % 4
        LV[q].append(M)
        f = np.clip(.55 + .5 * (o[1] / k - .5) + r.normal(0, .12), 0, 1)
        col[q].append(np.array([.74, .86, .82]) * (1 - f) + np.array([1.16, 1.10, .80]) * f)
        m = big[q][1]
        RV.append(Mesh(m.v @ M[:3, :3].T + M[:3, 3], m.i, m.n @ R3.T, m.uv * s))
    lm = leaf_mat(S, "leaf_sap", leaf, season)
    for q, (m, _) in enumerate(big):
        n = len(LV[q])
        if lm is None:
            break
        S.scatter(m, lm, np.zeros((n, 3)), color=np.array(col[q]), node=node)
        S.inst[-1]["m"] = np.array(LV[q]).transpose(0, 2, 1).astype("<f4")       # exact placing
    if lm is not None:
        S.add(_join(RV), "sap_rib", node=node, shadow=False)
    if ball:
        n = S.node(node + "_ball", (0, 0, 0), parent=node)
        R = .20 * k
        q = sphere(1, 24, 12)
        v = q.v.copy()
        th = np.arctan2(v[:, 2], v[:, 0])
        v[:, 1] *= .92
        fold = .045 * np.sin(th * 9 + v[:, 1] * 3) * np.clip(v[:, 1] + .35, 0, 1) + .03 * np.sin(v[:, 0] * 5 + 1) * np.cos(v[:, 2] * 6)
        v *= (1 + fold)[:, None]
        m = Mesh(v * R, q.i, uv=np.c_[th * R, v[:, 1] * R])
        S.add(m, "oak_sack", (0, -R * 1.10, 0), node=n, ink=.006 * k, keep_ink=True)
        # the gathered cloth stands up round the stem
        V = []
        a = np.linspace(0, 2 * np.pi, 37)
        for y, rr, f in ((-.20, .52, .05), (-.06, .22, .10), (.0, .16, .10), (.10, .24, .22), (.24, .40, .34), (.26, .37, .34), (.10, .19, .2)):
            ww = rr * (1 + f * np.sin(a * 9))
            V.append(np.stack([np.cos(a) * ww, y + .05 * f / .3 * np.sin(a * 9 + 1) * (y > .1), np.sin(a) * ww], 1) * R)
        b = _Bag()
        V = np.array(V)
        _grid(V, np.stack([np.broadcast_to(a * R * .6, V.shape[:2]), V[..., 1]], 2), b)
        m = b.mesh()
        S.add(Mesh(m.v, m.i[:, ::-1], -m.n, m.uv).outward((0, -.3, 0)), "oak_sack", (0, -R * .12, 0), node=n, ink=.008)
        rope = []
        for y, rr in ((-.02, .185), (.03, .18)):
            rope.append(np.stack([np.cos(a) * rr * R, np.full(37, (y - .10) * R), np.sin(a) * rr * R], 1))
        for z in (.15, 1.2, 2.25):                                 # three loops under the ball
            t = np.linspace(0, 2 * np.pi, 29)
            d = np.array([math.cos(z), 0, math.sin(z)])
            rope.append(d * (np.sin(t) * R * 1.03)[:, None] + _UP * ((-1.10 + np.cos(t) * .945) * R)[:, None])
        for p in rope:
            S.add(tube(p, .0085 * k, 4, False), "oak_rope", node=n, ink=.004)
        S.add(tube(np.array([(.17, -.06, .06), (.30, -.10, .10), (.36, -.25, .13), (.33, -.38, .14)]) * R, .008 * k, 5), "oak_rope", node=n)
    return dict(leaves=len(put))


# ---------------------------------------------------------------- 5. acorns
def _acorn(s, fine=True):
    """nut, cap, dark under-cap, stalk; centre at the origin, cap up, about .03 m long at s=1"""
    u = .0275 * s
    prof = [(.004, -.60), (.018, -.575), (.030, -.545), (.10, -.505), (.19, -.42), (.265, -.28), (.305, -.12), (.312, .02), (.29, .14), (.2, .2)]
    seg = 28 if fine else 9
    prof = prof if fine else prof[1::2]
    n = lathe(prof, seg)
    p = np.array(prof)
    a = np.linspace(0, 1, seg + 1)
    n.uv = np.stack([np.tile(a, len(p)), np.repeat((p[:, 1] + .6) / .8, seg + 1)], 1)
    nut = Mesh(n.v * u, n.i, n.n, n.uv)
    cp = [(.30, .005), (.345, .015), (.372, .055), (.365, .13), (.325, .215), (.25, .29), (.15, .335), (.04, .35)]
    c = lathe(cp if fine else cp[::2] + cp[-1:], seg)
    cap = Mesh(c.v * u, c.i, c.n, c.uv * u)
    st = tube(np.array([(0, .32, 0), (.015, .42, .01), (.06, .52, .02), (.075, .57, .02)]) * u, np.array([.052, .036, .036, .052]) * u, 7 if fine else 4)
    sc = None
    if fine:                                                       # scales in rows like roof tiles, each a small raised diamond
        q = np.array(cp[1:])
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        V, I, row, x = [], [], 0, .03
        while x < L[-1] - .02:
            z = .085 * (1 - .35 * x / L[-1])
            f = lambda t: (np.interp(t, L, q[:, 0]), np.interp(t, L, q[:, 1]))
            R0, _ = f(x)
            m = max(5, int(2 * np.pi * R0 / (z * 1.02)))
            for j in range(m):
                b = 2 * np.pi * (j + .5 * (row % 2)) / m
                hw = np.pi / m * 1.02

                def pt(t, da, out):
                    R1, y1 = f(np.clip(t, 0, L[-1]))
                    R2, y2 = f(np.clip(t + .01, 0, L[-1] + .01))
                    tx, ty = R2 - R1, y2 - y1
                    k = math.hypot(tx, ty) + 1e-9
                    nx, ny = ty / k, -tx / k
                    rr = R1 + nx * out
                    return [math.cos(b + da) * rr, y1 + ny * out, math.sin(b + da) * rr]
                o = len(V)
                V += [pt(x - z * .60, 0, .024), pt(x - z * .05, -hw, .008), pt(x + z * .72, 0, .004), pt(x - z * .05, hw, .008), pt(x - z * .10, 0, .030)]
                I += [[o, o + 1, o + 4], [o + 1, o + 2, o + 4], [o + 2, o + 3, o + 4], [o + 3, o, o + 4], [o, o + 3, o + 1]]
            x += z * .60
            row += 1
        sc = Mesh(np.array(V) * u, I)
        cn = (sc.v[sc.i].mean(1))
        nn = np.cross(sc.v[sc.i[:, 1]] - sc.v[sc.i[:, 0]], sc.v[sc.i[:, 2]] - sc.v[sc.i[:, 0]])
        bad = np.sum(nn * cn, 1) < 0
        sc.i[bad] = sc.i[bad][:, ::-1]
        sc = Mesh(sc.v, sc.i).flat()
    return nut, cap, sc, st


def acorn(S, at=(0, 0, 0), node=None, s=1.0, rot=(0, 0, 0)):
    """a finished acorn, cap up, centre at `at`. With node=name it becomes a moving part of that name (at, rot are then the part's own)"""
    mats(S)
    nut, cap, sc, st = _acorn(s)
    if node:
        S.node(node, at, rot)
        at, rot = (0, 0, 0), (0, 0, 0)
    S.add(nut, "acorn_nut", at, rot, node=node, ink=.0004 * s, keep_ink=True)
    S.add(cap, "acorn_capd", at, rot, node=node, ink=.0009 * s, keep_ink=True)
    S.add(sc, "acorn_cap", at, rot, node=node)
    S.add(st, "acorn_cap", at, rot, node=node)


def acorn_scatter(S, places, s=1.6, seed=1, node=None):
    """acorns lying on the ground: places = (x, z) or (x, y, z) or (x, y, z, size). About 230 triangles each"""
    mats(S)
    r = np.random.default_rng(seed)
    P = [((q[0], 0, q[1], s) if len(q) == 2 else (*q, s) if len(q) == 3 else tuple(q)) for q in places]
    if not P:
        return
    P = np.array(P, float)
    n = len(P)
    z = P[:, 3] * r.uniform(.85, 1.15, n)
    rot = np.stack([r.uniform(66, 112, n), r.uniform(0, 360, n), r.uniform(-15, 15, n)], 1)
    at = P[:, :3] + np.stack([np.zeros(n), z * .0275 * .30, np.zeros(n)], 1)
    nut, cap, _, st = _acorn(1.0, False)
    bare = r.random(n) < .25                                       # some have lost their cap
    c = np.stack([r.uniform(.8, 1.15, n)] * 3, 1) * r.uniform(.92, 1.06, (n, 3))
    S.scatter(nut, "acorn_nut", at, rot, z, c, node)
    if (~bare).any():
        S.scatter(_join([cap, st]), "acorn_cap", at[~bare], rot[~bare], z[~bare], c[~bare], node)


# ---------------------------------------------------------------- 6. garden and street trees
def _round(S, at, h, seed, leafmat, shape, crown, trunk, nlimb, nclump, R, nleaf, leaf, bark="bark_bg", node=None, leafn=5, squash=.78, fork=.34, el=(20, 62), mix=.5, shade=1.0, leafnode=None):
    """a middle-sized tree: visible trunk, limbs, clumps. crown = (centre height, half width, half height) as shares of h"""
    r = np.random.default_rng(seed)
    cy, cw, ch = crown[0] * h, crown[1] * h, crown[2] * h
    Tr = _Tree(seed, (0, cy, 0), (cw, ch, cw), leaf, lambda x: np.full(len(x), h * (fork - .05)))
    b = Tr.bag("main")
    ph = r.uniform(0, 6)
    ys = np.r_[-.03 * h, 0, .02 * h, .06 * h, np.linspace(.12 * h, cy + ch * .45, 8)]
    p = np.stack([.018 * h * np.sin(ys / h * 5 + ph), ys, .018 * h * np.sin(ys / h * 4 + ph * 2)], 1)
    w = trunk * h * np.interp(ys / h, [-.03, 0, .02, .06, .12, .4, 1], [2.3, 2.0, 1.55, 1.2, 1.0, .72, .10])
    seg = 12
    t, U, W = _frames(p)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    k = 1 + .16 * np.cos(a * 3 + ph)[None] * np.exp(-np.maximum(ys, 0) / (.05 * h))[:, None] + .05 * np.sin(a * 5 + 1)[None]
    V = p[:, None] + (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None]) * (w[:, None] * k)[..., None]
    m = max(4, int(2 * np.pi * trunk * h / .10))
    _grid(V, np.stack([np.broadcast_to(np.linspace(0, m / 4, seg + 1), (len(p), seg + 1)), np.broadcast_to((ys / .7)[:, None], (len(p), seg + 1))], 2), b)
    Tr.bone(p, w, "main", .75)
    for q in range(nlimb):
        u = q / max(1, nlimb - 1)
        y = h * (fork + (crown[0] + crown[2] * .30 - fork) * u)
        a, e = q * 2.39996 + ph, math.radians(np.interp(u, [0, 1], el) + r.uniform(-6, 6))
        L = .1 * h
        while L < h and ((L * math.cos(e)) / cw) ** 2 + ((y + L * math.sin(e) * 1.1 - cy) / ch) ** 2 < .56:
            L += .02 * h
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        s0 = np.array([np.interp(y, ys, p[:, 0]), y, np.interp(y, ys, p[:, 2])])
        sd = np.array([-math.sin(a), 0, math.cos(a)]) * r.uniform(-.08, .08) * L
        pp = _spline([s0, s0 + d * L * .4 + sd, s0 + d * L * .7 - sd * .5 + [0, .03 * L, 0], s0 + d * L + [0, .10 * L, 0]], 7)
        r0 = np.interp(y, ys, w) * .52
        rr = np.interp(np.linspace(0, 1, 7), [0, .15, 1], [r0 * 1.4, r0, r0 * .3])
        _pipe(b, pp, rr, 7)
        Tr.bone(pp, rr, "main", .3)
        Tr.tips.append(pp[-1])
    x, Rr = Tr.shell(nclump, (R[0] * h, R[1] * h), cy - ch * .80, .45, .10, 900)
    for c, q in zip(x, Rr):
        Tr.clump(c, q, 4, 2, nleaf, squash, .5, .9, 5)
    ros = _roses(shape, leafn, 2, seed % 7 + 61, mix=mix)
    at = np.asarray(at, float)
    S_ = _Shift(S, at)
    Tr.leaves(S_, leafmat, {"main": [(leafnode or node, 1.01)]}, lambda q: [(np.ones(len(q), bool), ros)], shade=shade)
    S.add(b.mesh(), bark, at, node=node, ink=.02)
    S.add(Tr.twig["main"].mesh(), "bark_twig", at, node=node)
    return Tr, x, Rr


class _Shift:
    """a scene that puts scattered things somewhere else"""

    def __init__(s, S, at):
        s.S, s.at = S, at

    def scatter(s, mesh, mat, p, **k):
        s.S.scatter(mesh, mat, p + s.at, **k)


def _flower(n=9, seed=1, cup=40):
    """open flower with thick petals, about 1 across, facing +y"""
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        ring = k % 2
        a, e = math.radians(k * 360 / n + r.uniform(-8, 8)), math.radians(cup * (.4 + ring) + r.uniform(-6, 6))
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        out.append(_leaf(_PETAL, d, _UP, .56, d * .04, k % 4, .5, -.25, .6))
    return _join(out)


def street_tree(S, at=(0, 0, 0), h=9.0, seed=1, kind="oak", node=None, leafnode=None, season="summer", leaf=None):
    """garden or street tree with a trunk, limbs and leafy clumps, h tall. kind: oak (round crown .84 h wide), maple (upright, .66 h wide, lobed leaves),
    myrtle (several smooth stems like a vase, .7 h wide, pink blossom on top; good at h 4 to 6), magnolia (dark glossy leaves down to the ground, .6 h wide,
    big white flowers). season: summer, autumn (own leaf colour, no blossom), winter (bare; the magnolia is evergreen and only loses its flowers);
    leaf = own leaf colour "#hex". node: a moving part the tree rides on (it must exist and stand where the tree stands; `at` is then measured from it), else fixed.
    leafnode: another existing part for leaves and blossom only, so that a shot can hide them (many trees may share one)"""
    leafnode = leafnode or node
    mats(S)
    r = np.random.default_rng(seed + 900)
    bloom = season in ("summer", "spring")
    if kind == "oak":
        _round(S, at, h, seed, leaf_mat(S, "leaf_bg", leaf, season), _FAR, (.62, .42, .36), .026, 8, 17, (.125, .165), 33, .40 * (h / 9) ** .5, node=node, leafnode=leafnode)
    elif kind == "maple":
        _round(S, at, h, seed, leaf_mat(S, "leaf_bg2", leaf, season), _MAPLE, (.60, .33, .39), .022, 9, 16, (.115, .15), 26, .37 * (h / 9) ** .5, node=node, leafnode=leafnode, fork=.26, el=(34, 70), squash=.9)
    elif kind == "magnolia":
        Tr, x, R = _round(S, at, h, seed, leaf_mat(S, "leaf_mag", leaf), _OVAL, (.55, .29, .44), .022, 11, 20, (.105, .135), 32, .43 * (h / 9) ** .5, node=node, leafnode=leafnode, fork=.16, el=(14, 60), squash=.95, leafn=6, mix=.62)
        if not bloom:
            return
        c, rad = Tr.c, Tr.rad
        k = r.permutation(np.flatnonzero(x[:, 1] > .36 * h))[:13]
        d = (x[k] - c) / rad
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        p = x[k] + d * (R[k] * .90)[:, None] + [0, .05, 0]
        S.scatter(_flower(9, 3), "bloom_white", p + np.asarray(at, float), up=d + [0, .5, 0], spin=r.uniform(0, 360, len(k)), scale=r.uniform(.42, .58, len(k)) * (h / 9) ** .5, color=np.tile([1.05, 1.03, 1.0], (len(k), 1)), node=leafnode)
        S.scatter(sphere(.09, 5, 3, 1.5), "bloom_yellow", p + d * .06 + np.asarray(at, float), scale=(h / 9) ** .5, node=leafnode)
    elif kind == "myrtle":
        _myrtle(S, at, h, seed, node, leafnode, leaf_mat(S, "leaf_bg2", leaf, season), bloom)
    else:
        raise ValueError("kind must be oak, maple, myrtle or magnolia")


def _myrtle(S, at, h, seed, node, leafnode=None, leafmat="leaf_bg2", bloom=True):
    """crape myrtle: several smooth stems like a vase, small leaves, long pink bunches of blossom on top"""
    r = np.random.default_rng(seed)
    at = np.asarray(at, float)
    Tr = _Tree(seed, (0, h * .66, 0), (h * .36, h * .36, h * .36), .25 * (h / 6) ** .5)
    b = Tr.bag("main")
    n = 6
    for k in range(n):
        a = k * 2 * np.pi / n + r.uniform(-.25, .25)
        d = np.array([math.cos(a), 0, math.sin(a)])
        q = h * r.uniform(.20, .27)
        P = [d * .02 * h + [0, -.03 * h, 0], d * .035 * h + [0, .10 * h, 0], d * q * .42 + [0, .32 * h, 0], d * q * .75 + [0, .50 * h, 0], d * q * 1.05 + [0, h * r.uniform(.66, .74), 0]]
        p = _spline(P, 11)
        w = h * np.linspace(.0145, .0055, 11)
        w[0] *= 1.4
        _pipe(b, p, w, 8, 2)
        Tr.bone(p, w, "main", .5)
        Tr.tips.append(p[-1])
    x, R = Tr.shell(15, (h * .10, h * .135), h * .52, .35, .08, 700)
    for c, q in zip(x, R):
        Tr.clump(c, q, 4, 2, 26, .8, .5, .7, 5)
    Tr.leaves(_Shift(S, at), leafmat, {"main": [(leafnode or node, 1.01)]}, lambda q: [(np.ones(len(q), bool), _roses(_OVAL, 6, 2, 77))])
    S.add(b.mesh(), "bark_myrtle", at, node=node, ink=.012)
    S.add(Tr.twig["main"].mesh(), "bark_twig", at, node=node)
    if not bloom:
        return
    # blossom: cones of frilly petals at the ends of the upper clumps
    fl = _join([_leaf(_PETAL, [math.cos(q * 1.5708), .45, math.sin(q * 1.5708)], _UP, .72, (0, 0, 0), q % 4, .5, .1, .5) for q in range(4)])
    V, U, Z, C = [], [], [], []
    for c, q in zip(x, R):
        for j in range(int(np.interp(c[1] / h, [.55, .68, .80], [1, 3, 5.99]))):     # most of the blossom sits on top
            d = np.array([r.normal(0, .8), r.uniform(.35, 1.2), r.normal(0, .8)])
            o = (c - Tr.c) / Tr.rad * .7
            d = d + [o[0], max(0, o[1]), o[2]]
            d /= np.linalg.norm(d)
            s0, L = c + d * q * [.85, .75, .85], h * r.uniform(.070, .100)
            ax = d * .6 + [0, .7, 0]
            ax /= np.linalg.norm(ax)
            for i in range(12):
                t = (i + .5) / 12
                e = r.normal(0, 1, 3)
                e -= ax * (e @ ax)
                e /= np.linalg.norm(e)
                V.append(s0 + ax * L * (t * 1.25 - .1) + e * L * .38 * (1 - t) ** .7)
                U.append(e * .8 + ax * .6)
                Z.append(L * .36 * (1.1 - .45 * t))
                C.append(np.array([1, 1, 1]) * (.72 + .45 * t + r.normal(0, .08)) * [1, .9 + r.uniform(0, .25), 1])
    V = np.array(V)
    S.scatter(fl, "bloom_pink", V + at, up=np.array(U), spin=r.uniform(0, 360, len(V)), scale=np.array(Z), color=np.clip(C, .5, 1.35), node=leafnode or node)


# ---------------------------------------------------------------- 7. background trees
def _along(path, step, r):
    """places about `step` apart along a list of (x, z) points"""
    P = np.asarray(path, float)[:, [0, -1]]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(1, int(round(L[-1] / step)))
    s = (np.arange(n) + .5 + r.uniform(-.22, .22, n)) * L[-1] / n
    return np.stack([np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])], 1)


def tree_wall(S, path, h=11.0, seed=1, step=None, deep=1.6, mats2=("leaf_bg", "leaf_bg2"), shadow=False, leafnode=None, season="summer"):
    """a row of light background trees along (x, z) points: thin trunks and branches under five leafy clumps each, about .5 h wide, some 900 triangles a tree.
    They close a place off at 20 m and more; from closer than 12 m use street_tree. step: metres between trees (default .42 h); deep: how far they stray
    from the line; mats2: their leaf materials (two of every five trees take the second); shadow=True lets them throw shadows; leafnode: an existing
    moving part for the leaves only; season: summer, autumn (own colours), winter (bare). Returns the number of trees"""
    mats(S)
    r = np.random.default_rng(seed)
    lm = {m: leaf_mat(S, m, None, season) for m in mats2}
    Q = _along(path, step or h * .42, r)
    Q = Q + r.uniform(-deep, deep, Q.shape)
    wood = _Bag()
    dark, leaf = {m: [] for m in mats2}, {m: [] for m in mats2}
    for x, z in Q:
        H = h * r.uniform(.82, 1.18)
        at = np.array([x, 0, z])
        m = mats2[int(r.random() < .38) % len(mats2)]
        lean = r.normal(0, .03, 2) * H
        p = _spline([at + [0, -.2, 0], at + [lean[0] * .3, H * .22, lean[1] * .3], at + [lean[0], H * .62, lean[1]]], 5)
        w = H * np.array([.034, .021, .018, .014, .007])
        _pipe(wood, p, w, 7, 4)
        A, B = [], []
        K = 5
        a0 = r.uniform(0, 6)
        cs = []
        for k in range(K):
            a, u = a0 + k * 2.4, k / (K - 1)
            s0 = p[2] * (1 - u) + p[3] * u
            e = at + np.array([math.cos(a) * H * .20 * (1.15 - .75 * u), H * (.50 + .34 * u), math.sin(a) * H * .20 * (1.15 - .75 * u)])
            A.append(s0)
            B.append(e)
            cs.append((e, H * r.uniform(.145, .185) * (1.06 - .20 * u)))
        A, B = np.array(A), np.array(B)
        _sticks(wood, A, (A + B) / 2 + r.normal(0, .02, A.shape) * H, B, H * .0085, H * .003, 4)
        for c, R in cs:
            n = 12
            i = np.arange(n)                                       # evenly round the clump, so no bare patch shows its dark core
            y = 1 - (i + .5) / n * 1.75
            g = np.sqrt(np.maximum(0, 1 - y * y))
            d = np.stack([np.cos(i * 2.39996 + a) * g, y, np.sin(i * 2.39996 + a) * g], 1) + r.normal(0, .16, (n, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            q = c + d * [R, R * .86, R] * r.uniform(.80, 1.02, (n, 1))
            t = .42 + .34 * d[:, 1] + .30 * (q[:, 1] / H - .66) * 2 + r.normal(0, .10, n)
            leaf[m].append((q, d * .8 + [0, .45, 0], t, H * r.uniform(.062, .090, n)))
            i = np.arange(4)                                       # dark ones deep inside instead of a solid core: the sky still shows between the clumps
            q = c + np.stack([np.cos(i * 1.57 + a), .35 * (i % 2) - .25, np.sin(i * 1.57 + a)], 1) * R * .42
            dark[m].append((q, r.normal(0, .6, (4, 3)) + [0, .5, 0], np.full(4, .05 + .10 * u), H * r.uniform(.105, .13, 4)))
    S.add(wood.mesh(), "bark_bg", shadow=shadow)
    ro, inn = _roses(_WALL, 4, 2, 91, mix=.35, el=(2, 26)), _rosette(_WIDE, 4, 95, (0, 40), mix=.3)
    for m in mats2:
        if not leaf[m] or lm[m] is None:
            continue
        x, up, t, z = (np.concatenate([q[k] for q in dark[m]]) for k in range(4))
        S.scatter(inn, lm[m], x, up=up, spin=r.uniform(0, 360, len(x)), scale=z * [1.0], color=_tone(t, r, .06), shadow=shadow, node=leafnode)
        x, up, t, z = (np.concatenate([q[k] for q in leaf[m]]) for k in range(4))
        j = r.integers(0, 2, len(x))
        col = _tone(t, r, .08)
        for k in (0, 1):
            g = j == k
            S.scatter(ro[k], lm[m], x[g], up=up[g], spin=r.uniform(0, 360, int(g.sum())), scale=z[g], color=col[g], shadow=shadow, node=leafnode)
    return len(Q)


# ---------------------------------------------------------------- 8. shrubs, hedges, ivy
def _petals(S, bloom):
    """bloom: pink, white, red, violet, yellow, or a #colour"""
    n = "bloom_" + bloom.lstrip("#")
    if n not in S.mats:
        S.mat(n, bloom, rough=.65, wind=.02, leafy=True)
    return n


def shrub(S, at=(0, 0, 0), r=.7, seed=1, bloom=None, mat="leaf_shrub", squash=.85, node=None, dense=1.0):
    """round bush of small leaves on short stems over a dark core. r = half width (it stands about 1.5 r high); bloom: pink, white, red, violet, yellow
    or a "#colour" = open flowers all over it, None = green; mat: leaf material (leaf_mat gives one in any colour); squash: lower = flatter;
    dense: 1 = full, .5 = half the leaves; node: an existing moving part it rides on (`at` is then measured from it)"""
    mats(S)
    g = np.random.default_rng(seed + 300)
    at = np.asarray(at, float)
    w = _Bag()
    A = np.tile([0, -.03, 0], (6, 1)) + g.normal(0, .06, (6, 3)) * r * [1, 0, 1]
    a = np.arange(6) * 1.047 + g.uniform(0, 1)
    B = np.stack([np.cos(a) * r * .55, np.full(6, r * squash * .8), np.sin(a) * r * .55], 1)
    _sticks(w, A, (A + B) / 2 + [0, -.05 * r, 0], B, .024 * r ** .5, .010, 5)
    S.add(w.mesh(), "bark_twig", at, node=node)
    cs = [(np.array([0, r * squash * .95, 0]), r * .62)] + [(np.array([math.cos(q) * r * .52, r * squash * g.uniform(.55, .85), math.sin(q) * r * .52]), r * g.uniform(.44, .56)) for q in np.arange(5) * 1.257 + g.uniform(0, 1)]
    core = sphere(1, 9, 6, .9)
    core.uv = np.full((len(core.v), 2), .25)
    C = np.array([c for c, _ in cs])
    R = np.array([q for _, q in cs])
    S.scatter(core, mat, C + at, scale=R * .80, color=_tone(np.full(len(C), .04)), node=node)
    n = int(np.clip(64 * r ** 1.2, 22, 160) * dense)
    X, U_, T_ = [], [], []
    for c, q in cs:
        d = g.normal(0, 1, (n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        x = c + d * q * g.uniform(.80, 1.06, (n, 1))
        k = (x[:, 1] > .05 * r) & (np.min(np.linalg.norm(x[:, None] - C[None], axis=2) / R[None], 1) > .74)
        X.append(x[k])
        U_.append(d[k] * .8 + [0, .4, 0] + g.normal(0, .2, (int(k.sum()), 3)))
        T_.append(.36 + .30 * d[k, 1] + .34 * (x[k, 1] / (r * squash * 1.5) - .4) + g.normal(0, .10, int(k.sum())))
    X, U_, T_ = np.vstack(X), np.vstack(U_), np.concatenate(T_)
    L = .15 * r ** .35
    for m, k in zip(_roses(_OVAL, 6, 2, 5), (0, 1)):
        q = np.arange(len(X)) % 2 == k
        S.scatter(m, mat, X[q] + at, up=U_[q], spin=g.uniform(0, 360, int(q.sum())), scale=L * g.uniform(.8, 1.2, int(q.sum())), color=_tone(T_[q], g), node=node)
    if bloom:
        b = _petals(S, bloom)
        q = g.permutation(np.flatnonzero(T_ > .36))[:int(34 * r ** 1.1) + 8]
        d = U_[q] / np.linalg.norm(U_[q], axis=1, keepdims=True)
        S.scatter(_flower(7, 5, 26), b, X[q] + d * .045 + at, up=d + g.normal(0, .15, d.shape), spin=g.uniform(0, 360, len(q)), scale=.17 * r ** .3 * g.uniform(.8, 1.2, len(q)), color=np.stack([g.uniform(.85, 1.15, len(q))] * 3, 1), node=node)
        S.scatter(sphere(.10, 6, 4), "bloom_yellow", X[q] + d * .055 + at, scale=.17 * r ** .3, node=node, shadow=False)


def hedge(S, a, b, h=1.1, w=.7, seed=1, mat="leaf_hedge", dense=1.0, leaf=.12):
    """clipped hedge from a to b ((x, z) points, straight; for a bend lay several end to end): h high, w wide, soft corners, thousands of small leaves over a
    dark core. About 3,300 triangles a metre at h=1.1. mat: leaf material; dense: 1 = full, .5 = half the leaves; leaf: size of a leaf rosette in metres"""
    mats(S)
    r = np.random.default_rng(seed + 500)
    a, b = np.array([a[0], 0, a[-1]], float), np.array([b[0], 0, b[-1]], float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    s = np.array([-d[2], 0, d[0]])
    # core
    n = max(3, int(L / .5))
    ring = np.array([(-.40, -.02), (-.43, .5), (-.40, .86), (-.28, .95), (.28, .95), (.40, .86), (.43, .5), (.40, -.02), (-.40, -.02)])
    V = np.array([a + d * (L * k / n) + s[None] * (ring[:, :1] * w) + _UP * (ring[:, 1:] * h) + r.normal(0, .012, (len(ring), 3)) for k in range(n + 1)])
    V[:, -1] = V[:, 0]
    q = np.arange(V.shape[0] * V.shape[1]).reshape(V.shape[:2])
    e, f, g, i = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    I = np.vstack([np.stack([e, f, g], 1), np.stack([e, g, i], 1)])
    m = Mesh(V.reshape(-1, 3), I).outward((a + b) / 2 + _UP * h * .5)
    for k, c in ((0, a), (n, b)):
        o = len(m.v)
        cc = V[k].mean(0)
        m = m + Mesh(np.vstack([cc, V[k]]), [[0, j + 1, j + 2] for j in range(len(ring) - 1)]).outward((a + b) / 2)
    m.uv = np.full((len(m.v), 2), .25)
    S.scatter(m, mat, [(0, 0, 0)], color=_tone(np.array([.05])))
    # leaves
    faces = [(L * h * 2, "side"), (L * w, "top"), (w * h * 2, "end")]
    X, N, T_ = [], [], []
    for A, k in faces:
        c = int(A * 60 * dense * (.12 / leaf) ** 2)
        u, v, g2 = r.random(c), r.random(c), np.where(r.random(c) < .5, 1., -1.)
        if k == "side":
            y = v ** .85
            x = a + d * (u * L)[:, None] + s * (g2 * w * .47)[:, None] + _UP * (y * h * .97)[:, None]
            nn = s * g2[:, None] + _UP * .25
            t = .26 + .42 * y
        elif k == "top":
            x = a + d * (u * L)[:, None] + s * ((v - .5) * w * .95)[:, None] + _UP * h
            nn = np.tile(_UP, (c, 1)) + s * ((v - .5) * .7)[:, None]
            t = np.full(c, .84)
        else:
            x = np.where(g2[:, None] > 0, b + d * .03, a - d * .03) + s * ((u - .5) * w * .92)[:, None] + _UP * (v * h * .96)[:, None]
            nn = d * g2[:, None] + _UP * .25
            t = .26 + .42 * v
        X.append(x + nn * r.uniform(-.02, .045, (c, 1)) + r.normal(0, .012, (c, 3)))
        N.append(nn + r.normal(0, .28, (c, 3)))
        T_.append(t + r.normal(0, .11, c))
    X, N, T_ = np.vstack(X), np.vstack(N), np.concatenate(T_)
    X[:, 1] = np.maximum(X[:, 1], .04)
    k = r.integers(0, 2, len(X))
    for j, m in enumerate(_roses(_OVAL, 5, 2, 8)):
        q = k == j
        S.scatter(m, mat, X[q], up=N[q], spin=r.uniform(0, 360, int(q.sum())), scale=leaf * r.uniform(.8, 1.25, int(q.sum())), color=_tone(T_[q], r))


def ivy_bank(S, a, b, h=.8, depth=None, seed=1, side=1, leaf=.17, dense=1.0, mat="leaf_ivy"):
    """a bank or low wall covered with hanging ivy. a, b = (x, z) ends of its foot; walking from a to b it rises to the left-hand side when side=1
    (a left of b as seen from a camera that looks towards -z: the ivy faces the camera). depth: metres from foot to top edge (default .6 h); the flat top goes .5 m further back"""
    mats(S)
    r = np.random.default_rng(seed + 700)
    a, b = np.array([a[0], 0, a[-1]], float), np.array([b[0], 0, b[-1]], float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    back = np.array([d[2], 0, -d[0]]) * side
    D = h * .6 if depth is None else depth
    pr = np.array([(-.05, -.05), (.02 * D, .12 * h), (.22 * D, .50 * h), (.62 * D, .88 * h), (1.0 * D, 1.0 * h), (D + .5, h * .98), (D + .55, -.05)])
    n = max(3, int(L / .4))
    sw = np.stack([_smooth(r, n + 1, 2.5, .09 * h) for _ in range(2)], 1)
    V = np.array([a + d * (L * k / n) + back[None] * (pr[:, :1] + sw[k, 0] * (pr[:, 1:] > 0)) + _UP * (pr[:, 1:] * (1 + sw[k, 1] / h)) for k in range(n + 1)])
    q = np.arange(V.shape[0] * V.shape[1]).reshape(V.shape[:2])
    e, f, g, i = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    m = Mesh(V.reshape(-1, 3), np.vstack([np.stack([e, f, g], 1), np.stack([e, g, i], 1)])).outward((a + b) / 2 + back * D * .8 + _UP * h * .2)
    for k in (0, n):
        m = m + Mesh(V[k], [[0, j, j + 1] for j in range(1, len(pr) - 1)]).outward((a + b) / 2)
    m.uv = np.full((len(m.v), 2), .25)
    S.scatter(m, mat, [(0, 0, 0)], color=_tone(np.array([.03])))
    sl = np.r_[0, np.cumsum(np.hypot(*np.diff(pr[:6], axis=0).T))]
    c = int(L * sl[-1] * 140 * dense * (.17 / leaf) ** 2)
    u, v = r.random(c) * L, r.random(c) * sl[-1]
    o, y = np.interp(v, sl, pr[:6, 0]), np.interp(v, sl, pr[:6, 1])
    j = np.clip(np.searchsorted(sl, v) - 1, 0, 4)
    tg = np.diff(pr[:6], axis=0)[j]
    tilt = np.degrees(np.arctan2(tg[:, 0], tg[:, 1]))                # 0 = upright face, 90 = flat top
    kk = np.clip(u / L * n, 0, n - .001)
    w0 = np.interp(kk, np.arange(n + 1), sw[:, 0])
    w1 = np.interp(kk, np.arange(n + 1), sw[:, 1])
    x = a + d * u[:, None] + back * (o + w0)[:, None] + _UP * (y * (1 + w1 / h))[:, None]
    nn = np.stack([-back[0] * np.cos(np.radians(tilt)), np.sin(np.radians(tilt)), -back[2] * np.cos(np.radians(tilt))], 1)
    x = x + nn * r.uniform(.02, .09, (c, 1))
    x[:, 1] = np.maximum(x[:, 1], .05)
    lf = _leaf(_IVY, (0, -1, 0), (0, 0, 1), 1.0, (0, .3, 0), 0, .22, .30, .5, (0, .35, .94))
    lf2 = _leaf(_IVY, (0, -1, 0), (0, 0, 1), 1.0, (0, .3, 0), 1, .10, .15, .5, (0, .35, .94))
    yaw = math.degrees(math.atan2(-back[0], -back[2]))
    rot = np.stack([-tilt * .85 + r.uniform(-28, 12, c), yaw + r.normal(0, 24, c), r.normal(0, 38, c)], 1)
    t = .38 + .36 * v / sl[-1] + r.normal(0, .17, c)
    k = r.random(c) < .5
    for q, me in ((k, lf), (~k, lf2)):
        S.scatter(me, mat, x[q], rot[q], leaf * r.uniform(.65, 1.25, int(q.sum())), _tone(t[q], r))


# ---------------------------------------------------------------- 9. one way in, stumps, growing
WIDE = dict(sapling=.6, young=.85, garden=.84, grown=.85, old=1.375, maple=.66, myrtle=.72, magnolia=.58)      # width of the crown as a share of the height


def tree(S, at=(0, 0, 0), kind="oak", age="grown", h=None, season="summer", seed=None, node=None, quality=1.0, leaf=None):
    """one tree by kind and age, each on its own moving part. kind "oak" with age sapling (1.5 m), young (5 m), garden (9 m, round crown), grown (20 m, straight
    trunk) or old (16 m tall, 22 m wide, huge trunk); kind maple, myrtle, magnolia: garden trees of 9, 5 and 9 m (age is not used). h = own height;
    season: summer, autumn, winter; seed = another individual; leaf = own leaf colour "#hex"; quality .5 = lighter (grown and old oak only).
    node = name of its moving part (default tree1, tree2, ... in the order they are made), pivot at the foot: the tree can grow (scale), fall (rot) or be
    hidden; its leaves hang on node_leaves (old oak: node_a, node_b, node_c). Returns {"node": name, "h": height, "wide": width of the crown}"""
    if kind != "oak":
        age = "garden"
    if age not in ("sapling", "young", "garden", "grown", "old"):
        raise ValueError("age must be sapling, young, garden, grown or old")
    if node is None:
        S.tree_n = getattr(S, "tree_n", 0) + 1
        node = f"tree{S.tree_n}"
    if age == "old":
        h = h or 16.0
        old_oak(S, at, node, 4 if seed is None else seed, quality, h, season, leaf, ice=False)
    elif age == "grown":
        h = h or 20.0
        new_oak(S, at, node, h, 12 if seed is None else seed, quality, season, leaf)
    elif age == "young":
        h = h or 5.0
        young_oak(S, at, node, h, 12 if seed is None else seed, season, leaf)
    elif age == "sapling":
        h = h or 1.5
        sapling(S, at, node, h, 3 if seed is None else seed, False, season, leaf)
    else:
        h = h or (5.0 if kind == "myrtle" else 9.0)
        S.node(node, at)
        S.node(node + "_leaves", (0, 0, 0), parent=node)
        street_tree(S, (0, 0, 0), h, 1 if seed is None else seed, kind, node, node + "_leaves", season, leaf)
    return dict(node=node, h=h, wide=round(h * WIDE[kind if kind != "oak" else age], 2))


def stump(S, at=(0, 0, 0), r=.34, h=.72, node=None, seed=1, bark="bark_old"):
    """a sawn stump with real bark plates, root toes, a pale flat top with year rings and drying cracks: to sit on, to write on, to chop wood on.
    r = radius of the top, h = height of the top above `at`; node = name of an own moving part (pivot at the foot), else fixed. About 3,500 triangles"""
    mats(S)
    g = np.random.default_rng(seed + 1200)
    at = np.asarray(at, float)
    if node:
        S.node(node, at)
        at = np.zeros(3)
    ys = np.r_[np.linspace(-.10, .18, 8), np.linspace(.24, h, 9)]
    path = np.stack([.012 * np.sin(ys * 5 + seed), ys, .012 * np.cos(ys * 4 + seed)], 1)
    ra = g.uniform(0, 2 * np.pi, 5) * .25 + np.arange(5) * 2 * np.pi / 5
    amp = g.uniform(.7, 1.0, 5)

    def rad(j, a):
        y = np.maximum(ys, 0)[:, None]
        d = np.abs((a[..., None] - ra + np.pi) % (2 * np.pi) - np.pi)
        lobe = np.max(np.exp(-(d / .34) ** 2) * amp, -1)
        return r * (1 + .05 * np.sin(a * 2 + seed)) + np.exp(-y / (.16 + .2 * r)) * r * (.22 + .62 * lobe)
    K = max(7, int(round(2 * np.pi * r / .13)))
    V, uv, ang, _ = _ridged(path, rad, K, np.interp(ys, [-.1, .1, h], [.030, .034, .026]) * min(1, r / .3), g, .06, 6, .20, 1.4)
    b = _Bag()
    _grid(V, uv, b)
    S.add(b.mesh(), bark, at, node=node)
    ink = _Bag()
    _outline(ink, V, .006)
    S.add(ink.mesh(), "ink", at, node=node, shadow=False)
    rim = V[-1, :-1]                                               # the sawn face: from the bark's own outline in to the pith
    c = rim.mean(0)
    rows = [c + (rim - c) * q + [0, dy, 0] for q, dy in ((1.0, 0), (.93, .004), (.6, .006), (.3, .007), (.02, .007))]
    G = np.array(rows)
    G = np.concatenate([G, G[:, :1]], 1)
    b = _Bag()
    _grid(G, (G[..., [0, 2]] - c[[0, 2]]) * 1.6, b)
    m = b.mesh()
    S.add(Mesh(m.v, m.i, np.tile(_UP, (len(m.v), 1)), m.uv), "oak_wood", at, node=node)
    q = np.linspace(0, 2 * np.pi, 49)
    rings = [np.stack([c[0] + np.cos(q) * r * f * (1 + .05 * np.sin(3 * q + k)), np.full(49, h + .010), c[2] + np.sin(q) * r * f * (1 + .04 * np.cos(2 * q + k))], 1) for k, f in enumerate((.16, .32, .46, .60, .72, .82))]
    cracks = []
    for a in g.uniform(0, 2 * np.pi, 4):
        t = np.linspace(.05, g.uniform(.5, .9), 7)[:, None]
        cracks.append(np.array([c[0], h + .010, c[2]]) + np.c_[np.cos(a + .25 * np.sin(t * 9)), 0 * t, np.sin(a + .25 * np.sin(t * 9))] * t * r)
    S.line(rings, .0035, at, node=node)
    S.line(cracks, .005, at, node=node)


def growth(at=(0, 0, 0), t0=0.0, dur=3.5, small="sapling", middle="youngoak", big="newoak"):
    """the keys for a shot's "nodes" that let a sapling grow into a young tree and that into a grown one within dur seconds from t0 (seconds from the start
    of the shot, or cues). All three stand at `at`; before the shot starts, the two bigger ones are scaled away. The next tree always grows out from inside the
    one before, which then shrinks away inside its crown. Leave one of the names out (None) for two steps only. Returns {node: [keys]}"""
    x, y, z = (float(q) for q in at)

    def T(f):
        if isinstance(t0, (int, float)):
            return round(t0 + f * dur, 3)
        m = re.fullmatch(r"(.+?)([+-][\d.]+)?", t0)                # a cue such as "L4", "L4:3" or "L4:3-0.2"
        return f"{m[1]}{float(m[2] or 0) + f * dur:+.2f}"
    D = lambda f: round(f * dur, 3)
    out = {}
    if small and (middle or big):
        out[small] = [dict(at=-5, pos=[x, y, z], scale=1), dict(at=T(.03), dur=D(.20), ease="in", scale=1.9), dict(at=T(.23), dur=D(.035), scale=.001)]
    if middle and big:
        out[middle] = [dict(at=-5, pos=[x, y, z], scale=.001), dict(at=T(.177) if small else T(0), dur=.02, scale=.42 if small else 1), dict(at=T(.183), dur=D(.245), ease="linear", scale=1.55),
                       dict(at=T(.43), pos=[x, y + 4.2, z], dur=D(.257), ease="out", scale=1.3), dict(at=T(.69), pos=[x, y + 5.4, z], dur=D(.243), scale=.001)]
        out[big] = [dict(at=-5, pos=[x, y, z], scale=.001), dict(at=T(.214), dur=D(.20), ease="in", scale=.36), dict(at=T(.414), dur=D(.586), ease="out", scale=1.0)]
    elif middle or big:
        out[middle or big] = [dict(at=-5, pos=[x, y, z], scale=.001), dict(at=T(.19), dur=.02, scale=.30 if middle else .08), dict(at=T(.20), dur=D(.80), ease="out", scale=1.0)]
    return out
