"""Trees of all kinds: pine, spruce, broadleaf, birch, willow, cypress, fruit trees, olive, dead wood, palms, baobab, jungle giant, bamboo, forest belts and groves.

Metres, y up, ground y = 0. Every tree is grown: trunk with a flared foot that goes on below the ground, limbs, branches, twigs, and small modelled sprays of leaves
or needles that start on the twigs. Wood of one tree is one mesh per bark, leaves are S.scatter copies; a whole forest is written in a handful of draws.
detail: 2 = hero tree seen close, 1 = middle distance, 0 = far and cheap.
"""
import math
import numpy as np
import tex as T
import trees as TR
from kit import Mesh, lathe, sphere, tube

_UP = np.array([0., 1., 0.])
_GA = 2.399963                                                    # golden angle


# ---------------------------------------------------------------- painted surfaces
def _cells(n, kx, ky, seed, warp=.02, jit=.42):
    """tileable field of uneven cells, kx across and ky up the tile: (distance to the cell's edge in cell widths, a random number per cell)"""
    r = np.random.default_rng(seed)
    W = 512
    H = max(64, int(W * ky / kx))
    gx, gy = np.meshgrid(np.arange(kx), np.arange(ky))
    px = (gx + .5 * (gy % 2) + .25 + r.uniform(-jit, jit, gx.shape)) / kx * W
    py = (gy + .5 + r.uniform(-jit, jit, gx.shape)) / ky * H
    im = np.full((3 * H, 3 * W), 255, np.uint8)
    lab = {}
    for q, (x, y) in enumerate(zip(px.ravel(), py.ravel())):
        for a in range(3):
            for b in range(3):
                i, j = int(y) % H + a * H, int(x) % W + b * W
                im[i, j] = 0
                lab[i, j] = q
    _, L = T.cv2.distanceTransformWithLabels(im, T.cv2.DIST_L2, 5, labelType=T.cv2.DIST_LABEL_PIXEL)
    look = np.zeros(L.max() + 1, np.int32)
    for (i, j), q in lab.items():
        look[L[i, j]] = q
    L = look[L]
    e = (L != np.roll(L, 1, 0)) | (L != np.roll(L, 1, 1))
    d = T.cv2.distanceTransform((~e).astype(np.uint8), T.cv2.DIST_L2, 5) / (W / kx)
    d, L = d[H:2 * H, W:2 * W].astype(np.float32), L[H:2 * H, W:2 * W]
    tone = r.random(kx * ky).astype(np.float32)[L]
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    k = warp * n
    mx, my = x + (T.noise(n, 5, seed + 1, 4) - .5) * 2 * k, y + (T.noise(n, 4, seed + 2, 4) - .5) * 2 * k
    out = []
    for f, how in ((d, T.cv2.INTER_LINEAR), (tone, T.cv2.INTER_NEAREST)):
        out.append(T.cv2.remap(f, ((mx % n) * W / n).astype(np.float32), ((my % n) * H / n).astype(np.float32), how, borderMode=T.cv2.BORDER_WRAP))
    return out


def tex_furrow(base="#85654c", dark="#33241f", light="#bfa07c", n=1024, kx=7, ky=3, seed=1, warp=.035, lichen=None):
    """old bark: long plates between deep wandering furrows, fine fibres on every plate; lichen: colour of pale spots"""
    d, k = _cells(n, kx, ky, seed, warp)
    f = np.clip(d / .20, 0, 1) ** .75
    fib = T.strokes(n, 5200, 60, 3, math.pi / 2, .10, seed + 5)
    v = .10 + .50 * f + (k - .5) * .22 * f + fib * .20 * f + (T.noise(n, 40, seed + 6, 3) - .5) * .20
    v += np.clip((d - .20) / .2, 0, 1) * .10
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32))
    if lichen:
        m = np.clip((T.noise(n, 11, seed + 8, 5) - .66) * 7, 0, 1) * f
        c = c * (1 - .7 * m[..., None]) + T.rgb(lichen) * (.7 * m[..., None]) * (.8 + .3 * T.noise(n, 60, seed + 9, 2)[..., None])
    return T.done(c)


def tex_plate(base="#8f6248", dark="#2e2020", light="#c99a72", n=1024, seed=3):
    """pine bark low on the trunk: thick flaky plates like puzzle pieces, each made of thin layers"""
    d, k = _cells(n, 5, 4, seed, .03)
    f = np.clip(d / .13, 0, 1) ** .7
    lay = np.floor(np.clip(d + (T.noise(n, 14, seed + 4, 3) - .5) * .16, 0, .5) * 13) / 6.5   # stepped layers
    v = .06 + .38 * f + .26 * lay * f + (k - .5) * .20 * f + (T.noise(n, 46, seed + 6, 3) - .5) * .20 + T.strokes(n, 2400, 26, 3, math.pi / 2, .5, seed + 7) * .10 * f
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32))
    red = np.clip((T.noise(n, 6, seed + 9, 3) - .45) * 2, 0, 1)[..., None] * f[..., None]
    return T.done(c * (1 + red * np.array([.10, -.02, -.10], np.float32)))


def tex_flake(base="#c97f4c", dark="#7a432c", light="#edb27c", n=1024, seed=7):
    """pine bark high on the trunk: thin papery flakes, foxy orange"""
    d, k = _cells(n, 9, 6, seed, .035)
    f = np.clip(d / .10, 0, 1)
    v = .26 + .22 * f + (k - .5) * .34 + (T.noise(n, 30, seed + 6, 3) - .5) * .22 + T.strokes(n, 2600, 34, 3, math.pi / 2, .3, seed + 7) * .14
    return T.done(T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32)))


def tex_birch(base="#ece7da", dark="#2b2628", light="#fffdf4", n=1024, seed=11):
    """birch bark: chalky white, fine dark dashes across, a few black scars, curls of peeling paper with a pinkish edge"""
    r = np.random.default_rng(seed)
    v = .52 + (T.noise(n, 5, seed, 4) - .5) * .28 + T.strokes(n, 1700, 90, 3, 0, .03, seed + 1) * .13
    c = T.paint(base, "#b9aca0", light, np.clip(v, 0, 1).astype(np.float32)).astype(np.float32)
    m = np.zeros((n, n), np.float32)
    big = np.zeros((n, n), np.float32)
    for _ in range(330):                                           # dashes: thin lying lens shapes
        x, y, L = r.integers(0, n), r.integers(0, n), r.uniform(8, 60) * (1 + 1.1 * (r.random() < .12))
        for ox in (-n, 0, n):
            T.cv2.ellipse(m, (int(x + ox), int(y)), (int(L), int(max(1, L * r.uniform(.045, .09)))), r.uniform(-3, 3), 0, 360, r.uniform(.55, 1), -1, T.cv2.LINE_AA)
    for _ in range(4):                                             # scars: where branches once were, like brows over an eye
        x, y, L = r.integers(0, n), r.integers(60, n - 60), r.uniform(46, 92)
        for ox in (-n, 0, n):
            p = np.array([[-1, .32], [-.55, -.02], [0, -.22], [.55, -.02], [1, .32], [.45, .16], [0, .20], [-.45, .16]]) * L + [x + ox, y]
            T.cv2.fillPoly(big, [np.int32(p * 8)], 1.0, T.cv2.LINE_AA, 3)
    big = np.clip(T.cv2.GaussianBlur(big, (0, 0), 3) * 1.6 + (T.noise(n, 60, seed + 3, 2) - .5) * .5 * (big > 0), 0, 1)
    m = np.maximum(m, big)[..., None]
    c = c * (1 - m) + T.rgb(dark) * m * (.8 + .5 * T.noise(n, 50, seed + 4, 2)[..., None])
    p = np.clip((T.noise(n, 7, seed + 5, 4) - .80) * 9, 0, 1)[..., None]                 # peeled places: warm inner bark
    return T.done(c * (1 - .55 * p * (1 - m)) + T.rgb("#dcae90") * .55 * p * (1 - m))


def tex_smooth(base="#a39a90", dark="#5f5856", light="#d6cfc2", n=1024, seed=15, lichen="#b9c4a0", wrinkle=1.0):
    """smooth grey bark: soft blotches, thin wrinkles across, spots of lichen"""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    w = np.abs(np.sin((y * 14 + (T.noise(n, 5, seed + 1, 3) - .5) * 1.7) * np.pi)) ** .32
    v = .50 + (T.noise(n, 5, seed, 5) - .5) * .60 + (w - .85) * .55 * wrinkle * T.noise(n, 6, seed + 2, 3) + T.strokes(n, 1500, 50, 3, math.pi / 2, .4, seed + 3) * .10
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32)).astype(np.float32)
    if lichen:
        m = np.clip((T.noise(n, 9, seed + 8, 5) - .64) * 8, 0, 1)[..., None] * .55
        c = c * (1 - m) + T.rgb(lichen) * m * (.85 + .25 * T.noise(n, 60, seed + 9, 2)[..., None])
    return T.done(c)


def tex_dead(base="#a99c8c", dark="#4a4040", light="#dcd2c0", n=1024, seed=19):
    """weathered wood without bark: silver grey, long twisted grain, drying cracks"""
    r = np.random.default_rng(seed)
    v = .48 + T.strokes(n, 5200, 260, 4, math.pi / 2, .05, seed) * .34 + (T.noise(n, 5, seed + 1, 4) - .5) * .34
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32)).astype(np.float32)
    m = np.zeros((n, n), np.float32)
    for _ in range(26):
        x, y, L = r.uniform(0, n), r.uniform(0, n), int(r.integers(6, 22))
        p = [(x, y)]
        for _ in range(L):
            x, y = x + r.normal(0, 3.2), y + 24
            p.append((x, y))
        p = np.array(p)
        for ox in (-n, 0, n):
            for oy in (-n, 0):
                T.cv2.polylines(m, [np.int32((p + [ox, oy]) * 8)], False, 1.0, int(r.integers(2, 6)), T.cv2.LINE_AA, 3)
    m = T.cv2.GaussianBlur(m, (0, 0), 1.0)[..., None]
    return T.done(c * (1 - m * .8) + T.rgb("#241c1e") * m * .8)


def tex_palm(base="#a08a70", dark="#54443a", light="#d2bd9c", n=1024, rows=8, seed=23):
    """trunk of a coconut palm: leaf scars round it as uneven steps, upright fibres and cracks between them"""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    w = (y + (T.noise(n, 3, seed, 3) - .5) * .022) * rows
    k, u = np.floor(w).astype(int) % rows, w % 1
    r = np.random.default_rng(seed)
    v = .40 + .26 * u + r.uniform(-.09, .09, rows)[k] + T.strokes(n, 5200, 46, 3, math.pi / 2, .10, seed + 1) * .26 + (T.noise(n, 7, seed + 2, 4) - .5) * .30
    v = v - .42 * np.exp(-((u - .02) / .045) ** 2) + .20 * np.exp(-((u - .93) / .05) ** 2)
    return T.done(T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32)))


def tex_rings(base="#d8aa70", dark="#8a5a34", light="#f0d2a0", n=1024, seed=29, bark="#5a4030"):
    """cut end of a trunk, fills the whole picture: year rings that wander together, a dark heart, cracks from the middle"""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n * 2 - 1
    a, q = np.arctan2(y + .05, x - .04), np.hypot(x - .04, y + .05)
    wob = 1 + .030 * np.sin(a * 3 + 1) + .022 * np.sin(a * 5 + 2.2) + .012 * np.sin(a * 11)
    q = q / wob * 1.075
    g = np.cumsum(r.uniform(.6, 1.6, 27))
    g = np.r_[0, g / g[-1]]
    i = np.clip(np.searchsorted(g, np.clip(q, 0, .9999), side="right") - 1, 0, 26)
    u = (q - g[i]) / (g[i + 1] - g[i])
    v = .66 - .46 * u ** 3.5 + r.uniform(-.06, .06, 27)[i] - .16 * np.exp(-(q / .28) ** 2) + (T.noise(n, 30, seed + 1, 3) - .5) * .12
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32)).astype(np.float32)
    m = np.zeros((n, n), np.float32)
    for k in range(9):                                             # drying cracks: wide outside, thin to the heart or the other way round
        b = k * 2 * np.pi / 9 + r.uniform(-.3, .3)
        s0, s1 = (0, r.uniform(.3, .7)) if k % 3 == 0 else (r.uniform(.45, .7), 1.02)
        p = [np.array([.52 + math.cos(b + r.normal(0, .03)) * s * .5, .475 + math.sin(b + r.normal(0, .03)) * s * .5]) * n for s in np.linspace(s0, s1, 7)]
        for j in range(6):
            T.cv2.line(m, tuple(int(e) for e in p[j]), tuple(int(e) for e in p[j + 1]), 1.0, int(2 + 4 * (j / 5 if s0 else 1 - j / 5)), T.cv2.LINE_AA)
    c = c * (1 - .75 * m[..., None]) + T.rgb("#3a2418") * .75 * m[..., None]
    e = np.clip((q - .965) / .02, 0, 1)[..., None]
    return T.done(c * (1 - e) + T.rgb(bark) * e)


def tex_needle(n=256, seed=33):
    """needles in pale greys, the material gives the hue: v = 0 dark at the twig, 1 light at the tip"""
    y = 1 - np.mgrid[0:n, 0:n][0].astype(np.float32) / n
    v = .42 + .56 * y ** .8 + T.strokes(n, 900, 60, 2, math.pi / 2, .04, seed) * .10
    return T.done(np.clip(v, 0, 1)[..., None] * np.array([246, 252, 236], np.float32))


def tex_culm(base="#7fae3f", dark="#3f6a2a", light="#c9d878", n=512, seed=37):
    """bamboo cane, one length between two joints: pale powder under the joint, dark scar line, long fine streaks"""
    y = 1 - np.mgrid[0:n, 0:n][0].astype(np.float32) / n
    v = .50 + T.strokes(n, 700, 260, 3, math.pi / 2, .01, seed) * .16 + (T.noise(n, 4, seed, 3) - .5) * .22 - .14 * np.exp(-(y / .10) ** 2)
    v = v + .30 * np.exp(-((y - .955) / .035) ** 2)
    c = T.paint(base, dark, light, np.clip(v, 0, 1).astype(np.float32))
    m = np.exp(-((y - .012) / .010) ** 2)[..., None] * .85
    return T.done(c * (1 - m) + T.rgb("#4a3a24") * m)


def tex_frond(base="#ffffff", n=256, seed=41):
    """palm leaflet in pale greys: v = 0 at the rib (darker), 1 at the tip (lighter, a little dry), fine lines along it"""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    y = 1 - y
    v = .60 + .34 * y + .07 * np.sin(x * 2 * np.pi * 8) + (T.noise(n, 5, seed, 3) - .5) * .14
    c = np.clip(v, 0, 1.05)[..., None] * np.array([244, 250, 232], np.float32)
    dry = np.clip((y - .90) / .10, 0, 1)[..., None] * .45
    return T.done(c * (1 - dry) + np.array([236, 206, 140], np.float32) * dry)


# name: (colour, wind). The colour is the middle tone; every spray carries its own multiplier round it
_LEAVES = {"wd_leaf": ("#5f9a38", .05), "wd_leaf_autumn": ("#e0852c", .05), "wd_leaf_birch": ("#8fbf45", .06), "wd_leaf_birch_a": ("#f2bd2a", .06), "wd_leaf_fruit": ("#5c9e3c", .035),
           "wd_leaf_olive": ("#93a678", .035), "wd_leaf_baobab": ("#6fa23e", .04), "wd_leaf_jungle": ("#3f8a3a", .04), "wd_leaf_bamboo": ("#8bb944", .07), "wd_fern": ("#5fae3f", .03)}
_NEEDLES = {"wd_needle": ("#4f8a4c", .035), "wd_spruce": ("#3f7a55", .025), "wd_cypress": ("#3d6b3a", .025)}


class _Table:
    """notes the settings of every material; its picture is painted only when a thing really uses it"""

    def __init__(s):
        s.d = {}

    def mat(s, name, *a, **k):
        s.d[name] = (a, k)


_MATS = {}


def mats(S, names=None):
    """makes the named materials of this pack in a scene, once (names=None: all of them)"""
    if not _MATS:
        t = _Table()
        _table(t)
        _MATS.update(t.d)
    for n in _MATS if names is None else names:
        if n not in S.mats and n in _MATS:
            a, k = _MATS[n]
            S.mat(n, *[T.get(S.texdir, "wd_" + q[0], q[1], *q[2], **q[3]) if isinstance(q, tuple) else q for q in a], **k)


def _table(S):
    """the list of materials"""
    g = lambda name, fn, *a, **k: (name, fn, a, k)
    S.mat("wd_bark", "#ffffff", g("furrow", tex_furrow, "#8a6a50", "#33241f", "#c4a582"), 1.0, .95, bump=.95)                          # broadleaf trees
    S.mat("wd_bark_grey", "#ffffff", g("furrowg", tex_furrow, "#8f8172", "#3a3030", "#c6bba8", 1024, 6, 3, 5, .04, "#aebd92"), 1.0, .95, bump=.95)   # willow, olive, old fruit trees
    S.mat("wd_pine", "#ffffff", g("plate", tex_plate, "#8f6248"), 1.0, .95, bump=.95)
    S.mat("wd_pine_up", "#ffffff", g("flake", tex_flake, "#c97f4c"), 1.0, .9, bump=.6)
    S.mat("wd_spruce_bark", "#ffffff", g("spruceb", tex_furrow, "#7a5c4a", "#3a2a26", "#a88a70", 1024, 9, 6, 9, .03), 1.0, .95, bump=.8)
    S.mat("wd_birch", "#ffffff", g("birch", tex_birch, "#ece7da"), 1.0, .72, bump=.45)
    S.mat("wd_birch_foot", "#ffffff", g("birchf", tex_furrow, "#6e6058", "#241e20", "#cfc4b4", 1024, 6, 4, 13, .05), 1.0, .95, bump=.95)
    S.mat("wd_smooth", "#ffffff", g("smooth", tex_smooth, "#a39a90"), 1.0, .85, bump=.6)
    S.mat("wd_baobab", "#ffffff", g("baobab", tex_smooth, "#b3988a", "#6f5650", "#dcc6b4", 1024, 17, None, 1.6), 1.0, .85, bump=.85)
    S.mat("wd_dead", "#ffffff", g("dead", tex_dead, "#a99c8c"), 1.0, .9, bump=.8)
    S.mat("wd_palm", "#ffffff", g("palm", tex_palm, "#a08a70"), 1.0, .9, bump=.9)
    S.mat("wd_rings", "#ffffff", g("rings", tex_rings, "#d8aa70"), 1.0, .8, bump=.4)
    S.mat("wd_culm", "#ffffff", g("culm", tex_culm, "#7fae3f"), 1.0, .38, bump=.25)
    S.mat("wd_culm_y", "#ffffff", g("culmy", tex_culm, "#c2a94a", "#7a6a2c", "#ead98c"), 1.0, .40, bump=.25)
    S.mat("wd_moss", "#ffffff", g("moss", TR._mossy), .8, 1.0, bump=.8)
    S.mat("wd_twig", "#6b4f3e", rough=.95)
    S.mat("wd_twig_b", "#4c3a38", rough=.95)                      # birch: thin dark purple-brown twigs
    S.mat("wd_deadtwig", "#8f8276", rough=.95)
    S.mat("wd_rib", "#a8b45a", rough=.6)                          # palm frond ribs
    S.mat("wd_rib_dry", "#a8804c", rough=.8)
    S.mat("wd_dstalk", "#d99a3a", rough=.6)                       # date stalks
    S.mat("wd_boot", "#a08262", rough=.95)                        # old leaf bases of the date palm
    S.mat("wd_fibre", "#8a6540", rough=1)
    S.mat("wd_hollow", "#2a1d1a", rough=1)
    S.mat("wd_snow", "#dcdde0", rough=.7)
    S.mat("wd_cone", "#80583a", rough=.85)
    S.mat("wd_apple", "#cf3326", rough=.30)
    S.mat("wd_orange", "#f08a1c", rough=.42)
    S.mat("wd_cherry", "#b3142c", rough=.16)
    S.mat("wd_olivefruit", "#4a4a3a", rough=.35)
    S.mat("wd_coconut", "#7f9a3c", rough=.45)
    S.mat("wd_nut_b", "#8a5c34", rough=.8)
    S.mat("wd_date", "#c9702a", rough=.35)
    S.mat("wd_pod", "#8f8a5c", rough=.8)
    S.mat("wd_fungus", "#e6b277", rough=.6)
    S.mat("wd_fungus_d", "#a8683c", rough=.8)
    S.mat("wd_stem", "#86a04a", rough=.7)
    lm = g("leafmap", TR._leafmap)
    for k, (c, w) in _LEAVES.items():
        S.mat(k, c, lm, 1.0, .9, wind=w, leafy=True)
    nm = g("needle", tex_needle)
    for k, (c, w) in _NEEDLES.items():
        S.mat(k, c, nm, 1.0, .9, wind=w, leafy=True)
    S.mat("wd_cyp_core", "#1d3b24", rough=1)                      # the dark inside of a cypress
    fm = g("frond", tex_frond)
    S.mat("wd_willow", "#93b84c", fm, 1.0, .85, wind=.26, root=True, leafy=True)                                                         # strands: still at the top, swinging below
    S.mat("wd_willow_a", "#e8b838", fm, 1.0, .85, wind=.26, root=True, leafy=True)
    S.mat("wd_frond", "#5d9e3c", fm, 1.0, .7, wind=.16, root=True, leafy=True)
    S.mat("wd_frond_d", "#6f9a72", fm, 1.0, .75, wind=.09, root=True, leafy=True)                                                       # date palm: stiff, blue-green
    S.mat("wd_frond_dry", "#b98f58", fm, 1.0, .9, wind=.10, root=True, leafy=True)
    S.mat("wd_liana", "#6f6440", rough=.9)
    S.mat("wd_bloom", "#fbdde4", rough=.7, wind=.05, leafy=True)
    S.mat("wd_bloom_w", "#fff6ee", rough=.7, wind=.04, leafy=True)
    S.mat("wd_bract", "#e2462f", rough=.6, wind=.03, leafy=True)


# ---------------------------------------------------------------- small tools
def _lin(h):
    c = T.rgb(h).astype(float) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def _ramp(base, cols):
    """multipliers of the material colour `base` that give the colours `cols` (list of #hex)"""
    b = _lin(base)
    return np.array([_lin(c) / b for c in cols])


def _pick(ramp, t, r=None, vary=.08):
    """t 0..1 along a colour ramp, each copy a little different"""
    t = np.clip(np.asarray(t, float), 0, 1) * (len(ramp) - 1)
    c = np.stack([np.interp(t, np.arange(len(ramp)), ramp[:, k]) for k in range(3)], 1)
    if r is not None:
        c = c * (1 + r.normal(0, vary, (len(t), 1))) * (1 + r.normal(0, vary * .5, (len(t), 3)))
    return np.clip(c, .02, 6)


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _face(d, f):
    """n turns: own +y runs along d, own +z leans to f as far as it can. Returns n x 3 x 3"""
    y = _unit(np.asarray(d, float).reshape(-1, 3))
    f = np.broadcast_to(np.asarray(f, float), y.shape)
    z = f - y * np.sum(f * y, 1, keepdims=True)
    bad = np.linalg.norm(z, axis=1) < 1e-3
    if bad.any():
        q = np.where(np.abs(y[bad][:, :1]) < .8, [[1., 0, 0]], [[0, 0, 1.]])
        z[bad] = q - y[bad] * np.sum(q * y[bad], 1, keepdims=True)
    z = _unit(z)
    return np.stack([np.cross(y, z), y, z], 2)


def _euler(R):
    """degrees for S.scatter(rot=) from n x 3 x 3"""
    cx = np.hypot(R[:, 0, 2], R[:, 2, 2])
    x = np.arctan2(-R[:, 1, 2], cx)
    ok = cx > 1e-6
    y = np.where(ok, np.arctan2(R[:, 0, 2], R[:, 2, 2]), np.arctan2(-R[:, 2, 0], R[:, 0, 0]))
    z = np.where(ok, np.arctan2(R[:, 1, 0], R[:, 1, 1]), 0)
    return np.degrees(np.stack([x, y, z], 1))


def _ball(r, n, lo=-1.0):
    """n even directions on a sphere, height from 1 down to lo, turned by chance"""
    k = np.arange(n)
    y = 1 - (k + .5) / n * (1 - lo)
    w = np.sqrt(np.maximum(0, 1 - y * y))
    a = k * _GA + r.uniform(0, 6.28)
    return np.stack([np.cos(a) * w, y, np.sin(a) * w], 1)


class _Grow:
    """collects wood and leaves of one tree or of a whole forest and writes them in few draws"""

    def __init__(s):
        s.w, s.l = {}, {}

    def bag(s, mat):
        return s.w.setdefault(mat, TR._Bag())

    def mesh(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
        m = m.move(at, rot, scale)
        s.bag(mat).put(m.v, m.n, m.uv, m.i)

    def leaf(s, key, m, mat, at, R, scale=1.0, col=None, leaf=True):
        """copies of the small mesh m (key = its name): places, turns n x 3 x 3, scale number, n or n x 3; leaf=False: rides with the wood"""
        at = np.asarray(at, float).reshape(-1, 3)
        n = len(at)
        if not n:
            return
        sc = np.asarray(scale, float)
        sc = np.broadcast_to(sc[:, None] if sc.ndim == 1 and len(sc) == n else sc, (n, 3))
        col = np.ones((n, 3)) if col is None else np.broadcast_to(np.asarray(col, float), (n, 3))
        q = s.l.setdefault((key, mat, bool(leaf)), [m, [], [], [], []])
        for k, v in zip(range(1, 5), (at, np.asarray(R, float).reshape(-1, 3, 3), sc, col)):
            q[k].append(v)

    def stamp(s, o, at=(0, 0, 0), yaw=0.0, k=1.0):
        """sets another collected tree down in this one"""
        a = math.radians(yaw)
        Y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        for mat, b in o.w.items():
            c = s.bag(mat)
            for v, n, u, i in _loose(b):
                c.put(v @ Y.T * k + at, n @ Y.T, u, i)
        for (key, mat, leaf), q in o.l.items():
            for p, R, z, col in zip(*q[1:]):
                s.leaf(key, q[0], mat, p @ Y.T * k + at, Y @ R, z * k, col, leaf)

    def write(s, S, at=(0, 0, 0), node=None, leafnode=None, shadow=True):
        at = np.asarray(at, float)
        n = 0
        mats(S, sorted({*s.w, *(k[1] for k in s.l)}))
        for mat, b in s.w.items():
            m = b.mesh()
            if m is not None:
                S.add(m, mat, at, node=node, shadow=shadow)
                n += len(m.i)
        for (key, mat, leaf), q in s.l.items():
            p, R, z, col = (np.concatenate(v) for v in q[1:])
            S.scatter(q[0], mat, p + at, rot=_euler(R), scale=z, color=col, node=(leafnode or node) if leaf else node, shadow=shadow)
            n += len(p) * len(q[0].i)
        return n


def _loose(b):
    """the pieces of a bag with their own triangle numbers"""
    o = 0
    for v, n, u, i in zip(b.V, b.N, b.U, b.I):
        yield v, n, u, i - o
        o += len(v)


_MESH = {}


def _made(key, fn, *a, **k):
    if key not in _MESH:
        _MESH[key] = fn(*a, **k)
    return key, _MESH[key]


# ---------------------------------------------------------------- wood
def _trunk(G, mat, p, r, seg=24, rows=None, foot=1.0, lobes=5, rng=None, tile=(.85, 1.35), rough=.05, fall=.045, spread=1.0, twist=0.0, sharp=2.0, high=None):
    """trunk through the points p with radii r. The foot widens into `lobes` roots that run on below the ground (p starts there).
    foot: how far the roots stand out (in trunk radii); fall: height in metres over which they fade; sharp: how narrow they are; twist: turns per metre"""
    p, r = np.asarray(p, float), np.asarray(r, float)
    if rows:
        L0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = np.linspace(0, 1, rows) ** 1.25 * L0[-1]                # rows closer together near the foot
        q = TR._spline(p, 200)
        L1 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        L1 *= L0[-1] / L1[-1]
        rr = np.interp(s, L0, r)
        p, r = np.stack([np.interp(s, L1, q[:, k]) for k in range(3)], 1), rr
    t, U, W = TR._frames(p)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    y = np.maximum(p[:, 1], -.35 * fall)
    k = np.ones((len(p), seg + 1))
    if foot:
        aa = np.arange(lobes) * 2 * np.pi / lobes + rng.uniform(-.28, .28, lobes)
        hh = rng.uniform(.65, 1.25, lobes)
        for q, h in zip(aa, hh):
            c = np.maximum(0, np.cos(a - q)) ** (sharp * 3)
            k += foot * h * c * np.exp(-y / (fall * h * spread))[:, None]
        k += foot * .20 * np.exp(-y / (fall * .8))[:, None]
    if rough:
        n = TR._smooth
        g = np.stack([n(rng, len(p), 3.2) for _ in range(seg)], 1)
        g = g * .6 + np.roll(g, 1, 1) * .2 + np.roll(g, -1, 1) * .2
        k[:, :-1] += rough * g
        k[:, -1] = k[:, 0]
    b = a[None] + (twist * 2 * np.pi * L)[:, None]
    V = p[:, None] + (np.cos(b)[..., None] * U[:, None] + np.sin(b)[..., None] * W[:, None]) * (r[:, None] * k)[..., None]
    m = max(1, int(round(2 * np.pi * float(np.median(r)) / tile[0])))
    TR._grid(V, np.stack([np.broadcast_to(a / (2 * np.pi) * m, k.shape), np.broadcast_to((L / tile[1])[:, None], k.shape)], 2), G.bag(mat))
    return V


def _roots(G, mat, r0, n, L, r, tile=(.6, .9), seg=7, H0=.55):
    """surface roots: they leave the foot of the trunk (radius r0), snake outwards half buried and dive into the ground"""
    a0 = r.uniform(0, 6.28)
    for k in range(n):
        a = a0 + (k + r.uniform(-.28, .28)) * 2 * np.pi / n
        l = L * r.uniform(.65, 1.2)
        t = np.linspace(0, 1, 9)
        b = a + TR._smooth(r, 9, 3, .30) * t
        q = r0 * .55 + l * t
        w = r0 * r.uniform(.24, .34) * (1 - t) ** .8 + r0 * .03
        y = r0 * H0 * np.maximum(0, 1 - t * 2.6) ** 2 + w * (.30 - 1.7 * t ** 2.2)
        _pipe(G, mat, np.stack([np.cos(b) * q, y, np.sin(b) * q], 1), w, seg, tile, r, .07)
        if r.random() < .6:                                        # a side root
            i = int(r.integers(2, 5))
            c = b[i] + r.choice([-1, 1]) * r.uniform(.5, .9)
            p = np.stack([np.cos(b[i]) * q[i] + np.cos(c) * l * .42 * t, y[i] - w[i] * .15 - t ** 2 * w[i] * 1.6, np.sin(b[i]) * q[i] + np.sin(c) * l * .42 * t], 1)
            _pipe(G, mat, p, w[i] * .62 * (1 - .85 * t), 5, tile)


def _sleeve(G, mat, V, r0, r1, seed, out=.006, tile=(.85, 1.35), jag=4, up=True):
    """a second bark over the rows r0..r1 of a trunk skin V (grid from _trunk). One edge is torn into tongues up to `jag` rows long: the lower one (up=True) or the upper one"""
    r = np.random.default_rng(seed)
    X = V[r0:r1] if up else V[r0:r1][::-1]
    M, n = len(X), X.shape[1] - 1
    jag = min(jag, M - 2)
    e = r.uniform(0, 1, n) ** 1.4 * jag * .95
    e = np.r_[e, e[0]]
    i = np.arange(M)[:, None]
    s = np.where(i < jag, e + (jag - e) * i / jag, i)              # which row of the trunk each point lies on
    k = np.minimum(s.astype(int), M - 2)
    f = (s - k)[..., None]
    j = np.arange(n + 1)[None]
    c = X[:, :-1].mean(1)
    P = X[k, j] * (1 - f) + X[k + 1, j] * f
    o = P - (c[k] * (1 - f) + c[k + 1] * f)
    q = np.linalg.norm(o, axis=2, keepdims=True)
    P = P + o / (q + 1e-9) * out
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    v = L[k] * (1 - f[..., 0]) + L[k + 1] * f[..., 0]
    m = max(1, int(round(2 * np.pi * float(np.median(q)) / tile[0])))
    U = np.stack([np.broadcast_to(np.linspace(0, m, n + 1), v.shape), (v if up else -v) / tile[1]], 2)
    if not up:
        P, U = P[::-1], U[::-1]
    TR._grid(P, U, G.bag(mat))


def _pipe(G, mat, p, r, seg=7, tile=(.45, .9), rng=None, knob=0.0, cap=False):
    """round branch, bark running along it"""
    r = np.broadcast_to(np.asarray(r, float), len(p))
    m = max(1, int(round(2 * np.pi * float(r.max()) / tile[0])))
    TR._pipe(G.bag(mat), p, r, seg, m * 4, 0.0, knob, rng)
    if cap:                                                        # closed end
        t, U, W = TR._frames(p)
        a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        V = np.vstack([p[-1:] + t[-1] * r[-1] * .25, p[-1] + (np.cos(a)[:, None] * U[-1] + np.sin(a)[:, None] * W[-1]) * r[-1]])
        I = [[0, 1 + k, 1 + (k + 1) % seg] for k in range(seg)]
        G.bag(cap if isinstance(cap, str) else mat).put(V, np.tile(t[-1], (seg + 1, 1)), np.r_[[[.5, .5]], np.stack([.5 + .3 * np.cos(a), .5 + .3 * np.sin(a)], 1)], np.array(I))


def _curve(a, d, b, e, n):
    """n points from a (leaving along d) to b (arriving along e)"""
    t = np.linspace(0, 1, n)[:, None]
    return a * (2 * t ** 3 - 3 * t ** 2 + 1) + d * (t ** 3 - 2 * t ** 2 + t) + b * (3 * t ** 2 - 2 * t ** 3) + e * (t ** 3 - t ** 2)


class _Bones:
    """points of the wood where further branches may start"""

    def __init__(s, seed):
        s.r, s.P, s.D, s.R = np.random.default_rng(seed), [], [], []

    def add(s, p, r, frm=0.0, to=1.0):
        u = np.linspace(0, 1, len(p))
        k = (u >= frm) & (u <= to)
        s.P.append(p[k]), s.D.append(TR._frames(p)[0][k]), s.R.append(np.broadcast_to(np.asarray(r, float), len(p))[k])

    def near(s, c):
        """the best starting place for a branch to c: near, below it, and not doubling back"""
        P, D, R = np.vstack(s.P), np.vstack(s.D), np.concatenate(s.R)
        v = c - P
        d = np.linalg.norm(v, axis=1) + 1e-9
        k = int(np.argmin(d * (1 + .9 * np.maximum(0, .5 - np.sum(v * D, 1) / d)) + .7 * np.maximum(0, P[:, 1] + .15 * d - c[1])))
        return P[k], D[k], R[k], d[k]

    def reach(s, G, mat, c, thick, seg=6, wob=.07, rise=.35):
        """grows a branch from the nearest wood to the point c; returns its points and radii"""
        a, d, r0, L = s.near(c)
        r0 = min(r0 * .74, thick * (.6 + .4 * min(1, L / 2)))
        p = _curve(a, d * L * .6 + (c - a) * .35, c, (c - a) * .8 + _UP * rise * L, max(4, min(11, int(L / .4) + 3)))
        w = np.sin(np.pi * np.linspace(0, 1, len(p))) * L
        p = p + np.stack([TR._smooth(s.r, len(p), 2.4, wob) * w for _ in range(3)], 1)
        r = np.linspace(r0, r0 * .38, len(p))
        r[0] *= 1.4
        _pipe(G, mat, p, r, seg)
        s.add(p, r, .3)
        return p, r


def _spread(r, n, make, first=None):
    """n points evenly spread out of a cloud of candidates; first: points that must be among them"""
    x = make
    if first is not None and len(first):
        x = np.vstack([first, x])
        got = list(range(len(first)))
    else:
        got = [int(np.argmax(x[:, 1]))]
    D = np.min(np.linalg.norm(x[:, None] - x[got][None], axis=2), 1)
    while len(got) < min(n, len(x)):
        k = int(np.argmax(D * r.uniform(.85, 1, len(D))))
        got.append(k)
        D = np.minimum(D, np.linalg.norm(x - x[k], axis=1))
    return x[got]


def _sticks(G, mat, A, M, B, ra, rb, seg=3):
    TR._sticks(G.bag(mat), A, M, B, ra, rb, seg)


# ---------------------------------------------------------------- sprays: small modelled bunches that are copied
_L6 = ([(0, 0), (.20, .20), (.27, .46), (.17, .78), (0, 1.0)], [(0, 1, 2), (0, 2, 4), (2, 3, 4)])      # half a leaf: (half width, height), triangles
_L4 = ([(0, 0), (.27, .36), (.20, .72), (0, 1.0)], [(0, 1, 2), (0, 2, 3)])
_L2 = ([(0, 0), (.34, .46), (0, 1.0)], [(0, 1, 2)])
_SLIM = ([(0, 0), (.115, .35), (.09, .70), (0, 1.0)], [(0, 1, 2), (0, 2, 3)])
_SLIM2 = ([(0, 0), (.13, .42), (0, 1.0)], [(0, 1, 2)])
_HEART = ([(0, .06), (.30, .0), (.33, .30), (.14, .66), (0, 1.0)], [(0, 1, 2), (0, 2, 3), (0, 3, 4)])
_LOBED = ([(0, .06), (.36, .02), (.22, .28), (.52, .56), (.20, .56), (0, 1.0)], [(0, 1, 2), (2, 3, 4), (0, 2, 4), (0, 4, 5)])


def _spray(shape, n=9, leaf=.42, seed=1, stem=.010, spread=52, roll=38, end=True, droop=.22, fold=.28, mix=.45, pair=False):
    """a twig of length 1 along +y with n leaves to both sides, their faces towards +z; leaf: leaf length as a share of the twig"""
    r = np.random.default_rng(seed)
    out = []
    nup = _unit(np.array([0, .45, 1.0]))
    m = n - 1 if end else n
    for k in range(m):
        u = .16 + .80 * ((k // 2 * 2 if pair else k) + .5) / m
        s = 1 if k % 2 else -1
        a = math.radians(spread * (1 - .35 * u) + r.uniform(-9, 9))
        q = math.radians(r.uniform(-roll, roll))
        d = np.array([s * math.sin(a) * math.cos(q), math.cos(a), math.sin(a) * math.sin(q) + .10])
        f = np.array([-s * math.sin(q) * .5 + r.normal(0, .18), .20, 1.0])
        out.append(TR._leaf(shape, d, f, leaf * r.uniform(.82, 1.12) * (1.08 - .25 * u), (0, u, 0), k % 4, fold, droop, mix, nup))
    if end:
        out.append(TR._leaf(shape, [r.normal(0, .08), 1, .05], [r.normal(0, .3), .1, 1], leaf * .95, (0, .97, 0), 1, fold, droop, mix, nup))
    if stem:
        b = TR._Bag()
        TR._sticks(b, [(0, 0, 0)], [(0, .5, .012)], [(0, 1.0, 0)], stem * 1.5, stem * .6, 3)
        m_ = b.mesh()
        m_.uv = np.full_like(m_.uv, .02)
        out.append(m_)
    return TR._join(out)


def _bare(seed=1, n=7, r0=.012, el=38):
    """a bare twig of length 1 with side twigs, for winter"""
    r = np.random.default_rng(seed)
    A, B = [(0, 0, 0)], [(r.normal(0, .05), 1.0, .06)]
    ra, rb = [r0], [r0 * .35]
    for k in range(n):
        u = .18 + .72 * (k + .5) / n
        a, e = k * _GA + r.uniform(-.4, .4), math.radians(el + r.uniform(-10, 14))
        L = .46 * (1.1 - .6 * u) * r.uniform(.8, 1.2)
        p = np.array([0, u, .03 * math.sin(u * 3)])
        q = p + np.array([math.cos(a) * math.sin(e), math.cos(e), math.sin(a) * math.sin(e)]) * L
        A.append(p), B.append(q), ra.append(r0 * .55), rb.append(r0 * .22)
        if k % 2 == 0:
            m = p + (q - p) * .5
            A.append(m), B.append(m + _unit((q - p) + r.normal(0, .25, 3) * L * 2) * L * .5), ra.append(r0 * .35), rb.append(r0 * .18)
    A, B = np.array(A), np.array(B)
    b = TR._Bag()
    TR._sticks(b, A, (A + B) / 2 + r.normal(0, .012, A.shape), B, np.array(ra), np.array(rb), 3)
    return b.mesh()


def _blossom(seed=1, nf=5, petals=5):
    """a bunch of open five-petalled flowers round the twig's end, about 1 across"""
    r = np.random.default_rng(seed)
    out = []
    sh = ([(0, 0), (.36, .55), (.20, 1.0), (0, .92)], [(0, 1, 2), (0, 2, 3)])
    for d in _ball(r, nf, -.35):
        R = _face(d, r.normal(0, 1, 3))[0]
        c = d * .30
        for k in range(petals):
            a = k * 2 * np.pi / petals + r.uniform(-.1, .1)
            q = R @ np.array([math.cos(a), .42, math.sin(a)])
            out.append(TR._leaf(sh, q, d, .30, c + q * .015, k % 4, -.25, -.1, .5, d))
    return TR._join(out)


# ---------------------------------------------------------------- crowns
def _limbs(G, B, mat, tp, tr, c, rad, n, el, y0, y1, r, thick=.55, reach=.74, seg=8, bend=.10, wob=.05):
    """main limbs from a trunk (points tp, radii tr) into an egg-shaped crown (centre c, half sizes rad); they leave between the heights y0 and y1. Returns their ends"""
    ends = []
    a0 = r.uniform(0, 6.28)
    for k in range(n):
        u = k / max(1, n - 1)
        y = y0 + (y1 - y0) * u ** .9
        j = np.array([np.interp(y, tp[:, 1], tp[:, q]) for q in range(3)])
        a, e = a0 + k * _GA + r.uniform(-.25, .25), math.radians(el[0] + (el[1] - el[0]) * u + r.uniform(-7, 7))
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        L = np.linspace(.05, 2.2, 90) * max(rad)
        q = np.linalg.norm((j + d * L[:, None] - c) / rad, axis=1)
        L = L[np.flatnonzero(q < reach)[-1]] if (q < reach).any() else .5 * max(rad)
        s = np.array([-math.sin(a), 0, math.cos(a)]) * r.uniform(-wob * 2, wob * 2) * L
        p = TR._spline([j, j + d * L * .35 + s, j + d * L * .70 - s * .6 + _UP * bend * .4 * L, j + d * L + _UP * bend * L], max(6, int(L / .45) + 3))
        r0 = float(np.interp(y, tp[:, 1], tr)) * thick * r.uniform(.88, 1.12)
        q = np.linspace(0, 1, len(p))
        w = r0 * np.interp(q, [0, .10, 1], [1.45, 1.0, .30])
        _pipe(G, mat, p, w, seg, rng=r, knob=.05)
        B.add(p, w, .25)
        ends.append(p[-1] + _unit(p[-1] - p[-2]) * .04 * max(rad))
    return np.array(ends).reshape(-1, 3)


def _crown(G, B, bark, twig, c, rad, n, R, ntw, nsp, r, first=None, thick=.05, squash=.80, inner=.45, low=None, seg=6, lo=-.45, tw=.010, bumps=.10, cloud=None, tws=3):
    """n branches grown to points spread through the crown; each opens into ntw twigs, each twig carries nsp sprays. R: (small, big) size of one such bunch in metres.
    Returns the sprays: places on the twigs, directions, tone (0 deep inside .. 1 outside in the sun), number of their bunch, and the bunches' centres"""
    c, rad = np.asarray(c, float), np.asarray(rad, float)
    if cloud is None:
        d = _unit(r.normal(0, 1, (1800, 3)))
        q = r.uniform(inner ** 3, 1, len(d)) ** (1 / 3) * (1 + bumps * np.sin(d[:, 0] * 5 + 1) * np.cos(d[:, 2] * 5) + bumps * .6 * np.sin(d[:, 1] * 7 + d[:, 0] * 3))
        cloud = c + d * q[:, None] * np.maximum(rad - np.mean(R) * .8, rad * .3)
    if low is not None:
        cloud = cloud[cloud[:, 1] > low]
    X = _spread(r, n, cloud, first)
    P = np.vstack(B.P)
    X = X[np.argsort([np.linalg.norm(P - x, axis=1).min() for x in X])]
    A_, M_, B_, ra, rb = [], [], [], [], []
    pos, dr, ids = [], [], []
    for k, x in enumerate(X):
        p, w = B.reach(G, bark, x, thick, seg)
        Rk = r.uniform(*R)
        o = _unit((x - c) / rad * .9 + _UP * .75)
        Q = _face(o, r.normal(0, 1, 3))[0]
        f = _ball(r, ntw, lo) @ Q.T
        f = _unit(f + r.normal(0, .16, f.shape))
        i = np.clip((len(p) * r.uniform(.45, 1, ntw)).astype(int), 1, len(p) - 1)
        a = p[i]
        e = x + f * Rk * [.80, .80 * squash, .80] * r.uniform(.82, 1.1, (ntw, 1))
        m = a * .5 + e * .5 + r.normal(0, .06, a.shape) * Rk - _UP * .05 * Rk
        A_.append(a), M_.append(m), B_.append(e), ra.append(np.minimum(w[i] * .6, tw * 1.5)), rb.append(np.full(ntw, tw * .5))
        g = np.repeat(np.arange(ntw), nsp)
        z = np.tile((np.arange(nsp) + 1) / nsp, ntw)
        z = np.where(z >= 1, 1, np.clip(.25 + .75 * z + r.uniform(-.12, .12, len(z)), .2, .95))[:, None]
        q = np.where(z < .5, a[g] + (m[g] - a[g]) * z * 2, m[g] + (e[g] - m[g]) * (z * 2 - 1))
        t = _unit(e - a)[g]
        s = r.normal(0, 1, t.shape)
        s = _unit(s - t * np.sum(s * t, 1, keepdims=True))
        v = np.where(z >= 1, t * .8 + f[g] * .5, t * .55 + s * .75 + o * .30 + _UP * .15)
        pos.append(q), dr.append(_unit(v)), ids.append(np.full(len(q), k))
    _sticks(G, twig, np.vstack(A_), np.vstack(M_), np.vstack(B_), np.concatenate(ra), np.concatenate(rb), tws)
    pos, dr, ids = np.vstack(pos), np.vstack(dr), np.concatenate(ids)
    out = (pos - c) / rad
    rel = np.sum((pos - X[ids]) * _unit(X[ids] - c + _UP * .6 * np.max(rad)), 1) / np.mean(R)       # how far out of its own bunch
    tone = .36 + .62 * (np.linalg.norm(out, axis=1) - .72) + .15 * out[:, 1] + .24 * rel + .10 * dr[:, 1] + r.normal(0, .10, X.shape[0])[ids] * .8 + r.normal(0, .06, len(pos))
    return pos, dr, tone, ids, X


def _dress(G, r, key, variants, mat, pos, dr, tone, size, ramp, c, col=None, jig=.35, up=.8, vary=.08):
    """puts sprays on their places: growing along dr, leaf faces to the sky and outwards"""
    n = len(pos)
    f = _UP * up + _unit(pos - np.asarray(c)) * .55 + r.normal(0, jig, (n, 3))
    M = _face(dr, f)
    col = _pick(ramp, tone, r, vary) if col is None else col
    j = r.integers(0, len(variants), n)
    z = size * r.uniform(.80, 1.18, n)
    for q, m in enumerate(variants):
        k = j == q
        G.leaf(f"{key}{q}", m, mat, pos[k], M[k], z[k], col[k])


def _sprays(key, k, *a, **kw):
    """k variants of a spray, built once"""
    return _made(("spray", key), lambda: [_spray(*a, seed=q * 7 + 3, **kw) for q in range(k)])[1]


# ---------------------------------------------------------------- 3. the general leafy tree
_KIND = {   # crown centre height, half width, half height (shares of h), trunk radius, first and last limb, limb angles, limbs, bunches
    "round": dict(cy=.61, cw=.37, ch=.375, tr=.027, y0=.26, y1=.62, el=(22, 66), nl=8, n=44, lean=.02),
    "spreading": dict(cy=.60, cw=.56, ch=.34, tr=.038, y0=.20, y1=.46, el=(12, 58), nl=9, n=62, lean=.016),
    "tall": dict(cy=.57, cw=.225, ch=.42, tr=.021, y0=.20, y1=.74, el=(48, 72), nl=11, n=46, lean=.012),
}
_GREEN = ("#12331f", "#2c6a30", "#4f9238", "#84b644", "#b4cf5c")
_FRESH = ("#3a6a2c", "#6fa238", "#9cc84c", "#c6e070")
_FALL = {"o": ("#8a3c18", "#cf6420", "#ef8f2c", "#ffb84a"), "r": ("#6e1a18", "#a82a20", "#d5432a", "#ef7440"), "y": ("#a8741a", "#dba422", "#f8c936", "#ffe06a"), "g": ("#4c6a24", "#84982e", "#b4b83c", "#d8cc58")}


def _broad(G, h, seed, detail, K, bark="wd_bark", twig="wd_twig", roots=6):
    """trunk, limbs, branches and twigs of a leafy tree after the table K; returns the places of its sprays"""
    r = np.random.default_rng(seed * 101 + 7)
    c, rad = np.array([0, K["cy"] * h, 0]), np.array([K["cw"], K["ch"], K["cw"]]) * h * r.uniform(.95, 1.06, 3)
    q = K["lean"] * h
    top = c[1] + rad[1] * .55
    a = r.normal(0, 1, (4, 2)) * q
    dp = .035 * h
    P = [(0, -dp, 0), (0, 0, 0), (a[0, 0] * .4, .12 * h, a[0, 1] * .4), (a[1, 0], .30 * h, a[1, 1]), (a[2, 0], .52 * h, a[2, 1]), (a[3, 0] * .7, top, a[3, 1] * .7)]
    R0 = K["tr"] * h
    w = R0 * np.array([1.2, 1.12, .94, .80, .50, .10])
    rows, seg = ((46, 36), (16, 14), (8, 7))[2 - detail]
    V = _trunk(G, bark, P, w, seg, rows, .85, 5, r, rough=.055, fall=.034 * h, sharp=2.2)
    if detail == 2 and roots:
        _roots(G, bark, R0 * 1.15, roots, R0 * 4.2, r)
    tp = V[:, :-1].mean(1)
    tr = np.linalg.norm(V[:, 0] - tp, axis=1)
    B = _Bones(seed)
    B.add(tp, tr, .75)
    nl, n, ntw, nsp = ((K["nl"], K["n"], 13, 5), (6, 22, 8, 4), (4, 14, 6, 3))[2 - detail]
    ends = _limbs(G, B, bark, tp, tr, c, rad, nl, K["el"], K["y0"] * h, K["y1"] * h, r, seg=(9, 6, 4)[2 - detail])
    k = (h / 9) ** .55
    m = (K["n"] / 44) ** (-.33) * (1 if detail == 2 else 1.22 if detail == 1 else 1.5)
    bunch = np.array([.24, .31]) * min(rad) * m
    pos, dr, tone, ids, X = _crown(G, B, bark, twig, c, rad, n, bunch, ntw, nsp, r, ends if detail else ends[:3], .012 * h, low=c[1] - rad[1] * .86, seg=(7, 5, 3)[2 - detail], tw=.0016 * h * (1 if detail == 2 else 1.5))
    return dict(r=r, c=c, rad=rad, pos=pos, dir=dr, tone=tone, ids=ids, X=X, k=k, bunch=bunch)


def _leafkit(detail, shape="oval"):
    """the spray for a detail step: (key, variants, size against the hero spray)"""
    s = {"oval": (_L6, _L4, _L2), "slim": (_SLIM, _SLIM, _SLIM2), "heart": (_HEART, _HEART, _L2), "lobed": (_LOBED, _LOBED, _L2)}[shape]
    if detail == 2:
        return f"wd_{shape}2_", _sprays((shape, 2), 3, s[0], 10, .40), 1.0
    if detail == 1:
        return f"wd_{shape}1_", _sprays((shape, 1), 2, s[1], 7, .52, stem=0), 1.65
    return f"wd_{shape}0_", _sprays((shape, 0), 2, s[2], 6, .60, stem=0), 2.25


def _season(G, Q, detail, season, base="wd_leaf", shape="oval", size=.42, autumn=("o", "r", "y", "o", "y", "g"), summer=_GREEN, fall="wd_leaf_autumn", flower="wd_bloom", petals=.62, twig="wd_twig"):
    """leaves, blossom or bare twigs on the sprays of a crown"""
    r, k = Q["r"], Q["k"]
    pos, dr, tone, ids, c = Q["pos"], Q["dir"], Q["tone"], Q["ids"], Q["c"]
    key, V, z = _leafkit(detail, shape)
    if season == "winter":
        if detail == 0:
            V, key, z = _made("wd_bare0", lambda: [_bare(q + 1, 3, .022) for q in range(2)])[1], "wd_bare0_", 1.7
        else:
            V, key, z = _made("wd_bare2", lambda: [_bare(q + 1, 7 if detail == 2 else 5, .011) for q in range(3)])[1], f"wd_bare{detail}_", 1.0 if detail == 2 else 1.4
        g = r.random(len(pos)) < .62
        pos, dr = pos[g], dr[g]
        n = len(pos)
        M = _face(_unit(dr + _UP * .35), r.normal(0, 1, (n, 3)))
        j = r.integers(0, len(V), n)
        for q, m in enumerate(V):
            g = j == q
            G.leaf(key + str(q), m, twig, pos[g], M[g], size * k * z * 1.35 * r.uniform(.8, 1.25, int(g.sum())), np.full((int(g.sum()), 3), 1.0) * r.uniform(.75, 1.25, (int(g.sum()), 1)), leaf=False)
        return
    if season == "summer":
        _dress(G, r, key, V, base, pos, dr, tone, size * k * z, _ramp(_LEAVES[base][0], summer), c)
    elif season == "autumn":
        nb = int(ids.max()) + 1
        own = np.array([autumn[int(v)] for v in r.integers(0, len(autumn), nb)])
        ramps = {q: _ramp(_LEAVES[fall][0], _FALL[q]) for q in _FALL}
        col = np.ones((len(pos), 3))
        for q in ramps:
            g = (own[ids] == q) ^ (r.random(len(ids)) < .10) & (q == own[0])
            col[g] = _pick(ramps[q], tone[g], r, .10)
        g = r.random(len(pos)) < .93                               # some have fallen already
        _dress(G, r, key, V, fall, pos[g], dr[g], tone[g], size * k * z, None, c, col[g])
    else:                                                          # spring: blossom with a few young leaves
        g = r.random(len(pos)) < petals
        nf, pt = ((6, 5), (4, 4), (3, 3))[2 - detail]
        F = _made(f"wd_bloom{detail}", lambda: [_blossom(q + 3, nf, pt) for q in range(2)])[1]
        n = int(g.sum())
        p2 = pos[g] + dr[g] * size * k * .22
        ramp = _ramp("#fbdde4", ("#c77f9c", "#efaec4", "#fbd6e0", "#fff6f6")) if flower == "wd_bloom" else _ramp("#fff6ee", ("#b9a8b4", "#ead9d8", "#fff4ea", "#ffffff"))
        j = r.integers(0, 2, n)
        M = _face(dr[g], r.normal(0, 1, (n, 3)))
        col = _pick(ramp, tone[g] + .12, r, .05)
        for q, m in enumerate(F):
            e = j == q
            G.leaf(f"wd_bloom{detail}_{q}", m, flower, p2[e], M[e], size * k * .74 * z ** .85 * r.uniform(.8, 1.2, int(e.sum())), col[e])
        g = ~g
        _dress(G, r, key, V, base, pos[g], dr[g], tone[g] + .1, size * k * z * .72, _ramp(_LEAVES[base][0], _FRESH), c)


def _litter(G, r, rad, n, mat, ramps, size, H=None, at=(0, 0, 0), shape=_L4):
    """fallen leaves lying round the foot, thicker near the trunk"""
    a, q = r.uniform(0, 6.28, n), rad * r.uniform(.02, 1, n) ** .62
    x, z = np.cos(a) * q, np.sin(a) * q
    y = np.zeros(n) if H is None else np.asarray(H(x + at[0], z + at[2]), float) - at[1]
    m = _made("wd_fallen", lambda: TR._leaf(shape, [0, 0, 1], _UP, 1.0, (0, 0, -.5), 0, .22, -.12, .6))[1]
    M = _face(np.stack([r.normal(0, .16, n), np.ones(n), r.normal(0, .16, n)], 1), np.stack([np.cos(a * 7), 0 * a, np.sin(a * 7)], 1))
    col = np.vstack([_pick(ramps[int(k)], [t], r, .12) for k, t in zip(r.integers(0, len(ramps), n), r.uniform(.2, .95, n))])
    G.leaf("wd_fallen", m, mat, np.stack([x, y + .010 + r.uniform(0, .012, n), z], 1), M, size * r.uniform(.75, 1.25, n), col)


def _broadleaf(G, h, seed, kind, season, litter, H, at, detail):
    Q = _broad(G, h, seed, detail, _KIND[kind])
    _season(G, Q, detail, season)
    K = _KIND[kind]
    if litter and season in ("autumn", "spring"):
        m, rp = ("wd_leaf_autumn", [_ramp(_LEAVES["wd_leaf_autumn"][0], _FALL[q]) for q in "oryo"]) if season == "autumn" else ("wd_bloom", [_ramp("#fbdde4", ("#efaec4", "#fff6f6"))])
        _litter(G, Q["r"], Q["rad"][0] * 1.1, int(700 * litter * (h / 9)), m, rp, (.15 if season == "autumn" else .06) * Q["k"], H, at)
    return dict(height=float(Q["c"][1] + Q["rad"][1]), crown=float(Q["rad"][0]), trunk=K["tr"] * h, clear=K["y0"] * h)


def broadleaf(S, at=(0, 0, 0), h=9.0, seed=1, kind="round", season="summer", detail=2, litter=0.0, H=None, node=None, leafnode=None):
    """the general leafy tree. kind: round, spreading (wide old field tree), tall (slim avenue tree). season: summer, spring (pink blossom), autumn (orange, red and yellow mixed), winter (bare, fine twigs).
    litter 0..1: fallen leaves or petals on the ground below (H(x, z): height of uneven ground). leafnode: an existing node at the same place for the leaves only.
    About 220,000 triangles at detail 2, 24,000 at 1, 5,000 at 0. Returns height, crown radius, trunk radius, height of the lowest branches"""
    G = _Grow()
    q = _broadleaf(G, h, seed, kind, season, litter, H, at, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 1. the tall forest pine
def _tuft(n=34, L=.62, w=.020, seed=1, back=.45, el=(16, 78)):
    """end of a pine twig: a short stem with long needles standing round it, about 1 long, growing along +y"""
    r = np.random.default_rng(seed)
    V, N, U, I = [], [], [], []
    for k in range(n):
        u = (k + .5) / n
        a, e = k * _GA, math.radians(el[1] + (el[0] - el[1]) * u ** 1.3 + r.uniform(-9, 9))
        d = np.array([math.cos(a) * math.sin(e), math.cos(e), math.sin(a) * math.sin(e)])
        p = np.array([0, back * u, 0])
        s = _unit(np.cross(d, r.normal(0, 1, 3)))
        l = L * r.uniform(.8, 1.15)
        o = len(V)
        V += [p - s * w, p + s * w, p + d * l * .6 + s * w * .9 - [0, .02, 0], p + d * l - [0, .05 * l, 0]]
        N += [_unit(d + _UP * .5)] * 4
        U += [(k / n, .05), (k / n + .03, .05), (k / n + .03, .6), (k / n, .98)]
        I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    return Mesh(V, I, np.array(N), np.array(U))


def _conem():
    """an open pine cone about 1 long, hanging along -y"""
    p = [(.02, -.98), (.13, -.92), (.17, -.80), (.25, -.79), (.26, -.62), (.35, -.60), (.33, -.42), (.38, -.40), (.32, -.22), (.30, -.20), (.15, -.04), (.03, 0)]
    m = lathe(p, 9)
    a = np.arctan2(m.v[:, 2], m.v[:, 0])
    m.v[:, [0, 2]] *= (1 + .12 * np.cos(a * 5 + m.v[:, 1] * 22))[:, None]
    return Mesh(m.v, m.i).flat()


def _pad(seed=1, n=15):
    """a heap of snow about 1.3 long (z) and 1 wide lying over a tuft: lumpy top, lobes that hang down between the needles"""
    r = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, n + 1)
    p1, p2 = r.uniform(0, 6.28, 2)
    lobe = .5 + .5 * np.sin(a * 4 + p1 + .7 * np.sin(a + p2))
    e = .74 + .38 * lobe + TR._smooth(r, n + 1, 1.2, .07)
    e[-1] = e[0]
    V = []
    for q, y, hang in ((.26, .02, .2), (.44, -.12, 1), (.50, -.03, .9), (.47, .11, .5), (.36, .25, .2), (.19, .33, .05), (.01, .35, 0)):
        k = 1 + (e - 1) * (1 if q > .4 else .6)
        V.append(np.stack([np.cos(a) * q * k, y - .20 * hang * lobe * (q / .5) + .045 * np.sin(a * 2 + p2) * (q / .5), 1.3 * np.sin(a) * q * k + .06 * y], 1))
    b = TR._Bag()
    TR._grid(np.array(V)[:, ::-1], np.zeros((len(V), n + 1, 2)), b)
    m = b.mesh()
    return Mesh(m.v, m.i).outward((0, .08, 0))


def _snowpads(G, r, pos, size, along=None, flat=1.0):
    """heaps of snow lying on the places pos (they sink in a little), stretched along the directions `along`"""
    n = len(pos)
    if not n:
        return
    V = _made("wd_pads", lambda: [_pad(q + 1) for q in range(4)])[1]
    size = np.broadcast_to(size, n)
    j = r.integers(0, 4, n)
    f = r.normal(0, 1, (n, 3)) if along is None else np.asarray(along) + r.normal(0, .25, (n, 3))
    u = np.array([0, 1, 0]) + r.normal(0, .10, (n, 3))
    if along is not None:
        u = u - .35 * np.asarray(along) * [1, 0, 1]
    M = _face(_unit(u), f)
    sc = np.stack([size * r.uniform(.75, 1.2, n), size * r.uniform(.65, 1.05, n) * flat, size * r.uniform(.8, 1.25, n)], 1)
    for q, m in enumerate(V):
        g = j == q
        G.leaf(f"wd_pad{q}", m, "wd_snow", pos[g], M[g], sc[g], None, leaf=False)


_PINE = ("#16352a", "#2b5c3a", "#4f8a48", "#86ab52")


def _pine(G, h, seed, detail, snow, clear, cones):
    r = np.random.default_rng(seed * 97 + 5)
    a = r.normal(0, 1, (4, 2)) * .010 * h
    P = [(0, -.03 * h, 0), (0, 0, 0), (a[0, 0] * .4, .2 * h, a[0, 1] * .4), (a[1, 0], .45 * h, a[1, 1]), (a[2, 0] * 1.2, .75 * h, a[2, 1] * 1.2), (a[3, 0], h * .985, a[3, 1])]
    R0 = .0165 * h
    w = R0 * np.array([1.15, 1.08, .88, .72, .42, .06])
    rows, seg = ((56, 32), (18, 12), (8, 6))[2 - detail]
    V = _trunk(G, "wd_pine", P, w, seg, rows, .75, 5, r, rough=.035, fall=.022 * h, tile=(1.0, 1.25))
    tp = V[:, :-1].mean(1)
    tr = np.linalg.norm(V[:, 0] - tp, axis=1)
    up = int(np.argmax(tp[:, 1] > (clear - .16) * h))
    _sleeve(G, "wd_pine_up", V, max(1, up - (4 if detail == 2 else 1)), len(V), seed, .004 + .0004 * h, (.9, 1.1), 6 if detail == 2 else 2)
    if detail == 2:
        _roots(G, "wd_pine", R0 * 1.05, 5, R0 * 3.6, r)
    at = lambda y: np.array([np.interp(y, tp[:, 1], tp[:, q]) for q in range(3)])
    # dead stubs on the bare part
    for k in range((11, 5, 0)[2 - detail]):
        y = h * r.uniform(.16, clear)
        b, e = r.uniform(0, 6.28), math.radians(r.uniform(-14, 26))
        d = np.array([math.cos(b) * math.cos(e), math.sin(e), math.sin(b) * math.cos(e)])
        L = h * r.uniform(.014, .055)
        s0 = at(y)
        rr = float(np.interp(y, tp[:, 1], tr))
        p = np.stack([s0 + d * (rr * .7), s0 + d * (rr + L * .5) - _UP * .02 * L, s0 + d * (rr + L) - _UP * .08 * L])
        _pipe(G, "wd_deadtwig", p, np.array([1.5, 1.0, .7]) * h * .0022 * r.uniform(.8, 1.3), 6, cap=True)
    # whorls of branches
    nw = (13, 9, 6)[2 - detail]
    tips, dirs, tone, along = [], [], [], []
    A_, M_, B_, ra = [], [], [], []
    cn = []
    for k in range(nw):
        u = k / (nw - 1)
        y = h * (clear + (.965 - clear) * u ** .92)
        nb = max(3, int(round((5.4, 4.5, 3.6)[2 - detail] - 1.6 * u)))
        b0 = r.uniform(0, 6.28)
        for j in range(nb):
            b = b0 + j * 2 * np.pi / nb + r.uniform(-.28, .28)
            L = h * (.215 * (1 - u) ** .75 * (.62 + .38 * min(1, u * 5 + .25)) + .035) * r.uniform(.72, 1.18)
            e = math.radians(-6 + 50 * u + r.uniform(-9, 9))
            d = np.array([math.cos(b) * math.cos(e), math.sin(e), math.sin(b) * math.cos(e)])
            s0 = at(y + r.uniform(-.008, .008) * h)
            sd = np.array([-math.sin(b), 0, math.cos(b)])
            p = TR._spline([s0, s0 + d * L * .4 - _UP * .02 * L + sd * r.uniform(-.05, .05) * L, s0 + d * L * .75 + _UP * .04 * L + sd * r.uniform(-.10, .10) * L, s0 + d * L + _UP * .20 * L + sd * r.uniform(-.12, .12) * L], (8, 5, 4)[2 - detail])
            r0 = min(.0055 * h * (1 - .72 * u) + .0008 * h, float(np.interp(y, tp[:, 1], tr)) * .6)
            w_ = r0 * np.linspace(1, .28, len(p))
            w_[0] *= 1.35
            _pipe(G, "wd_pine_up", p, w_, (6, 4, 3)[2 - detail], (.6, .8))
            # side twigs, each ending in tufts
            m = max(2, int(round((11, 6, 3)[2 - detail] * (L / (.2 * h)) ** .7)))
            uu = np.linspace(.36, 1.0, m)
            q = np.stack([np.interp(uu, np.linspace(0, 1, len(p)), p[:, i]) for i in range(3)], 1)
            sg = np.where(np.arange(m) % 2, 1, -1)[:, None]
            dd = _unit(p[-1] - p[0])
            t = _unit(dd * .75 + sd * sg * (.95 - .55 * uu[:, None]) + _UP * (.30 + .25 * r.random((m, 1))))
            t[-1] = _unit(p[-1] - p[-2] + _UP * .25)
            l = L * .36 * (1.25 - .75 * uu) * r.uniform(.8, 1.2, m)
            l[-1] = L * .06
            E = q + t * l[:, None]
            A_.append(q), M_.append((q + E) / 2 - _UP * .03 * l[:, None]), B_.append(E), ra.append(np.full(m, r0 * .30))
            c = .35 + .35 * u + .25 * (uu - .5) + r.normal(0, .07)
            tips.append(E), dirs.append(t), tone.append(c + .12)
            nt = (4, 2, 1)[2 - detail]
            for i in range(nt):                                    # more tufts along the twig
                z = r.uniform(.25, .95, m)[:, None]
                f = _unit(t + r.normal(0, .62, t.shape) + _UP * .25)
                tips.append(q + (E - q) * z), dirs.append(f), tone.append(c - .10 + .1 * z[:, 0])
            if cones and detail and r.random() < .55:
                i = int(r.integers(0, m))
                cn.append(q[i] + (E[i] - q[i]) * .55)
    tw = (4, 3, 3)[2 - detail]
    A_, M_, B_, ra = np.vstack(A_), np.vstack(M_), np.vstack(B_), np.concatenate(ra)
    _sticks(G, "wd_twig", A_, M_, B_, np.maximum(ra, .0009 * h), ra * .4, tw)
    tips, dirs, tone = np.vstack(tips), np.vstack(dirs), np.concatenate(tone)
    top = at(h * .985)                                             # the leader
    tips, dirs, tone = np.vstack([tips, top + np.array([[0, 0, 0], [0, -.012, 0], [0, -.03, 0]]) * h]), np.vstack([dirs, _UP, [.6, .8, 0], [-.6, .8, .2]]), np.r_[tone, .9, .8, .8]
    nn, ln, wn = ((30, .62, .017), (16, .66, .034), (9, .70, .070))[2 - detail]
    F = _made(f"wd_tuft{detail}", lambda: [_tuft(nn, ln, wn, q + 1) for q in range(2)])[1]
    size = (.40, .60, .95)[2 - detail] * (h / 18) ** .6
    n = len(tips)
    j = r.integers(0, 2, n)
    col = _pick(_ramp(_NEEDLES["wd_needle"][0], _PINE), tone, r, .09)
    if snow:
        col = col * (1 - .25 * snow) + np.array([.9, 1.1, 1.3]) * .16 * snow
    M = _face(dirs, r.normal(0, 1, (n, 3)))
    for q, m in enumerate(F):
        g = j == q
        G.leaf(f"wd_tuft{detail}_{q}", m, "wd_needle", tips[g] - dirs[g] * size * .12, M[g], size * r.uniform(.8, 1.2, int(g.sum())), col[g])
    if cn:
        cn = np.array(cn)
        G.leaf("wd_conem", _made("wd_conem", _conem)[1], "wd_cone", cn, _face(np.stack([r.normal(0, .25, len(cn)), np.ones(len(cn)), r.normal(0, .25, len(cn))], 1), r.normal(0, 1, (len(cn), 3))), .13 * r.uniform(.8, 1.25, len(cn)), np.ones((len(cn), 3)) * r.uniform(.7, 1.3, (len(cn), 1)), leaf=False)
    if snow > 0:
        g = np.flatnonzero(r.random(n) < .60 * snow)
        _snowpads(G, r, tips[g] + dirs[g] * size * .16 + _UP * size * .04, size * (.62 + .50 * snow), dirs[g])
        g = np.flatnonzero(r.random(len(A_)) < .5 * snow)
        _snowpads(G, r, (A_[g] + B_[g]) / 2 + _UP * .02, size * (.35 + .3 * snow), _unit(B_[g] - A_[g]))
        _drift(G, r, R0 * 2.6, snow)
    return dict(height=h, trunk=R0, clear=clear * h, crown=.2 * h, top=tp[-1])


def _drift(G, r, R, snow, H=.16):
    """a low collar of snow round the foot of a tree"""
    n = 26
    a = np.linspace(0, 2 * np.pi, n + 1)
    V = []
    k = 1 + TR._smooth(r, n + 1, 3, .22)
    k[-1] = k[0]
    for q, y in ((1.9, -.25), (1.6, .02), (1.2, .42), (.85, .80), (.5, 1.0), (.2, 1.05)):
        V.append(np.stack([np.cos(a) * R * q * k, np.full(n + 1, y * H * snow * (R / .5) ** .5), np.sin(a) * R * q * k], 1))
    b = TR._Bag()
    TR._grid(np.array(V)[:, ::-1], np.zeros((len(V), n + 1, 2)), b)
    m = b.mesh()
    m = Mesh(m.v, m.i).outward((0, -5, 0))
    G.bag("wd_snow").put(m.v, m.n, m.uv, m.i)


def pine(S, at=(0, 0, 0), h=18.0, seed=1, snow=0.0, clear=.46, cones=True, detail=2, node=None, leafnode=None):
    """tall forest pine: straight bare lower trunk with dead stubs, plated bark that turns foxy orange above, whorls of branches with tufts of long needles, cones. snow 0..1; clear: bare share of the height.
    About 180,000 triangles at detail 2, 23,000 at 1, 3,000 at 0. Returns height, trunk radius, height of the lowest branches, crown radius"""
    G = _Grow()
    q = _pine(G, h, seed, detail, snow, clear, cones)
    G.write(S, at, node, leafnode)
    return {k: v for k, v in q.items() if k != "top"}


# ---------------------------------------------------------------- 2. spruce
def _bough(seed=1, nb=11, k=5, w=.036):
    """one flat drooping spruce branch about 1 long along +z, up = +y: a sagging stem with side twigs to both sides, every twig a feather of needles with a fringe below.
    Returns (needles, wood, snow lying on it)"""
    r = np.random.default_rng(seed)
    ax = lambda t: np.stack([0 * t, .10 * np.sin(np.pi * t * .8) - .30 * t ** 2 + .16 * t ** 5, t * (1 - .06 * t)], -1)
    V, N, U, I = [], [], [], []

    def feather(p, q, sag, wd, m, side=_UP):
        """serrated strip from p to q: needles to both sides and hanging below"""
        t = np.linspace(0, 1, m + 1)[:, None]
        c = p + (q - p) * t - _UP * sag * t ** 2
        d = _unit(q - p)
        s = _unit(np.cross(side, d))
        up = np.cross(d, s)
        L = np.linalg.norm(q - p) / m
        for i in range(m):
            f = 1 - .45 * i / m
            for sg in (-1, 1):                                     # a needle bunch: a triangle that leans forward
                o = len(V)
                V.extend([c[i], c[i + 1], c[i] + (c[i + 1] - c[i]) * 1.25 + s * sg * wd * f - up * wd * .22])
                N.extend([_unit(up * .9 + s * sg * .35)] * 3)
                U.extend([(.1 * i, .12 + .3 * i / m), (.1 * i + .1, .2 + .3 * i / m), (.1 * i + .05, min(.98, .62 + .4 * i / m))])
                I.append((o, o + 1, o + 2) if sg > 0 else (o, o + 2, o + 1))
            o = len(V)                                             # the hanging fringe
            V.extend([c[i], c[i + 1], (c[i] + c[i + 1]) / 2 + d * L * .4 - up * wd * f * 1.5])
            N.extend([_unit(up * .3 + s * .5 * r.choice([-1, 1]))] * 3)
            U.extend([(.1, .02), (.2, .05), (.15, .45)])
            I.append((o, o + 1, o + 2))
        o = len(V)                                                 # the tip
        V.extend([c[-1] - s * wd * .35, c[-1] + s * wd * .35, c[-1] + d * L * .9 - _UP * .01])
        N.extend([up] * 3)
        U.extend([(.4, .7), (.5, .7), (.45, 1.0)])
        I.append((o, o + 1, o + 2))
    A, B = [], []
    for j in range(nb):
        u = .14 + .80 * (j + .5) / nb
        sg = 1 if j % 2 else -1
        p = ax(np.array(u))
        a = math.radians(56 - 14 * u + r.uniform(-7, 7))
        L = (.44 * (1 - u) ** .62 + .07) * (.75 + .25 * min(1, u * 4)) * r.uniform(.86, 1.14)
        q = p + np.array([sg * math.sin(a), -.16 + r.uniform(-.05, .05), math.cos(a)]) * L
        feather(p, q, L * .22, w * (1.25 - .3 * u), k if L > .2 else max(2, k - 1))
        A.append(p), B.append(q - _UP * L * .06)
    m = max(4, k + 2)
    t = np.linspace(.12, 1, m + 1)
    P = ax(t)
    for i in range(m):
        feather(P[i], P[i + 1], 0, w * .95, 1 if k < 4 else 2)
    ndl = Mesh(V, I, np.array(N), np.array(U))
    wood = tube(ax(np.linspace(0, .97, 6)) - [0, .012, 0], np.linspace(.015, .003, 6), 4, caps=False)
    if len(A) and k >= 4:
        b = TR._Bag()
        TR._sticks(b, np.array(A) - [0, .012, 0], (np.array(A) + B) / 2 - [0, .012, 0], np.array(B) - [0, .010, 0], .005, .0015, 3)
        wood = wood + b.mesh()
    # snow: a lumpy tongue along the bough, widest in the middle, lying on the side twigs
    t = np.linspace(.10, .99, 9)
    W = np.interp(t, [.10, .22, .45, .75, .99], [.03, .16, .24, .17, .03]) * (1 + TR._smooth(r, 9, 1.6, .16))
    X = []
    for i, (q, hw) in enumerate(zip(ax(t), W)):
        g = np.linspace(-1, 1, 7)
        lift = (.050 + .012 * math.sin(i * 2.1 + seed)) * np.sqrt(np.maximum(0, 1 - g ** 2)) * (.45 + hw * 2.6) + .012 - .20 * np.abs(g) ** 1.6 * hw
        X.append(np.stack([g * hw * (1 + .12 * np.sin(i * 2.4 + g * 2)), q[1] + lift, np.full(7, q[2])], 1))
    X = np.array(X)
    X[0], X[-1] = X[0].mean(0) - [0, .02, 0], X[-1].mean(0) - [0, .012, 0]
    from kit import sheet
    top = sheet(X, flip=True)
    if top.n[:, 1].mean() < 0:
        top = sheet(X)
    low = Mesh(top.v - [0, .010, 0] - np.abs(top.v[:, :1]) * [0, .02, 0], top.i[:, ::-1])
    return ndl, wood, top + low


_SPRUCE = ("#0f2b26", "#1f4d3a", "#38714a", "#67a05e")


def _spruce(G, h, seed, detail, snow, clear):
    r = np.random.default_rng(seed * 89 + 3)
    a = r.normal(0, 1, (2, 2)) * .006 * h
    R0 = .0165 * h + .02
    P = [(0, -.04 * h - .05, 0), (0, 0, 0), (a[0, 0], .45 * h, a[0, 1]), (a[1, 0], .985 * h, a[1, 1])]
    rows, seg = ((22, 22), (9, 10), (5, 5))[2 - detail]
    V = _trunk(G, "wd_spruce_bark", P, R0 * np.array([1.2, 1.08, .62, .07]), seg, rows, .6, 5, r, rough=.03, fall=.02 * h + .04, tile=(.8, 1.0))
    tp = V[:, :-1].mean(1)
    if detail == 2 and h > 5:
        _roots(G, "wd_spruce_bark", R0 * 1.05, 5, R0 * 3.2, r)
    # whorls: a full ring of boughs per tier, short ones between the tiers
    k = np.clip(h / 12, .25, 1.6) ** .5
    nt = max(5, int(round((18, 12, 9)[2 - detail] * k)))
    nb0, var = ((15, 3), (10, 2), (7, 2))[2 - detail]
    F = _made(f"wd_bough{detail}", lambda: [_bough(q + 1, *((13, 5, .034), (7, 3, .058), (5, 2, .09))[2 - detail]) for q in range(var)])[1]
    at, R, sc, tone = [], [], [], []
    Rm = h * (.215 if h > 6 else .25)
    for j in range(nt):
        u = j / nt
        y = h * (clear + (.965 - clear) * u ** .93)
        for lay in range(2):
            nb = max(4, int(round((nb0 if lay == 0 else nb0 * .7) * (1 - .55 * u))))
            y1 = y + lay * h * (.965 - clear) / nt * .52
            uu = max(0.0, (y1 / h - clear) / (1 - clear))
            L = Rm * ((1 - uu) ** .86 + .035) * (1 if lay == 0 else .74)
            b = r.uniform(0, 6.28) + np.arange(nb) * 2 * np.pi / nb + r.uniform(-.16, .16, nb)
            pit = np.radians(-13 + 44 * uu ** 1.5 + r.uniform(-5, 5, nb))
            pit = np.maximum(pit, np.arcsin(np.clip(.22 - (y1 - .04) / L, -1, .6)))          # the lowest skirts lie on the ground, not in it
            d = np.stack([np.cos(b) * np.cos(pit), np.sin(pit), np.sin(b) * np.cos(pit)], 1)
            f = _unit(np.stack([-np.cos(b) * np.sin(pit), np.cos(pit), -np.sin(b) * np.sin(pit)], 1) + r.normal(0, .10, (nb, 3)))
            z = d
            yy = _unit(f - z * np.sum(f * z, 1, keepdims=True))
            R.append(np.stack([np.cross(yy, z), yy, z], 2))
            c = np.array([np.interp(y1, tp[:, 1], tp[:, q]) for q in (0, 1, 2)])
            at.append(np.tile(c, (nb, 1)) + r.uniform(-.006, .006, (nb, 3)) * h)
            l = L * r.uniform(.86, 1.12, nb)
            wide = (1.0, 1.25, 1.55)[2 - detail] * (1 + .25 * uu)
            sc.append(np.stack([l * wide, l * 1.05, l], 1))
            tone.append(.40 + .30 * uu + .10 * (lay == 0) + r.normal(0, .10, nb))
    at, R, sc, tone = np.vstack(at), np.concatenate(R), np.vstack(sc), np.concatenate(tone)
    top = np.array([a[1, 0], .985 * h, a[1, 1]])                    # the leader: three small boughs standing up
    n = len(at)
    j = r.integers(0, var, n)
    col = _pick(_ramp(_NEEDLES["wd_spruce"][0], _SPRUCE), tone, r, .08)
    cap = r.random(n) < min(1, .35 + .75 * snow) if snow > 0 else np.zeros(n, bool)
    if snow:
        col = col * (1 - .2 * snow) + np.array([.9, 1.1, 1.3]) * .10 * snow
    for q, (nd, wood, sn) in enumerate(F):
        g = j == q
        G.leaf(f"wd_boughn{detail}_{q}", nd, "wd_spruce", at[g], R[g], sc[g], col[g])
        if detail:
            G.leaf(f"wd_boughw{detail}_{q}", wood, "wd_twig", at[g], R[g], sc[g] * [.8, 1, 1], None, leaf=False)
        g = g & cap
        if g.any():
            s = sc[g] * r.uniform(.85, 1.05, (int(g.sum()), 1)) * [1.15, .8 + .9 * snow, 1]
            G.leaf(f"wd_boughs{q}", sn, "wd_snow", at[g] + _UP * .012 * k, R[g], s, None, leaf=False)
    T_ = _made("wd_tuft2t", _tuft, 30, .5, .02, 4, .9, (20, 60))[1]
    c = _pick(_ramp(_NEEDLES["wd_spruce"][0], _SPRUCE), [.75] * 5, r, .05)
    s = .075 * h ** .8
    G.leaf("wd_tuft2t", T_, "wd_spruce", top + np.array([[0, -.3, 0], [0, .25, 0], [0, -.8, 0], [0, -.8, 0], [0, -.8, 0]]) * s, _face([[0, 1, 0], [0, 1, 0], [.8, .8, 0], [-.5, .8, .6], [-.4, .8, -.7]], [1, 0, 0]), s * np.array([.8, .6, .7, .7, .7]), c)
    if snow > 0:
        _snowpads(G, r, np.array([top + _UP * s * .55]), s * .5)
        _drift(G, r, R0 * 2.2, snow)
    return dict(height=h, trunk=R0, crown=Rm, clear=clear * h)


def spruce(S, at=(0, 0, 0), h=12.0, seed=1, snow=0.0, clear=.05, detail=2, node=None, leafnode=None):
    """dense tiered spruce with drooping skirts down to the ground, right for 2 m to 25 m. snow 0..1 lays white tongues on every tier; clear: share of the height without branches at the foot.
    About 155,000 triangles at detail 2, 20,000 at 1, 5,000 at 0. Returns height, trunk radius, crown radius, height of the lowest branches"""
    G = _Grow()
    q = _spruce(G, h, seed, detail, snow, clear)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 4. birch
def _strand(L=1.0, n=14, leaf=.10, shape=_HEART, seed=1, out=.22, r0=.006, spread=62, stem=True, step=5, droop=.2, bare=0, flow=False, hang=.0):
    """a thin twig that leaves its branch along +z and hangs down (-y), L long, with n leaves of the length `leaf`. bare: that many side twigs instead of leaves.
    flow: uv v runs from 0 at the top to .88 at the tip (for materials with root=True, which swing at the free end)"""
    r = np.random.default_rng(seed)
    f = lambda t: np.stack([.03 * L * np.sin(t * 4 + seed), -L * t ** 1.25, out * (1 - (1 - t) ** 3)], -1)
    ms = []
    if stem or bare:
        b = TR._Bag()
        t = np.linspace(0, 1, step + 1)
        P = f(t)
        A, B = list(P[:-1]), list(P[1:])
        ra, rb = list(r0 * (1 - .75 * t[:-1])), list(r0 * (1 - .75 * t[1:]))
        for k in range(bare):
            u = .15 + .8 * (k + .5) / bare
            p, a = f(np.array(u)), k * _GA
            A.append(p), B.append(p + np.array([math.cos(a) * .6, -.75, math.sin(a) * .6]) * min(L * .26, .45) * (1.1 - .6 * u) * r.uniform(.8, 1.2)), ra.append(r0 * .45), rb.append(r0 * .15)
        A, B = np.array(A), np.array(B)
        TR._sticks(b, A, (A + B) / 2, B, np.array(ra), np.array(rb), 3)
        m = b.mesh()
        m.uv = np.stack([np.full(len(m.v), .5), np.clip(-m.v[:, 1] / L, 0, 1) * .88], 1) if flow else np.full_like(m.uv, .02)
        ms.append(m)
    for k in range(n):
        u = .06 + .94 * (k + .5) / n
        p, q = f(np.array(u)), f(np.array(min(1, u + .04)))
        d = _unit(q - f(np.array(u - .04)))
        a = k * 2.2 + r.uniform(-.5, .5)
        s = np.array([math.cos(a), 0, math.sin(a)])
        e = math.radians(spread + r.uniform(-14, 14))
        g = _unit(d * math.cos(e) + s * math.sin(e) - _UP * hang)
        m = TR._leaf(shape, g, s * .8 + _UP * .7 + [0, 0, .4], leaf * r.uniform(.8, 1.15) * (1.1 - .35 * u), p, k % 4, .25, droop, .4, _unit(np.array([0, .5, 1.0])))
        if flow:
            m.uv = np.stack([np.full(len(m.v), (k * .37) % 1), np.clip(-m.v[:, 1] / L, 0, 1.05) * .85], 1)
        ms.append(m)
    return TR._join(ms)


_BIRCH_G = ("#3c6a2a", "#6fa036", "#9cc648", "#cfe07a")
_BIRCH_Y = ("#b87a14", "#e0a41c", "#f8cc34", "#ffe77c")
_BIRCH = {"summer": ("wd_leaf_birch", _BIRCH_G), "spring": ("wd_leaf_birch", _BIRCH_G[1:]), "autumn": ("wd_leaf_birch_a", _BIRCH_Y)}
_BSHARE = {"summer": 1.0, "spring": .72, "autumn": .86}


def _birch(G, h, seed, detail, season, x0=(0, 0), lean=(0, 0), first=True):
    r = np.random.default_rng(seed * 83 + 11)
    a = r.normal(0, 1, (3, 2)) * .012 * h
    lx, lz = np.asarray(lean, float) * h
    off = np.array([x0[0], 0, x0[1]])
    P = np.array([(0, -.035 * h, 0), (0, 0, 0), (a[0, 0] + lx * .10, .25 * h, a[0, 1] + lz * .10), (a[1, 0] + lx * .45, .58 * h, a[1, 1] + lz * .45), (a[2, 0] + lx, .97 * h, a[2, 1] + lz)]) + off
    R0 = .0125 * h
    rows, seg = ((44, 22), (14, 10), (7, 6))[2 - detail]
    V = _trunk(G, "wd_birch", P, R0 * np.array([1.2, 1.1, .82, .50, .08]), seg, rows, .55, 4, r, rough=.03, fall=.022 * h, tile=(.62, .95))
    tp = V[:, :-1].mean(1)
    tr = np.linalg.norm(V[:, 0] - tp, axis=1)
    j = int(np.argmax(tp[:, 1] > .085 * h)) + 2
    _sleeve(G, "wd_birch_foot", V, 0, max(4, j), seed + 5, .008, (.5, .8), 6 if detail == 2 else 1, up=False)
    if detail == 2 and first:
        _roots(G, "wd_birch_foot", R0 * 1.05, 5, R0 * 3.6, r)
    B = _Bones(seed)
    B.add(tp, tr, .80)
    c, rad = np.array([P[3][0], .63 * h, P[3][2]]), np.array([.205, .365, .205]) * h
    n, ntw, nsp, nl = ((34, 7, 3, 12), (17, 5, 3, 7), (10, 4, 2, 4))[2 - detail]
    ends = _limbs(G, B, "wd_birch", tp, tr, c, rad, nl, (40, 72), .27 * h, .86 * h, r, .50, .78, (7, 5, 3)[2 - detail], .02)
    pos, dr, tone, ids, X = _crown(G, B, "wd_twig_b", "wd_twig_b", c, rad, n, np.array([.075, .105]) * h, ntw, nsp, r, ends, .0055 * h, .9, .30, seg=(5, 4, 3)[2 - detail], lo=-.6, tw=.0009 * h * (1, 1.6, 2.4)[2 - detail])
    if season != "winter":                                         # leaves on the rising twigs
        mat, cols = _BIRCH[season]
        F = _sprays(("birch", detail), 2, (_HEART, _L4, _L2)[2 - detail], (9, 6, 5)[2 - detail], (.34, .46, .62)[2 - detail], stem=.008 if detail else 0, spread=58)
        g = r.random(len(pos)) < _BSHARE[season]
        _dress(G, r, f"wd_birchl{detail}_", F, mat, pos[g], dr[g], tone[g] + .06, .032 * h * (1, 1.5, 2.2)[2 - detail], _ramp(_LEAVES[mat][0], cols), c, vary=.10)
    # hanging twigs
    m = (1.5, 1.4, 1.3)[2 - detail]
    g = r.integers(0, len(pos), int(len(pos) * m))
    pos, tone = pos[g], tone[g]
    n = len(pos)
    o = pos - c
    o[:, 1] = 0
    o = _unit(o + r.normal(0, .35, (n, 3)) * [1, 0, 1] * .2 * h)
    size = .080 * h * (1.0, 1.2, 1.4)[2 - detail] * r.uniform(.6, 1.5, n)
    size = np.minimum(size, np.maximum(.2, pos[:, 1] - .16 * h))
    M = _face(np.stack([r.normal(0, .12, n), np.ones(n), r.normal(0, .12, n)], 1), o)
    if season == "winter":
        F = _made(f"wd_birchb{detail}", lambda: [_strand(1, 0, seed=q + 1, r0=(.0075, .012, .02)[2 - detail], step=4, bare=(7, 5, 3)[2 - detail], out=.28) for q in range(2)])[1]
        g = r.random(n) < .8
        for q, f in enumerate(F):
            k = g & (np.arange(n) % 2 == q)
            G.leaf(f"wd_birchb{detail}_{q}", f, "wd_twig_b", pos[k], M[k], size[k], None, leaf=False)
        return dict(c=c, rad=rad, R0=R0, r=r)
    nf, lf = ((11, .15), (8, .22), (7, .28))[2 - detail]
    F = _made(f"wd_birchs{detail}", lambda: [_strand(1, nf, lf, _HEART if detail == 2 else _L4 if detail else _L2, q + 1, .28, (.005, .008, .012)[2 - detail], stem=detail > 0, step=3) for q in range(3)])[1]
    g = r.random(n) < _BSHARE[season]
    col = _pick(_ramp(_LEAVES[mat][0], cols), tone + .10, r, .10)
    for q, f in enumerate(F):
        k = g & (np.arange(n) % 3 == q)
        G.leaf(f"wd_birchs{detail}_{q}", f, mat, pos[k], M[k], size[k], col[k])
    return dict(c=c, rad=rad, R0=R0, r=r)


def birch(S, at=(0, 0, 0), h=12.0, seed=1, season="summer", stems=1, litter=0.0, H=None, detail=2, node=None, leafnode=None):
    """birch: slim chalk-white trunk with dark marks and a rough black foot, thin dark twigs that hang, small leaves. season: summer, spring, autumn (yellow), winter (bare). stems 1..3 from one root.
    litter 0..1: fallen yellow leaves. About 165,000 triangles at detail 2, 36,000 at 1, 3,500 at 0 per stem at detail 2, 20,000 at 1, 3,500 at 0. Returns height, trunk radius, crown radius, height of the lowest branches"""
    G = _Grow()
    r = np.random.default_rng(seed + 400)
    a0 = r.uniform(0, 6.28)
    for k in range(stems):
        a = a0 + k * 2 * np.pi / max(1, stems)
        q = 0 if stems == 1 else .024 * h
        Q = _birch(G, h * (1 - .10 * k), seed + k * 17, detail, season, (math.cos(a) * q, math.sin(a) * q), (0, 0) if stems == 1 else (math.cos(a) * .13, math.sin(a) * .13), k == 0)
    if litter and season == "autumn":
        _litter(G, r, .27 * h, int(650 * litter * h / 12), "wd_leaf_birch_a", [_ramp(_LEAVES["wd_leaf_birch_a"][0], _BIRCH_Y)], .085, H, at, _HEART)
    G.write(S, at, node, leafnode)
    return dict(height=h, trunk=.0125 * h, crown=.21 * h + (.1 * h if stems > 1 else 0), clear=.27 * h)


# ---------------------------------------------------------------- 5. weeping willow
_WIL = {"summer": ("#3f6426", "#6c9836", "#98bf4e", "#c6db80"), "spring": ("#7f9c34", "#a9c648", "#cfe06a", "#e6ee9a"), "autumn": ("#a8781c", "#d9a42a", "#f2c63c", "#ffe486")}


def _willow(G, h, seed, season, low, detail):
    r = np.random.default_rng(seed * 79 + 13)
    a = r.normal(0, 1, (3, 2)) * .016 * h
    R0 = .046 * h
    P = [(0, -.04 * h, 0), (0, 0, 0), (a[0, 0] * .5, .12 * h, a[0, 1] * .5), (a[1, 0], .26 * h, a[1, 1]), (a[2, 0], .52 * h, a[2, 1]), (a[2, 0] * 1.4, .74 * h, a[2, 1] * 1.4)]
    rows, seg = ((44, 40), (16, 14), (7, 7))[2 - detail]
    V = _trunk(G, "wd_bark_grey", P, R0 * np.array([1.25, 1.12, .92, .86, .42, .12]), seg, rows, .8, 6, r, rough=.085, fall=.03 * h)
    if detail == 2:
        _roots(G, "wd_bark_grey", R0 * 1.1, 6, R0 * 3.6, r)
    tp = V[:, :-1].mean(1)
    tr = np.linalg.norm(V[:, 0] - tp, axis=1)
    B = _Bones(seed)
    B.add(tp, tr, .85)
    c, rad = np.array([0, .60 * h, 0]), np.array([.47, .38, .47]) * h
    n, ntw, nsp, nl = ((44, 9, 2, 8), (24, 7, 2, 6), (14, 6, 2, 4))[2 - detail]
    _limbs(G, B, "wd_bark_grey", tp, tr, c, rad, nl, (34, 66), .22 * h, .42 * h, r, .58, .80, (9, 6, 4)[2 - detail], .06)
    d = _ball(r, 700, -.22) + r.normal(0, .05, (700, 3))
    cloud = c + d * rad * r.uniform(.62, .93, 700)[:, None]
    pos, dr, tone, ids, X = _crown(G, B, "wd_bark_grey", "wd_twig", c, rad, n, np.array([.10, .14]) * h, ntw, nsp, r, None, .010 * h, .75, seg=(6, 4, 3)[2 - detail], lo=-.1, tw=.0014 * h * (1, 1.5, 2.2)[2 - detail], cloud=cloud)
    bare = season == "winter"
    # leaves on the crown itself
    if not bare:
        F = _sprays(("slim", detail), 2, (_SLIM, _SLIM, _SLIM2)[2 - detail], (9, 7, 5)[2 - detail], (.42, .52, .7)[2 - detail], stem=.010 if detail == 2 else 0, spread=34)
        kk = ("summer", "spring", "autumn").index(season)
        base = ("#93b84c", "#93b84c", "#e8b838")[kk]
        mat = ("wd_leaf_birch", "wd_leaf_birch", "wd_leaf_birch_a")[kk]
        _dress(G, r, f"wd_slimw{detail}_", F, mat, pos, _unit(dr - _UP * .35), tone, .055 * h * (1, 1.5, 2.2)[2 - detail], _ramp(_LEAVES[mat][0], _WIL[season]), c)
    # the curtains
    ns = (560, 260, 140)[2 - detail]
    if bare:
        ns = int(ns * .7)
    o = pos - c
    w = np.linalg.norm(o[:, [0, 2]] / rad[[0, 2]], axis=1)
    g = r.choice(len(pos), min(ns, len(pos)), replace=False, p=(w + .35) / np.sum(w + .35))
    p, o = pos[g], o[g] * [1, 0, 1]
    o = _unit(o + r.normal(0, .12, o.shape) * [1, 0, 1] * h * .3)
    want = p[:, 1] - low - r.uniform(0, 1, len(p)) ** 2.2 * .42 * h
    want = np.clip(want, .10 * h, .80 * h)
    Ls = np.array([.14, .24, .36, .50, .68]) * h
    i = np.argmin(np.abs(np.log(want[:, None] / Ls[None])), 1)
    kd = (h / 10) ** .3
    col = np.ones((len(p), 3)) if bare else _pick(_ramp("#e8b838" if season == "autumn" else "#93b84c", _WIL[season]), tone[g] + r.normal(0, .12, len(p)) + .12, r, .08)
    M = _face(np.stack([r.normal(0, .035, len(p)), np.ones(len(p)), r.normal(0, .035, len(p))], 1), o)
    per, lf = ((12.5, .165), (7, .27), (4, .44))[2 - detail]
    for q, L in enumerate(Ls):
        k = i == q
        if not k.any():
            continue
        if bare:
            m = _made(("wd_willowb", detail, q, round(h, 2)), _strand, L, 0, seed=q + 3, out=.05 * h, r0=.010 * kd * (1, 1.4, 2.2)[2 - detail], step=6, bare=max(3, int(L * 2.2)), flow=True)[1]
            G.leaf(f"wd_willowb{detail}{q}_{h:.2f}", m, "wd_twig", p[k], M[k], want[k] / L, None, leaf=False)
        else:
            m = _made(("wd_willows", detail, q, round(h, 2)), _strand, L, max(5, int(L * per / kd)), lf * kd, (_SLIM, _SLIM2, _SLIM2)[2 - detail], q + 3, .05 * h, .006 * kd, 30, detail > 0, 6, .15, flow=True, hang=.25)[1]
            G.leaf(f"wd_willows{detail}{q}_{h:.2f}", m, "wd_willow_a" if season == "autumn" else "wd_willow", p[k], M[k], want[k] / L, col[k])
    return dict(height=float(c[1] + rad[1]), trunk=R0, crown=float(rad[0]), clear=.22 * h, low=low)


def willow(S, at=(0, 0, 0), h=10.0, seed=1, season="summer", low=.7, detail=2, node=None, leafnode=None):
    """weeping willow: short thick furrowed trunk, arching limbs, curtains of long leafy strands that end about `low` metres above the ground and swing in the wind. season: summer, spring, autumn, winter (bare strands).
    About 230,000 triangles at detail 2, 50,000 at 1, 9,000 at 0. Returns height, trunk radius, crown radius, height of the fork"""
    G = _Grow()
    q = _willow(G, h, seed, season, low, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 6. cypress
def _plume(n=5, k=5, seed=1, wd=.15):
    """a bunch of upright flat scaly sprays like small flames, about 1 tall, growing along +y, faces to +z"""
    r = np.random.default_rng(seed)
    V, N, U, I = [], [], [], []
    for j in range(n):
        a = (j - (n - 1) / 2) * .34 + r.uniform(-.07, .07)
        L = (1 - .11 * abs(j - (n - 1) / 2)) * r.uniform(.85, 1.1)
        b = r.uniform(-.7, .7)
        s = np.array([math.cos(b), 0, math.sin(b)])
        t = np.linspace(0, 1, k + 1)
        c = np.stack([np.sin(a) * t * L * (1 - .30 * t), L * t, .10 * np.sin(t * 3) + .16 * t * (j % 2)], 1)
        w = wd * np.array([math.sin(math.pi * min(1, .16 + .84 * q) ** .8) + .10 for q in t])
        nn = _unit(np.array([math.sin(a) * .5, .35, 1.0]))
        for i in range(k):
            o = len(V)
            V.extend([c[i], c[i + 1], c[i] + (c[i + 1] - c[i]) * 1.35 + s * w[i], c[i] + (c[i + 1] - c[i]) * 1.35 - s * w[i]])
            N.extend([nn, nn, _unit(nn + s * .5), _unit(nn - s * .5)])
            v = t[i]
            U.extend([(.2 * j, .08 + .5 * v), (.2 * j + .1, .2 + .5 * v), (.2 * j, min(.98, .45 + .55 * v)), (.2 * j, min(.98, .45 + .55 * v))])
            I.extend([(o, o + 1, o + 2), (o, o + 3, o + 1)])
    return Mesh(V, I, np.array(N), np.array(U))


_CYP = ("#14301f", "#274c2a", "#456f35", "#75984a")


def _cypress(G, h, seed, slim, detail):
    r = np.random.default_rng(seed * 73 + 17)
    R0, Rm = .016 * h, .076 * h * slim
    rows, seg = ((18, 24), (9, 10), (5, 6))[2 - detail]
    _trunk(G, "wd_spruce_bark", [(0, -.03 * h, 0), (0, 0, 0), (0, .06 * h, 0), (0, .5 * h, 0)], R0 * np.array([1.2, 1.1, .9, .5]), seg, rows, .8, 5, r, rough=.06, fall=.022 * h, tile=(.7, .9))
    if detail == 2:
        _roots(G, "wd_spruce_bark", R0 * 1.05, 5, R0 * 2.6, r)
    ph = r.uniform(0, 6.28, 6)
    bend = r.normal(0, .010, 2) * h
    u0 = .055

    def R(u, a):
        f = np.interp(u, [u0, .09, .16, .30, .45, .62, .78, .90, .97, 1], [.42, .72, .92, 1.0, .92, .70, .40, .17, .050, .01])
        f = f * (1 + .10 * np.sin(a * 3 + ph[0] + u * 5) + .07 * np.sin(a * 5 + ph[1] - u * 8) + .05 * np.sin(a * 8 + ph[2] + u * 11))
        return Rm * f * (1 + .06 * np.sin(u * 21 + ph[3] + 2 * np.sin(a + ph[4])))
    mid = lambda u: np.stack([bend[0] * np.sin(u * 2.6), u * h, bend[1] * np.sin(u * 2.1)], -1)
    us = np.linspace(u0 - .004, .985, (22, 12, 8)[2 - detail])
    a = np.linspace(0, 2 * np.pi, (21, 13, 9)[2 - detail])
    A, Z = np.meshgrid(a, us)
    q = R(Z, A) * .80
    q[0] *= .25
    V = mid(us)[:, None] + np.stack([np.cos(A) * q, 0 * A, np.sin(A) * q], 2)
    b = TR._Bag()
    TR._grid(V[:, ::-1], np.stack([A, Z], 2), b)
    m = b.mesh()
    G.bag("wd_cyp_core").put(m.v, m.n, m.uv, m.i)
    n = int((2300, 760, 220)[2 - detail] * (h / 12) ** .7 * slim ** .5)
    # even over the surface: height by area
    t = np.linspace(u0, .985, 400)
    w = np.cumsum(R(t, 0) + .012 * h)
    u = np.interp((np.arange(n) + .5) / n, w / w[-1], t)
    a = np.arange(n) * _GA + r.uniform(-.2, .2, n)
    q = R(u, a)
    dep = r.uniform(.78, 1.0, n)
    o = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    p = mid(u) + o * (q * dep)[:, None]
    size = h * (.058, .090, .140)[2 - detail] * (.62 + .5 * np.clip(q / Rm, 0, 1)) * r.uniform(.75, 1.25, n)
    p[:, 1] -= size * .30
    d = _unit(_UP + (o * r.uniform(.05, .34, n)[:, None] + r.normal(0, .06, (n, 3))) * np.interp(u, [.6, .95], [1, .15])[:, None])
    size = np.stack([size * np.interp(u, [.75, .98], [1, .42]), size * np.interp(u, [.85, .98], [1, 1.15]), size * np.interp(u, [.75, .98], [1, .42])], 1)
    F = _made(f"wd_plume{detail}", lambda: [_plume(*((5, 5), (4, 3), (3, 2))[2 - detail], q + 1, (.13, .17, .24)[2 - detail]) for q in range(2)])[1]
    lob = (q / (Rm * np.interp(u, [u0, .09, .16, .30, .45, .62, .78, .90, .97, 1], [.42, .72, .92, 1.0, .92, .70, .40, .17, .050, .01])) - 1) * 1.6      # ridges light, hollows dark
    col = _pick(_ramp(_NEEDLES["wd_cypress"][0], _CYP), .40 + 1.3 * (dep - .9) + lob + .18 * (u - .4) + r.normal(0, .08, n), r, .08)
    M = _face(d, o + r.normal(0, .30, (n, 3)))
    for k, f in enumerate(F):
        g = np.arange(n) % 2 == k
        G.leaf(f"wd_plume{detail}_{k}", f, "wd_cypress", p[g], M[g], size[g], col[g])
    return dict(height=h, trunk=R0, crown=Rm)


def cypress(S, at=(0, 0, 0), h=12.0, seed=1, slim=1.0, detail=2, node=None, leafnode=None):
    """tall slim dark cypress, flame shaped, dense scaly foliage in upright tongues, a short bare foot. slim: width factor.
    About 120,000 triangles at detail 2, 19,000 at 1, 3,000 at 0. Returns height, trunk radius, crown radius"""
    G = _Grow()
    q = _cypress(G, h, seed, slim, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 7. orchard trees
_ORCH = dict(cy=.62, cw=.47, ch=.345, tr=.032, y0=.23, y1=.44, el=(26, 64), nl=7, n=36, lean=.022)


def _applem(k=12):
    """an apple of radius 1 round the origin with the hollow at its stalk"""
    return lathe([(.05, -.80), (.22, -.90), (.50, -.86), (.80, -.56), (.98, -.08), (1.0, .28), (.84, .70), (.52, .92), (.24, .90), (.06, .70)], k)


def _fruits(G, r, fruit, pos, dr, tone, c, k, detail):
    """hangs fruit from the outer twigs on their own stalks"""
    n, R, mat, base = {"apple": (105, .054, "wd_apple", "#cf3326"), "orange": (105, .052, "wd_orange", "#f08a1c"), "cherry": (170, .019, "wd_cherry", "#b3142c")}[fruit]
    n = int(n * (1, .6, .35)[2 - detail])
    R = R * k * (1, 1.25, 1.7)[2 - detail]
    o = _unit(pos - c)
    g = np.flatnonzero((tone > .30) & (o[:, 1] < .72))
    g = r.choice(g, min(n, len(g)), replace=False)
    a = pos[g] + dr[g] * .10 * k
    b = a + o[g] * [1, .2, 1] * r.uniform(.08, .20, (len(g), 1)) * k - _UP * (R * 2.4 + r.uniform(.02, .07, (len(g), 1)) * k)
    if fruit == "cherry":                                          # two or three on long stalks
        m = r.integers(2, 4, len(g))
        a, b = np.repeat(a, m, 0), np.repeat(b, m, 0) + r.normal(0, R * 1.5, (int(m.sum()), 3)) * [1, .6, 1] - _UP * .03 * k
    if detail:
        _sticks(G, "wd_stem", a, (a + b) / 2 + [0, .01, 0], b + _UP * R * .75, .0032 * k, .0022 * k, 3)
    N = len(b)
    pal = {"apple": ("#9a1c1c", "#c92a22", "#d83a2a", "#e6863c"), "orange": ("#dd6c10", "#f08a1c", "#f9a83a"), "cherry": ("#7a0c20", "#b3142c", "#d8303c")}[fruit]
    m = _made(f"wd_{fruit}{detail}", lambda: _applem((14, 9, 6)[2 - detail]) if fruit == "apple" else sphere(1, (14, 9, 6)[2 - detail], (9, 6, 4)[2 - detail], .97))[1]
    G.leaf(f"wd_{fruit}{detail}", m, mat, b, _face(np.stack([r.normal(0, .22, N), np.ones(N), r.normal(0, .22, N)], 1), r.normal(0, 1, (N, 3))), R * r.uniform(.82, 1.15, N), _pick(_ramp(base, pal), r.random(N), r, .05))


def _fruit_tree(G, h, seed, fruit, blossom, season, litter, H, at, detail):
    Q = _broad(G, h, seed + 50, detail, _ORCH, "wd_bark_grey", roots=5)
    if fruit == "orange":
        _season(G, Q, detail, "spring" if blossom else season, "wd_leaf_fruit", summer=("#143a22", "#23602c", "#3f8a38", "#74ad4a"), flower="wd_bloom_w", petals=.35)
    else:
        _season(G, Q, detail, "spring" if blossom else season, "wd_leaf_fruit", summer=("#1c4424", "#38752f", "#5f9f3e", "#97c257"), flower="wd_bloom_w" if fruit != "cherry" else "wd_bloom", petals=.66)
    if fruit and not blossom and season in ("summer", "autumn"):
        _fruits(G, Q["r"], fruit, Q["pos"], Q["dir"], Q["tone"], Q["c"], (h / 4.5) ** .5, detail)
    if litter:
        m, rp, z = ("wd_bloom_w", [_ramp("#fff6ee", ("#ead9d8", "#ffffff"))], .035) if blossom or season == "spring" else ("wd_leaf_autumn", [_ramp(_LEAVES["wd_leaf_autumn"][0], _FALL[q]) for q in "ogy"], .085)
        _litter(G, Q["r"], Q["rad"][0] * 1.1, int(420 * litter), m, rp, z, H, at)
    return dict(height=float(Q["c"][1] + Q["rad"][1]), crown=float(Q["rad"][0]), trunk=_ORCH["tr"] * h, clear=_ORCH["y0"] * h)


def fruit_tree(S, at=(0, 0, 0), h=4.5, seed=1, fruit="apple", blossom=False, season="summer", litter=0.0, H=None, detail=2, node=None, leafnode=None):
    """small orchard tree with a short trunk and a wide low crown. fruit: apple, orange, cherry or None, real round fruit on stalks; blossom=True: white blossom and young leaves instead of fruit; season as for broadleaf.
    litter 0..1: petals or windfall leaves below. The fruit rides on leafnode. About 210,000 triangles at detail 2, 35,000 at 1, 8,500 at 0. Returns height, crown radius, trunk radius, height of the lowest branches"""
    G = _Grow()
    q = _fruit_tree(G, h, seed, fruit, blossom, season, litter, H, at, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 8. olive
_OLIVE = ("#36482c", "#647c4a", "#93a872", "#c6d2a8")


def _olive(G, h, seed, fruit, detail):
    r = np.random.default_rng(seed * 71 + 19)
    R0 = .078 * h
    c, rad = np.array([0, .665 * h, 0]), np.array([.46, .315, .46]) * h
    B = _Bones(seed)
    ns = (4, 3, 2)[2 - detail]
    a0, tw = r.uniform(0, 6.28), r.choice([-1, 1]) * r.uniform(1.7, 2.6)
    lean = r.normal(0, .05, 2) * h
    ends = []
    for k in range(ns):
        a = a0 + k * 2 * np.pi / ns
        hf = h * r.uniform(.30, .40)
        ys = np.array([-.05 * h, 0, .10 * h, .20 * h, hf * .82, hf])
        ang = a + tw * ys / h * 3 + r.uniform(-.15, .15, 6)
        off = R0 * np.array([.62, .58, .42, .40, .50, .72])
        q = _unit(np.array([math.cos(ang[-1]), 0, math.sin(ang[-1])]))
        el = math.radians(r.uniform(38, 62))
        L = .34 * h
        P = np.vstack([np.stack([np.cos(ang) * off + lean[0] * np.maximum(ys / h, 0) ** 1.2, ys, np.sin(ang) * off + lean[1] * np.maximum(ys / h, 0) ** 1.2], 1)])
        d = q * math.cos(el) + _UP * math.sin(el)
        s = np.array([-q[2], 0, q[0]]) * r.uniform(-.12, .12) * h
        P = np.vstack([P, P[-1] + d * L * .5 + s, P[-1] + d * L + _UP * .02 * h])
        w = R0 * np.array([.88, .82, .62, .56, .46, .40, .24, .12]) * r.uniform(.88, 1.12)
        rows, seg = ((44, 22), (14, 9), (7, 6))[2 - detail]
        V = _trunk(G, "wd_bark_grey", P, w, seg, rows, .55, 3, r, rough=.17, fall=.035 * h, tile=(.55, .8), twist=tw * .05 / h * 5)
        p = V[:, :-1].mean(1)
        rr = np.linalg.norm(V[:, 0] - p, axis=1)
        B.add(p, rr, .55)
        ends.append(p[-1])
        for i in range((3, 2, 1)[2 - detail]):                     # knots and healed scars
            j = int(np.argmin(np.abs(p[:, 1] - r.uniform(.12, .32) * h)))
            b = r.uniform(0, 6.28)
            G.mesh(sphere(1, 9, 6, 1.0), "wd_bark_grey", p[j] + np.array([math.cos(b), 0, math.sin(b)]) * rr[j] * .80, (0, 0, 0), rr[j] * np.array([.40, .55, .40]) * r.uniform(.7, 1.1))
    if detail == 2:
        _roots(G, "wd_bark_grey", R0 * 1.25, 7, R0 * 2.6, r, H0=.35)
    n, ntw, nsp = ((40, 12, 5), (20, 8, 4), (11, 6, 3))[2 - detail]
    pos, dr, tone, ids, X = _crown(G, B, "wd_bark_grey", "wd_twig", c, rad, n, np.array([.075, .105]) * h, ntw, nsp, r, np.array(ends), .012 * h, .85, .40, low=.36 * h, seg=(6, 4, 3)[2 - detail], tw=.0018 * h * (1, 1.5, 2)[2 - detail], bumps=.16)
    k = (h / 5) ** .5
    F = _sprays(("olive", detail), 3, (_SLIM, _SLIM, _SLIM2)[2 - detail], (12, 8, 6)[2 - detail], (.36, .46, .62)[2 - detail], stem=.008 if detail else 0, spread=42, pair=True, roll=60)
    _dress(G, r, f"wd_olive{detail}_", F, "wd_leaf_olive", pos, dr, tone + .04, .30 * k * (1, 1.5, 2.3)[2 - detail], _ramp(_LEAVES["wd_leaf_olive"][0], _OLIVE), c, vary=.13, jig=.6)
    if fruit and detail:
        g = r.choice(np.flatnonzero(tone > .3), 130 if detail == 2 else 50, replace=False)
        p = pos[g] + dr[g] * .12 * k - _UP * .03
        m = _made("wd_olivem", sphere, 1, 7, 5, 1.35)[1]
        G.leaf("wd_olivem", m, "wd_olivefruit", p, _face(r.normal(0, .3, (len(g), 3)) + _UP, r.normal(0, 1, (len(g), 3))), .015 * k * r.uniform(.8, 1.2, len(g)), _pick(_ramp("#4a4a3a", ("#2a2230", "#4a4a3a", "#7f8c3c")), r.random(len(g)), r, .05))
    return dict(height=float(c[1] + rad[1]), trunk=R0 * 1.5, crown=float(rad[0]), clear=.32 * h)



def olive(S, at=(0, 0, 0), h=5.0, seed=1, fruit=True, detail=2, node=None, leafnode=None):
    """old olive tree: a thick trunk of several stems twisted round each other with hollows between, a loose crown of narrow silvery leaves, small dark olives.
    About 170,000 triangles at detail 2, 36,000 at 1, 4,000 at 0. Returns height, crown radius, trunk radius, height of the lowest branches"""
    G = _Grow()
    q = _olive(G, h, seed, fruit, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 9. dead wood
def _turned(G, yaw):
    """the collected thing turned round y"""
    if not yaw:
        return G
    q = _Grow()
    q.stamp(G, (0, 0, 0), yaw)
    return q


def _moss(G, V, field, mat="wd_moss", tile=1.0):
    """moss (or left-over bark) on a trunk skin V (rows x columns): field (same shape, metres) = how thick it lies; where it falls below 0 it dives into the wood and ends"""
    R, C = V.shape[:2]
    c = V[:, :-1].mean(1, keepdims=True)
    d = V - c
    q = np.linalg.norm(d, axis=2, keepdims=True)
    field = np.asarray(field, float).copy()
    field[:, -1] = field[:, 0]
    X = V + d / (q + 1e-9) * field[..., None]
    X[:, -1] = X[:, 0]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c[:, 0], axis=0), axis=1))]
    a = np.linspace(0, 1, C)
    t = TR._Bag()
    TR._grid(X, np.stack([np.broadcast_to(a * max(1, round(2 * np.pi * float(np.median(q)) / tile)) * .8, field.shape), np.broadcast_to(L[:, None] / tile * .8, field.shape)], 2), t)
    I = t.I[0]
    I = I[(field.ravel()[I] > 0).any(1)]
    if len(I):
        G.bag(mat).put(t.V[0], t.N[0], t.U[0], I)


def _field(r, shape, sr=3.0, sc=3.0):
    """smooth random field -1..1 over rows x columns (columns close round the trunk)"""
    m = max(3, int(shape[1] / sc))
    g = np.stack([TR._smooth(r, shape[0], sr) for _ in range(m)], 1)
    g = np.concatenate([g, g[:, :1]], 1)
    x = np.linspace(0, m, shape[1])
    k = np.minimum(x.astype(int), m - 1)
    f = x - k
    f = f * f * (3 - 2 * f)
    return g[:, k] * (1 - f) + g[:, k + 1] * f


def _ringface(G, P, up, mat="wd_rings", dome=0.0):
    """closes the open end of a trunk with its cut face: P = closed ring of points, up = outward direction; the year rings follow the outline"""
    P = np.asarray(P)[:-1]
    n = len(P)
    c = P.mean(0)
    up = _unit(up)
    x = _unit(P[0] - c - up * ((P[0] - c) @ up))
    y = np.cross(up, x)
    a = np.arctan2((P - c) @ y, (P - c) @ x)
    V, U = [], []
    for k, q in enumerate((1.0, .66, .33)):
        V.append(c + (P - c) * q + up * dome * (1 - q * q))
        U.append(np.stack([.5 + np.cos(a) * .485 * q, .5 + np.sin(a) * .485 * q], 1))
    V, U = np.vstack(V + [[c + up * dome]]), np.vstack(U + [[[.5, .5]]])
    I = []
    for k in range(2):
        for j in range(n):
            i = (j + 1) % n
            I += [[k * n + j, k * n + i, (k + 1) * n + i], [k * n + j, (k + 1) * n + i, (k + 1) * n + j]]
    I += [[2 * n + j, 2 * n + (j + 1) % n, 3 * n] for j in range(n)]
    I = np.array(I)
    e = np.cross(V[I[0, 1]] - V[I[0, 0]], V[I[0, 2]] - V[I[0, 0]])
    G.bag(mat).put(V, np.tile(up, (len(V), 1)), U, I if e @ up > 0 else I[:, ::-1])


def _torn(G, P, d, L, r, mat="wd_dead", inner="wd_rings"):
    """a broken end: long splinters standing on the open ring P (closed, last = first), pointing along d, up to L long; paler wood inside"""
    P = np.asarray(P)[:-1]
    n = len(P)
    c, d = P.mean(0), _unit(d)
    h = np.abs(TR._smooth(r, n, 2.2)) * .7 + r.uniform(0, .45, n) * (np.arange(n) % 2 * .8 + .2)
    side = P - c
    tilt = np.clip(side @ _unit(np.cross(d, r.normal(0, 1, 3))) / (np.linalg.norm(side, axis=1).mean() + 1e-9), -1, 1)
    h = L * np.clip(h + .32 * tilt + .20, .05, 1.2)
    A = P
    B = c + side * .84 + d * h[:, None]
    C = c + side * .45 + d * (h * .55)[:, None] - d * L * .06
    D = np.tile(c + d * L * .06, (n, 1))
    for X, Y, m, uv in ((A, B, mat, 0), (B, C, inner, 1), (C, D, inner, 1)):
        V = np.concatenate([X, Y])
        I = []
        for j in range(n):
            i = (j + 1) % n
            I += [[j, i, n + i], [j, n + i, n + j]]
        U = np.stack([np.r_[np.arange(n), np.arange(n)] / n * 1.0, np.r_[np.zeros(n), np.full(n, .25)]], 1) if not uv else .5 + np.stack([(V - c) @ _unit(side[0]), (V - c) @ np.cross(d, _unit(side[0]))], 1) / (2.3 * np.linalg.norm(side, axis=1).max())
        q = Mesh(V, I, uv=U)
        f = np.cross(V[I[0][1]] - V[I[0][0]], V[I[0][2]] - V[I[0][0]])
        want = side[0] if not uv else d
        s = np.sum([np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]) @ (V[t].mean(0) - c - d * ((V[t].mean(0) - c) @ d) if not uv else d) for t in I])
        if s < 0:
            q = Mesh(V, np.array(I)[:, ::-1], uv=U)
        q = q.flat()
        G.bag(m).put(q.v, q.n, q.uv, q.i)


def _hollow(G, mat, V, j, k, a, b, depth, r, rim=None):
    """cuts an oval hole (half sizes a across, b up) into the trunk skin V (the piece put last into the bag `mat`), with a swollen lip round it and a dark inside"""
    bag = G.bag(mat)
    R, C = V.shape[:2]
    c0 = V[:, :-1].mean(1)
    t = _unit(c0[min(j + 1, R - 1)] - c0[max(j - 1, 0)])
    p = V[j, k]
    n = _unit((p - c0[j]) - t * ((p - c0[j]) @ t))
    s = np.cross(t, n)
    X = V.reshape(-1, 3) - p
    u, v, w = X @ s / a, X @ t / b, X @ n
    off = bag.o - R * C
    I = bag.I[-1] - off
    keep = ~(((u[I] ** 2 + v[I] ** 2) < 1.0).any(1) & (w[I] > -1.2 * a).all(1))
    bag.I[-1] = I[keep] + off
    far = (u ** 2 + v ** 2 < 6) & (w > -1.5 * a)                    # the skin near the hole, to lay the lip on it
    Q = np.stack([u, v], 1)[far]
    W = w[far]
    th = np.linspace(0, 2 * np.pi, 25)
    wob = 1 + TR._smooth(r, 25, 3, .10)
    wob[-1] = wob[0]
    ring = []
    for q, z in zip(th, wob):
        e = np.array([math.cos(q), math.sin(q)]) * 1.12 * z
        d = np.linalg.norm(Q - e, axis=1)
        i = np.argsort(d)[:4]
        g = 1 / (d[i] + .05)
        ring.append(p + s * e[0] * a + t * e[1] * b + n * (np.sum(W[i] * g) / g.sum()))
    ring = np.array(ring)
    ring[-1] = ring[0]
    lip = a * .34 * (1 + TR._smooth(r, 25, 2, .22))
    lip[-1] = lip[0]
    _pipe(G, rim or mat, np.vstack([ring, ring[1:2]]), np.r_[lip, lip[1]], 8, (.4, .7))
    m = ring[:-1].mean(0)
    g = []
    for z, q in ((0, 1.02), (.35, .98), (.70, .80), (.92, .48), (1.0, .02)):
        g.append(m + (ring - m) * q - n * depth * z)
    g = np.array(g)
    b_ = TR._Bag()
    TR._grid(g, np.zeros((*g.shape[:2], 2)), b_)
    q = b_.mesh()
    q = Mesh(q.v, q.i, -q.n) if np.sum(np.cross(q.v[q.i[:, 1]] - q.v[q.i[:, 0]], q.v[q.i[:, 2]] - q.v[q.i[:, 0]]) @ n) > 0 else Mesh(q.v, q.i[:, ::-1], -q.n)
    G.bag("wd_hollow").put(q.v, q.n, np.zeros((len(q.v), 2)), q.i)
    return m, n


def _flap(G, mat, V, j0, j1, k0, k1, r, out=.12):
    """a strip of bark over the rows j0..j1 and columns k0..k1 of a trunk skin, still fast at the top (j1) and curling away below"""
    X = V[j0:j1, k0:k1].copy()
    c = V[j0:j1, :-1].mean(1, keepdims=True)
    o = _unit(X - c)
    M, N = X.shape[:2]
    t = np.linspace(1, 0, M)[:, None, None]
    e = np.abs(np.linspace(-1, 1, N))[None, :, None]
    X = X + o * (.010 + out * t ** 2.4 * (1 + .5 * e ** 2)) + _UP * out * .55 * t ** 5
    X[0] += _UP * (r.uniform(0, .5, N)[:, None] * np.linalg.norm(X[1] - X[0], axis=1).mean())
    from kit import sheet
    m = sheet(X)
    m.uv = np.stack([np.tile(np.linspace(0, N * .08, N), M), np.repeat(np.linspace(0, M * .10, M), N)], 1)
    f = np.sum(m.n.reshape(M, N, 3) * o) > 0
    if not f:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    G.bag(mat).put(m.v, m.n, m.uv, m.i)
    G.bag("wd_fibre").put(m.v - o.reshape(-1, 3) * .012, -m.n, m.uv, m.i[:, ::-1])


def _dead_tree(G, h, seed, detail, hole):
    r = np.random.default_rng(seed * 67 + 23)
    R0 = .040 * h
    a = r.normal(0, 1, (3, 2)) * .022 * h
    top = h * r.uniform(.70, .78)
    P = [(0, -.04 * h, 0), (0, 0, 0), (a[0, 0] * .5, .2 * h, a[0, 1] * .5), (a[1, 0], .45 * h, a[1, 1]), (a[2, 0], top, a[2, 1])]
    rows, seg = ((58, 40), (18, 14), (8, 7))[2 - detail]
    V = _trunk(G, "wd_dead", P, R0 * np.array([1.2, 1.1, .86, .70, .46]), seg, rows, .9, 6, r, rough=.075, fall=.035 * h, tile=(.7, 1.1), twist=.012)
    tp = V[:, :-1].mean(1)
    tr = np.linalg.norm(V[:, 0] - tp, axis=1)
    out = dict(height=top + .10 * h, trunk=R0)
    if hole and detail == 2:                                       # it looks towards +z
        j = int(np.argmin(np.abs(tp[:, 1] - .30 * h)))
        k = int(np.argmax(V[j, :-1, 2]))
        m, n = _hollow(G, "wd_dead", V, j, k, .40 * R0, .68 * R0, .9 * R0, r)
        out["hollow"] = tuple(np.round(m, 3).tolist())
    # bark still on the foot, in patches higher up
    if detail:
        c = V[:, :-1].mean(1, keepdims=True)
        f = _field(r, V.shape[:2], rows / 7, 5)
        y = (V[..., 1] / h)
        amt = .030 * np.clip(1.35 - y * 4.6, -1, 1) + .034 * f - .012
        if hole and detail == 2:
            q = np.linalg.norm((V - m) * [1, .7, 1], axis=2)
            amt = np.where(q < 1.15 * R0, -.05, amt)
        _moss(G, V, np.clip(amt * h / 9, -.05, .030 * h / 9), "wd_bark_grey", .75)
    if detail == 2:
        _roots(G, "wd_dead", R0 * 1.1, 6, R0 * 4, r)
        for _ in range(7):
            j = int(r.integers(int(rows * .42), int(rows * .84)))
            k = int(r.integers(1, seg - 6))
            if "hollow" in out and np.linalg.norm(V[j:j + 9, k:k + 6].mean((0, 1)) - m) < 2.6 * R0:
                continue
            _flap(G, "wd_bark_grey", V, j, min(rows - 1, j + int(r.integers(5, 9))), k, k + int(r.integers(3, 6)), r, r.uniform(.05, .16) * h / 9)
    _torn(G, V[-1], tp[-1] - tp[-2], .13 * h, r)
    # broken limbs
    n = (7, 6, 4)[2 - detail]
    A_, B_, w_ = [], [], []
    for k in range(n):
        u = k / (n - 1)
        y = h * (.34 + .36 * u)
        j = np.array([np.interp(y, tp[:, 1], tp[:, q]) for q in range(3)])
        b, e = k * _GA + r.uniform(-.3, .3), math.radians(r.uniform(14, 58))
        d = np.array([math.cos(b) * math.cos(e), math.sin(e), math.sin(b) * math.cos(e)])
        L = h * r.uniform(.10, .34) * (1 if k % 3 else .55)
        s = np.array([-math.sin(b), 0, math.cos(b)])
        p = TR._spline([j, j + d * L * .4 + s * r.uniform(-.1, .1) * L, j + d * L * .72 + s * r.uniform(-.2, .2) * L + _UP * r.uniform(-.05, .18) * L, j + d * L + s * r.uniform(-.25, .25) * L + _UP * r.uniform(0, .30) * L], (10, 6, 4)[2 - detail])
        r0 = float(np.interp(y, tp[:, 1], tr)) * r.uniform(.36, .52)
        w = r0 * np.interp(np.linspace(0, 1, len(p)), [0, .12, 1], [1.5, 1, .42])
        sg = (9, 6, 4)[2 - detail]
        t, U, W = TR._frames(p)
        an = np.linspace(0, 2 * np.pi, sg + 1)
        _pipe(G, "wd_dead", p, w, sg, (.5, .9), r, .10)
        _torn(G, p[-1] + (np.cos(an)[:, None] * U[-1] + np.sin(an)[:, None] * W[-1]) * w[-1], t[-1], r0 * 2.2, r)
        for q in range((4, 2, 1)[2 - detail]):                     # side branches, some with a few bare twigs left
            i = int(r.integers(len(p) // 3, len(p) - 1))
            g = _unit(t[i] + s * r.choice([-1, 1]) * r.uniform(.5, 1.1) + _UP * r.uniform(-.1, .6))
            l = L * r.uniform(.25, .6)
            z = TR._spline([p[i], p[i] + g * l * .5 + r.normal(0, .05, 3) * l, p[i] + g * l + r.normal(0, .12, 3) * l], 5)
            _pipe(G, "wd_dead", z, w[i] * np.array([.62, .45, .34, .24, .10]), 5, (.5, .9))
            for _ in range(3 if detail == 2 else 1):
                A_.append(z[int(r.integers(2, 5))]), B_.append(A_[-1] + _unit(g + r.normal(0, .7, 3)) * l * r.uniform(.25, .6)), w_.append(w[i] * .16)
    A_, B_ = np.array(A_), np.array(B_)
    _sticks(G, "wd_deadtwig", A_, (A_ + B_) / 2 + r.normal(0, .02, A_.shape), B_, np.array(w_), np.array(w_) * .35, 4)
    return out


def dead_tree(S, at=(0, 0, 0), h=9.0, seed=1, yaw=0, hole=True, detail=2, node=None):
    """dead standing tree: silver-grey twisted wood, the top broken off in long splinters, limbs snapped short, bark left on the foot and peeling in strips, a dark hollow facing +z (hole=False: none).
    About 12,000 triangles at detail 2, 2,000 at 1, 600 at 0. Returns height, trunk radius, hollow: middle of the hole (before yaw)"""
    G = _Grow()
    q = _dead_tree(G, h, seed, detail, hole)
    _turned(G, yaw).write(S, at, node)
    return q


def _brackets(G, r, spots, outs, size, mat="wd_fungus"):
    """shelf fungus: half plates standing out of the wood at the spots, along the level directions outs"""
    m = _made("wd_bracket", lambda: lathe([(.0, -.30), (.55, -.24), (.92, -.06), (1.0, .03), (.93, .10), (.55, .20), (0, .30)], 12, arc=200).move(rot=(0, 170, 0)))[1]
    n = len(spots)
    o = np.asarray(outs) * [1, 0, 1]
    M = _face(np.tile(_UP, (n, 1)) + r.normal(0, .07, (n, 3)), o)
    c = _pick(_ramp("#e6b277", ("#9a5a30", "#d49a5c", "#f2d3a2")), r.random(n), r, .06)
    G.leaf("wd_bracket", m, mat, spots, M, np.asarray(size)[:, None] * [1, .8, .9], c, leaf=False)


def _toadstools(G, r, spots, size):
    """small brown mushrooms in groups"""
    cap = _made("wd_cap", lambda: lathe([(.02, .62), (.30, .60), (.50, .66), (.52, .74), (.38, .92), (.16, 1.02), (.005, 1.04)], 9))[1]
    stem = _made("wd_mstem", lambda: lathe([(.11, 0), (.08, .35), (.10, .66)], 6))[1]
    n = len(spots)
    M = _face(_UP + r.normal(0, .16, (n, 3)), [0, 0, 1])
    s = size * r.uniform(.6, 1.25, n)
    G.leaf("wd_cap", cap, "wd_fungus_d", spots, M, s, _pick(_ramp("#a8683c", ("#7a4424", "#b87444", "#dba468")), r.random(n), r, .05), leaf=False)
    G.leaf("wd_mstem", stem, "wd_fungus", spots, M, s, None, leaf=False)


def _stump(G, r0, h, seed, moss, fungus):
    r = np.random.default_rng(seed * 61 + 29)
    seg = 44
    P = [(0, -.35 * r0 - .1, 0), (0, 0, 0), (0, h * .5, 0), (0, h, 0)]
    V = _trunk(G, "wd_bark", P, r0 * np.array([1.12, 1.08, 1.0, .97]), seg, 16, .75, 6, r, rough=.05, fall=.32 * r0 + .05, tile=(.85, 1.35))
    tilt = r.normal(0, .05, 2)
    b = G.bag("wd_bark")                                           # the saw cut is a little out of level
    T_ = V.copy()
    k = np.clip(V[..., 1] / h, 0, 1)
    T_[..., 1] += (V[..., 0] * tilt[0] + V[..., 2] * tilt[1]) * k
    b.V[-1] = T_.reshape(-1, 3)
    c = T_[-1, :-1].mean(0)
    up = _unit(np.array([-tilt[0], 1, -tilt[1]]))
    rim = c + (T_[-1] - c) * .90 - up * .006
    # top edge of the bark, then the cut face just inside it
    g = np.array([T_[-1], c + (T_[-1] - c) * .955 + up * .008, rim])
    TR._grid(g, np.stack([np.tile(np.linspace(0, 3, seg + 1), (3, 1)), np.tile(np.array([0, .04, .08])[:, None], (1, seg + 1))], 2), b)
    _ringface(G, rim, up, dome=.004)
    _roots(G, "wd_bark", r0 * 1.1, 7, r0 * 2.3, r, H0=.5)
    # the strip of torn wood where the trunk broke off in the end: a jagged ridge
    a0, m = r.uniform(0, 6.28), 19
    x = np.linspace(-.80, .80, m)
    d = np.stack([np.cos(a0 + x), 0 * x, np.sin(a0 + x)], 1)
    H = r0 * (.05 + .34 * np.cos(x * 1.9) ** 2 * r.uniform(.35, 1, m) * (np.arange(m) % 2 * .55 + .45))
    H[[0, -1]] = 0
    q = c + d * r0 * .74 * (1 + .06 * TR._smooth(r, m, 2))[:, None]
    q[:, 1] = c[1] + (q[:, 0] - c[0]) * tilt[0] + (q[:, 2] - c[2]) * tilt[1] - .004
    w = r0 * .055
    for sg in (-1, 1):
        A, B = q + d * w * sg, q + _UP * H[:, None] + r.normal(0, .004, (m, 3))
        X = np.concatenate([A, B])
        I = np.array([t for j in range(m - 1) for t in ((j, j + 1, m + j + 1), (j, m + j + 1, m + j))])
        z = Mesh(X, I, uv=np.stack([np.r_[x, x] * .5, np.r_[0 * x, H * 3]], 1))
        if np.sum(z.n[:m] * d) * sg < 0:
            z = Mesh(X, I[:, ::-1], uv=z.uv)
        z = z.flat()
        G.bag("wd_dead").put(z.v, z.n, z.uv, z.i)
    if moss:
        f = _field(r, V.shape[:2], 3.2, 5)
        side = V[..., 2] * -.6 + V[..., 0] * .3
        _moss(G, T_, np.clip(.032 * f + .040 * (moss - .38) + .018 * side / r0 - .030 * np.clip(V[..., 1] / h - .75, 0, 1) * 4, -.05, .022), "wd_moss", .8)
    if fungus:
        n = 9
        a = r.uniform(.4, 1.9) + r.normal(0, .22, n)
        y = r.uniform(.25, .80, n) * h
        d = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        j = np.argmin(np.abs(V[:, 0, 1][:, None] - y[None]), 0)
        R = np.array([np.linalg.norm((T_[i, :-1] - T_[i, :-1].mean(0)) * [1, 0, 1], axis=1)[np.argmax((T_[i, :-1] - T_[i, :-1].mean(0)) @ e)] for i, e in zip(j, d)])
        _brackets(G, r, d * (R * .97)[:, None] + _UP * y[:, None], d, r0 * r.uniform(.12, .26, n))
        a = r.uniform(3.4, 4.6, 8)
        q = r0 * r.uniform(1.65, 2.2, 8)
        _toadstools(G, r, np.stack([np.cos(a) * q, 0 * a - .004, np.sin(a) * q], 1), .10)
    return dict(height=h, radius=r0, seat=(0.0, round(float(c[1]), 3), 0.0))


def stump(S, at=(0, 0, 0), r=.4, h=.5, seed=1, yaw=0, moss=.45, fungus=True, node=None):
    """a sawn tree stump: year rings and drying cracks on the cut, a rim of bark, a strip of torn wood, roots that go into the ground, moss 0..1, shelf fungus and small mushrooms. About 6,000 triangles.
    Returns height, radius, seat (top of the cut: somebody can sit on it)"""
    G = _Grow()
    q = _stump(G, r, h, seed, moss, fungus)
    _turned(G, yaw).write(S, at, node)
    return q


def _fallen_log(G, L, r0, seed, moss, fungus, sawn, detail):
    r = np.random.default_rng(seed * 59 + 31)
    n = (40, 16, 7)[2 - detail]
    seg = (36, 14, 8)[2 - detail]
    x = np.linspace(-L / 2, L / 2, 7)
    z = TR._smooth(r, 7, 2.5, .10) * L * .12
    y = r0 * np.linspace(.90, .70, 7) + np.abs(TR._smooth(r, 7, 3, .02)) * L * .2 * [0, .5, 1, 1, 1, .5, 0]
    p = TR._spline(np.stack([x, y, z], 1), n)
    w = r0 * np.linspace(1.0, .74, n) * (1 + .03 * np.sin(np.linspace(0, 9, n) + seed))
    w[:max(2, n // 10)] *= np.linspace(1.10, 1.0, max(2, n // 10))
    V = _trunk(G, "wd_bark", p, w, seg, None, 0, 1, r, rough=.05, tile=(.85, 1.35))
    dn = [_unit(p[1] - p[0]), _unit(p[-1] - p[-2])]
    if sawn:
        for E, d in ((V[0], -dn[0]), (V[-1], dn[1])):
            c = E[:-1].mean(0)
            g = np.array([E, c + (E - c) * .93 + d * .004, c + (E - c) * .90 - d * .008])
            if d @ dn[0] < 0:
                g = g[::-1]
            TR._grid(g, np.stack([np.tile(np.linspace(0, 3, seg + 1), (3, 1)), np.tile(np.array([0, .04, .08])[:, None], (1, seg + 1))], 2), G.bag("wd_bark"))
            _ringface(G, c + (E - c) * .90 - d * .008, d)
    else:
        c = V[0][:-1].mean(0)
        d = -dn[0]
        g = np.array([c + (V[0] - c) * .90 - d * .008, c + (V[0] - c) * .93 + d * .004, V[0]])
        TR._grid(g, np.stack([np.tile(np.linspace(0, 3, seg + 1), (3, 1)), np.tile(np.array([.08, .04, 0])[:, None], (1, seg + 1))], 2), G.bag("wd_bark"))
        _ringface(G, g[0], d)
        _torn(G, V[-1], dn[1], r0 * 1.5, r)
    # broken stubs and one or two longer dead branches
    for k in range((7, 5, 3)[2 - detail]):
        j = int(n * (.18 + .72 * (k + r.uniform(0, .7)) / 7))
        j = min(j, n - 2)
        a = r.uniform(-.1, 1.25) * r.choice([-1, 1]) if k else .9
        o = np.array([0, math.cos(a), math.sin(a)])
        d = _unit(o + np.array([r.uniform(.5, 1.5), 0, 0]) + r.normal(0, .2, 3))
        l = r0 * (r.uniform(.5, 1.3) if k % 3 else r.uniform(2.0, 3.2))
        q = TR._spline([p[j] + o * w[j] * .55, p[j] + o * w[j] + d * l * .4, p[j] + o * w[j] + d * l + _UP * r.uniform(-.1, .28) * l + r.normal(0, .08, 3) * l], 6)
        ww = r0 * r.uniform(.16, .26) * np.interp(np.linspace(0, 1, 6), [0, .3, 1], [1.7, 1, .62])
        sg = (9, 6, 4)[2 - detail]
        _pipe(G, "wd_bark", q, ww, sg, (.45, .9), r, .08)
        t, U, W = TR._frames(q)
        an = np.linspace(0, 2 * np.pi, sg + 1)
        _torn(G, q[-1] + (np.cos(an)[:, None] * U[-1] + np.sin(an)[:, None] * W[-1]) * ww[-1], t[-1], ww[0] * 1.2, r)
    if moss:
        up = (V - V[:, :-1].mean(1, keepdims=True))[..., 1] / w[:, None]
        f = _field(r, V.shape[:2], n / 9, seg / 7)
        _moss(G, V, np.clip(.062 * (up - .52) + .036 * f + .012, -.05, .034) * (r0 / .35) ** .5, "wd_moss", .8)
    if fungus and detail:
        m = 13 if detail == 2 else 6
        j = np.clip((n * r.normal(.62, .09, m)).astype(int), 2, n - 3)
        a = r.uniform(.05, .85, m)
        o = np.stack([0 * a, np.sin(a), np.cos(a)], 1)
        _brackets(G, r, p[j] + o * (w[j] * .97)[:, None], o, r0 * r.uniform(.16, .34, m))
        j = np.clip((n * r.normal(.30, .06, 7)).astype(int), 1, n - 2)
        a = r.uniform(-.5, .5, 7)
        o = np.stack([0 * a, np.cos(a), np.sin(a)], 1)
        _toadstools(G, r, p[j] + o * (w[j] * 1.0)[:, None], .11 * (r0 / .35) ** .5)
    return dict(length=L, radius=r0, height=float(p[n // 2, 1] + w[n // 2]), top=[(float(q[0]), round(float(q[1] + e), 3), round(float(q[2]), 3)) for q, e in zip(p[[n // 5, n // 2, 4 * n // 5]], w[[n // 5, n // 2, 4 * n // 5]])])


def fallen_log(S, at=(0, 0, 0), yaw=0, L=5.0, r=.35, seed=1, moss=True, fungus=True, sawn=False, detail=2, node=None):
    """a fallen trunk along x, sunk a little into the ground: furrowed bark, one end sawn with year rings and one torn (sawn=True: both sawn), snapped branch stubs, a moss coat on top, shelf fungus and mushrooms.
    About 8,500 triangles at detail 2, 3,000 at 1, 500 at 0. Returns length, radius, height, top: three points on its back to sit or step on (before yaw)"""
    G = _Grow()
    q = _fallen_log(G, L, r, seed, moss, fungus, sawn, detail)
    _turned(G, yaw).write(S, at, node)
    return q



# ---------------------------------------------------------------- 10. palms
def _along(d, up=None):
    """n turns for a frond: own +z runs along d, own +y stays as upright as it can"""
    z = _unit(np.asarray(d, float).reshape(-1, 3))
    f = np.broadcast_to(_UP if up is None else np.asarray(up, float), z.shape)
    y = f - z * np.sum(f * z, 1, keepdims=True)
    bad = np.linalg.norm(y, axis=1) < 1e-3
    y[bad] = [1., 0, 0]
    y = _unit(y)
    return np.stack([np.cross(y, z), y, z], 2)


def _frond(seed=1, n=44, sag=.5, wide=.20, vee=8, droop=.55, first=.17, rib=.0085, segs=2, w=.0105, tangle=.0, cut=0.0):
    """a feathered palm leaf 1 long along +z, up = +y: a rib that sags by `sag`, n narrow folded leaflets on each side up to `wide` long. vee: degrees they stand up; droop: how far their ends hang.
    uv v grows from the stalk to the tip, so a material with root=True lets the tip swing. Returns (leaflets, rib)"""
    r = np.random.default_rng(seed)
    f = lambda t: np.stack([.02 * np.sin(t * 3 + seed), .10 * np.sin(t * 2.2) * (1 - sag) - sag * t ** 2.3 * .75, t * (1 - .22 * sag * t ** 2)], -1)
    V, N, U, I = [], [], [], []
    for sg in (-1, 1):
        for k in range(n):
            u = first + (1 - first) * (k + .5) / n
            if cut and r.random() < cut:
                continue
            p = f(np.array(u))
            t = _unit(f(np.array(min(1, u + .02))) - f(np.array(u - .02)))
            q = (u - first) / (1 - first)
            L = wide * (np.interp(q, [0, .10, .35, .70, 1], [.45, .82, 1.0, .80, .34])) * r.uniform(.88, 1.1)
            a = math.radians(np.interp(q, [0, .5, 1], [74, 60, 24]) + r.uniform(-5, 5) + r.normal(0, 28) * tangle)
            up = _unit(_UP - t * t[1])
            s = np.cross(up, t) * sg
            e = math.radians(vee + r.uniform(-7, 7) * (1 + 3 * tangle))
            d = _unit((s * math.cos(e) + up * math.sin(e)) * math.sin(a) + t * math.cos(a))
            b = _unit(np.cross(d, up)) * sg
            o = len(V)
            z = np.linspace(0, 1, segs + 1)
            c = p + d * L * z[:, None] - _UP * L * droop * z[:, None] ** 2.2
            nn = _unit(np.cross(d, b) * (1 if np.cross(d, b)[1] > 0 else -1) + _UP * .5)
            for i in range(segs):                                  # a folded strip: midline with an edge on each side
                h = w * (1.0 if i else .7)
                V.extend([c[i], c[i] + b * h - nn * h * .5, c[i] - b * h - nn * h * .5])
                N.extend([nn, _unit(nn + b * .6), _unit(nn - b * .6)])
                v = .72 * u + .20 * z[i]
                U.extend([(k * .31, v), (k * .31 + .1, v), (k * .31 - .1, v)])
            V.append(c[-1]), N.append(nn), U.append((k * .31, min(.99, .72 * u + .27)))
            for i in range(segs):
                j = o + 3 * i
                if i < segs - 1:
                    I += [(j, j + 1, j + 4), (j, j + 4, j + 3), (j, j + 3, j + 5), (j, j + 5, j + 2)]
                else:
                    I += [(j, j + 1, j + 3), (j, j + 3, j + 2)]
    m = Mesh(V, I, np.array(N), np.array(U))
    t = np.linspace(0, 1, 9)
    q = tube(f(t), rib * np.array([2.6, 1.7, 1.15, 1, .9, .75, .6, .42, .2]), 5, caps=False)
    q.uv = np.stack([np.full(len(q.v), .5), np.repeat(t, 6) * .90], 1)
    return m, q


def _fronds(G, key, F, mat, rib, at, d, size, col, r, roll=.12, up=None):
    """puts palm leaves down; F = list of (leaflets, rib)"""
    n = len(at)
    f = (np.broadcast_to(_UP, (n, 3)) if up is None else up) + r.normal(0, roll, (n, 3))
    M = _along(d, f)
    size = np.broadcast_to(size, n)
    j = r.integers(0, len(F), n)
    for q, (m, b) in enumerate(F):
        g = j == q
        G.leaf(f"{key}{q}", m, mat, at[g], M[g], size[g], col[g])
        G.leaf(f"{key}{q}r", b, rib, at[g], M[g], size[g], None)


def _coconut(G, h, seed, lean, nuts, detail):
    r = np.random.default_rng(seed * 53 + 37)
    R0 = .0145 * h + .03
    sp = .135                                                      # metres between two leaf scars
    nr = int(h / sp)
    per = (3, 1, 0)[2 - detail]
    rows, seg = (nr * per + 1 if per else 8, (20, 11, 6)[2 - detail]) if per else (8, 6)
    s = np.linspace(-.06, 1, rows if per else 8)
    side = r.normal(0, .02) * h
    # a J-shaped stem: leans at the foot, stands up again under the crown
    cx = lambda t: lean * h * (1.45 * np.clip(t, 0, 1) - .45 * np.clip(t, 0, 1) ** 2.6) + np.minimum(t, 0) * lean * h * 1.45
    p = np.stack([cx(s), s * h * (1 - .10 * abs(lean)), side * np.sin(np.clip(s, 0, 1) * 3.4)], 1)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.clip(s, 0, 1)
    w = R0 * (1 - .34 * q + .75 * np.exp(-q * h / .55) + .10 * np.exp(-((q - .97) / .03) ** 2))
    if per:
        u = (L / sp) % 1
        w = w * (1.045 - .085 * u)                                 # every scar: a lip at its foot, then the stem draws in
    t, U_, W_ = TR._frames(p)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    k = 1 + .025 * np.sin(a * 3 + 1)[None] * np.sin(L * 1.7)[:, None] + .16 * np.cos(a * 4 + 2)[None] * np.exp(-np.clip(s, 0, 1) * h / .30)[:, None]
    V = p[:, None] + (np.cos(a)[None, :, None] * U_[:, None] + np.sin(a)[None, :, None] * W_[:, None]) * (w[:, None] * k)[..., None]
    TR._grid(V, np.stack([np.broadcast_to(a / (2 * np.pi) * max(1, round(2 * np.pi * R0 / .9)), k.shape), np.broadcast_to(1 - (L / (8 * sp))[:, None], k.shape)], 2), G.bag("wd_palm"))
    if detail == 2:                                                # a mat of thin roots round the foot
        n = 46
        b = r.uniform(0, 6.28, n)
        d = np.stack([np.cos(b), 0 * b, np.sin(b)], 1)
        A = d * R0 * 1.5 + _UP * r.uniform(.03, .16, n)[:, None]
        B = d * R0 * r.uniform(2.1, 3.3, n)[:, None] - _UP * .05
        _sticks(G, "wd_fibre", A, (A + B) / 2 + _UP * .03, B, .016, .007, 4)
    top, ax = p[-1], t[-1]
    rt = float(w[-1])
    # crown shaft: fibre and the feet of old leaves
    if detail:
        G.mesh(sphere(1, 12, 8, 1.0), "wd_fibre", top + ax * .10, (0, 0, 0), (rt * 1.25, .34, rt * 1.25))
        n = 16 if detail == 2 else 8
        b = np.arange(n) * _GA
        d = np.stack([np.cos(b), .55 + 0 * b, np.sin(b)], 1)
        A = top - ax * .14 + d * [1, 0, 1] * rt * .8 + _UP * (np.arange(n) / n * .30)[:, None]
        _sticks(G, "wd_rib_dry", A, A + d * .14, A + d * r.uniform(.16, .42, n)[:, None], .034, .022, 5)
    size = .43 * h ** .62 + .62
    # fronds: young ones upright in the middle, old ones hanging
    n = (30, 20, 13)[2 - detail]
    u = (np.arange(n) + .5) / n
    b = np.arange(n) * _GA + r.uniform(-.15, .15, n)
    pit = np.radians(np.interp(u, [0, .15, .5, .8, 1], [82, 64, 30, 2, -26]) + r.uniform(-6, 6, n))
    d = np.stack([np.cos(b) * np.cos(pit), np.sin(pit), np.sin(b) * np.cos(pit)], 1)
    nl, sg = ((46, 3), (26, 2), (15, 1))[2 - detail]
    lw = (.0075, .012, .022)[2 - detail]
    F = {q: _made(f"wd_frond{detail}{q}", lambda: [_frond(i + 1 + 5 * q, nl, sag, .235, vee, dr, w=lw, segs=sg) for i in range(2)])[1] for q, (sag, vee, dr) in enumerate(((.16, 22, .22), (.52, 12, .55), (.72, -4, .95)))}
    ramp = _ramp("#5d9e3c", ("#2f6a30", "#4f9238", "#7db548", "#b5cd5e"))
    col = _pick(ramp, .80 - .55 * u + r.normal(0, .07, n), r, .06)
    kind = np.where(u < .22, 0, np.where(u < .68, 1, 2))
    at = top + ax * .16 + d * [1, 0, 1] * rt * .5
    for q in range(3):
        g = kind == q
        _fronds(G, f"wd_frond{detail}{q}_", F[q], "wd_frond", "wd_rib", at[g], d[g], size * r.uniform(.9, 1.08, int(g.sum())) * (1, 1, .95)[q], col[g], r)
    if detail:                                                     # dead leaves hanging against the stem
        n = 4 if detail == 2 else 2
        b = r.uniform(0, 6.28) + np.arange(n) * 2.1
        d = np.stack([np.cos(b) * .42, -.9 + 0 * b, np.sin(b) * .42], 1)
        D = _made(f"wd_frondd{detail}", lambda: [_frond(31, nl, .12, .17, -20, .8, w=lw * .8, segs=sg, tangle=.5, cut=.25)])[1]
        _fronds(G, f"wd_frondd{detail}_", D, "wd_frond_dry", "wd_rib_dry", top - ax * .02 + d * [1, 0, 1] * rt * 2, d, size * r.uniform(.55, .75, n), np.ones((n, 3)) * r.uniform(.75, 1.1, (n, 1)), r, up=np.stack([np.cos(b), .4 + 0 * b, np.sin(b)], 1))
    if nuts:
        n = (13, 9, 5)[2 - detail]
        b = np.arange(n) * _GA + 1
        o = np.stack([np.cos(b), 0 * b, np.sin(b)], 1)
        c = top - ax * .26 + o * (rt + .17) + _UP * (r.uniform(-.26, .10, n))[:, None]
        m = _made(f"wd_nut{detail}", lambda: _nutm((14, 9, 6)[2 - detail]))[1]
        G.leaf(f"wd_nut{detail}", m, "wd_coconut", c, _face(-_UP + o * .55 + r.normal(0, .15, (n, 3)), o), .165 * r.uniform(.8, 1.1, n), _pick(_ramp("#7f9a3c", ("#5f7f34", "#8fa63e", "#c9a53e", "#9a6a3a")), r.random(n), r, .06))
        if detail:
            _sticks(G, "wd_dstalk", np.tile(top + ax * .06, (n, 1)) + o * rt, (c + top) / 2 + o * .10 + _UP * .10, c + _UP * .12, .016, .010, 4)
    return dict(height=float(top[1]), trunk=R0, crown=size, top=tuple(np.round(top + ax * .2, 3).tolist()), lean=lean)


def _nutm(k=14):
    """a coconut in its husk: three soft ridges, pointed below, radius about 1 along +y"""
    m = lathe([(.02, -1.0), (.34, -.93), (.70, -.66), (.90, -.22), (.92, .20), (.74, .66), (.36, 1.0), (.03, 1.16)], k)
    a = np.arctan2(m.v[:, 2], m.v[:, 0])
    m.v[:, [0, 2]] *= (1 + .07 * np.cos(a * 3))[:, None]
    return Mesh(m.v, m.i, uv=m.uv).outward()


def coconut_palm(S, at=(0, 0, 0), h=10.0, seed=1, lean=.22, yaw=0, nuts=True, detail=2, node=None, leafnode=None):
    """coconut palm: a slim ringed stem that leans towards +x (lean: metres sideways per metre of height; turn it with yaw) and stands up again under the crown, long feathered fronds of many leaflets that swing at the tips,
    dead fronds hanging below, a bunch of coconuts. About 46,000 triangles at detail 2, 12,000 at 1, 2,300 at 0. Returns height, trunk radius, crown radius, top: heart of the crown (before yaw)"""
    G = _Grow()
    q = _coconut(G, h, seed, lean, nuts, detail)
    _turned(G, yaw).write(S, at, node, leafnode)
    return q


def _bootm():
    """the cut foot of an old palm leaf: a diamond shield 1 wide and 1.5 high, standing out more at its upper end, where it was sawn off. Faces +z, up +y"""
    f = [(-.50, .05, .02), (0, -.62, .04), (.50, .05, .02), (.30, .52, .40), (0, .40, .56), (-.30, .52, .40)]
    b = [(-.26, .66, .16), (.26, .66, .16)]
    V = np.array(f + b + [(0, -.05, .34)], float)
    I = [(0, 1, 8), (1, 2, 8), (2, 3, 8), (3, 4, 8), (4, 5, 8), (5, 0, 8), (5, 4, 6), (4, 7, 6), (4, 3, 7), (3, 2, 7), (0, 5, 6)]
    m = Mesh(V, I)
    c = np.array([0, 0, -.6])
    a, b_, d = (m.v[m.i[:, k]] for k in range(3))
    n = np.cross(b_ - a, d - a)
    flip = np.sum(n * ((a + b_ + d) / 3 - c), 1) < 0
    i = m.i.copy()
    i[flip] = i[flip][:, ::-1]
    return Mesh(m.v, i).flat()


def _datepalm(G, h, seed, lean, dates, detail):
    r = np.random.default_rng(seed * 47 + 41)
    R0 = .235 * (h / 9) ** .35
    rows, seg = ((26, 18), (10, 10), (5, 7))[2 - detail]
    s = np.linspace(-.05, 1, rows)
    p = np.stack([lean * h * np.sign(s) * np.abs(s) ** 1.4, s * h, .012 * h * np.sin(s * 4 + seed)], 1)
    q = np.clip(s, 0, 1)
    w = R0 * (.90 - .06 * q + .40 * np.exp(-q * h / .40))
    _pipe(G, "wd_fibre" if detail else "wd_palm", p, w, seg)
    t, U_, W_ = TR._frames(p)
    if detail:                                                     # the diamond pattern of old leaf feet
        bw, bh = (.185, .150) if detail == 2 else (.29, .25)
        m = max(7, int(round(2 * np.pi * R0 / bw)))
        nk = int(h / bh * 2)
        k = np.repeat(np.arange(nk), m)
        y = (k + .5) / nk
        a = (np.tile(np.arange(m), nk) + .5 * (k % 2)) / m * 2 * np.pi + r.normal(0, .035, len(k))
        j = np.interp(y, s, np.arange(rows))
        i = np.minimum(j.astype(int), rows - 2)
        g = (j - i)[:, None]
        L = lambda A: A[i] * (1 - g) + A[i + 1] * g
        o = _unit(np.cos(a)[:, None] * L(U_) + np.sin(a)[:, None] * L(W_))
        c = L(p) + o * (L(w[:, None]) - .012)
        M = _face(_unit(L(t)) + r.normal(0, .06, (len(k), 3)), o)
        fresh = np.clip((y - .80) / .2, 0, 1)
        sc = np.stack([np.full(len(k), bw * 1.02), bh * 1.42 * (1 + .35 * fresh), bw * (.62 + .9 * fresh) * r.uniform(.75, 1.3, len(k))], 1)
        G.leaf("wd_bootm", _made("wd_bootm", _bootm)[1], "wd_boot", c, M, sc, _pick(_ramp("#a08262", ("#6e5442", "#94785a", "#b89a74", "#d2b88c")), .42 + .20 * fresh + r.normal(0, .20, len(k)), r, .06), leaf=False)
    top, ax = p[-1], t[-1]
    G.mesh(sphere(1, 12, 8, 1.0), "wd_fibre", top + ax * .05, (0, 0, 0), (R0 * 1.15, .5, R0 * 1.15))
    size = .40 * h ** .55 + 1.75
    n = (52, 30, 17)[2 - detail]
    u = (np.arange(n) + .5) / n
    b = np.arange(n) * _GA + r.uniform(-.12, .12, n)
    pit = np.radians(np.interp(u, [0, .2, .55, .85, 1], [84, 62, 30, -4, -34]) + r.uniform(-5, 5, n))
    d = np.stack([np.cos(b) * np.cos(pit), np.sin(pit), np.sin(b) * np.cos(pit)], 1)
    nl, sg, lw = ((44, 2, .0062), (24, 1, .010), (13, 1, .020))[2 - detail]
    F = [_made(f"wd_dfrond{detail}{q}", lambda: [_frond(61 + i + 5 * q, nl, sag, .150, 34, .06, .14, .0095, sg, lw) for i in range(2)])[1] for q, sag in enumerate((.12, .34, .50))]
    col = _pick(_ramp("#6f9a72", ("#44704e", "#6a9468", "#92b088", "#c0cc9a")), .72 - .45 * u + r.normal(0, .08, n), r, .06)
    kind = np.where(u < .30, 0, np.where(u < .72, 1, 2))
    at = top + ax * .22 + d * [1, 0, 1] * R0 * .6 - _UP * (.18 * u)[:, None]
    for q in range(3):
        g = kind == q
        _fronds(G, f"wd_dfrond{detail}{q}_", F[q], "wd_frond_d", "wd_rib", at[g], d[g], size * r.uniform(.9, 1.06, int(g.sum())), col[g], r, .08)
    if detail:
        n = 6 if detail == 2 else 3
        b = r.uniform(0, 6.28) + np.arange(n) * 1.9
        d = np.stack([np.cos(b) * .5, -.85 + 0 * b, np.sin(b) * .5], 1)
        D = _made(f"wd_dfrondd{detail}", lambda: [_frond(71, nl, .20, .13, 10, .3, w=lw * .9, segs=sg, tangle=.35, cut=.15)])[1]
        _fronds(G, f"wd_dfrondd{detail}_", D, "wd_frond_dry", "wd_rib_dry", top - ax * .15 + d * [1, 0, 1] * R0 * 1.6, d, size * r.uniform(.6, .85, n), np.ones((n, 3)) * r.uniform(.75, 1.1, (n, 1)), r, up=np.stack([np.cos(b), .4 + 0 * b, np.sin(b)], 1))
    if dates:
        nc = (8, 6, 4)[2 - detail]
        ns, nd = ((26, 9), (12, 6), (5, 4))[2 - detail]
        A_, M_, B_, X = [], [], [], []
        for k in range(nc):
            a = k * 2 * np.pi / nc + r.uniform(-.25, .25)
            o = np.array([math.cos(a), 0, math.sin(a)])
            s0 = top + o * R0 * .8 + _UP * .05
            e = s0 + o * r.uniform(.42, .60) - _UP * r.uniform(.05, .30)
            z = TR._spline([s0, s0 + o * .28 + _UP * .16, e], 7)
            _pipe(G, "wd_dstalk", z, np.linspace(.030, .018, 7), (7, 5, 3)[2 - detail])
            f = _ball(r, ns, .1) * [.20, 0, .20]
            B = e + f - _UP * r.uniform(.42, .78, (ns, 1))
            A = np.tile(e, (ns, 1))
            M = e * .45 + B * .55 + f * .45
            A_.append(A), M_.append(M), B_.append(B)
            for v in np.linspace(.28, 1, nd):
                X.append((A * (1 - v) ** 2 + 2 * (M * 2 - (A + B) / 2) * v * (1 - v) + B * v * v) + r.normal(0, .020, (ns, 3)))
        _sticks(G, "wd_dstalk", np.vstack(A_), np.vstack(M_), np.vstack(B_), .006, .004, 3)
        X = np.vstack(X)
        m = _made(f"wd_datem{detail}", lambda: sphere(1, (7, 5, 4)[2 - detail], (5, 3, 3)[2 - detail], 1.55))[1]
        n = len(X)
        G.leaf(f"wd_datem{detail}", m, "wd_date", X, _face(_UP + r.normal(0, .3, (n, 3)), r.normal(0, 1, (n, 3))), (.0235, .036, .06)[2 - detail] * r.uniform(.85, 1.15, n), _pick(_ramp("#c9702a", ("#7a3418", "#b85c22", "#e08a30", "#f0b244")), r.random(n), r, .06))
    return dict(height=float(top[1]), trunk=R0, crown=size, top=tuple(np.round(top + ax * .2, 3).tolist()), lean=lean)


def date_palm(S, at=(0, 0, 0), h=9.0, seed=1, lean=.03, yaw=0, dates=True, detail=2, node=None, leafnode=None):
    """date palm: a thick trunk covered with the diamond pattern of old leaf feet, a dense crown of stiff blue-green fronds, dry ones below, orange stalks with hanging bunches of dates. lean as for coconut_palm.
    About 180,000 triangles at detail 2, 26,000 at 1, 5,000 at 0. Returns height, trunk radius, crown radius, top: heart of the crown (before yaw)"""
    G = _Grow()
    q = _datepalm(G, h, seed, lean, dates, detail)
    _turned(G, yaw).write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 11. baobab
def _palmate(shape, n=6, seed=1, start=.16):
    """a hand of n leaflets on a stalk growing along +y, about 1 across"""
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = k * 2 * np.pi / n + r.uniform(-.2, .2)
        e = math.radians(r.uniform(6, 34))
        d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)])
        out.append(TR._leaf(shape, d, _UP + d * .3, .56 * r.uniform(.85, 1.1), d * .05 + _UP * start, k % 4, .24, .32, .5))
    return TR._join(out)


def _baobab(G, h, seed, season, detail):
    r = np.random.default_rng(seed * 43 + 43)
    R0 = .150 * h
    P = [(0, -.04 * h, 0), (0, 0, 0), (r.normal(0, .01) * h, .14 * h, 0), (0, .30 * h, r.normal(0, .015) * h), (0, .46 * h, 0), (0, .58 * h, 0), (0, .66 * h, 0)]
    w = R0 * np.array([1.12, 1.08, 1.05, 1.0, .84, .60, .20])
    rows, seg = ((54, 72), (18, 24), (8, 11))[2 - detail]
    # folds that run down the whole trunk, like melted wax
    q = TR._spline(np.array(P, float), rows)
    rr = np.interp(q[:, 1], [p[1] for p in P], w)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    y = q[:, 1][:, None] / h
    ph = r.uniform(0, 6.28, 5)
    k = 1 + .050 * np.sin(a * 5 + ph[0] + 1.6 * np.sin(y * 7)) + .032 * np.sin(a * 9 + ph[1] - 2.2 * np.sin(y * 6 + 1)) + .018 * np.sin(a * 16 + ph[2] + 5 * y)
    k = k + (.10 * np.maximum(0, np.cos(a * 6 + ph[3])) ** 2 + .05) * np.exp(-np.maximum(y, -.02) / .035)
    if detail == 2:
        k[:, :-1] += .010 * _field(r, (rows, seg), 2.5, 3)
        k[:, -1] = k[:, 0]
    V = q[:, None] + np.stack([np.cos(a), 0 * a, np.sin(a)], 1)[None] * (rr[:, None] * k)[..., None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    # rings of points here run the other way round than along a curve: turn them
    TR._grid(V[:, ::-1], np.stack([np.broadcast_to((a / (2 * np.pi) * round(2 * np.pi * R0 / 2.2))[::-1], k.shape), np.broadcast_to((L / 2.2)[:, None], k.shape)], 2), G.bag("wd_baobab"))
    if detail == 2:
        _roots(G, "wd_baobab", R0 * 1.02, 9, R0 * 1.5, r, (1.6, 1.8), 9, .30)
    B = _Bones(seed)
    c, rad = np.array([0, .80 * h, 0]), np.array([.44, .20, .44]) * h
    n = (9, 7, 5)[2 - detail]
    ends = []
    for i in range(n):                                             # short thick limbs that leave the shoulders of the trunk and thin out fast
        b = i * 2 * np.pi / n + r.uniform(-.25, .25) if i < n - 2 else r.uniform(0, 6.28)
        o = np.array([math.cos(b), 0, math.sin(b)])
        up = i >= n - 2
        e = math.radians(r.uniform(60, 78) if up else r.uniform(24, 46))
        d = o * math.cos(e) + _UP * math.sin(e)
        s0 = o * R0 * (.20 if up else .46) + _UP * h * (.56 if up else r.uniform(.47, .54))
        L = h * (r.uniform(.24, .30) if up else r.uniform(.34, .44))
        s = np.array([-o[2], 0, o[0]])
        p = TR._spline([s0, s0 + d * L * .35 + s * r.uniform(-.06, .06) * L, s0 + d * L * .68 + s * r.uniform(-.16, .16) * L + _UP * .02 * L, s0 + d * L + s * r.uniform(-.24, .24) * L + _UP * .12 * L], (12, 7, 4)[2 - detail])
        t = np.linspace(0, 1, len(p))
        w = R0 * r.uniform(.30, .40) * np.interp(t, [0, .10, .22, .42, .7, 1], [2.1, 1.45, 1.0, .62, .34, .14])
        _pipe(G, "wd_baobab", p, w, (14, 8, 5)[2 - detail], (2.2, 2.2), r, .05)
        B.add(p, w, .30)
        ends.append(p[-1])
        for j in range((3, 2, 1)[2 - detail]):                     # forks
            z = int(len(p) * r.uniform(.40, .75))
            g = _unit(d * .6 + s * r.choice([-1, 1]) * r.uniform(.5, .95) + _UP * r.uniform(0, .5))
            l = L * r.uniform(.30, .52)
            v = TR._spline([p[z], p[z] + g * l * .5 + _UP * .03 * l, p[z] + g * l + _UP * .16 * l + r.normal(0, .06, 3) * l], (7, 5, 3)[2 - detail])
            ww = w[z] * np.interp(np.linspace(0, 1, len(v)), [0, .2, 1], [.95, .62, .16])
            _pipe(G, "wd_baobab", v, ww, (9, 6, 4)[2 - detail], (2.2, 2.2))
            B.add(v, ww, .4)
            ends.append(v[-1])
    n, ntw, nsp = ((44, 9, 2), (24, 6, 2), (13, 5, 1))[2 - detail]
    cloud = np.repeat(np.array(ends), 30, 0)                       # leaves only round the ends of the limbs
    cloud = cloud + r.normal(0, 1, cloud.shape) * [.045 * h, .030 * h, .045 * h] + _UP * .035 * h
    pos, dr, tone, ids, X = _crown(G, B, "wd_baobab", "wd_deadtwig", c, rad, n, np.array([.040, .060]) * h, ntw, nsp, r, np.array(ends), .010 * h, .75, .55, low=.62 * h, seg=(7, 5, 3)[2 - detail], lo=-.2, tw=.0016 * h * (1, 1.5, 2)[2 - detail], bumps=.2, cloud=cloud)
    ls = .034 * h * (1, 1.5, 2.5)[2 - detail]
    if season != "winter":
        F = _made(f"wd_palmate{detail}", lambda: [_palmate((_L6, _L4, _L2)[2 - detail], (7, 6, 5)[2 - detail], i + 1) for i in range(2)])[1]
        g = r.random(len(pos)) < .92
        q = np.repeat(np.flatnonzero(g), (3, 2, 1)[2 - detail])
        dd = _unit(dr[q] + r.normal(0, .55, (len(q), 3)) + _UP * .55)
        col = _pick(_ramp(_LEAVES["wd_leaf_baobab"][0], ("#2f5f2a", "#588c36", "#86b348", "#b4ca66")), tone[q] + .12, r, .10)
        M = _face(dd, r.normal(0, 1, (len(q), 3)))
        for i, m in enumerate(F):
            e = np.arange(len(q)) % 2 == i
            G.leaf(f"wd_palmate{detail}_{i}", m, "wd_leaf_baobab", pos[q][e] - dd[e] * ls * .1, M[e], ls * r.uniform(.8, 1.25, int(e.sum())), col[e])
    if detail:                                                     # long velvety pods on cords
        g = r.choice(len(pos), 26 if detail == 2 else 10, replace=False)
        a_ = pos[g]
        b_ = a_ - _UP * r.uniform(.25, .55, (len(g), 1)) * (h / 13)
        _sticks(G, "wd_deadtwig", a_, (a_ + b_) / 2 + r.normal(0, .02, a_.shape), b_, .010, .008, 3)
        G.leaf("wd_podm", _made("wd_podm", lambda: lathe([(.02, -1.0), (.26, -.86), (.42, -.45), (.44, 0), (.30, .55), (.08, .9), (.02, 1.0)], 9))[1], "wd_pod", b_ - _UP * .14 * h / 13, _face(np.tile(_UP, (len(g), 1)), [1, 0, 0]), .15 * h / 13 * r.uniform(.8, 1.2, len(g)), None)
    return dict(height=float(c[1] + rad[1]), trunk=R0, crown=float(rad[0]), clear=.5 * h)


def baobab(S, at=(0, 0, 0), h=13.0, seed=1, season="summer", detail=2, node=None, leafnode=None):
    """baobab: a huge swollen trunk (4 m thick at 13 m height) with folds like melted wax, short thick limbs that thin out fast, sparse hands of leaves, long pods on cords. season: summer, or winter = bare dry season.
    About 115,000 triangles at detail 2, 18,000 at 1, 2,000 at 0. Returns height, trunk radius, crown radius, height of the lowest limbs"""
    G = _Grow()
    q = _baobab(G, h, seed, season, detail)
    G.write(S, at, node, leafnode)
    return q



# ---------------------------------------------------------------- 12. the jungle giant
def _buttress(G, mat, a, R0, H, E, r, rows=14, thick=.16, y0=-.35):
    """a plank root: a tall thin wing that runs from the trunk (direction a, radius R0) down and out to E metres from the middle, H high, a little wavy"""
    o, s = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)])
    y = np.r_[y0, np.linspace(0, H, rows)]
    u = np.clip(y / H, 0, 1)
    e = R0 * .62 + (E - R0 * .62) * (1 - u) ** 2.1 + (E * .10) * (y < 0)
    ph, wv = r.uniform(0, 6.28), r.uniform(.05, .16) * E
    V = []
    q = np.array([0, .35, .70, .93, 1.0])
    for yy, ee in zip(y, e):
        x = R0 * .35 + (ee - R0 * .35) * q
        t = thick * R0 * np.array([2.4, 1.15, .78, .60, 0]) * (1 + .3 * (1 - ee / E))
        w = wv * np.sin(x / E * 3.4 + ph) * (x / E) ** 1.3
        left = [o * a_ + s * (b + c) for a_, b, c in zip(x, w, t)]
        right = [o * a_ + s * (b - c) for a_, b, c in zip(x[:-1][::-1], w[:-1][::-1], t[:-1][::-1])]
        V.append(np.array(left + right) + _UP * yy)
    V = np.array(V)
    from kit import sheet
    m = sheet(V)
    x = np.concatenate([q, 2 - q[:-1][::-1]])
    m.uv = np.stack([np.outer(e / 2.0, x).ravel(), np.repeat(y / 2.0, V.shape[1])], 1)
    c = o * (R0 * .9) + _UP * H * .3
    f = np.sum(m.n * (m.v - (o * (m.v @ o)[:, None] + _UP * m.v[:, 1:2]))) > 0
    if not f:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    G.bag(mat).put(m.v, m.n, m.uv, m.i)


_JUNGLE = ("#0f3322", "#1f5a30", "#3f8a3a", "#7db04a")


def _jungle(G, h, seed, lianas, detail):
    r = np.random.default_rng(seed * 41 + 47)
    R0 = .0235 * h
    a = r.normal(0, 1, (3, 2)) * .010 * h
    P = [(0, -.02 * h, 0), (0, 0, 0), (a[0, 0] * .4, .16 * h, a[0, 1] * .4), (a[1, 0], .45 * h, a[1, 1]), (a[2, 0], .72 * h, a[2, 1]), (a[2, 0] * 1.3, .90 * h, a[2, 1] * 1.3)]
    rows, seg = ((60, 30), (18, 12), (8, 7))[2 - detail]
    V = _trunk(G, "wd_smooth", P, R0 * np.array([1.35, 1.30, 1.0, .82, .62, .14]), seg, rows, .30, 6, r, rough=.045, fall=.05 * h, tile=(1.9, 2.0))
    tp = V[:, :-1].mean(1)
    tr = np.linalg.norm(V[:, 0] - tp, axis=1)
    nb = (7, 5, 4)[2 - detail]
    a0 = r.uniform(0, 6.28)
    for k in range(nb):
        _buttress(G, "wd_smooth", a0 + (k + r.uniform(-.22, .22)) * 2 * np.pi / nb, R0 * 1.12, h * r.uniform(.11, .19), h * r.uniform(.085, .13), r, (14, 7, 4)[2 - detail])
    B = _Bones(seed)
    B.add(tp, tr, .80)
    c, rad = np.array([tp[-1][0], .865 * h, tp[-1][2]]), np.array([.37, .125, .37]) * h
    nl, n, ntw, nsp = ((9, 56, 11, 4), (7, 30, 8, 3), (5, 16, 6, 3))[2 - detail]
    limbs = []
    for k in range(nl):                                            # limbs like the ribs of an umbrella
        u = k / (nl - 1)
        y = h * (.63 + .17 * u)
        b = a0 + 1 + k * _GA
        o = np.array([math.cos(b), 0, math.sin(b)])
        e = math.radians(r.uniform(26, 40) + 14 * u)
        j = np.array([np.interp(y, tp[:, 1], tp[:, q]) for q in range(3)])
        L = h * r.uniform(.28, .34) * (1 - .32 * u)
        d = o * math.cos(e) + _UP * math.sin(e)
        s = np.array([-o[2], 0, o[0]])
        end = j + o * L * .95 + _UP * min(L * .62, .885 * h - y)
        p = TR._spline([j, j + d * L * .38 + s * r.uniform(-.06, .06) * L, j * .28 + end * .72 + _UP * .03 * L + s * r.uniform(-.1, .1) * L, end], (13, 7, 4)[2 - detail])
        w = float(np.interp(y, tp[:, 1], tr)) * r.uniform(.50, .62) * np.interp(np.linspace(0, 1, len(p)), [0, .08, 1], [1.5, 1, .26])
        _pipe(G, "wd_smooth", p, w, (10, 6, 4)[2 - detail], (1.9, 2.0), r, .04)
        B.add(p, w, .35)
        limbs.append((p, w))
    ends = np.array([p[-1] for p, _ in limbs])
    d = _ball(r, 900, -.10) + r.normal(0, .05, (900, 3))            # leaves in a wide shallow dome, thick at the rim
    cloud = c + d * rad * r.uniform(.55, .95, 900)[:, None] - _UP * .02 * h * (np.linalg.norm(d[:, [0, 2]], axis=1) ** 2)[:, None]
    pos, dr, tone, ids, X = _crown(G, B, "wd_smooth", "wd_twig", c, rad, n, np.array([.040, .055]) * h * (1, 1.25, 1.5)[2 - detail], ntw, nsp, r, ends, .006 * h, .70, .3, seg=(6, 4, 3)[2 - detail], lo=-.35, tw=.0009 * h * (1, 1.6, 2.4)[2 - detail], cloud=cloud)
    key, F, z = _leafkit(detail)
    tone = tone * .9 + .22 * ((pos[:, 1] - c[1]) / rad[1])
    k = .62 * (h / 26) ** .6
    _dress(G, r, key, F, "wd_leaf_jungle", pos, dr, tone, k * z, _ramp(_LEAVES["wd_leaf_jungle"][0], _JUNGLE), c)
    out = dict(height=float(c[1] + rad[1]), trunk=R0, crown=float(rad[0]), clear=.63 * h)
    if not detail:
        return out
    # moss and climbing plants on the trunk
    f = _field(r, V.shape[:2], rows / 9, seg / 5)
    _moss(G, V, np.clip(.030 * f - .004 - .020 * (V[..., 1] / h - .3), -.05, .025), "wd_moss", 1.2)
    if detail == 2:
        n = 340
        y = h * .42 * r.uniform(0, 1, n) ** 1.25 + .1
        b = a0 + .9 + 2.6 * np.sin(y / h * 9 + 1) + r.normal(0, .55, n)
        j = np.interp(y, tp[:, 1], np.arange(rows))
        i = np.minimum(j.astype(int), rows - 2)
        o = np.stack([np.cos(b), 0 * b, np.sin(b)], 1)
        p = tp[i] + (tp[i + 1] - tp[i]) * (j - i)[:, None] + o * (tr[i] * .98)[:, None]
        m = _made("wd_climb", lambda: TR._leaf(_HEART, [0, 1, .35], [0, .35, 1], 1, (0, 0, 0), 0, .22, .35, .6, _unit(np.array([0, .5, 1.]))))[1]
        G.leaf("wd_climb", m, "wd_leaf_jungle", p + o * .03, _face(-_UP * .8 + r.normal(0, .35, (n, 3)) + o * .25, o), r.uniform(.20, .46, n), _pick(_ramp(_LEAVES["wd_leaf_jungle"][0], ("#1c4a2a", "#3f8a3a", "#7ab84a", "#b8d46a")), r.uniform(.2, 1, n), r, .08))
        for q in range(5):                                         # their stems
            t = np.linspace(0, 1, 16)
            yy = .05 + t * h * .42
            bb = a0 + .9 + 2.6 * np.sin(yy / h * 9 + 1) + (q - 2) * .28 + TR._smooth(r, 16, 3, .15)
            pp = np.stack([np.interp(yy, tp[:, 1], tp[:, 0]) + np.cos(bb) * np.interp(yy, tp[:, 1], tr) * 1.02, yy, np.interp(yy, tp[:, 1], tp[:, 2]) + np.sin(bb) * np.interp(yy, tp[:, 1], tr) * 1.02], 1)
            _pipe(G, "wd_liana", pp, .024 * (1 - .6 * t), 5)
    # plants that live on the limbs: ferns and rosettes with a red heart
    ro = _made("wd_brom", lambda: TR._rosette(_SLIM, 13, 5, (18, 70), .55, .4, .5, .02, (.75, 1.1)))[1]
    fe = _made("wd_fernf", lambda: _frond(91, 15, .75, .24, 10, .35, .08, .008, 1, .022))[1]
    S_ = []
    for p, w in limbs:
        for _ in range((4, 2)[2 - detail]):
            i = int(r.integers(1, int(len(p) * .75)))
            S_.append(p[i] + _UP * w[i] * .85)
    S_ = np.array(S_)
    g = np.arange(len(S_)) % 5 < 3
    q = S_[g]
    n = len(q)
    G.leaf("wd_brom", ro, "wd_fern", q, _face(_UP + r.normal(0, .25, (n, 3)), r.normal(0, 1, (n, 3))), .62 * r.uniform(.7, 1.2, n) * h / 26, _pick(_ramp(_LEAVES["wd_fern"][0], ("#3a7a34", "#6ab044", "#a8cc5a")), r.random(n), r, .08))
    G.leaf("wd_brom", ro, "wd_bract", q + _UP * .05, _face(_UP + r.normal(0, .1, (n, 3)), r.normal(0, 1, (n, 3))), .28 * h / 26, None)
    q = np.repeat(S_[~g], 9, 0)
    n = len(q)
    b = np.arange(n) * _GA
    d = np.stack([np.cos(b), .75 + 0 * b, np.sin(b)], 1)
    G.leaf("wd_fernf", fe[0], "wd_fern", q, _along(d), .95 * r.uniform(.75, 1.15, n) * h / 26, _pick(_ramp(_LEAVES["wd_fern"][0], ("#3a7a34", "#5fae3f", "#a4d05c")), r.random(n), r, .08))
    G.leaf("wd_fernr", fe[1], "wd_rib", q, _along(d), .95 * h / 26, None)
    if lianas:
        T_ = []
        for k in range((11, 5)[2 - detail]):
            p, w = limbs[k % len(limbs)]
            i = int(len(p) * r.uniform(.40, .92))
            s0 = p[min(i, len(p) - 1)] - _UP * w[min(i, len(p) - 1)] * .5
            if k % 3 == 2:                                         # a loop from limb to limb or back to the trunk
                q, _ = limbs[(k + 2) % len(limbs)]
                e = q[int(len(q) * .5)]
                t = np.linspace(0, 1, 26)[:, None]
                pp = s0 * (1 - t) + e * t - _UP * h * r.uniform(.16, .30) * 4 * t * (1 - t)
            else:                                                  # hangs down, some reach the ground and lie on it
                drop = s0[1] * (1.02 if k % 3 == 0 else r.uniform(.45, .80))
                t = np.linspace(0, 1, 26)[:, None]
                pp = s0 - _UP * drop * t + np.stack([np.sin(t[:, 0] * 5 + k) * .22 * t[:, 0], 0 * t[:, 0], np.cos(t[:, 0] * 4 + k) * .22 * t[:, 0]], 1) * (h / 26)
            ww = r.uniform(.022, .045) * h / 26 * (1 if detail == 2 else 1.4)
            tw = np.linspace(0, 1, 26) * 40
            _pipe(G, "wd_liana", pp, ww * (1 + .18 * np.sin(tw)), (7, 5)[2 - detail])
            if detail == 2 and k % 2 == 0:                         # a second strand wound round it
                _pipe(G, "wd_liana", pp + np.stack([np.cos(tw * .5), 0 * tw, np.sin(tw * .5)], 1) * ww * 1.5, ww * .55, 5)
            T_.append(pp[r.integers(2, 25, (16, 8)[2 - detail])])
        q = np.vstack(T_)
        n = len(q)
        m = _sprays(("wd_vine", detail), 2, _HEART if detail == 2 else _L4, 6, .40, spread=66, stem=.008)
        d = _unit(r.normal(0, 1, (n, 3)) * [1, .3, 1] - _UP * .5)
        col = _pick(_ramp(_LEAVES["wd_leaf_jungle"][0], ("#1f5a30", "#4f9a3e", "#9ac656")), r.random(n), r, .08)
        for i, f in enumerate(m):
            e = np.arange(n) % 2 == i
            G.leaf(f"wd_vine{detail}_{i}", f, "wd_leaf_jungle", q[e], _face(d[e], _UP + r.normal(0, .4, (int(e.sum()), 3))), .55 * h / 26 * r.uniform(.6, 1.2, int(e.sum())), col[e])
    return out


def jungle_tree(S, at=(0, 0, 0), h=26.0, seed=1, lianas=True, detail=2, node=None, leafnode=None):
    """giant of the rain forest, 20 to 30 m: plank roots like wings, a tall smooth trunk with moss and climbing leaves, limbs like the ribs of an umbrella under a wide flat crown, ferns and red-hearted rosettes on the limbs, hanging lianas.
    About 235,000 triangles at detail 2, 37,000 at 1, 6,000 at 0. Returns height, trunk radius, crown radius, height of the lowest limbs"""
    G = _Grow()
    q = _jungle(G, h, seed, lianas, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 13. bamboo
def _joint(k=10):
    """one length of cane, radius 1 and height 1, with the swollen joint at its foot; uv v = 0..1 along it"""
    m = lathe([(1.0, 0), (1.10, .010), (1.16, .024), (1.02, .045), (.97, .10), (.96, .90), (1.0, 1.0)], k)
    m.uv = np.stack([np.arctan2(m.v[:, 2], m.v[:, 0]) / (2 * np.pi) + .5, m.v[:, 1]], 1)
    return m


def _bamboo(G, r0, n, h, seed, dry, detail):
    r = np.random.default_rng(seed * 37 + 53)
    a = np.arange(n) * _GA + r.uniform(0, 6.28)
    q = r0 * np.sqrt((np.arange(n) + .5) / n) * r.uniform(.85, 1.1, n)
    P_, R_, Z_, C_, K_ = [], [], [], [], []
    A_, B_, W_ = [], [], []
    pos, dr, tone = [], [], []
    m = _made(f"wd_joint{detail}", _joint, (12, 7, 5)[2 - detail])[1]
    cane = _ramp("#7fae3f", ("#4f8a34", "#7fae3f", "#a8c050", "#c9b84e"))
    for i in range(n):
        H = h * r.uniform(.72, 1.08) * (1 - .10 * q[i] / r0)
        R0 = .0052 * h * r.uniform(.80, 1.20) + .008
        ns = max(6, int(H / ((.36, .52, .95)[2 - detail] * (h / 8) ** .4)))
        t = np.r_[0, np.cumsum(np.interp(np.linspace(0, 1, ns), [0, .25, 1], [.55, 1.05, .85]))]
        t = t / t[-1]
        o = np.array([math.cos(a[i]), 0, math.sin(a[i])])
        s = np.array([-o[2], 0, o[0]]) * r.uniform(-.06, .06) * h
        arch = h * (.06 + .22 * (q[i] / r0) ** 1.3 * r.uniform(.6, 1.2))
        f = lambda t: o * q[i] + (o * arch + s)[None] * (t ** 2.3)[:, None] + _UP[None] * ((H * (t - .10 * t ** 3.2 * (arch / (.28 * h) + .4))) - .06)[:, None]
        p = f(t)
        w = R0 * (1 - .72 * t[:-1] ** 1.3)
        d = p[1:] - p[:-1]
        L = np.linalg.norm(d, axis=1)
        P_.append(p[:-1]), R_.append(_face(d, r.normal(0, 1, (ns, 3)))), Z_.append(np.stack([w, L * 1.004, w], 1))
        tn = np.full(ns, r.uniform(.1, .7)) + .12 * t[:-1] + (.5 if r.random() < dry else 0)
        C_.append(_pick(cane, tn, r, .04))
        # side twigs in pairs from the joints of the upper part, leaves on them
        for j in range(int(ns * (.38 if q[i] > .6 * r0 else .50)), ns + 1):
            for e in range((3, 2, 1)[2 - detail]):
                b = r.uniform(0, 6.28)
                g = _unit(np.array([math.cos(b), r.uniform(.35, 1.0), math.sin(b)]) + o * .45)
                l = h * r.uniform(.055, .115) * (1.15 - .5 * t[j])
                x = p[j]
                y = x + g * l
                A_.append(x), B_.append(y), W_.append(R0 * .22)
                for z in np.linspace(.45, 1, (3, 2, 2)[2 - detail]):
                    pos.append(x + (y - x) * z)
                    dr.append(_unit(g * .7 + r.normal(0, .55, 3) - _UP * (.25 + .5 * z)))
                    tone.append(.30 + .35 * t[j] + .22 * (q[i] / r0) * (g @ o) + r.normal(0, .10))
    P_, R_, Z_, C_ = np.vstack(P_), np.concatenate(R_), np.vstack(Z_), np.vstack(C_)
    G.leaf(f"wd_joint{detail}", m, "wd_culm", P_, R_, Z_, C_, leaf=False)
    A_, B_ = np.array(A_), np.array(B_)
    _sticks(G, "wd_stem", A_, (A_ + B_) / 2 + _UP * .02, B_, np.array(W_), np.array(W_) * .3, 3)
    pos, dr, tone = np.array(pos), np.array(dr), np.array(tone)
    F = _sprays(("wd_bam", detail), 3, (_SLIM, _SLIM, _SLIM2)[2 - detail], (7, 5, 4)[2 - detail], (.62, .75, .95)[2 - detail], spread=34, stem=.007 if detail == 2 else 0, droop=.30, roll=50)
    c = np.array([0, .6 * h, 0])
    _dress(G, r, f"wd_bam{detail}_", F, "wd_leaf_bamboo", pos, dr, tone, .045 * h * (h / 8) ** -.3 * (1, 1.6, 2.3)[2 - detail], _ramp(_LEAVES["wd_leaf_bamboo"][0], ("#3a6a2a", "#6c9c36", "#9cc44e", "#cfdc7c")), c, vary=.10)
    if detail:                                                     # sheaths and young shoots at the foot, dry leaves on the ground
        k = 7 if detail == 2 else 4
        b, z = r.uniform(0, 6.28, k), r0 * r.uniform(.5, 1.25, k)
        cone = _made("wd_shoot", lambda: lathe([(1.0, -.1), (1.05, .10), (.88, .32), (.93, .34), (.68, .60), (.72, .62), (.38, .85), (.02, 1.0)], 9).flat())[1]
        G.leaf("wd_shoot", cone, "wd_nut_b", np.stack([np.cos(b) * z, 0 * b, np.sin(b) * z], 1), _face(_UP + r.normal(0, .08, (k, 3)), [1, 0, 0]), np.stack([(w_ := r.uniform(.030, .055, k)), w_ * r.uniform(5, 11, k), w_], 1), _pick(_ramp("#8a5c34", ("#6e4a2c", "#a87a44", "#a8b45a")), r.random(k), r, .05), leaf=False)
    return dict(height=float(P_[:, 1].max()), radius=r0, crown=float(np.linalg.norm(pos[:, [0, 2]], axis=1).max()), canes=n)


def bamboo(S, at=(0, 0, 0), r=1.5, n=24, h=8.0, seed=1, dry=.12, detail=2, node=None, leafnode=None):
    """a clump of n jointed canes in a circle of radius r, arching outwards, with leafy tops, a few young shoots at the foot. dry: share of old yellow canes.
    About 175,000 triangles at detail 2, 47,000 at 1, 13,000 at 0 (24 canes). Returns height, radius, crown radius"""
    G = _Grow()
    q = _bamboo(G, r, n, h, seed, dry, detail)
    G.write(S, at, node, leafnode)
    return q


# ---------------------------------------------------------------- 14. forests
def _one(G, kind, h, seed, detail, season="summer", snow=0.0):
    """one tree of any kind into G; returns the radius of its crown"""
    if kind == "pine":
        return _pine(G, h, seed, detail, snow, .42, False)["crown"]
    if kind == "spruce":
        return _spruce(G, h, seed, detail, snow, .06)["crown"]
    if kind in ("round", "spreading", "tall"):
        return _broadleaf(G, h, seed, kind, season, 0, None, None, detail)["crown"]
    if kind == "birch":
        Q = _birch(G, h, seed, detail, season)
        return float(Q["rad"][0])
    if kind == "willow":
        return _willow(G, h, seed, season, .7, detail)["crown"]
    if kind == "cypress":
        return _cypress(G, h, seed, 1.0, detail)["crown"]
    if kind in ("apple", "orange", "cherry"):
        return _fruit_tree(G, h, seed, kind, season == "spring", season, 0, None, None, detail)["crown"]
    if kind == "olive":
        return _olive(G, h, seed, True, detail)["crown"]
    if kind == "dead":
        _dead_tree(G, h, seed, detail, False)
        return .25 * h
    if kind == "coconut":
        return _coconut(G, h, seed, .12 + .05 * (seed % 5), True, detail)["crown"]
    if kind == "date":
        return _datepalm(G, h, seed, .03, True, detail)["crown"]
    if kind == "baobab":
        return _baobab(G, h, seed, season, detail)["crown"]
    if kind == "jungle":
        return _jungle(G, h, seed, detail > 0, detail)["crown"]
    if kind == "bamboo":
        return _bamboo(G, .14 * h, 14, h, seed, .1, detail)["crown"]
    raise ValueError(f"no tree called {kind}; there are: {', '.join(_H)}")


# usual heights of the kinds in a grove
_H = {"pine": 16, "spruce": 12, "round": 10, "spreading": 11, "tall": 13, "birch": 12, "willow": 9, "cypress": 11, "apple": 4.5, "orange": 4.2, "cherry": 5, "olive": 5, "dead": 8, "coconut": 9, "date": 8.5, "baobab": 13, "jungle": 24, "bamboo": 8}


def _bushes(G, r, x, y, z, h, cols, mat, wide=1.0, n=60, leaf=.17, low=.0):
    """leafy undergrowth: heaps of sprays, each heap on its own bunch of stems; x, y, z: places, h: heights, wide: half width against the height, low: bare part at the foot (0..1)"""
    k = len(x)
    d = np.vstack([_ball(r, n, -.05 if not low else -.9) for _ in range(k)])
    i = np.repeat(np.arange(k), n)
    H = np.asarray(h)[i]
    c = np.stack([x, y, z], 1)[i]
    m = H * (0 if not low else (1 + low) / 2)
    p = c + _UP * m[:, None] + d * np.stack([H * wide, H * (.92 if not low else (1 - low) / 2), H * wide], 1) * (r.uniform(.45, 1.0, (len(i), 1)) ** .5)
    g = r.random(len(i)) < (.4 if not low else .14)
    _sticks(G, "wd_twig", (c - _UP * .1)[g], (c * [.55, .4, .55] + p * [.45, .6, .45])[g], p[g], (.008 + .006 * H)[g], .006, 3)
    F = _leafkit(0)[1]
    t = .30 + .36 * d[:, 1] + r.normal(0, .12, len(i))
    _dress(G, r, _leafkit(0)[0], F, mat, p, _unit(d + _UP * .35), t, (H * leaf) ** .7 * 1.15, _ramp(_LEAVES[mat][0], cols), [0, -50, 0])


_WALLS = {"mixed": ("round", "tall", "spruce", "round", "birch", "pine"), "conifer": ("spruce", "pine", "spruce"), "broadleaf": ("round", "tall", "spreading", "round"), "jungle": ("jungle", "round", "jungle", "tall")}


def forest_wall(S, path, h=14.0, kind="mixed", seed=1, deep=6.0, H=None, season="summer", snow=0.0, step=None, detail=0, shadow=False, leafnode=None):
    """a deep belt of background trees along (x, z) points: a loose front row with trunks to be seen, closer rows behind it, bushes between them and dark young growth at the back, so that no sky shows through. kind: mixed, conifer, broadleaf, jungle, or a tuple of kinds.
    deep: metres the belt goes back; it grows to the left side of the path as you walk along it (from -x to +x: away from a camera that looks towards -z; deep < 0: to the other side).
    H(x, z): height of the ground. step: metres between trees in a row (default .34 h). season and snow as for the trees. detail 0: for 25 m away and more; 1: finer front row, for 12 m and more.
    About 3,600 triangles per metre at h=14, detail 0. Returns the number of trees"""
    r = np.random.default_rng(seed * 31 + 59)
    kinds = _WALLS[kind] if isinstance(kind, str) else tuple(kind)
    conif = all(k in ("pine", "spruce") for k in kinds)
    P = np.asarray(path, float)[:, [0, -1]]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    step = step or .34 * h
    nrow = max(2, int(round(abs(deep) / (.30 * h))) + 1)
    lib = {}
    G = _Grow()
    n = 0

    def place(s, off):
        e = .5
        s = np.clip(s, 0, L[-1])
        x, z = np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])
        tx, tz = np.interp(s + e, L, P[:, 0]) - np.interp(s - e, L, P[:, 0]), np.interp(s + e, L, P[:, 1]) - np.interp(s - e, L, P[:, 1])
        q = np.hypot(tx, tz) + 1e-9
        x, z = x + tz / q * off, z - tx / q * off
        return x, z, np.zeros_like(x) if H is None else np.broadcast_to(np.asarray(H(x, z), float), x.shape)

    def tree(k, v, d, hh):
        if (k, v, d, hh) not in lib:
            lib[k, v, d, hh] = _Grow()
            _one(lib[k, v, d, hh], k, hh, seed * 7 + v * 5 + 1, d, season, snow)
        return lib[k, v, d, hh]
    for row in range(nrow):
        back = conif and row == nrow - 1                           # a conifer wood ends in a tight row of spruces, green to the ground
        m = max(1, int(round(L[-1] / (step * (.55 if back else 1.0 if row else 1.15)))))
        s = (np.arange(m) + .5 * (row % 2) + .25 + r.uniform(-.22, .22, m)) * L[-1] / m
        x, z, y = place(s, np.sign(deep) * (abs(deep) * row / (nrow - 1) + r.uniform(-.10, .10, m) * h * .5))
        for i in range(m):
            k = "spruce" if back else kinds[int(r.integers(0, len(kinds)))]
            g = tree(k, int(r.integers(0, 3)), detail if row == 0 else 0, h * {"spruce": .95, "pine": 1.08, "birch": .92, "jungle": 1.15, "bamboo": .8}.get(k, 1.0))
            G.stamp(g, (x[i], y[i] - .02 * h, z[i]), r.uniform(0, 360), r.uniform(.80, 1.10) * (1 + .05 * row))
            n += 1
    if conif:                                                      # young spruces between the trunks
        m = max(2, int(round(L[-1] / (.20 * h))))
        s = (np.arange(m) + .5 + r.uniform(-.4, .4, m)) * L[-1] / m
        x, z, y = place(s, np.sign(deep) * abs(deep) * r.uniform(.25, .9, m))
        for i in range(m):
            G.stamp(tree("spruce", int(r.integers(0, 2)), 0, .36 * h), (x[i], y[i] - .01 * h, z[i]), r.uniform(0, 360), r.uniform(.45, 1.15))
    else:
        cols, dark, mat = ("#1a4226", "#336a30", "#5f9438"), ("#153a24", "#24522a", "#3c7234"), "wd_leaf"
        if season == "autumn":
            cols, dark, mat = ("#6a3216", "#b0641f", "#d99a34"), ("#4a2412", "#8a4a1c", "#b87428"), "wd_leaf_autumn"
        if season != "winter":
            jg = "jungle" in kinds
            # (metres between heaps, height, half width, bare foot, place in the depth of the belt, sprays each, colours)
            for gap, hh, wide, low, at, k, c in ((.17, .72 if jg else .62, .24, .10, 1.10, 150, dark), (.13, .20, .60, 0, .85, 55, dark), (.22, .13, .75, 0, .45, 50, cols), (.40, .07, .80, 0, .06, 34, cols)):
                m = max(2, int(round(L[-1] / (gap * h))))
                s = (np.arange(m) + .5 + r.uniform(-.35, .35, m)) * L[-1] / m
                x, z, y = place(s, np.sign(deep) * (abs(deep) * at + r.uniform(-.05, .05, m) * h))
                _bushes(G, r, x, y, z, h * hh * r.uniform(.72, 1.25, m), c, mat, wide, k, .13 if low else .30, low)
    G.write(S, (0, 0, 0), None, leafnode, shadow)
    return n


def grove(S, inside, box, n, kinds=("round", "birch", "spruce"), H=None, seed=1, detail=1, h=None, season="summer", snow=0.0, gap=1.0, avoid=(), leafnode=None):
    """n trees spread over an area: inside(x, z) -> True where they may stand (None: everywhere in the box), box = (x0, x1, z0, z1), never two in the same place. kinds: pine, spruce, round, spreading, tall, birch, willow, cypress, apple, orange,
    cherry, olive, dead, coconut, date, baobab, jungle, bamboo; name one twice to get more of it. H(x, z): height of the ground. h: height of the trees in metres (default: the usual one of each kind), or a dict per kind.
    gap: distance factor (1: crowns just meet, .7: they grow into each other). avoid: list of (x, z, radius) to leave free. A few shapes per kind are grown and set down turned and scaled, so hundreds are cheap.
    Returns a list of (x, y, z, kind, height)"""
    r = np.random.default_rng(seed * 29 + 61)
    lib, G, out = {}, _Grow(), []
    kinds = tuple(kinds)
    nv = 3 if n > 6 else 2
    for k in dict.fromkeys(kinds):
        hk = (h.get(k, _H[k]) if isinstance(h, dict) else h) or _H.get(k, 10)
        for v in range(nv):
            g = _Grow()
            lib[k, v] = (g, _one(g, k, hk, seed * 11 + v * 7 + 3, detail, season, snow), hk)
    x0, x1, z0, z1 = box
    got = np.zeros((0, 3))
    tries = 0
    while len(out) < n and tries < n * 400:
        tries += 1
        x, z = r.uniform(x0, x1), r.uniform(z0, z1)
        if inside is not None and not bool(np.all(inside(x, z))):
            continue
        k, v = kinds[int(r.integers(0, len(kinds)))], int(r.integers(0, nv))
        g, c, hk = lib[k, v]
        s = r.uniform(.80, 1.15)
        R = c * s * (.92 if tries < n * 200 else .70) * gap
        if any((x - a) ** 2 + (z - b) ** 2 < (q + .15 * R) ** 2 for a, b, q in avoid):
            continue
        if len(got) and np.any(np.hypot(got[:, 0] - x, got[:, 1] - z) < (got[:, 2] + R) * .80):
            continue
        y = 0.0 if H is None else float(np.asarray(H(np.array([x]), np.array([z]))).ravel()[0])
        if H is not None:                                          # on a slope the foot goes down to the lowest side
            e = .035 * hk * s
            y = min(y, *(float(np.asarray(H(np.array([x + a]), np.array([z + b]))).ravel()[0]) + .3 * e for a, b in ((e, 0), (-e, 0), (0, e), (0, -e))))
        G.stamp(g, (x, y, z), r.uniform(0, 360), s)
        got = np.vstack([got, [x, z, R]])
        out.append((round(x, 3), round(y, 3), round(z, 3), k, round(hk * s, 2)))
    G.write(S, (0, 0, 0), None, leafnode)
    return out
