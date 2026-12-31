"""Scenery of an old kingdom on a desert river: houses, palms, water jars, quarry, river, pyramids. Made by code.

Every function adds real geometry to S at the place it is given; none creates a place by itself. Metres, y up, ground y = 0.
A piece stands at `at` and is turned by `yaw` (degrees round y); at yaw 0 its front looks towards +z, the default camera side.
Materials and painted surfaces are named dk_...; mats(S) is called by every function and is safe to call again.

  mats(S)
  stele(S, text, at, yaw=0, h=2.6, node=None, both=True)        round-topped number stone, raised red numerals
  jar_stand(S, at, yaw=0, n=4, seed=1)   water_jar(S, at, r=.3)  clay water jars
  hut(S, at, yaw=0, w=5, d=4, h=3, seed=1)                       mud-brick house
  palm_grove(S, at, n=5, r=4, seed=1)                            date palms with undergrowth
  blocks(S, at, n=6, r=3, seed=1)                                quarried stone blocks
  work_gear(S, at, yaw=0, seed=1)                                levers, rollers, mallets, ropes, baskets, hand sledge
  shade(S, at, yaw=0, w=3.2, d=2.6, color="#b8442e")             striped canopy on four poles; stand at local (0, SHADE_Y, 0)
  chair(S, node, at, yaw=0, color="#b8442e", gold=False)         carrying chair; the rider is at local (0, SEAT_Y, 0)
  vat_cart(S, node, at, yaw=0)                                   sledge with three vats, child nodes node_v0..2 tip with rot z < 0
  quarry(S, at, yaw=0, w=60, h=14, seed=1)                       cut stone wall with benches
  nile(S, z, x0=-120, x1=120)                                    far river band, boats on nodes dk_boat0, dk_boat1
  pyramids(S, spots)                                             far pyramids [(x, z, size)]
  scatter(S, x0, x1, z0, z1, clear=None, seed=1, rocks=260, pebbles=420, tufts=160)
  banner(S, at, h=4, color="#b8442e", node=None)                 pole with a long streamer
"""
import math

import cv2
import numpy as np

import props as P
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, sheet, sphere, tube


SHADE_Y = .29                                                     # top of the dais under shade(): a person stands at local (0, SHADE_Y, 0)
SEAT_Y = .52                                                      # chair(): the rider's feet, above the chair's node
SEAT_H = .42                                                      # chair(): top of the seat cushion above SEAT_Y (the seat is just behind the rider, towards -z)
CHAIR_GRIP = [(-2.05, .40, .50), (-2.05, .40, -.50), (2.05, .40, .50), (2.05, .40, -.50)]   # chair(): pole ends for bearers' hands
DECK_Y = .47                                                      # vat_cart(): top of the deck
VAT_R, VAT_RT, VAT_H = .62, .57, 1.30                             # a vat: radius at the foot and at the mouth, height
VAT_X = .28                                                       # the vats' centre line across the sledge
VAT_Z = (-1.55, 0.0, 1.55)                                        # the three vats along the sledge
VAT_PIVOT = [(VAT_X + VAT_R, DECK_Y + .012, z) for z in VAT_Z]     # where the child nodes node_v0..2 sit: each vat's lower front (+x) edge
VAT_MOUTH = [(VAT_X, DECK_Y + .012 + VAT_H, z) for z in VAT_Z]     # middle of each mouth while the vat stands upright, in the sledge's own metres
VAT_LIP = (-(VAT_R - VAT_RT), VAT_H, 0.0)                         # the pouring lip in a vat node's own metres
VAT_GRIP = (-2 * VAT_R - .25, 1.30, 0.0)                          # top of the tipping lever, in a vat node's own metres (true while the vat stands upright)
CART_STAND = (-.62, DECK_Y)                                       # a tipper stands on the deck behind vat k at local (CART_STAND[0], CART_STAND[1], VAT_Z[k])


def vat_lip(k, tip=0.0):
    """where water leaves vat k (0..2) when its node is turned to rot [0, 0, -tip]; in the sledge's own metres"""
    a = math.radians(-tip)
    x, y = VAT_LIP[0], VAT_LIP[1]
    p = VAT_PIVOT[k]
    return (p[0] + x * math.cos(a) - y * math.sin(a), p[1] + x * math.sin(a) + y * math.cos(a), p[2])


# ---------------------------------------------------------------- small helpers
def _hx(c, k):
    return "#%02x%02x%02x" % tuple(int(min(255, max(0, v * k))) for v in T.rgb(c))


def _join(ms):
    ms = [m for m in ms if len(m.v)]
    k = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + q for m, q in zip(ms, k)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


def _both(m):
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


class _G:
    """collects shapes in an object's own metres and adds ONE mesh per material (and moving part) when done"""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0, node=None):
        s.S, s.at, s.yaw, s.node, s.b = S, tuple(float(v) for v in at), float(yaw), node, {}
        if node:
            S.node(node, s.at, (0, yaw, 0))

    def add(s, m, mat, at=None, rot=None, scale=None, shadow=True, node=None):
        if at is not None or rot is not None or scale is not None:
            m = m.move(at or (0, 0, 0), rot or (0, 0, 0), 1.0 if scale is None else scale)
        s.b.setdefault((mat, shadow, node or s.node), []).append(m)

    def world(s, p):
        a = math.radians(s.yaw)
        return (s.at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), s.at[1] + p[1], s.at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))

    def done(s):
        for (mat, sh, node), ms in s.b.items():
            if node:
                s.S.add(_join(ms), mat, node=node, shadow=sh)
            else:
                s.S.add(_join(ms), mat, s.at, (0, s.yaw, 0), shadow=sh)
        s.b = {}


def _hoop(r, y=0.0, t=.02, n=18, seg=5):
    """a closed ring lying flat at height y (a rope hoop): no seam"""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, 2 * np.pi, seg + 1))
    m = sheet(np.stack([np.cos(a) * (r + t * np.cos(b)), y + t * np.sin(b), np.sin(a) * (r + t * np.cos(b))], 2))
    m.uv = np.stack([a * r, b * t], 2).reshape(-1, 2)
    return m.outward((0, y, 0)) if r < t * 1.01 else _out_ring(m, r, y)


def _out_ring(m, r, y):
    """turn a ring's surface outwards (away from its core circle)"""
    c = m.v * [1, 0, 1]
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9) * r + [0, y, 0]
    a, b, d = (m.v[m.i[:, k]] for k in range(3))
    f = np.cross(b - a, d - a)
    if np.sum(f * ((a + b + d) / 3 - (c[m.i[:, 0]] + c[m.i[:, 1]] + c[m.i[:, 2]]) / 3)) < 0:
        return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    return m


def _lash(r, t=.013, turns=3):
    """a rope binding round a pole standing along y, centred on y = 0"""
    return _join([_hoop(r + t * .6, (k - (turns - 1) / 2) * t * 1.7, t, 10, 4) for k in range(turns)])


def _taper(w, h, d, tw, td=None, bevel=.03):
    """a block whose sides lean in: the top is 2 * tw narrower and 2 * td shallower"""
    td = tw if td is None else td
    b = box(w, h, d, bevel)
    v = b.v.copy()
    k = v[:, 1] / h
    v[:, 0] *= 1 - k * 2 * tw / w
    v[:, 2] *= 1 - k * 2 * td / d
    return Mesh(v, b.i)


_ROCK = {}


def _rockset(lo=False):
    """eight rough stones, made once"""
    if lo not in _ROCK:
        r, out = np.random.default_rng(77 + lo), []
        for _ in range(8):
            m = sphere(1, 6 if lo else 9, 4 if lo else 6, .7)
            u, inv = np.unique(np.round(m.v, 3), axis=0, return_inverse=True)
            out.append(Mesh(m.v + r.normal(0, .13, (len(u), 3))[inv.ravel()], m.i).flat())
        _ROCK[lo] = out
    return _ROCK[lo]


def _strew(pts, sizes, r, lo=False, flat=(.45, .9)):
    """stones at (x, y, z) points; y is the ground under each"""
    R = _rockset(lo)
    out = []
    for (x, y, z), s in zip(pts, sizes):
        f = r.uniform(*flat)
        out.append(R[int(r.integers(0, 8))].move((x, y + s * f * .22, z), (r.uniform(-12, 12), r.uniform(0, 360), 0), (s * r.uniform(.8, 1.3), s * f, s * r.uniform(.8, 1.2))))
    return _join(out)


def _blob(at, rx, rz, wob=.16, seed=1):
    """an irregular flat patch lying at `at`, facing up"""
    q = np.random.default_rng(seed)
    ph = q.uniform(0, 6, 4)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    f = 1 + wob * sum(k * np.sin(a * n + p) for k, n, p in zip((1, .7, .45, .35), (3, 5, 9, 14), ph))
    v = np.vstack([[[at[0], at[1], at[2]]], np.stack([at[0] + np.cos(a) * f * rx, np.full(48, at[1]), at[2] + np.sin(a) * f * rz], 1)])
    m = Mesh(v, [[0, 1 + (k + 1) % 48, 1 + k] for k in range(48)], np.tile([0, 1., 0], (49, 1)), v[:, [0, 2]])
    return m


def _coil(r=.42, turns=4, t=.045):
    a = np.linspace(0, turns * 2 * np.pi, turns * 20)
    return tube(np.stack([np.cos(a) * r * (1 + .05 * np.sin(a * .7)), t + a / (turns * 2 * np.pi) * t * 5.5, np.sin(a) * r], 1), t, 6)


# ---------------------------------------------------------------- painted surfaces
def _tx_lime(base="#dcc095", dark="#b39266", light="#ecd8ae", n=1024, seed=311):
    """limestone dressed with a chisel: short cuts that all run one way, a few pits"""
    x = T.blotch(base, dark, light, n, 6, seed, 46, _hx(base, .9)).astype(np.float32)
    a = T.strokes(n, 5200, 30, 3, .95, .22, seed + 1)
    b = T.strokes(n, 1500, 44, 4, -.5, .30, seed + 2)
    return T.done(x * (1 + .16 * np.clip(a, -1, .5) + .08 * np.clip(b, -1, .3))[..., None])


def _tx_quarry(n=1024, seed=331):
    """a cut quarry face: level beds, long pick grooves running down, a few cut joints and stains"""
    x = T.blotch("#cdaa7a", "#a17d50", "#e1c698", n, 4, seed, 30, "#b8976a").astype(np.float32)
    r = np.random.default_rng(seed)
    v = np.linspace(0, 1, n, endpoint=False)[:, None] + (T.noise(n, 5, seed + 1, 3) - .5) * .012
    beds = np.sort(r.uniform(0, 1, 9))
    d = np.full(v.shape, 1.0, np.float32)
    for b_ in beds:
        d = np.minimum(d, np.abs(((v - b_ + .5) % 1) - .5))
    x = x * (1 - .34 * np.clip(1 - d / .006, 0, 1) + .12 * np.clip(1 - np.abs(d - .011) / .005, 0, 1))[..., None]
    tool = T.strokes(n, 3000, 120, 3, np.pi / 2 + .14, .07, seed + 2)
    x = T.done(x * (1 + .17 * np.clip(tool, -1, .4))[..., None] * (1 - .16 * np.clip(T.noise(n, 6, seed + 3, 4) * 2 - 1.1, 0, 1))[..., None])
    for _ in range(4):
        cx, y0 = int(r.integers(0, n)), int(r.integers(0, n // 2))
        cv2.line(x, (cx, y0), (cx + int(r.normal(0, 8)), y0 + int(r.integers(n // 5, n // 2))), T.hx("#8a6a44"), 3, cv2.LINE_AA)
    return x


def _tx_mud(n=1024, seed=341):
    """sun-dried mud bricks, half hidden under patches of smooth mud plaster"""
    br = T.bricks("#a9774b", "#7d5837", n, 14, seed).astype(np.float32)
    pl = T.blotch("#b5855a", "#8f633b", "#c79a68", n, 5, seed + 1, 40, "#9a7048").astype(np.float32)
    m = np.clip((T.noise(n, 4, seed + 2, 4) - .50) * 7, 0, 1)
    e = np.clip(1 - np.abs(m - .5) / .5, 0, 1)
    x = br + (pl - br) * m[..., None]
    return T.done(x * (1 - .22 * e)[..., None])


def _tx_reed(n=512, seed=351):
    """a mat of reeds lying side by side, tied with cords"""
    r = np.random.default_rng(seed)
    k, u = 46, np.arange(n)
    col = r.uniform(.76, 1.12, k)[u * k // n]
    prof = .70 + .30 * np.sin((u * k / n % 1) * np.pi)
    x = T.done(T.rgb("#c4a052")[None, None, :] * (col * prof)[None, :, None] * (.88 + .24 * T.noise(n, 30, seed, 2))[..., None])
    for y in (n // 8, 3 * n // 8, 5 * n // 8, 7 * n // 8):
        cv2.line(x, (0, y), (n, y), T.hx("#6b4a26"), 7)
        cv2.line(x, (0, y - 4), (n, y - 4), T.hx("#dcbc70"), 2)
    return x


def _tx_clay(base="#b9643a", n=1024, seed=361):
    """fired clay with the marks of the wheel"""
    x = T.blotch(base, _hx(base, .70), _hx(base, 1.2), n, 5, seed, 26, _hx(base, .8)).astype(np.float32)
    return T.done(x * (1 + .11 * T.strokes(n, 1400, 260, 3, 0, .02, seed + 1))[..., None])


def _tx_stave(n=1024, seed=371):
    """boards standing side by side"""
    return np.ascontiguousarray(np.rot90(T.planks("#a06c38", n, 8, seed, "#3a2414", False)))


def _tx_pyr(n=1024, seed=381):
    return T.bricks("#c7a06a", "#9c7c52", n, 16, seed)


def _tx_rubble(n=1024, seed=391):
    return T.stones(("#cbb087", "#b39468", "#d8c099", "#a48a66"), n, 20, seed, "#6f5a40")


def _tx_crag(n=1024, seed=396):
    """weathered natural rock: level bands of different tone with thin shadowed ledges, stains running down; no drawn cracks"""
    r = np.random.default_rng(seed)
    b = np.sort(r.uniform(0, 1, 15))
    wob = (T.noise(n, 4, seed + 1, 4) - .5) * .05 + (T.noise(n, 26, seed + 2, 3) - .5) * .008
    y = (np.linspace(0, 1, n, endpoint=False)[:, None] + wob) % 1
    k = np.searchsorted(b, y) % len(b)
    t = r.uniform(.15, .9, len(b))[k]
    lo, hi = np.r_[b[-1] - 1, b[:-1]][k], b[k]
    d = np.minimum(np.abs(y - lo), np.abs(hi - y))
    f = np.clip(t * .50 + .32 * T.noise(n, 8, seed + 3, 5) + .10 * T.strokes(n, 3000, 150, 7, 0, .08, seed + 4) + .06, 0, 1)
    x = T.paint("#c8a674", "#9b7a50", "#dfc596", f)
    x = x * (1 - .20 * np.clip(T.noise(n, 12, seed + 5, 3) * T.strokes(n, 700, 420, 22, np.pi / 2, .04, seed + 6), 0, 1))[..., None]
    x = x * (1 - .36 * np.clip(1 - d / .0035, 0, 1) + .13 * np.clip(1 - np.abs(d - .007) / .004, 0, 1))[..., None]
    return T.done(x)


def _sand_mat(S, ground=None):
    """the material ripple mounds are made of: the place's own ground when it has one"""
    for k in (ground, "dsand", "dk_sand"):
        if k and k in S.mats:
            return k
    import desert
    S.mat("dk_sand", "#ffffff", T.get(S.texdir, "dsand", desert._sandtex), 11.0, .95, bump=.55)
    return "dk_sand"


def _cloth(S, color):
    """striped cloth in the given colour and sand yellow"""
    k = "dk_cloth_" + color[1:]
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.print_cloth, color, "#e0c58a", 512, 6), 1.2, .9)
    return k


def mats(S):
    """the kit's materials; safe to call more than once"""
    if "dk_lime" in S.mats:
        return
    if "wood" not in S.mats:
        P.mats(S)
    g = lambda name, fn, *a, **k: T.get(S.texdir, "dk_" + name, fn, *a, **k)
    S.mat("dk_lime", "#ffffff", g("lime2", _tx_lime), 1.5, .9, bump=.8)
    S.mat("dk_block", "#f3e4d0", g("lime2", _tx_lime), 2.2, .9, bump=.7)
    S.mat("dk_quarry", "#ffffff", g("quarry", _tx_quarry), 7.0, .95, bump=.8)
    S.mat("dk_crag", "#ffffff", g("crag2", _tx_crag), 16.0, .95, bump=.7)
    S.mat("dk_rubble", "#ffffff", g("rubble", _tx_rubble), 2.6, .95, bump=.6)
    S.mat("dk_mud", "#ffffff", g("mud", _tx_mud), 2.4, .95, bump=.6)
    S.mat("dk_plaster", "#ffffff", g("plaster", T.blotch, "#b5855a", "#8f633b", "#c79a68", 1024, 5, 342, 40, "#9a7048"), 3.0, .95, bump=.4)
    S.mat("dk_reed", "#ffffff", g("reed", _tx_reed), .9, .9, bump=.5)
    S.mat("dk_clay", "#ffffff", g("clay", _tx_clay), .8, .85, bump=.3)
    S.mat("dk_clay_wet", "#9c8478", g("clay", _tx_clay), .8, .45, bump=.3)
    S.mat("dk_clay_dk", "#8f4a2c", rough=.8)
    S.mat("dk_stave", "#ffffff", g("stave", _tx_stave), 2 * math.pi * VAT_R / 3, .75, bump=.6)
    S.mat("dk_vatin", "#2c1c12", rough=.9)
    S.mat("dk_water", "#ffffff", g("water", T.water, "#1c5f94", "#2f8cc4", "#cdeef7", 1024, 411), 1.6, .12, bump=.4, flow=(.02, .012))
    S.mat("dk_nile", "#ffffff", g("water", T.water, "#1c5f94", "#2f8cc4", "#cdeef7", 1024, 411), 30.0, .14, flow=(.006, .002))
    S.mat("dk_field", "#ffffff", g("field", T.fields, 1024, 6, 401), 46.0, .95)
    S.mat("dk_pyr", "#ffffff", g("pyr", _tx_pyr), 9.0, .95)
    S.mat("dk_pyr_sh", "#a79ab4", g("pyr", _tx_pyr), 9.0, .95)
    for n, c, ro, me in (("dk_red", "#7c2f1c", .7, 0), ("dk_blue", "#2c7c8c", .6, 0), ("dk_ochre", "#c98a2a", .6, 0), ("dk_gold", "#d8a23a", .35, .7), ("dk_copper", "#b8683a", .4, .6),
                         ("dk_thorn_a", "#b7994a", .9, 0), ("dk_thorn_b", "#8c7a3c", .9, 0), ("dk_frond", "#a98a45", .9, 0), ("dk_bone", "#d8ccb0", .8, 0), ("dk_chip", "#d6bb8e", .9, 0),
                         ("dk_peb_a", "#b48c5c", .9, 0), ("dk_peb_b", "#9c7c58", .9, 0), ("dk_peb_c", "#c8aa7e", .9, 0), ("dk_reed_g1", "#6f9a3c", .85, 0), ("dk_reed_g2", "#4a7a30", .85, 0),
                         ("dk_sail", "#d6c59c", .9, 0), ("dk_damp", "#8a6038", .5, 0), ("dk_bank", "#7a6238", .9, 0), ("dk_roof", "#8f6a48", .95, 0), ("dk_date", "#c9762a", .6, 0)):
        S.mat(n, c, rough=ro, metal=me)
    S.mat("dk_dark", "#2b1d1c", kind="flat")


# ---------------------------------------------------------------- raised letters and pictures
_GL = {}


def _glyphs(text):
    """outlines of the caption font's letters, 1 high, standing on y = 0 and centred on x; a letter with a hole is cut through the hole so every piece is a plain outline"""
    if text not in _GL:
        from PIL import Image, ImageDraw, ImageFont
        f = ImageFont.truetype(T.FONT, 400)
        x0, y0, x1, y1 = f.getbbox(text)
        k, gap, cur, parts = 1.0 / (y1 - y0), 14, 0, []
        for ch in text:
            wide = f.getlength(ch)
            if ch != " ":
                im = Image.new("L", (int(wide) + 80, y1 + 80), 0)
                ImageDraw.Draw(im).text((40, 20), ch, font=f, fill=255)
                a = (np.array(im) > 127).astype(np.uint8)
                C, H = cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                cuts = [int(c[:, 0, 1].mean()) for c, h in zip(C, H[0]) if h[3] >= 0]
                rows = [0, *sorted(cuts), a.shape[0]]
                for u, v in zip(rows, rows[1:]):
                    b = np.zeros_like(a)
                    b[u:v + 1] = a[u:v + 1]
                    for c in cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                        q = cv2.approxPolyDP(c, 1.6, True)[:, 0].astype(float)
                        if len(q) >= 3:
                            parts.append(np.c_[(cur + q[:, 0] - 40) * k, (y1 + 20 - q[:, 1]) * k])
            cur += wide + gap
        _GL[text] = [q - [(cur - gap) * k / 2, 0] for q in parts]
    return _GL[text]


def letters(text, high, depth):
    """thick block letters standing on y = 0, centred on x and on z; traced from the caption font"""
    return [extrude(q * high, depth) for q in _glyphs(text)]


def _arch(w2, y0, y1, n=24):
    """outline of a round-topped slab, half width w2, from y0 up to y1"""
    a = np.linspace(0, np.pi, n)
    return np.vstack([[(w2, y0)], np.stack([np.cos(a) * w2, y1 - w2 + np.sin(a) * w2], 1), [(-w2, y0)]])


def _band(o, i, z0, z1):
    """a raised frame between an outer and an inner outline (same number of points, counter-clockwise), from z0 out to z1"""
    V, I = [], []
    n = len(o)
    for k in range(n):
        j = (k + 1) % n
        a, b, c, d = o[k], o[j], i[j], i[k]
        for quad, flip in (([(a, z1), (b, z1), (c, z1), (d, z1)], 0), ([(a, z0), (b, z0), (b, z1), (a, z1)], 0), ([(d, z0), (c, z0), (c, z1), (d, z1)], 1)):
            q = len(V)
            V += [(p[0], p[1], z) for p, z in quad]
            I += [[q, q + 2, q + 1], [q, q + 3, q + 2]] if flip else [[q, q + 1, q + 2], [q, q + 2, q + 3]]
    return Mesh(V, I).flat()


def _man(hh, d):
    """a walking man as on a tomb wall: a raised picture hh high, striding towards +x"""
    c = lambda cx, cy, r, n=10: [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    polys = [c(.02, .90, .088), [(-.07, .52), (.09, .52), (.11, .80), (-.09, .80)], [(-.10, .36), (.14, .36), (.09, .54), (-.07, .54)],
             [(-.20, 0), (-.11, 0), (0, .38), (-.08, .38)], [(-.20, 0), (-.04, 0), (-.04, .045), (-.20, .045)], [(.14, 0), (.23, 0), (.10, .38), (.02, .38)], [(.14, 0), (.31, 0), (.31, .045), (.14, .045)],
             [(.07, .72), (.30, .60), (.31, .655), (.09, .80)], [(-.07, .78), (-.22, .58), (-.17, .56), (-.02, .72)]]
    return _join([extrude(np.array(p) * hh, d) for p in polys])


def _zig(w, amp, t, n):
    """the water sign: a zigzag line as a raised band"""
    x = np.linspace(-w / 2, w / 2, 2 * n + 1)
    y = np.where(np.arange(2 * n + 1) % 2, amp, 0.0)
    return np.vstack([np.stack([x, y + t], 1), np.stack([x, y], 1)[::-1]])


def stele(S, text, at, yaw=0, h=2.6, node=None, both=True):
    """a round-topped limestone marker on a stepped base, h high over all, with `text` in big raised numerals painted red-brown,
    a raised border, a winged sun above, a row of small walking men on a rope and the zigzag water sign below.
    both = the carving is on the back as well. With node= everything is built on that moving part (made here, at `at`).
    Returns {"w": width of the slab, "base": width of the bottom step (two steles side by side need their middles at least this far apart, better + .4),
    "numeral": height of the numerals, "top": world point on top}"""
    mats(S)
    g = _G(S, at, yaw, node)
    bh, D = .40, .34
    H = h - bh
    k = H / 2.2
    nh = max(.62, .66 * k)
    gl = _glyphs(text)
    tw = 2 * max(float(np.abs(q[:, 0]).max()) for q in gl) * nh
    Wd = max(H * .64, tw + .56)
    r = Wd / 2
    g.add(box(Wd + .74, .22, D + .86, .035), "dk_block")
    g.add(box(Wd + .36, .20, D + .44, .035), "dk_lime", (0, .205, 0))
    g.add(extrude(_arch(r, 0, H, 30), D), "dk_lime", (0, bh - .01, 0))
    zf = D / 2
    sides = ((1, 0), (-1, 180)) if both else ((1, 0),)

    def face(m, mat, x, y, d):                                    # a raised piece d thick, centred on z, sunk 1 cm into the face
        for s, turn in sides:
            g.add(m, mat, (s * x, bh + y, s * (zf + d / 2 - .010)), (0, turn, 0))
    bd = _band(_arch(r - .045, .045, H - .045, 30), _arch(r - .125, .125, H - .125, 30), 0, .05)
    for s, turn in sides:
        g.add(bd, "dk_lime", (0, bh, s * (zf - .008)), (0, turn, 0))
    ri = r - .19                                                  # room inside the border
    ytop = H - r + math.sqrt(max(ri * ri - (tw / 2 + .02) ** 2, 0.0))
    ytop = min(ytop, H - .50 * k)
    yn = ytop - nh
    for m in letters(text, nh, .09):
        face(m, "dk_red", 0, yn, .09)
    yd = (ytop + .06 + H - .17) / 2                               # the winged sun in the round top
    rd = min(.105 * k, (H - .17 - ytop - .06) / 2)
    if rd > .04:
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        face(extrude(np.stack([np.cos(a), np.sin(a)], 1) * rd, .06), "dk_red", 0, yd, .06)
        hw = math.sqrt(max((r - .17) ** 2 - (yd + rd * .4 - (H - r)) ** 2, .01)) - rd * 1.25
        wing = np.array([(0, .55), (.5, .9), (1, .55), (.86, -.25), (.6, -.75), (.34, -.9), (.12, -.7), (0, -.5)]) * [hw, rd * .8]
        for s in (-1, 1):
            face(extrude(wing * [s, 1], .04), "dk_blue", s * rd * 1.22, yd, .04)
            for q in (.3, .55, .8):
                face(box(.012, rd * 1.1, .05, 0), "dk_lime", s * (rd * 1.22 + hw * q), yd - rd * .62, .05)
    mh = .27 * k
    ym = yn - .11 * k - mh
    n = max(3, int((Wd - .42) / (mh * .60)))
    man = _man(mh, .045)
    for j in range(n):
        face(man, "dk_red", (j - (n - 1) / 2) * mh * .60, ym, .045)
    face(box(n * mh * .60 + .05, .016, .03, 0), "dk_red", 0, ym + mh * .63, .03)          # the rope they haul on
    face(box(Wd - .36, .022, .03, .004), "dk_lime", 0, ym - .05, .03)
    yz, zk = ym - .05, 0
    while yz - .105 * k > .17 and zk < 3:
        yz -= .105 * k
        face(extrude(_zig(Wd - .44, .045 * k, .030 * k, 8), .04), "dk_blue", 0, yz, .04)
        zk += 1
    g.done()
    return {"w": Wd, "base": Wd + .74, "numeral": nh, "top": g.world((0, h, 0))}


# ---------------------------------------------------------------- jars
_JP = np.array([(.02, 0), (.30, .10), (.62, .35), (.90, .80), (.97, 1.00), (1.0, 1.30), (.96, 1.75), (.78, 2.15), (.52, 2.42), (.40, 2.52), (.38, 2.70), (.47, 2.80), (.50, 2.86), (.44, 2.90), (.36, 2.88)])
_JAR = {}


def _jar_r(y):
    """a jar's radius at height y (both in units of its belly radius)"""
    return float(np.interp(y, _JP[:, 1], _JP[:, 0]))


def _jar_y(rad):
    """the height at which the lower half of a jar is `rad` wide"""
    return float(np.interp(rad, _JP[:6, 0], _JP[:6, 1]))


def _jar(g, at, r=.30, yaw=0, tilt=(0, 0), lid=True, sling=True, node=None):
    """one clay water jar, its pointed foot at `at`: darker wet lower part, raised bands, rope sling, lid"""
    key = (round(r, 3), lid, sling)
    if key not in _JAR:
        p, b = _JP * r, {}
        b["dk_clay_wet"] = [lathe(p[:5], 16)]
        b["dk_clay"] = [lathe(p[4:], 16)]
        b["dk_clay_dk"] = [lathe([(.985 * r, 1.44 * r), (1.04 * r, 1.48 * r), (.98 * r, 1.52 * r)], 16), lathe([(.87 * r, 1.92 * r), (.93 * r, 1.96 * r), (.86 * r, 2.00 * r)], 16)]
        if lid:
            b["dk_clay_dk"].append(lathe([(.50 * r, 2.84 * r), (.57 * r, 2.90 * r), (.50 * r, 2.97 * r), (.16 * r, 3.03 * r), (.10 * r, 3.12 * r), (.13 * r, 3.18 * r), (.001, 3.20 * r)], 14))
        else:
            b["dk_dark"] = [cyl(.36 * r, .01, seg=12).move((0, 2.80 * r, 0))]
        if sling:
            t = .035 * r + .004
            ro = [_hoop(.43 * r, 2.62 * r, t, 14), _hoop(1.03 * r, 1.14 * r, t, 18)]
            for a in (.5, 2.07, 3.64, 5.21):
                c, s = math.cos(a), math.sin(a)
                ro.append(tube([(c * q * r, y * r, s * q * r) for q, y in ((.43, 2.62), (.60, 2.42), (.84, 2.14), (1.00, 1.75), (1.04, 1.14))], t * .8, 4, caps=False))
            b["rope"] = ro
        _JAR[key] = {k: _join(v) for k, v in b.items()}
    for k, m in _JAR[key].items():
        g.add(m, k, at, (tilt[0], yaw, tilt[1]), node=node)


def _jar_ring(g, at, r, node=None):
    """the clay ring a pointed jar stands in; returns the height of the jar's foot above `at`"""
    g.add(lathe([(.88 * r, 0), (.62 * r, .46 * r), (.52 * r, .48 * r), (.50 * r, .40 * r), (.72 * r, 0)], 14), "dk_clay_dk", at, node=node)
    return .48 * r - _jar_y(.52) * r


def water_jar(S, at, r=.3, yaw=0, lid=True, node=None):
    """one big clay water jar standing in its ring on the ground; about 3.4 * r high. With node= it is built on that moving part (made here, at `at`).
    Returns the world point of its mouth"""
    mats(S)
    g = _G(S, at, 0, node)
    y = _jar_ring(g, (0, 0, 0), r)
    _jar(g, (0, y, 0), r, yaw, lid=lid)
    g.done()
    return (at[0], at[1] + y + 2.9 * r, at[2])


def jar_stand(S, at, yaw=0, n=4, seed=1, r=.30):
    """n big clay water jars hanging in a wooden rack (the row runs along x), a dipper cup on a peg, a spare jar on the ground, a damp patch below.
    Returns {"len": length of the rack, "top": height of the jar mouths, "mouths": world points of the mouths}"""
    mats(S)
    g, q = _G(S, at, yaw), np.random.default_rng(seed)
    pitch = 2 * r + .16
    Lr, zr, top = n * pitch + .30, r * .75, .62
    for s in (-1, 1):
        g.add(box(Lr, .09, .09, .02), "wood", (0, top - .09, s * zr))
        g.add(box(Lr - .16, .06, .06, .015), "wood_dark", (0, .17, s * zr))
    nl = 2 if n <= 2 else 3 if n <= 5 else 4
    for x in np.linspace(-Lr / 2 + .10, Lr / 2 - .10, nl):
        for s in (-1, 1):
            g.add(box(.10, top + .05, .10, .02), "wood_dark", (x, 0, s * (zr + .095)), (s * 5, 0, 0))
            g.add(_lash(.075, .012, 4), "rope", (x, top - .045, s * (zr + .05)), (0, 0, 90))
        g.add(box(.07, .07, 2 * zr + .34, .015), "wood_dark", (x, .23, 0))
    for i in range(n + 1):
        g.add(box(.055, .055, 2 * zr + .20, .012), "wood", ((i - n / 2) * pitch, top - .145, 0))
    px = Lr / 2 - .10                                             # the end post carries a peg and the dipper
    g.add(box(.09, 1.30, .09, .02), "wood_dark", (px, 0, zr + .19))
    g.add(cyl(.018, .22, seg=6), "wood", (px - .02, 1.20, zr + .19), (0, 0, -90))
    g.add(tube([(px + .16, 1.21, zr + .19), (px + .165, .86, zr + .19)], .012, 5), "wood")
    g.add(lathe([(.001, 0), (.05, .005), (.078, .05), (.082, .11), (.070, .11), (.062, .05), (.001, .025)], 10), "dk_clay_dk", (px + .165, .86, zr + .13), (90, 0, 0))
    g.add(_hoop(.03, 0, .008, 8, 4), "rope", (px + .16, 1.215, zr + .19), (0, 0, 90))
    yr = top - _jar_y((zr - .045) / r) * r
    mouths = []
    for i in range(n):
        x = (i - (n - 1) / 2) * pitch
        _jar(g, (x, yr, 0), r, q.uniform(0, 360), (q.uniform(-3, 3), q.uniform(-3, 3)), lid=(i != n - 2 or n < 3))
        mouths.append(g.world((x, yr + 2.9 * r, 0)))
    _jar(g, (-Lr / 2 - .55, r * .98, .12), r * .9, 25, (90, 0), lid=False, sling=False)           # a spare one lying on its side
    g.add(lathe([(.80 * r, 0), (.58 * r, .42 * r), (.48 * r, .44 * r), (.46 * r, .36 * r), (.66 * r, 0)], 14), "dk_clay_dk", (-Lr / 2 - .35, 0, -.55))
    g.add(_blob((0, .016, 0), Lr * .56, .46, .14, seed), "dk_damp", shadow=False)
    g.add(_blob((Lr * .2, .018, .55), .30, .22, .2, seed + 1), "dk_damp", shadow=False)
    g.done()
    return {"len": Lr, "top": at[1] + yr + 2.9 * r, "mouths": mouths}


# ---------------------------------------------------------------- mud-brick house
def _basket(g, at, r=.24, h=.30, fill=None, rot=(0, 0, 0), q=None):
    """a reed basket with a rope rim and two handles; fill = material heaped in it"""
    g.add(_both(lathe([(.001, .012), (r * .72, .012), (r * .86, h * .45), (r, h)], 14)), "dk_reed", at, rot)
    g.add(_hoop(r, h, .022, 14) + _hoop(r * .80, h * .22, .012, 12), "rope", at, rot)
    for s in (-1, 1):
        g.add(tube([(s * r, h, -.07), (s * (r + .07), h + .04, 0), (s * r, h, .07)], .012, 4), "rope", at, rot)
    if fill:
        g.add(sphere(r * .88, 10, 5, .42), fill, (at[0], at[1] + h * .86, at[2]))


def hut(S, at, yaw=0, w=5, d=4, h=3, seed=1, stair=True, awning=True):
    """a mud-brick house w x d x h whose door looks towards +z: leaning walls, flat roof with a parapet, wooden beam ends, small barred windows,
    a plank door standing open under a timber lintel, a reed-mat awning on poles with a mud bench and jars below, and an outside stair to the roof (left side).
    Returns world points {"door": in front of the door, "shade": under the awning, "roof": on the roof, "stair": foot of the stair}"""
    mats(S)
    g, q = _G(S, at, yaw), np.random.default_rng(seed)
    bt = .035 * h
    g.add(_taper(w, h, d, bt), "dk_mud")
    zf, xs = (lambda y: d / 2 - bt * y / h), (lambda y: w / 2 - bt * y / h)
    wt, dt, pt, ph = w - 2 * bt, d - 2 * bt, .24, .34
    for s in (-1, 1):                                             # parapet with raised corners
        g.add(box(wt + .06, ph, pt, .05), "dk_plaster", (0, h - .02, s * (dt / 2 - pt / 2 + .03)))
        g.add(box(pt, ph, dt - 2 * pt + .10, .05), "dk_plaster", (s * (wt / 2 - pt / 2 + .03), h - .02, 0))
        for s2 in (-1, 1):
            g.add(box(pt + .10, ph + .15, pt + .10, .06), "dk_plaster", (s * (wt / 2 - pt / 2 + .03), h - .02, s2 * (dt / 2 - pt / 2 + .03)))
    g.add(box(wt - 2 * pt + .06, .05, dt - 2 * pt + .06, .01), "dk_plaster", (0, h, 0))
    nb, yb = max(3, int(wt / .62)), h - .40
    for x in np.linspace(-wt / 2 + .35, wt / 2 - .35, nb):        # roof beams poke out front and back
        for s in (-1, 1):
            g.add(cyl(.085, .52, seg=9), "wood", (x, yb, s * (zf(yb) - .20)), (s * 90, 0, 0))

    def wall(m, mat, u, y, out, side):                            # a part on a wall: 0 front, 1 right, 2 back, 3 left
        if side % 2 == 0:
            s = 1 if side == 0 else -1
            g.add(m, mat, (s * u, y, s * (zf(y) + out)), (0, 0 if side == 0 else 180, 0))
        else:
            s = 1 if side == 1 else -1
            g.add(m, mat, (s * (xs(y) + out), y, -s * u), (0, 90 if side == 1 else -90, 0))

    def window(u, y, side, ww=.46, wh=.52):
        wall(box(ww, wh, .10, 0), "dk_dark", u, y, -.03, side)
        wall(box(ww + .30, .10, .18, .02), "wood_dark", u, y + wh, -.03, side)
        wall(box(ww + .22, .08, .22, .03), "dk_plaster", u, y - .08, -.03, side)
        for dx in (-ww * .27, 0, ww * .27):
            wall(cyl(.017, wh, seg=6), "wood", u + dx, y, .05, side)
    xd, dw, dh, z0 = -w * .20, .92, 1.95, d / 2
    g.add(box(dw, dh, .12, 0), "dk_dark", (xd, .02, z0 - .03))
    for s in (-1, 1):
        g.add(box(.17, dh + .02, .26, .03), "dk_plaster", (xd + s * (dw / 2 + .085), 0, z0 - .03))
    g.add(box(dw + .62, .17, .32, .03), "wood_dark", (xd, dh, z0 - .04))
    g.add(box(dw + .50, .10, .52, .03), "dk_block", (xd, 0, z0 + .16))
    leaf = box(dw - .06, dh - .10, .05, .012).move(((dw - .06) / 2, 0, 0))
    leaf = leaf + box(dw - .12, .09, .03, .01).move(((dw - .06) / 2, .35, .04)) + box(dw - .12, .09, .03, .01).move(((dw - .06) / 2, 1.40, .04))
    g.add(leaf, "wood", (xd - dw / 2 + .01, .10, z0 + .11), (0, -64, 0))
    window(w * .24, 1.42, 0)
    window(0, 1.85, 1)
    window(-d * .12, 1.85, 3)
    window(-w * .22, 1.70, 2)
    window(w * .22, 1.70, 2)
    info = {"door": g.world((xd, 0, z0 + 1.2)), "roof": g.world((0, h + .05, 0))}
    if awning:                                                    # reed mat on two poles beside the door
        a0, a1, ad, ya, yo = xd + dw / 2 + .30, w / 2 + .35, 2.1, min(2.35, h - .55), min(2.35, h - .55) - .28
        u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7))
        X, Z = a0 + (a1 - a0) * u, zf(ya) + .04 + ad * v
        Y = ya + (yo - ya) * v - .09 * np.sin(np.pi * u) * np.sin(np.pi * v) + .012 * np.sin(u * 37)
        m = sheet(np.stack([X, Y, Z], 2), flip=True)
        m.uv = np.stack([X, Z], 2).reshape(-1, 2)
        g.add(_both(m), "dk_reed")
        g.add(tube([(a0 - .12, ya - .04, zf(ya) + .07), (a1 + .12, ya - .04, zf(ya) + .07)], .045, 6), "wood_dark")
        g.add(tube([(a0 - .15, yo - .045, zf(ya) + ad), (a1 + .15, yo - .045, zf(ya) + ad)], .045, 6), "wood_dark")
        for x in (a0 + .08, a1 - .08):
            zp = zf(ya) + ad
            g.add(tube([(x, 0, zp), (x + .03, 1.0, zp + .02), (x, yo - .02, zp)], [.06, .052, .045], 7), "wood_dark")
            g.add(_lash(.05, .013, 4), "rope", (x, yo - .16, zp))
            g.add(tube([(x, yo - .05, zp), (x, yo - .05, zf(ya))], .03, 5), "wood")
        xb = (a0 + a1) / 2
        g.add(box(a1 - a0 - .5, .40, .50, .06), "dk_plaster", (xb, 0, z0 + .27))             # mud bench with a mat
        g.add(box(a1 - a0 - .8, .022, .40, .005), "dk_reed", (xb, .398, z0 + .27))
        _basket(g, (xb + .55, .42, z0 + .27), .20, .22, "dk_date")
        g.add(lathe([(.001, 0), (.06, .005), (.085, .06), (.09, .12), (.078, .12)], 10), "dk_clay", (xb - .2, .42, z0 + .30))
        yj = _jar_ring(g, (a1 - .55, 0, z0 + 1.05), .26)
        _jar(g, (a1 - .55, yj, z0 + 1.05), .26, 40)
        g.add(box(.62, .12, .40, .05), "dk_block", (xb - .7, 0, z0 + 1.25), (0, 18, 0))       # a grinding stone and its rubber
        g.add(cyl(.07, .30, seg=8), "dk_block", (xb - .84, .19, z0 + 1.20), (90, 18, 0))
        info["shade"] = g.world((xb, 0, z0 + 1.3))
    if stair:                                                     # solid stair up the left wall
        n = int(math.ceil(h / .24))
        tr = min(.30, (d - .25) / n)
        xc = -(w / 2 + .32)
        for k in range(n):
            g.add(box(.92, (k + 1) * h / n, tr + .012, .025), "dk_mud", (xc, 0, d / 2 - .22 - (k + .5) * tr))
        info["stair"] = g.world((xc, 0, d / 2 + .5))
    g.add(cyl(.13, 1.5, seg=9), "dk_reed", (wt * .18, h + .18, -dt * .22), (0, 30, 90))        # on the roof: a rolled mat, jars, a basket of dates
    yj = _jar_ring(g, (-wt * .25, h + .05, -dt * .18), .22)
    _jar(g, (-wt * .25, h + .05 + yj, -dt * .18), .22, 80, sling=False)
    _basket(g, (-wt * .05, h + .05, dt * .12), .26, .16, "dk_date")
    yj = _jar_ring(g, (xd - dw / 2 - .62, 0, z0 + .42), .24)
    _jar(g, (xd - dw / 2 - .62, yj, z0 + .42), .24, 10)
    g.done()
    return info


# ---------------------------------------------------------------- palms
def _palm(b, at, h, seed):
    """one date palm, added to the bag b {material: [meshes]}: ringed trunk with cut leaf stubs, split fronds, bunches of dates"""
    r = np.random.default_rng(seed)
    at = np.array(at, float)
    lean = r.uniform(-.8, .8, 2)
    t = np.linspace(0, 1, 23)
    p = np.stack([lean[0] * t * t, h * t, lean[1] * t * t], 1)
    b.setdefault("bark", []).append(tube(p, np.linspace(.23, .13, 23) * (1 + .16 * (np.arange(23) % 2)), 10).move(at))
    top = at + p[-1]
    st = lathe([(.035, 0), (.05, .10), (.012, .26)], 5)
    for k in range(18):                                           # stubs of old fronds under the crown
        a, u = k * 2.4, .80 + .19 * (k / 18)
        c = at + [lean[0] * u * u, h * u, lean[1] * u * u]
        b["bark"].append(st.move(c + [math.cos(a) * .12, 0, math.sin(a) * .12], (0, -math.degrees(a), -48)))
    for k in range(4):                                            # dates hang in bunches
        a = k * 1.7 + r.uniform(0, 1)
        c = top + [math.cos(a) * .26, -.38, math.sin(a) * .26]
        b.setdefault("dk_date", []).append(_join([sphere(.045, 6, 4).move(c + r.normal(0, .07, 3) * [1, 1.6, 1]) for _ in range(14)]))
        b.setdefault("dk_frond", []).append(tube([top + [0, -.05, 0], c + [0, .22, 0], c], .014, 4))
    for k in range(13):
        a, dr, Lf = k * 2 * math.pi / 13 + r.uniform(-.2, .2), r.uniform(.35, 1.15), h * .40 * r.uniform(.85, 1.1)
        t = np.linspace(0, 1, 15)
        cx = np.stack([np.cos(a) * Lf * t, .75 * t - (dr + .6) * 1.15 * t ** 2, np.sin(a) * Lf * t], 1)
        sd = np.array([-math.sin(a), 0, math.cos(a)])
        b.setdefault("leaf_dark", []).append(tube(cx, np.linspace(.035, .008, 15), 5).move(top))
        V, I = [], []
        for j in range(1, 14):
            wv = math.sin(math.pi * min(1, t[j] * .86 + .12)) ** .6 * .55 * h / 5.5
            gd = cx[min(14, j + 1)] - cx[j - 1]
            gd /= np.linalg.norm(gd)
            for s in (-1, 1):
                tip = cx[j] + sd * s * wv + gd * wv * .55 - [0, wv * .42, 0]
                o = len(V)
                V += [cx[j] - gd * .075, cx[j] + gd * .075, tip]
                I += [[o, o + 1, o + 2], [o + 2, o + 1, o]]
        b.setdefault(("leaf", "leaf_light", "leaf_dark")[k % 3], []).append(Mesh(V, I, np.tile([0, .95, .31], (len(V), 1))).move(top))


def _frond_flat(L, seed):
    """a dry frond lying on the ground along +x"""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, 12)
    cx = np.stack([L * t, .03 + .05 * np.sin(t * 3), .18 * L * t * t * r.uniform(-1, 1)], 1)
    V, I = [], []
    for j in range(1, 11):
        wv = math.sin(math.pi * (t[j] * .86 + .12)) ** .6 * .34
        for s in (-1, 1):
            o = len(V)
            V += [cx[j] - [.05, 0, 0], cx[j] + [.05, 0, 0], cx[j] + [wv * .5, r.uniform(.0, .06), s * wv]]
            I += [[o, o + 1, o + 2], [o + 2, o + 1, o]]
    return tube(cx, np.linspace(.022, .006, 12), 4) + Mesh(V, I, np.tile([0, 1., 0], (len(V), 1)))


def _palms_far(pts, seed, h=(4.0, 6.5)):
    """simple palms for the far bank: (trunks, crowns)"""
    r = np.random.default_rng(seed)
    tr, cr = [], []
    for x, y, z in pts:
        hh, lx = r.uniform(*h), r.uniform(-.5, .5)
        tr.append(tube([(x, y, z), (x + lx * .4, y + hh * .5, z), (x + lx, y + hh, z)], [.20, .15, .11], 5))
        top = np.array([x + lx, y + hh, z])
        for k in range(9):
            a, Lf = k * .7 + r.uniform(0, .5), hh * .42 * r.uniform(.8, 1.1)
            t = np.linspace(0, 1, 6)
            c = top + np.stack([np.cos(a) * Lf * t, .7 * t - 1.7 * t * t * r.uniform(.8, 1.3), np.sin(a) * Lf * t], 1)
            sd = np.array([-math.sin(a), .25, math.cos(a)]) * (.42 * np.sin(np.pi * (t * .85 + .12)))[:, None]
            m = sheet(np.array([c - sd, c + [0, .12, 0], c + sd]))
            cr.append(_both(m))
    return _join(tr), _join(cr)


def palm_grove(S, at, n=5, r=4, seed=1):
    """n date palms within r metres of `at`, with green undergrowth, low bushes and dry fronds fallen on the ground.
    Returns the world foot points of the palms"""
    mats(S)
    q, b = np.random.default_rng(seed), {}
    pts = []
    while len(pts) < n:
        a, d = q.uniform(0, 6.28), r * math.sqrt(q.uniform(.02, 1)) * .8
        p = (at[0] + math.cos(a) * d, at[1], at[2] + math.sin(a) * d)
        if all(math.hypot(p[0] - o[0], p[2] - o[2]) > min(1.7, r * .5) for o in pts) or q.random() < .05:
            pts.append(p)
    for k, p in enumerate(pts):
        _palm(b, p, q.uniform(4.6, 7.4), seed * 31 + k)
    ball = sphere(1, 8, 5, .62)
    for k in range(max(3, n)):                                    # low bushes: a dark heart under separate leaves
        a, d = q.uniform(0, 6.28), r * q.uniform(.2, .95)
        c, s = np.array([at[0] + math.cos(a) * d, at[1], at[2] + math.sin(a) * d]), q.uniform(.35, .6)
        b.setdefault("leaf_dark", []).append(ball.move(c + [0, s * .45, 0], (0, q.uniform(0, 360), 0), (s, s * .9, s * .85)))
        V, I = [], []
        for _ in range(70):
            dv = q.normal(0, 1, 3)
            dv[1] = abs(dv[1])
            dv /= np.linalg.norm(dv)
            pc = c + [0, s * .45, 0] + dv * s * [1.05, .62, .9]
            e1 = np.cross(dv, q.normal(0, 1, 3))
            e1 /= np.linalg.norm(e1) + 1e-9
            o = len(V)
            V += [pc - e1 * s * .13, pc + e1 * s * .13, pc + dv * s * .30]
            I += [[o, o + 1, o + 2], [o + 2, o + 1, o]]
        b.setdefault(("leaf", "leaf_light")[k % 2], []).append(Mesh(V, I, np.tile([.1, .95, .25], (len(V), 1))))
    for k in range(max(3, n - 1)):
        a, d = q.uniform(0, 6.28), r * q.uniform(.15, 1.0)
        b.setdefault("dk_frond", []).append(_frond_flat(q.uniform(1.6, 2.6), seed + k).move((at[0] + math.cos(a) * d, at[1], at[2] + math.sin(a) * d), (0, q.uniform(0, 360), 0)))
    for k, ms in b.items():
        S.add(_join(ms), k)
    tp = [(at[0] + math.cos(a) * d, at[1], at[2] + math.sin(a) * d) for a, d in zip(q.uniform(0, 6.28, 26 + 6 * n), r * np.sqrt(q.uniform(.01, 1.2, 26 + 6 * n)))]
    P.tufts(S, tp, .42, ("leaf", "leaf_dark"), seed + 3, 9)
    return pts


# ---------------------------------------------------------------- stone blocks and work gear
def _wedges(g, x0, x1, y, z, n, yaw=0, at=(0, 0, 0)):
    """a row of wedge holes along a block's top (dark slots), two of them with a wooden wedge driven in, and the mason's red line"""
    out_d, out_w = [], []
    for k, x in enumerate(np.linspace(x0, x1, n)):
        out_d.append(box(.11, .05, .045, 0).move((x, y - .046, z)))
        if k in (1, n - 2):
            out_w.append(_taper(.085, .20, .035, .0, .012, .004).move((x, y - .03, z), (0, 0, 6)))
    g.add(_join(out_d), "dk_dark", at, (0, yaw, 0), shadow=False)
    g.add(_join(out_w), "wood", at, (0, yaw, 0))
    g.add(box(abs(x1 - x0) + .5, .008, .016, 0).move(((x0 + x1) / 2, y - .002, z - .06)), "dk_red", at, (0, yaw, 0), shadow=False)


def _mallet(g, at, rot=(0, 0, 0)):
    g.add(cyl(.085, .25, seg=9).move((0, -.125, 0)).move(rot=(90, 0, 0)), "wood_dark", at, rot)
    g.add(cyl(.022, .50, seg=6).move((0, 0, 0), (0, 0, 90)), "wood", at, rot)


def blocks(S, at, n=6, r=3, seed=1):
    """n quarried limestone blocks within r metres of `at`, lying on timber sleepers, some stacked; the first has a row of wedge holes with wedges and a red line,
    one is tied with rope; chips and rubble lie around. Returns the world tops of the blocks [(x, y, z)]"""
    mats(S)
    g, q = _G(S, at, 0), np.random.default_rng(seed)
    spots, tops = [], []
    tries = 0
    while len(spots) < n and tries < 400:
        tries += 1
        a, d = q.uniform(0, 6.28), r * math.sqrt(q.uniform(0, 1)) * .85
        p = (math.cos(a) * d, math.sin(a) * d)
        if not spots:
            p = (0.0, 0.0)
        if all(math.hypot(p[0] - o[0], p[1] - o[1]) > 2.0 for o in spots) or tries > 300:
            spots.append(p)
    for k, (x, z) in enumerate(spots):
        bw, bh, bd, yw = q.uniform(1.4, 2.1), q.uniform(.72, 1.0), q.uniform(.85, 1.15), q.uniform(-35, 35)
        if k == 0:
            bw, bh, bd, yw = 2.1, .95, 1.1, 12.0
        for s in (-1, 1):
            g.add(box(.14, .11, bd + .34, .02).move((s * bw * .30, 0, 0)), "wood_dark", (x, 0, z), (0, yw, 0))
        g.add(box(bw, bh, bd, .035), "dk_block", (x, .105, z), (0, yw, 0))
        top = .105 + bh
        if k == 0:
            _wedges(g, -bw * .36, bw * .36, top, bd * .12, 7, yw, (x, 0, z))
            _mallet(g, (x + .5, top + .085, z - .2), (0, 50, 0))
            g.add(box(.03, .02, .22, .004), "dk_copper", (x - .5, top, z - .25), (0, 40, 0))
        elif k % 3 == 1:                                          # a smaller block stacked on top, skew
            w2, h2, d2 = bw * q.uniform(.55, .8), q.uniform(.5, .7), bd * q.uniform(.7, .9)
            g.add(box(w2, h2, d2, .035), "dk_block", (x + q.uniform(-.15, .15), top, z), (0, yw + q.uniform(-25, 25), 0))
            top += h2
        elif k % 3 == 2:                                          # tied for hauling
            for dx in (-bw * .28, bw * .28):
                c = [(dx, 0, -bd / 2 - .03), (dx, bh + .03, -bd / 2 - .03), (dx, bh + .03, bd / 2 + .03), (dx, 0, bd / 2 + .03)]
                g.add(tube(c, .028, 5), "rope", (x, .105, z), (0, yw, 0))
            g.add(tube([(-bw * .28, bh + .03, 0), (0, bh + .16, 0), (bw * .28, bh + .03, 0)], .028, 5), "rope", (x, .105, z), (0, yw, 0))
        tops.append(g.world((x, top, z)))
    m = 26 + 9 * n                                                # chips and rubble, thick near the blocks
    pts, sz = [], []
    for _ in range(m):
        x, z = spots[int(q.integers(0, len(spots)))]
        a, d = q.uniform(0, 6.28), q.uniform(.9, 2.2)
        pts.append((x + math.cos(a) * d, 0, z + math.sin(a) * d))
        sz.append(float(np.clip(q.lognormal(math.log(.09), .5), .035, .30)))
    g.add(_strew(pts, sz, q), "dk_chip")
    fl = [(box(.09, .03, .06, .008), ((x + q.normal(0, 1.3), .004, z + q.normal(0, 1.3)), (q.uniform(-10, 10), q.uniform(0, 360), q.uniform(-10, 10)), q.uniform(.5, 1.6))) for x, z in spots for _ in range(9)]
    g.add(_join([m_.move(*sp) for m_, sp in fl]), "dk_chip", shadow=False)
    g.done()
    return tops


def _sledge_small(g, at, yaw=0, L=1.9):
    """a hand sledge: two runners with turned-up noses (towards +x), cross bars lashed on, a tow rope lying in front"""
    A = lambda m, mat: g.add(m, mat, at, (0, yaw, 0))
    for z in (-.34, .34):
        A(tube([(-L / 2, .07, z), (L / 2 - .25, .07, z), (L / 2, .16, z), (L / 2 + .14, .30, z)], .065, 7), "wood_dark")
    for x in np.linspace(-L / 2 + .2, L / 2 - .4, 4):
        A(box(.09, .06, .86, .015).move((x, .13, 0)), "wood")
        for z in (-.34, .34):
            A(_lash(.07, .011, 3).move((x, .12, z), (0, 0, 90)), "rope")
    A(box(L - .5, .035, .52, .01).move((-.1, .19, 0)), "wood")
    A(tube([(L / 2 + .12, .28, -.34), (L / 2 + .7, .04, -.15), (L / 2 + 1.5, .035, .25), (L / 2 + 2.2, .035, .05)], .022, 5), "rope")
    A(tube([(L / 2 + .12, .28, .34), (L / 2 + .7, .04, .30), (L / 2 + 1.5, .035, .25)], .022, 5), "rope")


def work_gear(S, at, yaw=0, seed=1):
    """haulers' gear on about 5 x 4 m: log rollers lying side by side, long wooden levers (one propped on a stone), mallets, two rope coils and a loose rope,
    reed baskets (one full of chips, one tipped over), copper chisels and wedges, and a hand sledge with a small block tied on it"""
    mats(S)
    g, q = _G(S, at, yaw), np.random.default_rng(seed)
    for k in range(5):                                            # rollers
        g.add(cyl(.115, 2.3, seg=10).move((0, -1.15, 0)), "wood", (-2.0 + k * .29 + q.uniform(-.03, .03), .115, -.4 + q.uniform(-.15, .15)), (90, q.uniform(-5, 5), 0))
    g.add(cyl(.115, 2.3, seg=10).move((0, -1.15, 0)), "wood", (-1.56, .33, -.35), (90, 4, 0))
    g.add(box(.72, .50, .55, .04), "dk_block", (.55, 0, -.95), (0, 14, 0))                    # the stone the lever rests on
    g.add(tube([(-.9, .05, -1.5), (.55, .56, -.95), (1.5, .92, -.60)], [.06, .05, .04], 7), "wood_dark")
    g.add(tube([(-2.4, .30, .95), (.4, .06, 1.25)], [.055, .04], 7), "wood_dark")
    g.add(tube([(-.2, .05, -.1), (2.4, .05, .35)], [.055, .04], 7), "wood")
    _mallet(g, (.55, .585, -.95), (0, 70, 0))
    _mallet(g, (1.25, .085, .30), (0, -30, 0))
    g.add(_join([box(.03, .02, .24, .004).move((.42 + .07 * k, .50, -.86), (0, 30 + 25 * k, 0)) for k in range(3)]), "dk_copper")
    g.add(_join([_taper(.08, .19, .035, 0, .012, .004).move((.9 + .12 * k, .018, -.25 - .1 * k), (90, 40 * k, 0)) for k in range(4)]), "wood")
    g.add(_coil(.42, 4), "rope", (1.9, 0, -1.3))
    g.add(_coil(.30, 3, .04), "rope", (2.25, 0, -.55))
    a = np.linspace(0, 1, 26)
    g.add(tube(np.stack([1.9 - 3.3 * a, np.full(26, .04), -1.75 + .35 * np.sin(a * 9) - .5 * a], 1), .04, 5), "rope")
    _basket(g, (-.55, 0, 1.75), .27, .32, "dk_chip")
    _basket(g, (.1, 0, 1.95), .24, .30)
    _basket(g, (-1.15, .22, 1.9), .24, .30, rot=(0, 30, 78))
    g.add(_strew([(-1.5 + q.uniform(-.25, .25), 0, 1.95 + q.uniform(-.2, .2)) for _ in range(9)], q.uniform(.04, .09, 9), q), "dk_chip")
    _sledge_small(g, (1.55, 0, 1.55), -14)
    g.add(box(.62, .42, .5, .03).move((1.45, .215, 1.58), (0, -14, 0)), "dk_block")
    g.add(tube([(1.3, .215, 1.25), (1.3, .66, 1.3), (1.34, .66, 1.86), (1.34, .215, 1.9)], .022, 5), "rope")
    g.done()
    return {"lever": g.world((1.5, .92, -.60)), "sledge": g.world((1.55, .2, 1.55))}


# ---------------------------------------------------------------- canopy, chair, banner
def _valance(a, b, drop=.24, n=13, out=(0, 0, 0)):
    """a scalloped strip of cloth hanging between two points"""
    a, b, o = np.array(a, float), np.array(b, float), np.array(out, float)
    u = np.linspace(0, 1, n * 2 + 1)[:, None]
    top = a + (b - a) * u
    top[:, 1] -= .06 * (4 * u * (1 - u))[:, 0]
    bot = top + o - [0, drop, 0] * (1 - .32 * np.abs(np.sin(u * n * np.pi)))
    m = sheet(np.array([top, bot]))
    m.uv = np.stack([np.r_[u[:, 0], u[:, 0]] * float(np.linalg.norm(b - a)), np.r_[np.zeros(len(u)), np.full(len(u), drop)]], 1)
    return _both(m)


def shade(S, at, yaw=0, w=3.2, d=2.6, color="#b8442e", dais=True):
    """a striped cloth canopy w x d on four poles, about 2.4 m high, scalloped edges, guy ropes pegged down; under it a low wooden dais with a reed mat,
    cushions, a water jar and a feather fan. A person stands on the dais at local (0, SHADE_Y, 0). Returns {"stand": world point on the dais}"""
    mats(S)
    g, cm = _G(S, at, yaw), _cloth(S, color)
    top = 2.42
    e = lambda t: 4 * t * (1 - t)
    u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 11))
    X, Z = (u - .5) * (w + .10), (v - .5) * (d + .10)
    Y = top - .07 * (e(u) + e(v)) - .07 * e(u) * e(v)
    m = sheet(np.stack([X, Y, Z], 2), flip=True)
    m.uv = np.stack([X, Z], 2).reshape(-1, 2)
    g.add(_both(m), cm)
    hw, hd = w / 2 + .05, d / 2 + .05
    for s in (-1, 1):
        g.add(_valance((-hw, top, s * hd), (hw, top, s * hd), .26, 9, (0, 0, s * .04)), cm)
        g.add(_valance((s * hw, top, -hd), (s * hw, top, hd), .26, 7, (s * .04, 0, 0)), cm)
        for s2 in (-1, 1):
            x, z = s * w / 2, s2 * d / 2
            g.add(tube([(x, 0, z), (x, top + .12, z)], [.058, .042], 8), "wood_dark")
            g.add(lathe([(.03, 0), (.075, .05), (.05, .12), (.001, .17)], 8), "dk_ochre", (x, top + .11, z))
            g.add(_lash(.047, .013, 4), "rope", (x, top - .14, z))
            p1 = (x + s * 1.15, .02, z + s2 * 1.15)
            g.add(tube([(x, top - .10, z), p1], .012, 4), "rope")
            g.add(cyl(.028, .34, seg=6).move((0, -.12, 0)), "wood", p1, (s2 * -28, 0, s * 28))
    if dais:
        g.add(box(w - .7, SHADE_Y - .03, d - .7, .03), "wood")
        g.add(box(w - .62, .07, d - .62, .02), "wood_dark", (0, .06, 0))
        g.add(box(w - 1.0, .028, d - 1.0, .008), "dk_reed", (0, SHADE_Y - .032, 0))
        for k, (x, z) in enumerate(((-(w / 2 - .95), -(d / 2 - .78)), (w / 2 - .95, -(d / 2 - .80)))):
            g.add(sphere(1, 12, 6).move((x, SHADE_Y + .07, z), (0, 20 - 40 * k, 0), (.30, .09, .24)), cm)
        yj = _jar_ring(g, (-(w / 2 - .72), SHADE_Y, d / 2 - .72), .20)
        _jar(g, (-(w / 2 - .72), SHADE_Y + yj, d / 2 - .72), .20, 15)
        xf, zf_ = w / 2 - .60, -(d / 2 - .52)                         # a feather fan on a staff
        g.add(tube([(xf, SHADE_Y, zf_), (xf, SHADE_Y + 1.5, zf_)], .022, 6), "wood_dark")
        a = np.linspace(0, np.pi, 13)
        g.add(extrude(np.vstack([np.stack([np.cos(a) * .34, np.sin(a) * .40], 1)]), .03), "dk_ochre", (xf, SHADE_Y + 1.48, zf_), (0, 25, 0))
        g.add(extrude(np.vstack([np.stack([np.cos(a) * .22, np.sin(a) * .26], 1)]), .045), "dk_blue", (xf, SHADE_Y + 1.48, zf_), (0, 25, 0))
        g.add(box(.5, .13, .34, .03), "wood_dark", (w / 2 - .78, SHADE_Y, d / 2 - .70), (0, -20, 0))     # a footstool
    g.done()
    return {"stand": g.world((0, SHADE_Y if dais else 0, 0)), "top": at[1] + top}


def chair(S, node, at, yaw=0, color="#b8442e", gold=False):
    """a carrying chair built on its own moving part `node` (made here): a low platform on four legs between two long carrying poles (they run along x),
    and on it a low throne with a high back, arm rails and a cushion in `color`. gold = gilded trim and a small striped canopy on four thin posts.
    The rider is at local (0, SEAT_Y, 0) in front of the seat, facing +z; a `sit` of about .55 puts the hips on the cushion (SEAT_H above the feet).
    Bearers hold the pole ends, CHAIR_GRIP. Lift the node about .85 to carry it."""
    mats(S)
    g, cm = _G(S, at, yaw, node), _cloth(S, color)
    tr, wd, y0 = ("dk_gold" if gold else "wood_dark"), "wood", SEAT_Y
    for z in (-.50, .50):
        g.add(tube([(-2.3, .40, z), (2.3, .40, z)], .052, 8), wd)
        for s in (-1, 1):
            g.add(lathe([(.052, 0), (.075, .03), (.075, .10), (.04, .16), (.001, .17)], 8), tr, (s * 2.28, .40, z), (0, 0, -s * 90))
            g.add(_lash(.055, .012, 4), "rope", (s * .66, .40, z), (0, 0, 90))
    g.add(box(1.36, .10, 1.26, .025), wd, (0, y0 - .10, -.03))
    for s in (-1, 1):
        g.add(box(1.40, .05, .03, .008), tr, (0, y0 - .075, -.03 + s * .635))
        g.add(box(.03, .05, 1.30, .008), tr, (s * .685, y0 - .075, -.03))
        for s2 in (-1, 1):
            g.add(_taper(.10, y0 - .10, .10, .012, .012, .015), "wood_dark", (s * .58, 0, -.03 + s2 * .52))
            g.add(box(.13, .05, .13, .012), tr, (s * .58, 0, -.03 + s2 * .52))
    zs, ys = -.31, y0 + SEAT_H - .07                                # the seat
    g.add(box(.76, .10, .48, .02), wd, (0, ys - .10, zs))
    g.add(box(.68, .075, .42, .035), cm, (0, ys - .004, zs))
    for s in (-1, 1):
        for s2 in (-1, 1):
            g.add(box(.065, ys - .10 - y0, .065, .012), "wood_dark", (s * .33, y0, zs + s2 * .20))
        g.add(box(.045, .045, .50, .012), tr, (s * .37, ys + .22, zs))
        g.add(box(.045, .22, .045, .01), wd, (s * .37, ys, zs + .215))
        g.add(box(.60, .035, .035, .008), "wood_dark", (0, y0 + .12, zs + s * .20))
    bk = box(.76, .84, .055, .02)                                 # the high back, leaning a little
    bk = bk + box(.60, .60, .02, .008).move((0, .12, .035))
    g.add(bk, wd, (0, ys - .02, zs - .255), (-7, 0, 0))
    g.add(tube([(-.40, .84, 0), (0, .90, 0), (.40, .84, 0)], .035, 7), tr, (0, ys - .02, zs - .255), (-7, 0, 0))
    g.add(box(.50, .50, .03, .012), cm, (0, ys + .12, zs - .215), (-7, 0, 0))
    if gold:
        a = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        g.add(extrude(np.stack([np.cos(a), np.sin(a)], 1) * .10, .03), tr, (0, ys + .64, zs - .285), (-7, 0, 0))
        for s in (-1, 1):
            g.add(box(.035, .78, .03, .008), tr, (s * .34, ys + .0, zs - .212), (-7, 0, 0))
        ph = 2.46                                                 # a small canopy: a cloth vault on four thin posts
        for s in (-1, 1):
            g.add(tube([(s * .62, y0, -.60), (s * .62, y0 + ph, -.60)], .030, 7), tr)
            g.add(tube([(s * .62, y0 + ph - .62, -.60), (s * .62, y0 + ph - .22, -.42), (s * .62, y0 + ph, .02)], .018, 6), tr)      # a brace carries the front half: no post in front of his face
            g.add(tube([(s * .62, y0 + ph, -.60), (s * .62, y0 + ph, .54)], .02, 5), tr)
            g.add(_valance((s * .64, y0 + ph + .02, -.62), (s * .64, y0 + ph + .02, .56), .14, 6, (s * .02, 0, 0)), cm)
        u, v = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 9))
        X, Z = (u - .5) * 1.30, -.03 + (v - .5) * 1.20
        m = sheet(np.stack([X, y0 + ph + .02 + .17 * np.sin(np.pi * v), Z], 2), flip=True)
        m.uv = np.stack([X, Z], 2).reshape(-1, 2)
        g.add(_both(m), cm)
    g.done()
    return {"seat": g.world((0, SEAT_Y, 0))}


def banner(S, at, h=4, color="#b8442e", node=None, yaw=0, long=2.6):
    """a tall pole wedged in a stone foot, with a gilded tip and a long striped cloth streamer flying towards +x.
    With node= the pole is that moving part (made here) and the cloth is its child node + "_c", pivoting at the pole (swing it to make it fly)"""
    mats(S)
    g, cm = _G(S, at, yaw, node), _cloth(S, color)
    g.add(_taper(.46, .24, .46, .05, .05, .03), "dk_block")
    g.add(tube([(0, 0, 0), (0, h, 0)], [.062, .036], 8), "wood_dark")
    g.add(lathe([(.036, 0), (.07, .04), (.05, .10), (.085, .20), (.001, .30)], 8), "dk_gold", (0, h - .01, 0))
    for y in (.30, h - .22, h - .82):
        g.add(_lash(.05, .012, 4), "rope", (0, y, 0))
    cn = None
    if node:
        cn = node + "_c"
        S.node(cn, (0, h - .22, 0), parent=node)
    u, v = np.meshgrid(np.linspace(0, 1, 30), np.linspace(0, 1, 5))
    X = .03 + u * long * .93 - .05 * np.sin(u * 10) * u                                    # the cloth flies, sags towards its tip and runs in waves
    Y = -v * .60 * (1 - .66 * u) - .30 * long * u ** 1.7 + .07 * np.sin(u * 11 + 1 + v) * u
    Z = (.30 * np.sin(u * 9 + v * 1.4) + .10 * np.sin(u * 23 + 2)) * u ** .7
    m = sheet(np.stack([X, Y, Z], 2))
    m.uv = np.stack([X, Y], 2).reshape(-1, 2)
    if cn:
        S.add(_both(m), cm, node=cn)
    else:
        g.add(_both(m), cm, (0, h - .22, 0))
    g.done()
    return {"top": g.world((0, h, 0)), "cloth": cn}


# ---------------------------------------------------------------- the rich governor's water sledge
def _vat(g, node):
    """one staved vat in its node's own metres: the node is its lower front (+x) edge"""
    A = lambda m, mat, at=(0, 0, 0), rot=None: g.add(m.move(at, rot or (0, 0, 0)).move((-VAT_R, 0, 0)), mat, node=node)
    n = 18
    wS, lean = 2 * math.pi * VAT_R / n * 1.01, math.degrees(math.atan((VAT_R - VAT_RT) / VAT_H))
    st = box(wS, VAT_H, .055, .012)
    for k in range(n):
        a = (k + .5) * 2 * math.pi / n
        A(st, "dk_stave", (math.cos(a) * (VAT_R - .028), 0, math.sin(a) * (VAT_R - .028)), (lean, -(math.degrees(a) + 90), 0))
    rad = lambda y: VAT_R + (VAT_RT - VAT_R) * y / VAT_H
    for y in (.16, .24, .66, .74, 1.14):
        A(_hoop(rad(y) + .022, y, .026, 22, 5), "rope")
    A(cyl(VAT_R - .04, .06, seg=18), "wood_dark", (0, .01, 0))
    A(cyl(VAT_RT - .058, .02, seg=18), "dk_vatin", (0, .10, 0))
    g.add(cyl(VAT_RT - .058, .02, seg=18).move((-VAT_R, VAT_H - .17, 0)), "dk_water", node=node + "_w")
    A(tube([(-VAT_R - .04, .18, 0), (-VAT_R - .07, .80, 0), (VAT_GRIP[0] + VAT_R, VAT_GRIP[1] + .10, 0)], [.05, .045, .035], 7), "wood")       # the tipping lever, lashed to the back
    for y in (.45, .95):
        A(_hoop(.07, 0, .014, 8, 4), "rope", (-rad(y) - .05, y, 0), (0, 0, 0))


def vat_cart(S, node, at, yaw=0):
    """the rich governor's water sledge, built on the moving part `node` (made here): heavy runners along z with turned-up noses at +z, cross beams, a plank deck (top DECK_Y),
    a rail on posts along the -x side, tow ropes, and three big staved vats standing at the +x edge (rope hoops, water inside, a tipping lever at the back).
    Each vat is a child node, node + "_v0" .. "_v2", at VAT_PIVOT (its lower +x edge): key rot [0, 0, -70] to tip it over the +x side.
    vat_lip(k, tip) gives where the water leaves. A tipper stands on the deck behind vat k at local (CART_STAND[0], CART_STAND[1], VAT_Z[k]) and holds VAT_GRIP (vat node's metres)."""
    mats(S)
    g = _G(S, at, yaw, node)
    for x in (-.72, .72):
        g.add(tube([(x, .15, -2.85), (x, .15, 2.30), (x, .30, 2.78), (x, .66, 3.10)], .15, 9), "wood_dark")
        g.add(tube([(x, .62, 3.08), (x * .6, .05, 3.9), (x * .2 + .3, .04, 5.2), (x * .5, .04, 6.3)], .035, 5), "rope")
        g.add(_lash(.16, .02, 4), "rope", (x, .50, 2.98), (-50, 0, 0))
    for z in np.linspace(-2.55, 2.25, 6):
        g.add(box(1.96, .14, .17, .02), "wood", (0, .27, z))
        for x in (-.72, .72):
            g.add(_lash(.10, .014, 3), "rope", (x, .33, z + .12), (90, 0, 0))
    nb = 12
    for k in range(nb):                                           # deck planks across
        z = -2.62 + (k + .5) * 5.0 / nb
        g.add(box(1.90, DECK_Y - .405, 5.0 / nb - .02, .012), "wood", (0, .405, z))
    g.add(box(.13, .22, 4.95, .02), "wood_dark", (.94, DECK_Y - .225, -.12))                     # the edge beam the vats tip over
    for z in (-2.45, -.78, .78, 2.2):
        g.add(box(.10, 1.0, .10, .02), "wood_dark", (-.86, DECK_Y - .02, z))
        g.add(_lash(.065, .012, 4), "rope", (-.86, DECK_Y + .80, z))
    g.add(tube([(-.86, DECK_Y + .84, -2.6), (-.86, DECK_Y + .84, 2.35)], .045, 6), "wood")
    g.add(tube([(-.86, DECK_Y + .42, -2.6), (-.86, DECK_Y + .42, 2.35)], .035, 6), "wood")
    for k, p in enumerate(VAT_PIVOT):
        vn = f"{node}_v{k}"
        S.node(vn, p, parent=node)
        S.node(vn + "_w", (0, 0, 0), parent=vn)                   # the water inside; the plan takes it away when the vat has emptied
        _vat(g, vn)
        for s in (-1, 1):                                         # chocks beside each vat
            g.add(_taper(.34, .12, .16, .08, .0, .01), "wood_dark", (VAT_X + .1, DECK_Y - .01, VAT_Z[k] + s * (VAT_R + .10)))
    g.done()
    return {"mouths": [g.world(p) for p in VAT_MOUTH], "stand": [g.world((CART_STAND[0], CART_STAND[1], z)) for z in VAT_Z]}


# ---------------------------------------------------------------- quarry
def _crag(g, x0, x1, z, h, seed, mat="dk_crag"):
    """natural rock above and behind the cut faces: a rough wall along x whose face looks towards +z"""
    r = np.random.default_rng(seed)
    n, m = max(10, int((x1 - x0) / 1.4)), 12
    u, v = np.linspace(x0, x1, n), np.linspace(0, 1, m)
    ph = r.uniform(0, 6, 8)
    but = np.abs(np.sin(u * .30 + ph[0])) * 1.5 + np.abs(np.sin(u * .71 + ph[1] + np.sin(u * .2))) * 1.0 + np.abs(np.sin(u * 1.7 + ph[2])) * .4
    e = np.clip(np.minimum(u - x0, x1 - u) / (.22 * (x1 - x0)), 0, 1)
    e = e * e * (3 - 2 * e)                                       # both ends sink away and swing back: the rock has no cut-off end
    top = h * (1 + .10 * np.sin(u * .17 + ph[3]) + .06 * np.sin(u * .53 + ph[4])) * (.06 + .94 * e)
    led = np.interp(v, np.sort(r.uniform(.05, .95, 7)), np.cumsum(r.uniform(0, 1, 7)) / 4)
    R = [np.stack([u, top * v[k] - .3 * (k == 0), z + but * (1 - .3 * v[k]) - led[k] * 1.8 - v[k] * .08 * h + r.normal(0, .08, n) - (1 - e) * 7], 1) for k in range(m)]
    R.append(R[-1] - [0, .6, 9])
    R.append(R[-1] * [1, 0, 1] - [0, .5, 5])
    V = np.array(R)
    M = sheet(V).outward(((x0 + x1) / 2, h * .3, z - 40))
    M.uv = np.stack([np.tile(u, m + 2), np.r_[V[:m, :, 1].ravel(), V[m:, :, 1].ravel() + 9]], 1)
    g.add(M, mat)


def quarry(S, at, yaw=0, w=60, h=14, seed=1, crag=True):
    """a limestone quarry wall w wide and h high whose face looks towards +z from `at` (middle of its foot): three levels of cut benches in columns of different depth,
    blocks left standing on the benches, a half-cut block with a wedge row, a rubble ramp up to the first bench, scaffolding of lashed poles with planks and a ladder,
    rubble fans and loose blocks at the foot, and natural rock above and behind. Returns {"floor": world point 6 m in front, "benches": world points on the first bench}"""
    mats(S)
    g, q = _G(S, at, yaw), np.random.default_rng(seed)
    back, cols, x = -12.0, [], -w / 2
    while x < w / 2 - .5:
        ww = min(q.uniform(3.2, 7.5), w / 2 - x)
        cols.append((x, x + ww))
        x += ww
    T1 = []                                                       # first-bench tops: (x0, x1, y, z front, z back)
    for (x0, x1) in cols:
        off, zb = q.uniform(0, 2.4), None
        for k, t in enumerate((.17, .36, .56)):
            zfr = -(k * 2.7 + off + q.uniform(0, 1.5))
            y = h * t * q.uniform(.88, 1.10)
            g.add(box(x1 - x0 + .03, y, zfr - back, .07), "dk_quarry", ((x0 + x1) / 2, 0, (zfr + back) / 2))
            if k == 0:
                T1.append([x0, x1, y, zfr, None])
            elif k == 1:
                T1[-1][4] = zfr
    for k in range(max(4, len(cols) * 2 // 3)):                   # blocks cut free and left on the benches
        x0, x1, y, zfr, zb = T1[int(q.integers(0, len(T1)))]
        if zfr - zb < 1.3 or x1 - x0 < 2.6:
            continue
        bw, bh2, bd = q.uniform(1.2, 2.0), q.uniform(.7, 1.1), min(q.uniform(.8, 1.2), zfr - zb - .3)
        g.add(box(bw, bh2, bd, .04), "dk_block", (q.uniform(x0 + bw / 2 + .1, x1 - bw / 2 - .1), y - .01, q.uniform(zb + bd / 2 + .1, zfr - bd / 2 - .1)), (0, q.uniform(-6, 6), 0))
    wide = sorted(T1, key=lambda c: -(c[1] - c[0]) * max(0.1, c[3] - c[4]))
    c = wide[0]                                                   # the half-cut block: trenches on three sides, a wedge row along its top
    x0, x1, y, zfr, zb = c
    bx, bz = (x0 + x1) / 2, zfr - .75
    g.add(box(2.3, .55, 1.25, .035), "dk_quarry", (bx, y - .01, bz))
    for dx, dz, sx, sz in ((-1.27, 0, .16, 1.5), (1.27, 0, .16, 1.5), (0, -.74, 2.7, .16)):
        g.add(box(sx, .012, sz, 0), "dk_dark", (bx + dx, y - .004, bz + dz), shadow=False)
    _wedges(g, -.9, .9, y + .54, 0, 7, 0, (bx, 0, bz))
    _mallet(g, (bx + .3, y + .62, bz + .35), (0, 35, 0))
    cr = wide[1] if len(wide) > 1 else c                          # the ramp
    rx, ry, rz, Lr = (cr[0] + cr[1]) / 2, cr[2], cr[3], cr[2] * 3.0
    ramp = extrude([(0, -.05), (Lr, -.05), (.0, ry - .03)], min(3.4, cr[1] - cr[0] - .3))
    g.add(ramp, "dk_rubble", (rx, 0, rz - .03), (0, -90, 0))
    cs = wide[2] if len(wide) > 2 else c                          # scaffolding in front of the second face
    sx0, sx1, sy, sz = cs[0] + .4, cs[1] - .4, cs[2], cs[3]
    hp = sy
    xsn = np.linspace(sx0, sx1, max(3, int((sx1 - sx0) / 1.6) + 1))
    for x in xsn:
        for z in (sz + .45, sz + 1.5):
            g.add(tube([(x, 0, z), (x + .04, hp * .5, z), (x, hp + .5, z)], [.065, .055, .045], 6), "wood_dark")
            for yy in (hp * .5, hp):
                g.add(_lash(.06, .014, 4), "rope", (x, yy, z))
    for yy in (hp * .5, hp):
        for z in (sz + .45, sz + 1.5):
            g.add(tube([(sx0 - .3, yy, z + .07), (sx1 + .3, yy, z + .07)], .045, 6), "wood")
        for x in xsn:
            g.add(tube([(x + .07, yy + .05, sz + .25), (x + .07, yy + .05, sz + 1.7)], .04, 5), "wood")
        for k in range(3):
            g.add(box(sx1 - sx0 + .3, .045, .30, .01), "wood", ((sx0 + sx1) / 2, yy + .09, sz + .62 + k * .33), (0, q.uniform(-1.5, 1.5), 0))
    g.add(tube([(sx0 - .25, 0, sz + 1.5), (sx1 + .2, hp, sz + 1.55)], .04, 5), "wood_dark")
    lx = sx1 + .9                                                 # ladder to the first bench
    for dx in (-.24, .24):
        g.add(tube([(lx + dx, 0, sz + 1.9), (lx + dx, sy + .7, sz + .05)], .04, 6), "wood_dark")
    for t in np.linspace(.08, .92, max(4, int(sy / .32))):
        g.add(tube([(lx - .24, t * (sy + .7), sz + 1.9 - t * 1.85), (lx + .24, t * (sy + .7), sz + 1.9 - t * 1.85)], .028, 5), "wood")
    heap = lathe([(1.0, 0), (.72, .40), (.34, .86), (.001, 1.0)], 11).flat()
    pts, sizes = [], []
    for k in range(max(4, len(cols) // 2)):                       # rubble fans at the foot, with loose stones
        x0, x1, y, zfr, zb = T1[int(q.integers(0, len(T1)))]
        hx_, R_ = q.uniform(x0, x1), q.uniform(1.4, 2.6)
        g.add(heap, "dk_rubble", (hx_, -.03, zfr + R_ * .35), (0, q.uniform(0, 360), 0), (R_, R_ * q.uniform(.34, .5), R_ * .8))
        for _ in range(16):
            a, dd = q.uniform(0, 6.28), R_ * q.uniform(.5, 1.7)
            pts.append((hx_ + math.cos(a) * dd, 0, max(zfr + .2, zfr + R_ * .35 + abs(math.sin(a)) * dd)))
            sizes.append(float(np.clip(q.lognormal(math.log(.14), .5), .05, .45)))
    g.add(_strew(pts, sizes, q), "dk_chip")
    for k in range(5):                                            # blocks hauled down, waiting
        bw, bh2, bd = q.uniform(1.3, 2.0), q.uniform(.7, 1.0), q.uniform(.8, 1.1)
        px, pz = q.uniform(-w * .4, w * .4), q.uniform(4.0, 7.5)
        g.add(box(bw, bh2, bd, .035), "dk_block", (px, .10, pz), (0, q.uniform(-30, 30), 0))
        g.add(box(bw + .3, .10, .14, .02), "wood_dark", (px, 0, pz - bd * .25), (0, q.uniform(-8, 8), 0))
        g.add(box(bw + .3, .10, .14, .02), "wood_dark", (px, 0, pz + bd * .25), (0, q.uniform(-8, 8), 0))
    if crag:
        _crag(g, -w / 2 - 6, w / 2 + 6, back + 1.6, h, seed + 5)
        for s in (-1, 1):                                         # the ends fall away in broken steps
            for k in range(3):
                g.add(box(4.5, h * (.5 - .14 * k), 9 - k * 2, .08), "dk_quarry", (s * (w / 2 + 1.8 + k * 3.2), 0, back / 2 - 2.5 - k), (0, s * 8, 0))
    g.done()
    return {"floor": g.world((0, 0, 6)), "benches": [g.world(((c_[0] + c_[1]) / 2, c_[2], c_[3] - .6)) for c_ in T1], "ramp": g.world((rx, 0, rz + Lr + 1)), "scaffold": g.world(((sx0 + sx1) / 2, hp + .12, sz + .95))}


# ---------------------------------------------------------------- far river, pyramids
def _boat(S, node, at, yaw, L=7.0, seed=1):
    """a small river boat on its own moving part: crescent hull, mast, a slanted sail, steering oar, a deck hut"""
    g = _G(S, at, yaw, node)
    xs = np.linspace(-L / 2, L / 2, 15)
    a = np.linspace(0, np.pi, 9)
    rows = []
    for x in xs:
        t = x / (L / 2)
        bw, ys, yk = .95 * max(1 - t * t, 0) ** .55 + .02, .42 + 1.25 * abs(t) ** 2.4, -.30 + 1.35 * abs(t) ** 2.6
        rows.append(np.stack([np.full(9, x), ys - (ys - yk) * np.sin(a), bw * np.cos(a)], 1))
    hull = sheet(np.array(rows))
    hull.uv = np.stack([np.repeat(xs, 9), np.tile(a, 15)], 1)
    g.add(_both(hull), "wood_dark")
    g.add(box(L * .62, .06, 1.5, .01), "wood", (0, .32, 0))
    g.add(tube([(.3, .3, 0), (.3, 4.9, 0)], [.08, .05], 6), "wood")
    u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 6))
    sail = sheet(np.stack([u * 1.9, 1.5 + v * 3.1, .45 * (1 - u * u) * np.sin(np.pi * (.15 + .7 * v))], 2))
    sail.uv = np.stack([u, v * 3], 2).reshape(-1, 2)
    g.add(_both(sail), "dk_sail", (.3, 0, 0), (0, 52, 0))
    for y in (1.5, 4.6):
        g.add(tube([(-1.95, y, 0), (1.95, y, 0)], .045, 5), "wood", (.3, 0, 0), (0, 52, 0))
    g.add(tube([(-L / 2 + .5, 1.3, .25), (-L / 2 - .9, -.25, .45)], [.04, .07], 5), "wood")
    g.add(box(1.3, .8, 1.0, .05), "dk_reed", (-1.3, .35, 0))
    g.add(tube([(.3, 4.85, 0), (L / 2 - .2, 1.55, 0)], .012, 4) + tube([(.3, 4.85, 0), (-L / 2 + .2, 1.55, 0)], .012, 4), "rope")
    g.done()


def _village(g, at, seed, palms):
    """a tiny mud-brick village seen from far: flat-roofed houses crowded together, dark doors and windows, a walled yard"""
    q = np.random.default_rng(seed)
    for k in range(int(q.integers(7, 11))):
        x, z = at[0] + q.normal(0, 5.5), at[2] + q.normal(0, 2.6)
        w_, h_, d_, yw = q.uniform(3.2, 6.0), q.uniform(2.4, 4.6), q.uniform(3, 5), q.uniform(-14, 14)
        g.add(_taper(w_, h_, d_, .14, .14, .05), "dk_plaster", (x, at[1], z), (0, yw, 0))
        g.add(box(w_ - .55, .30, d_ - .55, .04), "dk_roof", (x, at[1] + h_ - .06, z), (0, yw, 0))
        g.add(box(.8, 1.7, .12, 0).move((q.uniform(-.3, .3) * w_, 0, d_ / 2 + .02)), "dk_dark", (x, at[1], z), (0, yw, 0), shadow=False)
        for dx in (-.28, .28):
            g.add(box(.45, .45, .12, 0).move((dx * w_, h_ * .62, d_ / 2 - .06)), "dk_dark", (x, at[1], z), (0, yw, 0), shadow=False)
    g.add(box(9, 1.3, .4, .05), "dk_plaster", (at[0] + q.uniform(-3, 3), at[1], at[2] + 5.2), (0, q.uniform(-6, 6), 0))
    for _ in range(6):
        palms.append((at[0] + q.normal(0, 8), at[1], at[2] + q.normal(0, 4)))


def nile(S, z, x0=-120, x1=120, wide=14.0, cliffs=True, seed=7, cliff_back=64.0):
    """the far river along x at depth z: a flowing blue ribbon `wide` across between mud banks, green field strips with ragged edges on both sides,
    reeds on the banks, rows of small palms, four tiny mud-brick villages, two sail boats (moving parts "dk_boat0", "dk_boat1"; slide them along x),
    and (cliffs) a low pale escarpment cliff_back metres behind the far bank. Everything lies a few centimetres over y = 0 on flat ground.
    Returns {"boats": start points of the two boats, "villages": their middles}"""
    mats(S)
    g, q = _G(S, (0, 0, 0), 0), np.random.default_rng(seed)
    n = max(8, int((x1 - x0) / 4))
    X = np.linspace(x0, x1, n)
    zc = z + 3.2 * np.sin(X * .031 + 1) + 1.4 * np.sin(X * .073)
    hw = wide / 2 + .6 * np.sin(X * .05 + 2)
    wn = 11 + 4.5 * np.sin(X * .043 + q.uniform(0, 6)) + 2.2 * np.sin(X * .19 + 1) + q.normal(0, .5, n)
    wf = 13 + 5.0 * np.sin(X * .037 + q.uniform(0, 6)) + 2.0 * np.sin(X * .16 + 2) + q.normal(0, .5, n)

    def strip(rows, mat):                                         # rows: list of (z array, y)
        m = sheet(np.array([np.stack([X, np.full(n, y), zz], 1) for zz, y in rows])).outward((0, -9999, z))
        m.uv = m.v[:, [0, 2]]
        g.add(m, mat, shadow=False)
    strip([(zc - hw, .07), (zc + hw, .07)], "dk_nile")
    for s, wd in ((1, wn), (-1, wf)):
        strip([(zc + s * hw, .07), (zc + s * (hw + .9), .16)], "dk_bank")
        strip([(zc + s * (hw + .9), .16), (zc + s * (hw + .9 + wd * .5), .17), (zc + s * (hw + .9 + wd), .16), (zc + s * (hw + 1.6 + wd), -.04)], "dk_field")
    reeds, palms = [], []
    for k in range(n * 2):
        i = int(q.integers(0, n))
        s = 1 if k % 2 else -1
        reeds.append((X[i] + q.uniform(-2, 2), .14, zc[i] + s * (hw[i] + q.uniform(.5, 1.6))))
    for k in range(int((x1 - x0) / 5.5)):                         # palms in rows along the field edges, and loose among the fields
        i = int(q.integers(0, n))
        s = 1 if q.random() < .55 else -1
        wd = wn[i] if s > 0 else wf[i]
        d = hw[i] + (wd * q.uniform(.86, 1.0) if q.random() < .6 else q.uniform(2, wd))
        palms.append((X[i] + q.uniform(-2, 2), .14, zc[i] + s * d))
    vill = []
    for k, t in enumerate((.12, .37, .63, .88)):
        vx = x0 + (x1 - x0) * (t + q.uniform(-.04, .04))
        i = int(np.argmin(np.abs(X - vx)))
        s = 1 if k % 2 else -1
        vz = zc[i] + s * (hw[i] + (wn[i] if s > 0 else wf[i]) + 4.5)
        _village(g, (vx, 0, vz), seed + k, palms)
        vill.append((vx, 0, vz))
    tr, cr = _palms_far(palms, seed)
    g.add(tr, "trunk")
    g.add(cr, "leaf_dark")
    if cliffs:                                                    # the far desert edge
        m = 40
        u = np.linspace(x0 - 30, x1 + 30, m)
        zz = z - wide / 2 - cliff_back - 6 * np.sin(u * .02)
        prof = [(0, 0), (.25, 2.5), (.5, 5.5), (.6, 9.0), (.95, 9.6), (1, 10.5)]
        hh = 1 + .18 * np.sin(u * .045 + 1) + .10 * np.sin(u * .13)
        V = np.array([np.stack([u, y * hh, zz - d * 9 + 1.2 * np.sin(u * .21 + y)], 1) for d, y in prof] + [np.stack([u, 10.5 * hh, zz - 40], 1)])
        cm_ = sheet(V).outward((0, 5, z - 9999))
        cm_.uv = np.stack([np.tile(u, len(V)), V[..., 1].ravel() * 1.4], 1)
        g.add(cm_, "dk_crag", shadow=False)
    g.done()
    P.tufts(S, reeds, 1.25, ("dk_reed_g1", "dk_reed_g2"), seed + 2, 9)
    bp = []
    for k, t in enumerate((.36, .60)):
        bx = x0 + (x1 - x0) * t
        i = int(np.argmin(np.abs(X - bx)))
        p = (float(bx), .07, float(zc[i] + (1.5 if k else -1.8)))
        _boat(S, f"dk_boat{k}", p, 180 * k, 7.0 - k, seed + k)
        bp.append(p)
    return {"boats": bp, "villages": vill}


def pyramids(S, spots, stepped=(), yaw=14.0):
    """far pyramids: spots = [(x, z, size)] with size = the side of the base (height is .64 of it; a 4th value sets a spot's own yaw).
    stepped = indexes of the ones built in six steps; the others are smooth with a gilded tip. The two faces turned from the sun are a darker, cooler stone.
    Each stands on a low base with an enclosure wall and a small chapel on its +z side. Returns the world tops"""
    mats(S)
    sun = np.array([math.sin(math.radians(128)), 0, -math.cos(math.radians(128))])
    lit, dark, extra, gold, tops = [], [], [], [], []

    for k, sp in enumerate(spots):
        x, z, s = sp[:3]
        yw = math.radians(sp[3] if len(sp) > 3 else yaw + 9 * ((k * 7) % 5 - 2))
        R = np.array([[math.cos(yw), 0, math.sin(yw)], [0, 1, 0], [-math.sin(yw), 0, math.cos(yw)]])
        H = s * .64
        W_ = lambda p: np.array(p, float) @ R.T + [x, 0, z]
        steps = 6 if k in stepped else 1
        tiers = []
        for j in range(steps):
            a0, a1 = s / 2 * (1 - j / steps * (.86 if steps > 1 else 1)), s / 2 * (1 - (j + 1) / steps * (.86 if steps > 1 else 1))
            if steps > 1:
                a1 = a0 - (a0 - a1) * .42
            else:
                a1 = s * .012
            tiers.append((a0, a1, H * j / steps if steps > 1 else 0, H * (j + 1) / steps if steps > 1 else H * .975))
        for a0, a1, y0, y1 in tiers:
            for f in range(4):
                c, sn = [(1, 0), (0, 1), (-1, 0), (0, -1)][f]     # face normal direction in the pyramid's own turn
                nx = np.array([c, 0, sn], float) @ R.T
                tx = np.array([-sn, 0, c], float)
                b0, b1 = np.array([c, 0, sn]) * a0, np.array([c, 0, sn]) * a1
                p = [W_(b0 - tx * a0 + [0, y0, 0]), W_(b0 + tx * a0 + [0, y0, 0]), W_(b1 + tx * a1 + [0, y1, 0]), W_(b1 - tx * a1 + [0, y1, 0])]
                sl = math.hypot(y1 - y0, a0 - a1)
                fu = 62.0 / s                                    # every pyramid shows about a hundred courses, whatever its size
                uv = [(-a0 * fu, y0 * 1.2 * fu), (a0 * fu, y0 * 1.2 * fu), (a1 * fu, (y0 * 1.2 + sl) * fu), (-a1 * fu, (y0 * 1.2 + sl) * fu)]
                m = Mesh(p, [[0, 2, 1], [0, 3, 2]])
                m = m.outward((x, H * .3, z))
                m.uv = np.array(uv, float)
                (lit if nx @ sun > -.05 else dark).append(m)
            top = Mesh([W_((-a1, y1, -a1)), W_((a1, y1, -a1)), W_((a1, y1, a1)), W_((-a1, y1, a1))], [[0, 2, 1], [0, 3, 2]]).outward((x, -99, z))
            lit.append(top)
        if steps == 1:
            gold.append(_taper(s * .05, s * .034, s * .05, s * .024, s * .024, 0).move((x, H * .965, z), (0, math.degrees(yw), 0)))
        tops.append((x, H, z))
        wl = s * .66                                              # enclosure wall and chapel
        for f in range(4):
            c, sn = [(1, 0), (0, 1), (-1, 0), (0, -1)][f]
            extra.append(box(2 * wl + .8 if sn else .8, s * .035, .8 if sn else 2 * wl + .8, .05).move(tuple(W_((c * wl, 0, sn * wl))), (0, math.degrees(yw), 0)))
        extra.append(_taper(s * .16, s * .075, s * .11, s * .008, s * .008, .05).move(tuple(W_((0, 0, s * .5 + s * .08))), (0, math.degrees(yw), 0)))
    if lit:
        S.add(_join(lit), "dk_pyr", shadow=False)
    if dark:
        S.add(_join(dark), "dk_pyr_sh", shadow=False)
    if extra:
        S.add(_join(extra), "dk_plaster", shadow=False)
    if gold:
        S.add(_join(gold), "dk_gold", shadow=False)
    return tops


# ---------------------------------------------------------------- ground dressing
def _bones(q):
    """the bleached ribs, spine, skull and leg bones of an ox, half buried; about 1.4 m long along x"""
    ms = [tube([(-.6, .06, 0), (-.2, .10, .02), (.3, .09, 0), (.62, .05, -.03)], .028, 5)]
    for k, x in enumerate(np.linspace(-.42, .30, 6)):
        for s in (-1, 1):
            if q.random() < .85:
                hgt = .26 + .05 * math.sin(k)
                ms.append(tube([(x, .09, 0), (x + .02, hgt, s * .14), (x + .03, hgt * .8, s * .25), (x + .03, .0, s * .30)], [.016, .014, .012, .008], 4))
    ms.append(sphere(1, 8, 5).move((.80, .08, -.05), (0, 20, 0), (.16, .09, .10)))
    ms.append(box(.16, .06, .08, .02).move((.95, .03, -.10), (0, 20, 0)))
    for s in (-1, 1):
        ms.append(tube([(.74, .14, s * .07 - .05), (.70, .22, s * .20 - .05), (.78, .30, s * .26 - .05)], [.022, .016, .006], 4))
    for k in range(3):
        p = np.array([q.uniform(-.9, .6), .025, q.uniform(-.6, .6)])
        d = np.array([math.cos(k * 2.1), 0, math.sin(k * 2.1)]) * .19
        ms.append(tube([p - d, p + d], .020, 5))
        ms += [sphere(.032, 6, 4).move(tuple(p - d)), sphere(.032, 6, 4).move(tuple(p + d))]
    return _join(ms)


def _sherds(q, n=8):
    """broken pot pieces lying about within half a metre"""
    ms = []
    for _ in range(n):
        m = lathe([(.14, 0), (.19, .09), (.16, .19)], 3, arc=q.uniform(35, 80))
        ms.append(_both(m).move((q.normal(0, .22), .012, q.normal(0, .22)), (q.uniform(72, 108), q.uniform(0, 360), q.uniform(-20, 20)), q.uniform(.22, .55)))
    return _join(ms)


def _mound(L, Wd, hm, q):
    """a low wind-ripple mound: long gentle side, steeper lee side, fine ripples; its rim dips just under the ground"""
    u, v = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(-1, 1, 11))
    sm = lambda t: t * t * (3 - 2 * t)
    f = np.where(v < .3, sm(np.clip((v + 1) / 1.3, 0, 1)), sm(np.clip((1 - v) / .7, 0, 1)))
    e = np.clip(1 - u * u, 0, 1) ** 2 * f                         # no slope at the rim, so it grows out of the ground without an edge
    y = hm * e * (1 + .08 * np.sin(v * 16 + u * 2)) - .008
    z = v * Wd + .18 * Wd * u * u
    return np.stack([u * L, y, z], 2)


def scatter(S, x0, x1, z0, z1, clear=None, seed=1, rocks=260, pebbles=420, tufts=160, bones=3, sherds=4, mounds=None, ground=None, ground_at=(0, 0, 0)):
    """ground dressing over the rectangle x0..x1, z0..z1 (y = 0): small rocks and pebbles in three stone tones, lying in loose drifts; dry camel-thorn tufts;
    a few bleached ox skeletons and clusters of potsherds; low rippled sand mounds in the ground's own material (`ground`, default the place's "dsand").
    clear(x, z) -> True keeps a spot empty (haul lanes, standing spots). The counts suit about 40 x 25 m; call it again for other stretches
    (seen from the ground, 2.5 rocks and 6 pebbles per square metre look dense).
    ground_at = the `at` the place gave its ground when it added it (a kit.ground() sheet): the mounds then carry on the ground's own sand pattern
    without a visible patch. Give it whenever the ground was not added at (0, 0, 0).
    mounds = how many (default: one per 55 square metres, at most 48)"""
    mats(S)
    q = np.random.default_rng(seed)
    free = (lambda x, z: not clear(x, z)) if clear else (lambda x, z: True)
    cen = [(q.uniform(x0, x1), q.uniform(z0, z1)) for _ in range(max(4, int((x1 - x0) * (z1 - z0) / 28)))]

    def pts(n, spread=1.6, loose=.45):
        out, tries = [], 0
        while len(out) < n and tries < n * 8:
            tries += 1
            if q.random() < loose:
                x, z = q.uniform(x0, x1), q.uniform(z0, z1)
            else:
                c = cen[int(q.integers(0, len(cen)))]
                x, z = c[0] + q.normal(0, spread), c[1] + q.normal(0, spread)
            if x0 <= x <= x1 and z0 <= z <= z1 and free(x, z):
                out.append((x, 0.0, z))
        return out
    mt = ("dk_peb_a", "dk_peb_b", "dk_peb_c")
    if rocks:
        p = pts(rocks)
        s = np.clip(q.lognormal(math.log(.085), .50, len(p)), .035, .34)
        for k in range(3):
            if p[k::3]:
                S.add(_strew(p[k::3], s[k::3], q), mt[k])
    if pebbles:
        p = pts(pebbles, 1.1, .35)
        s = q.uniform(.014, .045, len(p))
        for k in range(3):
            if p[k::3]:
                S.add(_strew(p[k::3], s[k::3], q, lo=True, flat=(.5, .9)), mt[(k + 1) % 3], shadow=False)
    if tufts:
        p = pts(tufts, 2.2, .6)
        P.tufts(S, [(x, 0, z) for x, _, z in p[::2]], .40, ("dk_thorn_a", "dk_thorn_b"), seed + 3, 10)
        P.tufts(S, [(x, 0, z) for x, _, z in p[1::2]], .24, ("dk_thorn_b", "dk_thorn_a"), seed + 4, 8)
    bn = [_bones(q).move((x, 0, z), (0, q.uniform(0, 360), 0), q.uniform(.8, 1.1)) for x, _, z in pts(bones, 1, 1)] if bones else []
    if bn:
        S.add(_join(bn), "dk_bone")
    sh = [_sherds(q, int(q.integers(6, 11))).move((x, 0, z)) for x, _, z in pts(sherds, 1, 1)] if sherds else []
    if sh:
        S.add(_join(sh), "dk_clay")
    nm = min(48, int((x1 - x0) * (z1 - z0) / 55)) if mounds is None else mounds
    ms, tries = [], 0
    while len(ms) < nm and tries < nm * 10:
        tries += 1
        x, z, L_, Wd, yw = q.uniform(x0, x1), q.uniform(z0, z1), q.uniform(1.4, 3.2), q.uniform(.6, 1.2), math.radians(q.uniform(-22, 22))
        c, s = math.cos(yw), math.sin(yw)
        if not all(free(x + a * L_ * c + b * Wd * s, z - a * L_ * s + b * Wd * c) for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1.2), (0, -1.2), (.6, .8), (-.6, .8), (.6, -.8), (-.6, -.8))):
            continue
        V = _mound(L_, Wd, q.uniform(.05, .11), q)
        V = np.stack([x + V[..., 0] * c + V[..., 2] * s, V[..., 1], z - V[..., 0] * s + V[..., 2] * c], 2)
        m = sheet(V).outward((x, -99, z))
        m.uv = m.v[:, [0, 2]] - [ground_at[0], ground_at[2]]
        ms.append(m)
    if ms:
        S.add(_join(ms), _sand_mat(S, ground), shadow=False)
    return {"rocks": rocks, "pebbles": pebbles, "mounds": len(ms)}
