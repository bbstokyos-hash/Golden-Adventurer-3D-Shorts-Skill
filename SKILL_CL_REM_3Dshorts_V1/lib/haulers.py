"""Trucks and work machines: rigid trucks with six bodies, a semi tractor with trailers, farm tractor, farm trailer, plough,
excavator, concrete mixer, forklift, road roller, tow truck.

`at` is the ground point under the middle, `yaw` turns, the nose points to +x, the driver sits on the left (-z), wheels stand on y = 0.
node=None: one still object merged into the place. node="truck": moving parts are nodes "truck_<part>".
Every machine is built once in its own metres (class Rig) and can then be set down many times; all shapes are made by code and generic.
"""
import math

import cv2
import numpy as np

import tex as T
import wheels as W
import kit
from kit import Mesh, cyl, extrude, lathe, many, sag, sheet, sphere, tube
from snowkit import loft

PI = math.pi
TILE = 4.4                                                        # one picture of the painted sheet metal covers this many metres; its lower edge lies on the ground


# ---------------------------------------------------------------- painted surfaces
def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def tex_coat(base="#c8352b", n=1024, seed=31, wear=.35, mud=.55, high=.78):
    """machine paint, one tile 4.4 m high standing on the ground: dried mud and splashes low down (up to `high` metres), rain streaks, faint dust, a few chips (wear)"""
    r = np.random.default_rng(seed)
    y = (1 - (np.arange(n) + .5) / n)[:, None] * TILE
    im = T.rgb(base) * (.95 + .08 * T.noise(n, 4, seed, 4))[..., None]
    st = np.clip(T.strokes(n, 420, 150, 7, PI / 2, .05, seed + 1), -1, 1)      # rain has drawn the dust into streaks
    im = im * (1 + .035 * st)[..., None] + 255 * .035 * np.clip(st, 0, 1)[..., None]
    q = T.noise(n, 9, seed + 2, 5)
    col = T.paint("#94795a", "#6b543c", "#b39a78", T.noise(n, 24, seed + 3, 3))
    k = _ss((high - y + .85 * (q - .5)) / .62) * mud
    k = np.maximum(k, .16 * mud * _ss((2.1 - y + .9 * (q - .5)) / 1.4))
    dots = np.zeros((n, n), np.float32)
    for _ in range(620):                                          # splashes thrown up by the wheels
        yy = r.uniform(.25, high + .55)
        c = (int(r.integers(0, n)), int((1 - yy / TILE) * n))
        cv2.ellipse(dots, c, (int(r.integers(1, 3)), int(r.integers(1, 5))), float(r.normal(0, 14)), 0, 360, float(r.uniform(.2, 1)), -1, cv2.LINE_AA)
    k = np.clip(np.maximum(k, dots * mud * .55), 0, 1)[..., None]
    im = im * (1 - k) + col * k
    for _ in range(int(260 * wear)):                              # chips: a dark rim round bare primer
        c = np.array([r.integers(0, n), (1 - r.uniform(0, 1) ** 1.6 * (.40 + .5 * wear)) * n])
        s = r.uniform(.8, 1.7 + 1.6 * wear)
        p = np.array([[c[0] + math.cos(a) * s * r.uniform(.5, 1.5), c[1] + math.sin(a) * s * r.uniform(.5, 1.2)] for a in np.linspace(0, 6.28, 8)[:-1]])
        cv2.fillPoly(im, [np.int32(p * 8)], (96, 60, 42), cv2.LINE_AA, 3)
        cv2.fillPoly(im, [np.int32((c + (p - c) * .55) * 8)], (150, 146, 142), cv2.LINE_AA, 3)
    return T.done(im)


def tex_grime(base="#34323a", n=1024, seed=41, dust="#8a7356", much=.5):
    """chassis steel and rubber: dark, with patches of dry dust, oil and a little rust"""
    a, b = T.noise(n, 6, seed, 5), T.noise(n, 22, seed + 1, 4)
    im = T.rgb(base) * (.86 + .26 * b)[..., None]
    k = (_ss((a - .42) / .45) * much * (.55 + .45 * b))[..., None]
    im = im * (1 - k) + T.rgb(dust) * k
    k = (_ss((T.noise(n, 13, seed + 2, 4) - .74) / .12) * .5 * much)[..., None]
    im = im * (1 - k) + T.rgb("#7a4426") * k
    return T.done(im + T.strokes(n, 260, 60, 2, .3, 1.2, seed + 3)[..., None] * 9)


def tex_metal(base="#b9c0c8", n=1024, seed=51, streak=.10):
    """bare sheet metal: fine drawn grain, dull patches, scratches, streaks of dirt running down"""
    r = np.random.default_rng(seed)
    g = cv2.resize(r.random((n, 24)).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    im = T.rgb(base) * (.92 + .10 * g + .12 * (T.noise(n, 5, seed, 4) - .5))[..., None]
    run = T.rust_runs(n, 26, seed + 1, 14, 300)[..., None] * streak * 3
    im = im * (1 - run) + T.rgb("#6d6154") * run
    return T.done(im + np.clip(T.strokes(n, 190, 90, 2, .1, .8, seed + 2), 0, 1)[..., None] * 34)


def tex_checker(base="#9aa0a8", n=512, seed=61):
    """steel tread plate: raised crossed lozenges with shiny tops, dirt between them"""
    im = T.rgb(base) * (.70 + .22 * T.noise(n, 7, seed, 4))[..., None]
    k = 8
    s = n // k
    for a in range(k):
        for b in range(k):
            c = (int((a + .5) * s), int((b + .5) * s))
            ang = 45 if (a + b) % 2 else -45
            cv2.ellipse(im, (c[0] + 2, c[1] + 2), (int(s * .42), int(s * .13)), ang, 0, 360, T.hx(base, .42), -1, cv2.LINE_AA)
            cv2.ellipse(im, c, (int(s * .40), int(s * .11)), ang, 0, 360, T.hx(base, 1.32), -1, cv2.LINE_AA)
    k = (_ss((T.noise(n, 5, seed + 1, 4) - .5) / .3) * .45)[..., None]
    return T.done(im * (1 - k) + T.rgb("#7a664c") * k)


def tex_canvas(base="#8a8a5c", n=1024, seed=71):
    """tarpaulin: woven cloth, soft folds, sewn seams every half tile, water stains and dust"""
    yy, xx = np.mgrid[0:n, 0:n]
    im = T.rgb(base) * (.90 + .20 * T.noise(n, 5, seed, 5))[..., None]
    im *= (1 + .045 * np.sin(xx * PI / 2) + .045 * np.sin(yy * PI / 2) + .07 * T.strokes(n, 160, 300, 26, PI / 2, .25, seed + 1))[..., None]
    k = (_ss((T.noise(n, 7, seed + 2, 4) - .60) / .2) * .28)[..., None]
    im = im * (1 - k) + T.rgb("#c2b48e") * k
    for q in (0, n // 2):
        cv2.line(im, (q + 6, 0), (q + 6, n), T.hx(base, .55), 5)
        cv2.line(im, (q + 14, 0), (q + 14, n), T.hx(base, 1.25), 3)
        for v in range(0, n, 26):
            for d in (24, 34):
                cv2.line(im, (q + d, v), (q + d, v + 13), T.hx(base, 1.45), 3)
    return T.done(im)


def tex_ply(base="#c9a877", n=1024, seed=81):
    """plywood lining of a van body: broad sheets, screws, scuffs low down"""
    im = T.rgb(base) * (.93 + .12 * T.noise(n, 3, seed, 5) + .05 * T.strokes(n, 700, 200, 5, PI / 2, .06, seed + 1))[..., None]
    for x in (0, n // 2):
        cv2.line(im, (x + 3, 0), (x + 3, n), T.hx(base, .5), 6)
        for v in range(40, n, 120):
            for d in (24, n // 2 - 18):
                cv2.circle(im, (x + d, v), 6, T.hx(base, .45), -1, cv2.LINE_AA)
    return T.done(im + T.strokes(n, 120, 120, 4, .1, .5, seed + 2)[..., None] * 14)


def tex_letters(text, fg="#ffffff", n=1024, h=256, font=None):
    """words on a clear ground, as wide as the picture allows"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (n, h), (*(int(v) for v in T.rgb(fg)), 0))
    d, s = ImageDraw.Draw(im), int(h * .92)
    while s > 10 and ImageFont.truetype(T.FONT, s).getlength(text) > n * .96:
        s -= 2
    d.text((n / 2, h / 2), text, font=ImageFont.truetype(T.FONT, s), fill=tuple(int(v) for v in T.rgb(fg)) + (255,), anchor="mm")
    a = np.array(im)
    k = .80 + .20 * _ss((T.noise(1024, 60, 5, 3) - .12) / .2)     # a little worn
    a[..., 3] = (a[..., 3] * k[:h, :n]).astype(np.uint8)
    return a


def tex_gravel(base="#a59b8a", n=1024, seed=91):
    """broken stone, stone beside stone"""
    r = np.random.default_rng(seed)
    im = np.full((n, n, 3), T.rgb("#5c5348"), np.float32)
    for k in range(5200):
        c, s = r.integers(0, n, 2), r.uniform(7, 21) * (1 - .45 * k / 5200)
        a = np.sort(r.uniform(0, 2 * PI, 7))
        p = np.stack([np.cos(a) * s * r.uniform(.8, 1.2, 7), np.sin(a) * s * r.uniform(.6, 1.0, 7)], 1)
        v = T.warm(T.rgb(base) * r.uniform(.66, 1.22), r.uniform(-.06, .08))
        for dx in (0, n, -n):
            for dy in (0, n, -n):
                q = p + c + [dx, dy]
                if q.max() < 0 or q.min() > n:
                    continue
                cv2.fillPoly(im, [np.int32((q + 2.5) * 8)], tuple(float(e) for e in v * .40), cv2.LINE_AA, 3)
                cv2.fillPoly(im, [np.int32(q * 8)], tuple(float(e) for e in v), cv2.LINE_AA, 3)
                cv2.fillPoly(im, [np.int32((c + [dx, dy] + p * .55 - 1.5) * 8)], tuple(float(e) for e in v * 1.14), cv2.LINE_AA, 3)
    return T.done(im)


def tex_hazard(base="#f2b51d", n=256, dark="#26242a"):
    """slanted warning stripes"""
    y, x = np.mgrid[0:n, 0:n]
    k = _ss((np.abs(((x + y) / n * 2) % 1 - .5) - .25) * 40 + .5)[..., None]
    return T.done((T.rgb(base) * k + T.rgb(dark) * (1 - k)) * (.88 + .2 * T.noise(n, 6, 3, 4))[..., None])


def mats(S):
    """every material of this pack; safe to call more than once"""
    W.mats(S)
    if "ha_frame" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "ha_" + name, fn, *a, **k)
    S.mat("ha_frame", "#ffffff", g("grime", tex_grime), 1.6, .74, .15, bump=.35)
    S.mat("ha_tyre", "#ffffff", g("tyre", tex_grime, "#2b292d", 1024, 43, "#86745c", .34), .9, .88, bump=.35)
    S.mat("ha_farmtyre", "#ffffff", g("farmtyre", tex_grime, "#2d2a2b", 1024, 44, "#7a5c3e", .85), 1.1, .92, bump=.45)
    S.mat("ha_track", "#ffffff", g("track", tex_grime, "#5b5a60", 1024, 45, "#7d6044", .62), .9, .5, .45, bump=.45)
    S.mat("ha_steel", "#ffffff", g("steel", tex_metal, "#8f969e"), 1.2, .42, .55, bump=.25)
    S.mat("ha_alu", "#ffffff", g("alu", tex_metal, "#c6ccd2", 1024, 53, .06), 1.4, .34, .45, bump=.2)
    S.mat("ha_bright", "#e4e8ee", rough=.16, metal=.9)             # ground steel: ram rods, worn edges
    S.mat("ha_checker", "#ffffff", g("checker", tex_checker), .42, .46, .4, bump=.7)
    S.mat("ha_deck", "#ffffff", g("deck", T.planks, "#a07a50", 1024, 4, 215, "#3b2a1e"), .9, .88, bump=.6)
    S.mat("ha_crate", "#ffffff", g("crate", T.planks, "#cda064", 1024, 5, 216, "#6d4c2c"), .8, .85, bump=.6)
    S.mat("ha_crateb", "#ffffff", g("crateb", T.planks, "#a9793f", 1024, 5, 217, "#54381f"), .8, .85, bump=.6)
    S.mat("ha_ply", "#ffffff", g("ply", tex_ply), 1.25, .8, bump=.3)
    S.mat("ha_gravel", "#ffffff", g("gravel", tex_gravel), 1.0, .95, bump=.9)
    S.mat("ha_soil", "#ffffff", g("soil", T.blotch, "#6b4c32", "#46301f", "#8d6a48", 1024, 9, 93, 500, "#a08868"), 1.6, .96, bump=.8)
    S.mat("ha_hazard", "#ffffff", g("hazard", tex_hazard), .28, .5)
    S.mat("ha_canvas", "#ffffff", g("canvas", tex_canvas), 1.5, .93, bump=.35)
    for n, c, r, m in (("ha_black", "#27262c", .55, 0), ("ha_grey", "#6f7278", .55, .1), ("ha_rubber", "#232126", .82, 0), ("ha_rim", "#d2ccbe", .42, .15), ("ha_lining", "#b7ab98", .93, 0), ("ha_floor", "#3b3533", .95, 0),
                       ("ha_dash", "#3a3a42", .66, 0), ("ha_seat", "#44506a", .92, 0), ("ha_seatb", "#8b3f2c", .55, 0), ("ha_stone_a", "#b4aa98", .92, 0), ("ha_stone_b", "#8c8375", .92, 0), ("ha_rope", "#c9b183", .95, 0),
                       ("ha_red", "#c62a26", .35, 0), ("ha_yellow", "#f0b322", .4, 0), ("ha_white", "#ece8de", .4, 0), ("ha_blue", "#3f78a8", .45, 0), ("ha_sack_b", "#c7b38a", .95, 0), ("ha_exhaust", "#7d6f66", .5, .5), ("ha_hose", "#1f1e22", .5, 0)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("ha_gap", "#141217", kind="flat")
    S.mat("ha_amber", "#ff9b26", rough=.18, emit=.25)
    S.mat("ha_mirror", "#c4d6e4", rough=.05, metal=.9)
    S.mat("ha_glass", "#9cc6d8", rough=.05, metal=.1, alpha=.30)


def coat(S, color, work=False):
    """weathered paint in any colour (work=True: a machine that lives in the mud); returns the material's name"""
    k = ("ha_work_" if work else "ha_coat_") + color[1:].lower()
    if k not in S.mats:
        if work:
            S.mat(k, "#ffffff", T.get(S.texdir, k, tex_coat, color, 1024, 37, 1.0, .9, 1.25), TILE, .42, .08, bump=.18)
        else:
            S.mat(k, "#ffffff", T.get(S.texdir, k, tex_coat, color), TILE, .24, .06, bump=.08)
    return k


def words(S, text, fg):
    """lettering as a material; returns its name (None when there is no text)"""
    if not text:
        return None
    k = "ha_txt_" + "".join(c if c.isalnum() else "_" for c in text.lower())[:24] + "_" + fg[1:].lower()
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, tex_letters, text, fg), 1.0, .5, alpha=.995)
    return k


def _tone(c, k):
    """a darker (k < 1) or lighter shade of a colour"""
    return "#%02x%02x%02x" % tuple(int(np.clip(v * k, 0, 255)) for v in T.rgb(c))


# ---------------------------------------------------------------- recorder
class Rig(W.Rec):
    """a vehicle in its own metres. Parts made with own() take their pieces in the vehicle's metres too: the pivot is subtracted here"""

    def __init__(s):
        super().__init__()
        s.off = {}

    def own(s, name, at, parent=None):
        s.off[name] = np.asarray(at, float)
        return s.part(name, tuple(s.off[name] - s.off.get(parent, 0)), parent=parent)

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, part=None, shadow=True):
        super().add(m, mat, tuple(np.asarray(at, float) - s.off.get(part, 0)), rot, scale, part, shadow)

    def line(s, paths, w=.010, mat="ha_gap", part=None):
        super().line([np.asarray(p, float) - s.off.get(part, 0) for p in paths if len(p) > 1], w, mat, part)

    def shift(s, d):
        """moves the whole vehicle in its own metres"""
        d = np.asarray(d, float)
        s.p = [(m if part else m.move(d), mat, part, sh) for m, mat, part, sh in s.p]
        s.l = [(P if part else [q + d for q in P], w, mat, part) for P, w, mat, part in s.l]
        s.n = {k: (a if pa else tuple(np.asarray(a) + d), r, pa) for k, (a, r, pa) in s.n.items()}
        return s


SOILED = ("PAINT", "PAINT2", "BODY")


def _soil(R):
    """lays the painted picture on the metal so that its lower edge is the ground: mud stays low on every machine"""
    if getattr(R, "clean", False):
        return R
    out = []
    for m, mat, part, sh in R.p:
        if mat in SOILED:
            M = R.world(part)
            v, n = m.v @ M[:3, :3].T + M[:3, 3], m.n @ M[:3, :3].T
            u = v[:, 0] - np.abs(v[:, 2]) * np.clip(v[:, 0] / 3.5, -1, 1)
            h = v[:, 1] + .3 * np.clip(1.25 - np.abs(v[:, 2]), 0, 2) * np.abs(n[:, 1])
            m = Mesh(m.v, m.i, m.n, np.stack([u, h], 1), m.e)
        out.append((m, mat, part, sh))
    R.p = out
    return R


_BUILT = {}


def _once(key, fn, *a, **k):
    """builds a vehicle the first time it is asked for and keeps it"""
    if key not in _BUILT:
        _BUILT[key] = _soil(fn(*a, **k))
    return _BUILT[key]


def _put(S, R, at, yaw, node, paints, tow=None):
    W.put(S, R, at, yaw, node, paints)
    if node and tow:
        S.nodes[node]["parent"] = tow


# ---------------------------------------------------------------- small shapes
def _pattern(b):
    """the corner signs of a bevelled box and what is added to its half size at every point: the same for all sizes, so boxes need no loops"""
    m = kit.box(2.0, 2.0, 2.0, b, False)
    k = np.abs(m.n).argmax(1)
    return np.sign(m.v), (np.abs(m.v) < 1 - 1e-6).astype(float), m.n, m.i, np.where(k == 0, 2, 0), np.where(k == 1, 2, 1)


CUBE, SHARP = _pattern(.2), _pattern(0)


def box(w, h, d, bevel=.03, base=True):
    """box with chamfered edges; base=True puts its bottom on y = 0 (the same shape as kit.box, made at once)"""
    b = min(bevel, w * .45, h * .45, d * .45)
    sg, cut, n, i, u, v = CUBE if b > 0 else SHARP
    V = sg * (np.array([w, h, d]) / 2 - cut * b)
    if base:
        V = V + [0, h / 2, 0]
    k = np.arange(len(V))
    return Mesh(V, i, n, np.stack([V[k, u], V[k, v]], 1))


def bx(x0, x1, y0, y1, z0, z1, b=.012):
    """box given by its extents"""
    return box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0), b, False).move(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))


def zc(r, h, seg=14, r2=None):
    """a drum lying across (axis z), centred"""
    return cyl(r, h, r2, seg).move((0, -h / 2, 0)).move(rot=(90, 0, 0))


def xc(r, h, seg=14, r2=None):
    """a drum pointing forward (axis x), centred"""
    return cyl(r, h, r2, seg).move((0, -h / 2, 0)).move(rot=(0, 0, -90))


def strut(a, b, w, h, bev=.006):
    """a square bar from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    m = box(float(np.linalg.norm(d)), h, w, bev, False)
    return W.turn(m, (a + b) / 2, d, (0, 1, 0) if abs(d[1]) < .95 * np.linalg.norm(d) else (1, 0, 0))


def rod(a, b, r, seg=8):
    return tube([a, b], r, seg)


def pebble(w, h, d, p=4.0, seg=20, rings=10):
    """a box with very round corners (mirror housings, head rests, hoods), centred; p = 2 egg, 4 soft box, 8 crisp box"""
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / p)
    v, u = np.linspace(-PI / 2, PI / 2, rings + 1)[:, None], np.linspace(0, 2 * PI, seg + 1)[None]
    V = np.stack([w / 2 * f(np.cos(v)) * f(np.cos(u)), np.broadcast_to(h / 2 * f(np.sin(v)), (rings + 1, seg + 1)), d / 2 * f(np.cos(v)) * f(np.sin(u))], 2)
    m = sheet(V).outward((0, 0, 0))
    q = 1 / np.array([w, h, d]) * 2
    n = np.sign(m.v) * np.abs(m.v * q) ** (p - 1) * q
    m.n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    return m


NUT = cyl(1, .8, None, 6)
DOME = sphere(1, 6, 3, .8)


def nuts(pts, r=.016, rot=(90, 0, 0)):
    """hexagon bolt heads; rot turns their axis (default: across, along z)"""
    return many(NUT, [(p, rot, r) for p in pts])


def studs(pts, r=.011):
    """round rivet heads"""
    return many(DOME, [(p, (0, 0, 0), r) for p in pts])


def edge_pts(x0, x1, y0, y1, z, step=.12):
    """points along the edge of a panel standing across z"""
    a = [(x, y, z) for x in np.linspace(x0, x1, max(2, int(abs(x1 - x0) / step))) for y in (y0, y1)]
    return a + [(x, y, z) for y in np.linspace(y0, y1, max(2, int(abs(y1 - y0) / step)))[1:-1] for x in (x0, x1)]


def slab(plan, y, th):
    """a flat plate with the outline plan = [(x, z), ...], from y up to y + th"""
    return extrude([(x, -z) for x, z in plan], th).move((0, y + th / 2, 0), (-90, 0, 0))


def skin(m, d=.03):
    """(inner side, edge): turns a cut surface into real sheet with thickness d, so no opening shows a paper edge"""
    e = np.vstack([m.i[:, [0, 1]], m.i[:, [1, 2]], m.i[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    p, q = m.v[b[:, 0]], m.v[b[:, 1]]
    V = np.stack([q, p, p - m.n[b[:, 0]] * d, q - m.n[b[:, 1]] * d], 1).reshape(-1, 3)
    k = np.arange(len(b))[:, None] * 4
    return W.inside(m, d), Mesh(V, np.vstack([k + [0, 1, 2], k + [0, 2, 3]]))


def half_of(m, s):
    """the triangles on one side (s = 1: right, z > 0; -1: left)"""
    i = m.i[(m.v[m.i][:, :, 2].mean(1) * s) > 0]
    u, k = np.unique(i, return_inverse=True)
    return Mesh(m.v[u], k.reshape(-1, 3), m.n[u], m.uv[u])


def twin(m):
    """a thin sheet seen from both sides"""
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def flap(R, x, y0, y1, z, w, mat="ha_rubber", part=None):
    """a rubber mud flap with its steel strip"""
    v = np.linspace(0, 1, 5)
    g = np.array([[(x - .02 * math.sin(t * 2.4), y1 + (y0 - y1) * t, z + u * w / 2) for u in (-1, 0, 1)] for t in v])
    m = sheet(g)
    R.add(twin(m), mat, part=part)
    R.add(bx(x - .012, x + .012, y1 - .05, y1, z - w / 2, z + w / 2, .004), "ha_steel", part=part)


# ---------------------------------------------------------------- wheels
def _tyre(r, w, lugs=36, rim=.575, seg=32):
    """truck tyre round z: bulging walls, four running ribs with grooves between them, notched shoulders"""
    h = [(rim, .40), (rim + .03, .455), (.70, .492), (.82, .500), (.92, .478), (.965, .445), (.985, .40), (.997, .33), (.997, .285), (.970, .275), (.970, .225), (1, .215), (1, .045), (.970, .035)]
    p = [(q * r, -z * w) for q, z in h] + [(q * r, z * w) for q, z in h[::-1]]
    m = W.zlathe(p, seg)
    if lugs:
        b = box(r * 2 * PI / lugs * .52, r * .040, w * .115, 0, False)
        m = m + many(b, [((math.cos(a) * r * .977, math.sin(a) * r * .977, s * w * .428), (0, 0, math.degrees(a) - 90), 1.0) for a in np.arange(lugs) * 2 * PI / lugs for s in (-1, 1)])
        m = m + many(box(r * .012, r * .10, .004, 0, False), [((math.cos(a) * r * .80, math.sin(a) * r * .80, s * w * .499), (0, 0, math.degrees(a) - 90), 1.0) for a in np.arange(0, lugs, 3) * 2 * PI / lugs for s in (-1, 1)])
    return m


def _wheel(R, part, r, w, side, twins=False, rim="ha_rim", gap=.05, cap="ha_steel", bolts=10, lugs=36):
    """truck wheel on a part that turns round z. Single: bulging disc with hand holes. twins=True: two tyres, deep dish outside, drive hub; the part's origin is the middle of the pair"""
    A = lambda m, mat: R.add(m, mat, rot=(0, 0, 0) if side > 0 else (0, 180, 0), part=part)
    z1 = (w + gap) / 2 if twins else 0
    for z in ((z1, -z1) if twins else (0,)):
        A(_tyre(r, w, lugs).move((0, 0, z)), "ha_tyre")
        A(W.zlathe([(r * .54, z - w * .44), (r * .60, z - w * .46), (r * .60, z - w * .40), (r * .57, z - w * .36)], 28), rim)
    ring = [(r * .57, z1 + w * .38), (r * .60, z1 + w * .42), (r * .60, z1 + w * .47), (r * .572, z1 + w * .48), (r * .55, z1 + w * .44)]
    if twins:
        A(W.zlathe(ring + [(r * .535, z1 + w * .36), (r * .52, z1 - w * .20), (r * .47, z1 - w * .34), (r * .40, z1 - w * .37), (r * .33, z1 - w * .33), (r * .20, z1 - w * .33)], 30), rim)
        A(W.zlathe([(r * .235, z1 - w * .34), (r * .235, z1 + w * .06), (r * .22, z1 + w * .10), (r * .175, z1 + w * .12), (r * .165, z1 + w * .28), (r * .14, z1 + w * .33), (.001, z1 + w * .34)], 20), cap)
        A(nuts([(math.cos(a) * r * .200, math.sin(a) * r * .200, z1 + w * .13) for a in np.arange(8) * PI / 4], r * .020), "ha_frame")
        zn, zh, rh = z1 - w * .27, z1 - w * .345, .43
    else:
        A(W.zlathe(ring + [(r * .53, w * .34), (r * .50, w * .22), (r * .45, w * .20), (r * .37, w * .30), (r * .33, w * .36), (r * .20, w * .37)], 30), rim)
        A(W.zlathe([(r * .225, w * .34), (r * .22, w * .52), (r * .19, w * .56), (r * .15, w * .57), (r * .14, w * .66), (r * .10, w * .69), (.001, w * .70)], 20), cap)
        zn, zh, rh = w * .42, w * .225, .455
    a = np.arange(bolts) * 2 * PI / bolts
    A(nuts([(math.cos(q) * r * .285, math.sin(q) * r * .285, zn) for q in a], r * .034), "ha_bright")
    A(many(xc(1, 1, 10).move(rot=(0, 90, 0)), [((math.cos(q + .3) * r * rh, math.sin(q + .3) * r * rh, zh), (0, 0, math.degrees(q + .3)), (r * .036, r * .062, w * .05)) for q in np.arange(8) * PI / 4]), "ha_gap")
    zb = -z1 - w * .40                                            # brake drum and backing plate close the inner side
    A(W.zlathe([(.001, zb - w * .06), (r * .30, zb - w * .06), (r * .36, zb - w * .02), (r * .50, zb), (r * .545, zb + w * .05)], 24), "ha_frame")


def _spring(R, x, y, z, L=.62, n=6, w=.075, sagging=.085, mat="ha_frame", part=None):
    """leaf spring lying along x under the frame: a stack of bent leaves, clamps, U-bolts and shackles"""
    t = np.linspace(-1, 1, 9)
    for k in range(n):
        q = L * (1 - .135 * k)
        yy = lambda u: y - sagging * (1 - (u * q / L) ** 2) - .017 * k
        a = [(x + u * q, yy(u) + .0075) for u in t] + [(x + u * q, yy(u) - .0075) for u in t[::-1]]
        R.add(extrude(a, w), mat, (0, 0, z), part=part)
    yb = y - sagging - .017 * n
    R.add(bx(x - .09, x + .09, yb - .02, yb + .012, z - w * .75, z + w * .75, .005), "ha_steel", part=part)
    for d in (-.06, .06):
        for s in (-1, 1):
            R.add(rod((x + d, yb - .05, z + s * w * .62), (x + d, y - sagging + .05, z + s * w * .62), .010, 6), "ha_steel", part=part)
    for s in (-1, 1):
        R.add(bx(x + s * L - .035, x + s * L + .035, y - .02, y + .13, z - w * .7, z + w * .7, .012), mat, part=part)
        R.add(zc(.024, w * 1.7, 10), "ha_steel", (x + s * L, y, z), part=part)


def _front_axle(R, x, r, zw, zs=.42, ytop=.72):
    """dropped beam, springs, steering rod and shock absorbers"""
    p = [(x, r, -zw + .10), (x, r - .02, -zw + .22), (x, r - .09, -.50), (x, r - .09, .50), (x, r - .02, zw - .22), (x, r, zw - .10)]
    R.add(tube(p, .048, 8), "ha_frame")
    R.add(rod((x - .20, r - .02, -zw + .2), (x - .20, r - .02, zw - .2), .018, 7), "ha_steel")
    for s in (-1, 1):
        R.add(zc(.075, .16, 12), "ha_frame", (x, r, s * (zw - .16)))
        R.add(strut((x, r - .02, s * (zw - .20)), (x - .20, r - .02, s * (zw - .20)), .03, .04), "ha_frame")
        _spring(R, x, ytop, s * zs, .60, 5, .07, .10)
        R.add(rod((x + .16, r + .02, s * (zs + .10)), (x + .10, ytop + .16, s * (zs + .07)), .030, 9), "ha_black")


def _drive_axle(R, x, r, zw, zs=.50, ytop=.72, shaft=None, springs=True):
    """driven axle: tapered housing, differential, springs; shaft = x where the propeller shaft starts"""
    for s in (-1, 1):
        R.add(W.zlathe([(.085, 0), (.075, zw - .30), (.10, zw - .26), (.10, zw - .10)], 14).move(rot=(0, 0 if s > 0 else 180, 0)), "ha_frame", (x, r, 0))
        if springs:
            _spring(R, x, ytop, s * zs, .70, 7, .08, .09)
    R.add(sphere(.20, 16, 10), "ha_frame", (x, r, 0), scale=(1.0, 1.0, .82))
    R.add(xc(.10, .22, 12, .075), "ha_frame", (x + .22, r + .02, 0))
    R.add(nuts([(x - .165, r + math.cos(a) * .10, math.sin(a) * .09) for a in np.arange(8) * PI / 4], .012, (0, 0, 90)), "ha_steel")
    if shaft:
        a, b = np.array([x + .32, r + .02, 0]), np.array([shaft, .74, 0])
        R.add(rod(a, b, .048, 10), "ha_steel")
        for p in (a, b, (a + b) / 2):
            R.add(xc(.070, .09, 10), "ha_frame", tuple(p))


def _frame(R, x0, x1, y=.70, h=.22, z=.42, gap=.9, tail=True):
    """two pressed-steel rails with flanges, holes and bolts, tied by cross members"""
    for s in (-1, 1):
        R.add(bx(x0, x1, y, y + h, s * z - .006, s * z + .006, .002), "ha_frame")
        for k in (0, 1):
            R.add(bx(x0, x1, y + k * (h - .014), y + k * (h - .014) + .014, s * (z - .07), s * z, .003), "ha_frame")
        n = int((x1 - x0) / .42)
        X = x0 + (np.arange(n) + .5) * (x1 - x0) / n
        R.add(nuts([(q + d, y + h * .72, s * (z + .008)) for q in X for d in (-.05, .05)], .012, (90 * s, 0, 0)), "ha_steel")
        R.add(many(zc(.028, .003, 10), [((q + .15, y + h * .42, s * (z + .0065)), (0, 0, 0), 1.0) for q in X]), "ha_gap")
    for x in np.arange(x0 + .12, x1, gap):
        R.add(tube([(x, y + h * .5, -z), (x, y + h * .5, z)], .045, 8), "ha_frame")
        for s in (-1, 1):
            R.add(bx(x - .10, x + .10, y + .03, y + h - .03, s * (z - .03), s * (z - .008), .004), "ha_frame")


def _tank_side(R, x0, x1, y, z, r=.27, mat="ha_alu"):
    """fuel tank lying along the frame: rounded ends, straps, filler cap, a tread on top"""
    s = 1 if z > 0 else -1
    L = x1 - x0
    R.add(W.xlathe([(.001, 0), (r * .80, .012), (r * .96, .035), (r, .07), (r, L - .07), (r * .96, L - .035), (r * .80, L - .012), (.001, L)], 26), mat, (x0, y, z))
    for q in (x0 + L * .22, x1 - L * .22):
        R.add(W.xlathe([(r + .001, -.03), (r + .010, -.027), (r + .010, .027), (r + .001, .03)], 26), "ha_black", (q, y, z))
        R.add(bx(q - .03, q + .03, y - .08, y + .10, s * .43, z - s * r * .8, .006), "ha_frame")
    R.add(cyl(.050, .05, None, 14), "ha_black", (x1 - L * .10, y + r * .88, z + s * .10), (s * 24, 0, 0))
    R.add(bx(x0 + L * .30, x1 - L * .30, y + r - .02, y + r + .018, z - .10, z + .10, .006), "ha_checker")


def _air_tanks(R, x0, x1, y, z, r=.095, n=2):
    """pressure tanks for the brakes, side by side under the frame, with pipes"""
    s = 1 if z > 0 else -1
    for k in range(n):
        zz = z - s * k * r * 2.25
        L = x1 - x0
        R.add(W.xlathe([(.001, 0), (r * .7, .02), (r, .07), (r, L - .07), (r * .7, L - .02), (.001, L)], 16), "ha_grey", (x0, y, zz))
        for q in (x0 + .14, x1 - .14):
            R.add(W.xlathe([(r + .001, -.018), (r + .007, -.016), (r + .007, .016), (r + .001, .018)], 16), "ha_black", (q, y, zz))
        R.add(tube(W.crv([(x1 - .01, y, zz), (x1 + .06, y, zz), (x1 + .10, y + .08, zz), (x1 + .10, y + .22, s * .40)], 4), .010, 5), "ha_hose")
    R.add(bx(x0 + .1, x1 - .1, y + r, y + r + .025, z - s * (n - 1) * r * 2.25 - .05, z + .05, .004), "ha_frame")


def _battery(R, x0, x1, y0, y1, z0, z1):
    """battery box with a ribbed lid and clips"""
    R.add(bx(x0, x1, y0, y1 - .05, z0, z1, .02), "ha_black")
    R.add(bx(x0 - .012, x1 + .012, y1 - .06, y1, min(z0, z1) - .012, max(z0, z1) + .012, .015), "ha_black")
    zo = z1 if abs(z1) > abs(z0) else z0
    s = 1 if zo > 0 else -1
    for k in range(4):
        x = x0 + (k + .5) * (x1 - x0) / 4
        R.add(bx(x - .012, x + .012, y0 + .03, y1 - .08, zo, zo + s * .010, .003), "ha_black")
    for x in (x0 + .07, x1 - .07):
        R.add(bx(x - .015, x + .015, y1 - .12, y1 - .02, zo + s * .010, zo + s * .024, .004), "ha_steel")


def _guard_arc(R, x, r, z, half, a0=8, a1=172, Rg=None, mat="ha_black", th=.012):
    """mudguard bent round a wheel"""
    a = np.radians(np.linspace(a0, a1, 15))
    q = Rg or r + .10
    for m in W.strip([(x + math.cos(t) * q, r + math.sin(t) * q) for t in a], half, .012, th, .011):
        R.add(m, mat, (0, 0, z))


def _under_engine(R, x, y=.62):
    """what hangs below the cab: sump, block, gearbox, exhaust branch"""
    R.add(bx(x - .45, x + .45, y, y + .55, -.26, .26, .04), "ha_frame")
    R.add(bx(x - .38, x + .30, y - .13, y + .02, -.17, .17, .05), "ha_black")
    R.add(xc(.20, .34, 16, .26), "ha_frame", (x - .60, y + .20, 0))
    R.add(xc(.13, .40, 14, .17), "ha_grey", (x - .92, y + .16, 0))


def _exhaust_low(R, x0, x1, y, z):
    """silencer slung under the frame with its tail pipe"""
    s = 1 if z > 0 else -1
    L = x1 - x0
    R.add(W.xlathe([(.001, -.06), (.05, -.06), (.055, 0), (.15, .03), (.16, .07), (.16, L - .07), (.15, L - .03), (.055, L), (.05, L + .06), (.001, L + .06)], 18), "ha_exhaust", (x0, y, z))
    for q in (x0 + .16, x1 - .16):
        R.add(W.xlathe([(.161, -.02), (.170, -.018), (.170, .018), (.161, .02)], 18), "ha_steel", (q, y, z))
        R.add(rod((q, y + .15, z), (q, y + .30, s * .44), .012, 6), "ha_frame")
    R.add(tube(W.crv([(x0, y, z), (x0 - .22, y, z), (x0 - .36, y - .03, z + s * .06), (x0 - .44, y - .05, z + s * .20)], 5), .045, 10), "ha_exhaust")
    R.add(sphere(.037, 10, 4), "ha_gap", (x0 - .445, y - .052, z + s * .204), scale=(1, 1, .12))


# ---------------------------------------------------------------- cabs
def _shell(R, side, plan, door, win, screen, back=None, belt=1.72, lean=.09, crown=.02, r=.09, h=.056, floor=1.0, cuts=(), more=(), thick=.032, paint="PAINT", lining="ha_lining", hinge=None, bar=False):
    """sheet-metal cab: a rounded solid cut open for doors, panes and lamps. side = outline (x, y), plan = outline (x, z), door / win / more = outlines (x, y) on both sides,
    screen / back = outlines (y, z). The doors become parts "door" (left, the driver's) and "door2", hinged at their front edge; every skin gets an inner lining and real edges"""
    a_, b_ = W.Prof(side), W.Prof(plan)
    top = side[:, 1].max()

    def f(x, y, z):
        t = np.clip((y - belt) / (top - belt), 0, 1.15)
        return W.rmax(a_(x, y + crown * z * z), b_(x, np.abs(z) + lean * t ** 1.25), r)
    lo = [side[:, 0].min() - .12, side[:, 1].min() - .12, plan[:, 1].min() - .12]
    hi = [side[:, 0].max() + .12, top + .12, plan[:, 1].max() + .12]
    B = W.Solid(f, lo, hi)
    m = B.net(h)
    zi, xm = plan[:, 1].max() * .6, (side[:, 0].min() + side[:, 0].max()) / 2
    if floor:
        m = W.clip(m, lambda p: p[:, 1] - floor, B)[0]
    off = []
    for g in cuts:
        m, o = W.clip(m, g, B)
        off.append(o)
    on = lambda P: (lambda p: np.where(np.abs(p[:, 2]) > zi, P(p[:, 0], p[:, 1]), 1.0))
    fr = lambda P, sg: (lambda p: np.where((p[:, 0] - xm) * sg > .1, P(p[:, 1], p[:, 2]), 1.0))
    seals, panes = [], []
    D = W.Prof(door)
    dg = on(D)
    ring = W.clip(W.clip(m, lambda p: dg(p) + .055)[0], lambda p: .045 - dg(p))[0]
    R.add(twin(W.shift(ring, -thick - .006)), "ha_rubber")
    m, rest = W.clip(m, lambda p: dg(p) - .006, B)
    leaf = W.clip(rest, lambda p: -.006 - dg(p), B)[0]
    leaf, pane = W.clip(leaf, on(W.Prof(win)), B)
    for q, sg in ((screen, 1), (back, -1)):
        if q is not None:
            m, o = W.clip(m, fr(W.Prof(q), sg), B)
            panes.append(o)
            seals.append(B.front(W.fine(q, .10), sg, .002, None))
    for q in more:
        m, o = W.clip(m, on(W.Prof(q)), B)
        panes.append(o)
        seals += [B.side(W.fine(q, .12), s, .002, None) for s in (-1, 1)]
    for q, part in [(m, None)] + [(half_of(leaf, s), n) for s, n in ((-1, "door"), (1, "door2"))]:
        if part:
            s = -1 if part == "door" else 1
            x = hinge or door[:, 0].max()
            zz = abs(B.side([(x, belt - .3), (x + .0001, belt - .3)], s, 0)[0][2])
            R.own(part, (x, belt, s * zz))
        inn, rim = skin(q, thick)
        R.add(q, paint, part=part)
        R.add(rim, paint, part=part)
        R.add(inn, lining, part=part)
    for s, n in ((-1, "door"), (1, "door2")):
        R.add(W.shift(half_of(pane, s), -.016), "ha_glass", part=n, shadow=False)
        R.add(tube(W.loop(B.side(W.fine(win, .12), s, .001, None)), .0115, 5, caps=False), "ha_rubber", part=n)
    for q in panes:
        R.add(W.shift(q, -.016), "ha_glass", shadow=False)
    for e in seals:
        R.add(tube(W.loop(e), .0135, 5, caps=False), "ha_rubber")
    if bar:                                                       # upright bar in the middle of a two-piece windscreen
        y = screen[:, 0]
        R.add(tube(B.front([(y.min(), 0), (y.max(), 0)], 1, .004), .016, 6), "ha_rubber")
    return B, off


def _doorwork(R, B, door, belt, half, floor):
    """what a cab door carries: card with arm rest and pocket, winder, outer handle, hinges"""
    x0, x1 = door[:, 0].min(), door[:, 0].max()
    for s, n in ((-1, "door"), (1, "door2")):
        z = s * (half - .055)
        a, b = x0 + .10, x1 - .20
        R.add(bx(a, b, floor + .12, belt - .06, z - s * .012, z + s * .010, .01), "ha_dash", part=n)
        R.add(bx(a + .10, b - .06, floor + .16, floor + .34, z - s * .055, z - s * .010, .014), "ha_black", part=n)
        R.add(bx(a + .06, b - .10, belt - .24, belt - .17, z - s * .085, z - s * .010, .022), "ha_seat", part=n)
        R.add(tube([(b - .14, belt - .32, z - s * .02), (b - .14, belt - .32, z - s * .05), (b - .06, belt - .38, z - s * .055)], .010, 6), "ha_steel", part=n)
        e = B.side([(x0 + .10, belt - .13), (x0 + .28, belt - .13)], s, .0, 0)
        R.add(bx(x0 + .08, x0 + .30, belt - .165, belt - .095, abs(e[0][2]) * s - s * .004, abs(e[0][2]) * s + s * .006, .01), "ha_black", part=n)
        R.add(tube([e[0] + [0, 0, s * .004], e[0] + [.01, 0, s * .036], e[1] + [-.01, 0, s * .036], e[1] + [0, 0, s * .004]], .013, 7), "wh_chrome", part=n)
        for y in (floor + .28, belt - .16):                       # hinges, on the body side of the gap
            q = B.side([(x1 + .035, y), (x1 + .0351, y)], s, 0)
            if len(q):
                R.add(cyl(.016, .11, None, 8), "ha_black", tuple(q[0] - [0, .055, 0]))


def _mirrors(R, q, s, k=1.0, paint="ha_black", drop=.0):
    """big truck mirror on two arms with a small wide-angle one under it; q = where the arms start on the cab"""
    q = np.asarray(q, float)
    z = s * .30 * k
    for y in (.30, -.24 - drop):
        R.add(tube(W.crv([q + [0, y * .75, 0], q + [.05, y, z * .4], q + [.05, y, z]], 4), .012 * k, 6), "ha_black")
    c = q + [.06, .03, z]
    R.add(rod(c + [0, -.30 - drop, 0], c + [0, .30, 0], .012 * k, 6), "ha_black")
    a = -s * 9
    R.add(pebble(.085 * k, .41 * k, .225 * k, 5.5), paint, tuple(c + [.012, .06, 0]), (0, a, 0))
    R.add(box(.008, .355 * k, .175 * k, .002, False), "ha_mirror", tuple(c + [-.029 * k, .06, 0]), (0, a, 0))
    R.add(pebble(.075 * k, .155 * k, .21 * k, 5.0), paint, tuple(c + [.012, -.235, 0]), (0, a, 0))
    R.add(box(.008, .112 * k, .165 * k, .002, False), "ha_mirror", tuple(c + [-.026 * k, -.235, 0]), (0, a, 0))


def _cockpit(R, hip, z2, wheel, dash, floor, half, tilt=56, tunnel=None, back=None, seatm="ha_seat"):
    """inside of a cab: driver's seat on a sprung base, second seat, engine hump with gear lever, dashboard with instruments, steering wheel (part "wheel"), pedals, visors.
    dash = (x of its back edge, y of its top, depth, half width)"""
    A = R.add
    hx, hy, hz = hip
    for z in (hz, z2):
        W.seat(R, (hx, hy, z), .25, .54, 11, mat=seatm, pipe=None, roll=.17, h=.055)
        A(pebble(.15, .20, .30, 3.4), seatm, (hx - .315, hy + .66, z), (0, 0, 11))
        A(bx(hx - .22, hx + .24, floor + .05, hy - .20, z - .21, z + .21, .03), "ha_black")
        A(bx(hx - .26, hx + .28, floor, floor + .05, z - .23, z + .23, .01), "ha_floor")
    if tunnel:
        x0, x1, y, w = tunnel
        A(bx(x0, x1, floor, y, -w, w, .07), "ha_floor")
        A(tube(W.crv([(hx + .30, y - .02, hz + .36), (hx + .33, y + .16, hz + .36), (hx + .26, y + .36, hz + .34)], 4), .012, 7), "ha_steel")
        A(cyl(.045, .08, .022, 10), "ha_rubber", (hx + .30, y - .01, hz + .36))
        A(sphere(.034, 10, 7), "ha_black", (hx + .255, y + .385, hz + .34))
    xb, yt, dd, dh = dash
    A(bx(xb, xb + dd, yt - .25, yt - .02, -dh, dh, .055), "ha_dash")
    A(bx(xb + .05, xb + dd - .04, floor + .10, yt - .20, -dh + .06, dh - .06, .04), "ha_black")
    A(pebble(.30, .17, .58, 4.5), "ha_dash", (xb + .10, yt + .015, hz), (0, 0, -8))      # hood over the instruments
    W.dials(R, xb - .055, yt + .005, ((hz - .15, .060), (hz + .15, .060)))
    W.dials(R, xb - .055, yt + .015, ((hz - .028, .030), (hz + .042, .030)))
    for k in range(5):
        A(bx(xb - .010, xb + .004, yt - .165, yt - .135, hz + .40 + k * .055, hz + .435 + k * .055, .004), ("ha_white", "ha_red", "ha_white", "ha_amber", "ha_white")[k])
    A(bx(xb - .010, xb + .01, yt - .105, yt - .045, hz + .38, hz + .62, .006), "ha_black")
    A(bx(xb - .012, xb + .004, yt - .17, yt - .06, half * .42, half * .82, .008), "ha_black")
    W.steering(R, wheel, tilt, .235, rim="ha_black", spokes="ha_steel", hub="ha_black", length=.50)
    for k, z in enumerate((hz - .16, hz - .02, hz + .14)):
        A(box(.03, .13, .075, .008, False), "ha_steel", (xb + .02, floor + .15, z), (0, 0, 28))
        A(rod((xb + .03, floor + .20, z), (xb + .10, floor + .38, z), .010, 5), "ha_steel")
    if back:                                                      # grab rail and coat on the rear wall
        A(rod((back + .06, hy + .62, -.22), (back + .06, hy + .62, .22), .012, 6), "ha_steel")


def _slats(R, B, ys, half, mat, h=.040, out=.030, part=None, bend=1):
    """horizontal blades that follow the front of a cab"""
    sec = W.rpoly([(-.010, -h / 2), (out, -h * .30), (out, h * .30), (-.010, h / 2)], .010, 3)
    for y in ys:
        w = half(y) if callable(half) else half
        p = B.front(np.c_[np.full(13, y), np.linspace(-w, w, 13)], bend, .0, None)
        if len(p) > 2:
            R.add(W.sweep(p, [(a, b) for a, b in sec], taper=.03), mat, part=part)


def _cab_flat(R, r=.48, ax=2.72, visor=True):
    """cab over the engine: flat raked front, wide grille, deep bumper with the lamps, two steps before the wheel. Returns its measures"""
    A = R.add
    half = 1.15
    side = W.rpoly([(2.30, .90), (3.99, .90), (4.03, 1.66), (3.72, 2.76), (3.50, 2.95), (2.42, 2.95), (2.30, 2.80)], [.04, .05, .40, .20, .16, .14, .2], 8)
    plan = W.rpoly([(2.30, -half), (3.58, -half), (3.93, -.98), (4.03, 0), (3.93, .98), (3.58, half), (2.30, half)], [.07, .34, .24, 3.0, .24, .34, .07], 9)
    door = W.rpoly([(3.72, 1.15), (3.735, 1.72), (3.50, 2.72), (2.48, 2.72), (2.48, 1.15)], [.10, .25, .10, .08, .10], 6)
    win = W.rpoly([(3.60, 1.79), (3.40, 2.59), (2.61, 2.59), (2.61, 1.79)], [.07, .08, .07, .07], 6)
    screen = W.rpoly([(1.79, -1.00), (1.79, 1.00), (2.64, .90), (2.64, -.90)], [.08, .08, .10, .10], 6)
    back = W.rpoly([(1.90, -.50), (1.90, .50), (2.50, .50), (2.50, -.50)], .08, 5)
    go = W.rpoly([(1.09, -.80), (1.09, .80), (1.54, .88), (1.54, -.88)], [.07, .07, .09, .09], 6)
    G = W.Prof(go)
    arch = lambda p: np.hypot(p[:, 0] - ax, p[:, 1] - r) - .605
    B, off = _shell(R, side, plan, door, win, screen, back, cuts=(arch, lambda p: np.where(p[:, 0] > 3.6, G(p[:, 1], p[:, 2]), 1.0)))
    _doorwork(R, B, door, 1.72, half, 1.10)
    A(slab(W.rpoly([(2.33, -1.10), (3.55, -1.10), (3.90, -.94), (3.96, 0), (3.90, .94), (3.55, 1.10), (2.33, 1.10)], .05, 3), 1.09, .035), "ha_floor")
    # grille: dark honeycomb of slats behind three broad blades
    A(W.shift(off[1], -.055), "ha_gap")
    A(tube(W.loop(B.front(W.fine(go, .08), 1, .004, None)), .017, 6, caps=False), "ha_black")
    _slats(R, W.Solid(lambda x, y, z: B.f(x + .035, y, z), B.lo, B.hi), np.linspace(1.13, 1.50, 11), lambda y: .80 + (y - 1.09) * .17, "ha_black", .012, .020)
    _slats(R, B, (1.205, 1.315, 1.425), lambda y: .79 + (y - 1.09) * .17, "PAINT", .056, .024)
    R.line([B.front(W.dense([(1.63, -1.0), (1.63, 1.0)], .08), 1, .001)], .009)
    # wipers, washer line, visor, lamps on the roof
    for a, b in ((-.80, -.12), (.02, .70)):
        e = B.front([(1.80, (a + b) / 2 - .1), (1.86, (a + b) / 2)], 1, .030, None)
        A(tube(e, .010, 5), "ha_black")
        A(tube(B.front(np.c_[np.linspace(1.835, 1.925, 7), np.linspace(a, b, 7)], 1, .014, None), .010, 5), "ha_rubber")
    if visor:
        g = []
        for u in np.linspace(-1, 1, 15):
            t = B.front([(2.72, u * .93), (2.7201, u * .93)], 1, 0)[0]
            g.append([t + [.0, .03, 0], t + [.10, .02, 0], t + [.20, -.05, 0], t + [.24, -.11, 0]])
        g = sheet(np.array(g)).outward((3.3, 2.0, 0))
        inn, rim = skin(g, .014)
        A(g, "PAINT2"), A(inn, "PAINT2"), A(rim, "PAINT2")
    for z in (-.86, -.30, 0, .30, .86):
        q = B.top([(3.42, z), (3.4201, z)], 0, None)[0]
        A(box(.12, .045, .13, .018), "ha_black", tuple(q - [0, .008, 0]))
        A(sphere(1, 12, 6).move(scale=(.045, .040, .052)), "ha_amber", tuple(q + [.012, .035, 0]))
    # bumper with lamps, air slot, plate, eyes
    p = W.crossbar(1.175, 4.115, 3.50, .70, r=.30, n=9)
    A(W.sweep(p, W.rpoly([(-.06, -.24), (.045, -.24), (.060, 0), (.045, .20), (-.06, .20)], [.03, .05, .4, .05, .03], 4)), "PAINT2")
    A(W.sweep(W.crossbar(1.182, 4.128, 3.50, .905, r=.30, n=9), W.rpoly([(-.07, -.012), (.05, -.012), (.05, .012), (-.07, .012)], .006, 2)), "ha_checker")
    A(bx(3.75, 4.02, .50, .92, -1.0, 1.0, .02), "ha_black")
    A(bx(4.10, 4.196, .555, .655, -.38, .38, .02), "ha_gap")
    for y in (.585, .625):
        A(bx(4.18, 4.206, y - .007, y + .007, -.38, .38, .003), "ha_black")
    W.plate(R, (4.212, .765, 0), 90, .46, .11)
    for s in (-1, 1):
        A(box(.05, .225, .47, .024, False), "ha_black", (4.172, .725, s * .640), (0, -s * 1.5, 0))
        for z, q in ((.745, .094), (.530, .080)):
            W.headlamp(R, (4.196, .725, s * z), q, -s * 2, 0)
        A(box(.05, .11, .19, .022, False), "ha_amber", (4.072, .725, s * 1.122), (0, -s * 45, 0))
        A(tube(W.crv([(4.16, .545, s * .48), (4.25, .545, s * .48), (4.265, .50, s * .48), (4.18, .485, s * .48)], 4), .014, 6), "ha_steel")
        W.headlamp(R, (4.195, .545, s * .68), .058, -s * 2, 0)
        # steps before the wheel, dark well behind them
        A(bx(3.30, 3.68, .40, 1.10, s * .84, s * .86, .004), "ha_black")
        for x in (3.30, 3.70):
            A(bx(x - .012, x + .012, .40, 1.12, s * .85, s * 1.14, .004), "PAINT")
        for y in (.44, .79):
            A(bx(3.31, 3.69, y - .035, y, s * .86, s * 1.145, .012), "ha_checker")
            A(bx(3.31, 3.69, y - .050, y - .004, s * 1.130, s * 1.152, .008), "ha_alu")
        _guard_arc(R, ax, r, s * .99, .165, -12, 192, .590)
        flap(R, ax - .60, .26, .62, s * .99, .32)
        # rails by the door, mirrors
        e = B.side([(3.83, 1.30), (3.80, 1.95)], s, .0, 0)
        A(tube([e[0], e[0] + [0, .02, s * .055], e[1] + [0, -.02, s * .055], e[1]], .013, 7), "ha_black")
        _mirrors(R, B.side([(3.72, 2.16), (3.7201, 2.16)], s, 0)[0], s)
        R.line([B.side([(2.40, 1.05), (2.40, 2.80)], s, .001)], .007)
        A(box(.10, .05, .035, .012, False), "ha_amber", tuple(B.side([(3.86, 1.42), (3.8601, 1.42)], s, .004)[0]), (0, -s * 40, 0))
    # air intake at the back of the cab, gutter over the doors
    A(bx(2.12, 2.27, 1.05, 2.72, .72, .98, .035), "ha_black")
    A(bx(2.08, 2.29, 2.66, 2.94, .66, 1.02, .04), "ha_black")
    for k in range(5):
        A(bx(2.074, 2.09, 2.70 + k * .042, 2.715 + k * .042, .69, .99, .003), "ha_grey")
    for s in (-1, 1):
        e = B.side(W.crv([(3.60, 2.735), (3.30, 2.775), (2.46, 2.775)], 5), s, .003)
        A(tube(e, .010, 5), "PAINT")
    hip = (2.84, 1.66, -.56)
    _cockpit(R, hip, .56, (3.30, 2.00, -.56), (3.47, 1.80, .34, .97), 1.125, 1.06, 58, tunnel=(2.36, 3.45, 1.50, .24), back=2.33)
    _under_engine(R, 3.10, .56)
    return dict(half=half, roof=2.95, driver=hip, passenger=(2.84, 1.66, .56), wheel=(3.30, 2.00, -.56), wheel_tilt=58, door=dict(part="door", hinge=tuple(np.round(R.off["door"], 3).tolist()), open=-72), door2=dict(part="door2", hinge=tuple(np.round(R.off["door2"], 3).tolist()), open=72),
                back=2.30, nose=4.19, ax=ax, step=(3.50, .44))


# ---------------------------------------------------------------- loads
def _sack():
    """one full sack, tied at one end, lying along x on y = 0"""
    def f(x, y, z):
        d = W.rbox(x, y - .02 * np.cos(x * 7), z, (0, .13, 0), (.33, .105, .20), .10)
        return W.smin(d, W.worm(x, y, z, [(.32, .14, 0, .06), (.40, .15, 0, .030), (.45, .16, 0, .055)], .03), .05) + .005 * np.sin(x * 21 + z * 9) * np.sin(z * 17)
    if "sack" not in _BUILT:
        _BUILT["sack"] = W.Solid(f, (-.42, -.06, -.28), (.56, .34, .28)).net((.075, .055, .065))
    return _BUILT["sack"]


def _crate(R, at, w, h, d, yaw=0, mat="ha_crate", part=None):
    """boarded box with a frame of battens"""
    A = lambda m, mt: R.add(m, mt, at, (0, yaw, 0), part=part)
    A(box(w - .04, h - .02, d - .04, .006), mat)
    b = "ha_crateb" if mat == "ha_crate" else "ha_crate"
    t = min(.09, h * .16)
    for s in (-1, 1):
        for y in (0, h - t):
            A(bx(-w / 2, w / 2, y, y + t, s * (d / 2 - .022), s * d / 2, .006), b)
            A(bx(s * (w / 2 - .022), s * w / 2, y, y + t, -d / 2 + .02, d / 2 - .02, .006), b)
        for x in (-w / 2 + t / 2, w / 2 - t / 2):
            A(bx(x - t / 2, x + t / 2, t, h - t, s * (d / 2 - .022), s * d / 2, .006), b)
        A(strut((-w / 2 + t, t, s * (d / 2 - .012)), (w / 2 - t, h - t, s * (d / 2 - .012)), .018, t * .8), b)
        for z in (-d / 2 + t, d / 2 - t):
            A(bx(s * (w / 2 - .022), s * w / 2, t, h - t, z - t / 2, z + t / 2, .006), b)
    for z in (-d * .30, 0, d * .30):
        A(bx(-w / 2, w / 2, h - .022, h + .004, z - t / 2, z + t / 2, .006), b)


def _cask(R, at, h=.88, r=.27, rot=(0, 0, 0), part=None):
    """standing barrel of staves with iron hoops"""
    t = np.linspace(0, 1, 8)
    k = lambda u: r * (1 + .19 * (1 - (2 * u - 1) ** 2))
    R.add(lathe(np.c_[k(t), t * h], 20, smooth=False), "wh_wood", at, rot, part=part)
    R.add(lathe([(r * .99, h), (r * .92, h), (r * .92, h - .035), (.001, h - .035)], 20), "wh_wood", at, rot, part=part)
    for u in (.035, .20, .80, .965):
        q = k(u)
        R.add(lathe([(q + .002, u * h - .022), (q + .010, u * h - .019), (q + .010, u * h + .019), (q + .002, u * h + .022)], 20), "ha_frame", at, rot, part=part)


def _drum(R, at, mat="ha_blue", h=.86, r=.29, part=None):
    """steel oil drum with rolled ribs and bungs"""
    p = [(.001, 0), (r * .96, 0), (r, .012), (r, .27), (r * 1.03, .285), (r, .30), (r, .56), (r * 1.03, .575), (r, .59), (r, h - .012), (r * .98, h), (r * .93, h - .005), (r * .92, h - .025), (.001, h - .025)]
    R.add(lathe(p, 24), mat, at, part=part)
    for a, q in ((0, .040), (PI, .024)):
        R.add(cyl(q, .02, None, 10), "ha_steel", (at[0] + math.cos(a) * r * .68, at[1] + h - .025, at[2] + math.sin(a) * r * .68), part=part)


def _mound(x0, x1, half, H, seed=3, n=(46, 22), rough=.045):
    """a tipped heap that fills a body from wall to wall: a height field with its rim at y = 0"""
    x, z = np.linspace(x0, x1, n[0]), np.linspace(-half, half, n[1])
    X, Z = np.meshgrid(x, z, indexing="ij")
    u, v = (X - (x0 + x1) / 2) / ((x1 - x0) / 2), Z / half
    r = np.random.default_rng(seed)
    h = H * np.clip(1 - np.abs(u) ** 2.4, 0, 1) ** .8 * np.clip(1 - np.abs(v) ** 2.0, 0, 1) ** .75 * (1 + .16 * np.sin(X * 2.1 + 1) + .10 * np.sin(X * 4.3 + Z * 2)) + r.uniform(-1, 1, X.shape) * rough
    return sheet(np.stack([X, h, Z], 2), flip=True).outward((0, -99, 0))


def _load(R, kind, x0, x1, half, y, wall=.5, part=None, seed=4):
    """goods on an open bed between x0 and x1; y = top of the floor, wall = height of the sides"""
    r = np.random.default_rng(seed)
    L = x1 - x0
    if kind == "crates":
        x, k = x1 - .06, 0
        while x - x0 > .8:
            w = min((1.15, 1.35, 1.0, 1.25)[k % 4], x - x0 - .05)
            c, h = x - w / 2, (.95, .80, 1.05, .70)[k % 4]
            if k % 3 == 1:
                _crate(R, (c, y, 0), w - .04, h + .25, half * 1.75, r.uniform(-1, 1), "ha_crate", part)
                for q in (c - w * .27, c + w * .27):              # webbing over the big one
                    e, t = half * .875 + .012, y + h + .262
                    R.add(tube([(q, y - .06, -half - .03), (q, t, -e), (q, t, e), (q, y - .06, half + .03)], .013, 5), "ha_red", part=part)
            else:
                d = half - .06
                for s in (-1, 1):
                    m = ("ha_crate", "ha_crateb")[(k + (s > 0)) % 2]
                    _crate(R, (c, y, s * (d / 2 + .02)), w - .05, h, d - .04, r.uniform(-2, 2), m, part)
                    if k % 2 == 0:
                        _crate(R, (c + r.uniform(-.05, .05), y + h + .006, s * (d / 2 + .04)), w * .74, .52, d * .74, r.uniform(-9, 9), "ha_crateb" if m == "ha_crate" else "ha_crate", part)
            x -= w
            k += 1
    elif kind == "sacks":
        m = _sack()
        nx, nz = int(L / .72), max(3, int(half * 2 / .43))
        P = []
        for lay in range(4):
            for a in range(nx - lay):
                for b in range(nz - (lay > 1)):
                    if lay > 1 and r.random() < .16:
                        continue
                    X = x0 + (L - (nx - lay) * .72) / 2 + (a + .5) * .72 + r.uniform(-.03, .03)
                    Z = (b - (nz - (lay > 1) - 1) / 2) * (half * 2 / nz * .985)
                    P.append(((X, y + lay * .205, Z), (r.uniform(-3, 3), r.uniform(-7, 7) + 180 * ((a + b + lay) % 2), r.uniform(-3, 3)), (1.0, r.uniform(.95, 1.08), r.uniform(.98, 1.05))))
        R.add(many(m, P[::2]), "wh_sack", part=part)
        R.add(many(m, P[1::2]), "ha_sack_b", part=part)
    elif kind == "logs":
        q = .185
        rows = int(half * 2 / (q * 2.06))
        for lay in range(4):
            for b in range(rows - lay):
                b_, e1, e2 = W.log(L * r.uniform(.93, 1.0), q * r.uniform(.86, 1.02), seed=int(r.integers(1, 99)), n=26, m=6)
                at = ((x0 + x1) / 2 + r.uniform(-.08, .08), y + q + lay * q * 1.72, (b - (rows - lay - 1) / 2) * q * 2.06)
                a = (r.uniform(0, 360), 0, 0)
                R.add(b_, "wh_bark", at, a, part=part)
                R.add(e1, "wh_ends", at, a, part=part)
                R.add(e2, "wh_ends", at, a, part=part)
        for x in (x0 + L * .25, x1 - L * .25):
            t = np.linspace(-1, 1, 17)
            R.add(W.chain([(x, y + .12 + (q * 6.9 - .02) * (1 - abs(u) ** 2.6), u * (half - .03)) for u in t], .10, .013), "ha_steel", part=part)
    elif kind == "gravel":
        m = _mound(x0 + .02, x1 - .02, half - .02, wall * .55 + .12, seed)
        at = (0, y + wall - .20, 0)
        R.add(m, "ha_gravel", at, part=part)
        st = box(1, .7, .85, .28, False)
        P = [(m.v[k] + [r.uniform(-.05, .05), .008, r.uniform(-.05, .05)], tuple(r.uniform(0, 360, 3)), r.uniform(.035, .095)) for k in r.integers(0, len(m.v), 330) if abs(m.v[k][2]) < half - .10 and x0 + .12 < m.v[k][0] < x1 - .12]
        R.add(many(st, P[::2]), "ha_stone_a", at, part=part)
        R.add(many(st, P[1::2]), "ha_stone_b", at, part=part)
    elif kind == "barrels":
        nx, nz = int(L / .70), int(half * 2 / .72)
        for a in range(nx):
            for b in range(nz):
                at = (x0 + (a + .5) * L / nx + r.uniform(-.02, .02), y, (b - (nz - 1) / 2) * (half * 2 / nz * .97) + r.uniform(-.02, .02))
                if (a * 3 + b * 5) % 4 == 3:
                    _drum(R, at, ("ha_blue", "ha_red", "ha_grey")[(a + b) % 3], part=part)
                else:
                    _cask(R, at, rot=(0, r.uniform(0, 360), 0), part=part)
        for yy in (y + .32, y + .66):
            for s in (-1, 1):
                R.add(tube([(x0 + .02, yy, s * (half - .01)), (x1 - .02, yy, s * (half - .01))], .012, 5), "ha_rope", part=part)
    else:
        raise ValueError(f"no load called {kind}; there are crates, sacks, logs, gravel, barrels")


# ---------------------------------------------------------------- bodies on the frame
def _tail(R, x, y, half, bar=True, z=.46):
    """back end of a chassis: lamp boards, plate, reflectors, crash bar"""
    for s in (-1, 1):
        R.add(bx(x - .05, x + .01, y - .085, y + .085, s * (half - .62), s * (half - .06), .018), "ha_black")
        for q, m in ((half - .14, "ha_amber"), (half - .28, "wh_tail"), (half - .42, "wh_tail"), (half - .54, "wh_ivory")):
            R.add(W.xlathe([(.058, -.006), (.060, .006), (.050, .022), (.030, .032), (.001, .036)], 16), m, (x - .046, y, s * q), (0, 180, 0))
        R.add(bx(x - .058, x - .046, y - .14, y - .095, s * (half - .32), s * (half - .20), .004), "ha_red")
    R.add(bx(x - .015, x + .01, y - .06, y + .06, -.26, .26, .004), "ha_black")
    W.plate(R, (x - .025, y, 0), -90, .48, .11)
    if bar:
        R.add(bx(x - .10, x - .02, .46, .57, -half + .08, half - .08, .016), "ha_steel")
        for k in np.arange(-4, 5):
            R.add(bx(x - .106, x - .098, .475, .555, k * .23 - .075, k * .23 + .075, .002), "ha_red" if k % 2 else "ha_white")
        for s in (-1, 1):
            R.add(strut((x - .05, .54, s * z), (x + .06, y + .02, s * z), .07, .05), "ha_frame")


def _side_guard(R, x0, x1, half, y=(.50, .74)):
    """rails between the axles that keep people from under the lorry"""
    n = max(2, int((x1 - x0) / .8) + 1)
    for s in (-1, 1):
        for q in y:
            R.add(bx(x0, x1, q - .05, q + .05, s * (half - .045), s * (half - .015), .010), "ha_alu")
        for x in np.linspace(x0 + .12, x1 - .12, n):
            R.add(bx(x - .025, x + .025, y[0] - .07, y[1] + .22, s * (half - .075), s * (half - .042), .005), "ha_frame")
            R.add(strut((x, y[1] + .18, s * (half - .06)), (x, y[1] + .18, s * .42), .04, .04), "ha_frame")


def _bed(R, x0, x1, half, y=1.20, part=None, boards=11, mat="ha_deck"):
    """load floor: long bearers, cross beams, single boards with gaps, steel edge with rope hooks; y = its top"""
    A = lambda m, mt: R.add(m, mt, part=part)
    for s in (-1, 1):
        A(bx(x0 + .05, x1 - .02, y - .28, y - .17, s * .39, s * .47, .008), "ha_frame")
    for x in np.linspace(x0 + .10, x1 - .10, max(3, int((x1 - x0) / .52))):
        A(bx(x - .04, x + .04, y - .17, y - .055, -half + .03, half - .03, .008), "ha_frame")
    w = (half * 2 - .10) / boards
    for k in range(boards):
        z = (k - (boards - 1) / 2) * w
        A(bx(x0 + .03, x1 - .02, y - .055, y - .001 - (k * 37 % 5) * .0012, z - w / 2 + .004, z + w / 2 - .004, .006), mat)
    for s in (-1, 1):
        A(bx(x0, x1, y - .16, y + .012, s * (half - .045), s * half, .010), "ha_steel")
        X = np.arange(x0 + .28, x1 - .1, .56)
        A(nuts([(x + d, y - .075, s * half) for x in X for d in (-.05, .05)], .012, (90 * s, 0, 0)), "ha_bright")
        for x in X + .28:
            if x < x1 - .1:
                A(tube([(x - .05, y - .15, s * (half - .01)), (x - .04, y - .20, s * (half + .012)), (x + .04, y - .20, s * (half + .012)), (x + .05, y - .15, s * (half - .01))], .010, 5), "ha_steel")
    A(bx(x0 - .035, x0 + .03, y - .17, y + .012, -half, half, .010), "ha_steel")
    A(bx(x1 - .03, x1 + .02, y - .17, y + .012, -half, half, .010), "ha_steel")


def _headboard(R, x, half, y, h, part=None, mat="ha_deck"):
    """boarded wall with a steel frame at the front of an open bed"""
    A = lambda m, mt: R.add(m, mt, part=part)
    for z in (-half + .05, -half * .45, half * .45, half - .05):
        A(bx(x - .035, x + .035, y - .10, y + h, z - .035, z + .035, .008), "ha_steel")
    n = max(2, int(h / .22))
    for k in range(n):
        A(bx(x - .060, x - .034, y + .02 + k * (h - .06) / n, y + .02 + (k + 1) * (h - .06) / n - .014, -half + .02, half - .02, .006), mat)
    A(bx(x - .05, x + .05, y + h - .035, y + h + .03, -half + .01, half - .01, .012), "ha_steel")


def _panels(R, x0, x1, half, y, h=.46, part=None, tailgate=True, mat="BODY"):
    """pressed drop sides with ribs, latches and hinges; tailgate=True: the rear flap is a part of its own ("gate", hinged at its lower edge)"""
    def leaf(a, b, P, prt):
        """one flap: a..b along the bed, P maps (along, up, out) to the vehicle's metres"""
        q = W.rpoly([(a + .008, .012), (b - .008, .012), (b - .008, h), (a + .008, h)], .02, 3)
        R.add(P(extrude(q, .028)), mat, part=prt)
        for v in (.10, h * .52, h - .06):
            R.add(P(bx(a + .05, b - .05, v - .022, v + .022, .010, .034, .010)), mat, part=prt)
        for u in np.linspace(a + .25, b - .25, max(2, int((b - a) / .9))):
            R.add(P(bx(u - .035, u + .035, -.05, .12, .012, .044, .008)), "ha_steel", part=prt)
            R.add(P(xc(.017, .10, 8).move((u, -.004, .022))), "ha_steel", part=prt)
        for u in (a + .045, b - .045):
            R.add(P(bx(u - .025, u + .025, h - .17, h - .03, .012, .050, .008)), "ha_black", part=prt)
            R.add(P(tube([(u, h - .15, .045), (u, h - .10, .070), (u, h - .03, .060)], .009, 5)), "ha_steel", part=prt)
    n = max(1, int(round((x1 - x0) / 2.3)))
    X = np.linspace(x0 + .03, x1 - .03, n + 1)
    for s in (-1, 1):
        for a, b in zip(X[:-1], X[1:]):
            leaf(a + .03, b - .03, lambda m, s=s: (m if s > 0 else m.move(scale=(1, 1, -1))).move((0, y, s * (half - .012))), part)
        for a in X:                                               # posts between the flaps
            R.add(bx(a - .032, a + .032, y - .05, y + h + .015, s * (half - .05), s * (half + .022), .008), "ha_steel", part=part)
    if tailgate:
        R.own("gate", (x0, y + .01, 0), part)
        leaf(-half + .05, half - .05, lambda m: m.move(rot=(0, -90, 0)).move((x0 + .012, y, 0)), "gate")


def _stakes(R, x0, x1, half, y, h=1.15, part=None):
    """stake sides: posts in pockets with five boards, chained at the back"""
    A = lambda m, mt: R.add(m, mt, part=part)
    X = np.linspace(x0 + .10, x1 - .10, max(4, int((x1 - x0) / .85) + 1))
    V = [v * h / 1.05 for v in (.12, .33, .54, .75, .96)]
    for s in (-1, 1):
        for x in X:
            A(bx(x - .035, x + .035, y - .18, y + h, s * (half - .012), s * (half + .038), .008), "ha_crateb")
            A(bx(x - .055, x + .055, y - .14, y + .01, s * (half - .02), s * (half + .052), .006), "ha_steel")
        for v in V:
            A(bx(x0 + .03, x1 - .03, y + v - .055, y + v + .055, s * (half - .036), s * (half - .012), .006), "ha_deck")
        A(nuts([(x, y + v, s * (half + .038)) for x in X for v in V], .012, (90 * s, 0, 0)), "ha_steel")
    for z in np.linspace(-half + .08, half - .08, 4):
        A(bx(x0 - .038, x0 + .012, y - .10, y + h, z - .035, z + .035, .008), "ha_crateb")
    for v in V:
        A(bx(x0 + .012, x0 + .036, y + v - .055, y + v + .055, -half + .03, half - .03, .006), "ha_deck")
    for s in (-1, 1):
        A(W.chain([(x0 - .02, y + h * .82, s * (half - .02)), (x0 - .07, y + h * .72, s * (half - .20)), (x0 - .045, y + h * .84, s * (half - .38))], .06, .008), "ha_steel")


def _tilt(R, x0, x1, half, y, wall=.46, h=2.1, part=None, mat="ha_canvas"):
    """canvas cover over steel hoops: the cloth sags between the hoops, is laced to the sides, and its rear flap is rolled up and tied"""
    n = max(4, int(round((x1 - x0) / 1.0)) + 1)
    X = np.linspace(x0 + .06, x1 - .06, n)
    q = [(half + .036, wall * .55), (half + .040, wall), (half + .015, wall + (h - wall) * .50), (half - .04, h - .34), (half - .14, h - .16), (half - .34, h - .05), (half * .36, h + .015), (0, h + .035)]
    prof = W.crv(q, 4)
    prof = np.vstack([prof, prof[-2::-1] * [-1, 1]])
    m_ = len(prof)
    XX = np.r_[np.concatenate([np.linspace(a, b, 7)[:-1] for a, b in zip(X[:-1], X[1:])]), X[-1]]
    c = np.array([0, h * .55])
    arcs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    d = (prof - c) / np.linalg.norm(prof - c, axis=1, keepdims=True)
    up, low = np.clip((prof[:, 1] - h * .75) / (h * .25), 0, 1), np.clip((wall * 1.2 - prof[:, 1]) / (wall * .6), 0, 1)
    G, U = [], []
    for x in XX:
        s = float(_ss(np.abs(x - X).min() / ((X[1] - X[0]) / 2)))
        p = prof - d * (s * (.012 + .040 * up + .016 * np.sin(np.arange(m_) * .9 + x * 5) ** 2) * (1 - .8 * low))[:, None]
        p = p + np.c_[np.sign(prof[:, 0]) * low * .010 * np.sin(x * 17), low * .035 * s]
        G.append(np.c_[np.full(m_, x), p[:, 1] + y, p[:, 0]])
        U.append(np.c_[np.full(m_, x), arcs])
    G = np.array(G)
    m = sheet(G).outward(((x0 + x1) / 2, y + 1, 0))
    m.uv = np.vstack(U)
    R.add(m, mat, part=part)
    R.add(W.inside(m, .012), mat, part=part)
    for e in (G[0], G[-1], G[:, 0], G[:, -1]):
        R.add(tube(e, .015, 6), mat, part=part)
    front = np.vstack([[x1 - .06, y + h * .5, 0], G[-1]])         # the closed front end
    R.add(twin(Mesh(front, [[0, 1 + k, 2 + k] for k in range(m_ - 1)] + [[0, m_, 1]])), mat, part=part)
    for x in X:                                                   # hoops
        R.add(tube(np.c_[np.full(m_, x), prof[:, 1] * .985 + y - .012, prof[:, 0] * .965], .018, 6), "ha_steel", part=part)
    hf = prof[:m_ // 2 + 1][::-1]
    for z in (-half * .55, 0, half * .55):
        yy = y + np.interp(abs(z), hf[:, 0], hf[:, 1]) - .055
        R.add(rod((X[0], yy, z), (X[-1], yy, z), .013, 6), "ha_deck", part=part)
    zt = half - .30                                               # rolled-up rear flap with two straps, side curtains tied back
    z = np.linspace(-zt, zt, 13)
    R.add(tube(np.c_[np.full(13, x0 - .02), y + h - .105 - .03 * np.cos(z / zt * 1.4), z], .085 + .010 * np.sin(z * 11), 9), mat, part=part)
    for s in (-1, 1):
        a = np.linspace(0, 2 * PI, 13)
        R.add(tube(np.c_[x0 - .02 + np.cos(a) * .105, y + h - .125 + np.sin(a) * .105, np.full(13, s * zt * .55)], .010, 5, caps=False), "ha_seatb", part=part)
        R.add(tube(W.crv([(x0 - .02, y + h - .22, s * zt * .55), (x0 - .03, y + h - .42, s * zt * .56), (x0 - .01, y + h - .60, s * zt * .54)], 4), .008, 5), "ha_seatb", part=part)
        c1 = W.crv([(x0 + .02, y + h - .30, s * (half - .10)), (x0 - .01, y + h * .62, s * (half - .08)), (x0 + .01, y + wall + .15, s * (half - .04))], 5)
        R.add(tube(c1, .055 + .018 * np.abs(np.sin(np.linspace(0, 3, len(c1)))), 8), mat, part=part)
        R.add(tube([(x0 - .0 + math.cos(t) * .078, y + h * .62, s * (half - .08) + math.sin(t) * .078) for t in np.linspace(0, 2 * PI, 11)], .009, 5, caps=False), "ha_rope", part=part)
        xs = np.arange(x0 + .22, x1 - .1, .37)                    # lacing along the sides
        z_ = s * (half + .058)
        R.add(tube([q for x in xs for q in ((x, y + wall * .60, z_), (x + .185, y + .05, z_))], .008, 5), "ha_rope", part=part)
        R.add(many(W.torus(.022, .006, 10, 5), [((x, y + wall * .62, z_ - s * .006), (0, 0, 0), 1.0) for x in xs]), "wh_brass", part=part)


def _rear_doors(R, x, half, y0, y1, mat="BODY", names=("rear_l", "rear_r"), bars=1, inner="ha_ply"):
    """two tall doors with lock bars, hinges and rubber seals; each a part hinged at its outer edge"""
    out = {}
    for s, n in ((-1, names[0]), (1, names[1])):
        R.own(n, (x - .030, y0, s * (half + .020)))
        A = lambda m, mt, at=(0, 0, 0): R.add(m, mt, at, part=n)
        z0, z1 = s * .012, s * (half - .012)
        A(bx(x - .040, x + .004, y0 + .02, y1 - .02, z0, z1, .010), mat)
        A(bx(x + .004, x + .012, y0 + .07, y1 - .07, z0 + s * .05, z1 - s * .05, .003), inner)
        for z in (z0 + s * .016, z1 - s * .016):
            A(bx(x - .046, x - .030, y0 + .02, y1 - .02, z - .012, z + .012, .004), "ha_rubber")
        for y in (y0 + .035, y1 - .035):
            A(bx(x - .046, x - .030, y - .012, y + .012, z0, z1, .004), "ha_rubber")
        for y in np.linspace(y0 + .22, y1 - .22, 4):
            A(bx(x - .056, x - .038, y - .035, y + .035, s * (half - .30), s * (half + .012), .006), "ha_alu")
            A(cyl(.018, .11, None, 10), "ha_steel", (x - .036, y - .055, s * (half + .016)))
            A(nuts([(x - .057, y, s * (half - q)) for q in (.12, .18, .25)], .010, (0, 0, 90)), "ha_bright")
        for k in range(bars):
            z = s * (.17 + k * .42)
            A(rod((x - .072, y0 - .06, z), (x - .072, y1 + .05, z), .017, 9), "ha_bright")
            for y in np.linspace(y0 + .12, y1 - .12, 5):
                A(bx(x - .092, x - .038, y - .028, y + .028, z - .034, z + .034, .008), "ha_alu")
            for y in (y0 - .03, y1 + .02):
                A(bx(x - .095, x - .045, y - .028, y + .028, z - .03, z + .03, .008), "ha_steel")
            yh = y0 + .62 + .16 * k
            A(strut((x - .088, yh, z), (x - .088, yh - .02, z + s * .34), .022, .034), "ha_steel")
            A(bx(x - .094, x - .040, yh - .06, yh + .03, z + s * .30, z + s * .38, .008), "ha_steel")
        out[n] = dict(part=n, hinge=tuple(np.round(R.off[n], 3).tolist()), open=95 * s, folded=265 * s)
    return out


def _sidetext(R, c, y, z, h, s, mat="TEXT", part=None):
    """lettering (4 times as wide as high) on a flat side; c = its middle along x, y = its lower edge"""
    w = h * 2
    V = [[c - s * w, y, z], [c + s * w, y, z], [c + s * w, y + h, z], [c - s * w, y + h, z]]
    R.add(Mesh(V, [[0, 1, 2], [0, 2, 3]], np.tile([0, 0, s * 1.0], (4, 1)), [[0, 0], [1, 0], [1, 1], [0, 1]]), mat, part=part, shadow=False)


def _van(R, x0, x1, half, y0, h, mat="BODY", stripe="PAINT", text=None, bars=1, rib=.62):
    """closed box body: panels with posts and rivets, aluminium edges and corners, coloured band, marker lamps, plywood inside, rear doors as parts. y0 = underside of the floor"""
    A = R.add
    y1, fy = y0 + h, y0 + .10
    A(bx(x0, x1, y0, fy, -half + .01, half - .01, .008), "ha_frame")
    A(bx(x0 + .04, x1 - .05, fy, fy + .012, -half + .05, half - .05, .003), "ha_deck")
    for s in (-1, 1):
        A(bx(x0 + .02, x1, y0 + .03, y1 - .02, s * (half - .040), s * half, .008), mat)
        A(bx(x0 + .05, x1 - .05, fy, y1 - .05, s * (half - .052), s * (half - .042), .002), "ha_ply")
        A(bx(x0 + .05, x1 - .05, fy + .30, fy + .42, s * (half - .070), s * (half - .050), .008), "ha_deck")
        X = np.linspace(x0 + .02, x1 - .02, max(3, int(round((x1 - x0) / rib))) + 1)[1:-1]
        for x in X:                                               # flat posts over the panel joints
            A(bx(x - .030, x + .030, y0 + .12, y1 - .12, s * (half - .004), s * (half + .007), .004), mat)
        A(studs([(x + d, y, s * (half + .007)) for x in X for d in (-.018, .018) for y in np.arange(y0 + .18, y1 - .14, .16)], .0065), mat)
        A(bx(x0, x1, y0, y0 + .14, s * (half - .02), s * (half + .022), .012), "ha_alu")
        A(bx(x0, x1, y1 - .13, y1, s * (half - .06), s * (half + .022), .030), "ha_alu")
        for x in (x0 + .03, x1 - .03):
            A(bx(x - .035, x + .035, y0, y1, s * (half - .04), s * (half + .020), .026), "ha_alu")
        if stripe:
            for a, b in ((.24, .46), (.50, .54)):
                A(bx(x0 + .10, x1 - .10, y0 + a, y0 + b, s * (half + .004), s * (half + .0095), .001), stripe)
        for x in np.arange(x0 + .25, x1 - .1, 1.45):              # marker lamps along the lower edge
            A(bx(x - .055, x + .055, y0 + .045, y0 + .095, s * (half + .018), s * (half + .036), .008), "ha_amber")
        if text:
            hh = min(.66, (x1 - x0) * .80 / 4)
            _sidetext(R, (x0 + x1) / 2, y0 + .54 + (h - .68 - hh) / 2, s * (half + .014), hh, s)
    A(bx(x0, x1, y1 - .045, y1 - .005, -half + .03, half - .03, .010), mat)
    A(bx(x0 + .05, x1 - .05, y1 - .058, y1 - .046, -half + .05, half - .05, .002), "ha_white")
    for x in np.linspace(x0 + .4, x1 - .4, max(3, int((x1 - x0) / .9))):
        A(bx(x - .025, x + .025, y1 - .010, y1 + .008, -half + .06, half - .06, .006), mat)
        A(bx(x - .02, x + .02, y1 - .085, y1 - .056, -half + .06, half - .06, .006), "ha_alu")
    A(bx(x1 - .045, x1, y0 + .03, y1 - .02, -half + .02, half - .02, .008), mat)
    A(bx(x1 - .055, x1 - .046, fy, y1 - .05, -half + .05, half - .05, .002), "ha_ply")
    A(bx(x1 - .10, x1 + .012, y1 - .13, y1 + .002, -half - .01, half + .01, .030), "ha_alu")
    for z in (-half + .12, half - .12):
        A(bx(x1 + .010, x1 + .032, y1 - .09, y1 - .04, z - .05, z + .05, .008), "ha_amber")
    A(bx(x0 - .02, x0 + .05, y0, y0 + .12, -half, half, .012), "ha_steel")      # rear frame
    A(bx(x0 - .02, x0 + .06, y1 - .12, y1, -half, half, .018), "ha_alu")
    for z in (-half + .14, -.12, .12, half - .14):
        A(bx(x0 - .032, x0 - .018, y1 - .085, y1 - .040, z - .045, z + .045, .006), "ha_red")
    return _rear_doors(R, x0, half - .03, y0 + .12, y1 - .12, mat, bars=bars)


def _vessel(R, x0, x1, half, yc, ry, y_frame, mat="BODY", stripe="PAINT", text=None, hatches=3, low=.86):
    """round tank on saddles: domed ends, bands, walkway with rail, manholes, ladder at the back"""
    A = R.add
    p = 2.35
    a = np.linspace(0, 2 * PI, 45)[:-1]
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / p)
    ring = lambda x, k: np.stack([np.full(44, x), yc + ry * k * f(np.sin(a)), half * k * f(np.cos(a))], 1)
    prof = [(x0, .02), (x0 + .004, .30), (x0 + .022, .58), (x0 + .06, .80), (x0 + .115, .93), (x0 + .19, .99), (x0 + .28, 1.0)]
    prof += [(x, 1.0) for x in np.linspace(x0 + .28, x1 - .28, 9)[1:-1]] + [(x0 + x1 - x, k) for x, k in prof[::-1]]
    A(loft([ring(x, k) for x, k in prof], caps=False).outward(((x0 + x1) / 2, yc, 0)), mat)
    for x in np.linspace(x0 + .30, x1 - .30, max(3, int(round((x1 - x0) / 1.15))) + 1):
        A(loft([ring(x + u, k) for u, k in ((-.032, 1.001), (-.026, 1.010), (.026, 1.010), (.032, 1.001))], caps=False).outward((x, yc, 0)), "ha_alu")
    zz = lambda k: half * (1 - np.abs(k) ** p) ** (1 / p) * 1.004
    c = (x0 + x1) / 2
    for s in (-1, 1):
        if stripe:                                                # a painted band laid on the skin
            g = np.array([[(x, yc + ry * k, s * zz(k)) for k in np.array([.24, .31, .38, .44])] for x in np.linspace(x0 + .34, x1 - .34, 7)])
            A(sheet(g).outward((c, yc, 0)), stripe)
        if text:
            hh = min(.52, (x1 - x0) * .72 / 4)
            v = np.linspace(0, 1, 5)
            g = np.array([[(c + s * u * hh * 2, yc + ry * .10 - hh * (1 - q), s * (zz(.10 - hh / ry * (1 - q)) + .006)) for u in (-1, 0, 1)] for q in v])
            m = sheet(g).outward((c, yc, 0))
            m.uv = np.array([[u, q] for q in v for u in (0, .5, 1)])
            A(m, "TEXT", shadow=False)
    for x in np.linspace(x0 + .55, x1 - .55, max(3, int(round((x1 - x0) / 1.15)))):      # saddles
        t = np.radians(np.linspace(218, 322, 11))
        q = [(math.cos(v) * half * .99, math.sin(v) * ry + yc) for v in t]
        A(extrude(q + [(.52, y_frame + .02), (-.52, y_frame + .02)], .09).move(rot=(0, 90, 0)), "ha_frame", (x, 0, 0))
    for s in (-1, 1):
        A(bx(x0 + .30, x1 - .30, y_frame, y_frame + .10, s * .39, s * .47, .008), "ha_frame")
    yt = yc + ry
    A(bx(x0 + .45, x1 - .45, yt + .015, yt + .040, -.36, .36, .004), "ha_checker")
    for z in (-.36, .36):
        A(bx(x0 + .45, x1 - .45, yt - .02, yt + .065, z - .012, z + .012, .005), "ha_alu")
    X = np.linspace(x0 + .55, x1 - .55, max(3, int((x1 - x0) / 1.1)))
    A(rod((X[0], yt + .44, .42), (X[-1], yt + .44, .42), .016, 8), "ha_alu")
    A(rod((X[0], yt + .25, .42), (X[-1], yt + .25, .42), .012, 7), "ha_alu")
    for x in X:
        A(rod((x, yt - .02, .40), (x, yt + .44, .42), .014, 7), "ha_alu")
    for x in np.linspace(x0 + (x1 - x0) * .20, x1 - (x1 - x0) * .20, hatches):
        A(lathe([(.27, 0), (.27, .10), (.30, .10), (.30, .125), (.285, .135), (.20, .170), (.09, .185), (.001, .188)], 26), "ha_alu", (x, yt + .03, 0))
        for k in range(6):
            t = k * PI / 3 + .4
            A(box(.045, .055, .035, .008), "ha_steel", (x + math.cos(t) * .295, yt + .115, math.sin(t) * .295), (0, -math.degrees(t), 0))
        A(tube(W.crv([(x - .10, yt + .19, 0), (x - .07, yt + .25, 0), (x + .07, yt + .25, 0), (x + .10, yt + .19, 0)], 4), .012, 6), "ha_steel")
        A(cyl(.035, .16, None, 10), "ha_steel", (x + .40, yt + .04, .14))
        A(cyl(.052, .03, None, 10), "ha_red", (x + .40, yt + .19, .14))
    xl = x0 - .12
    for z in (-.62, -.22):
        A(tube(W.crv([(xl, low + .05, z), (xl, yc, z), (xl, yt + .05, z), (xl + .04, yt + .34, z), (xl + .24, yt + .42, z), (xl + .52, yt + .36, z), (x0 + .56, yt + .04, z)], 5), .018, 8), "ha_alu")
        for y in (yc - ry * .55, yc + ry * .55):
            A(rod((xl, y, z), (x0 + .20, y, z), .013, 6), "ha_steel")
    for y in np.arange(low + .15, yt + .10, .27):
        A(rod((xl, y, -.62), (xl, y, -.22), .014, 7), "ha_alu")


def _valves(R, x0, x1, y, half, s=1, n=3):
    """outlets low on one side of a tanker: pipes from the tank, valves with hand wheels, capped couplings"""
    A = R.add
    t = (0, 0 if s > 0 else 180, 0)
    for k, x in enumerate(np.linspace(x0 + .18, x1 - .18, n)):
        A(tube(W.crv([(x, y + .62, s * .40), (x, y + .30, s * .46), (x, y + .02, s * .66), (x, y, s * (half - .16))], 5), .055, 12), "ha_steel")
        A(W.zlathe([(.056, 0), (.085, .004), (.085, .030), (.056, .034)], 16), "ha_bright", (x, y, s * (half - .34)), t)
        A(sphere(.080, 14, 8), "ha_steel", (x, y, s * (half - .24)))
        A(W.zlathe([(.070, 0), (.072, .07), (.080, .075), (.080, .115), (.060, .125), (.001, .127)], 18), ("ha_red", "ha_blue", "ha_yellow")[k % 3], (x, y, s * (half - .17)), t)
        A(W.torus(.065, .010, 18, 6).move(rot=(90, 0, 0)), "ha_red", (x, y + .15, s * (half - .24)))
        A(rod((x, y + .05, s * (half - .24)), (x, y + .155, s * (half - .24)), .011, 6), "ha_bright")
        A(rod((x - .06, y + .15, s * (half - .24)), (x + .06, y + .15, s * (half - .24)), .008, 5), "ha_red")
    A(bx(x0, x1, y - .14, y - .10, s * .50, s * (half - .02), .006), "ha_checker")
    for x in (x0 + .03, x1 - .03):
        A(bx(x - .015, x + .015, y - .13, y + .36, s * .50, s * (half - .06), .004), "ha_frame")


def _tub(R, x0, x1, half, y, h, part, mat="BODY"):
    """tipping body of steel plate: sloped front with a shelf towards the cab, ribbed walls, long beams under the floor; the tailgate is a part hung from its top edge"""
    A = lambda m, mt: R.add(m, mt, part=part)
    t, top = .035, y + h
    A(bx(x0, x1 - .10, y - t, y, -half + .06, half - .06, .006), "ha_steel")
    for s in (-1, 1):
        A(extrude([(x0, y - .03), (x1 - .16, y - .03), (x1, top), (x0, top)], t).move((0, 0, s * (half - .10))), mat)
        A(tube([(x0, top, s * (half - .085)), (x1 + .02, top, s * (half - .085))], .040, 10), mat)
        A(bx(x0, x1 - .12, y - .10, y + .02, s * (half - .16), s * (half - .055), .02), mat)
        for x in np.linspace(x0 + .32, x1 - .42, max(4, int((x1 - x0) / .62))):          # pressed ribs
            A(loft([np.array([(x - .06, v, s * (half - .085)), (x - .035, v, s * (half - .012 - .02 * k)), (x + .035, v, s * (half - .012 - .02 * k)), (x + .06, v, s * (half - .085))]) for v, k in ((y - .07, 1), (y + .06, 0), (top - .07, 0), (top - .02, 1.6))]).outward((x, y + h / 2, 0)), mat)
        A(bx(x0 + .05, x1 - .10, y + h * .50 - .035, y + h * .50 + .035, s * (half - .082), s * (half - .050), .012), mat)
    A(extrude([(x1 - .16, y - .03), (x1 - .16 + t, y - .03), (x1 + t, top), (x1, top)], 2 * half - .20), mat)
    for z in (-half * .62, 0, half * .62):
        A(strut((x1 - .13, y + .02, z), (x1 + .045, top - .02, z), .09, .05), mat)
    A(bx(x1 - .01, x1 + .42, top - .02, top + .02, -half + .06, half - .06, .008), mat)      # shelf over the cab
    A(bx(x1 + .38, x1 + .43, top - .02, top + .10, -half + .06, half - .06, .008), mat)
    for z in (-half + .20, 0, half - .20):
        A(extrude([(x1 + .02, top - .22), (x1 + .34, top - .02), (x1 + .02, top - .02)], .03).move((0, 0, z)), mat)
    for s in (-1, 1):
        A(bx(x0 + .05, x1 - .25, y - .20, y - .035, s * .38, s * .48, .010), "ha_frame")
    for x in np.linspace(x0 + .15, x1 - .4, max(5, int((x1 - x0) / .5))):
        A(bx(x - .035, x + .035, y - .11, y - .03, -half + .10, half - .10, .008), "ha_frame")
    R.own("gate", (x0 - .03, top + .02, 0), part)                 # tailgate, hung at the top
    G = lambda m, mt: R.add(m, mt, part="gate")
    G(bx(x0 - .055, x0 - .015, y - .06, top - .03, -half + .05, half - .05, .008), mat)
    for z in np.linspace(-half + .16, half - .16, 6):
        G(bx(x0 - .095, x0 - .050, y - .03, top - .06, z - .035, z + .035, .010), mat)
    for v in (y + .02, top - .09):
        G(bx(x0 - .090, x0 - .050, v - .035, v + .035, -half + .06, half - .06, .010), mat)
    for s in (-1, 1):
        G(bx(x0 - .06, x0 - .005, top - .10, top + .055, s * (half - .045), s * (half - .005), .010), "ha_steel")
        R.add(zc(.030, .12, 12), "ha_steel", (x0 - .03, top + .02, s * (half - .03)), part=part)
        A(bx(x0 - .06, x0 + .10, top - .05, top + .05, s * (half - .115), s * (half - .055), .010), "ha_steel")
        A(tube([(x0 - .02, y - .02, s * (half - .02)), (x0 - .10, y - .06, s * (half - .02)), (x0 - .10, y - .015, s * (half - .02))], .018, 7), "ha_steel")


def _cab_nose(R, xb=.98, xf=2.46, nose=3.94, floor=1.0, roof=2.86, half=1.04, ax=2.98, r=.48, hw=(.80, .56), hy=(1.86, 1.70), wing="PAINT2", sleeper=0, steps=2, chrome=False, visor=True):
    """cab behind a long bonnet: rounded roof, two-piece windscreen, separate wings with lamps, upright grille, louvred bonnet sides. xb / xf = back and front of the cab, sleeper = depth of a bunk box behind it.
    Returns its measures"""
    A = R.add
    be, wm = floor + .72, "wh_chrome" if chrome else "ha_alu"
    side = W.rpoly([(xb, floor - .10), (xf + .02, floor - .10), (xf + .05, be - .04), (xf - .28, roof - .20), (xf - .48, roof), (xb + .12, roof), (xb, roof - .14)], [.05, .05, .12, .22, .18, .16, .2], 8)
    plan = W.rpoly([(xb, -half), (xf - .20, -half), (xf + .03, -half + .20), (xf + .06, 0), (xf + .03, half - .20), (xf - .20, half), (xb, half)], [.06, .20, .16, 3, .16, .20, .06], 8)
    door = W.rpoly([(xf - .17, floor + .06), (xf - .15, be), (xf - .41, roof - .23), (xb + .16, roof - .23), (xb + .16, floor + .06)], [.10, .2, .12, .10, .10], 6)
    win = W.rpoly([(xf - .28, be + .07), (xf - .49, roof - .36), (xb + .28, roof - .36), (xb + .28, be + .07)], [.06, .08, .07, .07], 6)
    screen = W.rpoly([(be + .11, -half + .16), (be + .11, half - .16), (roof - .25, half - .24), (roof - .25, -half + .24)], [.07, .07, .10, .10], 6)
    back = None if sleeper else W.rpoly([(be + .16, -.46), (be + .16, .46), (roof - .36, .46), (roof - .36, -.46)], .09, 5)
    B, _ = _shell(R, side, plan, door, win, screen, back, belt=be, lean=.10, r=.10, floor=floor, bar=True, crown=.035)
    _doorwork(R, B, door, be, half, floor)
    A(slab(W.rpoly([(xb + .02, -half + .05), (xf - .2, -half + .05), (xf, -half + .22), (xf, half - .22), (xf - .2, half - .05), (xb + .02, half - .05)], .05, 3), floor - .01, .035), "ha_floor")
    # bonnet: one long rounded solid; the grille is cut into its front
    P1 = W.Prof(W.rpoly([(xf - .16, floor - .06), (nose - .05, floor - .12), (nose, floor + .28), (nose - .06, hy[1] - .10), (nose - .30, hy[1]), (xf - .16, hy[0])], [.04, .08, .3, .12, .3, .05], 8))
    P2 = W.Prof(W.rpoly([(xf - .16, -hw[0]), (nose - .24, -hw[1] - .02), (nose, -hw[1] + .12), (nose + .02, 0), (nose, hw[1] - .12), (nose - .24, hw[1] + .02), (xf - .16, hw[0])], [.04, .3, .14, 1.5, .14, .3, .04], 8))

    def fh(x, y, z):
        return W.smin(W.rmax(P1(x, y + .22 * z * z), P2(x, np.abs(z)), .10), W.worm(x, y, z, [(xf - .1, hy[0] - .012, 0, .075), (nose - .30, hy[1] - .025, 0, .060)], .05), .10)
    H = W.Solid(fh, (xf - .30, floor - .3, -hw[0] - .15), (nose + .15, hy[0] + .18, hw[0] + .15))
    gy0, gy1, gz = floor + .02, hy[1] - .17, hw[1] - .13
    go = W.rpoly([(gy0, -gz + .06), (gy0, gz - .06), ((gy0 + gy1) / 2, gz), (gy1, gz - .05), (gy1, -gz + .05), ((gy0 + gy1) / 2, -gz)], [.07, .07, .4, .10, .10, .4], 6)
    G = W.Prof(go)
    m = W.clip(H.net(.058), lambda p: p[:, 1] - floor + .10, H)[0]
    m, off = W.clip(m, lambda p: np.where(p[:, 0] > nose - .35, G(p[:, 1], p[:, 2]), 1.0), H)
    m = W.clip(m, lambda p: p[:, 0] - xf + .10, H)[0]
    A(m, "PAINT")
    A(skin(m, .03)[1], "PAINT")
    A(W.shift(off, -.05), "ha_gap")
    A(tube(W.loop(H.front(W.fine(go, .07), 1, .004, None)), .024, 7, caps=False), wm)
    n = 11 if chrome else 9
    for z in np.linspace(-gz + .07, gz - .07, n):
        y = np.linspace(gy0, gy1, 15)
        y = y[G(y, np.full(15, z)) < -.004]
        A(tube(H.front(np.c_[y, np.full(len(y), z)], 1, .004, None), .0135, 5, caps=False), wm)
    A(tube(H.front([((gy0 + gy1) / 2, -gz + .01), ((gy0 + gy1) / 2, gz - .01)], 1, .012), .016, 6), wm)
    A(tube(H.top([(xf + .10, 0), (nose - .22, 0)], .003), .010, 6), wm)
    for s in (-1, 1):
        R.line([H.side([(xf + .02, floor + .34), (nose - .30, floor + .30)], s, .002)], .011)
        for k in range(8):                                        # louvres: small raised hoods, open to the back
            x = xf + .22 + k * .085
            e = H.side([(x, floor + .46), (x + .012, hy[0] - .28)], s, .0, .10)
            if len(e) > 1:
                A(tube(e + [0, 0, s * .004], .013, 5), "PAINT")
                R.line([e + [-.018, 0, s * .002]], .009)
        q = H.side([(nose - .46, floor + .40), (nose - .4601, floor + .40)], s, 0)[0]
        A(bx(-.05, .05, -.022, .022, -.012, .014, .006), "wh_chrome", tuple(q))
    # wings: broad pressed arches over the front wheels
    y1 = r + .84
    P3 = W.Prof(W.rpoly([(ax - 1.10, .60), (ax - 1.02, .86), (ax - .74, y1 - .14), (ax - .30, y1), (ax + .40, y1), (ax + .84, y1 - .24), (ax + .99, y1 - .52), (ax + .99, .60)], [.05, .15, .35, .4, .5, .35, .25, .06], 9))
    zc_, zh = half - .17, .30

    def fw(x, y, z):
        return W.rmax(P3(x, y + .55 * np.maximum(np.abs(z) - zc_, 0) ** 2 * 2), np.abs(np.abs(z) - zc_) - zh, .10)
    Q = W.Solid(fw, (ax - 1.25, .48, -zc_ - zh - .1), (ax + 1.12, y1 + .1, zc_ + zh + .1))
    m = W.clip(Q.net((.058, .055, .055)), lambda p: np.hypot(p[:, 0] - ax, p[:, 1] - r) - .595, Q)[0]
    m = W.clip(m, lambda p: p[:, 1] - .64, Q)[0]
    m = W.clip(m, lambda p: np.where((p[:, 0] < ax - .3) & (np.abs(p[:, 2]) < half + .0) & (p[:, 1] > floor - .02), xf * 0 + p[:, 0] - (xf - .16), 1.0), None)[0]
    inn, rim = skin(m, .02)
    A(m, wing), A(rim, wing), A(inn, "ha_black")
    for s in (-1, 1):
        a = np.radians(np.linspace(-6, 186, 25))
        e = Q.side(np.c_[ax + np.cos(a) * .597, r + np.sin(a) * .597], s, .003, None)
        A(tube(e[e[:, 1] > .65], .016, 6), wing)
        _guard_arc(R, ax, r, s * (half - .02), .16, 0, 180, .575)
        zl = zc_ + .02
        W.headlamp(R, (ax + 1.010, y1 - .37, s * zl), .118, -s * 5, 0, shell=wing)
        A(box(.16, .10, .16, .05, False), wing, (ax + .93, y1 - .44, s * zl))
        q = Q.top([(ax + .52, s * zl), (ax + .5201, s * zl)], 0, None)[0]
        A(W.xlathe([(.001, -.11), (.022, -.09), (.045, -.02), (.047, .02), (.040, .03)], 14), wm, tuple(q + [0, .045, 0]))
        A(sphere(.040, 12, 7), "ha_amber", tuple(q + [.022, .045, 0]))
        A(box(.05, .05, .03, .01, False), wing, tuple(q + [-.01, .01, 0]))
        flap(R, ax - .60, .24, .66, s * (half - .02), .34)
        e = B.side([(xf - .06, be + .02), (xf - .0601, be + .02)], s, 0)
        _mirrors(R, B.side([(xf - .20, be + .40), (xf - .2001, be + .40)], s, 0)[0] + [.04, 0, 0], s, .92, "wh_chrome" if chrome else "ha_black")
        # steps below the door
        x0, x1 = xb + .10, xf - .42
        gap = .34 if steps < 3 else .295
        for k in range(steps):
            y = floor - .22 - k * gap
            A(bx(x0, x1, y - .035, y, s * (half - .30), s * (half + .07 + .02 * k), .012), "ha_checker")
            A(bx(x0, x1, y - .060, y - .006, s * (half + .055 + .02 * k), s * (half + .078 + .02 * k), .008), wm)
        for x in (x0 + .02, x1 - .02):
            A(bx(x - .015, x + .015, floor - .24 - (steps - 1) * gap, floor - .02, s * (half - .28), s * (half - .24), .004), "ha_frame")
            A(strut((x, floor - .28 - (steps - 1) * gap, s * (half - .26)), (x, floor - .28 - (steps - 1) * gap, s * .42), .05, .04), "ha_frame")
            if steps > 1:
                A(bx(x - .012, x + .012, floor - .22 - (steps - 1) * gap, floor - .22, s * (half - .02), s * (half + .02), .004), "ha_frame")
        A(tube([(xb + .08, be - .20, s * (half - .01)), (xb + .07, be - .18, s * (half + .055)), (xb + .07, be + .50, s * (half + .015)), (xb + .08, be + .52, s * (half - .06))], .013, 7), wm)
    # wipers, roof lamps, visor, horns
    for a, b in ((-.72, -.10), (.08, .68)):
        A(tube(B.front(np.c_[np.linspace(be + .145, be + .235, 7), np.linspace(a, b, 7)], 1, .014, None), .010, 5), "ha_rubber")
        A(tube(B.front([(be + .10, (a + b) / 2 - .1), (be + .19, (a + b) / 2)], 1, .028, None), .009, 5), "ha_black")
    if visor:
        g = []
        for u in np.linspace(-1, 1, 15):
            t = B.front([(roof - .20, u * (half - .20)), (roof - .1999, u * (half - .20))], 1, 0)[0]
            g.append([t + [-.01, .03, 0], t + [.09, .015, 0], t + [.18, -.05, 0], t + [.21, -.09, 0]])
        g = sheet(np.array(g)).outward((xf - .6, be, 0))
        inn, rim = skin(g, .014)
        A(g, wing), A(inn, wing), A(rim, wing)
    for z in (-.66, -.26, 0, .26, .66):
        q = B.top([(xf - .52, z), (xf - .5201, z)], 0, None)[0]
        A(W.xlathe([(.001, -.10), (.02, -.08), (.036, -.02), (.038, .02)], 12), wm, tuple(q + [0, .030, 0]))
        A(sphere(.033, 10, 6), "ha_amber", tuple(q + [.018, .030, 0]))
    for s in (-1, 1):
        e = B.side(W.crv([(xf - .30, roof - .20), (xf - .55, roof - .165), (xb + .14, roof - .165)], 5), s, .003)
        A(tube(e, .010, 5), "PAINT")
    # front bumper, hooks, plate
    yb = r + .10
    xn = max(nose, ax + 1.0)
    A(W.sweep(W.crossbar(half + .15, xn + .22, xn - .06, yb, r=.22, n=8), W.rpoly([(-.030, -.13), (.020, -.13), (.040, -.06), (.040, .06), (.020, .13), (-.030, .13)], [.01, .03, .04, .04, .03, .01], 3)), "wh_chrome" if chrome else "ha_white")
    W.plate(R, (xn + .272, yb, 0), 90, .44, .11)
    for s in (-1, 1):
        A(bx(xn - .25, xn + .20, yb - .06, yb + .06, s * .38, s * .46, .01), "ha_frame")
        A(tube(W.crv([(xn + .25, yb + .02, s * .42), (xn + .33, yb + .03, s * .42), (xn + .33, yb - .04, s * .42), (xn + .27, yb - .05, s * .42)], 4), .016, 6), "ha_steel")
        W.headlamp(R, (xn + .24, yb + .225, s * .62), .070, -s * 3, 0, shell="ha_black")
        A(rod((xn + .19, yb + .13, s * .62), (xn + .19, yb + .20, s * .62), .014, 6), "ha_black")
    A(bx(nose - .16, nose - .06, floor - .30, floor + .02, -hw[1], hw[1], .02), "ha_black")
    hz = half * .47
    hip = (xb + .50, floor + .54, -hz)
    wheel = (xf - .48, floor + .90, -hz)
    _cockpit(R, hip, hz, wheel, (xf - .33, floor + .71, .26, half - .19), floor + .02, half - .06, 54, tunnel=(xb + .30, xf - .1, floor + .26, .20), back=None if sleeper else xb + .03, seatm="ha_seatb")
    _under_engine(R, nose - .78, .58)
    d = lambda n, s: dict(part=n, hinge=tuple(np.round(R.off[n], 3).tolist()), open=70 * s)
    return dict(half=half, roof=roof, driver=hip, passenger=(hip[0], hip[1], hz), wheel=wheel, wheel_tilt=54, door=d("door", -1), door2=d("door2", 1), back=xb, nose=round(xn + .27, 3), ax=ax, step=(xb + .55, round(floor - .22 - (steps - 1) * (.34 if steps < 3 else .295), 3)))


def _stack(R, x, y0, y1, z, r=.062, mat="wh_chrome", shield=True, foot=None):
    """upright exhaust: silencer inside a pierced heat shield, slanted end; foot = where its pipe starts under the cab"""
    A = R.add
    s = 1 if z > 0 else -1
    if foot is not None:
        A(tube(W.crv([(foot, .66, s * .30), (foot - .25, .64, s * .42), (x + .05, .66, z - s * .10), (x, .80, z), (x, y0 + .06, z)], 5), r * .9, 10), "ha_exhaust")
    L = y1 - y0
    A(lathe([(r, 0), (r * 1.15, .02), (r * 1.75, .07), (r * 1.75, L * .52), (r * 1.15, L * .56), (r, L * .58)], 18), "ha_exhaust", (x, y0, z))
    p = np.array([(x, y0 + L * .56, z), (x, y1 - .22, z), (x - .02, y1 - .10, z), (x - .12, y1, z)])
    A(tube(p, r, 14, caps=False), mat)
    A(W.inside(tube(p, r * .9, 14, caps=False)), "ha_gap")
    if shield:
        a = np.radians(np.linspace(-115, 115, 13)) + (PI / 2 * 0 if s > 0 else 0)
        R_ = r * 2.15
        g = np.array([[(x + math.cos(t + s * -PI / 2) * R_, y, z + -math.sin(t + s * -PI / 2) * R_) for t in a] for y in np.linspace(y0 + .10, y0 + L * .50, 5)])
        m = sheet(g).outward((x, y0 + L * .3, z))
        A(twin(m), mat)
        A(many(sphere(1, 7, 3).move(scale=(.018, .040, .018)), [((x + math.cos(t + s * -PI / 2) * R_, y, z - math.sin(t + s * -PI / 2) * R_), (0, 0, 0), 1.0) for t in a[1:-1:2] for y in np.linspace(y0 + .17, y0 + L * .46, 7)]), "ha_gap")
    for y in (y0 + .16, y0 + L * .48):
        A(rod((x, y, z), (x, y, z - s * .26), .016, 6), "ha_frame")


# ---------------------------------------------------------------- 1. rigid truck
RAM = dict(flat=dict(foot=(1.94, .84), head=(1.86, 2.06), hinge=(-3.55, 1.06), x1=1.70), nose=dict(foot=(.66, .84), head=(.58, 2.06), hinge=(-3.55, 1.06), x1=.42))
STAGES = 6                                                        # tubes of the telescopic ram


def _ram(q, a):
    """a tipping body raised by a degrees: (lean of its ram, distance from the ram's foot to its head)"""
    h, p, f = (np.array(q[k], float) for k in ("hinge", "head", "foot"))
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    d = p - h
    v = h + [d[0] * c - d[1] * s, d[0] * s + d[1] * c] - f
    return math.degrees(math.atan2(v[1], v[0])) - 90, float(np.hypot(*v))


def tip_pose(angle, node="truck", cab="flat"):
    """keys for a tipper raised by `angle` degrees (0 to 50): {part: {"rot": ..} or {"pos": ..}} for the body, its hanging tailgate and every tube of the ram, so that nothing comes apart"""
    lean, L = _ram(RAM[cab], angle)
    e = (L - _ram(RAM[cab], 0)[1]) / (STAGES - 1)
    out = {f"{node}_tip": dict(rot=[0, 0, angle]), f"{node}_gate": dict(rot=[0, 0, -angle]), f"{node}_ram": dict(rot=[0, 0, round(lean, 3)])}
    for k in range(1, STAGES):
        out[f"{node}_ram{k}"] = dict(pos=[0, round(e, 4), 0])
    return out


def _truck(cab, body, load, text):
    R = Rig()
    A = R.add
    r, w, axr, x0, half = .48, .27, -1.80, -4.0, 1.22
    C = _cab_flat(R, r) if cab == "flat" else _cab_nose(R)
    ax = C["ax"]
    xb = C["back"] - (.28 if cab == "flat" else .16)              # front end of the body
    _frame(R, x0 + .10, 3.70 if cab == "flat" else 3.80)
    zf = 1.01 if cab == "flat" else .99
    for s, st, k in ((-1, "fl", 0), (1, "fr", 1)):
        R.part(st, (ax, r, s * zf))
        R.part(f"w{k}", (0, 0, 0), parent=st)
        _wheel(R, f"w{k}", r, w, s)
    for s, k in ((-1, 2), (1, 3)):
        R.part(f"w{k}", (axr, r, s * .905))
        _wheel(R, f"w{k}", r, w, s, True)
    _front_axle(R, ax, r, zf)
    _drive_axle(R, axr, r, .90, shaft=(1.9 if cab == "flat" else 1.95))
    # what hangs on the frame between the axles
    f1 = ax - .72 if cab == "flat" else .88
    if body == "tanker":
        _valves(R, -.95, .35, .60, half, 1)
        _tank_side(R, .60, 1.35, .60, .86, .24) if cab == "flat" else None
    else:
        _tank_side(R, f1 - 1.10, f1 - .06, .60, .84)
    _battery(R, f1 - .62, f1 - .06, .42, .86, -1.10, -.62)
    _air_tanks(R, f1 - 1.62, f1 - .78, .62, -.86)
    if cab == "flat":
        _exhaust_low(R, -.55, .30, .60, .70) if body != "tanker" else _exhaust_low(R, -.70, .15, .60, -.72)
    else:
        _stack(R, .87, 1.05, 3.02, -.86, mat="ha_alu", foot=2.2)
    for s in (-1, 1):
        flap(R, axr - .68, .16, .88, s * .905, .60)
    M = dict(length=round(C["nose"] - x0 + .08, 2), width=2.5, wheel_r=r, wheels=["w0", "w1", "w2", "w3"], steer=["fl", "fr"], driver=C["driver"], passenger=C["passenger"], steering=dict(part="wheel", at=C["wheel"], tilt=C["wheel_tilt"]), door=C["door"], door2=C["door2"], step=C["step"], hitch=(x0 - .02, .80, 0.0))
    deck = 1.20
    if body == "box":
        for s in (-1, 1):
            A(bx(x0 + .1, xb - .05, .92, 1.0, s * .39, s * .47, .01), "ha_deck")
            _guard_arc(R, axr, r, s * .905, .30, 20, 160, .565)
        for x in np.linspace(x0 + .2, xb - .2, 9):
            A(bx(x - .035, x + .035, .98, 1.08, -half + .04, half - .04, .008), "ha_frame")
        rear = _van(R, x0, xb, half, 1.06, 2.40, text=text)
        M.update(rear, height=3.47, bed=dict(y=1.172, x=(x0 + .05, xb - .05), half=half - .06))
        _tail(R, x0 - .01, .90, half)
    elif body == "tanker":
        _vessel(R, x0 + .12, xb - .02, 1.16, 1.88, .82, .92, text=text)
        for s in (-1, 1):
            _guard_arc(R, axr, r, s * .905, .30, 8, 172, .580)
            A(bx(x0 + .05, x0 + .09, .90, 1.20, s * .30, s * .46, .01), "ha_frame")
        _tail(R, x0 - .01, .86, half)
        A(tube([(-3.4, 1.17, 1.00), (axr - .62, 1.17, 1.00)], .085, 14), "ha_alu")
        A(W.xlathe([(.090, -.02), (.090, .03), (.001, .032)], 14), "ha_black", (axr - .62, 1.17, 1.00))
        M.update(height=3.20, tank=dict(y=(1.06, 2.70), x=(x0 + .12, xb - .02)), walkway=2.74, ladder=(x0 - .02, .90, -.42))
    elif body == "tipper":
        q = RAM[cab]
        R.own("tip", (*q["hinge"], 0))
        _tub(R, -3.82, q["x1"], half, 1.28, .92, "tip")
        for s in (-1, 1):
            A(bx(-3.72, q["x1"] - .1, .92, 1.045, s * .38, s * .46, .01), "ha_deck")
            A(bx(-3.68, -3.42, .88, 1.14, s * .47, s * .53, .012), "ha_frame")
            R.add(bx(-3.64, -3.46, 1.0, 1.20, s * .485, s * .375, .012), "ha_frame", part="tip")
            _guard_arc(R, axr, r, s * .905, .30, 8, 172, .565)
        A(zc(.040, 1.12, 14), "ha_bright", (*q["hinge"], 0))
        lean, L = _ram(q, 0)
        R.part("ram", (*q["foot"], 0), (0, 0, lean))
        rr = np.linspace(.105, .045, STAGES)
        for k in range(STAGES):
            n = "ram" if k == 0 else f"ram{k}"
            if k:
                R.part(n, (0, 0, 0), parent="ram" if k == 1 else f"ram{k - 1}")
            top_ = L - .10 - (STAGES - 1 - k) * .012 if k < STAGES - 1 else L
            R.add(cyl(rr[k], top_ - .05, None, 18), "PAINT" if k == 0 else "ha_bright", (0, .05, 0), part=n)
            if k < STAGES - 1:
                R.add(cyl(rr[k] + .010, .045, None, 18), "PAINT" if k == 0 else "ha_steel", (0, top_ - .045, 0), part=n)
        R.add(zc(.045, .30, 12), "ha_steel", (0, L, 0), part=f"ram{STAGES - 1}")
        R.add(zc(.055, .34, 12), "ha_steel", part="ram")
        for s in (-1, 1):
            A(bx(q["foot"][0] - .09, q["foot"][0] + .09, .70, .92, s * .16, s * .20, .01), "ha_frame")
            A(strut((q["foot"][0], .80, s * .18), (q["foot"][0], .80, s * .42), .10, .12), "ha_frame")
            R.add(bx(q["head"][0] - .30, q["head"][0] + .06, q["head"][1] - .07, q["head"][1] + .07, s * .155, s * .20, .012), "BODY", part="tip")
        A(tube(W.crv([(q["foot"][0], .95, -.12), (q["foot"][0] - .1, .80, -.25), (q["foot"][0] - .5, .76, -.36), (q["foot"][0] - 1.0, .78, -.40)], 5), .018, 7), "ha_hose")
        if load:
            R.own("load", (-3.70, 1.28, 0), "tip")
            _load(R, load, -3.70, q["x1"] - .16, half - .14, 1.28, .86, "load")
        _tail(R, x0 + .16, .80, half)
        M.update(height=2.95, tip=dict(part="tip", hinge=(*q["hinge"], 0.0), range=(0, 50), pose="haulers.tip_pose(angle, node, cab)"), gate=dict(part="gate", hinge=tuple(np.round(R.off["gate"], 3).tolist()), open=-70), bed=dict(y=1.28, x=(-3.80, q["x1"] - .14), half=half - .12))
    else:
        for s in (-1, 1):
            _guard_arc(R, axr, r, s * .905, .30, 12, 168, .545)
        _bed(R, x0, xb, half, deck)
        hb = dict(flat=.95, stake=1.25, canvas=.62)[body]
        _headboard(R, xb + .03, half, deck, hb)
        M.update(height=C["roof"], bed=dict(y=deck, x=(x0 + .04, xb - .04), half=half - .06))
        lift = .0
        if body == "flat":
            _panels(R, x0, xb - .02, half, deck, .42)
            M["gate"] = dict(part="gate", hinge=(x0, deck + .01, 0.0), open=90)
            lift = .42
        elif body == "stake":
            _stakes(R, x0, xb - .02, half, deck)
            lift = .5
        else:
            _panels(R, x0, xb - .02, half, deck, .46)
            M["gate"] = dict(part="gate", hinge=(x0, deck + .01, 0.0), open=90)
            _tilt(R, x0, xb - .02, half, deck, .46, 2.12)
            M["height"] = 3.36
            lift = .46
        if load:
            R.own("load", ((x0 + xb) / 2, deck, 0))
            _load(R, load, x0 + .10, xb - .10, half - .08, deck, lift, "load")
        _tail(R, x0 - .01, .88, half)
    if body not in ("tanker",):
        _spare(R, x0 + .98, r)
    R.meta = M
    return R


def _spare(R, x, r=.48):
    """spare wheel in a cradle behind the back axle"""
    R.add(_tyre(r * .94, .26, 0, seg=26).move(rot=(90, 0, 0)), "ha_tyre", (x - .14, .62, 0))
    R.add(W.zlathe([(r * .54, .06), (r * .50, .02), (r * .36, .0), (.001, .0)], 22).move(rot=(90, 0, 0)), "ha_rim", (x - .14, .56, 0))
    for d in (-.26, .26):
        R.add(bx(x - .14 + d - .02, x - .14 + d + .02, .455, .49, -.40, .40, .005), "ha_frame")
        for s in (-1, 1):
            R.add(rod((x - .14 + d, .47, s * .39), (x - .14 + d, .75, s * .41), .012, 6), "ha_frame")


def _get(key, fn, *a):
    R = _once(key, fn, *a)
    return R, {k: (dict(v) if isinstance(v, dict) else v) for k, v in R.meta.items()}


BODY = dict(box="#eee9dc", tanker="#e9e3d2", flat=None, stake=None, canvas=None, tipper=None)


def truck(S, at=(0, 0, 0), yaw=0, node=None, color="#2f6fb0", cab="flat", body="box", load=None, text=None, second=None, body_color=None, text_color="#26364f", canvas="#8a8a5c"):
    """two-axle truck, 8 m. cab: flat, nose. body: box, flat, stake, tipper, tanker, canvas. load (open bodies): crates, sacks, logs, gravel, barrels. text = words on the side of a box, tanker (4 : 1 field).
    second = bumper, visor and wings; body_color = body panels. Parts: w0..w3 spin on z (radius .48, w2 and w3 are twins), fl / fr steer on y, door rot y 0..-72 (driver), door2 0..72, wheel (steering wheel) rot [-58, -90, a]
    (nose cab [-54, -90, a]); box: rear_l rot y 0..-95 (-265 folded back), rear_r 0..95; flat and canvas: gate rot z 0..90 (175 hangs down); tipper: use tip_pose(angle, node, cab)"""
    mats(S)
    if body not in BODY or cab not in ("flat", "nose"):
        raise ValueError("cab: flat, nose; body: " + ", ".join(BODY))
    R, M = _get(("truck", cab, body, load, bool(text)), _truck, cab, body, load, text)
    c2 = second or _tone(color, .34)
    P = dict(PAINT=coat(S, color), PAINT2=coat(S, c2), BODY=coat(S, body_color or BODY[body] or (color if body != "tipper" else _tone(color, .92))))
    if text:
        P["TEXT"] = words(S, text, text_color)
    if canvas != "#8a8a5c":
        k = "ha_canvas_" + canvas[1:].lower()
        S.mat(k, "#ffffff", T.get(S.texdir, k, tex_canvas, canvas), 1.5, .93, bump=.35)
        P["ha_canvas"] = k
    _put(S, R, at, yaw, node, P)
    return M


# ---------------------------------------------------------------- 2. semi tractor and trailers
FIFTH = (-2.35, 1.23, 0.0)                                        # middle of the fifth wheel in the tractor's metres; the trailer's kingpin sits here


def _coil(R, a, b, r, turns, mat, th=.012):
    """coiled air hose hanging between two points"""
    n = int(turns * 12)
    t = np.linspace(0, 1, n)
    p = sag(a, b, .16, n)
    q = np.linspace(0, turns * 2 * PI, n)
    d = np.asarray(b, float) - a
    d /= np.linalg.norm(d)
    u = np.cross(d, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(u, d)
    k = np.clip(np.minimum(t, 1 - t) / .05, 0, 1)[:, None] * r
    R.add(tube(p + (np.cos(q)[:, None] * u + np.sin(q)[:, None] * v) * k, th, 5), mat)


def _semi(text):
    R = Rig()
    A = R.add
    r, w, half, axs, x0 = .51, .29, 1.14, (-1.70, -3.00), -3.42
    C = _cab_nose(R, xb=.35, xf=1.88, nose=3.42, floor=1.18, roof=3.06, half=half, ax=2.42, r=r, hw=(.88, .62), hy=(2.10, 1.93), wing="PAINT", sleeper=1.1, steps=3, chrome=True)
    ax = C["ax"]
    _frame(R, x0, 3.30, .74, .24)
    # bunk box and the wind deflector over the cab: one solid
    P1 = W.Prof(W.rpoly([(-.76, 1.08), (.40, 1.08), (.40, 3.02), (1.34, 3.05), (.86, 3.34), (.10, 3.74), (-.42, 3.88), (-.76, 3.84)], [.06, .04, .02, .12, .5, .6, .3, .10], 8))

    def f(x, y, z):
        return W.rmax(P1(x, y + .06 * z * z), np.abs(z) - 1.165 + .10 * np.clip((y - 2.9) / 1.0, 0, 1) ** 1.5 + .16 * np.clip((x - .3) / 1.0, 0, 1) ** 2, .11)
    B = W.Solid(f, (-.92, .95, -1.3), (1.5, 4.0, 1.3))
    win = W.rpoly([(-.52, 2.10), (-.05, 2.10), (-.05, 2.52), (-.52, 2.52)], .10, 5)
    G = W.Prof(win)
    m, pane = W.clip(B.net((.07, .065, .07)), lambda p: np.where(np.abs(p[:, 2]) > .8, G(p[:, 0], p[:, 1]), 1.0), B)
    A(m, "PAINT")
    A(skin(m, .03)[1], "PAINT")
    A(W.shift(pane, -.012), "wh_dark")
    A(W.shift(pane, -.008), "ha_glass", shadow=False)
    for s in (-1, 1):
        A(tube(W.loop(B.side(W.fine(win, .10), s, .002, None)), .0135, 5, caps=False), "ha_rubber")
        q = W.rpoly([(-.62, 1.22), (.24, 1.22), (.24, 1.82), (-.62, 1.82)], .05, 4)
        R.line([W.loop(B.side(W.fine(q, .10), s, .002, None)), B.side(W.dense([(.36, 1.12), (.36, 2.98)], .1), s, .002)], .010)
        A(bx(-.24, -.10, 1.70, 1.74, s * 1.165, s * 1.185, .008), "wh_chrome")
        for a, b in ((1.93, .022), (1.99, .010)):                 # painted stripes along the cab's back
            e = B.side(W.dense([(.34, a), (-.72, a)], .12), s, .003)
            A(sheet(np.stack([e + [0, -b, 0], e + [0, b, 0]])).outward((0, 2, 0)), "PAINT2")
        # tanks, stacks, quarter wings
        _tank_side(R, -.86, .40, .68, s * .86, .32)
        _stack(R, -.93, 1.12, 3.98, s * 1.0, .068, foot=.8)
        A(bx(-1.02, -.70, .98, 1.10, s * .42, s * 1.10, .012), "ha_frame")
        a = np.radians(np.linspace(20, 160, 15))
        g = [(axs[0] + math.cos(t) * .60, r + math.sin(t) * .60) for t in np.radians(np.linspace(35, 90, 7))] + [(axs[1] + math.cos(t) * .60, r + math.sin(t) * .60) for t in np.radians(np.linspace(90, 160, 9))]
        for m_ in W.strip(g, .30, .015, .012, .012):
            A(m_, "ha_alu", (0, 0, s * .915))
        for x in (axs[0] + .12, axs[1] - .12):
            A(rod((x, 1.09, s * .90), (x, .90, s * .44), .020, 7), "ha_frame")
        flap(R, axs[1] - .70, .16, .92, s * .915, .60)
    # wheels
    zf = 1.02
    for s, st, k in ((-1, "fl", 0), (1, "fr", 1)):
        R.part(st, (ax, r, s * zf))
        R.part(f"w{k}", (0, 0, 0), parent=st)
        _wheel(R, f"w{k}", r, w, s, rim="ha_alu", cap="wh_chrome")
    for i, x in enumerate(axs):
        for s, k in ((-1, 2 + 2 * i), (1, 3 + 2 * i)):
            R.part(f"w{k}", (x, r, s * .915))
            _wheel(R, f"w{k}", r, w, s, True, rim="ha_alu", cap="wh_chrome")
        _drive_axle(R, x, r, .91, zs=.44, shaft=None, springs=False)
    _front_axle(R, ax, r, zf, ytop=.76)
    for s in (-1, 1):                                             # one long spring carries both axles
        _spring(R, (axs[0] + axs[1]) / 2, .70, s * .50, .60, 8, .085, -.02)
        for x in axs:
            A(strut((x, r + .03, s * .52), ((axs[0] + axs[1]) / 2, r + .05, s * .52), .07, .09), "ha_frame")
            A(rod((x + .12, r + .05, s * .36), (x + .10, .92, s * .38), .034, 9), "ha_black")
    p, q = np.array([axs[0] + .32, r + .03, 0]), np.array([1.6, .78, 0])
    A(rod(p, q, .052, 10), "ha_steel")
    A(rod((axs[0] - .22, r + .03, 0), (axs[1] + .30, r + .03, 0), .046, 10), "ha_steel")
    _air_tanks(R, -1.10, -.20, .56, .42, .10, 1)
    _air_tanks(R, -1.10, -.20, .56, -.42, .10, 1)
    # deck behind the bunk, air lines on their stand, work lamps
    A(bx(-1.62, -.80, .985, 1.01, -.62, .62, .005), "ha_checker")
    A(rod((-.88, 1.0, 0), (-.88, 2.15, 0), .022, 8), "ha_steel")
    A(bx(-.92, -.84, 2.10, 2.22, -.26, .26, .012), "ha_black")
    for z, m_ in ((-.18, "ha_red"), (0, "ha_blue"), (.18, "ha_hose")):
        A(xc(.020, .05, 8), "ha_steel", (-.94, 2.16, z))
        _coil(R, (-.96, 2.15, z), (-.90, 1.30, z * 1.8), .055, 13, m_)
    for s in (-1, 1):
        W.headlamp(R, (-.86, 2.86, s * .62), .075, 180, 0, shell="ha_black")
        A(bx(-.80, -.72, 2.83, 2.89, s * .59, s * .65, .006), "ha_black")
    # fifth wheel: greased plate with its throat, on a rocking stand
    fx, fy, _ = FIFTH
    pl = [(.46, -.30), (.46, .30), (.34, .46), (-.10, .48), (-.50, .30), (-.60, .19), (-.60, .10), (-.10, .055), (.0, .045), (.0, -.045), (-.10, -.055), (-.60, -.10), (-.60, -.19), (-.50, -.30), (-.10, -.48), (.34, -.46)]
    A(slab([(fx + a, b) for a, b in pl], fy - .055, .05), "ha_steel")
    A(slab([(fx + a * .93, b * .93) for a, b in pl], fy - .115, .06), "ha_frame")
    A(W.torus(.075, .018, 18, 6, 110, 430).move(rot=(90, 0, 0)), "ha_bright", (fx, fy - .02, 0))
    for s in (-1, 1):
        A(extrude([(-.26, 0), (.26, 0), (.09, .17), (-.09, .17)], .05), "ha_frame", (fx, .98, s * .40))
        A(zc(.035, .10, 10), "ha_bright", (fx, 1.11, s * .42))
        A(bx(fx - .62, fx + .62, .975, 1.0, s * .36, s * .50, .006), "ha_steel")
    A(tube([(fx - .1, fy - .09, .40), (fx - .1, fy - .10, .74), (fx - .06, fy - .10, .80)], .013, 6), "ha_bright")
    _tail(R, x0, .84, 1.20, bar=False)
    R.meta = dict(length=round(C["nose"] - x0 + .05, 2), width=2.5, height=3.98, wheel_r=r, wheels=[f"w{k}" for k in range(6)], steer=["fl", "fr"], driver=C["driver"], passenger=C["passenger"], steering=dict(part="wheel", at=C["wheel"], tilt=C["wheel_tilt"]),
                  door=C["door"], door2=C["door2"], step=C["step"], fifth=FIFTH, stacks=[(-1.05, 3.98, -1.0), (-1.05, 3.98, 1.0)])
    return R


def semi(S, at=(0, 0, 0), yaw=0, node=None, color="#b3271f", second="#f0e6d0"):
    """three-axle tractor unit with bunk cab and twin exhaust stacks, 7 m, 4 m high; second = stripes. Parts: w0..w5 spin on z (radius .51; w0, w1 in front), fl / fr steer on y, door rot y 0..-70 (driver), door2 0..70, wheel rot [-54, -90, a].
    Returns fifth = where a trailer's kingpin sits: trailer(S, tow=<this node>) hangs one on"""
    mats(S)
    R, M = _get(("semi",), _semi, None)
    _put(S, R, at, yaw, node, dict(PAINT=coat(S, color), PAINT2=coat(S, second)))
    return M


def _legs(R, x, y, raised=0.0):
    """two landing legs with feet, gear boxes and a crank; the inner legs are the part "legs" that slides up"""
    A = R.add
    R.own("legs", (x, .0, 0))
    for s in (-1, 1):
        z = s * .62
        A(bx(x - .065, x + .065, .44, y + .02, z - .065, z + .065, .012), "ha_frame")
        A(bx(x - .10, x + .10, y - .16, y + .02, s * .50, z + s * .08, .01), "ha_frame")
        R.add(bx(x - .047, x + .047, .06, .98, z - .047, z + .047, .008), "ha_steel", part="legs")
        R.add(bx(x - .14, x + .14, .0, .035, z - .12, z + .12, .010), "ha_steel", part="legs")
        R.add(zc(.05, .12, 12), "ha_steel", (x, .075, z), part="legs")
        A(strut((x, .52, z), (x + .62, y - .02, s * .52), .04, .05), "ha_frame")
    A(rod((x, .86, -.62), (x, .86, .62), .022, 8), "ha_steel")
    A(strut((x, .50, -.60), (x, y - .06, .60), .03, .05), "ha_frame")
    A(strut((x, .50, .60), (x, y - .06, -.60), .03, .05), "ha_frame")
    A(bx(x - .08, x + .08, .72, 1.0, .69, .80, .015), "ha_frame")
    A(tube([(x, .86, .80), (x, .86, 1.02), (x, .64, 1.02), (x, .64, 1.14)], .013, 7), "ha_steel")


def _bogie(R, xs, r, w, twins, z=None, y=.92, first=0):
    """trailer axles with wheels w<first>.., brake chambers, springs and hangers"""
    z = z or (.905 if twins else .985)
    for i, x in enumerate(xs):
        for s, k in ((-1, first + 2 * i), (1, first + 1 + 2 * i)):
            R.part(f"w{k}", (x, r, s * z))
            _wheel(R, f"w{k}", r, w, s, twins, cap="ha_black")
        R.add(rod((x, r, -z + .1), (x, r, z - .1), .065, 12), "ha_frame")
        for s in (-1, 1):
            _spring(R, x, y - .20, s * .52, .56, 5, .08, .07)
            R.add(xc(.085, .16, 14), "ha_grey", (x - .26, r + .02, s * .46))
            R.add(rod((x - .20, r + .02, s * .46), (x - .04, r + .12, s * .52), .014, 6), "ha_steel")
            for d in (-.58, .58):
                R.add(extrude([(-.09, 0), (.09, 0), (.05, -.20), (-.05, -.20)], .07), "ha_frame", (x + d, y + .01, s * .52))


def _rails(R, x0, x1, pin, y, deep=.36, z=.50):
    """trailer beams: shallow over the tractor, deep from the landing legs back, with web stiffeners and cross members"""
    a, b = pin - 1.55, pin - 1.05
    for s in (-1, 1):
        R.add(extrude([(x0, y - deep), (a, y - deep), (b, y - .13), (x1, y - .13), (x1, y), (x0, y)], .014).move((0, 0, s * z)), "ha_frame")
        R.add(bx(x0, x1, y - .016, y, s * (z - .07), s * (z + .07), .004), "ha_frame")
        R.add(bx(x0, a, y - deep, y - deep + .016, s * (z - .07), s * (z + .07), .004), "ha_frame")
        R.add(strut((a, y - deep + .008, s * z), (b, y - .122, s * z), .14, .016), "ha_frame")
        R.add(bx(b, x1, y - .13, y - .114, s * (z - .07), s * (z + .07), .004), "ha_frame")
        X = np.arange(x0 + .3, a, .62)
        R.add(many(bx(-.006, .006, y - deep + .01, y - .01, z, z + .065, .002), [((x, 0, 0 if s > 0 else -2 * z - .065), (0, 0, 0), 1.0) for x in X]), "ha_frame")
    for x in np.arange(x0 + .15, a, .95):
        R.add(bx(x - .035, x + .035, y - deep * .7, y - .05, -z, z, .006), "ha_frame")
    R.add(bx(pin - .62, pin + .55, y - .15, y - .135, -.52, .52, .004), "ha_steel")      # kingpin plate and pin
    R.add(lathe([(.045, .0), (.045, .02), (.028, .03), (.028, .06), (.045, .068), (.045, .085)], 14), "ha_bright", (pin, y - .235, 0))


def _box_folds(x0, x1, y0, y1, z, s, n=30, deep=.036):
    """corrugated wall: folds of pressed steel running upright"""
    P = []
    p = (x1 - x0) / n
    for k in range(n):
        a = x0 + k * p
        P += [(a, 0), (a + p * .30, 0), (a + p * .42, -deep), (a + p * .86, -deep), (a + p * .98, 0)]
    P.append((x1, 0))
    m = sheet(np.array([[(x, y, z + s * d) for x, d in P] for y in (y0, y1)])).flat()
    return m.outward(((x0 + x1) / 2, (y0 + y1) / 2, 0))


def _container(R, x0, x1, y0, part, half=1.22, h=2.59, text=None):
    """steel box: corrugated walls, corner posts and castings, roof, doors with four lock bars (parts rear_l, rear_r)"""
    A = lambda m, mt, at=(0, 0, 0): R.add(m, mt, at, part=part)
    y1 = y0 + h
    for s in (-1, 1):
        A(_box_folds(x0 + .10, x1 - .10, y0 + .14, y1 - .10, s * (half - .018), s, int((x1 - x0) / .278)), "BODY")
        A(bx(x0 + .08, x1 - .08, y0 + .14, y1 - .08, s * (half - .075), s * (half - .064), .002), "ha_grey")
        A(bx(x0, x1, y0 + .02, y0 + .16, s * (half - .06), s * half, .010), "BODY")
        A(bx(x0, x1, y1 - .12, y1 - .015, s * (half - .06), s * half, .012), "BODY")
        for x in (x0, x1):
            e = 1 if x == x1 else -1
            A(bx(x - e * .11, x, y0 + .05, y1 - .05, s * (half - .11), s * half, .012), "BODY")
            for y in (y0, y1 - .118):                             # corner castings with their slots
                A(bx(x - e * .175, x + e * .004, y, y + .118, s * (half - .16), s * (half + .004), .010), "BODY")
                A(sphere(1, 10, 6).move(scale=(.045, .026, .004)), "ha_gap", (x - e * .085, y + .06, s * (half + .005)))
        for k in range(3):
            A(bx((x0 + x1) / 2 + (k - 1) * .75 - .17, (x0 + x1) / 2 + (k - 1) * .75 + .17, y0 + .045, y0 + .115, s * (half - .002), s * (half + .002), .001), "ha_gap") if k != 1 else None
        if text:
            hh = .78
            _sidetext(R, (x0 + x1) / 2, y0 + h * .5 - hh / 2 + .08, s * (half + .006), hh, s, part=part)
    f = _box_folds(-half + .10, half - .10, y0 + .16, y1 - .10, 0, 1, 9)
    A(f.move(rot=(0, 90, 0)).move((x1 - .025, 0, 0)), "BODY")
    A(bx(x1 - .06, x1, y0 + .02, y0 + .18, -half, half, .010), "BODY")
    A(bx(x1 - .06, x1, y1 - .12, y1 - .015, -half, half, .010), "BODY")
    g = _box_folds(x0 + .10, x1 - .10, -half + .05, half - .05, 0, 1, int((x1 - x0) / .278), .022)
    A(g.move(rot=(-90, 0, 0)).move((0, y1 - .018, 0)), "BODY")
    A(bx(x0 + .05, x1 - .06, y0 + .06, y0 + .15, -half + .06, half - .06, .004), "ha_deck")
    A(bx(x0, x0 + .09, y0 + .02, y0 + .12, -half, half, .010), "BODY")
    A(bx(x0, x0 + .09, y1 - .10, y1 - .015, -half, half, .010), "BODY")
    out = {}
    for s, n in ((-1, "rear_l"), (1, "rear_r")):
        R.own(n, (x0 - .012, y0, s * (half - .02)), part)
        D = lambda m, mt, at=(0, 0, 0): R.add(m, mt, at, part=n)
        z0, z1 = s * .010, s * (half - .115)
        D(bx(x0 + .010, x0 + .045, y0 + .13, y1 - .11, z0, z1, .008), "BODY")
        for y in np.linspace(y0 + .42, y1 - .62, 4):
            D(bx(x0 - .012, x0 + .014, y, y + .24, z0 + s * .10, z1 - s * .10, .012), "BODY")
        for z in (.24, .76):
            D(rod((x0 - .045, y0 + .04, s * z), (x0 - .045, y1 - .03, s * z), .018, 9), "ha_bright")
            for y in (y0 + .06, y0 + .50, y0 + 1.25, y0 + 1.95, y1 - .06):
                D(bx(x0 - .066, x0 + .014, y - .030, y + .030, s * z - .036, s * z + .036, .008), "ha_steel")
            D(strut((x0 - .062, y0 + .92 + .1 * z, s * z), (x0 - .062, y0 + .90 + .1 * z, s * z + .30), .020, .032), "ha_steel")
        for y in np.linspace(y0 + .32, y1 - .32, 4):
            D(cyl(.020, .15, None, 9), "ha_steel", (x0 - .010, y - .075, s * (half - .06)))
            D(bx(x0 - .012, x0 + .012, y - .05, y + .05, s * (half - .20), s * (half - .06), .005), "ha_steel")
        for y in (y0 + .14, y1 - .12):
            D(bx(x0 - .002, x0 + .012, y - .014, y + .014, z0, z1, .004), "ha_rubber")
        out[n] = dict(part=n, hinge=tuple(np.round(R.off[n], 3).tolist()), open=95 * s, folded=265 * s)
    return out


TRAIL = dict(box=(13.0, .86, 3), flatbed=(12.8, .86, 2), tanker=(12.4, .86, 2), container=(12.6, .86, 3), lowloader=(13.2, .90, 3))      # length, kingpin behind the front end, axles


def pin_of(kind):
    """the kingpin of a trailer in its own metres (when its origin is the middle)"""
    L, k, _ = TRAIL[kind]
    return round(L / 2 - k, 3), 1.23, 0.0


def _trailer(kind, load, text, axles):
    R = Rig()
    A = R.add
    L, _, n = TRAIL[kind]
    n = axles or n
    pin = pin_of(kind)[0]
    x0, x1, half = -L / 2, L / 2, 1.25
    low = kind == "lowloader"
    r = .40 if low else .51
    y = 1.375                                                     # top of the beams
    gap = 2 * r + .30
    xb = [x0 + (1.75 if kind != "container" else 1.65) + gap * (n - 1 - i) for i in range(n)]
    if kind == "lowloader":
        xb = [x0 + 1.35 + gap * (n - 1 - i) for i in range(n)]
    twins = n == 2 or low
    M = dict(length=L, width=2.5, wheel_r=r, wheels=[f"w{k}" for k in range(2 * n)], pin=pin_of(kind))
    if not low:
        _rails(R, x0 + .15, x1 - .04, pin, y - .01)
        _bogie(R, xb, r, .27 if twins else .37, twins, y=1.01)
        _legs(R, pin - 2.35, 1.02)
        M["legs"] = dict(part="legs", down=0.0, up=.36)
        for s in (-1, 1):
            flap(R, xb[-1] - .68, .16, .98, s * (.905 if twins else .985), .58 if twins else .40)
            for x in xb:
                _guard_arc(R, x, r, s * (.905 if twins else .985), .30 if twins else .20, 25, 155, .575)
        g0, g1 = xb[0] + .85, pin - 2.95
        _side_guard(R, g0, g1, half, (.52, .80))
        A(bx(g1 - 1.25, g1 - .25, .48, .92, -.98, -.56, .03), "ha_black")               # tool locker
        A(bx(g1 - 1.20, g1 - .30, .53, .87, -1.0, -.97, .012), "ha_black")
        A(bx(g1 - .80, g1 - .70, .84, .88, -1.02, -.99, .006), "wh_chrome")
        _air_tanks(R, g0 + .2, g0 + 1.2, .80, .30, .10, 1)
        R.add(_tyre(.48, .27, 0, seg=26).move(rot=(90, 0, 0)), "ha_tyre", (g0 + 2.1, .80, 0))
        for d in (-.3, .3):
            A(bx(g0 + 2.1 + d - .02, g0 + 2.1 + d + .02, .62, .66, -.50, .50, .005), "ha_frame")
        _tail(R, x0 + .02, .95 if kind != "box" else .93, half, True, .50)
    if kind == "box":
        for x in np.arange(x0 + .4, x1 - .2, .75):
            A(bx(x - .03, x + .03, y - .06, y, -half + .03, half - .03, .006), "ha_frame")
        M.update(_van(R, x0, x1, half + .02, y - .01, 2.63, text=text, bars=2, rib=1.08))
        M.update(height=4.0, bed=dict(y=y + .10, x=(x0 + .05, x1 - .06), half=half - .04))
    elif kind == "flatbed":
        _bed(R, x0, x1, half, y + .16, boards=13)
        _headboard(R, x1 - .03, half, y + .16, 1.35)
        for s in (-1, 1):                                         # strap winches under the edge
            for x in np.linspace(x0 + 1.2, x1 - 1.0, 8):
                A(zc(.045, .11, 12), "ha_red", (x, y - .07, s * (half - .10)))
                A(bx(x - .06, x + .06, y - .13, y, s * (half - .17), s * (half - .15), .004), "ha_steel")
        if load:
            R.own("load", (0, y + .16, 0))
            _load(R, load, x0 + .3, x1 - .25, half - .06, y + .16, .5, "load")
        M.update(height=round(y + 1.54, 2), bed=dict(y=round(y + .16, 3), x=(x0 + .04, x1 - .1), half=half - .05))
    elif kind == "tanker":
        _vessel(R, x0 + .10, x1 - .08, 1.23, 2.48, 1.02, y, text=text, hatches=5, low=.95)
        _valves(R, .3, 1.9, .74, half, 1, 4)
        for s in (-1, 1):
            A(tube([(xb[-1] - .4, 1.36, s * 1.08), (xb[0] + 2.4, 1.36, s * 1.08)], .095, 14), "ha_alu")
            for x in (xb[-1] - .4, xb[0] + 2.4):
                A(xc(.10, .05, 14), "ha_black", (x, 1.36, s * 1.08))
        M.update(height=3.95, walkway=3.54, ladder=(x0 - .02, .95, -.42), tank=dict(y=(1.46, 3.5), x=(x0 + .1, x1 - .08)))
    elif kind == "container":
        for x in (x0 + .32, 0, x1 - .32):                         # bolsters with twist locks
            A(bx(x - .09, x + .09, y - .10, y + .02, -half + .02, half - .02, .012), "ha_frame")
            for s in (-1, 1):
                A(cyl(.05, .05, .035, 10), "ha_steel", (x, y + .015, s * (half - .10)))
        R.own("cargo", (0, y + .025, 0))
        M.update(_container(R, x0 + .16, x1 - .16, y + .025, "cargo", text=text))
        M.update(height=round(y + 2.62, 2), cargo=dict(part="cargo", size=(L - .32, 2.59, 2.44), y=y + .025), bed=dict(y=y + .18, x=(x0 + .3, x1 - .3), half=1.14))
    else:
        yd, xn, xr = .92, pin - 1.35, xb[0] + .62                 # low deck, foot of the neck, start of the raised rear
        for s in (-1, 1):
            z = s * .62
            A(extrude([(x0 + .05, .66), (xn, .66), (xn + .42, 1.02), (xn + .55, 1.22), (x1, 1.22), (x1, 1.40), (xn + .30, 1.40), (xn - .02, yd - .05), (x0 + .05, yd - .05)], .05).move((0, 0, z)), "BODY")
            A(bx(x0 + .05, xn - .02, .655, .672, z - .09, z + .09, .004), "BODY")
            A(strut((xn - .02, yd - .055, z), (xn + .30, 1.392, z), .20, .018), "BODY")
            A(bx(x0, xn - .02, yd - .15, yd + .008, s * (half - .05), s * half, .012), "BODY")
            for x in np.arange(x0 + .5, xn - .1, .62):
                A(strut((x, .70, s * .64), (x, yd - .08, s * (half - .04)), .05, .06), "BODY")
                A(tube([(x + .25, yd - .10, s * (half - .01)), (x + .27, yd - .17, s * (half + .012)), (x + .37, yd - .17, s * (half + .012)), (x + .39, yd - .10, s * (half - .01))], .012, 6), "ha_steel")
            for k in range(5):
                za = s * (.20 + k * .235)
                A(bx(x0 + .02, xn - .06, yd - .055, yd, za - .112, za + .112, .008), "ha_deck")
            A(bx(xn + .28, x1 - .02, 1.40, 1.415, s * .02, s * (half - .02), .005), "ha_checker")
            A(bx(xn + .28, x1, 1.28, 1.41, s * (half - .04), s * half, .012), "BODY")
            for x in np.linspace(x0 + .4, x1 - .4, 9):
                A(bx(x - .05, x + .05, (yd if x < xn else 1.36) - .10, (yd if x < xn else 1.36) - .05, s * (half - .002), s * (half + .012), .006), "ha_amber")
        for x in np.arange(x0 + .35, xn, .62):
            A(bx(x - .04, x + .04, .70, yd - .06, -.62, .62, .008), "ha_frame")
        for x in np.arange(xn + .6, x1, .6):
            A(bx(x - .04, x + .04, 1.26, 1.40, -half + .04, half - .04, .008), "ha_frame")
        A(bx(pin - .62, pin + .55, 1.225, 1.24, -.60, .60, .004), "ha_steel")
        A(lathe([(.045, .0), (.045, .02), (.028, .03), (.028, .06), (.045, .068), (.045, .085)], 14), "ha_bright", (pin, 1.14, 0))
        A(sheet(np.array([[(xn - .015, yd, z) for z in (-half + .03, half - .03)], [(xn + .285, 1.405, z) for z in (-half + .03, half - .03)]])).outward((9, 0, 0)), "ha_checker")
        _bogie(R, xb, r, .235, True, z=.93, y=.70)
        _legs(R, xn + .95, 1.24)
        M["legs"] = dict(part="legs", down=0.0, up=.36)
        for s in (-1, 1):
            flap(R, xb[-1] - .52, .12, .66, s * .93, .50)
        out = {}
        for s, nme in ((-1, "ramp_l"), (1, "ramp_r")):            # loading ramps, hinged on the rear edge; at rest they stand up
            R.own(nme, (x0 - .02, yd - .05, 0))
            E = lambda m, mt, at=(0, 0, 0): R.add(m, mt, at, part=nme)
            z = s * .78
            for q in (-.27, .27):
                E(extrude([(-.10, 0), (.02, 0), (.02, 1.95), (-.02, 1.95)], .05).move((x0 - .02, yd - .05, z + q)), "BODY")
            for v in np.linspace(.10, 1.88, 10):
                E(bx(x0 - .10 + v * .035, x0 - .005, yd - .05 + v - .03, yd - .05 + v + .03, z - .25, z + .25, .010), "ha_steel")
            E(zc(.035, .66, 12), "ha_bright", (x0 - .02, yd - .05, z))
            E(bx(x0 - .06, x0 + .01, yd + 1.88, yd + 1.97, z - .30, z + .30, .012), "ha_hazard")
            A(bx(x0 - .05, x0 + .04, yd - .14, yd - .02, z - .42, z - .34, .010), "BODY")
            A(bx(x0 - .05, x0 + .04, yd - .14, yd - .02, z + .34, z + .42, .010), "BODY")
            out[nme] = dict(part=nme, hinge=(x0 - .02, yd - .05, z), down=round(90 + math.degrees(math.asin((yd - .05) / 1.95)), 1))
        M.update(out)
        A(bx(x0, x0 + .05, yd - .15, yd + .008, -half, half, .012), "BODY")
        _tail(R, x0 + .02, .60, half, False)
        M.update(height=2.85, bed=dict(y=yd, x=(x0 + .05, xn - .05), half=half - .03), neck=dict(y=1.415, x=(xn + .3, x1)))
        if load:
            R.own("load", ((x0 + xn) / 2, yd, 0))
            _load(R, load, x0 + .4, xn - .3, half - .06, yd, .5, "load")
    R.meta = M
    return R


TRAIL_BODY = dict(box="#eee9dc", flatbed="#8f2a22", tanker="#cfd5da", container="#b5532a", lowloader="#d9952a")


def trailer(S, at=(0, 0, 0), yaw=0, node=None, kind="box", color="#b3271f", load=None, text=None, body_color=None, text_color="#26364f", axles=None, tow=None):
    """trailer for the semi, 12.4 to 13.2 m. kind: box, flatbed, tanker, container, lowloader; color = stripe, body_color = panels, load on flatbed and lowloader. Parts: w0.. spin on z (radius .51, lowloader .40), legs pos y 0 (down) .. +.36 (up),
    rear_l rot y 0..-95 (-265 folded), rear_r 0..95 (box, container), cargo (the container itself: lift it), ramp_l / ramp_r rot z 0..`down` (lowloader).
    Free standing: at = ground under its middle, legs down. Coupled: tow="semi" (node of the tractor) and a node name: the node hangs on the tractor with its origin under the kingpin, legs up; rot [0, a, 0] bends the pair (a -80..80, starts at yaw)"""
    mats(S)
    if kind not in TRAIL:
        raise ValueError("kind: " + ", ".join(TRAIL))
    if tow and not node:
        raise ValueError("a coupled trailer needs a node name; for a still pair use couple()")
    key = ("trailer", kind, load, bool(text), axles, bool(tow))

    def make():
        R = _trailer(kind, load, text, axles)
        return _soil(R).shift((-pin_of(kind)[0], 0, 0)) if tow else R
    R, M = _get(key, make)
    P = dict(PAINT=coat(S, color), PAINT2=coat(S, _tone(color, .34)), BODY=coat(S, body_color or TRAIL_BODY[kind]))
    if text:
        P["TEXT"] = words(S, text, text_color)
    _put(S, R, (FIFTH[0], 0, 0) if tow else at, yaw, node, P, tow)
    if tow:
        S.nodes[node + "_legs"]["at"][1] += .36
        M["origin"] = "under the kingpin; subtract pin[0] from every x below"
    return M


def couple(at=(0, 0, 0), yaw=0, kind="box", bend=0):
    """where a free trailer must stand to be coupled to a semi that stands at `at`, `yaw`: returns (at, yaw) for trailer(). bend = angle between the two, degrees"""
    t = kit.trs(at, (0, yaw, 0)) @ kit.trs((FIFTH[0], 0, 0), (0, bend, 0)) @ kit.trs((-pin_of(kind)[0], 0, 0))
    return tuple(round(float(v), 4) for v in t[:3, 3]), yaw + bend


# ---------------------------------------------------------------- 3. farm tractor
def tex_hay(base="#d9b566", n=1024, seed=101):
    """pressed straw: thousands of short stalks lying every way, light on dark"""
    r = np.random.default_rng(seed)
    b = T.rgb(base).astype(float)
    a = np.empty((n, n, 3), np.uint8)
    a[:] = np.clip(b * .52, 0, 255)
    for k in range(9000):
        c = r.integers(-20, n + 20, 2)
        q, L = r.normal(0, .55) + (PI / 2 if r.random() < .22 else 0), r.uniform(16, 62)
        d = np.array([math.cos(q), math.sin(q)]) * L / 2
        v = b * (.62 + .55 * k / 9000) * r.uniform(.82, 1.16) + r.uniform(-8, 8)
        cv2.line(a, tuple((c - d).astype(int).tolist()), tuple((c + d).astype(int).tolist()), tuple(np.clip(v, 0, 255).tolist()), int(r.integers(1, 4)), cv2.LINE_AA)
    return T.done(a.astype(float))


def _farm_mats(S):
    mats(S)
    if "ha_hay" not in S.mats:
        S.mat("ha_hay", "#ffffff", T.get(S.texdir, "ha_hay", tex_hay), .62, .96, bump=.8)
        S.mat("ha_straw", "#e6c877", rough=.95)
        S.mat("ha_twine", "#c2502e", rough=.9)
        S.mat("ha_cob_a", "#efb432", rough=.55)
        S.mat("ha_cob_b", "#d99322", rough=.6)
        S.mat("ha_husk", "#a9b05a", rough=.9)


def _farm_tyre(r, w, n=20, rim=.60):
    """tractor drive tyre round z: round carcass and tall slanted bars that meet in arrows and run down over the shoulders"""
    c = [(rim, .40), (rim + .03, .46), (.72, .495), (.83, .50), (.900, .46), (.930, .36), (.944, .20), (.948, .0)]
    prof = [(q * r, -z * w) for q, z in c] + [(q * r, z * w) for q, z in c[:-1][::-1]]
    m = W.zlathe(prof, 48)
    Z = np.array([.015, .12, .24, .36, .45, .488, .497])
    ang = np.array([0, .085, .17, .245, .29, .305, .31]) * 1.05
    top = np.array([1, .999, .994, .980, .952, .905, .845])
    foot = np.interp(Z, [q[1] for q in c[:2:-1]], [q[0] for q in c[:2:-1]]) - .012
    foot[-1] = .84
    e = np.array([.050, .046, .044, .044, .044, .040, .034])      # half width of a bar, as an angle
    g = []
    for z, a, t, f, h in zip(Z, ang, top, foot, e):
        g.append([(math.cos(a + d) * q * r, math.sin(a + d) * q * r, z * w) for d, q in ((-h * 1.25, f), (-h * .80, t), (h * .80, t), (h * 1.25, f))])
    g = np.array(g)
    g = np.concatenate([g[:1].mean(1, keepdims=True).repeat(4, 1), g, g[-1:].mean(1, keepdims=True).repeat(4, 1)])
    bar = sheet(g).flat().outward((math.cos(.13) * r * .88, math.sin(.13) * r * .88, w * .25))
    k = np.arange(n) * 360 / n
    m = m + many(bar, [((0, 0, 0), (0, 0, a), 1.0) for a in k])
    other = Mesh(bar.v * [1, 1, -1], bar.i[:, ::-1], bar.n * [1, 1, -1], bar.uv)
    return m + many(other, [((0, 0, 0), (0, 0, a + 180 / n), 1.0) for a in k])


def _farm_wheel(R, part, r, w, side, drive=True, rim="PAINT2", n=20, mat="ha_farmtyre"):
    """tractor or cart wheel: tyre, painted dish with hand holes, bolts and hub; drive=True: tall bars"""
    A = lambda m, mt: R.add(m, mt, rot=(0, 0, 0) if side > 0 else (0, 180, 0), part=part)
    A(_farm_tyre(r, w, n) if drive else _tyre(r, w, 0, .60, 32), mat)
    A(W.zlathe([(r * .59, -w * .36), (r * .585, -w * .44), (r * .625, -w * .455), (r * .625, -w * .42)], 34), rim)
    q = [(r * .625, w * .42), (r * .63, w * .46), (r * .60, w * .475), (r * .575, w * .44), (r * .57, w * .30), (r * .545, w * .16), (r * .50, w * .10), (r * .42, w * .12), (r * .33, w * .20), (r * .28, w * .235), (r * .17, w * .24)]
    A(W.zlathe(q, 34), rim)
    A(W.zlathe([(r * .57, -w * .36), (r * .55, w * .02), (r * .30, w * .06), (.001, w * .06)], 26), "ha_frame")
    A(W.zlathe([(r * .175, w * .22), (r * .17, w * .30), (r * .14, w * .34), (r * .095, w * .35), (r * .085, w * .42), (.001, w * .43)], 20), "ha_steel")
    b = 8 if r > .55 else 6
    A(nuts([(math.cos(a) * r * .235, math.sin(a) * r * .235, w * .25) for a in np.arange(b) * 2 * PI / b], r * .026), "ha_bright")
    A(many(xc(1, 1, 12).move(rot=(0, 90, 0)), [((math.cos(a + .3) * r * .46, math.sin(a + .3) * r * .46, w * .112), (0, 0, math.degrees(a + .3)), (r * .034, r * .075, w * .03)) for a in np.arange(b) * 2 * PI / b]), "ha_gap")


LINK = np.array([-.76, -.02, 0])                                  # from a link's front pin to its ball: all three links are the same, so a tool stays level
HITCH = dict(low=(-1.04, .52), top=(-1.04, 1.02), z=.41)


def _tractor(cab):
    R = Rig()
    A = R.add
    ra, rr, wr, fa, rf, wf, zr, zf = -.80, .82, .46, 1.36, .44, .20, .80, .74
    # bonnet: one bent sheet with a rounded nose
    P = W.Prof(W.rpoly([(.36, .99), (1.90, .99), (2.00, 1.08), (1.985, 1.37), (1.86, 1.49), (.36, 1.585)], [.02, .08, .07, .12, .22, .03], 6))
    f = lambda x, y, z: W.rmax(P(x, y + .16 * z * z), np.abs(z) - (.335 - .045 * np.clip(x - .4, 0, 1.6) - .06 * np.clip((x - 1.7) / .3, 0, 1) ** 2), .075)
    B = W.Solid(f, (.20, .85, -.5), (2.15, 1.75, .5))
    G1 = W.Prof(W.rpoly([(1.16, 1.07), (1.80, 1.07), (1.78, 1.36), (1.16, 1.385)], .05, 5))
    G2 = W.Prof(W.rpoly([(-.17, 1.07), (.17, 1.07), (.20, 1.38), (-.20, 1.38)], .05, 5))

    def g(p):
        a = np.where(np.abs(p[:, 2]) > .15, G1(p[:, 0], p[:, 1]), 1.0)
        return np.minimum(a, np.where(p[:, 0] > 1.88, G2(p[:, 2], p[:, 1]), 1.0))
    m, gone = W.clip(B.net((.05, .045, .045)), g, B)
    A(m, "PAINT")
    A(skin(m, .035)[1], "PAINT")
    A(W.shift(gone, -.034), "ha_gap")
    for s in (-1, 1):
        for y in np.linspace(1.105, 1.345, 8):
            A(tube(B.side(W.dense([(1.17, y), (1.785, y)], .1), s, -.004), .0085, 5), "PAINT")
        A(tube(W.loop(B.side(W.fine(W.rpoly([(1.16, 1.07), (1.80, 1.07), (1.78, 1.36), (1.16, 1.385)], .05, 5), .10), s, .004, None)), .011, 5, caps=False), "PAINT2")
        A(tube(B.side(W.dense([(.40, 1.43), (1.80, 1.405)], .1), s, .002), .010, 5), "PAINT2")
        R.line([B.side(W.dense([(1.02, 1.0), (1.02, 1.50)], .06), s, .002)], .009)
        for x in (.66, .92):
            A(bx(x - .03, x + .03, 1.02, 1.09, s * .30, s * .345, .008), "ha_steel")
        W.headlamp(R, (1.90, 1.44, s * .235), .082, -s * 5, 0, shell="ha_black")
    for z in np.linspace(-.145, .145, 7):
        A(tube(B.front(W.dense([(1.08, z), (1.37, z * 1.12)], .08), 1, -.004), .0085, 5), "PAINT")
    A(tube(W.loop(B.front(W.fine(W.rpoly([(1.07, -.17), (1.07, .17), (1.38, .20), (1.38, -.20)], .05, 5), .08), 1, .004, None)), .012, 5, caps=False), "PAINT2")
    A(bx(1.98, 2.012, 1.425, 1.462, -.05, .05, .012), "wh_chrome")
    # engine, gearbox, axles
    A(bx(.32, 1.42, .60, 1.02, -.205, .205, .035), "ha_grey")
    A(bx(.40, 1.36, .50, .62, -.155, .155, .04), "ha_grey")
    for x in np.linspace(.42, 1.32, 7):
        for s in (-1, 1):
            A(bx(x - .012, x + .012, .64, .98, s * .20, s * .222, .004), "ha_grey")
    A(bx(-.98, .34, .62, .92, -.19, .19, .05), "ha_grey")
    A(bx(-1.02, -.52, .52, 1.10, -.235, .235, .06), "ha_grey")
    A(nuts([(.33, y, z) for y in (.66, .80, .94) for z in (-.20, .20)] + [(-.51, y, z) for y in (.60, .78, .96) for z in (-.225, .225)], .017, (0, 0, 90)), "ha_steel")
    A(bx(1.40, 1.98, .64, .82, -.15, .15, .03), "ha_frame")                              # front bolster and weights
    for k in range(6):
        z = (k - 2.5) * .078
        A(extrude(W.rpoly([(1.98, .52), (2.16, .55), (2.17, .84), (2.08, .90), (1.98, .90)], .03, 3), .070), "PAINT", (0, 0, z))
    A(bx(1.955, 2.0, .60, .86, -.22, .22, .008), "ha_steel")
    A(W.xlathe([(.001, 0), (.085, 0), (.095, .02), (.095, .05), (.001, .05)], 18), "ha_black", (1.43, .92, 0))
    A(many(bx(-.008, .008, -.17, .17, -.035, .035, .004), [((1.50, .97, 0), (a, 0, 0), 1.0) for a in (15, 75, 135)]), "ha_black")
    for s, x, y in ((1, .62, .80), (1, .80, .78), (-1, .92, .76)):                        # filters
        A(lathe([(.001, -.11), (.045, -.11), (.052, -.10), (.052, .06), (.060, .07), (.060, .10), (.001, .10)], 14), "ha_yellow" if x != .80 else "ha_white", (x, y, s * .275))
        A(bx(x - .04, x + .04, y + .08, y + .13, s * .19, s * .31, .012), "ha_grey")
    A(tube(W.crv([(.44, .70, -.23), (.60, .64, -.27), (1.0, .68, -.27), (1.3, .82, -.24)], 6), .011, 6), "ha_hose")
    A(tube(W.crv([(.50, .92, .24), (.70, 1.0, .27), (1.0, .96, .27), (1.2, .80, .24)], 6), .011, 6), "ha_hose")
    for s in (-1, 1):                                             # rear axle trumpets
        A(W.zlathe([(.185, .20), (.175, .26), (.115, .34), (.105, .52), (.15, .56), (.15, .60)], 18).move(rot=(0, 0 if s > 0 else 180, 0)), "ha_grey", (ra, rr, 0))
    A(extrude([(-.07, -.10), (.07, -.10), (.09, .07), (-.09, .07)], .30).move(rot=(0, 90, 0)), "ha_frame", (fa, .57, 0))
    A(tube([(fa, .46, -zf + .10), (fa, .50, -.40), (fa, .52, 0), (fa, .50, .40), (fa, .46, zf - .10)], .055, 10), "PAINT")
    A(xc(.045, .42, 12), "ha_steel", (fa, .54, 0))
    A(rod((fa - .22, .50, -zf + .16), (fa - .22, .50, zf - .16), .016, 7), "ha_steel")
    for s in (-1, 1):
        A(cyl(.045, .26, None, 12), "PAINT", (fa, .36, s * (zf - .13)))
        A(strut((fa, .50, s * (zf - .14)), (fa - .22, .50, s * (zf - .16)), .03, .05), "ha_steel")
        A(rod((fa - .22, .50, s * .25), (.62, .74, s * .20), .014, 6), "ha_steel")
    for s, st, k in ((-1, "fl", 0), (1, "fr", 1)):
        R.part(st, (fa, rf, s * zf))
        R.part(f"w{k}", (0, 0, 0), parent=st)
        _farm_wheel(R, f"w{k}", rf, wf, s, False)
        R.part(f"w{k + 2}", (ra, rr, s * zr))
        _farm_wheel(R, f"w{k + 2}", rr, wr, s, True, n=19)
    # exhaust and air intake
    ex, ez = 1.12, .13
    A(cyl(.048, .06, None, 14), "ha_exhaust", (ex, 1.50, ez))
    A(lathe([(.028, 1.52), (.028, 1.66), (.062, 1.72), (.066, 1.76), (.066, 2.12), (.060, 2.16), (.030, 2.20), (.030, 2.50), (.026, 2.50), (.026, 2.40)], 18), "ha_exhaust", (ex, 0, ez))
    A(many(sphere(1, 8, 5), [((ex + math.cos(a) * .066, y, ez + math.sin(a) * .066), (0, -math.degrees(a), 0), (.004, .022, .008)) for a in np.arange(9) * 2 * PI / 9 for y in (1.84, 1.94, 2.04)]), "ha_gap")
    R.own("lid", (ex - .03, 2.505, ez))
    R.add(cyl(.036, .008, None, 14), "ha_steel", (ex, 2.503, ez), part="lid")
    R.add(sphere(.014, 8, 6), "ha_steel", (ex - .055, 2.512, ez), part="lid")
    A(lathe([(.034, 1.54), (.034, 1.80), (.036, 1.80)], 14), "ha_black", (.74, 0, -.12))
    A(lathe([(.001, 1.95), (.055, 1.94), (.078, 1.90), (.080, 1.82), (.060, 1.79), (.034, 1.785)], 18), "ha_black", (.74, 0, -.12))
    # cowl, wheel, seat, levers, floor
    A(bx(.10, .42, .92, 1.50, -.20, .20, .05), "PAINT")
    A(pebble(.40, .20, .50, 5), "ha_dash", (.22, 1.50, 0), (0, 0, -14))
    W.dials(R, .030, 1.545, ((-.12, .045), (0, .055), (.12, .045)))
    W.steering(R, (-.10, 1.66, 0), 50, .205, "ha_black", "ha_black", "ha_black", 3, length=.34)
    for z, h, m_ in ((-.27, .24, "ha_red"), (.27, .30, "ha_black"), (.32, .22, "ha_yellow")):
        A(tube([(-.05, .93, z), (-.09, .93 + h * .6, z), (-.14, .93 + h, z)], .010, 6), "ha_steel")
        A(sphere(.026, 10, 7), m_, (-.14, .94 + h, z))
    hip = (-.62, 1.30, 0)
    A(cyl(.05, .12, None, 12), "ha_black", (-.64, 1.08, 0))
    A(tube([(q * .0 - .64 + math.cos(t) * .07, 1.10 + t * .0045, math.sin(t) * .07) for q, t in ((0, u) for u in np.linspace(0, 8 * PI, 60))], .008, 5), "ha_steel")
    W.seat(R, hip, .235, .36, 12, "ha_seat", "ha_black", .10)
    A(bx(-.86, -.40, 1.175, 1.205, -.19, .19, .012), "ha_black")
    for s in (-1, 1):
        A(tube(W.crv([(-.86, 1.22, s * .25), (-.80, 1.45, s * .27), (-.52, 1.47, s * .27)], 5), .014, 7), "ha_black")
        A(bx(-.42, .34, .90, .925, s * .20, s * .62, .008), "ha_checker")
        A(bx(-.42, .34, .84, .905, s * .60, s * .625, .008), "PAINT")
        A(bx(-.05, .22, .50, .525, s * .50, s * .70, .008), "ha_checker")               # step
        A(tube([(-.03, .51, s * .52), (-.03, .88, s * .52)], .014, 6), "ha_frame")
        A(tube([(.20, .51, s * .52), (.20, .88, s * .52)], .014, 6), "ha_frame")
        # mudguard: a rounded shell round the wheel and its inner wall
        t = np.radians(np.linspace(14, 158, 25))
        sec = ((.50, .0), (.52, .022), (.56, .030), (.96, .030), (1.01, .018), (1.035, -.01), (1.04, -.05))
        gd = np.array([[(ra + math.cos(a) * (rr + .075 + d), rr + math.sin(a) * (rr + .075 + d), s * z) for z, d in sec] for a in t])
        sh = sheet(gd).outward((ra, rr, s * .78))
        A(sh, "PAINT")
        A(W.inside(sh, .012), "ha_black")
        for q in (0, -1):
            A(tube(gd[q], .012, 6), "PAINT")
        A(tube(gd[:, -1], .012, 6), "PAINT")
        wall = [(ra + math.cos(a) * (rr + .080), rr + math.sin(a) * (rr + .080)) for a in t]
        A(extrude(wall + [(ra - .60, .98), (ra + .70, .90)], .014), "PAINT", (0, 0, s * .505))
        A(bx(-1.30, -1.20, 1.60, 1.70, s * .94, s * 1.02, .012), "ha_black")
        A(cyl(.036, .02, None, 14).move(rot=(0, 0, 90)), "wh_tail", (-1.30, 1.65, s * .98))
        A(tube(W.crv([(-.36, 1.60, s * .62), (-.40, 1.86, s * .62), (-.76, 1.95, s * .62), (-.80, 1.76, s * .62)], 6), .014, 7), "ha_black") if not cab else None
    # roll bar or cab
    if not cab:
        q = [(-1.02, .98, -.36), (-1.02, 1.2, -.46), (-1.04, 2.25, -.46), (-1.04, 2.38, -.34), (-1.04, 2.38, .34), (-1.04, 2.25, .46), (-1.02, 1.2, .46), (-1.02, .98, .36)]
        A(tube(W.crv(q, 5), .036, 10), "ha_black")
        A(bx(-1.09, -1.0, 2.30, 2.40, -.05, .05, .01), "ha_black")
        W.headlamp(R, (-1.12, 2.30, 0), .06, 180, -20, shell="ha_black")
        top = 2.51
    else:
        top = _tractor_cab(R)
    # hitch: two lower links, top link, lift arms with rods, all the same slant, so the tool stays level
    lx, ly = HITCH["low"]
    tx, ty = HITCH["top"]
    A(bx(-1.10, -.96, 1.05, 1.20, -.30, .30, .03), "ha_grey")
    A(zc(.050, .78, 14), "ha_steel", (-1.02, 1.17, 0))
    A(bx(-1.10, -.98, .46, .58, -.44, .44, .02), "ha_frame")
    A(bx(-1.10, -.98, .97, 1.07, -.06, .06, .012), "ha_steel")
    A(W.xlathe([(.045, 0), (.045, .06), (.025, .06), (.025, .16), (.001, .16)], 12).move(rot=(0, 180, 0)), "ha_bright", (-1.02, .66, 0))
    R.own("links", (lx, ly, 0))
    R.own("top", (tx, ty, 0))
    R.own("arms", (-1.02, 1.17, 0))
    h = LINK * .5
    R.own("rods", (lx + h[0], ly + h[1], 0), "links")
    for s in (-1, 1):
        z = s * HITCH["z"]
        a, b = np.array([lx, ly, z]), np.array([lx, ly, z]) + LINK
        R.add(strut(a, b, .030, .062, .008), "ha_steel", part="links")
        for q in (a, b):
            R.add(zc(.050, .045, 14), "ha_steel", tuple(q), part="links")
        R.add(zc(.024, .11, 10), "ha_bright", tuple(b), part="links")
        a2 = np.array([-1.02, 1.17, s * .36])
        R.add(strut(a2, a2 + h, .034, .06, .008), "PAINT", part="arms")
        R.add(zc(.040, .07, 12), "ha_steel", tuple(a2 + h), part="arms")
        a3 = np.array([lx, ly, z]) + h
        R.add(rod(a3, a2 + h, .016, 8), "ha_bright", part="rods")
        R.add(rod(a3 + [.0, .16, -s * .012], a3 + [.0, .40, -s * .031], .027, 9), "ha_steel", part="rods")
        R.add(zc(.036, .06, 12), "ha_steel", tuple(a3), part="rods")
    a, b = np.array([tx, ty, 0]), np.array([tx, ty, 0]) + LINK
    R.add(rod(a, b, .017, 8), "ha_bright", part="top")
    R.add(rod(a + LINK * .24, a + LINK * .76, .029, 10), "ha_red", part="top")
    for q in (a, b):
        R.add(zc(.036, .05, 12), "ha_steel", tuple(q), part="top")
    A(bx(-1.62, -.70, .405, .435, -.04, .04, .006), "ha_steel")                          # drawbar with its pin
    A(bx(-1.62, -1.50, .475, .50, -.04, .04, .006), "ha_steel")
    A(bx(-1.52, -1.48, .43, .48, -.04, .04, .004), "ha_steel")
    A(cyl(.017, .20, None, 10), "ha_bright", (-1.575, .36, 0))
    A(tube([(-1.575, .555, 0), (-1.575, .60, .03), (-1.575, .60, -.03), (-1.575, .555, 0)], .007, 5), "ha_bright")
    R.meta = dict(length=3.95, width=2.08, height=round(top, 2), wheel_r=(rf, rr), wheels=["w0", "w1", "w2", "w3"], steer=["fl", "fr"], driver=hip, steering=dict(part="wheel", at=(-.10, 1.66, 0), tilt=50), step=(.08, .51, -.60), floor=.925,
                  hitch=dict(at=tuple(np.round(np.array([lx, ly, 0]) + LINK, 3).tolist()), half=HITCH["z"], top=(round(tx + LINK[0], 3), round(ty + LINK[1], 3), 0.0), range=(-28, 16), pose="haulers.lift_pose(angle, node, tool)"),
                  drawbar=(-1.575, .45, 0.0), exhaust=(ex, 2.51, ez), **({"door": dict(part="door", hinge=tuple(np.round(R.off["door"], 3).tolist()), open=-72)} if cab else {}))
    return R


def _tractor_cab(R):
    """glass cab: rounded posts, roof with lamps, a left door as a part, wiper, mirrors"""
    A = R.add
    y0, y1 = .93, 2.42
    lo = [(.38, y0, .57), (-.44, y0, .62), (-1.04, 1.16, .60)]
    hi = [(.24, y1, .58), (-.42, y1, .62), (-1.02, y1, .60)]
    pane = lambda q, part=None, mt="ha_glass": R.add(twin(sheet(np.array([[q[0], q[1]], [q[3], q[2]]], float))), mt, part=part, shadow=False)
    for s in (-1, 1):
        Q = lambda p, s=s: (p[0], p[1], s * p[2])
        for a, b in zip(lo, hi):
            A(strut(Q(a), Q(b), .060, .052, .014), "PAINT")
        A(strut(Q(hi[0]), Q(hi[2]), .05, .05, .012), "PAINT")
        A(strut(Q((-.44, 1.02, .62)), Q((-1.04, 1.16, .60)), .05, .05, .012), "PAINT")
        pane([Q(lo[1]), Q(lo[2]), Q(hi[2]), Q(hi[1])])
        if s > 0:
            A(strut(Q(lo[0]), Q(lo[1]), .05, .05, .012), "PAINT")
            pane([Q(lo[0]), Q(lo[1]), Q(hi[1]), Q(hi[0])])
        W.headlamp(R, (.42, 2.45, s * .44), .062, -s * 4, 0, shell="ha_black")
        W.headlamp(R, (-1.20, 2.45, s * .44), .062, 180 + s * 4, 0, shell="ha_black")
        _mirrors(R, np.array([.33, 1.72, s * .62]), s, .72)
    for a, b in ((lo[0], hi[0]), (lo[2], hi[2])):
        n = lambda p, s: (p[0], p[1], s * p[2])
        A(strut(n(a, -1), n(a, 1), .05, .05, .012), "PAINT")
        A(strut(n(b, -1), n(b, 1), .05, .05, .012), "PAINT")
        pane([n(a, -1), n(a, 1), n(b, 1), n(b, -1)])
    A(rod((.36, 2.36, .0), (.375, 1.90, -.26), .009, 6), "ha_black")
    A(bx(.355, .40, 1.60, 1.92, -.275, -.255, .004), "ha_black")
    A(pebble(1.86, .19, 1.42, 7, 36, 12), "PAINT2", (-.39, 2.49, 0))
    A(pebble(1.62, .10, 1.16, 7, 32, 8), "PAINT2", (-.39, 2.585, 0))
    A(bx(-1.12, .30, 2.40, 2.415, -.55, .55, .004), "ha_lining")
    A(cyl(.06, .09, .05, 14), "ha_amber", (-.95, 2.62, -.45))
    # door
    R.own("door", (.36, 1.70, -.60))
    D = lambda m, mt, **k: R.add(m, mt, part="door", **k)
    p = [(.335, .96, -.600), (-.405, .96, -.645), (-.385, 2.385, -.645), (.215, 2.385, -.605)]
    for a, b in zip(p, p[1:] + p[:1]):
        D(strut(a, b, .040, .036, .010), "ha_black")
    D(strut((.335, 1.36, -.601), (-.395, 1.36, -.645), .032, .030, .008), "ha_black")
    pane(p, "door")
    D(bx(-.36, -.24, 1.40, 1.43, -.70, -.675, .008), "wh_chrome")
    for y in (1.10, 2.24):
        R.add(cyl(.022, .10, None, 10), "ha_black", (.36, y - .05, -.605), part="door")
    return 2.64


def tractor(S, at=(0, 0, 0), yaw=0, node=None, color="#2f7d3c", second="#e8d9a4", cab=False):
    """farm tractor, 3.95 m, 2.5 m high at the pipe; second = wheel dishes and trim, cab=True: glass cab with a door. Parts: w0, w1 front (radius .44), w2, w3 rear (.82) spin on z, fl / fr steer on y, wheel rot [-50, -90, a], lid (exhaust flap) rot z 0..60,
    door rot y 0..-72 (cab); links, top, arms, rods = the lift at the back: move them with lift_pose(). Returns hitch (ball ends of the lower links) and drawbar (its pin)"""
    _farm_mats(S)
    R, M = _get(("tractor", bool(cab)), _tractor, bool(cab))
    _put(S, R, at, yaw, node, dict(PAINT=coat(S, color, True), PAINT2=coat(S, second, True)))
    return M


def lift_pose(angle, node="tractor", tool=None):
    """keys for the tractor's lift: angle 16 = right down (a plough 20 cm in the soil), 0 = level, -28 = raised 35 cm; tool = node of the hung-on machine, kept level"""
    out = {f"{node}_{k}": dict(rot=[0, 0, a]) for k, a in (("links", angle), ("top", angle), ("arms", angle), ("rods", -angle))}
    if tool:
        out[tool] = dict(rot=[0, 0, -angle])
    return out


# ---------------------------------------------------------------- 4. farm trailer and plough
def _bale(L=.92, h=.36, d=.46):
    """one pressed bale (hay, twine): straw picture on a block with worn round edges"""
    m = pebble(L, h, d, 12, 28, 12)
    u = m.v[:, 0] + m.v[:, 2] * (np.abs(m.n[:, 0]) > .7)
    m = Mesh(m.v, m.i, m.n, np.stack([u, m.v[:, 1] + m.v[:, 2] * (np.abs(m.n[:, 1]) > .7)], 1))
    tw = [tube([(x, -h / 2 - .002, -d / 2 - .002), (x, h / 2 + .002, -d / 2 - .002), (x, h / 2 + .002, d / 2 + .002), (x, -h / 2 - .002, d / 2 + .002), (x, -h / 2 - .002, -d / 2 - .002)], .006, 4) for x in (-L * .26, L * .26)]
    return m, tw[0] + tw[1]


def _stalks(n, L, r, th=.0035):
    """loose straws, spread flat round the origin; returns [(at, rot, scale)] for many()"""
    return [((r.uniform(-1, 1) * L[0], r.uniform(0, 1) * L[1], r.uniform(-1, 1) * L[2]), tuple(r.uniform((-30, 0, -40), (30, 360, 40))), (r.uniform(.6, 1.3), 1, 1)) for _ in range(n)]


def _crop(R, kind, x0, x1, half, y, wall, part, seed=7):
    """farm goods on the trailer: hay (stacked bales) or crop (a heap of maize cobs)"""
    r = np.random.default_rng(seed)
    if kind == "hay":
        b, tw = _bale()
        P = []
        L, W_ = x1 - x0, half * 2
        for lay in range(5):
            if lay % 2 == 0:
                nx, nz, a = int(L / .94), int(W_ / .47), 0
            else:
                nx, nz, a = int(L / .475), int(W_ / .93), 90
            for i in range(nx):
                for k in range(nz):
                    if lay == 4 and (i in (0, nx - 1) or r.random() < .30):
                        continue
                    P.append((((x0 + x1) / 2 + (i - (nx - 1) / 2) * L / nx, y + .182 + lay * .358, (k - (nz - 1) / 2) * W_ / nz), (r.uniform(-1.5, 1.5), a + r.uniform(-2.5, 2.5) + 180 * int(r.integers(0, 2)), r.uniform(-1.5, 1.5)), (r.uniform(.97, 1.01), r.uniform(.98, 1.03), 1)))
        R.add(many(b, P), "ha_hay", part=part)
        R.add(many(tw, P), "ha_twine", part=part)
        s = bx(-.11, .11, -.003, .003, -.003, .003, 0)
        Q = [(tuple(np.array(P[int(r.integers(len(P)))][0]) + r.uniform(-1, 1, 3) * [.48, .20, .27]), tuple(r.uniform(-70, 70, 3) + [0, r.uniform(0, 360), 0]), r.uniform(.6, 1.2)) for _ in range(420)]
        R.add(many(s, [q for q in Q if q[0][1] > y + .02]), "ha_straw", part=part)
        for x in (x0 + (x1 - x0) * .25, x0 + (x1 - x0) * .75):
            t = y + .358 * 4 + .02
            R.add(tube([(x, y - .10, -half - .05), (x, y + wall, -half - .05), (x, t, -half + .02), (x, t, half - .02), (x, y + wall, half + .05), (x, y - .10, half + .05)], .012, 6), "ha_rope", part=part)
        return y + .358 * 5
    h = _mound(x0 + .02, x1 - .02, half - .02, .46, seed, rough=.02)
    at = (0, y + wall - .10, 0)
    R.add(h, "ha_cob_b", at, part=part)
    c = W.xlathe([(.001, -.105), (.020, -.10), (.031, -.06), (.034, 0), (.029, .05), (.016, .09), (.001, .105)], 7).flat()
    P = [(h.v[k] + [r.uniform(-.04, .04), .018, r.uniform(-.04, .04)], tuple(r.uniform((-15, 0, -28), (15, 360, 28))), r.uniform(.9, 1.35)) for k in r.integers(0, len(h.v), 900) if h.v[k][1] > .01]
    R.add(many(c, P[::2]), "ha_cob_a", at, part=part)
    R.add(many(c, P[1::2]), "ha_cob_b", at, part=part)
    v = np.array([[(-.02 - .10 * t, .022 * math.cos(a) * (1.25 - .7 * t) + .012 * t, .036 * math.sin(a) * (1.2 - .8 * t)) for a in np.linspace(-1.4, 1.4, 5)] for t in np.linspace(0, 1, 4)])
    R.add(many(twin(sheet(v)), [(p, q, s * 1.2) for p, q, s in P[::4]]), "ha_husk", at, part=part)
    return y + wall + .4


CART = dict(eye=2.50, foot=(.30, .42), head=(.24, .94), hinge=(-1.42, .88))


def _farm_trailer(load):
    R = Rig()
    A = R.add
    r, w, x0, x1, half, y = .40, .30, -1.62, 1.62, .95, 1.06
    e = CART["eye"]
    for s in (-1, 1):                                             # chassis and drawbar
        A(bx(-1.50, 1.30, .74, .86, s * .40, s * .47, .010), "PAINT")
        A(strut((1.25, .80, s * .43), (e - .18, .52, s * .05), .07, .10, .012), "PAINT")
        A(bx(-1.50, -1.34, .82, .94, s * .36, s * .50, .015), "PAINT")
        R.part(f"w{0 if s < 0 else 1}", (-.22, r, s * .80))
        _farm_wheel(R, f"w{0 if s < 0 else 1}", r, w, s, False)
        A(bx(-.34, -.10, .47, .76, s * .37, s * .50, .02), "ha_frame")
        A(tube([(-1.40, .80, s * .44), (-1.52, .70, s * .62)], .016, 6), "ha_frame")
        A(bx(-1.55, -1.52, .60, .74, s * .50, s * .84, .012), "ha_black")
        A(cyl(.038, .02, None, 14).move(rot=(0, 0, 90)), "wh_tail", (-1.545, .67, s * .72))
        A(cyl(.028, .02, None, 12).move(rot=(0, 0, 90)), "ha_amber", (-1.545, .67, s * .60))
    A(rod((-.22, r, -.72), (-.22, r, .72), .050, 12), "ha_frame")
    for x in (-1.10, -.40, .56, 1.15):
        A(tube([(x, .80, -.40), (x, .80, .40)], .040, 8), "PAINT")
    A(bx(e - .26, e - .06, .465, .575, -.085, .085, .02), "PAINT")
    A(W.torus(.048, .020, 20, 8).move(rot=(90, 0, 0)), "ha_steel", (e, .458, 0))
    R.own("stand", (e - .42, .60, -.20))                          # jockey stand
    R.add(cyl(.030, .50, None, 10), "ha_steel", (e - .42, .02, -.20), part="stand")
    R.add(cyl(.085, .022, None, 16), "ha_steel", (e - .42, .0, -.20), part="stand")
    A(cyl(.040, .34, None, 12), "PAINT", (e - .42, .36, -.20))
    A(bx(e - .50, e - .36, .50, .62, -.20, -.04, .012), "PAINT")
    A(tube([(e - .42, .70, -.20), (e - .42, .76, -.20), (e - .42, .76, -.32), (e - .42, .70, -.32)], .010, 6), "ha_steel")
    hx, hy = CART["hinge"]
    R.own("tip", (hx, hy, 0))
    _bed(R, x0, x1, half, y, "tip", 9)
    _panels(R, x0, x1, half, y, .42, "tip", True, "PAINT")
    q = W.rpoly([(-half + .03, .012), (half - .03, .012), (half - .03, .55), (-half + .03, .55)], .03, 3)
    R.add(extrude(q, .030).move(rot=(0, 90, 0)), "PAINT", (x1 - .02, y, 0), part="tip")
    for z in (-.55, 0, .55):
        R.add(bx(x1 - .005, x1 + .03, y - .05, y + .53, z - .035, z + .035, .010), "PAINT", part="tip")
    for z in (-.43, .43):
        R.add(bx(hx - .06, hx + .06, .85, .95, z - .03, z + .03, .012), "ha_steel", part="tip")
        A(zc(.030, .20, 12), "ha_bright", (hx, hy, z))
    fx, fy = CART["foot"]                                         # telescopic ram
    ln, L = _ram(CART, 0)
    for s in (-1, 1):                                             # the ram hangs in a cradle under the frame
        A(strut((fx - .16, .78, s * .41), (fx, fy, s * .14), .05, .09, .010), "PAINT")
        A(strut((fx + .16, .78, s * .41), (fx, fy, s * .14), .05, .09, .010), "PAINT")
        A(bx(fx - .06, fx + .06, fy - .06, fy + .06, s * .10, s * .17, .012), "ha_frame")
    A(zc(.030, .34, 12), "ha_bright", (fx, fy, 0))
    R.add(zc(.035, .20, 12), "ha_steel", (*CART["head"], 0), part="tip")
    R.add(bx(CART["head"][0] - .07, CART["head"][0] + .07, CART["head"][1] - .03, y - .16, -.10, .10, .010), "PAINT", part="tip")
    R.own("ram", (fx, fy, 0))
    R.part("ram1", (0, 0, 0), parent="ram")
    R.part("ram2", (0, 0, 0), parent="ram1")
    R.part("ram3", (0, 0, 0), parent="ram2")
    R.part("ram4", (0, 0, 0), parent="ram3")
    R.part("ram5", (0, 0, 0), parent="ram4")
    R.n["ram"] = (R.n["ram"][0], (0, 0, ln), R.n["ram"][2])
    for k in range(STAGES):
        p, q = ("ram" if k == 0 else f"ram{k}"), .068 - .0085 * k
        a = L if k else L * .92
        R.add(cyl(q, a - (.012 if k == STAGES - 1 else .032), None, 16), "ha_bright" if k else "PAINT", (0, 0, 0) if k else (fx, fy, 0), part=p)
        if k < STAGES - 1:
            R.add(cyl(q + .004, .03, None, 16), "ha_steel" if k else "PAINT", (0, a - .055, 0) if k else (fx, fy + a - .055, 0), part=p)
    M = dict(length=round(e + 1.65, 2), width=1.95, height=1.6, wheel_r=r, wheels=["w0", "w1"], eye=(e, .458, 0.0), stand=dict(part="stand", up=.34), tip=dict(part="tip", hinge=(hx, hy, 0.0), range=(0, 48), pose="haulers.cart_pose(angle, node)"),
             gate=dict(part="gate", hinge=tuple(np.round(R.off["gate"], 3).tolist()), open=90), bed=dict(y=y, x=(x0 + .04, x1 - .05), half=half - .05))
    if load:
        R.own("load", (0, y, 0), "tip")
        if load == "sacks":
            _load(R, "sacks", x0 + .06, x1 - .08, half - .06, y, .42, "load")
            M["height"] = 1.95
        elif load in ("hay", "crop"):
            M["height"] = round(_crop(R, load, x0 + .06, x1 - .08, half - (.05 if load == "crop" else .06), y, .42, "load"), 2)
        else:
            raise ValueError("load: hay, sacks, crop or None")
        M["load"] = dict(part="load")
    R.meta = M
    return R


def cart_pose(angle, node="farm_trailer", gate=None):
    """keys for the farm trailer tipped by `angle` degrees (0 to 48): body, ram tubes and the rear flap (gate = its own angle; None: it drops open as the body rises)"""
    ln, L = _ram(CART, angle)
    e = (L - _ram(CART, 0)[1]) / (STAGES - 1)
    out = {f"{node}_tip": dict(rot=[0, 0, angle]), f"{node}_ram": dict(rot=[0, 0, round(ln, 3)]), f"{node}_gate": dict(rot=[0, 0, round(min(120, angle * 8) if gate is None else gate, 2)])}
    for k in range(1, STAGES):
        out[f"{node}_ram{k}"] = dict(pos=[0, round(e, 4), 0])
    return out


def farm_trailer(S, at=(0, 0, 0), yaw=0, node=None, color="#a8402c", second="#e8d9a4", load="hay", tow=None):
    """two-wheel tipping trailer, 4.15 m with its drawbar; load: hay (roped bales), sacks, crop (maize cobs) or None. Parts: w0, w1 spin on z (radius .40), stand pos y 0..+.34, tip rot z 0..48 with gate and ram (move them with cart_pose), load.
    Free: at = ground under the body's middle, standing on its jockey foot. Coupled: tow=<node of a tractor> and a node name: origin under the drawbar pin, foot raised; rot [0, a, 0] bends the pair"""
    _farm_mats(S)
    if tow and not node:
        raise ValueError("a coupled trailer needs a node name")

    def make():
        R = _farm_trailer(load)
        return R.shift((-CART["eye"], 0, 0)) if tow else R
    R, M = _get(("farm_trailer", load, bool(tow)), make)
    _put(S, R, (-1.575, 0, 0) if tow else at, yaw, node, dict(PAINT=coat(S, color, True), PAINT2=coat(S, second, True)), tow)
    if tow:
        S.nodes[node + "_stand"]["at"][1] += .34
        M["origin"] = "under the pin; subtract eye[0] from every x"
    return M


def _plough():
    R = Rig()
    A = R.add
    zh, yl, yt = HITCH["z"], .50, 1.00                            # x = 0 are the ball pins of the lift
    for s in (-1, 1):                                             # headstock
        A(zc(.022, .16, 10), "ha_bright", (0, yl, s * (zh - .01)))
        A(bx(-.07, .05, yl - .07, yl + .10, s * (zh - .095), s * (zh - .068), .008), "PAINT")
        A(strut((-.02, yl + .02, s * (zh - .08)), (-.05, yt + .02, s * .06), .035, .07, .010), "PAINT")
        A(bx(-.08, .045, yt - .06, yt + .06, s * .035, s * .058, .008), "PAINT")
    A(zc(.018, .16, 10), "ha_bright", (0, yt, 0))
    A(bx(-.10, -.02, yl - .045, yl + .045, -zh + .08, zh - .08, .014), "PAINT")
    A(strut((-.06, yt, 0), (-1.45, .80, .02), .045, .05, .010), "PAINT")
    n, sx, sz = 3, .72, .34
    X = [-.42 - k * sx for k in range(n)]
    Z = [-sz + k * sz for k in range(n)]                          # each furrow a step to the right
    d = np.array([-sx, 0, sz]) / math.hypot(sx, sz)
    a, b = np.array([X[0], .76, Z[0]]) - d * .55, np.array([X[-1], .76, Z[-1]]) + d * .42
    A(strut(a, b, .10, .10, .014), "PAINT")
    A(strut((-.06, yl, -zh + .10), tuple(a + d * .10), .06, .07, .010), "PAINT")
    A(strut((-.06, yl, .20), tuple(a + d * .95), .06, .07, .010), "PAINT")
    for k, (x, z) in enumerate(zip(X, Z)):
        # leg: a curved plate from the beam to the frog
        c = W.crv([(x + .03, .78), (x + .06, .55), (x + .02, .34), (x - .06, .20), (x - .10, .10)], 5)
        c2 = [(p[0] - .13 - .05 * (i / len(c)), p[1] + .01) for i, p in enumerate(c)]
        A(extrude([tuple(p) for p in c] + c2[::-1], .034), "PAINT", (0, 0, z))
        A(bx(x - .13, x + .07, .69, .83, z - .062, z + .062, .010), "ha_steel")
        A(nuts([(x + u, .76 + v, z + s * .066) for u in (-.09, .03) for v in (-.04, .04) for s in (1,)], .018, (90, 0, 0)), "ha_bright")
        A(bx(x - .52, x + .02, .0, .11, z - .030, z - .012, .005), "ha_steel")          # landside
        # share and mouldboard: a sheet that starts as a cutting edge and winds over to the right
        u, v = np.linspace(0, 1, 19), np.linspace(0, 1, 12)
        U, V = np.meshgrid(u, v, indexing="ij")
        px = x + .20 - .78 * U - .10 * V * (1 - U) - .16 * V * U + .10 * V ** 2 * (1 - U)
        py = .012 + V * (.40 + .06 * np.sin(PI * U)) * (1 - .10 * U ** 3) + .05 * U ** 2 + .02 * U * V
        pz = z - .012 + .40 * U ** 1.25 * (1 - .30 * V) + .30 * V ** 2.1 * U ** 1.05 - .05 * np.sin(PI * V) * (1 - U) + .02 * V
        g = np.stack([px, py, pz], 2)
        m = sheet(g)
        A(twin(m), "ha_bright")
        for e in (g[:, -1], g[-1], g[0]):
            A(tube(e, .006, 5), "ha_steel")
        sg = g[:, :3] + [0, -.004, .010]
        A(twin(sheet(sg)), "ha_steel")
        A(extrude([(x + .29, .0), (x + .12, .0), (x + .08, .075), (x + .17, .085)], .030), "ha_steel", (0, 0, z - .010))      # point
        A(nuts([tuple(g[i, j] + [0, 0, .006]) for i, j in ((3, 4), (6, 3), (6, 7), (10, 5))], .012, (90, 0, 0)), "ha_steel")
        A(strut((x - .16, .22, z), tuple(g[12, 5]), .025, .035), "PAINT")
        R.own(f"disc{k}", (x + .42, .30, z - .05))                # disc coulter in front of each body
        R.add(W.zlathe([(.001, -.010), (.05, -.010), (.05, -.005), (.17, -.003), (.215, 0), (.17, .003), (.05, .005), (.05, .010), (.001, .010)], 30), "ha_bright", (x + .42, .30, z - .05), part=f"disc{k}")
        R.add(nuts([(x + .42 + math.cos(q) * .035, .30 + math.sin(q) * .035, z - .05 + s * .012) for q in np.arange(4) * PI / 2 for s in (-1, 1)], .008, (90, 0, 0)), "ha_steel", part=f"disc{k}")
        A(cyl(.020, .34, None, 9), "ha_steel", (x + .30, .46, z - .05))
        A(strut((x + .30, .48, z - .078), (x + .42, .30, z - .078), .014, .035), "ha_steel")
        A(bx(x + .25, x + .35, .70, .80, z - .10, z, .010), "ha_steel")
    # depth wheel on its screw, and a rear stand
    wx, wz = X[1] + .30, Z[0] - .44
    R.part("pw", (wx, .24, wz))
    _farm_wheel(R, "pw", .24, .14, -1, False)
    A(tube([(wx, .24, wz + .10), (wx, .58, wz + .10)], .022, 8), "ha_steel")
    A(strut((wx, .60, wz + .10), (X[1] + .12, .76, Z[1] - .12), .05, .06, .010), "PAINT")
    A(cyl(.018, .34, None, 9), "ha_bright", (wx, .56, wz + .10))
    A(tube([(wx - .07, .90, wz + .10), (wx + .07, .90, wz + .10)], .010, 6), "ha_steel")
    R.meta = dict(length=round(.05 - X[-1] + .75, 2), width=round(Z[-1] + .75 - wz + .1, 2), height=1.06, pins=dict(low=(0.0, yl, zh), top=(0.0, yt, 0.0)), wheels=["pw"], wheel_r=.24, discs=[f"disc{k}" for k in range(n)], disc_r=.215, furrows=[(round(x, 3), round(z, 3)) for x, z in zip(X, Z)])
    return R


def plough(S, at=(0, 0, 0), yaw=0, node=None, color="#c0392b", second="#e8d9a4", hang=None):
    """three-furrow plough, 2.7 m, bright curved mouldboards that turn the soil to the right (+z). Free: at = ground under its front pins, standing on its shares. Parts: pw (depth wheel, radius .24) and disc0..2 (radius .215) spin on z.
    On a tractor: hang=<node of the tractor> and a node name; then lift_pose(angle, tractor, this node) lowers it into the soil (16) or raises it (-28)"""
    _farm_mats(S)
    if hang and not node:
        raise ValueError("a hung-on plough needs a node name")

    def make():
        R = _soil(_plough().shift((0, .55, 0))).shift((0, -1.05 if hang else -.55, 0))      # mud only on the lower edges
        R.clean = True
        return R
    R, M = _get(("plough", bool(hang)), make)
    _put(S, R, tuple(LINK.tolist()) if hang else at, yaw, node, dict(PAINT=coat(S, color), PAINT2=coat(S, second)), hang + "_links" if hang else None)
    return M
