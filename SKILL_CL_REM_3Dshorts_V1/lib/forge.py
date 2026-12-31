"""Workshop for the asset packs: plates with real holes, walls with openings, windows, roofs, rails, ladders, stairs, lattice girders, weathered surfaces.

Used by trains, planes, armour, boats, flyers, oldtime, landmarks, hamlet, transit, industry. Metres, y up. Most functions return a Mesh or add to a recorder R (haulers.Rig):
R.add(mesh, material, at, rot, scale, part). Every material name here starts with fg_.
"""
import math

import cv2
import numpy as np

import haulers as H
import tex as T
import wheels as W
from haulers import Rig, box, bx, nuts, pebble, rod, strut, studs, twin, xc, zc
from kit import Mesh, cyl, extrude, lathe, many, sheet, sphere, tube
from snowkit import loft, sring

PI = math.pi


# ---------------------------------------------------------------- painted surfaces
def _streaks(n, seed, w=9, L=260, count=900, spread=.05):
    return T.strokes(n, count, L, w, PI / 2, spread, seed)


def tex_masonry(base="#a79c8c", dark="#5d5650", light="#cfc6b4", n=1024, rows=7, seed=11, moss=.25, joint="#6f665c", rough=1.0):
    """squared stone in courses of uneven height, every stone with its own tone, chipped edges, sunk joints, moss low in the joints"""
    r = np.random.default_rng(seed)
    f = T.noise(n, 6, seed, 5)
    im = np.zeros((n, n, 3), np.float32)
    im[:] = T.rgb(joint) * .8
    hs = r.uniform(.8, 1.25, rows)
    ys = np.r_[0, np.cumsum(hs)] / hs.sum() * n
    g = T.noise(n, 60, seed + 1, 3)
    cols = [T.rgb(base), T.rgb(base) * [1.06, 1.0, .92], T.rgb(base) * [.92, .96, 1.04], T.rgb(light) * .92, T.rgb(base) * .84]
    for a in range(rows):
        y0, y1 = ys[a], ys[a + 1]
        ws = r.uniform(.7, 1.6, max(3, int(rows * .55)))
        xs = np.r_[0, np.cumsum(ws)] / ws.sum() * n + r.uniform(0, n)
        for b in range(len(ws)):
            x0, x1 = xs[b], xs[b + 1]
            c = cols[r.integers(len(cols))] * r.uniform(.86, 1.12)
            j, k = 5, 9
            p = W.rpoly([(x0 + j + r.uniform(0, k) * rough, y0 + j + r.uniform(0, k) * rough), (x1 - j - r.uniform(0, k) * rough, y0 + j + r.uniform(0, k) * rough), (x1 - j - r.uniform(0, k) * rough, y1 - j - r.uniform(0, k) * rough), (x0 + j + r.uniform(0, k) * rough, y1 - j - r.uniform(0, k) * rough)], 12, 3)
            for dx in (0, -n):
                q = p + [dx, 0]
                if q[:, 0].max() < 0 or q[:, 0].min() > n:
                    continue
                m = np.zeros((n, n), np.uint8)
                cv2.fillPoly(m, [np.int32(q * 8)], 255, cv2.LINE_AA, 3)
                m = m.astype(np.float32)[..., None] / 255
                yy = (np.arange(n)[:, None, None] - y0) / (y1 - y0)
                tone = c * (1.10 - .24 * np.clip(yy, 0, 1))
                im = im * (1 - m) + tone * m
    im = im * (.80 + .22 * f + .20 * g)[..., None]
    im = im + 26 * np.clip(T.strokes(n, 1500, 26, 4, .4, 1.4, seed + 3), 0, 1)[..., None] - 22 * np.clip(T.strokes(n, 1100, 22, 4, .4, 1.4, seed + 4), 0, 1)[..., None]
    if moss:
        k = np.clip((T.noise(n, 9, seed + 5, 5) - (1 - moss * .62)) * 5, 0, 1)[..., None] * .8
        im = im * (1 - k) + T.paint("#6f8240", "#42552c", "#9db05c", g) * k
    return T.done(im)


def tex_plaster(base="#eadfca", n=1024, seed=21, worn=.5, under="#a58468"):
    """old lime plaster: soft patches, hair cracks, rain streaks, places where it has fallen off"""
    im = T.rgb(base) * (.90 + .13 * T.noise(n, 5, seed, 5) + .03 * T.noise(n, 60, seed + 1, 2))[..., None]
    st = np.clip(_streaks(n, seed + 2, 12, 320, 260), 0, 1) * np.clip(T.noise(n, 7, seed + 6, 3) * 1.6 - .5, 0, 1)
    im = im * (1 - .16 * worn * st)[..., None]
    k = np.clip((T.noise(n, 7, seed + 3, 6) - (1 - .16 * worn)) * 16, 0, 1)
    rim = np.clip(T.blur(k, 4) * 2 - k * 2, 0, 1)
    u = T.rgb(under) * (.8 + .3 * T.noise(n, 40, seed + 4, 3))[..., None]
    im = im * (1 - k[..., None]) + u * k[..., None] - 46 * rim[..., None]
    im = T.done(im)
    return T.cracks(im, n, int(12 * worn), T.hx(base, .62), seed + 5, 26, 1)


def tex_boards(base="#8a5a3a", n=1024, seed=31, cols=6, worn=.5, bare="#9a8f80", gap=.32):
    """upright painted or tarred boards, one tile = `cols` boards: own tones, flaking low down, dark joints, nail heads"""
    r = np.random.default_rng(seed)
    x = np.arange(n)
    w = n // cols
    k = (x // w) % cols
    tone = r.uniform(.86, 1.12, cols)[k]
    im = T.rgb(base) * (tone[None, :] * (.90 + .16 * T.noise(n, 7, seed, 4)))[..., None]
    g = _streaks(n, seed + 1, 3, 240, 1500, .015)
    im = im * (1 + .13 * g)[..., None]
    if worn:
        f = np.clip((T.noise(n, 12, seed + 2, 5) - (1 - .34 * worn)) * 9, 0, 1) * np.clip(.5 + .8 * np.abs(g), 0, 1)
        im = im * (1 - f[..., None]) + T.rgb(bare) * (.8 + .4 * T.noise(n, 30, seed + 3, 2))[..., None] * f[..., None]
    e = np.abs((x % w) - w / 2) / (w / 2)
    im = im * (1 - np.clip((e - (1 - .035)) / .02, 0, 1) * (1 - gap))[None, :, None]
    im = T.done(im)
    for a in range(cols):
        for y in (int(n * .12), int(n * .62)):
            for d in (.28, .72):
                cv2.circle(im, (int((a + d) * w), y), 4, T.hx(base, .35), -1, cv2.LINE_AA)
    return im


def tex_tiles(base="#a8492f", n=1024, rows=9, cols=9, seed=41, round_=True, moss=.3):
    """roof tiles in rows with round or straight lower edges, each with its own tone; the ridge is at the top of the picture"""
    r = np.random.default_rng(seed)
    im = np.zeros((n, n, 3), np.float32)
    im[:] = T.rgb(base) * .35
    hh, ww = n / rows, n / cols
    for a in range(-1, rows + 1):                                 # lower rows are covered by the row above: paint from the bottom up
        a = rows - 1 - a
        for b in range(-1, cols + 1):
            q = np.random.default_rng(seed + (a % rows) * 97 + (b % cols) * 13)
            c = T.rgb(base) * q.uniform(.76, 1.20) * [q.uniform(.96, 1.05), 1, q.uniform(.92, 1.06)]
            x0, y0 = (b + .5 * (a % 2)) * ww, a * hh
            y1 = y0 + hh * 1.12 + q.uniform(-3, 3)
            p = [(x0 + 3, y0 - 8), (x0 + ww - 3, y0 - 8), (x0 + ww - 3, y1 - (hh * .34 if round_ else 4))]
            if round_:
                t = np.linspace(0, PI, 9)
                p += [(x0 + ww / 2 + math.cos(v) * (ww / 2 - 3), y1 - hh * .34 + math.sin(v) * hh * .34) for v in t]
            else:
                p += [(x0 + ww - 3, y1), (x0 + 3, y1)]
            p = np.array(p)
            cv2.fillPoly(im, [np.int32((p + [3, 6]) * 8)], tuple((T.rgb(base) * .28).tolist()), cv2.LINE_AA, 3)
            cv2.fillPoly(im, [np.int32(p * 8)], tuple(c.tolist()), cv2.LINE_AA, 3)
            cv2.polylines(im, [np.int32((p[3:] - [0, 2]) * 8)], False, tuple(np.minimum(c * 1.35 + 12, 255).tolist()), 2, cv2.LINE_AA, 3)
    im = im * (.84 + .20 * T.noise(n, 6, seed + 1, 5) + .10 * T.noise(n, 70, seed + 2, 2))[..., None]
    if moss:
        k = np.clip((T.noise(n, 10, seed + 3, 5) - (1 - .4 * moss)) * 7, 0, 1)[..., None] * .75
        im = im * (1 - k) + T.paint("#76803f", "#4a5a2a", "#a7ad60", T.noise(n, 50, seed + 4, 2)) * k
    return T.done(im)


def tex_thatch(base="#b0894e", n=1024, seed=51):
    """combed straw: thousands of stalks running down the slope, darker where water lies"""
    im = T.paint(base, "#5f4626", "#dcbc7c", np.clip(.5 + .36 * _streaks(n, seed, 4, 190, 7000, .07) + .30 * (T.noise(n, 8, seed + 1, 4) - .5), 0, 1))
    for k in range(4):
        y = int((k + .5) * n / 4)
        b = np.exp(-((np.arange(n) - y) / 11.) ** 2)[:, None, None]
        im = im * (1 - .34 * b)
    return T.done(im)


def tex_cloth(base="#d8c9a4", n=1024, seed=61, dirt=.4, weave=.10, seams=2):
    """canvas or sailcloth: fine weave, soft folds, sewn seams, stains"""
    y, x = np.mgrid[0:n, 0:n]
    k = .5 + .25 * np.sin(x * PI / 3) + .25 * np.sin(y * PI / 3)
    f = T.noise(n, 5, seed, 5)
    im = T.rgb(base) * (.88 + .16 * f + weave * (k - .5) + .05 * _streaks(n, seed + 1, 16, 380, 160, .12))[..., None]
    d = np.clip(T.noise(n, 7, seed + 2, 5) * 2 - 1.1, 0, 1)[..., None] * dirt
    im = im * (1 - .4 * d) + T.rgb("#7a6242") * .4 * d
    for q in range(seams):
        c = int((q + .5) * n / seams)
        im[:, c - 5:c + 5] *= .80
        im[::9, c - 9:c - 7] *= .6
        im[::9, c + 7:c + 9] *= .6
    return T.done(im)


def tex_stripes(a="#c8352b", b="#f2e8d4", n=512, k=4, seed=71):
    """striped awning cloth, upright stripes"""
    x = (np.arange(n) * k * 2 // n) % 2
    im = np.where(x[None, :, None] == 0, T.rgb(a), T.rgb(b)) * np.ones((n, 1, 1))
    return T.done(im * (.86 + .16 * T.noise(n, 5, seed, 4) + .06 * _streaks(n, seed + 1, 9, 200, 90, .1))[..., None])


def tex_iron(base="#3a3d44", n=1024, seed=81, rust=.4):
    """old painted iron: brushy paint, rust in patches and runs"""
    im = T.rgb(base) * (.84 + .26 * T.noise(n, 7, seed, 5) + .05 * _streaks(n, seed + 1, 8, 160, 700, .3))[..., None]
    f = np.clip((T.noise(n, 10, seed + 2, 6) - (1 - .38 * rust)) * 8, 0, 1)
    f = np.clip(f + np.clip(_streaks(n, seed + 3, 7, 260, 120, .02), 0, 1) * rust * .55, 0, 1)[..., None]
    return T.done(im * (1 - f) + T.paint("#94502a", "#54301d", "#c77f43", T.noise(n, 40, seed + 4, 3)) * f)


def tex_skin(base="#8d9a86", n=1024, seed=91, rivets=True, worn=.3, k=3, camo=None):
    """aircraft or armour sheet: panel lines and rivet rows in a grid of k x k panels, faint oil and rain streaks, worn metal at the joints; camo = a second colour in big soft patches"""
    r = np.random.default_rng(seed)
    b = T.rgb(base).astype(np.float32)
    im = np.ones((n, n, 3), np.float32) * b
    if camo:
        f = T.noise(n, 3, seed + 7, 3)
        s = np.clip((f - .53) * 26 + .5, 0, 1)[..., None]
        im = im * (1 - s) + T.rgb(camo) * s
    im = im * (.92 + .11 * T.noise(n, 6, seed, 4) + .03 * T.noise(n, 80, seed + 1, 2))[..., None]
    im = im * (1 + .05 * T.strokes(n, 420, 200, 8, 0, .06, seed + 2))[..., None]
    p = n // k
    lt = lambda c: tuple(np.clip(np.asarray(c) * 1.22 + 14, 0, 255).tolist())
    for a in range(k):
        for q in range(k):
            t = r.uniform(.95, 1.05)
            im[a * p:(a + 1) * p, q * p:(q + 1) * p] *= t
    for a in range(k):
        for v in ((0, a * p + 3, n, a * p + 3), (a * p + 3, 0, a * p + 3, n)):
            cv2.line(im, v[:2], v[2:], tuple((b * .48).tolist()), 3, cv2.LINE_AA)
            d = (0, 3) if v[1] == v[3] else (3, 0)
            cv2.line(im, (v[0] + d[0], v[1] + d[1]), (v[2] + d[0], v[3] + d[1]), lt(b), 1, cv2.LINE_AA)
        if rivets:
            for c in range(12, n, 26):
                for x, y in ((c, a * p + 17), (a * p + 17, c), (c, a * p - 12), (a * p - 12, c)):
                    cv2.circle(im, (x % n, y % n), 3, tuple((b * .62).tolist()), -1, cv2.LINE_AA)
                    cv2.circle(im, (x % n, (y - 1) % n), 1, lt(b), -1, cv2.LINE_AA)
    for _ in range(int(130 * worn)):                              # bare metal where hands and tools go
        a, c = r.integers(0, k), r.integers(0, n)
        x, y = (c, a * p + r.integers(-5, 10)) if r.random() < .5 else (a * p + r.integers(-5, 10), c)
        s = r.uniform(1.5, 6)
        q = np.array([[x + math.cos(t) * s * r.uniform(.5, 1.5), y + math.sin(t) * s * r.uniform(.4, 1.0)] for t in np.linspace(0, 6.28, 7)[:-1]])
        cv2.fillPoly(im, [np.int32(q * 8)], (176, 180, 184), cv2.LINE_AA, 3)
    return T.done(im)


def tex_camo(base="#6f7148", dark="#454a30", light="#8f8a5e", n=1024, seed=95, mud=.6, tile=4.0, high=.9, stripes=False):
    """matt armour paint, one tile `tile` metres high standing on the ground: big soft patches, scratched edges, rust runs, dried mud low down"""
    r = np.random.default_rng(seed)
    y = (1 - (np.arange(n) + .5) / n)[:, None] * tile
    im = np.ones((n, n, 3), np.float32) * T.rgb(base)
    f = T.noise(n, 3, seed, 3)
    if stripes:
        X, Y = np.meshgrid(np.arange(n), np.arange(n))
        f = .5 + .5 * np.sin((X * .8 + Y * 2.2) * 2 * PI * 2 / n + 5 * T.noise(n, 3, seed + 3, 2))
    for c, o in ((dark, 1), (light, -1)):
        if c:
            s = np.clip(((f - .5) * o - (.13 if not stripes else .22)) * 20, 0, 1)[..., None]
            im = im * (1 - s) + T.rgb(c) * s
    im = im * (.88 + .16 * T.noise(n, 7, seed + 1, 5) + .05 * T.noise(n, 70, seed + 2, 2))[..., None]
    im = im * (1 + .06 * _streaks(n, seed + 4, 7, 170, 500))[..., None]
    q = T.noise(n, 9, seed + 5, 5)
    k = H._ss((high - y + .9 * (q - .5)) / .7) * mud
    k = np.maximum(k, .22 * mud * H._ss((2.4 - y + (q - .5)) / 1.6))[..., None]
    im = im * (1 - k) + T.paint("#8f7452", "#6a533a", "#ad9670", T.noise(n, 24, seed + 6, 3)) * k
    for _ in range(150):
        c = r.integers(0, n, 2)
        s = r.uniform(1, 3.4)
        p = np.array([[c[0] + math.cos(a) * s * r.uniform(.4, 1.8), c[1] + math.sin(a) * s * r.uniform(.4, 1.0)] for a in np.linspace(0, 6.28, 7)[:-1]])
        cv2.fillPoly(im, [np.int32(p * 8)], (74, 52, 40) if r.random() < .5 else (142, 138, 132), cv2.LINE_AA, 3)
    for _ in range(26):
        c, L = r.integers(0, n, 2), int(r.uniform(18, 70))
        o = im.copy()
        cv2.line(o, tuple(int(v) for v in c), (int(c[0]), int(c[1]) + L), (118, 70, 42), int(r.integers(2, 5)), cv2.LINE_AA)
        im = im * .55 + o * .45
    return T.done(im)


# ---------------------------------------------------------------- materials by recipe
def surf(S, name, fn, *a, uv=1.0, rough=.85, metal=0.0, bump=.5, color="#ffffff", **k):
    """a painted surface as a material (once); returns its name"""
    if name not in S.mats:
        S.mat(name, color, T.get(S.texdir, name, fn, *a, **k), uv, rough, metal, bump=bump)
    return name


def stone(S, base="#a79c8c", uv=1.9, rows=7, moss=.25, name=None):
    return surf(S, name or f"fg_stone_{base[1:]}_{rows}_{int(moss * 100)}", tex_masonry, base, *_tones(base), 1024, rows, 11, moss, uv=uv, rough=.93, bump=.85)


def plaster(S, base="#eadfca", worn=.5):
    return surf(S, f"fg_plaster_{base[1:]}_{int(worn * 100)}", tex_plaster, base, 1024, 21, worn, uv=3.2, rough=.95, bump=.35)


def boards(S, base="#8a5a3a", worn=.5, uv=1.1, gap=.32):
    return surf(S, f"fg_boards_{base[1:]}_{int(worn * 100)}", tex_boards, base, 1024, 31, 6, worn, "#9a8f80", gap, uv=uv, rough=.86, bump=.6)


def tiles(S, base="#a8492f", uv=1.9, round_=True, moss=.3):
    return surf(S, f"fg_tiles_{base[1:]}_{int(round_)}_{int(moss * 100)}", tex_tiles, base, 1024, 9, 9, 41, round_, moss, uv=uv, rough=.86, bump=.8)


def thatch(S, base="#b0894e"):
    return surf(S, f"fg_thatch_{base[1:]}", tex_thatch, base, uv=1.6, rough=.97, bump=.9)


def cloth(S, base="#d8c9a4", dirt=.4, leafy=True):
    n = f"fg_cloth_{base[1:]}_{int(dirt * 100)}"
    surf(S, n, tex_cloth, base, 1024, 61, dirt, uv=1.6, rough=.95, bump=.3)
    S.mats[n]["leafy"] = leafy
    return n


def awning(S, a="#c8352b", b="#f2e8d4"):
    n = f"fg_awning_{a[1:]}_{b[1:]}"
    surf(S, n, tex_stripes, a, b, uv=1.2, rough=.93, bump=.15)
    S.mats[n]["leafy"] = True
    return n


def iron(S, base="#3a3d44", rust=.4):
    return surf(S, f"fg_iron_{base[1:]}_{int(rust * 100)}", tex_iron, base, 1024, 81, rust, uv=1.3, rough=.58, metal=.25, bump=.3)


def timber(S, base="#7d5a3a"):
    return surf(S, f"fg_timber_{base[1:]}", T.planks, base, 1024, 5, 215, "#2f2118", uv=.9, rough=.9, bump=.6)


def bricks(S, base="#a5533f", mortar="#cbb9a0", uv=1.5):
    return surf(S, f"fg_brick_{base[1:]}", T.bricks, base, mortar, 1024, 14, 4, uv=uv, rough=.9, bump=.6)


def plain(S, name, color, rough=.6, metal=0.0, **k):
    n = "fg_" + name
    if n not in S.mats:
        S.mat(n, color, rough=rough, metal=metal, **k)
    return n


def basics(S):
    """glass, dark inside, lit window, brass and so on, shared by all packs that use this workshop"""
    H.mats(S)
    if "fg_glass" in S.mats:
        return
    S.mat("fg_glass", "#a9cbd8", rough=.05, metal=.1, alpha=.30)
    S.mat("fg_pane", "#5f7f92", rough=.06, metal=.45)              # window glass of a building: dark, mirrors the sky
    S.mat("fg_lit", "#ffce7a", rough=.4, emit=1.1)
    S.mat("fg_lens", "#fff3d2", rough=.2, emit=1.6)
    S.mat("fg_redlamp", "#ff4a34", rough=.3, emit=1.2)
    S.mat("fg_greenlamp", "#46e08a", rough=.3, emit=1.2)
    S.mat("fg_dark", "#1d1a20", rough=.95)
    S.mat("fg_brass", "#d9a441", rough=.24, metal=.75)
    S.mat("fg_copper", "#c06a3c", rough=.30, metal=.7)
    S.mat("fg_white", "#efe9dc", rough=.6)
    S.mat("fg_red", "#b8322a", rough=.45)
    S.mat("fg_rope", "#c0a26c", rough=.95)
    S.mat("fg_leather", "#7a4a2c", rough=.7)
    S.mat("fg_straw", "#dcbc6e", rough=.95)
    S.mat("fg_rubber", "#26242a", rough=.88)
    S.mat("fg_steel", "#aeb6be", rough=.3, metal=.7)


def _tones(base):
    b = T.rgb(base)
    h = lambda c: "#%02x%02x%02x" % tuple(int(np.clip(v, 0, 255)) for v in c)
    return h(b * .55), h(b * 1.22 + 8)


# ---------------------------------------------------------------- plates with holes
def _area(p):
    return .5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def _ears(P):
    """triangles of a counter-clockwise outline that may touch itself along bridges"""
    idx, out = list(range(len(P))), []
    guard = 0
    while len(idx) > 3 and guard < 20000:
        guard += 1
        q = P[idx]
        a, b, c = np.roll(q, 1, 0), q, np.roll(q, -1, 0)
        cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        L = np.maximum(np.hypot(*(c - a).T), 1e-9)
        order = np.argsort(-cr / L ** 2)
        done = False
        for k in order:
            if cr[k] <= 1e-13:
                break
            A, B, C = a[k], b[k], c[k]
            f = lambda u, v: (v[0] - u[0]) * (q[:, 1] - u[1]) - (v[1] - u[1]) * (q[:, 0] - u[0])
            ins = (f(A, B) > 1e-10) & (f(B, C) > 1e-10) & (f(C, A) > 1e-10)
            if ins.any():
                continue
            n = len(idx)
            out.append([idx[k - 1], idx[k], idx[(k + 1) % n]])
            idx.pop(k)
            done = True
            break
        if not done:                                              # only flat corners are left: drop one
            idx.pop(int(np.argmin(np.abs(cr))))
    if len(idx) == 3:
        out.append(idx)
    return out


def holed(outer, holes=(), th=.05):
    """a plate with thickness th (along z, centred) with the outline outer = [(x, y), ...] and real holes; the walls of the holes are there too"""
    O = np.asarray(outer, float)
    O = O if _area(O) > 0 else O[::-1]
    Hs = [np.asarray(h, float) for h in holes]
    Hs = [h if _area(h) < 0 else h[::-1] for h in Hs]
    P = O.copy()
    for h in sorted(Hs, key=lambda q: -q[:, 0].max()):            # cut a bridge from each hole to the outline
        k = int(np.argmax(h[:, 0]))
        p = h[k]
        best = None
        for j in range(len(P)):                                   # nearest outline point that sees it
            d = P[j] - p
            if d[0] < -1e-9:
                continue
            a, b = P, np.roll(P, -1, 0)
            r, s = d, b - a
            den = r[0] * s[:, 1] - r[1] * s[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((a[:, 0] - p[0]) * s[:, 1] - (a[:, 1] - p[1]) * s[:, 0]) / den
                u = ((a[:, 0] - p[0]) * r[1] - (a[:, 1] - p[1]) * r[0]) / den
            if np.any((np.abs(den) > 1e-12) & (t > 1e-6) & (t < 1 - 1e-6) & (u > -1e-6) & (u < 1 + 1e-6)):
                continue
            L = d @ d
            if best is None or L < best[0]:
                best = (L, j)
        j = best[1] if best else int(np.argmax(P[:, 0]))
        P = np.vstack([P[:j + 1], h[k:], h[:k + 1], P[j:]])
    I = np.array(_ears(P))
    n = len(P)
    f = Mesh(np.c_[P, np.full(n, th / 2)], I, np.tile([0, 0, 1.], (n, 1)), P)
    b = Mesh(np.c_[P, np.full(n, -th / 2)], I[:, ::-1], np.tile([0, 0, -1.], (n, 1)), P)
    m = f + b
    for q in [O] + Hs:
        r = np.roll(q, -1, 0)
        d = r - q
        L = np.hypot(*d.T)
        N = np.c_[d[:, 1], -d[:, 0], np.zeros(len(q))] / np.maximum(L, 1e-9)[:, None]
        V = np.stack([np.c_[q, np.full(len(q), -th / 2)], np.c_[r, np.full(len(q), -th / 2)], np.c_[r, np.full(len(q), th / 2)], np.c_[q, np.full(len(q), th / 2)]], 1).reshape(-1, 3)
        s = np.r_[0, np.cumsum(L)]
        U = np.stack([np.c_[s[:-1], np.zeros(len(q))], np.c_[s[1:], np.zeros(len(q))], np.c_[s[1:], np.full(len(q), th)], np.c_[s[:-1], np.full(len(q), th)]], 1).reshape(-1, 2)
        k = np.arange(len(q))[:, None] * 4
        m = m + Mesh(V, np.vstack([k + [0, 1, 2], k + [0, 2, 3]]), np.repeat(N, 4, 0), U)
    return m


def rect(x0, x1, y0, y1, r=0.0, n=4):
    p = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return W.rpoly(p, r, n) if r else np.array(p, float)


def arched(x0, x1, y0, y1, n=10, rise=None):
    """outline of an opening with an arched head: y1 = top of the arch; rise = height of the arch (half round by default), pointed when rise is more than half the width"""
    c, w = (x0 + x1) / 2, (x1 - x0) / 2
    h = w if rise is None else rise
    if h <= w * 1.001:
        a = np.linspace(0, PI, n + 1)
        top = np.c_[c + w * np.cos(a), y1 - h + h * np.sin(a)]
    else:                                                         # two arcs meet in a point
        R = (w * w + h * h) / (2 * w)
        a = np.linspace(0, math.asin(min(1, h / R)), n // 2 + 1)
        rt = np.c_[x1 - R + R * np.cos(a), y1 - h + R * np.sin(a)]
        top = np.vstack([rt, np.c_[2 * c - rt[::-1, 0], rt[::-1, 1]][1:]])
    return np.vstack([[(x0, y0), (x1, y0)], top])


def ring(p, r=.02, seg=6):
    """a bead along a closed outline lying in the x-y plane (trim round a hole)"""
    p = np.asarray(p, float)
    if p.shape[1] == 2:
        p = np.c_[p, np.zeros(len(p))]
    return tube(np.vstack([p, p[:2]]), r, seg, caps=False)


# ---------------------------------------------------------------- placing on walls
def on_wall(m, at, yaw=0):
    """a mesh made in the x-y plane (front = +z) turned by yaw and set at a point"""
    return m.move(at, (0, yaw, 0))


class Wall:
    """a frame on a wall: its x runs along the wall, z points outwards. w.add(mesh, mat) puts a piece made in that frame into the recorder"""

    def __init__(s, R, at, yaw=0, part=None):
        s.R, s.at, s.yaw, s.part = R, tuple(at), yaw, part

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, part=None, shadow=True):
        q = m.move(at, rot, scale) if any(np.ravel(at)) or any(np.ravel(rot)) or np.any(np.asarray(scale) != 1.0) else m
        s.R.add(q.move(s.at, (0, s.yaw, 0)), mat, part=part or s.part, shadow=shadow)

    def world(s, p):
        a = math.radians(s.yaw)
        p = np.asarray(p, float)
        return np.array([s.at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), s.at[1] + p[1], s.at[2] - p[0] * math.sin(a) + p[2] * math.cos(a)])


def window(w, x, y, W_, H_, th=.3, frame="fg_white", glass="fg_pane", panes=(2, 3), arch=None, sill=None, trim=None, shutters=None, deep=.12, bar=.030, fr=.055, inside=True, lintel=None, open_=0):
    """a real window in a wall frame w (class Wall): x = middle, y = foot, reveal `deep` metres behind the face. panes = (across, up). sill, trim, lintel, shutters = materials or None.
    Returns the outline of the opening to cut from the wall"""
    x0, x1 = x - W_ / 2, x + W_ / 2
    out = arched(x0, x1, y, y + H_, 10, arch) if arch else rect(x0, x1, y, y + H_)
    inn = arched(x0 + fr, x1 - fr, y + fr, y + H_ - fr, 10, max(.01, arch - fr * .3)) if arch else rect(x0 + fr, x1 - fr, y + fr, y + H_ - fr)
    w.add(holed(out, [inn], .06), frame, (0, 0, -deep))
    w.add(holed(out, (), .004), glass, (0, 0, -deep - .012), shadow=False)
    top = y + H_ - (arch * .35 if arch else 0)
    for k in range(1, panes[0]):
        q = x0 + k * W_ / panes[0]
        w.add(bx(q - bar / 2, q + bar / 2, y + fr, y + H_ - fr - (0 if not arch else abs(q - x) / (W_ / 2) * arch * .9), -deep - .012, -deep + .022, .004), frame)
    for k in range(1, panes[1]):
        q = y + k * (H_ if not arch else H_ - arch) / panes[1]
        w.add(bx(x0 + fr, x1 - fr, q - bar / 2, q + bar / 2, -deep - .012, -deep + .020, .004), frame)
    if sill:
        w.add(bx(x0 - .08, x1 + .08, y - .09, y, -deep - .02, .09, .015), sill)
    if trim:
        if arch:
            o2 = arched(x0 - .12, x1 + .12, y, y + H_ + .12, 12, arch + .12 * (arch / (W_ / 2)))
            q = holed(o2, [], .05)
            i2 = out
            pts = np.vstack([o2[1:], [o2[0]], [i2[0]], i2[:0:-1]])
            w.add(holed(pts, (), .06), trim, (0, 0, .02))
        else:
            for a, b, c, d in ((x0 - .12, x0, y, y + H_), (x1, x1 + .12, y, y + H_), (x0 - .16, x1 + .16, y + H_, y + H_ + .16)):
                w.add(bx(a, b, c, d, -.02, .045, .012), trim)
    if lintel:
        w.add(bx(x0 - .18, x1 + .18, y + H_, y + H_ + .20, -.05, .03, .02), lintel)
    if shutters:
        for s in (-1, 1):
            c = x + s * (W_ / 2 + W_ / 4 + .03)
            w.add(bx(c - W_ / 4, c + W_ / 4, y, top, .012, .045, .008), shutters)
            n = max(4, int((top - y) / .09))
            for k in range(n):
                q = y + (k + .5) * (top - y) / n
                w.add(box(W_ / 2 - .10, .012, .05, .003, False).move((c, q, .055), (28, 0, 0)), shutters)
    if inside and glass == "fg_pane":
        pass
    return out


def door(w, x, y, W_, H_, mat, frame="fg_white", part=None, arch=None, deep=.10, panels=2, boards_=False, knob="fg_brass", lite=None, straps=None, hinge=-1):
    """a door in a wall frame w: a frame, a leaf with panels (or boards with iron straps), a knob. part = a part name: the leaf then turns on y about its edge (hinge -1 left, 1 right). Returns the opening"""
    x0, x1 = x - W_ / 2, x + W_ / 2
    out = arched(x0, x1, y, y + H_, 10, arch) if arch else rect(x0, x1, y, y + H_)
    f = .07
    inn = arched(x0 + f, x1 - f, y, y + H_ - f, 10, max(.01, arch - f * .5)) if arch else rect(x0 + f, x1 - f, y, y + H_ - f)
    pts = np.vstack([out[1:], [out[0]], [inn[0]], inn[:0:-1]])
    w.add(holed(pts, (), .14), frame, (0, 0, -deep + .02))
    R = w.R
    if part:
        h = w.world((x0 + f if hinge < 0 else x1 - f, 0, -deep))
        R.own(part, tuple(h))
    leaf = lambda m, mt: w.add(m, mt, part=part)
    q = arched(x0 + f + .008, x1 - f - .008, y + .015, y + H_ - f - .01, 10, max(.01, arch - f * .5)) if arch else rect(x0 + f + .008, x1 - f - .008, y + .015, y + H_ - f - .01)
    holes = []
    if lite:
        lx, ly0, ly1 = lite
        holes = [rect(x - lx / 2, x + lx / 2, y + ly0, y + ly1)]
        leaf(holed(rect(x - lx / 2 - .01, x + lx / 2 + .01, y + ly0 - .01, y + ly1 + .01), (), .006).move((0, 0, -deep)), "fg_pane")
        leaf(ring(holes[0], .014).move((0, 0, -deep + .028)), frame)
    leaf(holed(q, holes, .05).move((0, 0, -deep)), mat)
    wi = W_ - 2 * f
    if boards_:
        n = max(3, int(wi / .16))
        for k in range(1, n):
            xx = x0 + f + k * wi / n
            leaf(bx(xx - .006, xx + .006, y + .05, y + H_ - f - (arch or 0) * .5 - .05, -deep + .022, -deep + .029, .001), "ha_gap")
        for yy in (y + .28, y + H_ - (arch or 0) - .42):
            leaf(bx(x0 + f + .02, x1 - f - .06, yy, yy + .075, -deep + .024, -deep + .040, .006), straps or "ha_frame")
            leaf(nuts([(x0 + f + .08 + j * (wi - .2) / 4, yy + .037, -deep + .04) for j in range(5)], .014), straps or "ha_frame")
    elif panels:
        hh = (H_ - f - (arch or 0) * .6 - .30 - (0 if not lite else (lite[2] - lite[1]) + .16)) / panels
        for k in range(panels):
            yy = y + .16 + k * (hh + .10)
            for s in (-1, 1):
                a, b = (x + s * .05, x + s * (wi / 2 - .11))
                leaf(bx(min(a, b), max(a, b), yy, yy + hh, -deep + .02, -deep + .037, .014), mat)
    leaf(sphere(.034, 12, 8).move((x - hinge * (wi / 2 - .09), y + 1.0, -deep + .07)), knob)
    leaf(zc(.012, .06, 8).move((x - hinge * (wi / 2 - .09), y + 1.0, -deep + .04)), knob)
    return out


# ---------------------------------------------------------------- roofs
def slope(x0, x1, eave, ridge, th=.10):
    """one roof slope as a thick slab between x0 and x1: eave = (y, z), ridge = (y, z); the picture runs down the slope"""
    e, r = np.asarray(eave, float), np.asarray(ridge, float)
    d = r - e
    L = np.hypot(*d)
    m = box(x1 - x0, th, L, .012, False)
    a = math.degrees(math.atan2(d[0], -d[1])) if d[1] < 0 else math.degrees(math.atan2(d[0], d[1]))
    mid = (e + r) / 2
    m = m.move(((x0 + x1) / 2, mid[0], mid[1]), (a if d[1] < 0 else -a, 0, 0))
    top = np.abs(m.n[:, 0]) < .5
    s = (m.v[:, 1] - e[0]) * d[0] + (m.v[:, 2] - e[1]) * d[1]
    m.uv = np.where(top[:, None], np.c_[m.v[:, 0], s / L], m.uv)
    return m


def gable(R, x0, x1, z0, z1, y, rise, mat, th=.10, over=(.35, .40), ridge=None, fascia="fg_white", part=None, sag=0.0):
    """pitched roof with its ridge along x over the walls x0..x1, z0..z1 whose top is y; over = (at the gables, at the eaves)"""
    zc_ = (z0 + z1) / 2
    hw = (z1 - z0) / 2
    k = rise / hw
    A = lambda m, mt: R.add(m, mt, part=part)
    for s in (-1, 1):
        A(slope(x0 - over[0], x1 + over[0], (y - over[1] * k + th * .5, zc_ + s * (hw + over[1])), (y + rise + th * .5, zc_ + s * .02), th), mat)
        if fascia:
            for x in (x0 - over[0] - .02, x1 + over[0] + .02):
                A(strut((x, y - over[1] * k + th * .2, zc_ + s * (hw + over[1])), (x, y + rise + th * .2, zc_), .035, th * 1.9), fascia)
            A(bx(x0 - over[0], x1 + over[0], y - over[1] * k - th * .55, y - over[1] * k + th * .55, zc_ + s * (hw + over[1]) - .02, zc_ + s * (hw + over[1]) + .02, .006), fascia)
    if ridge:
        n = max(3, int((x1 - x0 + 2 * over[0]) / .34))
        L = (x1 - x0 + 2 * over[0]) / n
        A(many(xc(.10, L * 1.08, 10), [((x0 - over[0] + (i + .5) * L, y + rise + th * .72, zc_), (0, 0, 1.6 * (-1) ** i), 1.0) for i in range(n)]), ridge)


def gable_wall(R, x, z0, z1, y0, y, rise, th, mat, holes=(), out=1, part=None):
    """end wall under a gable: stands across x, from y0 to y with the triangle on top; holes are outlines in (z from the middle, y)"""
    hw = (z1 - z0) / 2
    p = [(-hw, y0), (hw, y0), (hw, y), (0, y + rise), (-hw, y)]
    m = holed(p, holes, th)
    R.add(m.move((x, 0, (z0 + z1) / 2), (0, 90 * out, 0)), mat, part=part)


def hip(R, x0, x1, z0, z1, y, rise, mat, over=.4, th=.10, part=None, ridge=None, conc=0.0):
    """roof with four slopes (a pyramid when the plan is square); conc > 0 bends the slopes up at the eaves like an old eastern roof"""
    w, d = x1 - x0 + 2 * over, z1 - z0 + 2 * over
    c = np.array([(x0 + x1) / 2, (z0 + z1) / 2])
    e = min(w, d) / 2
    k = rise / (min(x1 - x0, z1 - z0) / 2)
    n = 9 if conc else 2
    rows = []
    for t in np.linspace(0, 1, n):
        a, b = w / 2 - e * t * .999, d / 2 - e * t * .999
        h = (y - over * k * (1 - conc)) + (y + rise - (y - over * k * (1 - conc))) * (t + conc * (t ** 2 - t))
        rows.append((a, b, h))
    for q in range(4):
        G = []
        for a, b, h in rows:
            p = [(-a, b), (a, b), (a, -b), (-a, -b)]
            u, v = np.array(p[q]), np.array(p[(q + 1) % 4])
            m_ = 9 if conc else 2
            line = []
            for s in np.linspace(0, 1, m_):
                lift = conc * .55 * (abs(2 * s - 1) ** 4) * max(0, 1 - (h - rows[0][2]) / max(rise, .1) * 2.2) if conc else 0
                xz = u + (v - u) * s
                line.append((c[0] + xz[0], h + lift, c[1] + xz[1]))
            G.append(line)
        m = sheet(np.array(G))
        L = np.linalg.norm(np.array(G)[0, 0] - np.array(G)[0, -1])
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(G)[:, len(G[0]) // 2], axis=0), axis=1))]
        m.uv = np.stack([np.array([np.linalg.norm(np.array(g) - np.array(g).mean(0), axis=1) * np.sign(np.arange(len(g)) - (len(g) - 1) / 2) for g in G]), np.repeat(sl[:, None], len(G[0]), 1)], 2).reshape(-1, 2)
        m = m.outward((c[0], y - 5, c[1]))
        R.add(m, mat, part=part)
        R.add(Mesh(m.v - [0, th, 0], m.i[:, ::-1], -m.n, m.uv), "ha_deck", part=part)
        E = np.array(G)[0]
        g = np.stack([E - [0, th, 0], E])
        R.add(sheet(g).outward((c[0], y, c[1])), mat, part=part)
        if ridge:
            R.add(tube(np.array(G)[:, 0] + [0, .03, 0], .07 if conc else .06, 7), ridge, part=part)
    if ridge and abs(w - d) > .1:
        a, b, h = rows[-1]
        R.add(tube([(c[0] - a, h + .03, c[1] - b), (c[0] + a, h + .03, c[1] + b)], .07, 7), ridge, part=part)


# ---------------------------------------------------------------- rails, ladders, stairs, lattice
def railing(R, path, mat, h=1.0, r=.02, step=1.2, bars=1, part=None, feet=True):
    """hand rail along points (x, y, z): posts every `step` metres, `bars` lower rails"""
    p = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(1, int(round(s[-1] / step)))
    q = np.stack([np.interp(np.linspace(0, s[-1], n + 1), s, p[:, k]) for k in range(3)], 1)
    R.add(tube(p + [0, h, 0], r, 6), mat, part=part)
    for b in range(1, bars + 1):
        R.add(tube(p + [0, h * b / (bars + 1), 0], r * .7, 5), mat, part=part)
    R.add(many(cyl(r * .95, h, None, 6), [(tuple(v), (0, 0, 0), 1.0) for v in q]), mat, part=part)
    if feet:
        R.add(many(cyl(r * 2.2, .02, None, 8), [(tuple(v), (0, 0, 0), 1.0) for v in q]), mat, part=part)
    R.add(many(sphere(r * 1.7, 7, 5), [(tuple(v + [0, h, 0]), (0, 0, 0), 1.0) for v in q]), mat, part=part)


def ladder(R, a, b, w=.42, r=.018, mat="ha_steel", side=(0, 0, 1), step=.28, part=None):
    """ladder from a to b; side = direction of its rungs"""
    a, b, s = np.asarray(a, float), np.asarray(b, float), np.asarray(side, float) * w / 2
    for k in (-1, 1):
        R.add(rod(a + s * k, b + s * k, r, 6), mat, part=part)
    n = max(2, int(np.linalg.norm(b - a) / step))
    t = (np.arange(n) + .5) / n
    d = side
    rot = (90, math.degrees(math.atan2(d[0], d[2])), 0)
    R.add(many(cyl(r * .8, w, None, 6).move((0, -w / 2, 0)), [(tuple(a + (b - a) * q), rot, 1.0) for q in t]), mat, part=part)


def stairs(R, a, w, n, rise, run, mat, side=1, d=(0, 1), th=None, part=None):
    """n solid steps going up from a = (x, y, z) in the ground direction d = (dx, dz)"""
    dx, dz = np.asarray(d, float) / np.hypot(*d)
    yaw = math.degrees(math.atan2(dx, dz))
    for k in range(n):
        h = (k + 1) * rise if th is None else th
        y = a[1] + (k + 1) * rise - h
        c = np.array([a[0] + dx * run * (k + .5), y, a[2] + dz * run * (k + .5)])
        R.add(box(w, h, run + .02, .018), mat, tuple(c), (0, yaw, 0), part=part)


def lattice(a, b, w0, w1=None, n=8, r=.03, brace=.6, seg=4, up=(0, 0, 1)):
    """square lattice mast from a to b: four legs, rings and crossed braces; w0, w1 = width at the ends"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w1 = w0 if w1 is None else w1
    d = (b - a) / np.linalg.norm(b - a)
    u = np.asarray(up, float) - d * (np.asarray(up, float) @ d)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    P = []
    for t in np.linspace(0, 1, n + 1):
        c, w = a + (b - a) * t, (w0 + (w1 - w0) * t) / 2
        P.append([c + (u * i + v * j) * w for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    P = np.array(P)
    out = [tube(P[:, k], np.linspace(r, r * (.55 + .45 * w1 / max(w0, 1e-6)), n + 1), seg) for k in range(4)]
    for i in range(n):
        for k in range(4):
            j = (k + 1) % 4
            rr = r * brace * (1 - .4 * i / n)
            out.append(tube([P[i, k], P[i, j]], rr, seg, caps=False))
            out.append(tube([P[i, k], P[i + 1, j]] if (i + k) % 2 else [P[i, j], P[i + 1, k]], rr, seg, caps=False))
    for k in range(4):
        out.append(tube([P[n, k], P[n, (k + 1) % 4]], r * brace * .7, seg, caps=False))
    return W.join(out)


def beam(a, b, h, w, t=.018):
    """rolled steel beam (I section) from a to b, h high, w wide"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    m = box(L, t, w, .003, False).move((0, h / 2 - t / 2, 0)) + box(L, t, w, .003, False).move((0, -h / 2 + t / 2, 0)) + box(L, h - 2 * t, t * .8, 0, False)
    d = b - a
    return W.turn(m, (a + b) / 2, d, (0, 1, 0) if abs(d[1]) < .95 * L else (1, 0, 0))


def cloth_sheet(P, mat_two=False):
    """surface through a grid of points; mat_two adds the back for materials that are not leafy"""
    m = sheet(np.asarray(P, float))
    return twin(m) if mat_two else m


def rope(a, b, drop=.2, r=.015, n=12, seg=5):
    from kit import sag
    return tube(sag(a, b, drop, n), r, seg)


def crown(path, half, mat, R, th=.02, part=None):
    """a flat bar bent along a path of (x, y) points, `half` metres to each side of z = 0"""
    for m in W.strip(path, half, .004, th, .006):
        R.add(m, mat, part=part)


def rows(n, a, b):
    """n places spread evenly between a and b, with half a step free at the ends"""
    return a + (np.arange(n) + .5) * (b - a) / n


# ---------------------------------------------------------------- setting down
_KEEP = {}


def keep(key, fn, *a, **k):
    """builds a recorded thing once per run"""
    if key not in _KEEP:
        _KEEP[key] = fn(*a, **k)
    return _KEEP[key]


def put(S, R, at, yaw=0, node=None, paints=None, parent=None):
    at = (at[0], at[1] if len(at) == 3 else 0.0, at[-1])
    W.put(S, R, at, yaw, node, paints)
    if node and parent:
        S.nodes[node]["parent"] = parent


def meta(R):
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in getattr(R, "meta", {}).items()}


def ground_uv(R, mats=("PAINT", "PAINT2", "BODY")):
    """lays the painted picture on the listed materials so that its lower edge is the ground (see haulers._soil)"""
    s0 = H.SOILED
    try:
        H.SOILED = tuple(mats)
        return H._soil(R)
    finally:
        H.SOILED = s0
