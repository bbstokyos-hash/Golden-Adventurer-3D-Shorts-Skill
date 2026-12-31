"""Cars and light vehicles of today and of the 1940s: saloon, family 4x4, sports coupe, delivery van, open off-road car, formal car, motorbike, scooter, sidecar.

`at` is the ground point under the middle, `yaw` turns, the nose points to +x, the driver sits on the left (-z).
Each body is one rounded solid (kit and tools of wheels.py) whose skin is cut into real pieces: doors with their own thickness and lining, window panes,
lamps set into the corners, bonnet and boot joints. Doors hang on their front edge and open; behind them are sills, seats, dashboard and carpet.
"""
import hashlib
import math
import os
import pickle
import numpy as np
from scipy import ndimage
import cv2
from scipy.interpolate import PchipInterpolator as Pc
import tex as T
import wheels as W
from kit import Mesh, box, cyl, lathe, sphere, sheet, tube, extrude, many, trs
from wheels import Prof, Rec, Solid, crv, rpoly, smin, rmax, rbox, ell, worm, shift, inside, loop, fine, dense, torus, zlathe, xlathe

PI = math.pi


# ---------------------------------------------------------------- materials
def mats(S):
    """every material of this module; safe to call more than once"""
    W.mats(S)
    if "mo_black" in S.mats:
        return
    for n, c, r, m in (("mo_black", "#23232a", .62, 0), ("mo_gloss", "#16161c", .14, .1), ("mo_seal", "#1c1b21", .85, 0), ("mo_trim", "#3b3d47", .72, 0), ("mo_trim_lt", "#a8a49b", .80, 0),
                       ("mo_seat", "#54565f", .80, 0), ("mo_seat_b", "#c9bda6", .78, 0), ("mo_lining", "#d5d3cc", .92, 0), ("mo_carpet", "#34343c", .97, 0), ("mo_alloy", "#cfd5de", .26, .7), ("mo_alloy_dk", "#4a4e58", .32, .6),
                       ("mo_cut", "#e9eef5", .18, .8), ("mo_brake", "#8f959e", .34, .6), ("mo_caliper", "#c8322b", .35, 0), ("mo_tyre", "#26252a", .86, 0), ("mo_chrome", "#e6ecf4", .10, .95),
                       ("mo_bowl", "#7d8590", .22, .7), ("mo_bowl_dk", "#2c3038", .25, .5), ("mo_eye", "#dcecf8", .06, .3), ("mo_drl", "#f4f8ff", .20, 0), ("mo_red", "#c8141f", .16, 0), ("mo_red_hi", "#ff3a34", .18, 0),
                       ("mo_amber", "#ff9a2a", .16, 0), ("mo_white", "#f3f2ec", .30, 0), ("mo_ink", "#1d1f27", .35, 0), ("mo_band", "#2456a8", .20, .05), ("mo_steel", "#8d97a5", .40, .4), ("mo_iron", "#3a3a42", .55, .4),
                       ("mo_belt", "#2d2e36", .85, 0), ("mo_card", "#b98d58", .88, 0), ("mo_card_b", "#cda670", .88, 0), ("mo_tape", "#e4d5b0", .5, 0), ("mo_canvas", "#8d8258", .95, 0), ("mo_canvas_dk", "#6d6444", .95, 0),
                       ("mo_wood", "#a8743c", .55, 0), ("mo_leather", "#7a4a2b", .45, 0), ("mo_leather_bk", "#26242a", .42, 0), ("mo_orange", "#ef7f22", .40, 0), ("mo_ply", "#c9a877", .8, 0), ("mo_brass", "#e0ab4c", .22, .8)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("mo_glass", "#a9cfe0", rough=.04, metal=.1, alpha=.26)
    S.mat("mo_glass_dk", "#2b3440", rough=.05, metal=.1, alpha=.62)
    S.mat("mo_cover", "#e8f4ff", rough=.04, metal=0, alpha=.20)
    S.mat("mo_redglass", "#e8202a", rough=.05, metal=0, alpha=.45)
    S.mat("mo_screen", "#3f86b8", rough=.2, emit=.35)
    S.mat("mo_dial", "#dfe9f2", rough=.4, emit=.25)
    S.mat("mo_head_on", "#fff3cf", rough=.2, emit=2.2)            # lamps when lights=True
    S.mat("mo_tail_on", "#ff2a22", rough=.2, emit=1.6)
    S.mat("mo_sign_on", "#ffe9a8", rough=.4, emit=1.1)
    for n, c in (("l", "#e0202c"), ("r", "#2458e0"), ("a", "#ff9a1e")):     # light bar: lens (paint changes its colour), bright core and halo
        S.mat("mo_beacon_" + n, c, rough=.10)
        S.mat("mo_flash_" + n, c, rough=.2, emit=2.4)
        S.mat("mo_halo_" + n, c, kind="glow", alpha=.13)
    S.mat("mo_yellow", "#f4c22b", rough=.3)


_MADE = {}
_MARK = [None]


def _made(key, fn, *a):
    """a finished vehicle is kept in memory and next to the textures, so it is not carved anew every time; the key holds this file's own mark"""
    if key not in _MADE:
        if not _MARK[0]:
            _MARK[0] = hashlib.md5(open(__file__, "rb").read() + open(W.__file__, "rb").read()).hexdigest()
        f = None
        if W.STORE[0]:
            f = os.path.join(W.STORE[0], f"mo_{key[0]}_{hashlib.md5((_MARK[0] + repr(key)).encode()).hexdigest()[:12]}.pkl")
            if os.path.exists(f):
                try:
                    q = Rec()
                    p, q.l, q.n, info = pickle.load(open(f, "rb"))
                    q.p = [(Mesh(v, i, n, uv), *o) for v, i, n, uv, o in p]
                    _MADE[key] = q, info
                    return _MADE[key]
                except Exception:
                    pass
        _MADE[key] = fn(*a)
        if f:
            q, info = _MADE[key]
            t = f"{f}.{os.getpid()}"
            with open(t, "wb") as w:
                pickle.dump(([(m.v.astype("f4"), m.i.astype("i4"), m.n.astype("f4"), m.uv.astype("f4"), o) for m, *o in q.p], q.l, q.n, info), w, protocol=4)
            os.replace(t, f)
    return _MADE[key]


# ---------------------------------------------------------------- tools
def rim(m, d0, d1, sel=None):
    """edge band of a cut piece of skin, from depth d0 to depth d1 under its surface; sel(points) picks the edges"""
    e = np.vstack([m.i[:, [0, 1]], m.i[:, [1, 2]], m.i[:, [2, 0]]])
    k = e[:, 0] * (len(m.v) + 1) + e[:, 1]
    r = e[:, 1] * (len(m.v) + 1) + e[:, 0]
    e = e[~np.isin(k, r)]
    if sel is not None and len(e):
        e = e[sel((m.v[e[:, 0]] + m.v[e[:, 1]]) / 2)]
    if not len(e):
        return None
    u, iv = np.unique(e, return_inverse=True)
    iv = iv.reshape(-1, 2)
    n = len(u)
    V = np.vstack([m.v[u] - m.n[u] * d0, m.v[u] - m.n[u] * d1])
    a, b = iv[:, 0], iv[:, 1]
    return Mesh(V, np.vstack([np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)]))


def clip(m, g, B=None):
    """like wheels.clip, but only the freshly cut points are laid on the body B again (several times faster on a big skin)"""
    out = W.clip(m, g)
    row = lambda v: np.ascontiguousarray(v).view([("", v.dtype)] * 3).ravel()
    old = row(m.v)
    o = np.argsort(old)
    for k, q in enumerate(out):
        if q is None:
            continue
        new = row(q.v)
        i = o[np.minimum(np.searchsorted(old, new, sorter=o), len(o) - 1)]
        same = old[i] == new
        n = m.n[i].copy()
        v = q.v.copy()
        if (~same).any():
            if B is not None:
                c = v[~same]
                v[~same] = c - B.grad(c) * np.clip(B.at(c), -.02, .02)[:, None]
                n[~same] = B.grad(v[~same], .014)
            else:
                n[~same] = q.n[~same]
        out[k] = Mesh(v, q.i, n)
    return out


def keep(m, g, B=None):
    """the piece where g > 0, or None"""
    if m is None:
        return None
    v = g(m.v)
    if (v > 0).all():
        return m
    if (v <= 0).all():
        return None
    return clip(m, g, B)[0]


def part_add(R, m, mat, part=None, shadow=True):
    """adds a mesh given in the vehicle's metres to a part (parts here stand unturned)"""
    if m is not None:
        R.add(m if part is None else m.move(tuple(-np.array(R.n[part][0]))), mat, part=part, shadow=shadow)


def part_line(R, paths, w, mat="ink", part=None):
    R.line([np.asarray(p, float) - (np.array(R.n[part][0]) if part else 0) for p in paths if len(p) > 1], w, mat, part)


class Wrap:
    """draws on the nose (sg=1) or the tail (sg=-1) as if it were a round tower: outlines are (degrees from the middle, height), so a lamp can run round the corner"""
    K = .0157

    def __init__(s, B, xc, sg=1):
        s.B, s.xc, s.sg = B, xc, sg

    def cut(s, out, both=True):
        q = Prof(np.asarray(out, float) * [s.K, 1])

        def g(p):
            f = s.sg * (p[:, 0] - s.xc)
            a = np.degrees(np.arctan2(np.abs(p[:, 2]) if both else p[:, 2], np.maximum(f, .001)))
            return np.where(f > .02, q(a * s.K, p[:, 1]), 1.0)
        return g

    def on(s, pts, off=0.0, side=1, step=None):
        """points on the skin for (degrees, height)"""
        q = np.asarray(pts, float) * [s.K, 1]
        if step:
            q = dense(q, step)
        a = np.radians(q[:, 0] / s.K) * side
        d = np.stack([s.sg * np.cos(a), np.zeros(len(a)), np.sin(a)], 1)
        p = np.c_[np.full(len(a), s.xc), q[:, 1], np.zeros(len(a))] + d * 2.1
        ok = np.arange(len(p))
        for _ in range(70):
            v = s.B.at(p[ok])
            p[ok] -= d[ok] * np.clip(v, -.05, .25)[:, None] * .85
            ok = ok[np.abs(v) > 2e-4]
            if not len(ok):
                break
        g = np.abs(s.B.at(p)) < .004
        p = p[g]
        return p + s.B.grad(p) * off if len(p) else p

    def ring(s, out, off=0.0, side=1, step=.05):
        return loop(s.on(fine(np.asarray(out, float) * [s.K, 1], step) / [s.K, 1], off, side))


def aim(n):
    """the turn (0, yaw, pitch) that points a part's own +x along n"""
    n = np.asarray(n, float) / np.linalg.norm(n)
    return (0, -math.degrees(math.atan2(n[2], n[0])), math.degrees(math.asin(np.clip(n[1], -1, 1))))


_FONT = {}


def _glyphs(text):
    """signed distance picture of a word (positive inside the letters), its height in dots and its width divided by its height"""
    if text not in _FONT:
        from PIL import Image, ImageDraw, ImageFont
        h = 150
        f = ImageFont.truetype(T.FONT, h)
        x0, y0, x1, y1 = f.getbbox(text)
        im = Image.new("L", (x1 - x0 + 40, y1 - y0 + 40), 0)
        ImageDraw.Draw(im).text((20 - x0, 20 - y0), text, font=f, fill=255)
        a = (np.array(im) > 127).astype(np.uint8)
        d = cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
        _FONT[text] = cv2.GaussianBlur(d, (0, 0), 1.1), y1 - y0, (x1 - x0) / (y1 - y0)
    return _FONT[text]


def word(text, on, h, mat_n=None, step=None):
    """painted word: on(u, v) gives the surface point u metres right of and v metres above its middle (seen from in front). Returns one mesh of letter shapes, cut exactly along the letters"""
    d, H, k = _glyphs(text)
    w = h * k
    s = step or h / 16
    u, v = np.meshgrid(np.linspace(-w / 2 - .004, w / 2 + .004, int(w / s) + 2), np.linspace(-h / 2 - .004, h / 2 + .004, int(h / s) + 2))
    flat = sheet(np.stack([u, v, np.zeros_like(u)], 2))
    q = H / h

    def g(p):
        return ndimage.map_coordinates(d, [(h / 2 - p[:, 1]) * q + 20, (p[:, 0] + w / 2) * q + 20], order=1, mode="nearest") / q
    m = clip(flat, g)[0]
    P = on(m.v[:, 0], m.v[:, 1])
    m = Mesh(P, m.i)
    return m


def word_flat(text, h, depth=.012):
    """raised letters standing in the x y plane, facing +z, middle at 0"""
    m = word(text, lambda u, v: np.stack([u, v, np.zeros_like(u)], 1), h)
    f = m.i if np.cross(m.v[m.i[0, 1]] - m.v[m.i[0, 0]], m.v[m.i[0, 2]] - m.v[m.i[0, 0]])[2] > 0 else m.i[:, ::-1]
    m = Mesh(m.v, f, np.broadcast_to([0., 0, 1], m.v.shape))
    return m + rim(m, 0, depth)


def bar(st, close=True):
    """bevelled bar through stations (centre, side direction x half width, up direction x thickness): wheel spokes, brackets"""
    sec = np.array([(-1, -.6), (-1, .25), (-.62, 1), (.62, 1), (1, .25), (1, -.6)])
    V = np.array([[np.asarray(c, float) + np.asarray(a, float) * p + np.asarray(b, float) * q for p, q in np.vstack([sec, sec[:1]])] for c, a, b in st])
    c, a, b = (np.asarray(q, float) for q in st[len(st) // 2])
    m = sheet(V)
    f = np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]])
    mid = m.v[m.i].mean(1)
    top = mid + 0
    k = np.argmax((top - c) @ (b / np.linalg.norm(b)))
    if f[k] @ b < 0:
        m = Mesh(m.v, m.i[:, ::-1])
    return m.flat()


# ---------------------------------------------------------------- wheels
def road_wheel(R, part, r, w, side, style="twin5", paint="mo_alloy", bead=.70, still=None, tread="road"):
    """one wheel round its own z axis; side = +1 or -1 is the outer side. style: twin5, turbine, block6, steel, lugs. still = part that carries the brake (does not roll)"""
    turn_ = (0, 0, 0) if side > 0 else (0, 180, 0)
    A = lambda m, mat, p=part: R.add(m, mat, rot=turn_, part=p)
    N = 40
    b = bead
    pr = [(r * b, -w * .40), (r * (b + .06), -w * .49), (r * .90, -w * .52), (r * .965, -w * .44), (r * .992, -w * .33)]
    for z in (-.20, 0, .20):
        pr += [(r, w * (z - .055) - w * .05), (r * .972, w * (z - .035)), (r * .972, w * (z + .035)), (r, w * (z + .055) + w * .02)]
    pr += [(r * .992, w * .33), (r * .965, w * .44), (r * .90, w * .52), (r * .865, w * .522), (r * .86, w * .535), (r * .80, w * .537), (r * .795, w * .522), (r * (b + .05), w * .50), (r * b, w * .43)]
    A(zlathe(pr, N), "mo_tyre")
    if tread == "lugs":                                            # coarse blocks for soft ground
        n = 22
        q = [((math.cos(2 * PI * (k + (.5 if s > 0 else 0)) / n) * r * .985, math.sin(2 * PI * (k + (.5 if s > 0 else 0)) / n) * r * .985, s * w * .29), (0, 0, math.degrees(2 * PI * (k + (.5 if s > 0 else 0)) / n)), 1.0) for k in range(n) for s in (-1, 1)]
        A(many(box(r * .030, r * .15, w * .38, r * .012, False), q), "mo_tyre")
    else:                                                          # fine cross cuts at the shoulders
        n = 44
        q = [((math.cos(2 * PI * k / n) * r * .981, math.sin(2 * PI * k / n) * r * .981, s * w * .385), (0, s * -24, math.degrees(2 * PI * k / n)), 1.0) for k in range(n) for s in (-1, 1)]
        A(many(box(r * .012, r * .085, w * .17, 0, False), q), "mo_tyre")
    # rim: lip, barrel, dark back
    dark = "mo_alloy_dk" if paint != "mo_alloy_dk" else "mo_iron"
    A(zlathe([(r * (b + .012), w * .44), (r * (b + .006), w * .505), (r * (b - .030), w * .505), (r * (b - .050), w * .43), (r * (b - .060), w * .10), (r * (b - .085), -w * .30), (r * .10, -w * .32)], N), paint if style not in ("steel", "lugs") else paint)
    if still is not None or style not in ("steel", "lugs"):
        A(zlathe([(r * .52, -w * .12), (r * .52, w * .02), (r * .22, w * .02), (r * .20, w * .06), (.001, w * .06)], 30), "mo_brake")
        A(many(cyl(r * .018, .003, seg=6).move(rot=(90, 0, 0)), [((math.cos(a) * r * q, math.sin(a) * r * q, w * .024), (0, 0, 0), 1) for k in range(16) for a, q in ((2 * PI * k / 16, .46), (2 * PI * (k + .4) / 16, .36))]), "mo_iron")
        if still is not None:
            R.add(W.torus(r * .46, r * .10, 8, 6, 120, 170).move(scale=(1, 1, w * 2.2)), "mo_caliper", rot=turn_, part=still)
    z = lambda k: w * k

    def spoke(a0, a1, w0, w1, z0=.36, z1=.45, r0=.13, r1=None, n=4, th=.09, mat=paint, bow=0.0):
        r1 = b - .045 if r1 is None else r1
        st = []
        for t in np.linspace(0, 1, n):
            a, q = math.radians(a0 + (a1 - a0) * t + bow * math.sin(PI * t)), r * (r0 + (r1 - r0) * t)
            c, s = math.cos(a), math.sin(a)
            st.append(((c * q, s * q, z(z0 + (z1 - z0) * t - .10 * t * (1 - t))), (-s * r * (w0 + (w1 - w0) * t), c * r * (w0 + (w1 - w0) * t), 0), (0, 0, w * th)))
        A(bar(st), mat)
    if style == "twin5":
        for k in range(5):
            for d in (-1, 1):
                spoke(k * 72 + d * 7, k * 72 + d * 14.5, .040, .036, .36, .44)
        A(zlathe([(r * .26, w * .20), (r * .25, w * .40), (r * .19, w * .46), (r * .10, w * .47), (r * .095, w * .43), (.001, w * .43)], 24), paint)
    elif style == "turbine":
        for k in range(10):
            spoke(k * 36, k * 36 + 16, .036, .030, .30, .46, bow=6, n=6)
        A(zlathe([(r * .24, w * .10), (r * .23, w * .32), (r * .17, w * .40), (r * .10, w * .41), (r * .095, w * .37), (.001, w * .37)], 24), paint)
    elif style == "block6":
        for k in range(6):
            spoke(k * 60, k * 60, .085, .115, .34, .43, n=3, mat=dark, th=.06)
            for d in (-1, 1):
                spoke(k * 60 + d * 15, k * 60 + d * 11, .022, .030, .37, .46, n=3)
        A(zlathe([(r * .27, w * .20), (r * .26, w * .40), (r * .20, w * .46), (r * .10, w * .47), (r * .095, w * .43), (.001, w * .43)], 24), paint)
    elif style in ("steel", "lugs"):
        A(zlathe([(r * (b - .055), w * .22), (r * (b - .10), w * .20), (r * (b - .17), w * .13), (r * .42, w * .16), (r * .36, w * .30), (r * .26, w * .31), (r * .22, w * .26), (.001, w * .26)], N), paint)
        n = 10 if style == "steel" else 8
        A(many(sphere(1, 8, 5), [((math.cos(2 * PI * k / n) * r * .485, math.sin(2 * PI * k / n) * r * .485, w * .155), (0, 0, 360 * k / n), (r * .040, r * (.075 if style == "steel" else .06), w * .05)) for k in range(n)]), "mo_seal")
        if style == "steel":
            A(zlathe([(r * .30, w * .29), (r * .29, w * .36), (r * .24, w * .40), (r * .12, w * .43), (.001, w * .43)], 28), "mo_alloy")
        else:
            A(zlathe([(r * .15, w * .25), (r * .145, w * .52), (r * .10, w * .60), (.001, w * .61)], 16), "mo_iron")
    if style not in ("steel",):
        k5 = 5 if style != "block6" else 6
        A(many(cyl(r * .024, w * .05, seg=6).move(rot=(90, 0, 0)), [((math.cos(2 * PI * (k + .5) / k5) * r * (.165 if style != "lugs" else .30), math.sin(2 * PI * (k + .5) / k5) * r * (.165 if style != "lugs" else .30), w * (.45 if style == "twin5" else .39 if style == "turbine" else .45 if style == "block6" else .30)), (0, 0, 0), 1) for k in range(k5)]), "mo_chrome" if style != "lugs" else "mo_iron")
        if style != "lugs":
            A(zlathe([(r * .088, w * .40), (r * .085, w * .455), (.001, w * .47)], 16), "mo_gloss")


def rolling(R, ax, r, w, zw, style, paint="mo_alloy", bead=.70, tread="road", axle=True):
    """four wheels: steering parts fl, fr with rolling parts w0, w1 in them, w2 and w3 behind (left first); brakes stay still"""
    for k, (x, s) in enumerate(((ax[0], -1), (ax[0], 1), (ax[1], -1), (ax[1], 1))):
        n, h = f"w{k}", ("fl" if s < 0 else "fr") if k < 2 else ("hub_l" if s < 0 else "hub_r")
        R.part(h, (x, r, s * np.ravel(zw)[-1 if k > 1 else 0]))
        R.part(n, (0, 0, 0), parent=h)
        road_wheel(R, n, r, np.ravel(w)[-1 if k > 1 else 0], s, style, paint, bead, h if style not in ("steel", "lugs") else None, tread)
    if axle:
        for x in ax:
            R.add(tube([(x, r, -np.ravel(zw)[0] + .02), (x, r, np.ravel(zw)[0] - .02)], .035, 7), "mo_iron")


# ---------------------------------------------------------------- bodies of today: one skin for body and roof, cut into doors, panes and lamps
def soft(t, k=.012):
    return .5 * (t + np.sqrt(t * t + k * k))


class Body:
    """closed car of today from a dictionary of outlines: carves the skin, hangs the doors, glazes it, lines it"""

    def __init__(s, C):
        s.C, s.R = C, Rec()
        r, ax, g = C["r"], C["ax"], C["g"]
        P, Q = Prof(crv(C["side"], 8, True)), Prof(crv(W.outline(C["half"]), 8, True))
        cb = C["cab"]
        K = Prof(crv(cb["side"], 9, True)) if "side" in cb else None
        cx, cy = np.array(C["crease"]).T[:, ::-1] if C["crease"][0][0] > C["crease"][-1][0] else np.array(C["crease"]).T
        sc, up, lo_ = C.get("scoop", .020), C.get("up", .38), C.get("low", 1.0)
        top, crown, hump, hx = C.get("top", .10), C.get("crown", .085), C.get("hump", .014), C["screen_x"]
        hy = C.get("tuck", .40)
        press = [Prof(rpoly(q, .06, 6)) for q in C.get("press", ())]

        def inset(x, y):
            t = y - np.interp(x, cx, cy)
            d = up * soft(t) + soft(t - .10, .05) * C.get("up2", .35) + sc * np.exp(-((t + .085) / .06) ** 2) + lo_ * soft(hy - y, .05) ** 2 - C.get("sill", .010) * np.exp(-((y - g - .13) / .028) ** 2)
            for q in press:                                        # pressed panels in the sides
                d = d + C.get("dent", .014) / (1 + np.exp(np.clip(q(x, y) / .006, -30, 30)))
            return d

        def f(x, y, z):
            a, i = np.abs(z), inset(x, y)
            bump = hump / (1 + np.exp(-(C.get("hw", .50) - .10 * np.clip(x - hx, 0, 1.2) - a) / .016)) * np.clip((x - hx + .1) / .2, 0, 1)
            rr = .06 + (top - .06) * np.clip((y - .45) / .25, 0, 1)
            pl = Q(x, a + i)
            d = rmax(P(x, y + crown * z * z - bump), pl, rr)
            for w in C.get("worms", ()):
                d = smin(d, worm(x, y, a, w, .10), .08)
            for q in ax if C["Ra"] else ():
                d = smin(d, W.flare(x, y, a, lambda u, v: pl, (q, r), C["Ra"] * 1.045, C.get("lip", .020), g + .16), .05)
            if K is None:
                return d
            t = np.clip((y - cb["belt"]) / (cb["roof"] - cb["belt"]), -.4, 1.2)
            hw = cb["hb"] - (cb["hb"] - cb["hr"]) * np.sign(t) * np.abs(t) ** cb.get("pw", 1.35) - cb.get("bow", .04) * ((x - cb.get("xc", -.4)) / 1.2) ** 2
            return smin(d, rmax(K(x, y + cb.get("crown", .10) * z * z), (a - hw) * .94, cb.get("r", .12)), C.get("weld", .05))
        w = max(q[1] for q in C["half"])
        xs = [q[0] for q in C["side"]]
        s.w = w
        s.B = Solid(f, (min(xs) - .12, g - .12, -w - .14), (max(xs) + .12, cb["roof"] + .12, w + .14))
        s.m = s.B.net(C.get("h", (.046, .040, .042)))
        s.front, s.tail = Wrap(s.B, ax[0] - .10, 1), Wrap(s.B, ax[1] + .10, -1)
        for x in ax if C["Ra"] else ():
            s.m = clip(s.m, lambda p: np.hypot(p[:, 0] - x, p[:, 1] - r) - C["Ra"], s.B)[0]
        s.m = clip(s.m, lambda p: p[:, 1] - g - .02, s.B)[0]
        s.skins = []                                               # painted pieces (mesh, part): bands and words are laid on them
        s.doors = {}

    def A(s, m, mat, part=None, shadow=True):
        part_add(s.R, m, mat, part, shadow)

    def cutout(s, g):
        """takes the region g < 0 out of the skin; returns it"""
        s.m, o = clip(s.m, g, s.B)
        return o

    # ---- doors
    def leaf(s, name, q, where, trace, out, r, hinge, wins=(), gap=.0055, depth=.040, tail=False, wall="mo_trim"):
        """cuts one door out of the skin and hangs it as a part. q = distance to its outline (points), where = the side it lies on, trace(outline, off) lays a line on the skin"""
        C, B, R = s.C, s.B, s.R
        o = s.cutout(lambda p: np.where(where(p), q(p), 1.0))
        s.A(rim(s.m, 0, depth + .006, lambda p: where(p) & (np.abs(q(p)) < .004)), "mo_seal")
        ring = keep(o, lambda p: q(p) + .052, B)
        s.A(shift(ring, -depth - .004), "PAINT")
        s.A(rim(ring, depth + .004, depth + .05, lambda p: q(p) < -.03), "mo_trim")
        s.A(inside(ring, depth + .03), "mo_lining")
        R.part(name, hinge)
        s.A(tube(loop(trace(fine(rpoly(out, r, 6), .10), -.016)), .0085, 5, caps=False), "mo_seal")      # rubber in the joint
        d = keep(o, lambda p: -q(p) - gap, B)
        for w, wr in wins:
            pw = Prof(rpoly(w, wr, 6))
            d, pane = clip(d, (lambda p: pw(p[:, 2], p[:, 1])) if tail else (lambda p: pw(p[:, 0], p[:, 1])), B)
            s.pane(pane, name, C.get("tint", "mo_glass") if name[5] == "r" or tail else "mo_glass")
            s.A(tube(loop(trace(fine(rpoly(w, wr, 5), .09), .001)), .0095, 6, caps=False), "mo_seal", name)
        s.A(rim(d, 0, depth), "PAINT", name)
        s.A(inside(d, depth), wall, name)
        s.paint(d, name)
        return o

    def door(s, name, out, wins, sd, hinge, pull, mirror=None, r=.05, gap=.0055, depth=.040, speaker=True, mk=1.0):
        """out = outline seen from the side, wins = panes in it, hinge = (x, y) of its front edge, pull = middle of the handle"""
        C, B, R = s.C, s.B, s.R
        q = Prof(rpoly(out, r, 6))
        ql = lambda p: q(p[:, 0], p[:, 1])
        z0 = float(np.abs(B.side([(hinge[0], hinge[1]), (hinge[0] + .001, hinge[1])], sd, 0, None)[0, 2])) - .03
        o = s.leaf(name, ql, lambda p: p[:, 2] * sd > .30, lambda e, off: B.side(e, sd, off, None), out, r, (hinge[0], hinge[1], sd * z0), wins, gap, depth)
        s.doors[name] = (q, sd)
        belt = C["cab"]["belt"]
        foot = np.array([w_ for wn, _ in wins for w_ in wn])
        x0, x1 = foot[:, 0].min(), foot[:, 0].max()
        ylow = foot[:, 1].min()
        e = B.side(dense([(x0 - .03, ylow - .020), (x1 + .02, ylow - .020)], .10), sd, .004, None)
        s.A(tube(e, .0085, 6), C.get("brite", "mo_chrome"), name)
        # inside: a padded card, armrest, pull, pocket, loudspeaker
        card = keep(keep(o, lambda p: -ql(p) - .060, B), lambda p: belt - .035 - p[:, 1], B)
        s.A(inside(card, depth + .034), "mo_trim", name)
        s.A(rim(card, depth, depth + .034), "mo_trim", name)
        bandy = keep(card, lambda p: .085 - np.abs(p[:, 1] - belt + .20), B)
        s.A(inside(bandy, depth + .038), C.get("seatm", "mo_seat"), name)
        xs = card.v[:, 0]
        xa, xb = xs.min() + .06, xs.max() - .10
        yb = belt - .30
        zc = float(np.abs(B.side([((xa + xb) / 2, yb), ((xa + xb) / 2 + .001, yb)], sd, 0, None)[0, 2])) - depth - .034
        c = np.array([(xa + xb) / 2 - .02, yb, sd * (zc - .030)])
        s.A(box(min(.50, xb - xa - .04), .050, .080, .020, False).move(tuple(c)), C.get("seatm", "mo_seat"), name)
        s.A(tube([c + [.10, .02, -sd * .01], c + [.16, .10, -sd * .012], c + [.24, .13, sd * .012]], [.012, .013, .012], 7), "mo_alloy", name)
        s.A(tube([(xb - .10, belt - .12, sd * (zc - .002)), (xb - .10, belt - .12, sd * (zc - .024)), (xb - .18, belt - .125, sd * (zc - .024))], .008, 6), "mo_chrome", name)
        if speaker:
            sp = np.array([xb - .10, C.get("floor", C["g"] + .10) + .16, sd * (zc - .008)])
            s.A(zlathe([(.074, -.03), (.076, .008), (.066, .012), (.062, .004), (.001, .008)], 20).move(tuple(sp), (0, 180 if sd > 0 else 0, 0)), "mo_black", name)
        s.A(box(min(.44, xb - xa - .10), .11, .035, .014, False).move((c[0] - .04, C.get("floor", C["g"] + .10) + .12, sd * (zc - .012))), "mo_trim", name)
        # outside: handle in its hollow
        if pull is not None:
            s.pull(pull, sd, name)
        if mirror is not None:
            s.mirror(mirror, sd, name, mk)
        return z0

    def pull(s, xy, sd, part, L=.20, mat="PAINT"):
        """door handle: a bar over a dark hollow, with a key hole"""
        a = np.linspace(0, 2 * PI, 22)[:-1]
        h = s.B.side(np.c_[xy[0] - .01 + np.cos(a) * .062, xy[1] - .002 + np.sin(a) * .030], sd, .0015, None)
        m = Mesh(np.vstack([h.mean(0), h]), [[0, 1 + k, 1 + (k + 1) % len(h)] for k in range(len(h))])
        s.A(W.facing(m, (xy[0], xy[1], sd * 9)), "mo_ink", part)
        p = s.B.side([(xy[0] - L / 2, xy[1]), (xy[0] - L / 4, xy[1] + .003), (xy[0], xy[1] + .004), (xy[0] + L / 4, xy[1] + .003), (xy[0] + L / 2, xy[1])], sd, 0, None)
        p[:, 2] += sd * np.array([.004, .026, .030, .026, .004])
        st = [(q, np.array([0, k, 0]), np.array([0, 0, sd * .010])) for q, k in zip(crv(p, 4), np.interp(np.linspace(0, 1, 17), [0, .12, .88, 1], [.008, .0145, .0145, .008]))]
        s.A(bar(st), mat, part)

    def mirror(s, xy, sd, part, k=1.0):
        """door mirror: painted shell, dark foot, glass turned to the driver, a small amber strip"""
        q = s.B.side([xy, (xy[0] + .001, xy[1])], sd, 0, None)[0]
        c = q + np.array([.015, .085, sd * .155]) * k
        s.A(bar([(q + [0, -.005, -sd * .02], (.055 * k, 0, 0), (0, .020 * k, 0)), (q + [.004, .035 * k, sd * .06 * k], (.040 * k, 0, 0), (0, .016 * k, 0)), (c + [.01, -.045 * k, -sd * .03 * k], (.036 * k, 0, 0), (0, .016 * k, 0))]), "mo_black", part)
        h = np.array([.060, .068, .108]) * k
        f = lambda x, y, z: rmax(rbox(x, y, z, (.010 * k, 0, 0), h, .045 * k), np.hypot(np.hypot(x + .20 * k, y * .75), z * .62) - .245 * k, .03 * k)
        m = Solid(f, -h - .05, h + .06).net((.024 * k, .022 * k, .026 * k))
        m, back = clip(m, lambda p: p[:, 0] + .038 * k)
        rot = (0, -sd * 8, 0)
        low = lambda p: p[:, 1] + .034 * k - .10 * p[:, 0]
        a, b = clip(m, low)
        s.A(a.move(tuple(c), rot), "PAINT", part)
        s.A(b.move(tuple(c), rot), "mo_black", part)
        e = rpoly([(-.050, -.092), (.054, -.080), (.054, .092), (-.050, .085)], .034, 6) * k
        s.A(tube(loop(np.c_[np.full(len(e), -.038 * k), e]), .009 * k, 6, caps=False).move(tuple(c), rot), "mo_black", part)
        gl = Mesh(np.vstack([[-.032 * k, 0, 0], np.c_[np.full(len(e), -.032 * k), e]]), [[0, 1 + j, 1 + (j + 1) % len(e)] for j in range(len(e))])
        s.A(W.facing(gl, (-9, 0, 0)).move(tuple(c), rot), "mo_cut", part, False)
        s.A(tube(np.array([(.066, -.026, sd * -.02), (.060, -.024, sd * .05), (.036, -.022, sd * .098)]) * k, .008 * k, 6).move(tuple(c), rot), "mo_amber", part)

    def paint(s, m, part=None):
        """painted skin: the pillar strips between panes gloss black, the lowest strip dark plastic"""
        C, B = s.C, s.B
        for q in C.get("pillars", ()):
            pq = Prof(rpoly(q, .02, 4))
            if m is not None and (pq(m.v[:, 0], m.v[:, 1]) < 0).any():
                m, o = clip(m, lambda p: np.where(np.abs(p[:, 2]) > .45, pq(p[:, 0], p[:, 1]), 1), B)
                s.A(o, "mo_gloss", part)
        c = C.get("clad")
        if c is not None:
            o = keep(m, lambda p: c - p[:, 1], B)
            m = keep(m, lambda p: p[:, 1] - c, B)
            s.A(o, "mo_trim", part)
        s.A(m, "PAINT" if part is None else "DOOR", part)
        s.skins.append((m, part))

    def pane(s, m, part=None, mat="mo_glass", edge=None):
        """glass a little under the skin; edge = (function, width): a printed black border"""
        if edge is not None:
            q, w = edge
            m, o = clip(m, lambda p: -q(p) - w, s.B)
            s.A(shift(o, -.010), "mo_gloss", part)
            s.A(inside(o, .013), "mo_gloss", part)
        s.A(shift(m, -.010), mat, part, False)

    def screens(s):
        """windscreen and rear window"""
        C, B = s.C, s.B
        for key, sg in (("screen", 1), ("back", -1)):
            if key not in C:
                continue
            o, r = C[key]
            q = Prof(rpoly(o, r, 7))
            xm = C["screen_x"] - 1.0 if sg > 0 else C["back_x"]
            g = lambda p: np.where((p[:, 0] - xm) * sg > 0, q(p[:, 1], p[:, 2]), 1.0)
            s.pane(s.cutout(g), None, "mo_glass" if sg > 0 else C.get("tint", "mo_glass"), (lambda p: q(p[:, 1], p[:, 2]), .030))
            s.A(rim(s.m, 0, .030, lambda p: ((p[:, 0] - xm) * sg > 0) & (np.abs(q(p[:, 1], p[:, 2])) < .004)), "mo_seal")
            s.A(tube(loop(B.front(fine(rpoly(o, r, 5), .08), sg, -.002, None)), .0085, 6, caps=False), "mo_seal")

    def quarter(s, out, r=.05):
        """a small fixed side pane behind the doors, both sides"""
        q = Prof(rpoly(out, r, 6))
        for sd in (-1, 1):
            g = lambda p: np.where(p[:, 2] * sd > .30, q(p[:, 0], p[:, 1]), 1.0)
            s.pane(s.cutout(g), None, s.C.get("tint", "mo_glass"))
            s.A(rim(s.m, 0, .030, lambda p: (p[:, 2] * sd > .3) & (np.abs(q(p[:, 0], p[:, 1])) < .004)), "mo_seal")
            s.A(tube(loop(s.B.side(fine(rpoly(out, r, 5), .08), sd, .001, None)), .0095, 6, caps=False), "mo_seal")

    # ---- lamps
    def lamp(s, wrap, out, kind="head", strips=(), eyes=(), depth=.055):
        """lamp set into a corner on both sides: a clear cover over a deep bowl with bright strips [(degrees, height)...] and round eyes (degrees, height, radius)"""
        g = wrap.cut(rpoly(np.asarray(out, float) * [Wrap.K, 1], .016, 5) / [Wrap.K, 1])
        o = s.cutout(g)
        near = lambda p: np.abs(g(p)) < .004
        s.A(rim(s.m, 0, depth, near), "mo_black")
        head = kind == "head"
        if head:
            s.A(shift(o, -depth), "mo_bowl_dk")
            s.A(shift(o, -.003), "mo_cover", None, False)
        else:
            s.A(shift(o, -.022), "mo_red")
            s.A(shift(o, -.002), "mo_redglass", None, False)
        for sd in (-1, 1):
            e = wrap.ring(rpoly(np.asarray(out, float) * [Wrap.K, 1], .016, 5) / [Wrap.K, 1], .0, sd, .04)
            s.A(tube(e, .006, 5, caps=False), "mo_gloss")
            for pts, w, mat in strips:
                p = wrap.on(pts, -.018 if head else -.010, sd, .03)
                s.A(tube(p, w, 7), mat)
            for a, y, k, mat in eyes:
                p = wrap.on([(a, y)], -depth * .62, sd)
                n = s.B.grad(wrap.on([(a, y)], 0, sd))[0]
                n = n * [1, .4, .55]
                rot = aim(n)
                if head:
                    s.A(xlathe([(k * 1.22, -.03), (k * 1.24, .006), (k * 1.08, .012), (k * 1.02, .002)], 24).move(tuple(p[0]), rot), "mo_chrome")
                    s.A(xlathe([(k * 1.02, .0), (k * .88, .016), (k * .5, .028), (.001, .032)], 24).move(tuple(p[0]), rot), "HEAD")
                else:
                    s.A(xlathe([(k, -.01), (k * .95, .014), (k * .5, .022), (.001, .024)], 20).move(tuple(p[0]), rot), mat)

    def grille(s, wrap, out, depth=.05, fins=(), bars=(), fin="mo_gloss", frame="mo_chrome", fw=.012, back="mo_black", r=.022, finw=.011):
        """opening in the nose with level fins (heights) and upright bars (degrees); frame = material of the ring round it"""
        k = [Wrap.K, 1]
        ro = rpoly(np.asarray(out, float) * k, r, 6) / k
        g = wrap.cut(ro, False)
        o = s.cutout(g)
        s.A(rim(s.m, 0, depth, lambda p: np.abs(g(p)) < .004), "mo_black")
        s.A(shift(o, -depth), back)
        q = Prof(ro * k)
        for y in fins:
            a = np.linspace(ro[:, 0].min(), ro[:, 0].max(), 49)
            a = a[q(a * Wrap.K, np.full(49, y)) < -.001]
            if len(a) > 2:
                p = wrap.on(np.c_[a, np.full(len(a), y)], -.016)
                s.A(W.sweep(p, [(-.020, -.003), (.006, -finw), (.014, 0), (.006, finw * .9), (-.020, .006)]), fin)
        for a in bars:
            y = np.linspace(ro[:, 1].min(), ro[:, 1].max(), 15)
            y = y[q(np.full(15, a * Wrap.K), y) < -.001]
            if len(y) > 2:
                s.A(tube(wrap.on(np.c_[np.full(len(y), a), y], -.026), .006, 5), fin)
        if frame:
            s.A(tube(wrap.ring(ro, .001, 1, .04), fw, 7, caps=False), frame)

    def panel(s, wrap, out, mat, r=.03, joint=True, mid=True):
        """a region of the nose or tail in another material, flush with the skin"""
        k = [Wrap.K, 1]
        ro = rpoly(np.asarray(out, float) * k, r, 6) / k
        o = s.cutout(wrap.cut(ro, not mid))
        s.A(o, mat)
        if joint:
            for sd in ((1,) if mid else (-1, 1)):
                part_line(s.R, [wrap.ring(ro, .001, sd, .05)], .008)
        return o

    # ---- everything under and inside
    def close(s, paint=True):
        """wheel wells, underside, inner lining, floor, joints; call it when every opening has been cut"""
        C, B, R = s.C, s.B, s.R
        r, ax, g = C["r"], C["ax"], C["g"]
        for x in ax if C["Ra"] else ():
            for sd in (-1, 1):
                e = W.well(R, B, x, r, C["Ra"], s.w - C.get("deep", .36), sd)
                e = e[e[:, 1] > g + .03]
                s.A(tube(e + [0, 0, sd * .002], C.get("guard", .010), 6), C.get("guardm", "PAINT"))
        W.under(R, C["half"], g + .035)
        s.A(box((ax[0] - ax[1]) * .62, .05, s.w * 1.25, .015).move((0, g - .015, 0)), "mo_iron")
        s.lining(*C["cabin_x"], C.get("floor", g + .10))
        if paint:
            s.paint(s.m)

    def lining(s, x0, x1, fl, upper="mo_lining", lower="mo_trim", floor="mo_carpet", ends=(True, True), tunnel=True):
        """the inside of the shell between x0 and x1, a floor at height fl, walls across at both ends"""
        C, B = s.C, s.B
        q = keep(keep(keep(s.m, lambda p: x1 - p[:, 0]), lambda p: p[:, 0] - x0), lambda p: p[:, 1] - fl + .06)
        belt = C["cab"]["belt"]
        s.A(inside(keep(q, lambda p: p[:, 1] - belt + .01), .040), upper)
        s.A(inside(keep(q, lambda p: belt - .01 - p[:, 1]), .040), lower)
        # carpet up to the sills, bulkhead in front, wheel boxes behind
        xs = np.linspace(x0, x1, 16)
        z = np.abs(B.side(np.c_[xs, np.full(16, fl + .02)], 1, 0, None)[:, 2]) - .030
        s.A(sheet(np.array([[(x, fl, -w_), (x, fl, 0), (x, fl, w_)] for x, w_ in zip(xs, z)])).outward((0, -9, 0)), floor)
        for x, on in ((x1, ends[1]), (x0, ends[0])):
            if not on:
                continue
            w_ = s.w - .07
            s.A(W.facing(sheet(np.array([[(x, y, zz) for zz in np.linspace(-w_, w_, 5)] for y in (fl, belt - .10)])), (0, .8, 0)), "mo_carpet")
        if tunnel:
            s.A(box(x1 - x0 - .55, .10, .22, .04).move(((x0 + x1) / 2 - .05, fl - .01, 0)), "mo_carpet")

    def joints(s, L, w=.011, part=None):
        """thin dark joints; no joint crosses the opening of a wheel"""
        C = s.C
        E = []
        for q in L:
            if len(q) < 2:
                continue
            on = np.min([np.hypot(q[:, 0] - x, q[:, 1] - C["r"]) for x in C["ax"]], 0) > C["Ra"] + .012
            for k in np.split(np.arange(len(q)), np.nonzero(np.diff(on.astype(int)))[0] + 1):
                if on[k[0]] and len(k) > 1:
                    E.append(q[k])
        part_line(s.R, E, w, "ink", part)

    def on_side(s, sd, x0, y0, off=.0045):
        """a surface for words on the body's side: u runs so that the word reads right from outside"""
        def f(u, v):
            q = np.c_[x0 + u * sd, y0 + v]
            p = s.B.cast(np.c_[q, np.full(len(q), 1.35 * sd)], (0, 0, -sd))
            return p + s.B.grad(p) * off
        return f


# ---------------------------------------------------------------- inside
def headrest(R, hip, back=.56, lean=13, mat="mo_seat", half=.13, part=None):
    ca, sa = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    c = np.array(hip, float) + np.array([-.20 - sa * (back + .15) - .055 * ca + .02, -.10 + ca * (back + .15), 0])
    m = Solid(lambda x, y, z: rbox(x, y, z, (0, 0, 0), (.045, .085, half), .040), (-.12, -.16, -half - .06), (.12, .16, half + .06)).net((.035, .032, .038))
    part_add(R, m.move(tuple(c), (0, 0, lean)), mat, part)
    for s in (-1, 1):
        part_add(R, tube([c + [sa * .13, -.13, s * .05], c + [0, -.04, s * .05]], .007, 6), "mo_chrome", part)


def bucket(R, hip, mat="mo_seat", half=.255, back=.56, lean=13, wing=.045, belt=0, rest=True, side_mat=None, bench=False):
    """front seat: stitched middle, raised side wings, headrest, base on rails, belt over its outer shoulder (belt = -1 or 1: the outer side)"""
    W.seat(R, hip, half - .035, back, lean, mat, None, roll=.14, h=.050)
    ca, sa = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    sm = side_mat or mat
    for s in (-1, 1):
        def f(x, y, z):
            u, v = (x + .20) * ca + (y + .10) * sa, -(x + .20) * sa + (y + .10) * ca
            a = rbox(x, y, z, (.03, -.085, 0), (.27, .085, .045), .042)
            b = rbox(u, v, z, (-.025, back * .46, 0), (.085, back * .46, .045), .042)
            return smin(a, b, .10)
        m = Solid(f, (-.50, -.26, -.10), (.42, back + .1, .10)).net((.050, .048, .036))
        R.add(m, sm, (hip[0], hip[1] + .01, hip[2] + s * (half - .015)))
    if rest:
        headrest(R, hip, back, lean, mat)
    if not bench:
        R.add(box(.46, .10, half * 1.7, .02), "mo_black", (hip[0] + .02, hip[1] - .30, hip[2]))
        for s in (-1, 1):
            R.add(box(.56, .03, .04, .008), "mo_iron", (hip[0], hip[1] - .33, hip[2] + s * half * .7))
    if belt:
        b = belt
        p = np.array([(-.40, .66, b * (half + .03)), (-.30, .60, b * (half * .72)), (-.135, .42, b * half * .30), (-.06, .18, -b * half * .30), (-.02, .045, -b * (half + .015))]) + hip
        q = crv(p, 6)
        t = np.gradient(q, axis=0)
        n = np.cross(t, np.cross([1, .35, 0], t))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        o = np.cross(t, n)
        o /= np.linalg.norm(o, axis=1, keepdims=True)
        m = sheet(np.stack([q - o * .022, q + o * .022], 1))
        R.add(W.facing(m, np.array(hip) + [3, 1.4, 0]), "mo_belt")
        R.add(box(.03, .07, .035, .008), "mo_caliper", tuple(np.array(hip) + [-.02, -.03, -b * (half + .015)]))


def rear_bench(R, x, y, half, back=.54, mat="mo_seat", rests=(-.40, .40), lean=17):
    """rear bench: two shaped places with a narrow middle, headrests"""
    W.seat(R, (x, y, 0), half, back, lean, mat, None, roll=.20, h=.062)
    for z in rests:
        headrest(R, (x, y, z), back, lean, mat, .12)


def dash(R, xf, belt, half, zd, C=None, screen=True, mat="mo_black", low="mo_trim", accent="mo_alloy", y_low=.62):
    """dashboard: a padded roll across the car, hood over the dials, air vents, middle screen, glove box, console with gear lever"""
    n = 23
    z = np.linspace(-half, half, n)
    V = []
    for q in z:
        h = .045 * math.exp(-((q - zd) / .17) ** 4)
        V.append(crv([(xf + .10, belt - .03), (xf - .16, belt - .005 + h * .5), (xf - .30, belt - .015 + h), (xf - .345, belt - .045 + h), (xf - .33, belt - .085), (xf - .29, belt - .13)], 4))
    V = np.array([[(a, b, q) for a, b in v] for v, q in zip(V, z)])
    m = sheet(V)
    R.add(W.facing(m, (xf - .9, belt + 1.2, 0)), mat)
    L = np.array([[(a, b, q) for a, b in crv([(xf - .292, belt - .125), (xf - .315, belt - .16), (xf - .30, belt - .24), (xf - .20, y_low - .06), (xf - .02, y_low - .10)], 4)] for q in (-half, 0, half)])
    R.add(W.facing(sheet(L), (xf - 2, belt - .6, 0)), low)
    R.add(tube(np.c_[np.full(9, xf - .318), np.full(9, belt - .128), np.linspace(-half + .02, half - .02, 9)], .010, 7), accent)
    for q in (-half + .10, zd + .26 if zd < 0 else zd - .26, .10, half - .10):      # vents
        R.add(box(.03, .070, .125, .012, False), "mo_gloss", (xf - .330, belt - .088, q), (0, 0, 8))
        for k in (-1, 0, 1):
            R.add(box(.012, .006, .105, .002, False), accent, (xf - .347, belt - .088 + k * .017, q), (0, 0, 8))
    R.add(box(.03, .10, .30, .02, False), "mo_gloss", (xf - .352, belt - .028, zd), (0, 0, 14))
    for k, (q, rr) in enumerate(((-.075, .040), (.075, .040))):
        R.add(xlathe([(rr * 1.12, 0), (rr * 1.1, .010), (rr, .012), (rr * .96, .004), (.001, .004)], 20), "mo_dial", (xf - .366, belt - .026, zd + q), (0, 180, 14))
        R.add(box(.004, rr * .85, .005, 0), "mo_red_hi", (xf - .374, belt - .026, zd + q), (30 + k * 40, 0, 14))
    if screen:
        R.add(box(.022, .155, .27, .012, False), "mo_gloss", (xf - .355, belt + .035, .05), (0, 10 if zd < 0 else -10, 12))
        R.add(box(.004, .132, .245, .003, False), "mo_screen", (xf - .3675, belt + .033, .047), (0, 10 if zd < 0 else -10, 12))
    s = 1 if zd < 0 else -1
    R.line([[(xf - .322, belt - .17, s * .20), (xf - .322, belt - .17, s * (half - .06)), (xf - .305, belt - .25, s * (half - .06)), (xf - .305, belt - .25, s * .20), (xf - .322, belt - .17, s * .20)]], .006)
    R.add(box(.012, .012, .07, .004, False), accent, (xf - .326, belt - .182, s * (half + .10) / 2))
    for k in range(3):
        R.add(xlathe([(.020, 0), (.019, .018), (.001, .020)], 14), accent, (xf - .318, belt - .165, -.05 + k * .065), (0, 180, 0))


def console(R, x0, x1, y0, y1, mat="mo_trim", seat="mo_seat", accent="mo_alloy", w=.105):
    """middle console from the dashboard (x1) back to the armrest (x0) with a gear lever, cups and a handbrake"""
    p = [(x1, y0 - .02), (x1, y1 + .06), (x1 - .16, y1 + .01), (x0 + .34, y1), (x0 + .32, y1 + .075), (x0, y1 + .085), (x0, y0 - .02)]
    m = extrude(rpoly(p, (0, .03, .06, .02, .03, .04, 0), 5), w * 2)
    R.add(m, mat)
    R.add(box(.30, .045, w * 1.9, .020), seat, (x0 + .16, y1 + .07, 0))
    gx = x1 - .24
    R.add(box(.17, .012, w * 1.5, .005), "mo_gloss", (gx, y1 + .004, 0))
    R.add(lathe([(.042, 0), (.030, .035), (.012, .065)], 14), "mo_leather_bk", (gx, y1 + .012, 0))
    R.add(tube([(gx, y1 + .06, 0), (gx - .015, y1 + .14, 0)], .008, 7), "mo_chrome")
    R.add(sphere(.027, 14, 9, 1.25), "mo_black", (gx - .018, y1 + .16, 0))
    for k in (0, 1):
        c = (gx - .155 - k * .09, y1 + .003, 0)
        R.add(lathe([(.040, 0), (.040, .008), (.034, .010), (.033, .001)], 18), accent, c)
        R.add(lathe([(.034, .003), (.001, .003)], 18), "mo_seal", c)


def cockpit(b, hip, zs=.37, rear=None, wheel=None, tilt=26, seatm="mo_seat", side_mat=None, rests=(-.40, .40), rh=.60, shelf=None):
    """all of the inside: dashboard, steering wheel, seats, belts, console, pedals, sun visors, middle mirror. b = the Body"""
    C, R = b.C, b.R
    belt, xf = C["cab"]["belt"], C["dash_x"]
    dash(R, xf, belt - .01, C.get("dash_w", b.w - .13), -zs)
    fl = C.get("floor", C["g"] + .10)
    console(R, hip[0] - .22, xf - .20, fl, hip[1] - .02, seat=seatm)
    for s in (-1, 1):
        bucket(R, (hip[0], hip[1], s * zs), seatm, belt=s, side_mat=side_mat)
    if rear is not None:
        rear_bench(R, rear[0], rear[1], rh, .50, seatm, rests)
        R.add(box(.52, rear[1] - .20 - fl + .06, rh * 1.96, .03), "mo_carpet", (rear[0] + .02, fl - .02, 0))
    W.steering(R, wheel, tilt, .185, "mo_leather_bk", "mo_trim", "mo_gloss", 3, length=.34)
    R.add(sphere(1, 18, 10).move(scale=(.062, .062, .026)), "mo_trim", part="wheel")
    for a in (22, 158):
        c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
        R.add(box(.045, .022, .012, .004, False), "mo_alloy", (c * .105, s_ * .105, .004), (0, 0, a), part="wheel")
    for k, z in enumerate((-.08, .02, .10)):
        R.add(box(.02, .07 if k else .09, .05, .006, False), "mo_iron", (xf - .10, fl + .13, -zs + z), (0, 0, 30))
        R.add(tube([(xf - .09, fl + .15, -zs + z), (xf - .02, fl + .30, -zs + z)], .008, 5), "mo_iron")
    s = C["screen_in"]                                             # (x, y) of the windscreen's upper edge inside
    R.add(box(.035, .055, .20, .016, False), "mo_black", (s[0] - .03, s[1] - .075, 0), (0, 8, -12))
    R.add(box(.004, .044, .185, .002, False), "mo_cut", (s[0] - .049, s[1] - .078, 0), (0, 8, -12))
    R.add(tube([(s[0] - .02, s[1] - .06, 0), (s[0] + .01, s[1] - .01, 0)], .008, 6), "mo_black")
    for z in (-zs, zs):
        R.add(box(.15, .016, .34, .007, False), "mo_lining", (s[0] - .12, s[1] - .012, z), (0, 0, -9))
    if shelf:
        x0, x1, y, w = shelf
        R.add(box(x1 - x0, .03, w * 2, .01), "mo_carpet", ((x0 + x1) / 2, y, 0))


def pipes(R, x, y, zs, r=.036, oval=1.0, mat="mo_chrome"):
    """exhaust ends"""
    for z in zs:
        R.add(xlathe([(r, -.16), (r, .0), (r * 1.10, .006), (r * 1.08, .018), (r * .92, .018), (r * .88, -.03), (r * .86, -.05), (.001, -.05)], 20).move(scale=(1, 1, oval)), mat, (x, y, z), (0, 180, 0))
        R.add(xlathe([(r * .87, -.045), (.001, -.045)], 18).move(scale=(1, 1, oval)), "mo_seal", (x, y, z), (0, 180, 0))


# ---------------------------------------------------------------- 1. family saloon
def _sedan(livery=None, text="", lights=False):
    r, ax, g = .335, (1.40, -1.38), .17
    C = dict(r=r, ax=ax, g=g, Ra=r * 1.145, zw=.80, tyre=.215,
             seatm="mo_seat_b", half=[(2.27, 0), (2.255, .34), (2.17, .62), (1.99, .80), (1.68, .885), (1.25, .905), (0, .910), (-1.20, .912), (-1.80, .895), (-2.13, .79), (-2.27, .58), (-2.32, .30), (-2.33, 0)],
             side=[(2.10, .20), (2.235, .29), (2.275, .44), (2.265, .60), (2.19, .715), (2.02, .795), (1.70, .870), (1.30, .930), (.95, .965), (.30, .965), (-.60, .985), (-1.40, 1.015), (-1.90, 1.045), (-2.15, 1.055), (-2.255, 1.02), (-2.27, .90), (-2.285, .74), (-2.33, .62), (-2.33, .44), (-2.25, .28), (-2.05, .20), (-1.3, .165), (0, .16), (1.3, .165)],
             crease=[(2.2, .74), (1.4, .80), (0, .835), (-1.4, .875), (-2.3, .90)], up=.36, scoop=.022, top=.085, crown=.085, hump=.016, screen_x=.98, back_x=-1.30,
             cab=dict(side=[(1.10, .84), (1.08, .955), (.78, 1.135), (.44, 1.315), (.14, 1.415), (-.22, 1.455), (-.62, 1.455), (-1.02, 1.405), (-1.42, 1.265), (-1.80, 1.080), (-1.95, .97), (-1.90, .84), (-.4, .80)],
                      hb=.795, hr=.590, belt=.985, roof=1.455, pw=1.30, bow=.055, xc=-.35, r=.11, crown=.09),
             screen=([(1.005, -.665), (1.005, .665), (1.345, .520), (1.345, -.520)], (.07, .07, .10, .10)), back=([(1.105, -.565), (1.105, .565), (1.355, .470), (1.355, -.470)], (.07, .07, .10, .10)),
             pillars=([(-.150, 1.005), (-.150, 1.372), (-.285, 1.376), (-.285, 1.005)],), cabin_x=(-1.62, .98), dash_x=.90, dash_w=.755, screen_in=(.36, 1.33), clad=.235)
    b = Body(C)
    R, B, A = b.R, b.B, b.A
    f, t = b.front, b.tail
    b.screens()
    b.quarter([(-1.165, 1.045), (-1.160, 1.265), (-1.33, 1.195), (-1.50, 1.095), (-1.52, 1.050)], (.03, .05, .1, .03, .03))
    yb, yt = 1.020, 1.355
    for s, n in ((-1, "l"), (1, "r")):
        b.door("door_f" + n, [(.80, .285), (.835, .60), (.86, .95), (.80, 1.060), (.50, 1.225), (.20, 1.365), (-.16, 1.398), (-.215, 1.396), (-.215, .285)],
               [([(.690, yb - .005), (.40, 1.190), (.12, 1.318), (-.135, 1.348), (-.135, yb)], (.03, .3, .12, .03, .03))], s, (.835, .60), (-.085, .885), (.70, 1.000), r=(.05, .4, .08, .03, .3, .12, .03, .02, .05))
        b.door("door_r" + n, [(-.225, .285), (-.225, 1.396), (-.55, 1.392), (-.90, 1.330), (-1.090, 1.265), (-1.115, .98), (-1.06, .80), (-.955, .62), (-.930, .285)],
               [([(-.300, yb), (-.300, 1.350), (-.58, 1.338), (-.90, 1.275), (-1.055, 1.215), (-1.070, yb + .015)], (.03, .03, .2, .2, .04, .03))], s, (-.235, .60), (-.93, .915), None, r=(.05, .02, .3, .3, .05, .06, .2, .2, .05), speaker=False)
    # nose: upper grille between the lamps, wide lower intake, corner vents
    b.grille(f, [(-19, .475), (19, .475), (24, .585), (22, .655), (-22, .655), (-24, .585)], .05, fins=(.505, .540, .575, .610, .637), frame="mo_chrome", fw=.0085, r=.03)
    b.grille(f, [(-27, .265), (27, .265), (22, .385), (-22, .385)], .05, fins=(.30, .335, .365), frame=None, r=.03)
    for sd in (-1, 1):
        q = [(sd * 34, .275), (sd * 50, .300), (sd * 51, .400), (sd * 46, .425), (sd * 33, .375)]
        b.grille(f, q if sd > 0 else q[::-1], .035, fins=(.300, .392), frame="mo_trim", fw=.006, r=.018)
        p = f.on([(39.5, .345)], -.020, sd)[0]
        A(xlathe([(.036, -.02), (.038, .010), (.032, .014), (.030, .004)], 18).move(tuple(p), (0, -sd * 34, 0)), "mo_chrome")
        A(xlathe([(.031, .002), (.022, .012), (.001, .015)], 18).move(tuple(p), (0, -sd * 34, 0)), "mo_eye")
    b.lamp(f, [(29, .600), (30, .690), (45, .742), (59, .792), (62, .772), (52, .665), (42, .610)], "head",
           strips=(([(30.5, .612), (41.5, .622), (51, .674), (60, .768)], .0095, "HEAD"), ([(33, .688), (45, .728), (57, .775)], .005, "mo_amber")), eyes=((36.5, .650, .031, 0), (45.5, .684, .031, 0)))
    b.lamp(t, [(33, .800), (31, .925), (45, .955), (62, .950), (63, .915), (55, .815)], "tail", strips=(([(34, .915), (46, .938), (61, .934)], .0095, "TAIL"), ([(35, .820), (53, .832), (60, .905)], .0075, "TAIL")), eyes=((41, .870, .026, "TAIL"), (49.5, .880, .026, "mo_amber")))
    b.panel(t, [(-47, .20), (47, .20), (44, .345), (34, .385), (-34, .385), (-44, .345)], "mo_trim")
    for z in (-.24, -.08, .08, .24):
        A(box(.16, .085, .014, .004, False).move((-2.235, .275, z), (0, 0, -22)), "mo_black")
    A(tube(t.on(crv([(-64, .640), (-40, .632), (0, .628), (40, .632), (64, .640)], 6), .0005), .008, 6), "PAINT")
    b.close()
    # joints: bonnet, wings to bumpers, boot, fuel flap
    hood = [(1.03, -.70), (1.45, -.665), (1.85, -.575), (2.06, -.44), (2.145, -.22), (2.155, 0), (2.145, .22), (2.06, .44), (1.85, .575), (1.45, .665), (1.03, .70)]
    b.joints([B.top(crv(hood, 6)), t.on(crv([(-29.5, .955), (-28.5, .80), (-24, .690), (0, .682), (24, .690), (28.5, .80), (29.5, .955)], 7)), B.top(crv([(-2.17, -.66), (-1.97, -.665), (-1.86, -.62), (-1.83, 0), (-1.86, .62), (-1.97, .665), (-2.17, .66)], 6))])
    for sd in (-1, 1):
        b.joints([f.on(crv([(61, .770), (66, .70), (71, .60)], 5), .001, sd), t.on(crv([(56, .812), (60, .70), (68, .62)], 5), .001, sd), B.side([(.70, .278), (-.88, .278)], sd)])
    e = rpoly([(-1.56, .80), (-1.56, .93), (-1.70, .935), (-1.70, .805)], .03, 5)
    b.joints([B.side(loop(e), 1, .002, .03)], .007)
    # trim: bright strip on the sill, badge ring, plates, wipers, aerial fin, exhausts
    p = B.front([(.700, 0), (.7001, 0)], 1, .001)[0]
    A(xlathe([(.043, 0), (.041, .010), (.030, .013), (.028, .006), (.001, .008)], 22).move(tuple(p), (0, 0, 24)), "mo_chrome")
    W.plate(R, tuple(B.front([(.425, 0), (.4251, 0)], 1, .012)[0]), 90, .40, .10)
    W.plate(R, tuple(B.front([(.80, 0), (.8001, 0)], -1, .010)[0]), -90, .40, .10)
    A(tube(B.front([(.868, -.24), (.868, .24)], -1, .010), .010, 6), "mo_chrome")
    for sd in (-1, 1):
        A(tube(t.on([(38, .432), (52, .440)], .001, sd, .03), .010, 6), "mo_red_hi")
    pipes(R, -2.325, .262, (-.50, .50), .030, 1.7)
    wipers(b, ((-.50, .05), (.08, .56)))
    fin_ = Solid(lambda x, y, z: rmax(rbox(x, y, z, (0, 0, 0), (.085, .060, .017), .016), (x * .62 + y * .9) - .045, .012), (-.12, -.08, -.04), (.12, .09, .04)).net((.018, .016, .010))
    A(fin_.move(tuple(b.B.top([(-.98, 0), (-.981, 0)], .02, None)[0])), "PAINT")
    rolling(R, ax, r, .215, C["zw"], "twin5")
    cockpit(b, (-.10, .535), .365, (-.98, .555), (.335, .885, -.365), 24, seatm="mo_seat_b", rh=.60, shelf=(-1.82, -1.22, 1.0, .60))
    if livery:
        dress(b, livery, text, lambda x: .655 - x * .022, .315, -.30, lights, .145)
    info = _info(b, (-.10, .535), .365, (-.98, .555), hinge="door_fl")
    return R, info


def wipers(b, spans, k=.0):
    """two wipers lying along the foot of the windscreen: spans = (z from, z to)"""
    o = np.array(b.C["screen"][0])
    y0 = o[:, 0].min()
    for z0, z1 in spans:
        e = b.B.front(np.c_[np.linspace(y0 + .020, y0 + .052, 7), np.linspace(z0, z1, 7)], 1, .014, None)
        b.A(tube(e, .007, 5), "mo_black")
        e = b.B.front([(y0 - .022, z0 + .10), (y0 + .038, (z0 + z1) / 2)], 1, .020, None)
        if len(e) == 2:
            b.A(tube(e, [.011, .007], 6), "mo_black")


def _info(b, hip, zs, rear, hinge="door_fl", side=65):
    """the measures a story needs, from the finished body"""
    C = b.C
    v = [m.v for m, mt, part, sh in b.R.p if part is None]
    lo, hi = np.min([q.min(0) for q in v], 0), np.max([q.max(0) for q in v], 0)
    r3 = lambda q: tuple(round(float(x), 3) for x in q)
    d = {"length": round(float(hi[0] - lo[0]), 2), "width": round(2 * b.w, 2), "height": round(float(hi[1]), 2), "wheel_r": C["r"], "wheelbase": round(C["ax"][0] - C["ax"][1], 3), "track": round(2 * C["zw"], 2),
         "wheels": ["w0", "w1", "w2", "w3"], "steer": ["fl", "fr"], "driver": r3((hip[0], hip[1], -zs)), "passenger": r3((hip[0], hip[1], zs)), "steering": r3(b.R.n["wheel"][0]) if "wheel" in b.R.n else None,
         "doors": {k: {"hinge": r3(b.R.n[k][0]), "open": -side if sd < 0 else side} for k, (q, sd) in b.doors.items()}}
    d["seats"] = [d["driver"], d["passenger"]] + ([r3((rear[0], rear[1], z)) for z in (-.36, .36)] if rear else [])
    d["door"] = {"part": hinge, **d["doors"][hinge]} if hinge in d["doors"] else None
    d["roof"] = round(float(np.nanmax(b.B.top([(C["cab"]["xc"], 0), (C["cab"]["xc"] - .001, 0)], 0, None)[:, 1])), 3)
    return d


def _set(S, key, fn, at, yaw, node, color, lights, args=(), door=None, extra=None):
    """sets a finished vehicle down in its colours; lights: glowing lamps and two pools of light"""
    mats(S)
    R, info = _made(key, fn, *args)
    body = W.paintm(S, color)
    P = dict(PAINT=body, DOOR=W.paintm(S, door) if door else body, HEAD="mo_head_on" if lights else "mo_drl", TAIL="mo_tail_on" if lights else "mo_red_hi", **(extra or {}))
    W.put(S, R, at, yaw, node, P)
    if lights:
        M = trs(at, (0, yaw, 0))
        L = info["length"] / 2
        for p, c, k, rg in (((L + 1.5, .75, 0), "#ffe2ac", 9.0, 9.0), ((-L - .7, .7, 0), "#ff4a3a", 3.0, 4.0)):
            S.lamp((M @ np.r_[p, 1])[:3], c, k, rg)
    return dict(info)


# ---------------------------------------------------------------- liveries: a band along the sides, a word on the front doors, a sign or a light bar on the roof
LIVERY = {                                                         # body colour, word
    "taxi": ("#f3b01c", "TAXI"), "police": ("#eef0f2", "POLICE"), "service": ("#f4f1ea", "SERVICE")}


def split(m, B):
    """every triangle into four, laid on the body again"""
    e = np.sort(np.vstack([m.i[:, [0, 1]], m.i[:, [1, 2]], m.i[:, [2, 0]]]), 1)
    u, iv = np.unique(e, axis=0, return_inverse=True)
    n, k = len(m.v), len(m.i)
    a, b, c = (iv.ravel()[k * j:k * (j + 1)] + n for j in range(3))
    v = np.vstack([m.v, (m.v[u[:, 0]] + m.v[u[:, 1]]) / 2])
    v[n:] -= B.grad(v[n:]) * np.clip(B.at(v[n:]), -.02, .02)[:, None]
    q = np.vstack([m.n, (m.n[u[:, 0]] + m.n[u[:, 1]]) / 2])
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    return Mesh(v, np.vstack([np.stack([m.i[:, 0], a, c], 1), np.stack([m.i[:, 1], b, a], 1), np.stack([m.i[:, 2], c, b], 1), np.stack([a, b, c], 1)]), q)


def dress(b, livery, text, line, xt, top_x, lights, h=.15):
    """paints a livery on a finished body. line(x) = height of the band's middle, xt = middle of the word on the front doors, top_x = place on the roof"""
    B, A = b.B, b.A
    side = lambda p: np.abs(p[:, 2]) - b.w * .72

    def band(g, mat, off, fineness=0):
        for m, part in b.skins:
            q = keep(keep(m, side), lambda p: .16 - np.abs(p[:, 1] - line(p[:, 0])))
            for _ in range(fineness):
                q = split(q, B) if q is not None else None
            q = keep(q, g, B)
            if q is not None:
                A(shift(q, off), mat, part, False)
    v = lambda p: p[:, 1] - line(p[:, 0])
    if livery == "taxi":
        s = .070
        band(lambda p: s + .012 - np.abs(v(p)), "mo_white", .0022)
        band(lambda p: np.minimum(np.sin(p[:, 0] / s * PI) * np.sin(v(p) / s * PI) * .03, s - np.abs(v(p))), "mo_ink", .0040, 2)
    elif livery == "police":
        band(lambda p: .105 - np.abs(v(p)), "mo_band", .0022)
        band(lambda p: .013 - np.abs(v(p) + .128), "mo_yellow", .0022, 1)
    else:
        band(lambda p: .105 - np.abs(v(p)), "mo_orange", .0022)
        band(lambda p: np.minimum(np.sin((p[:, 0] + v(p) * .9) / .105 * PI) * .03, np.minimum(.105 - np.abs(v(p)), -1.02 - p[:, 0])), "mo_ink", .0040, 1)
    if text:
        ht = h if livery != "taxi" else h * .95
        for sd, n in ((-1, "door_fl"), (1, "door_fr")):
            y = float(line(np.array([xt]))[0]) - (0 if livery != "taxi" else .185)
            A(word(text, b.on_side(sd, xt, y, .0060), ht), "mo_ink" if livery != "police" else "mo_white", n, False)
    # roof: a lit sign, or a bar with two coloured lamps and a clear one between them
    p = B.top([(top_x, 0), (top_x - .001, 0)], 0, None)[0]
    e = [B.top([(top_x, z), (top_x - .001, z)], 0, None)[0] for z in (-.40, .40)]
    if livery == "taxi":
        f = lambda x, y, z: rmax(rbox(x, y, z, (0, .085, 0), (.095, .095, .30), .030), np.abs(x) + y * .28 - .105, .03)
        m = Solid(f, (-.14, -.03, -.34), (.14, .22, .34)).net((.022, .020, .030))
        o = np.array([p[0], p[1] + .022, 0])
        A(m.move(tuple(o)), "SIGN")
        A(box(.24, .030, .50, .012).move((p[0], p[1] - .004, 0)), "mo_black")
        A(tube(np.array([(.0965, .030, -.27), (.0965, .030, .27)]) + o, .007, 5), "mo_ink")
        A(tube(np.array([(-.0965, .030, -.27), (-.0965, .030, .27)]) + o, .007, 5), "mo_ink")
        w = word_flat(text or "TAXI", .092, .012)
        k = min(1.0, .50 / max(float(np.ptp(w.v[:, 0])), .01))
        for sg in (1, -1):
            A(w.move((0, 0, 0), (0, 0, 0), (k, k, 1)).move((0, 0, 0), (-15.6, 0, 0)).move((0, 0, 0), (0, 90 * sg, 0)).move(tuple(o + [sg * .0855, .100, 0])), "mo_ink")
        return
    y = min(q[1] for q in e) - .004
    c = np.array([p[0], p[1] + .030, 0])
    for q, s in zip(e, (-1, 1)):                                   # feet
        A(box(.16, c[1] - y + .01, .05, .012).move((p[0], y, s * .40)), "mo_black")
    A(box(.24, .030, 1.12, .012).move(tuple(c)), "mo_black")
    A(box(.17, .058, .24, .018).move(tuple(c + [0, .026, 0])), "mo_eye")
    for s, n in ((-1, "l"), (1, "r")):
        m = Solid(lambda x, y, z: rbox(x, y, z, (0, .052, s * .345), (.108, .050, .215), .042), (-.15, -.03, s * .345 - .26), (.15, .14, s * .345 + .26)).net((.024, .020, .030))
        lens = "BEACON" + n.upper()
        A(m.move(tuple(c + [0, .022, 0])), lens)
        for k in (-.11, 0, .11):                                   # ribs of the lens
            A(tube(crv([(.110, .035, 0), (.106, .080, 0), (.060, .1035, 0), (-.060, .1035, 0), (-.106, .080, 0), (-.110, .035, 0)], 4) + c + [0, .022, s * .345 + k], .0045, 5), lens)
        if lights:                                                 # a bright core and a halo: scale the part to 0 and 1 to flash it
            b.R.part("flash_" + n, tuple(c + [0, .078, s * .345]))
            b.R.add(m.move((0, -.0555, -s * .345)).move(scale=(1.02, 1.04, 1.01)), "FLASH" + n.upper(), part="flash_" + n, shadow=False)
            for r, _ in ((.20, 0), (.32, 0)):
                b.R.add(sphere(r, 14, 9).move(scale=(1, .8, 1.5)), "HALO" + n.upper(), part="flash_" + n, shadow=False)


def _colours(livery, lights):
    """the paints a livery needs in place of its placeholders"""
    amber = livery == "service"
    return dict(SIGN="mo_sign_on" if lights else "mo_white", BEACONL="mo_beacon_a" if amber else "mo_beacon_l", BEACONR="mo_beacon_a" if amber else "mo_beacon_r",
                FLASHL="mo_flash_a" if amber else "mo_flash_l", FLASHR="mo_flash_a" if amber else "mo_flash_r", HALOL="mo_halo_a" if amber else "mo_halo_l", HALOR="mo_halo_a" if amber else "mo_halo_r")


def _liveried(S, name, fn, at, yaw, node, color, lights, livery, text):
    if livery is None:
        return _set(S, (name,), fn, at, yaw, node, color, lights)
    if livery not in LIVERY:
        raise ValueError(f"livery is None or one of {', '.join(LIVERY)}")
    c, t = LIVERY[livery]
    d = _set(S, (name, livery, t if text is None else text, bool(lights)), fn, at, yaw, node, color if color else c, lights, (livery, t if text is None else text, bool(lights)), extra=_colours(livery, lights))
    if livery != "taxi":
        d["flash"] = ["flash_l", "flash_r"] if lights else []
    return d


def sedan(S, at=(0, 0, 0), yaw=0, node=None, color=None, livery=None, text=None, lights=False):
    """present-day family saloon, 4.6 m. livery: None, taxi (chequers, lit roof sign), police or service (band, word, light bar); text = the word on the front doors, "" = none.
    Parts: w0..w3 spin on z (r .335; the front pair sits in fl, fr: rot y steers up to 32), door_fl door_rl rot y 0 shut to -65 open, door_fr door_rr 0 to 65, wheel rot (-24, -90, a).
    lights=True: lamps shine; the light bar gets parts flash_l, flash_r (scale .001 = dark, 1 = bright)"""
    return _liveried(S, "sedan", _sedan, at, yaw, node, color or (None if livery else "#a8242c"), lights, livery, text)


# ---------------------------------------------------------------- 2. family 4x4
def _suv(livery=None, text="", lights=False):
    r, ax, g = .375, (1.45, -1.40), .23
    C = dict(r=r, ax=ax, g=g, Ra=r * 1.15, zw=.815, tyre=.235, h=(.048, .043, .044), seatm="mo_leather", tint="mo_glass_dk",
             half=[(2.30, 0), (2.29, .42), (2.225, .70), (2.05, .875), (1.72, .940), (1.25, .952), (0, .955), (-1.30, .955), (-1.95, .935), (-2.24, .81), (-2.34, .56), (-2.365, .28), (-2.37, 0)],
             side=[(2.08, .28), (2.25, .37), (2.31, .54), (2.315, .78), (2.27, .945), (2.12, 1.020), (1.70, 1.065), (1.25, 1.10), (.95, 1.115), (.30, 1.11), (-.80, 1.12), (-1.70, 1.14), (-2.18, 1.14), (-2.29, 1.08), (-2.31, .92), (-2.325, .78), (-2.375, .69), (-2.375, .50), (-2.29, .35), (-2.05, .265), (-1.3, .225), (0, .22), (1.3, .225)],
             crease=[(2.25, .945), (1.4, .965), (0, .975), (-1.4, .990), (-2.3, 1.00)], up=.34, scoop=.022, top=.080, crown=.075, hump=.020, hw=.56, screen_x=1.02, back_x=-1.50, tuck=.46, low=.7,
             cab=dict(side=[(1.16, .98), (1.13, 1.105), (.88, 1.295), (.60, 1.495), (.34, 1.630), (0, 1.690), (-.5, 1.712), (-1.20, 1.700), (-1.75, 1.655), (-2.00, 1.575), (-2.14, 1.38), (-2.24, 1.13), (-2.20, .98), (-.4, .95)],
                      hb=.850, hr=.675, belt=1.125, roof=1.712, pw=1.45, bow=.045, xc=-.5, r=.11, crown=.08),
             screen=([(1.155, -.715), (1.155, .715), (1.545, .585), (1.545, -.585)], (.07, .07, .10, .10)), back=([(1.215, -.605), (1.215, .605), (1.545, .530), (1.545, -.530)], (.06, .06, .10, .10)),
             pillars=([(-.105, 1.15), (-.105, 1.595), (-.250, 1.60), (-.250, 1.15)], [(-1.070, 1.16), (-1.050, 1.59), (-1.21, 1.585), (-1.25, 1.16)]), cabin_x=(-2.05, 1.05), dash_x=1.00, dash_w=.80, screen_in=(.50, 1.545),
             clad=.455, guard=.026, guardm="mo_trim", brite="mo_chrome", lip=.026)
    b = Body(C)
    R, B, A = b.R, b.B, b.A
    f, t = b.front, b.tail
    b.screens()
    b.quarter([(-1.245, 1.175), (-1.220, 1.560), (-1.60, 1.525), (-1.83, 1.425), (-1.945, 1.195)], (.03, .05, .1, .1, .05))
    yb = 1.160
    for s, n in ((-1, "l"), (1, "r")):
        b.door("door_f" + n, [(.865, .385), (.900, .72), (.930, 1.08), (.860, 1.215), (.565, 1.430), (.320, 1.575), (-.10, 1.628), (-.175, 1.630), (-.175, .385)],
               [([(.755, yb - .005), (.500, 1.360), (.255, 1.510), (-.085, 1.570), (-.085, yb)], (.03, .3, .15, .03, .03))], s, (.900, .72), (-.035, 1.045), (.755, 1.150), r=(.05, .4, .08, .03, .3, .15, .03, .02, .05))
        b.door("door_r" + n, [(-.185, .385), (-.185, 1.630), (-.60, 1.638), (-1.05, 1.618), (-1.125, 1.610), (-1.170, 1.13), (-1.115, .93), (-.965, .66), (-.935, .385)],
               [([(-.270, yb), (-.270, 1.572), (-.62, 1.580), (-1.035, 1.560), (-1.070, yb + .010)], (.03, .03, .3, .04, .03))], s, (-.195, .72), (-.955, 1.060), None, r=(.05, .02, .3, .3, .05, .06, .2, .2, .05), speaker=False)
    # nose: tall grille with upright blades, thin lamps on top, deep lamps under them, a bright guard below
    b.grille(f, [(-17, .575), (17, .575), (22, .70), (21, .885), (-21, .885), (-22, .70)], .055, bars=np.arange(-20, 20.1, 2.5), fins=(.735,), fin="mo_alloy", frame="mo_gloss", fw=.014, r=.035, finw=.016)
    b.lamp(f, [(24.5, .835), (24.0, .890), (44, .925), (61, .930), (62, .905), (45, .862)], "head", strips=(([(26, .862), (44, .892), (60, .916)], .0095, "HEAD"),), depth=.035)
    b.lamp(f, [(29, .610), (28.5, .745), (44, .775), (48, .740), (45, .625)], "head", strips=(([(31, .630), (44, .643)], .006, "mo_amber"),), eyes=((33.5, .690, .036, 0), (41.0, .700, .036, 0)), depth=.06)
    b.grille(f, [(-20, .355), (20, .355), (17, .445), (-17, .445)], .045, fins=(.385, .415), frame=None, r=.02)
    b.panel(f, [(-52, .20), (52, .20), (50, .52), (24, .52), (17, .47), (-17, .47), (-24, .52), (-50, .52)], "mo_trim")
    for sd in (-1, 1):
        p = f.on([(34, .435)], -.006, sd)[0]
        A(xlathe([(.052, -.02), (.054, .012), (.044, .018), (.042, .006)], 20).move(tuple(p), (0, -sd * 28, 0)), "mo_black")
        A(xlathe([(.043, .004), (.030, .016), (.001, .020)], 20).move(tuple(p), (0, -sd * 28, 0)), "mo_eye")
    b.lamp(t, [(37, .845), (35.5, 1.040), (47, 1.070), (66, 1.060), (66, 1.020), (54, .985), (51, .850)], "tail", strips=(([(38, 1.028), (50, 1.046), (65, 1.040)], .010, "TAIL"), ([(38.5, .862), (38.2, 1.0)], .009, "TAIL")), eyes=((44, .905, .026, "mo_amber"), (43.6, .975, .026, "TAIL")))
    b.panel(t, [(-60, .20), (60, .20), (58, .50), (34, .53), (-34, .53), (-58, .50)], "mo_trim")
    b.close()
    hood = [(1.07, -.765), (1.45, -.745), (1.85, -.660), (2.09, -.53), (2.185, -.30), (2.195, 0), (2.185, .30), (2.09, .53), (1.85, .660), (1.45, .745), (1.07, .765)]
    b.joints([B.top(crv(hood, 6)), t.on(crv([(-36, 1.105), (-35, .85), (-32, .655), (-26, .590), (0, .580), (26, .590), (32, .655), (35, .85), (36, 1.105)], 7)), B.front(crv([(1.12, -.66), (1.35, -.63), (1.575, -.56)], 5), -1), B.front(crv([(1.12, .66), (1.35, .63), (1.575, .56)], 5), -1)])
    for sd in (-1, 1):
        b.joints([f.on(crv([(63, .905), (68, .78), (73, .62), (75, .50)], 5), .001, sd), t.on(crv([(60, 1.0), (66, .80), (72, .60)], 5), .001, sd)])
        A(box(1.62, .055, .13, .022, False).move((.02, .345, sd * .915)), "mo_trim")                # step under the doors
        A(many(box(1.40, .008, .012, .003, False), [((.02, .376, sd * (.89 + k * .026)), (0, 0, 0), 1) for k in range(3)]), "mo_black")
        # roof rails on three feet
        z = sd * .570
        e = B.top([(.02, z), (-.10, z), (-.35, z), (-.8, z), (-1.25, z), (-1.58, z), (-1.70, z)], 0, None)
        e[:, 1] += [-.01, .030, .052, .052, .052, .030, -.01]
        A(tube(crv(e, 6), .017, 8), "mo_alloy")
        for x in (-.35, -1.25):
            p = B.top([(x, z), (x - .001, z)], 0, None)[0]
            A(box(.09, .055, .028, .010).move(tuple(p - [0, .006, 0])), "mo_alloy")
    for x in (-.45, -1.15):                                        # cross bars
        p = B.top([(x, .57), (x, .5701)], 0, None)[0]
        A(box(.075, .022, 1.12, .009, False).move((x, p[1] + .062, 0)), "mo_black")
    b.joints([B.side(loop(rpoly([(-1.62, .88), (-1.62, 1.03), (-1.78, 1.035), (-1.78, .885)], .035, 5)), 1, .002, .03)], .007)
    p = f.on([(0, .80)], .001)[0]
    A(xlathe([(.052, -.05), (.052, .004), (.048, .012), (.036, .015), (.034, .008), (.001, .010)], 24).move(tuple(p)), "mo_chrome")
    W.plate(R, tuple(f.on([(0, .525)], .012)[0]), 90, .42, .10)
    W.plate(R, tuple(B.front([(.785, 0), (.7851, 0)], -1, .010)[0]), -90, .42, .10)
    A(tube(B.front([(.865, -.26), (.865, .26)], -1, .010), .012, 6), "mo_chrome")
    A(bar([(f.on([(a, .330)], .002)[0], (0, .040, 0), (.016, 0, 0)) for a in np.linspace(-26, 26, 9)]), "mo_alloy")     # bright guards, front and back
    A(bar([(t.on([(a, .340)], .002)[0], (0, .040, 0), (-.016, 0, 0)) for a in np.linspace(-26, 26, 9)]), "mo_alloy")
    for sd in (-1, 1):
        A(tube(t.on([(38, .565), (54, .575)], .001, sd, .03), .011, 6), "mo_red_hi")
    V = np.array([[(-1.93 - a, 1.625 - a * .16 - .035 * abs(z / .56) ** 3, z) for z in np.linspace(-.56, .56, 11)] for a in (0, .10, .20, .225)])         # lip over the rear window
    A(W.facing(sheet(V), (-2, 9, 0)), "PAINT")
    A(W.facing(sheet(V - [0, .024, 0]), (-2, -9, 0)), "PAINT")
    A(tube(V[-1] - [0, .012, 0], .0125, 6), "PAINT")
    for q in (V[:, 0], V[:, -1]):
        A(tube(q - [0, .012, 0], .0125, 6), "PAINT")
    A(tube([(-2.158, 1.592, -.18), (-2.158, 1.592, .18)], .008, 6), "TAIL")
    A(tube(B.front([(1.205, .03), (1.30, .24)], -1, .018), .009, 6), "mo_black")
    pipes(R, -2.34, .315, (.55,), .036, 1.5)
    wipers(b, ((-.54, .04), (.08, .62)))
    rolling(R, ax, r, .235, C["zw"], "block6", bead=.68)
    cockpit(b, (-.05, .715), .39, (-.98, .745), (.395, 1.055, -.39), 27, seatm="mo_leather", rh=.64, rests=(-.43, 0, .43))
    A(box(.70, .03, 1.16, .01).move((-1.68, .60, 0)), "mo_carpet")
    for sd in (-1, 1):
        A(box(1.0, .42, .20, .05).move((-1.55, .55, sd * .73)), "mo_trim")
    if livery:
        dress(b, livery, text, lambda x: .745 - x * .014, .370, -.62, lights, .155)
    info = _info(b, (-.05, .715), .39, (-.98, .745))
    return R, info


def suv(S, at=(0, 0, 0), yaw=0, node=None, color=None, livery=None, text=None, lights=False):
    """present-day family 4x4 with roof rails, 4.7 m, 1.76 m high. Settings and parts as sedan (wheels r .375, doors 65 degrees, wheel rot (-27, -90, a))"""
    return _liveried(S, "suv", _suv, at, yaw, node, color or (None if livery else "#2f6b8f"), lights, livery, text)


# ---------------------------------------------------------------- 3. low two-seat coupe
def _sports():
    r, ax, g = .340, (1.36, -1.20), .125
    C = dict(r=r, ax=ax, g=g, Ra=r * 1.125, zw=.80, tyre=.24, h=(.045, .036, .042), seatm="mo_leather_bk",
             half=[(2.16, 0), (2.135, .36), (2.03, .66), (1.83, .85), (1.50, .930), (1.10, .930), (.40, .895), (-.30, .895), (-.85, .930), (-1.35, .960), (-1.75, .940), (-2.00, .83), (-2.12, .58), (-2.155, .30), (-2.165, 0)],
             side=[(1.96, .155), (2.14, .215), (2.175, .34), (2.15, .470), (2.02, .580), (1.72, .680), (1.32, .755), (.95, .815), (.60, .845), (0, .840), (-.70, .860), (-1.20, .885), (-1.65, .900), (-1.95, .905), (-2.07, .885), (-2.085, .80), (-2.10, .64), (-2.155, .50), (-2.13, .33), (-1.95, .20), (-1.2, .13), (0, .125), (1.2, .13)],
             crease=[(2.1, .60), (1.4, .66), (.4, .66), (-.6, .70), (-1.4, .78), (-2.2, .80)], up=.40, scoop=.030, top=.075, crown=.10, hump=.022, hw=.46, screen_x=.80, back_x=-.95, tuck=.33, low=1.2, sill=.016,
             worms=([(1.86, .555, .70, .125), (1.62, .625, .735, .150), (1.34, .660, .750, .160), (1.00, .660, .745, .135), (.62, .640, .735, .09)], [(-.45, .640, .735, .09), (-.85, .710, .755, .150), (-1.18, .745, .765, .180), (-1.55, .755, .750, .160), (-1.95, .765, .67, .10)]),
             cab=dict(side=[(.98, .72), (.95, .825), (.62, .960), (.28, 1.090), (-.02, 1.170), (-.36, 1.205), (-.70, 1.185), (-1.10, 1.085), (-1.50, .975), (-1.86, .900), (-1.80, .72), (-.4, .68)],
                      hb=.755, hr=.545, belt=.865, roof=1.205, pw=1.35, bow=.070, xc=-.25, r=.10, crown=.09), weld=.06,
             screen=([(.880, -.645), (.880, .645), (1.115, .470), (1.115, -.470)], (.06, .06, .09, .09)), back=([(.985, -.40), (.985, .40), (1.135, .425), (1.135, -.425)], (.05, .05, .07, .07)),
             pillars=([(-.425, .890), (-.395, 1.125), (-.565, 1.110), (-.600, .905)],), cabin_x=(-.98, .84), dash_x=.76, dash_w=.72, screen_in=(.14, 1.075), clad=.200, guard=.008, brite="mo_gloss", deep=.38)
    b = Body(C)
    R, B, A = b.R, b.B, b.A
    f, t = b.front, b.tail
    b.screens()
    b.quarter([(-.590, .910), (-.570, 1.095), (-.80, 1.045), (-1.00, .965), (-1.02, .930)], (.03, .04, .1, .04, .03))
    for s, n in ((-1, "l"), (1, "r")):
        b.door("door_f" + n, [(.675, .245), (.720, .50), (.735, .775), (.660, .900), (.36, 1.030), (.06, 1.130), (-.34, 1.163), (-.480, 1.158), (-.535, .88), (-.520, .62), (-.455, .245)],
               [([(.535, .880), (.29, 1.000), (.05, 1.083), (-.32, 1.118), (-.395, 1.114), (-.420, .893)], (.03, .3, .3, .05, .03, .03))], s, (.720, .50), (-.30, .770), (.52, .870), r=(.06, .4, .07, .05, .3, .3, .05, .03, .2, .2, .06), depth=.045)
    # nose: one wide low mouth, slim lamps, blade splitter
    b.grille(f, [(-23, .265), (23, .265), (30, .325), (24, .435), (-24, .435), (-30, .325)], .07, fins=(.300, .345, .390), bars=(-15, 0, 15), frame="mo_gloss", fw=.010, r=.035)
    for sd in (-1, 1):
        q = [(sd * 35, .235), (sd * 54, .270), (sd * 55, .415), (sd * 49, .430), (sd * 38, .345)]
        b.grille(f, q if sd > 0 else q[::-1], .05, fins=(.29, .335, .38), frame=None, r=.02)
    b.lamp(f, [(31, .475), (31.5, .535), (47, .610), (63, .680), (66, .672), (56, .590), (44, .505)], "head", strips=(([(33, .492), (44, .520), (55, .598), (64, .667)], .009, "HEAD"), ([(34, .532), (47, .590), (61, .662)], .0045, "mo_amber")), eyes=((38.5, .527, .025, 0), (46.5, .562, .025, 0)), depth=.045)
    b.lamp(t, [(20, .775), (20, .832), (48, .850), (66, .842), (67, .812), (52, .782)], "tail", strips=(([(22, .803), (48, .816), (65, .826)], .013, "TAIL"),), depth=.05)
    b.grille(t, [(-18.5, .785), (18.5, .785), (18.5, .822), (-18.5, .822)], .03, frame=None, back="mo_gloss", r=.012)
    b.panel(t, [(-52, .14), (52, .14), (47, .40), (24, .43), (-24, .43), (-47, .40)], "mo_gloss")
    # air intakes behind the doors
    for sd in (-1, 1):
        o = np.array([(-.615, .400), (-.610, .590), (-.700, .655), (-.775, .610), (-.735, .430)])
        q = Prof(rpoly(o, .03, 5))
        g_ = lambda p: np.where(p[:, 2] * sd > .4, q(p[:, 0], p[:, 1]), 1.0)
        p_ = b.cutout(g_)
        A(rim(b.m, 0, .07, lambda p: np.abs(g_(p)) < .004), "mo_gloss")
        A(shift(p_, -.07), "mo_seal")
        A(tube(loop(B.side(fine(rpoly(o, .03, 5), .05), sd, .001, None)), .007, 6, caps=False), "mo_gloss")
        for y in (.46, .515, .57):
            A(tube(B.side([(-.62, y), (-.76, y + .015)], sd, -.022, .04), .009, 6), "mo_gloss")
    b.close()
    hood = [(.98, -.52), (1.35, -.505), (1.72, -.42), (1.93, -.26), (1.965, 0), (1.93, .26), (1.72, .42), (1.35, .505), (.98, .52)]
    b.joints([B.top(crv(hood, 6)), t.on(crv([(-60, .872), (-54, .73), (-40, .665), (0, .650), (40, .665), (54, .73), (60, .872)], 7)), B.top(crv([(-1.93, -.62), (-1.62, -.56), (-1.52, 0), (-1.62, .56), (-1.93, .62)], 6))])
    for sd in (-1, 1):
        b.joints([f.on(crv([(68, .655), (74, .56), (79, .50)], 5), .001, sd), t.on(crv([(66, .80), (74, .62)], 5), .001, sd)])
        for k in range(3):                                         # slots in the bonnet
            e = B.top([(1.30 + k * .075, sd * .24), (1.33 + k * .075, sd * .40)], .002, .04)
            A(tube(e, .010, 6), "mo_seal")
        A(box(1.55, .035, .15, .012, False).move((.06, .150, sd * .87)), "mo_gloss")                 # sill blade
        e = f.on(crv([(4, .172), (30, .172), (52, .185), (66, .20)], 5), .012, sd)
        A(tube(e, .013, 7), "mo_gloss")
    for z in (-.34, -.17, 0, .17, .34):                            # upright blades under the tail
        A(box(.24, .115, .012, .004, False).move((-2.03, .215, z), (0, 0, -20)), "mo_black")
    # wing on two feet
    zz = np.linspace(-.72, .72, 13)
    W_ = np.array([[(-1.90 + dx - .05 * (z / .72) ** 2, 1.000 + dy - .012 * (z / .72) ** 4, z) for z in zz] for dx, dy in ((.0, .0), (-.02, .014), (-.10, .020), (-.19, .034), (-.215, .042), (-.20, .026), (-.10, .004), (-.02, -.008), (.0, .0))])
    A(sheet(W_).outward((-2.0, 1.012, 0)), "PAINT")
    for s in (-1, 1):
        A(extrude(rpoly([(-1.93, .860), (-2.05, .868), (-2.10, 1.015), (-1.94, 1.004)], .012, 4), .016).move((0, 0, s * .42)), "mo_gloss")
        A(extrude(rpoly([(-1.915, .965), (-2.165, .985), (-2.165, 1.065), (-1.930, 1.030)], .018, 4), .014).move((0, 0, s * .725)), "PAINT")
    p = f.on([(0, .500)], .001)[0]
    A(xlathe([(.036, -.03), (.034, .008), (.024, .011), (.022, .005), (.001, .007)], 22).move(tuple(p), (0, 0, 40)), "mo_chrome")
    W.plate(R, tuple(B.front([(.560, 0), (.5601, 0)], -1, .012)[0]), -90, .40, .10)
    pipes(R, -2.185, .325, (-.115, .115), .048)
    A(box(.12, .16, .42, .05, False).move((-2.10, .325, 0)), "mo_iron")
    wipers(b, ((-.52, .02), (.06, .54)))
    rolling(R, ax, r, (.235, .275), (.80, .81), "turbine", "mo_alloy_dk", bead=.765)
    cockpit(b, (-.22, .365), .36, None, (.200, .725, -.36), 17, seatm="mo_leather_bk", side_mat="mo_caliper")
    A(box(.05, .52, 1.24, .02).move((-.72, .235, 0), (0, 0, 12)), "mo_carpet")                       # wall behind the seats
    A(box(.60, .03, 1.16, .01).move((-1.00, .830, 0)), "mo_carpet")
    for z in (-.36, .36):                                          # hoops behind the headrests
        A(tube(crv([(-.66, .80, z - .17), (-.67, 1.02, z - .14), (-.67, 1.07, z), (-.67, 1.02, z + .14), (-.66, .80, z + .17)], 5), .020, 8), "mo_gloss")
    info = _info(b, (-.22, .365), .36, None, side=62)
    return R, info


def sports(S, at=(0, 0, 0), yaw=0, node=None, color="#f0a51e", lights=False):
    """low two-seat sports coupe, 4.3 m"""
    return _set(S, ("sports",), _sports, at, yaw, node, color, lights)


# ---------------------------------------------------------------- 5. delivery van
def parcel(A, at, size, yaw=0, k=0):
    """a cardboard parcel with tape, a label and a printed arrow"""
    w, h, d = size
    M = lambda m: m.move(at, (0, yaw, 0))
    A(M(box(w, h, d, .008)), "mo_card" if k % 2 else "mo_card_b")
    A(M(box(w + .003, .003, .055, 0).move((0, h - .001, 0))), "mo_tape")
    for s in (-1, 1):
        A(M(box(.003, h * .34, .055, 0).move((s * w / 2, h * .66, 0))), "mo_tape")
    A(M(box(.13, .003, .09, 0).move((w * .20, h, d * .24))), "mo_white")
    A(M(box(.13, .09, .003, 0).move((-w * .15, h * .45, d / 2))), "mo_white")
    A(M(box(.09, .010, .004, 0).move((-w * .15, h * .45 + .055, d / 2))), "mo_ink")


def _van(text, load):
    r, ax, g = .350, (1.74, -1.56), .25
    C = dict(r=r, ax=ax, g=g, Ra=r * 1.15, zw=.86, tyre=.215, h=(.056, .050, .050), seatm="mo_seat", floor=.50,
             half=[(2.68, 0), (2.665, .46), (2.58, .78), (2.36, .945), (1.95, .995), (1.40, 1.005), (0, 1.005), (-2.20, 1.005), (-2.52, .985), (-2.665, .90), (-2.70, .60), (-2.71, .30), (-2.71, 0)],
             side=[(2.42, .29), (2.62, .38), (2.685, .56), (2.68, .80), (2.62, .99), (2.45, 1.115), (2.18, 1.225), (1.99, 1.33), (1.80, 1.52), (1.56, 1.76), (1.34, 1.96), (1.14, 2.10), (.88, 2.185), (.40, 2.235), (-.60, 2.265), (-1.70, 2.265), (-2.45, 2.235), (-2.63, 2.15), (-2.675, 1.95), (-2.69, 1.30), (-2.705, .78), (-2.715, .50), (-2.63, .33), (-2.3, .265), (0, .24), (2.0, .25)],
             crease=[(2.6, .98), (1.4, 1.03), (0, 1.05), (-2.7, 1.06)], up=.055, up2=.05, scoop=.018, top=.13, crown=.035, hump=.018, hw=.60, screen_x=2.05, tuck=.50, low=.6, sill=.012,
             press=([(-1.06, 1.28), (-1.06, 1.98), (-2.42, 1.98), (-2.42, 1.28)], [(-1.98, .62), (-1.98, .92), (-2.45, .92), (-2.45, .62)]), dent=.016,
             cab=dict(belt=1.30, roof=2.27, xc=-.5), screen=([(1.375, -.865), (1.375, .865), (2.030, .760), (2.030, -.760)], (.07, .07, .12, .12)),
             pillars=(), cabin_x=(.36, 1.92), dash_x=1.86, dash_w=.86, screen_in=(1.20, 2.02), clad=.455, guard=.022, guardm="mo_trim", brite="mo_trim", lip=.022)
    b = Body(C)
    R, B, A = b.R, b.B, b.A
    f, t = b.front, b.tail
    b.screens()
    b.quarter([(1.440, 1.375), (1.440, 1.640), (1.735, 1.375)], (.04, .04, .05))
    for s, n in ((-1, "l"), (1, "r")):
        b.door("door_f" + n, [(1.270, .420), (1.300, .80), (1.365, 1.28), (1.340, 1.66), (1.16, 1.88), (.98, 2.000), (.80, 2.045), (.385, 2.060), (.385, .420)],
               [([(1.265, 1.345), (1.245, 1.625), (1.08, 1.815), (.93, 1.920), (.78, 1.955), (.475, 1.965), (.475, 1.345)], (.04, .10, .2, .15, .1, .04, .04))], s, (1.365, .90), (.52, 1.155), (1.20, 1.300), r=(.06, .4, .2, .2, .3, .2, .1, .05, .06), mk=1.3)
    # sliding door on the right: a part that comes out .09 and then runs back along the side
    out = [(.275, .420), (.275, 2.060), (-.93, 2.075), (-.93, .420)]
    q = Prof(rpoly(out, .07, 6))
    o = b.leaf("door_side", lambda p: q(p[:, 0], p[:, 1]), lambda p: p[:, 2] > .30, lambda e, off: B.side(e, 1, off, None), out, .07, (-.33, .42, .96), depth=.045, wall="mo_lining")
    card = keep(o, lambda p: -q(p[:, 0], p[:, 1]) - .10, B)
    A(inside(card, .062), "mo_trim_lt", "door_side")
    A(rim(card, .045, .062), "mo_trim_lt", "door_side")
    b.pull((.13, 1.155), 1, "door_side")
    A(box(.05, .16, .05, .014, False).move((.13, 1.155, .895)), "mo_black", "door_side")
    b.joints([B.side(dense(rpoly([(.16, 1.28), (.16, 1.98), (-.80, 1.985), (-.80, 1.28)], .06, 5), .08, True), 1, .003, None)], .006, "door_side")
    A(tube(B.side([(-.96, 1.115), (-2.36, 1.125)], 1, -.002), .014, 6), "mo_seal")                 # its rail
    for y in (1.095, 1.150):
        A(tube(B.side([(-.96, y), (-2.38, y + .008)], 1, .004), .007, 6), "mo_trim")
    # two rear doors
    for s, n in ((-1, "l"), (1, "r")):
        out = [(s * .006, .500), (s * .006, 2.085), (s * .845, 2.060), (s * .905, 1.20), (s * .900, .500)]
        out = out if s > 0 else out[::-1]
        q = Prof(rpoly(out, .05, 6))
        win = [(s * .13, 1.385), (s * .13, 1.880), (s * .70, 1.870), (s * .745, 1.385)]
        o = b.leaf("door_b" + n, (lambda q: lambda p: q(p[:, 2], p[:, 1]))(q), lambda p: p[:, 0] < -2.30, lambda e, off: B.front(np.asarray(e)[:, ::-1], -1, off, None), out, .05, (-2.665, 1.0, s * .885), [(win if s > 0 else win[::-1], .06)], depth=.045, tail=True, wall="mo_lining")
        pull = B.front([(1.06, s * .10), (1.0601, s * .10)], -1, .016)[0]
        A(box(.030, .20, .040, .012, False).move(tuple(pull)), "mo_black", "door_b" + n)
        for y in (.72, 1.85):
            p = B.front([(y, s * .865), (y + .0001, s * .865)], -1, .004)[0]
            A(box(.035, .11, .075, .012, False).move(tuple(p)), "mo_trim", "door_b" + n)
        b.joints([B.front(dense(rpoly([(.62, s * .10), (1.24, s * .10), (1.24, s * .78), (.62, s * .78)], .05, 5), .08, True), -1, .003, None)], .006, "door_b" + n)
    # nose and lamps
    b.grille(f, [(-24, .660), (24, .660), (27, .735), (25, .830), (-25, .830), (-27, .735)], .05, fins=(.695, .735, .775, .808), fin="mo_trim", frame="mo_gloss", fw=.012, r=.03)
    b.lamp(f, [(33, .705), (32, .800), (40, .930), (56, .960), (59, .880), (56, .760), (46, .705)], "head", strips=(([(34.5, .722), (46, .724), (55, .776), (57.5, .880)], .009, "HEAD"), ([(42, .915), (54, .940)], .008, "mo_amber")), eyes=((41, .800, .042, 0), (51, .845, .036, 0)), depth=.07)
    b.grille(f, [(-34, .370), (34, .370), (31, .500), (-31, .500)], .05, fins=(.405, .44, .47), fin="mo_trim", frame=None, r=.025)
    b.panel(f, [(-62, .20), (62, .20), (62, .560), (30, .575), (-30, .575), (-62, .560)], "mo_trim")
    b.lamp(t, [(47.6, .800), (47.6, 1.240), (54.5, 1.240), (55.5, .800)], "tail", strips=(([(49.4, 1.05), (49.6, 1.215)], .012, "TAIL"), ([(52.4, 1.05), (52.4, 1.215)], .012, "TAIL")), eyes=((51, .985, .034, "mo_amber"), (51.4, .890, .034, "TAIL")), depth=.04)
    b.panel(t, [(-60, .20), (60, .20), (60, .478), (-60, .478)], "mo_trim")
    b.close()
    # load room: ribbed floor, ply sides, wall behind the seats, wheel boxes, a rack of parcels
    b.lining(-2.63, .33, .545, "mo_lining", "mo_lining", "mo_ply", (False, True), False)
    for k in range(-7, 8):
        A(box(2.86, .008, .022, .003).move((-1.17, .545, k * .115)), "mo_trim_lt")
    for x0, x1, s in ((-2.60, .30, -1), (-2.60, -1.00, 1)):
        for y0, y1 in ((.62, 1.04), (1.10, 1.50)):
            A(box(x1 - x0, y1 - y0, .012, .004).move(((x0 + x1) / 2, y0, s * .915)), "mo_ply")
        for x in np.arange(x0 + .1, x1, .62):
            A(box(.06, 1.36, .035, .008).move((x, .56, s * .880)), "mo_trim_lt")
    for x in np.arange(-2.4, .2, .62):                             # hoops under the roof
        q = [(x, 1.90, -.862), (x, 2.08, -.775), (x, 2.165, -.4), (x, 2.185, 0), (x, 2.165, .4), (x, 2.08, .775), (x, 1.90, .862)]
        A(tube(crv(q if x < -1.05 else q[:-1], 4), .015, 6), "mo_trim_lt")                          # over the side door they stop at the roof edge
    A(box(.04, 1.62, 1.84, .01).move((.335, .50, 0)), "mo_trim_lt")
    for s in (-1, 1):
        A(box(.86, .30, .24, .05).move((ax[1], .54, s * .80)), "mo_trim_lt")
    if load:
        for y in (.86, 1.36, 1.80):                                # rack along the left side
            A(box(1.55, .025, .40, .006).move((-1.05, y, -.69)), "mo_steel")
            A(box(1.55, .05, .012, .003).move((-1.05, y + .02, -.485)), "mo_steel")
        for x in (-1.81, -1.05, -.29):
            A(box(.035, 1.42, .035, .005).move((x, .55, -.50)), "mo_steel")
        P = [((-.48, .888, -.68), (.38, .30, .30), 4, 0), ((-.92, .888, -.70), (.30, .22, .34), -6, 1), ((-1.38, .888, -.68), (.44, .34, .32), 3, 0), ((-.60, 1.388, -.69), (.50, .24, .32), 0, 1), ((-1.18, 1.388, -.70), (.34, .30, .30), 8, 0), ((-1.60, 1.388, -.68), (.28, .20, .28), -4, 1),
             ((-.12, .553, -.10), (.52, .40, .46), 6, 1), ((-.14, .953, -.10), (.40, .28, .36), -8, 0), ((-.18, .553, .44), (.44, .30, .40), -4, 0), ((-.80, .553, .06), (.46, .34, .42), 12, 0), ((-.80, .893, .05), (.32, .22, .30), -16, 1), ((-1.62, .553, .02), (.60, .46, .50), -7, 1), ((-1.66, 1.013, .03), (.38, .24, .34), 14, 0), ((-2.16, .553, -.34), (.40, .28, .40), 10, 0), ((-2.18, .553, .36), (.46, .36, .44), -10, 1)]
        for k, (p, s, y, c) in enumerate(P):
            parcel(A, p, s, y, c)
    # joints, trim, roof ribs, plates, step, words
    hood = [(2.075, -.80), (2.30, -.76), (2.50, -.60), (2.585, -.34), (2.60, 0), (2.585, .34), (2.50, .60), (2.30, .76), (2.075, .80)]
    b.joints([B.top(crv(hood, 6))])
    for sd in (-1, 1):
        b.joints([f.on(crv([(62, .93), (68, .76), (72, .585)], 5), .001, sd)])
        A(tube(B.side([(1.26, .605), (.40, .600)], sd, .006), .016, 6), "mo_trim", "door_f" + ("l" if sd < 0 else "r"))
        for x0, x1, pt in (((-.90, .245, "door_side"),) if sd > 0 else ((-1.13, .36, None),)) + ((-2.55, -2.00, None),):
            A(tube(B.side([(x1, .600), (x0, .600)], sd, .006), .016, 6), "mo_trim", pt)
    for z in np.arange(-.60, .61, .24):
        A(tube(B.top([(.70, z), (.2, z), (-1.0, z), (-2.36, z)], .001, .3), .011, 6), "PAINT")
    p = f.on([(0, .905)], .001)[0]
    A(xlathe([(.055, -.02), (.053, .010), (.040, .014), (.038, .006), (.001, .008)], 22).move(tuple(p), (0, 0, 30)), "mo_chrome")
    W.plate(R, tuple(f.on([(0, .610)], .012)[0]), 90, .44, .10)
    A(box(.30, .06, 1.30, .02).move((-2.66, .435, 0)), "mo_trim")
    A(many(box(.012, .008, 1.10, .003), [((-2.60 - k * .035, .494, 0), (0, 0, 0), 1) for k in range(5)]), "mo_black")
    p = B.front([(.60, -.44), (.6001, -.44)], -1, .012)[0]
    m = Rec()
    W.plate(m, (0, 0, 0), -90, .40, .10)
    for q_, mt, *_ in m.p:
        A(q_.move(tuple(p)), mt, "door_bl")
    A(box(.05, .035, .30, .012, False).move((-2.60, 2.165, 0)), "TAIL")
    wipers(b, ((-.64, .02), (.06, .72)))
    rolling(R, ax, r, .215, C["zw"], "steel", "mo_steel", bead=.66)
    cockpit(b, (.78, .985), .47, None, (1.215, 1.330, -.47), 42)
    A(box(.40, .10, .30, .03).move((1.62, .50, 0)), "mo_carpet")
    if text:
        A(word(text, b.on_side(-1, -.48, 1.63, .0060), .24), "mo_word", None, False)
        A(word(text, b.on_side(1, -.33, 1.63, .0060), min(.24, 1.02 / _glyphs(text)[2])), "mo_word", "door_side", False)
    info = _info(b, (.78, .985), .47, None, side=68)
    n3 = lambda k: tuple(round(float(x), 3) for x in R.n[k][0])
    info["doors"]["door_side"] = {"closed": n3("door_side"), "slide": [(0, 0, .09), (-1.20, 0, .09)]}
    info["doors"].update({"door_bl": {"hinge": n3("door_bl"), "open": -105}, "door_br": {"hinge": n3("door_br"), "open": 105}})
    info["load_floor"], info["load"] = .553, {"x": (-2.60, .30), "z": (-.88, .88), "height": 1.62}
    return R, info


def van(S, at=(0, 0, 0), yaw=0, node=None, color="#f2efe6", text=None, load=True, word_color="#2456a8", lights=False):
    """delivery van, 5.4 m, 2.27 m high. text = word on both sides (None = plain), load = parcels and a rack inside.
    Parts: w0..w3 spin on z (r .35), fl fr rot y steer, door_fl rot y 0..-68, door_fr 0..68, door_side: first pos z +.09, then pos x -1.20 (add both to its resting place),
    door_bl rot y 0..-105 and door_br 0..105 at the back, wheel rot (-42, -90, a)"""
    mats(S)
    k = "mo_word" + word_color[1:].lower()
    S.mat(k, word_color, rough=.25)
    return _set(S, ("van", text or "", bool(load)), _van, at, yaw, node, color, lights, (text, load), extra={"mo_word": k})


# ---------------------------------------------------------------- 6. small open off-road car
def tex_worn(color="#6b6a3f", n=1024, seed=5, mud="#8a7657"):
    """matt service paint, two metres high from the ground: faded clouds, fine scratches, chips and a dusting of dry mud that thins out upwards"""
    h = np.linspace(2, 0, n)[:, None]
    c, m = T.rgb(color), T.rgb(mud)
    a = T.noise(n, 4, seed, 5) - .5
    b = T.noise(n, 14, seed + 1, 4) - .5
    x = np.clip(c[None, None] * (1 + .16 * a + .10 * b)[..., None], 0, 255)
    dust = np.clip((.62 - h) / .5 + (T.noise(n, 9, seed + 2, 5) - .5) * 1.1, 0, 1) ** 1.5 * .72
    x = x * (1 - dust[..., None]) + m[None, None] * dust[..., None]
    r = np.random.default_rng(seed)
    im = np.ascontiguousarray(np.clip(x, 0, 255).astype(np.uint8))
    lt = tuple(int(q) for q in np.clip(c * 1.22 + 14, 0, 255))
    dk = tuple(int(q) for q in c * .72)
    for _ in range(150):
        p, d, L = r.uniform(0, n, 2), r.normal(0, .3), r.uniform(6, 34)
        cv2.line(im, (int(p[0]), int(p[1])), (int(p[0] + L * math.cos(d)), int(p[1] + L * math.sin(d))), lt if r.random() < .6 else dk, 1, cv2.LINE_AA)
    for _ in range(190):
        p = r.uniform(0, n, 2)
        cv2.circle(im, (int(p[0]), int(p[1])), int(r.integers(1, 3)), dk if r.random() < .6 else lt, -1, cv2.LINE_AA)
    return im


def wornm(S, color):
    """matt worn paint in any colour"""
    k = "mo_worn_" + color[1:].lower()
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, tex_worn, color), 2.0, .72, bump=.18)
    return k


def _uv_up(m):
    """picture runs up from the ground on upright faces; level faces take the clean upper part"""
    a = np.abs(m.n)
    x, y, z = m.v.T
    top = a[:, 1] > .75
    side = a[:, 0] > a[:, 2]
    u = np.where(top, x, np.where(side, z + .7, x))
    m.uv = np.stack([u, np.where(top, 1.35 + z * .45, y)], 1)
    return m


def _plate(poly, th, r=0, n=5):
    """sheet-metal plate standing in the x y plane, th thick along z, middle at z = 0"""
    p = rpoly(poly, r, n) if np.any(r) else np.asarray(poly, float)
    p = p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-4]
    return extrude(p, th)


def _cushion(size, r=.04, h=.045, sag_=.0):
    """soft pad, middle at 0"""
    a, b, c = (q / 2 for q in size)
    f = lambda x, y, z: rbox(x, y + sag_ * np.exp(-(x / a) ** 2 * 1.5 - (z / c) ** 2 * 1.5) * (y > 0), z, (0, 0, 0), (a, b, c), min(r, b * .95))
    return Solid(f, (-a - .05, -b - .05, -c - .05), (a + .05, b + .05, c + .05)).net((h, min(h, b * .7), h))


def _jeep():
    R = Rec()

    def A(m, mat, part=None, shadow=True):
        part_add(R, _uv_up(m) if mat == "PAINT" else m, mat, part, shadow)
    r, ax, zw = .370, (1.10, -.97), .635
    T_ = tube
    # frame, springs, axles, shafts
    for s in (-1, 1):
        A(box(3.12, .095, .055, .010).move((0, .420, s * .36)), "mo_iron")
        for x in ax:
            for k in range(4):
                L = .42 - k * .085
                A(sheet(np.array([[(x + u * L, .365 - k * .014 + .045 * u * u + e, s * .43 + w) for w in (-.028, .028)] for e, u_ in ((0, 1),) for u in np.linspace(-1, 1, 9)])).outward((x, 0, s * .43)), "mo_iron")
                A(sheet(np.array([[(x + u * L, .365 - k * .014 + .045 * u * u - .010, s * .43 + w) for w in (-.028, .028)] for u in np.linspace(-1, 1, 9)])).outward((x, 9, s * .43)), "mo_iron")
            A(box(.09, .11, .08, .012).move((x, .315, s * .43)), "mo_iron")
            A(T_([(x - .10, .43, s * .50), (x - .16, .60, s * .50)], .024, 8), "mo_iron")
    for x, z in ((ax[0], .14), (ax[1], -.02)):
        A(T_([(x, r - .02, -zw + .04), (x, r - .02, zw - .04)], .036, 10), "mo_iron")
        A(sphere(.135, 16, 10).move((x, r - .02, z), (0, 0, 0), (.95, .95, .8)), "mo_iron")
        A(xlathe([(.10, -.05), (.105, 0), (.09, .06), (.045, .10), (.04, .16)], 14).move((x, r - .02, z), (0, 180 if x > 0 else 0, 0)), "mo_iron")
    A(T_([(-.80, .36, -.02), (-.10, .42, .02)], .028, 8), "mo_iron")
    A(T_([(.92, .37, .14), (.10, .42, .06)], .028, 8), "mo_iron")
    A(box(.50, .20, .30, .06).move((.00, .34, .04)), "mo_iron")
    A(T_(crv([(.70, .42, .22), (.40, .36, .30), (-.10, .37, .30), (-.70, .40, .27), (-1.30, .40, .27), (-1.62, .385, .27)], 4), .024, 8), "mo_iron")
    A(lathe([(.06, -.20), (.075, -.18), (.075, .18), (.06, .20)], 14).move((-.55, .385, .285), (0, 0, 90)), "mo_iron")
    # tub: two sides with low entries, floor, back, wheel boxes
    side = [(.66, .500), (.66, 1.000), (.60, 1.045), (.47, 1.045), (.40, .985), (.345, .735), (.285, .675), (-.270, .675), (-.330, .735), (-.385, .960), (-.44, 1.010), (-1.505, 1.010), (-1.535, .985), (-1.535, .520),
            (-1.405, .520), (-1.390, .730), (-1.300, .835), (-.640, .835), (-.550, .730), (-.535, .500)]
    rr = (.01, .05, .05, .06, .10, .10, .06, .06, .10, .10, .06, .03, .03, .01, .01, .08, .08, .08, .08, .01)
    for s in (-1, 1):
        A(_plate(side, .026, rr).move((0, 0, s * .715)), "PAINT")
        e = rpoly(side, rr, 5)
        k0, k1 = np.argmin(np.hypot(e[:, 0] - .66, e[:, 1] - .95)), np.argmin(np.hypot(e[:, 0] + 1.535, e[:, 1] - .97))
        A(T_(np.c_[e[k0:k1 + 1], np.full(k1 + 1 - k0, s * .716)], .0165, 7), "PAINT")                  # rolled edge
        q = np.array([(-1.405, .52), (-1.390, .73), (-1.30, .835), (-.64, .835), (-.55, .73), (-.535, .52)])
        q = rpoly(np.vstack([q, [(-.9, .30)]]), (.0, .08, .08, .08, .08, 0, 0), 5)
        k = [j for j in range(len(q)) if q[j, 1] > .515]
        q = q[k]
        A(T_(np.c_[q, np.full(len(q), s * .733)], .013, 6), "PAINT")
        V = np.array([[(x, y, s * z) for z in (.445, .715)] for x, y in q])                           # wheel box, seen from inside and from below
        A(W.facing(sheet(V), (-.97, 2.0, s * .58)), "PAINT")
        A(W.facing(sheet(V - [0, .008, 0]), (-.97, .3, s * .58)), "mo_seal")
        w_ = Mesh(np.vstack([[(-.97, .60, s * .445)], [(x, y, s * .445) for x, y in q]]), [[0, 1 + j, 2 + j] for j in range(len(q) - 1)])
        A(W.facing(w_, (-.97, .7, 0)), "PAINT")
        A(W.facing(w_, (-.97, .7, s * 3)), "mo_seal")
        A(T_([(-.52, .500, s * .727), (.30, .500, s * .727)], .014, 6), "PAINT")
        for x in (-.20, .18):                                      # pressed ribs under the entry
            A(box(.30, .012, .010, .003).move((x, .575, s * .730)), "PAINT")
        for x in (-1.15, -.75):                                    # hooks for the canvas
            A(T_([(x - .03, .930, s * .73), (x - .03, .930, s * .752), (x + .03, .930, s * .752), (x + .03, .930, s * .73)], .006, 5), "mo_iron")
        A(T_(crv([(-.47, .945, s * .73), (-.47, .945, s * .775), (-.50, .905, s * .785), (-.50, .82, s * .785), (-.47, .78, s * .775), (-.47, .78, s * .73)], 4), .012, 7), "mo_iron")     # grab handles
        A(T_(crv([(.50, .98, s * .73), (.50, .98, s * .775), (.53, .94, s * .785), (.53, .85, s * .785), (.50, .81, s * .775), (.50, .81, s * .73)], 4), .012, 7), "mo_iron")
    A(box(2.18, .030, 1.42, .006).move((-.435, .488, 0)), "PAINT")
    A(many(box(.80, .008, .035, .003), [((-.05, .518, z), (0, 0, 0), 1) for z in np.linspace(-.60, .60, 9)]), "mo_iron")
    A(_plate([(-.725, .488), (.725, .488), (.725, 1.010), (-.725, 1.010)], .026, .03).move((-1.530, 0, 0), (0, 90, 0)), "PAINT")
    A(T_([(-1.530, 1.010, -.70), (-1.530, 1.010, .70)], .0165, 7), "PAINT")
    A(_plate([(-.700, .488), (.700, .488), (.700, 1.02), (-.700, 1.02)], .020, .02).move((.655, 0, 0), (0, 90, 0)), "PAINT")          # bulkhead
    # scuttle and bonnet
    top = lambda x: 1.055 - .040 * (x - .60) / .90
    hw = lambda x: .455 - .070 * (x - .60) / .90
    X = np.linspace(.46, .70, 4)
    V = [[(x, y, z) for z, y in crv([(.715, 1.015), (.700, 1.050), (.62, 1.066), (.30, 1.080), (0, 1.084), (-.30, 1.080), (-.62, 1.066), (-.700, 1.050), (-.715, 1.015)], 3)] for x in X]
    A(sheet(np.array(V)).outward((.58, .9, 0)), "PAINT")
    A(W.facing(sheet(np.array([[p, (p[0] - .0, p[1] - .16, p[2])] for p in np.array(V[0])[2:-2]])), (-2, .9, 0)), "PAINT")
    f = lambda x, y, z: rmax(rmax(np.abs(z) - hw(x), y + .10 * z * z - top(x), .055), np.maximum(np.maximum(.665 - x, x - 1.515), .700 - y), .012)
    H = Solid(f, (.60, .62, -.56), (1.58, 1.14, .56))
    A(keep(H.net((.050, .036, .040)), lambda p: 1.508 - p[:, 0]), "PAINT")                            # open in front: the grille closes it
    for s in (-1, 1):
        R.line([H.side([(.69, .955), (1.50, .925)], s, .002)], .008)
        for k in range(7):                                         # upright slots, pressed out
            x = .84 + k * .075
            p = H.side([(x, .76), (x, .90)], s, .004, .05)
            A(T_(p, np.r_[.004, np.full(len(p) - 2, .013), .004], 6), "PAINT")
            R.line([p + [.012, 0, 0]], .006)
        c = H.side([(1.40, .92), (1.401, .92)], s, 0, None)[0]     # catch
        A(box(.045, .10, .025, .008, False).move(tuple(c + [0, -.03, s * .012])), "mo_iron")
        A(box(.07, .035, .035, .008, False).move(tuple(c + [0, -.09, s * .012])), "mo_iron")
        p = H.top([(1.18, s * .24), (1.181, s * .24)], 0, None)[0]
        A(box(.10, .035, .05, .012).move(tuple(p - [0, .004, 0])), "mo_wood")                        # blocks the folded windscreen rests on
    R.line([H.top([(.68, 0), (1.50, 0)], .002)], .010)
    A(T_(H.top([(.67, 0), (1.51, 0)], .002), .007, 5), "PAINT")
    # grille: its own plate, two groups of five narrow slots stepped in height, a raised rib between them with the hole for a starting handle
    gz = [(s * z, h) for s in (-1, 1) for z, h in ((.125, .150), (.190, .142), (.255, .130), (.320, .114), (.385, .094))]

    def g(x, y, z):
        d = rmax(np.abs(x) - .022, rmax(np.abs(z) - .475 + .10 * np.clip(y - .90, 0, 1), y + .16 * z * z - 1.035, .07), .008)
        d = rmax(d, .52 - y, .01)
        d = smin(d, rbox(x, y, z, (.018, .775, 0), (.022, .215, .045), .018), .012)
        for q, h_ in gz:
            d = np.maximum(d, -(np.hypot(z - q, np.maximum(np.abs(y - .745) - h_, 0)) - .0195))
        return np.maximum(d, -(np.hypot(z, y - .640) - .026))
    G = Solid(g, (-.06, .46, -.54), (.06, 1.09, .54)).net((.020, .024, .0165))
    A(G.move((1.535, 0, 0)), "PAINT")
    A(box(.02, .44, .84, .002, False).move((1.512, .545, 0)), "mo_seal")
    for y in np.linspace(.60, .94, 12):
        A(T_([(1.523, y, -.41), (1.523, y, .41)], .006, 4, caps=False), "mo_iron")
    # flat wings
    c_, s_ = lambda a: math.cos(math.radians(a)), lambda a: math.sin(math.radians(a))
    P = crv([(.50, .600), (.60, .705), (.70, .795), (.86, .812), (1.20, .812), (1.46, .805), (1.57, .775), (1.605, .690)], 5)
    for s in (-1, 1):
        for m in W.strip(P, .165, .010, .010, .011):
            A(m.move((0, 0, s * .610)), "PAINT")
        A(W.facing(sheet(np.array([[(x, y, s * .452) for x in (.66, 1.0, 1.50)] for y in (.50, .815)])), (1, .7, s * 9)), "PAINT")
        A(W.facing(sheet(np.array([[(x, y, s * .448) for x in (.66, 1.0, 1.50)] for y in (.50, .815)])), (1, .7, 0)), "mo_seal")
        # lamps on the wings behind a small guard
        at = (1.470, .925, s * .600)
        h = Rec()
        W.headlamp(h, at, .088, -s * 2, 0, shell="PAINT", bez="PAINT")
        for m, mt, *_ in h.p:
            A(m, "HEAD" if mt == "wh_lens" else mt)
        A(T_([(1.44, .81, s * .60), (1.44, .87, s * .60)], [.030, .020], 10), "PAINT")
        A(T_(crv([(1.555, .80, s * .69), (1.600, .87, s * .69), (1.600, 1.00, s * .67), (1.585, 1.035, s * .60), (1.600, 1.00, s * .53), (1.600, .87, s * .51), (1.555, .80, s * .51)], 5), .008, 6), "mo_iron")
        A(T_([(1.603, .84, s * .60), (1.590, 1.032, s * .60)], .007, 5), "mo_iron")
        A(xlathe([(.001, -.06), (.022, -.05), (.030, -.01), (.030, .010), (.024, .018), (.001, .024)], 14).move((1.30, .855, s * .69)), "mo_amber")
        A(box(.05, .035, .03, .008).move((1.29, .812, s * .69)), "mo_iron")
        # rear lamps, hooks
        W.tail_lamp(R, (-1.545, .925, s * .60), .032, -1, "TAIL")
        A(box(.17, .10, .20, .02).move((-1.62, .425, s * .52)), "mo_iron")
        A(T_(crv([(1.70, .53, s * .36), (1.76, .55, s * .36), (1.80, .60, s * .36), (1.77, .64, s * .36), (1.73, .62, s * .36)], 4), .015, 7), "mo_iron")
    # front bumper: a channel beam with wooden core, crossbar
    A(box(.055, .135, 1.50, .014, False).move((1.690, .475, 0)), "PAINT")
    A(box(.045, .095, 1.44, .006, False).move((1.665, .475, 0)), "mo_wood")
    for s in (-1, 1):
        A(box(.16, .09, .06, .01, False).move((1.60, .468, s * .36)), "mo_iron")
        A(many(sphere(.016, 8, 5), [((1.718, .475 + e, s * q), (0, 0, 0), (.6, 1, 1)) for q in (.32, .40) for e in (-.035, .035)]), "mo_iron")
    W.plate(R, (1.722, .475, 0), 90, .34, .085, "mo_white")
    # hitch behind
    A(box(.05, .15, .16, .012, False).move((-1.575, .455, 0)), "mo_iron")
    A(T_(crv([(-1.59, .455, 0), (-1.66, .455, 0), (-1.71, .43, 0), (-1.70, .39, 0), (-1.665, .385, 0)], 4), .020, 8), "mo_iron")
    # ---- windscreen: its own part, hinged at the foot, folds forward on to the bonnet
    R.part("screen", (.585, 1.085, 0), (0, 0, 9))
    sc = lambda m, mat, shadow=True: R.add(_uv_up(m) if mat == "PAINT" else m, mat, part="screen", shadow=shadow)
    fr = rpoly([(-.685, .0), (.685, .0), (.670, .440), (-.670, .440)], .05, 6)
    zy = lambda q, x=0: np.c_[np.full(len(q), x), q[:, 1], q[:, 0]]
    sc(T_(loop(zy(fr)), .019, 8, caps=False), "PAINT")
    sc(T_([(0, .0, 0), (0, .44, 0)], .015, 8), "PAINT")
    sc(T_([(0, .095, -.68), (0, .095, .68)], .013, 7), "PAINT")
    sc(box(.012, .085, 1.33, .004).move((0, .006, 0)), "PAINT")
    for s in (-1, 1):
        gl = np.array([[(0, y, s * z) for z in (.02, .655)] for y in (.105, .425)])
        sc(W.facing(sheet(gl), (9, .2, 0)), "mo_glass", False)
        sc(W.facing(sheet(gl), (-9, .2, 0)), "mo_glass", False)
        sc(T_([(.018, .425, s * .34), (.030, .30, s * .28), (.022, .13, s * .20)], .006, 5), "mo_black")
        sc(box(.02, .035, .05, .006, False).move((.012, .435, s * .34)), "mo_iron")
        sc(T_([(-.012, .20, s * .695), (-.012, .30, s * .72), (-.012, .34, s * .70)], .008, 6), "mo_iron")
        sc(cyl(.024, .05, seg=12).move((0, .0, s * .69 - .025), (90, 0, 0)), "mo_iron")
        A(box(.05, .07, .06, .010).move((.585, 1.040, s * .655)), "mo_iron")
    # ---- inside: dashboard, wheel, levers, seats
    A(box(.022, .150, 1.36, .008).move((.455, .925, 0)), "PAINT")
    dl = Rec()
    W.dials(dl, .440, .995, ((-.12, .034), (.0, .046), (.12, .034), (.21, .026)), "mo_dial", "mo_iron")
    for m, mt, *_ in dl.p:
        A(m, mt)
    for k in range(5):
        A(xlathe([(.012, 0), (.011, .022), (.001, .024)], 10).move((.443, .952, -.16 + k * .07), (0, 180, 0)), "mo_black")
    A(T_(crv([(.44, .98, .36), (.38, .98, .37), (.37, .98, .46), (.38, .98, .55), (.44, .98, .56)], 4), .012, 7), "mo_iron")          # grab bar for the passenger
    W.steering(R, (.215, 1.140, -.335), 36, .205, "mo_black", "mo_iron", "mo_iron", 3, length=.52)
    for x, z, h_, k in ((.18, .02, .40, "mo_black"), (.13, .09, .27, "mo_red"), (.13, .14, .25, "mo_red")):
        A(T_([(x, .51, z), (x - .02, .51 + h_ * .6, z), (x - .06, .51 + h_, z)], .009, 6), "mo_iron")
        A(sphere(.022, 12, 8).move((x - .062, .52 + h_, z)), k)
    A(lathe([(.075, 0), (.055, .035), (.020, .06)], 14).move((.18, .515, .02)), "mo_seal")
    for z in (-.42, -.31, -.23):
        A(box(.014, .07, .055, .005, False).move((.54, .665, z), (0, 0, 28)), "mo_iron")
        A(T_([(.55, .69, z), (.64, .80, z)], .007, 5), "mo_iron")
    for z in (-.335, .335):
        x0 = -.12
        for s in (-1, 1):                                          # tube frame of a front seat
            A(T_(crv([(x0 + .23, .52, z + s * .19), (x0 + .23, .70, z + s * .19), (x0 + .19, .735, z + s * .19), (x0 - .16, .715, z + s * .19), (x0 - .20, .75, z + s * .19), (x0 - .31, 1.13, z + s * .18), (x0 - .315, 1.16, z + s * .14)], 5), .013, 7), "PAINT")
            A(T_([(x0 - .15, .715, z + s * .19), (x0 - .20, .52, z + s * .19)], .013, 7), "PAINT")
        A(T_([(x0 - .315, 1.165, z - .15), (x0 - .315, 1.165, z + .15)], .013, 7), "PAINT")
        A(_cushion((.43, .095, .405), .045, .042, .012).move((x0 + .02, .755, z), (0, 0, 2)), "mo_canvas")
        A(_cushion((.085, .36, .37), .040, .042).move((x0 - .225, .965, z), (0, 0, 14)), "mo_canvas")
        for q in (-.10, .10):                                      # stitched seams
            R.line([[(x0 + u, .8055, z + q) for u in (-.14, .02, .18)]], .005)
        A(T_([(x0 + .16, .806, z - .16), (x0 + .16, .806, z + .16)], .004, 4), "mo_canvas_dk")
    A(_cushion((.40, .095, .82), .045, .050).move((-1.02, .735, 0)), "mo_canvas")
    A(box(.36, .19, .78, .015).move((-1.02, .515, 0)), "PAINT")
    A(_cushion((.085, .30, .82), .040, .050).move((-1.255, .925, 0), (0, 0, 13)), "mo_canvas")
    for s in (-1, 1):
        A(T_([(-1.20, .70, s * .43), (-1.31, 1.10, s * .43)], .013, 7), "PAINT")
    A(T_([(-1.31, 1.10, -.43), (-1.31, 1.10, .43)], .013, 7), "PAINT")
    W.soft_top(R, -1.42, 1.065, .62, "mo_canvas", "mo_leather", .78, 2)
    for s in (-1, 1):                                              # folded bows
        A(T_(crv([(-.80, 1.02, s * .735), (-1.20, 1.055, s * .745), (-1.62, 1.09, s * .72)], 4), .013, 7), "mo_iron")
        A(sphere(.022, 9, 6).move((-.80, 1.02, s * .738)), "mo_iron")
    # ---- load outside: spare wheel, fuel can, shovel, axe, rope, mirror, aerial
    R.part("spare", (-1.655, .770, .235), (-4, -90, 0))
    road_wheel(R, "spare", .355, .16, 1, "lugs", "PAINT", .60, None, "lugs")
    A(T_([(-1.52, .770, .235), (-1.68, .775, .235)], .045, 9), "mo_iron")
    can = Solid(lambda x, y, z: smin(rbox(x, y, z, (0, .22, 0), (.080, .205, .165), .035), rbox(x, y, z, (0, .425, 0), (.060, .020, .130), .018), .03), (-.12, -.03, -.21), (.12, .48, .21)).net((.030, .032, .034))
    cm = Rec()
    cm.add(can, "PAINT")
    for z in (-.075, 0, .075):
        cm.add(T_([(0, .435, z - .030), (0, .485, z - .026), (0, .485, z + .026), (0, .435, z + .030)], .0085, 6), "mo_iron")
    cm.add(cyl(.026, .05, seg=12).move((0, .43, .125), (22, 0, 0)), "mo_iron")
    for q in ((-.12, .08, .12, .36), (.12, .08, -.12, .36)):
        for sx in (-1, 1):
            cm.add(T_([(sx * .081, q[1], q[0]), (sx * .081, q[3], q[2])], .008, 5), "PAINT")
    for m, mt, *_ in cm.p:
        A(m.move((-1.645, .565, -.375)), mt)
    A(box(.20, .035, .37, .006).move((-1.645, .535, -.375)), "mo_iron")
    for y in (.68, .86):
        A(T_(rpoly([(-1.550, -.575), (-1.740, -.575), (-1.740, -.175), (-1.550, -.175)], .02, 4)[:, [0, 0, 1]] * [1, 0, 1] + [0, y, 0], .008, 5), "mo_leather")
    y = .628                                                       # shovel and axe on the driver's side, under the entry
    A(T_([(-.50, y, -.752), (.36, y, -.752)], .0145, 8), "mo_wood")
    A(T_(crv([(.36, y, -.752), (.42, y + .045, -.752), (.50, y + .045, -.752), (.50, y - .045, -.752), (.42, y - .045, -.752), (.36, y, -.752)], 3), .010, 6), "mo_wood")
    bl = np.array([[(-.50 - t * .27, y + u * w_, -.752 - .018 * (1 - u * u) * (1 - .4 * t)) for u in np.linspace(-1, 1, 7)] for t, w_ in ((-.10, .018), (0, .050), (.12, .092), (.6, .096), (.85, .070), (1.0, .010))])
    A(W.facing(sheet(bl), (-.6, y, -9)), "mo_steel")
    A(W.facing(sheet(bl + [0, 0, .006]), (-.6, y, 9)), "mo_steel")
    A(T_([(-.36, y - .068, -.750), (.32, y - .068, -.750)], .0125, 8), "mo_wood")
    A(_plate([(.30, y - .045), (.385, y - .045), (.395, y - .155), (.29, y - .155), (.305, y - .10)], .020, .008).move((0, 0, -.752)), "mo_steel")
    for x in (-.28, .18):
        A(box(.035, .125, .012, .004).move((x, y - .098, -.772)), "mo_leather")
        A(box(.045, .025, .016, .003).move((x, y - .035, -.774)), "mo_brass")
    for k in range(4):                                             # coil of rope hung on the right hook
        A(torus(.125 - .007 * k, .0125, 24, 6).move((1.735 + .016 * (k % 2), .490 - .006 * k, .36 + .010 * k), (5 * k - 6, 90, 0)), "mo_canvas")
    A(T_(crv([(.60, 1.02, -.735), (.62, 1.05, -.80), (.60, 1.20, -.86), (.60, 1.26, -.86)], 4), .009, 6), "mo_iron")
    A(xlathe([(.064, -.012), (.070, -.006), (.066, .004), (.040, .016), (.001, .020)], 20).move((.602, 1.300, -.860), (0, 8, 0)), "PAINT")
    A(xlathe([(.066, .008), (.001, .008)], 20).move((.602, 1.300, -.860), (0, 188, 0)), "mo_cut")
    A(box(.06, .10, .06, .010).move((-1.44, .93, .765)), "mo_iron")
    A(T_([(-1.44, 1.03, .765), (-1.445, 1.10, .765), (-1.60, 2.25, .775)], [.018, .010, .003], 6), "mo_black")
    A(box(.24, .16, .30, .02).move((-.62, .845, .575)), "mo_wood")  # tool box on the wheel box
    A(box(.25, .02, .31, .006).move((-.62, .985, .575)), "mo_iron")
    rolling(R, ax, r, .175, zw, "lugs", "PAINT", .60, "lugs", False)
    info = {"length": 3.46, "width": 1.57, "height": 1.53, "wheel_r": r, "wheelbase": round(ax[0] - ax[1], 2), "track": 2 * zw, "wheels": ["w0", "w1", "w2", "w3"], "steer": ["fl", "fr"], "driver": (-.12, .855, -.335), "passenger": (-.12, .855, .335),
            "seats": [(-.12, .855, -.335), (-.12, .855, .335), (-1.02, .84, -.20), (-1.02, .84, .20)], "steering": (.215, 1.14, -.335), "door": None, "screen": {"part": "screen", "hinge": (.585, 1.085, 0), "up": 9, "folded": -97},
            "floor": .52, "entry": (0, .675, -.72), "hitch": (-1.67, .42, 0)}
    return R, info


def jeep(S, at=(0, 0, 0), yaw=0, node=None, color="#6c6b41", lights=False):
    """small open off-road car, 3.5 m, matt worn paint in any colour: flat wings, slotted grille, canvas seats, spare wheel, fuel can, shovel and axe.
    Parts: w0..w3 spin on z (r .37), fl fr rot y steer up to 30, screen rot z 9 upright to -97 folded on the bonnet, wheel rot (-36, -90, a)"""
    mats(S)
    R, info = _made(("jeep",), _jeep)
    W.put(S, R, at, yaw, node, dict(PAINT=wornm(S, color), HEAD="mo_head_on" if lights else "mo_drl", TAIL="mo_tail_on" if lights else "mo_red_hi"))
    if lights:
        _pools(S, at, yaw, info["length"])
    return dict(info)


def _pools(S, at, yaw, length):
    M = trs(at, (0, yaw, 0))
    for p, c, k, rg in (((length / 2 + 1.5, .75, 0), "#ffe2ac", 9.0, 9.0), ((-length / 2 - .7, .7, 0), "#ff4a3a", 3.0, 4.0)):
        S.lamp((M @ np.r_[p, 1])[:3], c, k, rg)


# ---------------------------------------------------------------- 7. long formal car of the 1940s
def into(R, part, fn, swap=None):
    """runs a piece maker of wheels.py on a fresh recorder and hangs what it made on a part"""
    m = Rec()
    fn(m)
    for q, mt, _, sh in m.p:
        part_add(R, q, (swap or {}).get(mt, mt), part, sh)
    for P, w, mt, _ in m.l:
        part_line(R, P, w, mt, part)


def _staff():
    r, ax, g, zw = .385, (1.64, -1.60), .40, .750
    C = dict(r=r, ax=ax, g=g, Ra=0, zw=zw, h=(.050, .044, .044), floor=.50, seatm="mo_leather_bk",
             half=[(1.965, 0), (1.955, .19), (1.90, .265), (1.50, .345), (1.10, .435), (.80, .545), (.50, .655), (0, .705), (-.80, .720), (-1.50, .690), (-2.00, .590), (-2.33, .38), (-2.43, .16), (-2.44, 0)],
             side=[(1.90, .47), (1.96, .62), (1.980, .90), (1.955, 1.085), (1.86, 1.155), (1.30, 1.190), (.85, 1.205), (.50, 1.195), (-.60, 1.185), (-1.50, 1.165), (-2.03, 1.075), (-2.33, .900), (-2.46, .68), (-2.40, .50), (-2.0, .425), (0, .405), (1.5, .43)],
             crease=[(2.0, 1.02), (0, 1.03), (-2.4, 1.00)], up=.22, up2=.10, scoop=.0, sill=0, top=.10, crown=.11, hump=0, screen_x=.78, back_x=-1.55, tuck=.55, low=.35,
             cab=dict(side=[(.86, 1.02), (.850, 1.200), (.735, 1.430), (.610, 1.620), (.42, 1.722), (.05, 1.768), (-.55, 1.780), (-1.15, 1.745), (-1.62, 1.640), (-1.95, 1.440), (-2.14, 1.180), (-2.17, 1.02), (-.4, 1.0)],
                      hb=.672, hr=.572, belt=1.205, roof=1.780, pw=1.50, bow=.045, xc=-.5, r=.13, crown=.12), weld=.045,
             screen=([(1.275, -.515), (1.275, .515), (1.605, .470), (1.605, -.470)], (.04, .04, .08, .08)), back=([(1.330, -.30), (1.330, .30), (1.545, .265), (1.545, -.265)], (.10,) * 4),
             cabin_x=(-1.86, .80), dash_x=.72, dash_w=.57, screen_in=(.52, 1.60), brite="mo_chrome")
    b = Body(C)
    R, B, A = b.R, b.B, b.A
    f = b.front
    go = [(-15.5, .520), (15.5, .520), (17.5, .80), (16.5, 1.040), (8, 1.115), (-8, 1.115), (-16.5, 1.040), (-17.5, .80)]
    f.xc = 1.10                                                    # the narrow nose: seen from a point nearer to it
    b.screens()
    A(tube(B.front([(1.275, 0), (1.61, 0)], 1, .003, .08), .010, 6), "mo_chrome")
    b.quarter([(-1.275, 1.262), (-1.255, 1.605), (-1.48, 1.570), (-1.655, 1.475), (-1.735, 1.300), (-1.720, 1.262)], (.05, .06, .15, .15, .08, .03))
    yb = 1.258
    for s, n in ((-1, "l"), (1, "r")):
        b.door("door_f" + n, [(.655, .440), (.690, .80), (.695, 1.195), (.625, 1.400), (.500, 1.590), (.38, 1.665), (-.10, 1.690), (-.205, 1.690), (-.205, .440)],
               [([(.605, yb), (.548, 1.400), (.435, 1.560), (.350, 1.600), (-.135, 1.618), (-.135, yb)], (.04, .3, .1, .06, .05, .05))], s, (.695, .80), None, r=(.05, .4, .1, .3, .12, .1, .05, .03, .05), speaker=False)
        b.door("door_r" + n, [(-.216, .440), (-.216, 1.690), (-.60, 1.695), (-1.02, 1.675), (-1.120, 1.660), (-1.175, 1.18), (-1.130, .98), (-.975, .78), (-.900, .60), (-.885, .440)],
               [([(-.290, yb), (-.290, 1.620), (-.62, 1.625), (-1.045, 1.600), (-1.090, yb)], (.05, .05, .3, .06, .05))], s, (-.225, .80), None, r=(.05, .03, .3, .1, .06, .1, .2, .2, .1, .05), speaker=False)
        for x, p in ((-.075, "door_f" + n), (-1.03, "door_r" + n)):
            into(R, p, lambda m: W.handle(m, B, (x, 1.075), s, .15, "mo_chrome"))
        for y in (.62, 1.05, 1.52):                                # outside hinges
            for x, y1 in ((.690, y), (-.211, y)):
                e = B.side([(x, y1 - .035), (x, y1 + .035)], s, .006, .03)
                A(tube(e, .012, 7), "PAINT")
    # radiator: bright shell, upright bars, dark core
    b.grille(f, go, .075, bars=np.arange(-14, 14.1, 2.0), fin="mo_chrome", frame="mo_chrome", fw=.022, r=.05, back="mo_seal")
    A(tube(B.front([(.55, 0), (1.10, 0)], 1, .004, .06), .012, 6), "mo_chrome")
    b.close(paint=False)
    s_ = b.m
    b.paint(s_)
    # wings of their own, open at the wheels, with running boards between them
    F = [(2.26, .60, .750, .100), (2.12, .805, .750, .145), (1.74, .925, .752, .172), (1.28, .860, .755, .162), (.88, .670, .760, .125), (.52, .490, .765, .085)]
    H = [(-.86, .490, .765, .085), (-1.10, .700, .758, .130), (-1.52, .915, .745, .175), (-1.92, .860, .735, .160), (-2.30, .62, .725, .105)]
    Wg = Solid(lambda x, y, z: np.minimum(worm(x, y, np.abs(z), F, .12), worm(x, y, np.abs(z), H, .12)), (-2.55, .25, -1.08), (2.50, 1.25, 1.08))
    Ra = .470
    w = Wg.net((.050, .046, .044))
    for x in ax:
        w = clip(w, lambda p: np.hypot(p[:, 0] - x, p[:, 1] - r) - Ra, Wg)[0]
    w = clip(w, lambda p: p[:, 1] - .425, Wg)[0]
    A(w, "PAINT2")
    A(inside(w, .012), "mo_seal")
    aw = Rec()
    W.arch(aw, Wg, ax, r, Ra, .52, .435, "PAINT2", .013, .002)
    for q, mt, *_ in aw.p:
        A(keep(q, lambda p: p[:, 1] - .432), mt)
    for s in (-1, 1):
        A(box(1.52, .040, .275, .014).move((-.17, .405, s * .775)), "mo_trim")
        A(many(box(1.40, .009, .012, .003), [((0, 0, k * .036), (0, 0, 0), 1) for k in range(-3, 4)]).move((-.17, .444, s * .775)), "mo_black")
        A(tube([(-.92, .428, s * .914), (.58, .428, s * .914)], .015, 7), "mo_chrome")
        A(box(1.50, .10, .03, .01).move((-.17, .33, s * .655)), "PAINT2")
        A(box(4.0, .11, .055, .01).move((-.10, .335, s * .42)), "mo_iron")
        e = b.B.side(crv([(1.88, 1.035), (.80, 1.090), (-.20, 1.100), (-1.20, 1.085), (-1.90, 1.00)], 5), s, .004)                  # long bright line
        for x0, x1, p in ((2.0, .70, None), (.68, -.200, "door_f" + ("l" if s < 0 else "r")), (-.222, -1.15, "door_r" + ("l" if s < 0 else "r")), (-1.17, -1.95, None)):
            k = e[(e[:, 0] < x0) & (e[:, 0] > x1)]
            k = crv(k, 3) if len(k) > 2 else k
            A(tube(k, .0095, 6), "mo_chrome", p)
        # bonnet: joint, long slots, catches
        b.joints([B.side([(.80, .52), (.80, 1.16)], s), B.side([(.80, 1.045), (1.86, 1.000)], s)])
        for k in range(12):
            x = .90 + k * .070
            p = B.side([(x, .68), (x + .035, .935)], s, .004, .07)
            A(tube(p, np.r_[.004, np.full(len(p) - 2, .011), .004], 6), "PAINT")
            part_line(R, [p + [.011, 0, 0]], .007)
        for x in (1.02, 1.66):
            p = B.side([(x, .60), (x + .001, .60)], s, .006, None)[0]
            A(box(.06, .035, .02, .006, False).move(tuple(p)), "mo_chrome")
        # big lamps on stalks, small lamps on the wings, a horn, pennant holders
        at = np.array([2.005, .965, s * .455])
        into(R, None, lambda m: W.headlamp(m, tuple(at), .150, -s * 2, 0, shell="mo_chrome", bez="mo_chrome"), {"wh_lens": "HEAD", "wh_glass": "mo_cover"})
        A(tube(crv([at + [-.10, -.13, 0], at + [-.12, -.22, s * .02], at + [-.16, -.30, s * .10]], 4), .024, 9), "mo_chrome")
        c = Wg.top([(1.93, s * .752), (1.931, s * .752)], 0, None)[0]
        A(xlathe([(.001, -.10), (.020, -.08), (.034, -.03), (.036, .010), (.030, .020)], 16).move(tuple(c + [0, .030, 0])), "mo_chrome")
        A(xlathe([(.031, .018), (.022, .034), (.001, .040)], 14).move(tuple(c + [0, .030, 0])), "mo_amber")
        c = Wg.top([(2.10, s * .752), (2.101, s * .752)], 0, None)[0]
        A(lathe([(.020, -.01), (.020, .02), (.010, .030)], 14).move(tuple(c)), "mo_chrome")
        A(tube([c, c + [0, .34, 0]], [.0065, .0045], 7), "mo_chrome")
        A(sphere(.013, 12, 8).move(tuple(c + [0, .348, 0])), "mo_chrome")
        for y in (.16, .315):                                      # two small rings that would carry a pennant
            A(tube([c + [0, y, 0], c + [-.030, y, 0]], .004, 5), "mo_chrome")
        A(xlathe([(.012, -.16), (.016, -.02), (.030, .05), (.055, .085), (.060, .090), (.050, .087), (.014, .02)], 18).move((2.06, .735, s * .33), (0, -s * 4, 0)), "mo_chrome")
        A(tube([(1.92, .735, s * .33), (1.90, .70, s * .22)], .012, 6), "mo_iron")
        # spare wheel let into the wing, painted lid with a bright rim, mirror strapped on top
        R.part("spare_l" if s < 0 else "spare_r", (.985, .845, s * .840))
        W.road_wheel(R, "spare_l" if s < 0 else "spare_r", .365, .150, s, "disc", "PAINT", False)
        for a in (90,):
            A(tube(crv([(.985, 1.12, s * .735), (.985, 1.222, s * .78), (.985, 1.235, s * .840), (.985, 1.21, s * .905), (.985, 1.10, s * .925)], 4), .008, 6), "mo_leather")
        A(tube([(.985, 1.215, s * .84), (.985, 1.30, s * .86)], .008, 6), "mo_chrome")
        A(xlathe([(.070, -.010), (.078, -.004), (.072, .010), (.035, .026), (.001, .030)], 22).move((.985, 1.375, s * .865), (0, -s * 6, 0)), "mo_chrome")
        A(xlathe([(.072, .006), (.001, .006)], 22).move((.985, 1.375, s * .865), (0, 180 - s * 6, 0)), "mo_cut")
        # tail: lamps on short stalks
        A(tube([(-2.17, .82, s * .72), (-2.33, .80, s * .72)], .016, 7), "mo_chrome")
        into(R, None, lambda m: W.tail_lamp(m, (-2.36, .80, s * .72), .046, -1, "TAIL"))
    into(R, None, lambda m: W.bumper(m, .93, 2.56, 2.30, .50, 1.0, r=.35, guards=(.34,)))
    into(R, None, lambda m: W.bumper(m, .93, -2.60, -2.34, .50, 1.0, r=.35, guards=(.40,)))
    for z in (-.36, .36):
        A(tube([(1.85, .40, z), (2.30, .43, z), (2.54, .50, z)], .024, 7), "mo_iron")
        A(tube([(-2.0, .40, z), (-2.40, .43, z), (-2.57, .50, z)], .024, 7), "mo_iron")
    A(Solid(lambda x, y, z: worm(x, y, np.abs(z), [(2.02, .55, .0, .10), (2.10, .56, .60, .11)], .05), (1.85, .40, -.80), (2.28, .72, .80)).net((.05, .045, .06)), "PAINT2")    # apron between the wings
    W.plate(R, (2.60, .50, 0), 90, .38, .10, "mo_white")
    W.plate(R, (-2.485, .74, 0), -90, .36, .11, "mo_white")
    A(tube(B.front([(.835, -.12), (.835, .12)], -1, .012), .012, 6), "mo_chrome")
    # cap ornament: a plain drop on a round foot; middle line of the bonnet; wipers; boot joint
    p = B.top([(1.88, 0), (1.881, 0)], 0, None)[0]
    A(lathe([(.036, -.01), (.036, .012), (.022, .022), (.018, .034)], 18).move(tuple(p)), "mo_chrome")
    A(tube(crv([p + [.055, .052, 0], p + [0, .058, 0], p + [-.07, .064, 0], p + [-.15, .072, 0]], 4), np.interp(np.linspace(0, 1, 13), [0, .15, .45, 1], [.006, .020, .017, .003]), 9), "mo_chrome")
    A(tube(B.top([(1.83, 0), (.86, 0)], .003), .0085, 6), "mo_chrome")
    for z0, z1 in ((-.42, -.10), (.10, .42)):
        A(tube(B.front([(1.262, (z0 + z1) / 2), (1.40, (z0 + z1) / 2 + .04)], 1, .018, None), .006, 6), "mo_chrome")
        A(tube(B.front(np.c_[np.linspace(1.300, 1.440, 6), np.linspace(z0 + .02, z1 + .05, 6)], 1, .012, None), .007, 5), "mo_black")
    b.joints([B.front(crv([(1.16, -.40), (.90, -.43), (.62, -.40), (.56, 0), (.62, .40), (.90, .43), (1.16, .40), (1.215, 0), (1.16, -.40)], 6), -1)])
    pipes(R, -2.46, .335, (-.52,), .028)
    W.under(R, C["half"], .42)
    W.rolling(R, ax, r, .170, zw, "disc", "PAINT", True)
    # ---- inside: wooden dashboard, bench in front, glass division, deep seat behind
    fl = .50
    dsh = Solid(lambda x, y, z: rbox(x, y, z, (.665, 1.115, 0), (.070, .095, .560), .035), (.54, .98, -.62), (.80, 1.25, .62)).net((.040, .036, .06))
    A(dsh, "mo_wood")
    into(R, None, lambda m: W.dials(m, .592, 1.120, ((-.42, .040), (-.31, .058), (-.17, .058), (-.06, .040)), "wh_ivory", "mo_chrome"))
    A(box(.012, .10, .30, .004, False).move((.594, 1.115, .33)), "mo_wood")
    R.line([[(.587, 1.066, .185), (.587, 1.164, .185), (.587, 1.164, .475), (.587, 1.066, .475), (.587, 1.066, .185)]], .006)
    A(sphere(.014, 10, 7).move((.586, 1.140, .33)), "mo_chrome")
    for k in range(4):
        A(xlathe([(.013, 0), (.012, .020), (.001, .023)], 12).move((.594, 1.060, -.02 + k * .05), (0, 180, 0)), "wh_ivory")
    A(tube([(.60, 1.205, -.53), (.60, 1.205, .53)], .020, 8), "mo_leather_bk")
    W.steering(R, (.330, 1.225, -.315), 34, .215, "wh_ivory", "mo_chrome", "mo_leather_bk", 3, length=.50)
    A(tube(crv([(.50, .52, 0), (.44, .78, 0), (.36, .98, 0)], 4), .010, 7), "mo_iron")
    A(sphere(.027, 14, 9).move((.355, 1.000, 0)), "wh_ivory")
    for z in (-.42, -.32, -.22):
        A(box(.016, .075, .055, .006, False).move((.60, .64, z), (0, 0, 30)), "mo_black")
        A(tube([(.61, .66, z), (.70, .78, z)], .008, 5), "mo_iron")
    W.seat(R, (-.06, .905, 0), .53, .46, 12, "mo_leather_bk", None, .13, .050)
    A(box(.50, .24, 1.04, .03).move((-.02, .505, 0)), "mo_leather_bk")
    A(box(.045, .72, 1.14, .012).move((-.425, .505, 0)), "mo_wood")                                 # division: panel, frame and two sliding panes
    A(tube(loop(rpoly([(-.555, 1.245), (.555, 1.245), (.500, 1.655), (-.500, 1.655)], .05, 5)[:, [0, 1, 0]] * [0, 1, 1] + [-.425, 0, 0]), .013, 7, caps=False), "mo_wood")
    A(tube([(-.425, 1.245, 0), (-.425, 1.655, 0)], .010, 6), "mo_chrome")
    gl = np.array([[(-.425, y, z) for z in (-w_, w_)] for y, w_ in ((1.25, .54), (1.65, .495))])
    A(W.facing(sheet(gl), (9, 1.4, 0)), "mo_cover", None, False)
    A(W.facing(sheet(gl), (-9, 1.4, 0)), "mo_cover", None, False)
    for s in (-1, 1):                                              # folded extra seats on the division
        A(box(.09, .34, .34, .03).move((-.495, .60, s * .30)), "mo_seat_b")
        A(tube([(-.545, .74, s * .30 - .10), (-.545, .74, s * .30 + .10)], .010, 6), "mo_chrome")
    W.seat(R, (-1.42, .925, 0), .545, .52, 17, "mo_seat_b", None, .18, .056)
    A(box(.50, .26, 1.08, .03).move((-1.40, .505, 0)), "mo_seat_b")
    for z in (-.56, 0, .56):
        A(_cushion((.42, .11, .115), .045, .045).move((-1.36, 1.075, z)), "mo_seat_b")
    for z in (-.42, .42):                                          # small reading lamps and a cord
        A(sphere(.030, 12, 8).move((-1.72, 1.42, z)), "mo_sign_on")
        A(lathe([(.012, -.05), (.024, -.02)], 10).move((-1.72, 1.42, z)), "mo_brass")
    A(box(1.24, .02, 1.10, .006).move((-.93, .505, 0)), "mo_carpet")
    d = _info(b, (-.06, .905), .315, (-1.42, .925), side=68)
    d.update({"length": 5.33, "width": 1.91, "track": 2 * zw, "steer": ["fl", "fr"], "seats": [(-.06, .905, -.315), (-.06, .905, .315), (-1.42, .925, -.30), (-1.42, .925, .30)], "pennants": [(2.10, 1.15, -.752), (2.10, 1.15, .752)]})
    return R, d


def staff_car(S, at=(0, 0, 0), yaw=0, node=None, color="#1d2230", second=None, lights=False):
    """long formal car of the 1940s, 5.3 m over the bumpers: separate wings (second = their colour), running boards, tall radiator, lamps on stalks, spare wheels in the wings, two empty pennant rods, glass division inside.
    Parts: w0..w3 spin on z (r .385), fl fr rot y steer up to 30, door_fl door_rl rot y 0..-68, door_fr door_rr 0..68, wheel rot (-34, -90, a)"""
    p2 = W.paintm(S, second or color) if "mo_black" in S.mats else (mats(S), W.paintm(S, second or color))[1]
    return _set(S, ("staff_car",), _staff, at, yaw, node, color, lights, extra={"PAINT2": p2})


# ---------------------------------------------------------------- 8. road motorbike
class Bike:
    """recorder for two-wheelers: everything hangs under the part `frame` (its rot x leans the bike on its tyres); `head` stands at the steering head with the rake, `steer` turns in it"""

    def __init__(s, head, rake):
        s.R = Rec()
        s.R.part("frame", (0, 0, 0))
        s.R.part("head", head, (0, 0, rake), "frame")
        s.R.part("steer", (0, 0, 0), (0, 0, 0), "head")
        s.M = np.linalg.inv(trs(head, (0, 0, rake)))
        s.rake = rake

    def A(s, m, mat, part="frame", shadow=True):
        """a mesh in the bike's metres; part steer: carried into the steering part's own space"""
        if part == "steer":
            v = m.v @ s.M[:3, :3].T + s.M[:3, 3]
            m = Mesh(v, m.i, m.n @ s.M[:3, :3].T, m.uv)
        elif part != "frame":
            m = m.move(tuple(-np.array(s.R.n[part][0])))
        s.R.add(m, mat, part=part, shadow=shadow)

    def wheel(s, name, at, front=False):
        if front:
            p = (s.M @ np.r_[at, 1])[:3]
            s.R.part(name, tuple(p), (0, 0, -s.rake), "steer")
        else:
            s.R.part(name, at, (0, 0, 0), "frame")


def bike_wheel(R, part, r, w, style="cast", rim_="mo_alloy_dk", hub="mo_alloy", discs=(), k=.80, spokes=5, drum=False):
    """motorbike wheel with a round tyre. style: cast (forked spokes), wire. discs = z of the brake discs"""
    A = lambda m, mat: R.add(m, mat, part=part)
    N = 44
    t = np.radians(np.linspace(-62, 62, 11))
    o = [(r * k, -w * .33), (r * (k + .04), -w * .44)]
    crown = [(r - w * .5 * (1 - math.cos(a)) * 1.02, w * .52 * math.sin(a)) for a in t]
    A(zlathe(o + crown + [(r * (k + .04), w * .44), (r * k, w * .33)], N), "mo_tyre")
    n = 40
    for sg in (-1, 1):                                             # cuts in the tread, lying on the round of the tyre
        b = math.radians(30) * sg
        e = r - w * .5 * (1 - math.cos(b)) * 1.02 - .0014
        g = box(.004, .008, w * .30, 0, False).move(rot=(0, -30 * sg, 0))
        A(many(g, [((math.cos(a) * e, math.sin(a) * e, w * .52 * math.sin(b)), (0, 0, math.degrees(a)), 1) for a in 2 * PI * (np.arange(n) + (sg > 0) * .5) / n]), "mo_seal")
    A(zlathe([(r * k, -w * .36), (r * (k + .012), -w * .42), (r * (k - .025), -w * .42), (r * (k - .06), -w * .26), (r * (k - .07), 0), (r * (k - .06), w * .26), (r * (k - .025), w * .42), (r * (k + .012), w * .42), (r * k, w * .36)], N), rim_)
    A(zlathe([(.001, -w * .62), (.022, -w * .62), (.026, -w * .56), (.044, -w * .52), (.046, -w * .30), (.034, -w * .22), (.034, w * .22), (.046, w * .30), (.044, w * .52), (.026, w * .56), (.022, w * .62), (.001, w * .62)], 22), hub)
    if style == "cast":
        for j in range(spokes):
            for d in (-1, 1):
                a, b = math.radians(j * 360 / spokes + d * 4), math.radians(j * 360 / spokes + d * 15)
                p = np.array([(math.cos(a + (b - a) * u) * (r * (.10 + (k - .155) * u)), math.sin(a + (b - a) * u) * (r * (.10 + (k - .155) * u)), 0) for u in (0, .35, .7, 1)])
                m = tube(p, [.016, .0135, .013, .017], 8)
                A(m.move(scale=(1, 1, 1.35)), rim_)
    else:
        for j in range(36):
            a = 2 * PI * j / 36
            sg, tw = (1 if j % 2 else -1), (.42 if j % 4 < 2 else -.42)
            A(tube([(math.cos(a + tw) * .043, math.sin(a + tw) * .043, sg * w * .40), (math.cos(a) * r * (k - .05), math.sin(a) * r * (k - .05), sg * w * .06)], .0019, 4, caps=False), "mo_cut")
    for z in discs:
        rr = r * .50
        for d in (-1, 1):
            A(zlathe([(rr * .70, 0), (rr, 0)] if d > 0 else [(rr, 0), (rr * .70, 0)], 40).move((0, 0, z + d * .0025)), "mo_cut")
        A(zlathe([(rr, -.0025), (rr, .0025)], 40).move((0, 0, z)), "mo_brake")
        A(many(cyl(.0042, .0062, seg=6).move((0, -.0031, 0)).move(rot=(90, 0, 0)), [((math.cos(a) * rr * u, math.sin(a) * rr * u, z), (0, 0, 0), 1) for j in range(24) for a, u in ((2 * PI * j / 24, .92), (2 * PI * (j + .5) / 24, .80))]), "mo_seal")
        for j in range(5):
            a = 2 * PI * j / 5
            A(box(rr * .34, .016, .006, .002, False).move((math.cos(a) * rr * .57, math.sin(a) * rr * .57, z), (0, 0, math.degrees(a))), "mo_gloss")
        A(zlathe([(rr * .44, z - .004), (rr * .44, z + .004), (rr * .30, z + .006)], 24), "mo_gloss")
    if drum:
        A(zlathe([(.001, -w * .50), (.075, -w * .50), (.080, -w * .44), (.080, w * .10), (.060, w * .16)], 26), hub)


def coil(a, b, r, turns, w, seg=10):
    """spring between two points"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    d /= L
    u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    t = np.linspace(0, 1, int(turns * seg) + 1)
    p = a + d * (t * L)[:, None] + (np.cos(t * turns * 2 * PI)[:, None] * u + np.sin(t * turns * 2 * PI)[:, None] * v) * r
    return tube(p, w, 6)


def links(path, n, w=.010, h=.013, L=.017):
    """roller chain as n small plates along a closed path (x, y)"""
    p = dense(np.asarray(path, float), .004, True)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))]
    P = np.vstack([p, p[:1]])
    at = [np.array([np.interp(x, s, P[:, k]) for k in (0, 1)]) for x in np.linspace(0, s[-1], n, endpoint=False)]
    nx = [np.array([np.interp((x + .004) % s[-1], s, P[:, k]) for k in (0, 1)]) for x in np.linspace(0, s[-1], n, endpoint=False)]
    return many(box(L, h, w, .003, False), [((a[0], a[1], 0), (0, 0, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))), 1) for a, b in zip(at, nx)])


def _belt(c1, r1, c2, r2, n=14):
    """closed path round two circles: a chain or a belt"""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = c1 - c2
    a0 = math.atan2(d[1], d[0])
    k = math.acos(np.clip((r1 - r2) / np.linalg.norm(d), -1, 1))
    A1 = np.linspace(a0 - k, a0 + k, n)
    A2 = np.linspace(a0 + k, a0 + 2 * PI - k, n)
    return np.vstack([c1 + np.c_[np.cos(A1), np.sin(A1)] * r1, c2 + np.c_[np.cos(A2), np.sin(A2)] * r2])


def _motorbike(style):
    r = .315
    F, Bk = np.array([.735, r, 0]), np.array([-.690, r, 0])
    hd, rake = np.array([.435, .870, 0]), 25.0
    b = Bike(tuple(hd), rake)
    R, A = b.R, b.A
    ax = np.array([-math.sin(math.radians(rake)), math.cos(math.radians(rake)), 0])
    fw = np.array([ax[1], -ax[0], 0])
    st = "steer"
    # ---- frame: two beams, cradle under the engine, loop behind, swinging arm, two spring legs
    pv = np.array([-.235, .425, 0])
    for s in (-1, 1):
        z = np.array([0, 0, s])
        A(tube(crv([hd - ax * .02 + z * .022, (.25, .800, s * .115), (.02, .735, s * .145), (-.17, .610, s * .135), (-.235, .425, s * .120)], 5), .021, 9), "FRAME")
        A(tube(crv([hd - ax * .10 + z * .022, (.33, .52, s * .095), (.26, .260, s * .125), (.18, .205, s * .130), (-.12, .205, s * .130), (-.215, .260, s * .125), (-.235, .425, s * .120)], 5), .0155, 8), "FRAME")
        A(tube(crv([(-.12, .690, s * .135), (-.40, .745, s * .120), (-.72, .815, s * .085), (-.80, .835, 0)], 5), .0135, 8), "FRAME")
        A(tube([(-.215, .500, s * .125), (-.52, .765, s * .108)], .0125, 7), "FRAME")
        A(tube(crv([pv + z * .105, (-.42, .385, s * .115), Bk + z * .118], 5), [.024, .023, .022, .021, .020, .020, .020, .020, .020, .020, .020], 9), "mo_alloy")
        A(box(.085, .050, .022, .008, False).move(tuple(Bk + z * .118)), "mo_alloy")
        A(cyl(.020, .03, seg=6).move(tuple(Bk + z * .118 + [0, 0, -.015]), (90, 0, 0)), "mo_chrome")
        a, c = np.array([-.505, .735, s * .150]), np.array([-.610, .375, s * .150])
        d = (c - a) / np.linalg.norm(c - a)
        A(tube([a, a + d * .30], .013, 9), "mo_chrome")
        A(tube([a + d * .20, c], .022, 11), "mo_gloss")
        A(tube([a - d * .008, a + d * .045], .028, 12), "mo_gloss")
        A(coil(a + d * .045, a + d * .235, .0275, 7.5, .0052), "mo_caliper")
        A(tube([a + d * .235, a + d * .248], .030, 12), "mo_chrome")
        for q in (a, c):
            A(cyl(.015, .05, seg=10).move((q[0], q[1], q[2] - .025), (90, 0, 0)), "mo_chrome")
        # foot rests
        A(tube([(-.200, .345, s * .125), (-.205, .335, s * .195)], .011, 7), "mo_alloy")
        A(tube([(-.205, .335, s * .185), (-.205, .335, s * .285)], .0155, 9), "mo_black")
        A(tube([(-.45, .420, s * .125), (-.455, .415, s * .215)], .012, 8), "mo_black")
        A(_plate([(-.215, .425), (-.15, .39), (-.17, .325), (-.24, .335), (-.46, .405), (-.47, .445)], .008, .015).move((0, 0, s * .128)), "mo_alloy")
    A(tube([pv + [0, 0, -.13], pv + [0, 0, .13]], .021, 10), "mo_alloy")
    A(tube([Bk + [0, 0, -.13], Bk + [0, 0, .13]], .012, 8), "mo_chrome")
    A(tube([hd - ax * .13, hd + ax * .045], .031, 12), "FRAME")
    # ---- engine: crankcase, two leaning finned cylinders, head, covers, carburettors
    crank = Solid(lambda x, y, z: smin(smin(rbox(x, y, z, (.075, .345, 0), (.165, .105, .150), .055), rbox(x, y, z, (-.115, .375, 0), (.105, .095, .130), .050), .05), rbox(x, y, z, (.03, .250, 0), (.150, .045, .110), .030), .03), (-.27, .16, -.20), (.30, .50, .20)).net((.028, .026, .030))
    A(crank, "mo_alloy_dk")
    lean = 14.0
    up = np.array([math.sin(math.radians(lean)), math.cos(math.radians(lean)), 0])
    o = np.array([.090, .430, 0])
    for k in range(10):                                            # fins run right across both cylinders
        w_ = .215 if k < 8 else .200
        A(box(w_ - .012 * (k % 2), .0075, .345, .003).move(tuple(o + up * (.020 + k * .0205)), (0, 0, -lean)), "mo_alloy")
    for z in (-.082, .082):
        A(cyl(.078, .215, seg=22).move(tuple(o + up * .005 + [0, 0, z]), (0, 0, -lean)), "mo_alloy_dk")
    head_ = Solid(lambda x, y, z: smin(rbox(x, y, z, (0, .030, 0), (.105, .038, .165), .022), np.minimum(rbox(x, y, z, (-.045, .075, 0), (.040, .026, .165), .022), rbox(x, y, z, (.045, .075, 0), (.040, .026, .165), .022)), .02), (-.14, -.03, -.20), (.14, .13, .20)).net((.022, .020, .030))
    A(head_.move(tuple(o + up * .222), (0, 0, -lean)), "mo_alloy")
    for z in (-.10, 0, .10):
        for x in (-.045, .045):
            A(sphere(.0085, 8, 5).move(tuple(o + up * .324 + [x * .97, -x * .24, z])), "mo_chrome")
    for s, cx, rr in ((1, .110, .098), (-1, .125, .088)):            # round covers: clutch right, generator left
        A(zlathe([(rr, .0), (rr * 1.02, .018), (rr * .96, .034), (rr * .80, .044), (rr * .74, .040), (rr * .40, .044), (.001, .046)], 32).move((cx, .345, s * .140), (0, 0 if s > 0 else 180, 0)), "mo_alloy")
        A(many(sphere(.0065, 7, 4), [((cx + math.cos(a) * rr * .90, .345 + math.sin(a) * rr * .90, s * .175), (0, 0, 0), 1) for a in np.linspace(0, 2 * PI, 8)[:-1]]), "mo_chrome")
        A(zlathe([(.052, 0), (.050, .024), (.040, .032), (.001, .034)], 24).move((-.085, .385, s * .125), (0, 0 if s > 0 else 180, 0)), "mo_alloy")
    A(cyl(.012, .12, seg=8).move((.03, .255, .10), (90, 0, 0)), "mo_iron")
    for z in (-.082, .082):                                         # inlet: rubber, body with a bell, air box
        A(tube([o + up * .245 + [-.10, .0, z], (-.075, .670, z)], .024, 12), "mo_seal")
        A(box(.075, .100, .060, .014, False).move((-.105, .665, z), (0, 0, 6)), "mo_alloy")
        A(lathe([(.020, -.035), (.024, -.03), (.024, .0)], 12).move((-.105, .615, z)), "mo_alloy_dk")
    A(box(.17, .165, .235, .035).move((-.225, .585, 0)), "mo_black")
    # exhaust: two bends down in front, joined under the engine, silencer on the right
    for z in (-.082, .082):
        q = o + up * .245 + [.098, -.020, z]
        A(tube(crv([q, q + [.070, -.010, 0], q + [.115, -.075, 0], q + [.105, -.200, z * .1], q + [.060, -.330, z * .1], (.245, .215, z * .9), (.12, .165, .02 + z * .4), (-.05, .158, .070 + z * .1)], 6), .0205, 11), "mo_chrome")
        A(zlathe([(.030, -.008), (.032, .008), (.022, .010)], 18).move(tuple(q + [.006, 0, 0]), (0, 90, 0)), "mo_iron")
    A(tube(crv([(-.03, .158, .074), (-.16, .165, .125), (-.28, .215, .175)], 5), .025, 11), "mo_chrome")
    e0, e1 = np.array([-.27, .215, .180]), np.array([-.835, .375, .205])
    d = (e1 - e0) / np.linalg.norm(e1 - e0)
    t = np.linspace(0, 1, 13)
    A(tube(e0 + (e1 - e0) * t[:, None], np.interp(t, [0, .06, .16, .92, .98, 1], [.026, .040, .050, .050, .044, .034]), 20, caps=False), "mo_chrome")
    A(tube([e1 - d * .045, e1 + d * .012], [.034, .030], 14), "mo_iron")
    A(tube([e0 + (e1 - e0) * .22 + [0, .010, .012], e0 + (e1 - e0) * .60 + [0, .010, .012]], .0465, 16), "mo_iron")                    # heat guard
    A(box(.03, .10, .012, .003).move(tuple(e0 + (e1 - e0) * .50 + [0, .035, -.045])), "mo_iron")
    # ---- tank, seat, side covers, tail
    f = lambda x, y, z: rmax(smin(ell(x, y, z, (.165, .865, 0), (.285, .135, .160)), ell(x, y, z, (-.050, .850, 0), (.180, .095, .100)), .08), (.775 - .10 * (x - .16)) - y + .25 * np.maximum(np.abs(z) - .13, 0), .03) + .020 * np.exp(-((x + .02) / .10) ** 2 - ((y - .845) / .06) ** 2) * (np.abs(z) > .05)
    TB = Solid(f, (-.27, .70, -.20), (.49, 1.04, .20))
    tank = TB.net((.026, .022, .023))
    A(tank, "PAINT")
    A(W.facing(Mesh(np.vstack([[(.12, .775, 0)], [(.12 + math.cos(a) * .30, .775 - .10 * (math.cos(a) * .30 - .04), math.sin(a) * .12) for a in np.linspace(0, 2 * PI, 25)[:-1]]]), [[0, 1 + k, 1 + (k + 1) % 24] for k in range(24)]), (.12, -5, 0)), "mo_black")
    for s in (-1, 1):                                              # knee pads and a pale flash along the tank
        o_ = Prof(rpoly([(-.150, .800), (.055, .790), (.075, .845), (-.030, .885), (-.150, .870)], .025, 5))
        k = keep(keep(tank, lambda p: p[:, 2] * s - .03), lambda p: -o_(p[:, 0], p[:, 1]), TB)
        if k is not None:
            A(shift(k, .006), "mo_black")
            A(rim(shift(k, .006), 0, .007), "mo_black")
        A(tube(TB.side(crv([(.385, .905), (.25, .925), (.10, .920)], 5), s, .001, .03), .0055, 6), "mo_white")
    p = TB.top([(.18, 0), (.181, 0)], 0, None)[0]
    A(lathe([(.036, -.01), (.036, .006), (.030, .013), (.012, .015), (.001, .015)], 24).move(tuple(p)), "mo_chrome")
    seat_ = lambda x, y, z: smin(rbox(x, y, z, (-.300, .838, 0), (.180, .034, .118 - .030 * np.clip((x + .20) / .12, 0, 1)), .030), rbox(x, y, z, (-.590, .880, 0), (.150, .036, .098), .032), .06)
    SB = Solid(seat_, (-.80, .76, -.17), (-.06, .97, .17))
    A(SB.net((.030, .024, .028)), "mo_leather")
    for x in np.r_[np.arange(-.42, -.14, .045), np.arange(-.70, -.49, .045)]:   # stitched ribs
        R.line([SB.top([(x, zz) for zz in np.linspace(-.085, .085, 7)], .001, None)], .005, "mo_leather_bk", "frame")
    tail_ = Solid(lambda x, y, z: rmax(ell(x, y, z, (-.70, .845, 0), (.200, .058, .108)), x + .575, .02), (-.95, .76, -.14), (-.54, .93, .14))
    A(tail_.net((.024, .020, .024)), "PAINT")
    A(xlathe([(.036, 0), (.040, .012), (.034, .022), (.018, .030), (.001, .032)], 20).move((-.885, .845, 0), (0, 180, 0)).move(scale=(1, 1, 1)), "TAIL")
    for s in (-1, 1):
        sc = Solid(lambda x, y, z: rbox(x, y, z, (0, 0, 0), (.115, .075, .014), .013) + .5 * np.maximum(y + x * .55 - .055, 0), (-.15, -.11, -.04), (.15, .11, .04)).net((.026, .024, .012))
        A(sc.move((-.265, .625, s * .148), (0, s * 3, 0)), "PAINT")
        A(tube([(-.80, .800, s * .04), (-.815, .800, s * .150)], .007, 6), "mo_black")
        A(ellip((.030, .021, .020)).move((-.820, .800, s * .165)), "mo_amber")
    # rear mudguard, plate, lamp bracket
    t = np.radians(np.linspace(58, 172, 14))
    g = np.array([[Bk + [math.cos(q) * (r + .030 - .010 * u * u), math.sin(q) * (r + .030 - .010 * u * u), u * .088] for u in np.linspace(-1, 1, 7)] for q in t])
    m = sheet(g).outward(Bk)
    A(m, "mo_gloss")
    A(inside(m, .004), "mo_gloss")
    A(_plate([(-.05, 0), (.05, 0), (.04, .16), (-.04, .16)], .012, .01).move((-.965, .555, 0), (0, 90, -14)), "mo_black")
    into(R, "frame", lambda m: W.plate(m, (-.985, .600, 0), -90, .20, .15, "mo_white", -12))
    # chain with guard, sprockets, pedals, stand
    c1, c2 = (-.085, .385), (Bk[0], Bk[1])
    A(links(_belt(c1, .038, c2, .098), 88).move((0, 0, -.098)), "mo_steel")
    A(zlathe([(.030, -.006), (.097, -.004), (.097, .004), (.030, .006)], 40).move((Bk[0], Bk[1], -.098)), "mo_iron")
    A(_plate([(-.16, .435), (-.60, .432), (-.72, .420), (-.72, .440), (-.60, .456), (-.16, .455)], .040, .008).move((0, 0, -.098)), "mo_gloss")
    A(tube(crv([(-.02, .290, -.150), (-.02, .290, -.170), (.045, .300, -.175)], 4), .007, 6), "mo_alloy")
    A(tube([(.045, .300, -.165), (.045, .300, -.215)], .010, 8), "mo_black")
    A(tube(crv([(-.17, .290, .150), (-.05, .270, .165), (.02, .285, .190)], 4), .008, 6), "mo_alloy")
    A(box(.055, .012, .040, .004, False).move((.020, .290, .200)), "mo_black")
    R.part("stand", (-.115, .225, -.135), (0, 0, 0), "frame")
    foot = np.array([-.190, .0455, -.262])                          # it reaches the ground when the bike leans 9 degrees on it
    A(tube([(-.115, .225, -.135), foot], [.012, .010], 8), "mo_iron", "stand")
    A(cyl(.030, .010, seg=14).move(tuple(foot - [0, .004, 0]), (9, 0, 0)), "mo_iron", "stand")
    A(cyl(.017, .04, seg=10).move((-.115, .225, -.115), (90, 0, 0)), "mo_iron")
    # ---- steering: fork legs, clamps, mudguard, lamp, clocks, bar, levers, mirrors
    for s in (-1, 1):
        z = np.array([0, 0, s * .098])
        top_, bot = hd + ax * .060 + fw * .048 + z, F + z
        dn = (bot - top_) / np.linalg.norm(bot - top_)
        L = np.linalg.norm(bot - top_)
        A(tube([top_, top_ + dn * (L * .62)], .0195, 12), "mo_chrome", st)
        A(tube([top_ + dn * (L * .50), top_ + dn * (L * .54), top_ + dn * (L * .56), bot - dn * .02], [.026, .029, .0265, .0245], 14), "mo_alloy", st)
        A(tube([top_ + dn * (L * .485), top_ + dn * (L * .50)], .0275, 12), "mo_seal", st)
        A(box(.055, .060, .034, .012, False).move(tuple(bot)), "mo_alloy", st)
        A(cyl(.012, .02, seg=8).move(tuple(top_ + ax * .004), (0, 0, rake)), "mo_iron", st)
        c = F + np.array([-math.cos(math.radians(38)), math.sin(math.radians(38)), 0]) * r * .47 + [0, 0, s * .070]                # brake callipers behind the legs
        A(box(.050, .090, .034, .010, False).move(tuple(c), (0, 0, 42)), "mo_caliper", st)
        A(tube(crv([c + [0, .04, s * .012], c + [.02, .16, s * .034], hd + ax * .02 + fw * .02 + [0, 0, s * .12]], 5), .0045, 5), "mo_black", st)
        # bar end: grip, lever, indicator, mirror
        g0, g1 = hd + ax * .175 + [-.055, .035, s * .245], hd + ax * .165 + [-.105, .015, s * .375]
        A(tube([g0, g1], .0165, 12), "mo_black", st)
        A(tube([g1, g1 + (g1 - g0) * .14], [.0175, .014], 10), "mo_alloy", st)
        A(box(.045, .035, .035, .010, False).move(tuple(g0 + (g0 - g1) * .22)), "mo_black", st)
        A(tube(crv([g0 + (g0 - g1) * .20 + [.03, .0, 0], g0 + [.062, -.004, 0], g0 + (g1 - g0) * .55 + [.060, -.010, 0], g1 + [.052, -.012, 0]], 4), [.007] * 12 + [.009], 7), "mo_alloy", st)
        A(tube(crv([g0 + (g0 - g1) * .20, g0 + (g0 - g1) * .1 + [.02, .08, s * .02], g0 + [.015, .150, s * .05]], 4), .0055, 6), "mo_gloss", st)
        mr = Solid(lambda x, y, z_: rbox(x, y, z_, (0, 0, 0), (.020, .038, .062), .019), (-.05, -.07, -.10), (.05, .07, .10)).net((.014, .018, .022))
        A(mr.move(tuple(g0 + [.018, .178, s * .070]), (0, -s * 6, 6)), "mo_gloss", st)
        A(ellip((.003, .031, .054)).move(tuple(g0 + [-.0025, .177, s * .072]), (0, -s * 6, 6)), "mo_cut", st)
        A(tube([hd + ax * -.01 + fw * .06 + [0, 0, s * .11], hd + ax * -.01 + fw * .08 + [0, 0, s * .175]], .007, 6), "mo_black", st)
        A(ellip((.030, .021, .020)).move(tuple(hd + ax * -.01 + fw * .08 + [0, 0, s * .190])), "mo_amber", st)
        A(tube([F + [-.02, r + .012, s * .060], F + [-.055, r - .06, s * .088]], .006, 5), "mo_alloy", st)
    for q, h_ in ((.052, .030), (-.105, .036)):                    # clamps
        A(box(.105, h_, .250, .014, False).move(tuple(hd + ax * q + fw * .030), (0, 0, rake)), "mo_alloy" if q > 0 else "mo_alloy_dk", st)
    A(tube([hd - ax * .12, hd + ax * .08], .016, 10), "mo_iron", st)
    A(tube([F + [0, 0, -.115], F + [0, 0, .115]], .011, 10), "mo_chrome", st)
    A(tube(crv([hd + ax * .165 + [-.105, .015, -.375], hd + ax * .175 + [-.055, .035, -.245], hd + ax * .165 + [.010, .030, -.140], hd + ax * .110 + [.030, .010, -.060], hd + ax * .110 + [.030, .010, .060], hd + ax * .165 + [.010, .030, .140], hd + ax * .175 + [-.055, .035, .245], hd + ax * .165 + [-.105, .015, .375]], 5), .0112, 9), "mo_gloss", st)
    for z in (-.045, .045):
        A(box(.034, .055, .026, .008, False).move(tuple(hd + ax * .092 + [.022, 0, z]), (0, 0, rake)), "mo_alloy", st)
    t = np.radians(np.linspace(22, 158, 15))
    g = np.array([[F + [math.cos(q) * (r + .022 - .014 * u * u), math.sin(q) * (r + .022 - .014 * u * u), u * (.066 - .012 * abs(math.cos(q)))] for u in np.linspace(-1, 1, 7)] for q in t])
    m = sheet(g).outward(F)
    A(m, "PAINT", st)
    A(inside(m, .004), "mo_gloss", st)
    lp = hd + fw * .160 + ax * -.015
    A(xlathe([(.001, -.105), (.045, -.098), (.075, -.070), (.090, -.025), (.093, .005)], 28).move(tuple(lp), (0, 0, -3)), "mo_gloss", st)
    A(xlathe([(.093, .0), (.099, .010), (.098, .022), (.088, .027), (.085, .012)], 28).move(tuple(lp), (0, 0, -3)), "mo_chrome", st)
    A(xlathe([(.086, .008), (.070, -.020), (.036, -.040), (.001, -.044)], 28).move(tuple(lp), (0, 0, -3)), "HEAD", st)
    A(xlathe([(.086, .014), (.066, .030), (.035, .038), (.001, .040)], 28).move(tuple(lp), (0, 0, -3)), "mo_cover", st, False)
    A(tube([lp + [.012, -.020, 0], lp + [.012, .020, 0]], .012, 10), "mo_chrome", st)
    for s in (-1, 1):
        A(_plate([(0, -.02), (.12, -.012), (.12, .012), (0, .05)], .005, .008).move(tuple(hd + fw * .045 + ax * -.02 + [0, 0, s * .102]), (0, 0, -3)), "mo_gloss", st)
        c = hd + ax * .118 + fw * .085 + [0, 0, s * .048]             # two clocks turned to the rider
        rot = (0, 180, 40)
        A(xlathe([(.001, -.050), (.034, -.046), (.043, -.010), (.045, .004), (.041, .008), (.039, .002)], 24).move(tuple(c), rot), "mo_chrome", st)
        A(xlathe([(.039, .003), (.001, .003)], 24).move(tuple(c), rot), "mo_dial", st)
        A(box(.003, .028, .003, 0).move((.005, 0, 0), (40 * s, 0, 0)).move(tuple(c), rot), "mo_red_hi", st)
    b.wheel("w0", tuple(F), True)
    b.wheel("w1", tuple(Bk))
    bike_wheel(R, "w0", r, .118, style, "mo_alloy_dk" if style == "cast" else "mo_chrome", discs=(-.066, .066))
    bike_wheel(R, "w1", r, .168, style, "mo_alloy_dk" if style == "cast" else "mo_chrome", discs=(.088,), k=.775)
    A(box(.055, .080, .032, .010, False).move((Bk[0] + .135, Bk[1] + .075, .088), (0, 0, 30)), "mo_caliper")
    r3 = lambda q: tuple(round(float(x), 3) for x in q)
    info = {"length": 2.13, "width": .84, "height": 1.32, "wheel_r": r, "wheelbase": round(float(F[0] - Bk[0]), 3), "wheels": ["w0", "w1"], "rider": (-.300, .935, 0), "pillion": (-.60, .985, 0), "driver": (-.300, .935, 0), "seats": [(-.300, .935, 0), (-.60, .985, 0)],
            "grips": [r3((g0 + g1) / 2 * [1, 1, sg]) for sg in (-1, 1)], "feet": [(-.205, .352, -.235), (-.205, .352, .235)], "feet_pillion": [(-.455, .43, -.18), (-.455, .43, .18)], "steer": {"part": "steer", "axis": "own y", "turn": 32}, "lean": {"part": "frame", "axis": "x", "parked": -9}, "stand": {"part": "stand", "down": (0, 0, 0), "up": (0, 0, -78)}}
    return R, info


def ellip(r, seg=18):
    """small egg with three half axes, middle at 0"""
    return sphere(1, seg, 10).move(scale=r)


def _two(S, key, fn, args, at, yaw, node, parked, lights, paints, parent=None):
    """sets a two-wheeler down, leaning on its stand (parked) or upright with the stand folded"""
    R, info = _made(key, fn, *args)
    keep_ = dict(R.n)
    if parked and "lean" in info:
        a, r, p = R.n["frame"]
        R.n["frame"] = (a, (info["lean"]["parked"], 0, 0), p)
    if not parked and "stand" in info:
        a, r, p = R.n["stand"]
        R.n["stand"] = (a, info["stand"]["up"], p)
    W.put(S, R, at, yaw, node, dict(HEAD="mo_head_on" if lights else "mo_eye", TAIL="mo_tail_on" if lights else "mo_red_hi", **paints))
    if parent and node:
        S.nodes[node]["parent"] = parent
    R.n = keep_
    if lights and not parent:
        M = trs(at, (0, yaw, 0))
        S.lamp((M @ np.r_[info["length"] / 2 + 1.3, .7, 0, 1])[:3], "#ffe2ac", 6.0, 7.0)
    return dict(info)


def motorbike(S, at=(0, 0, 0), yaw=0, node=None, color="#b3261e", frame="#22232a", wheels="cast", parked=True, lights=False):
    """road motorbike, 2.1 m: two finned cylinders, round lamp, two clocks, spring legs, chain. wheels: cast or wire; parked: leans 9 degrees on its side stand, else upright with the stand folded.
    Parts: frame rot x = lean (all hangs on it), steer rot y (its own upright is the raked steering axis, up to 32), w0 w1 spin on z (r .315), stand rot z 0 down to -78 up"""
    mats(S)
    return _two(S, ("motorbike", wheels), _motorbike, (wheels,), at, yaw, node, parked, lights, dict(PAINT=W.paintm(S, color), FRAME=W.paintm(S, frame)))


# ---------------------------------------------------------------- 9. small step-through scooter
def _scooter():
    r = .225
    F, Bk = np.array([.625, r, 0]), np.array([-.625, r, 0])
    hd, rake = np.array([.415, .800, 0]), 24.0
    b = Bike(tuple(hd), rake)
    R, A = b.R, b.A
    ax = np.array([-math.sin(math.radians(rake)), math.cos(math.radians(rake)), 0])
    fw = np.array([ax[1], -ax[0], 0])
    st = "steer"
    # ---- leg shield: one bent sheet with a rolled edge, painted in front, lined behind
    P = crv([(.295, .905), (.325, .780), (.352, .620), (.355, .450), (.305, .325), (.190, .262), (.02, .250)], 6)          # it leans back with the column
    H = np.interp(np.linspace(0, 1, len(P)), [0, .10, .35, .62, .82, 1], [.120, .185, .240, .235, .215, .205])
    u = np.linspace(-1, 1, 17)
    V = np.array([[(x - .085 * abs(q) ** 2.2 * (1 if y > .30 else max((y - .25) / .05, 0)), y, q * h) for q in u] for (x, y), h in zip(P, H)])
    sh = sheet(V)
    A(W.facing(sh, (3, 1.2, 0)), "PAINT")
    A(W.facing(sheet(V + [-.010, .006, 0]), (-1.5, 1.6, 0)), "PAINT")
    e = np.vstack([V[::-1, 0], V[0, 1:-1], V[:, -1]])
    A(tube(e, .0085, 7), "mo_chrome")
    # floor with rubber strips
    f = Solid(lambda x, y, z: rbox(x, y, z, (-.08, .235, 0), (.215, .024, .205), .022), (-.34, .18, -.26), (.18, .29, .26)).net((.030, .016, .030))
    A(f, "PAINT")
    A(many(box(.34, .008, .020, .003), [((-.055, .262, z), (0, 0, 0), 1) for z in np.linspace(-.165, .165, 7)]), "mo_black")
    for s in (-1, 1):
        A(tube([(-.30, .240, s * .208), (.14, .240, s * .208)], .008, 6), "mo_chrome")
    A(tube(crv([hd - ax * .22, (.440, .50, 0), (.345, .275, 0), (.12, .200, 0), (-.34, .215, 0)], 5), .032, 11), "mo_iron")
    t = np.linspace(0, 1, 15)
    A(tube(hd + ax * (-.270 + .400 * t)[:, None], np.interp(t, [0, .05, .5, 1], [.030, .037, .047, .052]), 22), "PAINT")          # casing of the column
    A(tube([hd - ax * .285, hd - ax * .262], .040, 20), "mo_chrome")
    # glove box and hook behind the shield
    A(Solid(lambda x, y, z: rbox(x, y, z, (.268, .660, 0), (.048, .105, .135), .030), (.18, .52, -.18), (.36, .80, .18)).net((.026, .026, .030)), "PAINT")
    R.line([[(.219, .735, -.10), (.219, .735, .10)]], .006, "mo_seal", "frame")
    A(sphere(.010, 10, 7).move((.219, .700, 0)), "mo_chrome")
    A(tube(crv([(.315, .845, 0), (.262, .845, 0), (.247, .822, 0), (.262, .802, 0)], 4), .006, 6), "mo_chrome")
    # ---- rear body: one egg with round cheeks, cut open round the wheel
    def g(x, y, z):
        d = smin(ell(x, y, z, (-.560, .455, 0), (.400, .225, .150)), ell(x, y, np.abs(z), (-.585, .400, .120), (.300, .160, .095)), .08)
        d = smin(d, rbox(x, y, z, (-.420, .570, 0), (.190, .110, .118), .050), .10)
        return rmax(d, .250 - y, .02)
    B = Solid(g, (-1.02, .20, -.27), (-.14, .74, .27))
    m = B.net((.030, .028, .026))
    cutw = lambda p: np.hypot(p[:, 0] - Bk[0], p[:, 1] - Bk[1]) - .262
    m = clip(m, lambda p: np.where(p[:, 1] < .30, cutw(p), 1.0), B)[0]
    A(m, "PAINT")
    A(inside(m, .008), "mo_seal")
    for s in (-1, 1):
        A(tube(B.side(crv([(-.300, .520), (-.45, .555), (-.66, .540), (-.86, .455)], 5), s, .001, .03), .0055, 6), "mo_chrome")
        for k in range(6):                                         # cooling slots in the cheek
            q = B.side([(-.52 - k * .036, .455), (-.545 - k * .036, .375)], s, .002, .04)
            A(tube(q, .0065, 6), "mo_seal")
        R.line([B.side(crv([(-.30, .47), (-.33, .33), (-.42, .27)], 5), s, .0015, .03)], .005, "mo_seal", "frame")
    # seat with piping, carrier behind
    sf = lambda x, y, z: smin(rbox(x, y, z, (-.360, .755, 0), (.170, .038, .135 - .045 * np.clip((x + .28) / .10, 0, 1)), .034), rbox(x, y, z, (-.620, .775, 0), (.140, .036, .120), .034), .06)
    SB = Solid(sf, (-.80, .68, -.18), (-.15, .85, .18))
    A(SB.net((.030, .024, .028)), "mo_leather")
    A(box(.50, .030, .200, .012).move((-.47, .710, 0)), "mo_black")
    for x in np.r_[np.arange(-.47, -.24, .048), np.arange(-.72, -.52, .048)]:
        R.line([SB.top([(x, zz) for zz in np.linspace(-.10, .10, 7)], .001, None)], .005, "mo_leather_bk", "frame")
    for s in (-1, 1):
        A(tube(crv([(-.72, .690, s * .085), (-.82, .735, s * .095), (-1.00, .745, s * .085), (-1.02, .745, 0)], 5), .0085, 7), "mo_chrome")
        A(tube([(-.86, .600, s * .055), (-.93, .742, s * .055)], .0075, 6), "mo_chrome")
    for z in (-.045, 0, .045):
        A(tube([(-.80, .738, z), (-1.015, .748, z)], .006, 6), "mo_chrome")
    # tail lamp, plate, engine side, silencer, stand, kick lever
    A(xlathe([(.040, -.02), (.042, .010), (.036, .020), (.020, .028), (.001, .030)], 20).move((-.945, .520, 0), (0, 180, -8)), "TAIL")
    A(torus(.0415, .006, 22, 7).move((-.952, .519, 0), (0, 90, 0)), "mo_chrome")
    into(R, "frame", lambda q: W.plate(q, (-.945, .385, 0), -90, .17, .13, "mo_white", -8))
    A(box(.02, .10, .06, .004).move((-.925, .43, 0)), "mo_black")
    A(tube(crv([(-.33, .235, .02), (-.45, .225, .085), (Bk[0], r, .085)], 5), [.045] * 6 + [.040] * 5, 12), "mo_alloy_dk")
    A(zlathe([(.074, 0), (.076, .018), (.064, .034), (.030, .042), (.001, .043)], 26).move((Bk[0] + .02, r + .010, .092)), "mo_alloy")
    A(tube(crv([(-.36, .190, .05), (-.44, .150, .11), (-.52, .150, .145)], 4), .014, 8), "mo_iron")
    q0, q1 = np.array([-.50, .152, .150]), np.array([-.865, .185, .165])
    A(tube(q0 + (q1 - q0) * np.linspace(0, 1, 9)[:, None], [.024, .036, .041, .042, .042, .042, .041, .036, .026], 16), "mo_chrome")
    A(tube([q1, q1 + (q1 - q0) * .10], .011, 9, caps=False), "mo_iron")
    A(tube(crv([(-.505, .245, .145), (-.52, .33, .195), (-.565, .345, .205)], 4), .0075, 6), "mo_alloy")
    A(tube([(-.565, .345, .195), (-.565, .345, .250)], .011, 8), "mo_black")
    a_, c_ = np.array([-.600, .245, -.105]), np.array([-.560, .420, -.105])
    A(tube([a_, c_], .016, 10), "mo_gloss")
    A(coil(a_, c_, .026, 6, .005), "mo_chrome")
    A(tube([Bk + [0, 0, -.115], Bk + [0, 0, .10]], .012, 8), "mo_chrome")
    R.part("stand", (-.300, .205, 0), (0, 0, 0), "frame")          # two-legged stand: the scooter stays upright on it
    for s in (-1, 1):
        A(tube(crv([(-.300, .205, s * .055), (-.325, .10, s * .110), (-.340, .012, s * .150)], 4), .0105, 7), "mo_chrome", "stand")
        A(sphere(.014, 9, 6).move((-.340, .014, s * .152)), "mo_black", "stand")
    A(tube([(-.300, .205, -.06), (-.300, .205, .06)], .012, 8), "mo_iron", "stand")
    # ---- steering: one-sided fork, round mudguard, column, bar cover with the lamp, mirrors
    A(tube([hd - ax * .20, hd + ax * .150], .022, 12), "mo_chrome", st)
    A(tube(crv([hd - ax * .20, hd - ax * .33 + [0, 0, -.02], F + [-.035, .115, -.088], F + [0, 0, -.092]], 5), .025, 11), "PAINT", st)
    A(cyl(.034, .034, seg=18).move(tuple(F + [0, 0, -.108]), (90, 0, 0)), "mo_alloy", st)
    A(tube([F + [0, 0, -.115], F + [0, 0, .062]], .011, 9), "mo_chrome", st)
    a_, c_ = F + [-.020, .025, -.120], hd - ax * .30 + [.010, 0, -.075]
    A(tube([a_, c_], .011, 9), "mo_gloss", st)
    A(coil(a_, c_, .0195, 7, .0042), "mo_chrome", st)
    MG = Solid(lambda x, y, z: ell(x, y, z, (F[0], F[1] + .012, 0), (.266, .262, .110)), (.33, -.06, -.14), (.92, .53, .14))
    mg = keep(MG.net((.024, .022, .020)), lambda p: p[:, 1] - .275, MG)
    A(mg, "PAINT", st)
    A(inside(mg, .005), "mo_seal", st)
    A(rim(shift(mg, .001), 0, .009), "mo_chrome", st)
    A(tube(MG.top([(x, 0) for x in np.linspace(F[0] + .240, F[0] - .17, 12)], .002, None), .0055, 6), "mo_chrome", st)
    bc = hd + ax * .185
    cov = Solid(lambda x, y, z: smin(smin(ell(x, y, z, (bc[0] + .015, bc[1], 0), (.100, .070, .105)), worm(x, y, np.abs(z), [(bc[0], bc[1] + .012, .06, .040), (bc[0] - .035, bc[1] + .022, .215, .024)], .03), .05), rbox(x, y, z, (bc[0] - .025, bc[1] + .045, 0), (.05, .022, .062), .02), .03),
                (bc[0] - .16, bc[1] - .11, -.27), (bc[0] + .16, bc[1] + .13, .27))
    A(cov.net((.022, .020, .022)), "PAINT", st)
    lp = bc + [.137, -.002, 0]
    A(xlathe([(.050, -.090), (.064, -.050), (.073, -.010), (.075, .012), (.066, .018), (.063, .006)], 28).move(tuple(lp)), "mo_chrome", st)
    A(xlathe([(.064, .004), (.050, -.008), (.024, -.015), (.001, -.017)], 26).move(tuple(lp)), "HEAD", st)
    A(xlathe([(.064, .008), (.048, .021), (.024, .027), (.001, .028)], 26).move(tuple(lp)), "mo_cover", st, False)
    A(tube([lp + [.004, -.014, 0], lp + [.004, .014, 0]], .009, 10), "mo_chrome", st)
    c = bc + [-.048, .072, 0]                                      # one clock turned to the rider
    A(xlathe([(.036, -.012), (.040, .004), (.036, .009), (.034, .003)], 24).move(tuple(c), (0, 180, 52)), "mo_chrome", st)
    A(xlathe([(.034, .003), (.001, .003)], 24).move(tuple(c), (0, 180, 52)), "mo_dial", st)
    A(box(.003, .024, .003, 0).move((.005, .004, 0), (35, 0, 0)).move(tuple(c), (0, 180, 52)), "mo_red_hi", st)
    for s in (-1, 1):
        g0, g1 = bc + [-.030, .022, s * .205], bc + [-.060, .020, s * .345]
        A(tube([g0, g1], .0165, 12), "mo_black", st)
        A(tube([g1 + (g0 - g1) * .02, g1 + (g1 - g0) * .06], [.021, .018], 12), "mo_black", st)
        A(tube(crv([g0 + (g0 - g1) * .10 + [.022, 0, 0], g0 + [.055, -.006, 0], g0 + (g1 - g0) * .6 + [.050, -.012, 0], g1 + [.046, -.012, 0]], 4), .0065, 7), "mo_alloy", st)
        A(tube(crv([g0 + [.004, .012, -s * .02], g0 + [.018, .10, s * .010], g0 + [.012, .175, s * .035]], 4), .005, 6), "mo_chrome", st)
        A(xlathe([(.049, -.008), (.055, -.002), (.050, .009), (.024, .018), (.001, .020)], 22).move(tuple(g0 + [.012, .222, s * .040]), (0, -s * 6, 5)), "mo_chrome", st)
        A(xlathe([(.050, .007), (.001, .007)], 22).move(tuple(g0 + [.012, .222, s * .040]), (0, 180 - s * 6, -5)), "mo_cut", st)
        A(ellip((.024, .019, .017)).move((.310, .700, s * .195)), "mo_amber")
        A(ellip((.022, .018, .016)).move((-.905, .480, s * .115)), "mo_amber")
    b.wheel("w0", tuple(F), True)
    b.wheel("w1", tuple(Bk))
    for n_ in ("w0", "w1"):
        W_ = lambda q, mt: R.add(q, mt, part=n_)
        w = .092
        t = np.radians(np.linspace(-66, 66, 11))
        k = .64
        crown = [(r - w * .5 * (1 - math.cos(a)) * 1.02, w * .52 * math.sin(a)) for a in t]
        W_(zlathe([(r * k, -w * .34), (r * .80, -w * .49)] + crown + [(r * .80, w * .49), (r * k, w * .34)], 40), "mo_tyre")
        W_(zlathe([(r * .70, -w * .435), (r * .84, -w * .478), (r * .84, -w * .485), (r * .70, -w * .445)][::-1], 40), "mo_tyre")
        for s in (-1, 1):
            q = [(r * k, w * .34), (r * (k + .02), w * .43), (r * (k - .03), w * .42), (r * (k - .08), w * .22), (r * .30, w * .16), (r * .26, w * .30), (r * .16, w * .42), (.001, w * .43)]
            W_(zlathe(q, 34).move(rot=(0, 0 if s > 0 else 180, 0)), "PAINT2")
            W_(many(cyl(.0075, .010, seg=6).move(rot=(90 * s, 0, 0)), [((math.cos(a) * r * .40, math.sin(a) * r * .40, s * w * .19), (0, 0, 0), 1) for a in np.arange(5) * 2 * PI / 5]), "mo_chrome")
            W_(many(cyl(.0135, .003, seg=12).move(rot=(90 * s, 0, 0)), [((math.cos(a) * r * .50, math.sin(a) * r * .50, s * w * .215), (0, 0, 0), 1) for a in (np.arange(8) + .5) * 2 * PI / 8]), "mo_seal")
        n = 34
        for sg in (-1, 1):
            a_ = math.radians(28) * sg
            e_ = r - w * .5 * (1 - math.cos(a_)) * 1.02 - .0014
            W_(many(box(.004, .007, w * .30, 0, False).move(rot=(0, -28 * sg, 0)), [((math.cos(a) * e_, math.sin(a) * e_, w * .52 * math.sin(a_)), (0, 0, math.degrees(a)), 1) for a in 2 * PI * (np.arange(n) + (sg > 0) * .5) / n]), "mo_seal")
    r3 = lambda q: tuple(round(float(x), 3) for x in q)
    info = {"length": 1.95, "width": .74, "height": 1.24, "wheel_r": r, "wheelbase": 1.25, "wheels": ["w0", "w1"], "rider": (-.360, .800, 0), "pillion": (-.620, .815, 0), "driver": (-.360, .800, 0), "seats": [(-.360, .800, 0), (-.620, .815, 0)],
            "grips": [r3((g0 + g1) / 2 * [1, 1, sg]) for sg in (-1, 1)], "feet": [(.030, .268, -.125), (.030, .268, .125)], "steer": {"part": "steer", "axis": "own y", "turn": 40}, "lean": {"part": "frame", "axis": "x", "parked": 0}, "stand": {"part": "stand", "down": (0, 0, 0), "up": (0, 0, -88)}}
    return R, info


def scooter(S, at=(0, 0, 0), yaw=0, node=None, color="#7fc4b4", second="#f1ead8", parked=True, lights=False):
    """small step-through scooter, 1.95 m: leg shield with bright edge, flat floor, round lamp on the bar cover, long seat, carrier (second = wheel colour). parked: on its two-legged stand, else stand folded.
    Parts: frame rot x = lean, steer rot y (raked axis, up to 40), w0 w1 spin on z (r .225), stand rot z 0 down to -88 up"""
    mats(S)
    return _two(S, ("scooter",), _scooter, (), at, yaw, node, parked, lights, dict(PAINT=W.paintm(S, color), PAINT2=W.paintm(S, second)))


# ---------------------------------------------------------------- 10. sidecar for the motorbike
def _sidecar():
    """measured from the motorbike's own middle, so it is set down with the same at and yaw; it stands on the right (+z)"""
    R = Rec()
    A = lambda m, mat, part=None, shadow=True: part_add(R, m, mat, part, shadow)
    zc, r = .665, .315
    X = np.array([-1.02, -.98, -.85, -.60, -.30, .05, .40, .65, .84, .96, 1.00])
    hw = lambda x: np.interp(x, Xf, Wf)
    top = lambda x: np.interp(x, Xf, Tf)
    bot = lambda x: np.interp(x, Xf, Bf)
    Xf = np.linspace(X[0], X[-1], 240)
    Wf = Pc(X, [.02, .075, .155, .222, .252, .262, .245, .200, .135, .065, .02])(Xf)
    Tf = Pc(X, [.500, .545, .635, .715, .735, .735, .710, .660, .590, .520, .475])(Xf)
    Bf = Pc(X, [.450, .405, .335, .290, .275, .275, .285, .315, .360, .410, .445])(Xf)

    def f(x, y, z):
        w, t, b = hw(x), top(x), bot(x)
        h, m = (t - b) / 2, (t + b) / 2
        a, c = np.abs(z - zc) / w, np.abs(y - m) / h
        q = (a ** 2.6 + c ** 2.6) ** (1 / 2.6)
        d = (q - 1) * np.minimum(w, h) * .85
        return np.maximum(d, np.maximum(x - 1.0, -1.02 - x))
    B = Solid(f, (-1.10, .20, zc - .32), (1.08, .82, zc + .32))
    m = B.net((.034, .026, .026))
    oval = Prof(rpoly([(-.40, -.165), (.16, -.185), (.30, -.120), (.30, .120), (.16, .185), (-.40, .165)], (.09, .12, .11, .11, .12, .09), 7))
    g = lambda p: np.where(p[:, 1] > .55, oval(p[:, 0], p[:, 2] - zc), 1.0)
    m = clip(m, g, B)[0]
    line = lambda p: p[:, 1] - (.500 + .02 * p[:, 0])               # two colours: a band runs along the side
    A(keep(m, line, B), "PAINT")
    A(keep(m, lambda p: -line(p), B), "PAINT2")
    A(inside(m, .014), "mo_leather_bk")
    o = rpoly([(-.40, -.165), (.16, -.185), (.30, -.120), (.30, .120), (.16, .185), (-.40, .165)], (.09, .12, .11, .11, .12, .09), 7)
    e = B.top(o + np.sign(o) * .004 + [0, zc], .004, None)
    A(tube(loop(e), .0165, 9, caps=False), "mo_leather")           # padded edge
    for s in (-1, 1):
        A(tube(np.array([_on(B, x, .500 + .02 * x, zc, s) for x in np.linspace(-.93, .93, 40)]), .0065, 6), "mo_chrome")
    # inside: seat, back, floor, grab bar
    A(_cushion((.38, .11, .33), .045, .042, .012).move((-.165, .445, zc)), "mo_leather")
    A(_cushion((.085, .32, .30), .040, .042).move((-.345, .605, zc), (0, 0, 13)), "mo_leather")
    A(box(.36, .10, .31, .02).move((-.17, .355, zc)), "mo_black")
    A(box(.72, .012, .30, .004).move((.32, .315, zc)), "mo_black")
    A(tube(crv([(.270, .700, zc - .10), (.235, .690, zc - .08), (.235, .690, zc + .08), (.270, .700, zc + .10)], 4), .008, 7), "mo_chrome")
    # small windscreen, its own part: folds forward
    R.part("screen", (.300, .715, zc), (0, 0, 22))
    t = np.linspace(-1, 1, 13)
    V = np.array([[(-.055 * abs(u) ** 2 - .02 * v, .20 * v * (1 - .32 * abs(u) ** 3) + .010, u * (.175 - .012 * v)) for u in t] for v in np.linspace(0, 1, 5)])
    for x in (5, -5):
        R.add(W.facing(sheet(V), (x, .1, 0)), "mo_glass", part="screen", shadow=False)
    R.add(tube(np.vstack([V[:, 0], V[-1, 1:-1], V[::-1, -1]]), .0065, 7), "mo_chrome", part="screen")
    R.add(tube(V[0], .011, 8), "mo_seal", part="screen")
    for s in (-1, 1):
        R.add(tube([(-.045, .005, s * .165), (-.055, .100, s * .160)], .008, 6), "mo_chrome", part="screen")
    # nose: middle line, grab rail; tail: lid with hinges, handle, two straps and a rack
    A(tube(B.top([(.36, zc), (.93, zc)], .002), .0065, 6), "mo_chrome")
    c0, c1, c2 = (B.top([(x, zc), (x + .001, zc)], 0, None)[0] for x in (.46, .62, .78))
    for s in (-1, 1):
        A(tube(crv([c0 + [0, -.012, s * .10], c0 + [.03, .050, s * .10], c1 + [0, .060, s * .085], c2 + [-.02, .055, s * .055], c2 + [.03, .040, 0]], 5), .0085, 7), "mo_chrome")
    lid = rpoly([(-.50, -.130), (-.82, -.080), (-.82, .080), (-.50, .130)], .045, 5) + [0, zc]
    R.line([B.top(loop(np.c_[lid[:, 0], lid[:, 1]]), .0015, None)], .007, "mo_seal")
    for z in (-.07, .07):
        c = B.top([(-.505, zc + z), (-.506, zc + z)], 0, None)[0]
        A(box(.060, .012, .030, .004, False).move(tuple(c), (0, 0, 4)), "mo_chrome")
    c = B.top([(-.79, zc), (-.791, zc)], 0, None)[0]
    A(tube(crv([c + [0, 0, -.035], c + [-.012, .026, -.030], c + [-.012, .026, .030], c + [0, 0, .035]], 4), .006, 6), "mo_chrome")
    for z in (-.055, 0, .055):
        A(tube(B.top([(-.56, zc + z), (-.72, zc + z)], .022, .03), .0065, 6), "mo_chrome")
    for x in (-.57, -.71):
        A(tube(B.top([(x, zc - .075), (x, zc + .075)], .014, .03), .0065, 6), "mo_chrome")
    # frame: tube loop under the body, springs, step, four struts to the bike
    y = .235
    A(tube(loop(crv([(.70, y, .50), (.74, y, .56), (.74, y, .76), (.68, y, .83), (-.72, y, .87), (-.78, y, .80), (-.78, y, .50), (-.70, y, .435), (.60, y, .435)], 4)), .0175, 9, caps=False), "FRAME")
    for x in (.42, -.16):
        A(tube([(x, y, .435), (x, y, .850)], .014, 8), "FRAME")
    for s in (-1, 1):
        A(coil((-.66, y + .012, zc + s * .13), (-.66, .345, zc + s * .13), .026, 4.5, .0055), "mo_steel")
        A(box(.09, .07, .05, .008, False).move((.52, .275, zc + s * .14)), "mo_iron")
    A(box(.30, .014, .11, .004, False).move((.24, .250, .905)), "mo_black")
    A(many(box(.27, .006, .010, .002, False), [((.24, .259, .905 + z), (0, 0, 0), 1) for z in (-.034, -.011, .011, .034)]), "mo_steel")
    for q in ([(.18, .205, .118), (.20, .225, .28), (.20, y, .440)], [(.318, .560, .098), (.330, .47, .26), (.34, y + .01, .440)], [(-.235, .425, .112), (-.300, .435, .300), (-.320, y + .01, .440)], [(-.500, .748, .112), (-.560, .60, .300), (-.560, y + .01, .440)]):
        A(tube(crv(q, 5), .0145, 9), "FRAME")
        A(sphere(.027, 12, 8).move(q[0]), "mo_steel")
        A(sphere(.024, 12, 8).move(q[-1]), "FRAME")
    # wheel on a short swinging arm, mudguard, lamps
    c = np.array([-.42, r, 1.035])
    A(tube(crv([(-.05, y, .865), (-.18, .262, .925), c + [0, 0, -.075]], 5), .020, 9), "FRAME")
    A(tube([c + [0, 0, -.09], c + [0, 0, .062]], .013, 9), "mo_steel")
    A(tube([(-.46, y, .868), (-.45, .42, .900), (-.43, .60, .955)], .011, 7), "FRAME")
    A(tube([(-.40, .335, .945), (-.44, .56, .925)], .017, 10), "mo_gloss")
    t = np.radians(np.linspace(-4, 184, 23))
    G = np.array([[c + [math.cos(a) * (r + .036 - .020 * u * u), math.sin(a) * (r + .036 - .020 * u * u), u * .080] for u in np.linspace(-1, 1, 9)] for a in t])
    mg = sheet(G).outward(c)
    A(mg, "PAINT")
    A(inside(mg, .005), "mo_seal")
    for k in (0, -1):
        A(tube(G[:, k], .0055, 6), "PAINT")
    A(tube(G[:, 4] + (G[:, 4] - c) * .008, .006, 6), "mo_chrome")
    p = c + [math.cos(math.radians(62)) * (r + .036), math.sin(math.radians(62)) * (r + .036), 0]
    A(xlathe([(.001, -.075), (.022, -.062), (.040, -.028), (.044, .008), (.040, .016), (.037, .008)], 22).move(tuple(p + [.01, .045, 0])), "mo_chrome")
    A(xlathe([(.038, .010), (.026, .018), (.001, .022)], 22).move(tuple(p + [.01, .045, 0])), "HEAD")
    A(tube([p + [-.005, -.01, 0], p + [0, .02, 0]], .012, 8), "mo_chrome")
    q = c + [-math.cos(math.radians(38)) * (r + .036), math.sin(math.radians(38)) * (r + .036), 0]
    A(xlathe([(.026, -.02), (.028, .008), (.020, .016), (.001, .020)], 18).move(tuple(q + [-.004, .012, 0]), (0, 180, 0)), "TAIL")
    R.part("w2", tuple(c))
    bike_wheel(R, "w2", r, .118, "wire", "mo_chrome", discs=(), drum=True)
    # canvas cover rolled up and strapped behind the seat
    A(tube([(-.500, .765, zc - .150), (-.505, .768, zc), (-.500, .765, zc + .150)], .034, 12), "mo_canvas")
    for z in (-.09, .09):
        A(torus(.0355, .006, 18, 6).move((-.502, .766, zc + z)), "mo_leather")
    info = {"length": 2.02, "width": round(1.035 + .08 - .10, 2), "height": .93, "wheel_r": r, "wheels": ["w2"], "passenger": (-.165, .510, zc), "seats": [(-.165, .510, zc)], "feet": [(.50, .335, zc - .07), (.50, .335, zc + .07)], "put": (0, 0, 0), "wheel": tuple(float(v) for v in c),
            "screen": {"part": "screen", "up": 22, "folded": -50}}
    return R, info


def _on(B, x, y, zc, s, off=.002):
    """point of a body's flank at x, y, looked for from the middle plane zc outwards"""
    z = zc + s * np.linspace(0, .34, 341)
    d = B.f(np.full(341, x), np.full(341, y), z)
    k = int(np.argmax(d > 0)) if (d > 0).any() else 340
    return (x, y, z[k] + s * off)


def sidecar(S, at=(0, 0, 0), yaw=0, node=None, color="#b3261e", second="#efe6d2", frame="#22232a", to=None, lights=False):
    """sidecar for motorbike(..., parked=False), on its right side: give it the same at and yaw as the bike, or to="bike node" with at (0, 0, 0) and it rides along with that node.
    Two-colour boat body with an open seat, small windscreen, rolled cover, lid and rack behind. Parts: w2 spins on z (r .315), screen rot z 22 upright to -50 folded forward"""
    mats(S)
    return _two(S, ("sidecar",), _sidecar, (), at, yaw, node, False, lights, dict(PAINT=W.paintm(S, color), PAINT2=W.paintm(S, second), FRAME=W.paintm(S, frame)), to)
