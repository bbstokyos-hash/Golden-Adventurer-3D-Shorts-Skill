"""An ancient oared warship, made by code. y = 0 is the water line, bow to +x, the deck is flat at DECK, the stern deck at POOP.
galley(S, node, team, full=True)   full: every plank, oars as own parts <node>_oN (near side z > 0) and <node>_fN (far side); full=False: light version for the fleet, all in one part
teams: "red" (ox-blood red, ochre, cream sails with a sun over waves) and "blue" (deep blue, white, gold star); "king" is violet with a gilded tent"""
import math

import cv2
import numpy as np

import calmpaint as PA
import props as P
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, tube

L, DECK, POOP, XP = 28.0, 2.5, 3.15, -8.6                           # length, deck heights, where the stern deck begins
OARX = np.linspace(-7.4, 7.6, 13)
OARY, OARZ = 1.72, 3.05                                            # where an oar goes through the box at the side
MASTX, MASTH = 2.0, 11.5
RAIL = .72
TEAM = {"red": dict(main="#b5342a", band="#e9b24a", low="#5a3626", sail="#f3e6c8", mark="#b5342a", trim="gl_gold", sh=("#b5342a", "#e9b24a", "#f3e6c8")),
        "blue": dict(main="#24508f", band="#f1ead8", low="#3a3140", sail="#e9eef2", mark="#24508f", trim="gl_gold", sh=("#24508f", "#f1ead8", "#5fa7c9")),
        "king": dict(main="#5b2f86", band="#f0c04a", low="#3a2a44", sail="#efe3f4", mark="#5b2f86", trim="gl_gold", sh=("#5b2f86", "#f0c04a", "#efe3f4"))}


def half(x):
    """half the width of the deck at x"""
    x = np.asarray(x, float)
    f = np.clip((x - 4.5) / 8.6, 0, 1)
    a = np.clip((-6.5 - x) / 6.6, 0, 1)
    return 2.55 * (1 - f ** 2.1) ** .8 * (1 - .62 * a ** 1.8) + .05


def top(x):
    """height of the side at x"""
    x = np.asarray(x, float)
    return DECK + .05 + .9 * np.clip((x - 9.0) / 4.4, 0, 1) ** 1.6 + (POOP - DECK) * np.clip((-8.2 - x) / .5, 0, 1) + 1.5 * np.clip((-10.2 - x) / 3.2, 0, 1) ** 1.7


def hull(nx=54, nu=12):
    X = np.linspace(-13.4, 13.2, nx)
    V = []
    for x in X:
        w, h = float(half(x)), float(top(x))
        k = -1.0 + 1.5 * np.clip((-9.0 - x) / 4.4, 0, 1) ** 1.6 + .5 * np.clip((x - 11.2) / 2.0, 0, 1) ** 2     # the keel rises at both ends
        u = np.linspace(0, 1, nu)
        zz = w * np.sin(u * math.pi / 2) ** .62
        yy = k + (h - k) * (1 - np.cos(u * math.pi / 2)) ** .82
        q = np.stack([np.full(nu, x), yy, zz], 1)
        V.append(np.vstack([q[::-1], (q * [1, 1, -1])[1:]]))
    return X, np.array(V)


def side_tex(main, band, low, n=2048, seed=9):
    """the painted planks: v = 0 a metre under the water, 1 at the rail"""
    r = np.random.default_rng(seed)
    v = 1 - np.linspace(0, 1, n, endpoint=False)
    x = np.zeros((n, n, 3), np.float32)
    for a, b, c in ((0, .36, low), (.36, .385, "#241820"), (.385, .70, main), (.70, .72, "#241820"), (.72, .84, band), (.84, .86, "#241820"), (.86, 1.01, main)):
        x[(v >= a) & (v < b)] = T.rgb(c)
    u = np.arange(n)
    yy = lambda t: int((1 - t) * n)
    per = n // 16                                                  # a running wave pattern in the band
    for j in range(17):
        c = (j * per, yy(.765))
        cv2.ellipse(x, c, (int(per * .34), int(n * .032)), 0, 180, 400, T.hx(main), 13, cv2.LINE_AA)
        cv2.circle(x, (int(c[0] + per * .5) % n, yy(.775)), 9, T.hx(main), -1, cv2.LINE_AA)
    rows = 17
    k = np.floor(v * rows).astype(int)
    for q in range(rows):
        m = np.where(k == q)[0]
        j = np.sort(r.integers(0, n, 3))
        x[m] *= r.uniform(.87, 1.09, 4)[np.searchsorted(j, u)][None, :, None]
        y = int(m.min())
        x[y:y + 7] *= .50
        x[y + 7:y + 13] *= 1.14
        for z in j:
            x[m.min():m.max(), z:z + 6] *= .55
            for d in (-20, 26):
                for e in (.3, .7):
                    cv2.circle(x, (int(z + d) % n, int(m.min() + (m.max() - m.min()) * e)), 6, [44, 32, 32], -1, cv2.LINE_AA)
    x = x * (1 + .12 * T.strokes(n, 2600, 190, 7, 0, .04, seed + 1) + .18 * (T.noise(n, 6, seed + 2, 4) - .5))[..., None]
    f = np.clip(T.rust_runs(n, 46, seed + 3, 12, 260), 0, 1)[..., None] * .28
    x = x * (1 - f * .6)
    s = np.clip((.40 + .05 * T.noise(n, 12, seed + 4, 3)[0][None, :] - v[:, None]) * 18, 0, 1)[..., None] * .30     # damp foot
    return T.done(x * (1 - s) + T.rgb("#2f5a50") * s)


def sail_tex(cloth, mark, kind, n=1024, seed=12):
    r = np.random.default_rng(seed)
    x = np.ones((n, n, 1)) * T.rgb(cloth)
    x = x * (1 + .03 * T.strokes(n, 900, 220, 14, np.pi / 2, .15, seed) + .13 * (T.noise(n, 4, seed + 1, 4) - .5))[..., None]
    x = T.done(x).copy()
    m, c, k = T.hx(mark), (n // 2, int(n * .47)), n / 1024
    cv2.rectangle(x, (0, 0), (n, int(70 * k)), m, -1)
    cv2.rectangle(x, (0, n - int(80 * k)), (n, n), m, -1)
    if kind == "red":                                              # a sun with long rays over three waves
        for j in range(16):
            a = j * math.pi / 8
            p = [(math.cos(a + d) * R, math.sin(a + d) * R) for d, R in ((-.10, 190 * k), (0, (330 if j % 2 == 0 else 262) * k), (.10, 190 * k))]
            cv2.fillPoly(x, [np.int32([(c[0] + q[0], c[1] - 60 * k + q[1]) for q in p])], m, cv2.LINE_AA)
        cv2.circle(x, (c[0], int(c[1] - 60 * k)), int(165 * k), m, -1, cv2.LINE_AA)
        cv2.circle(x, (c[0], int(c[1] - 60 * k)), int(112 * k), T.hx(cloth), int(16 * k), cv2.LINE_AA)
        for q in range(2):
            u = np.linspace(.12, .88, 90)
            cv2.polylines(x, [np.int32(np.stack([u * n, n * (.80 + .055 * q) + 20 * k * np.sin(u * 38)], 1))], False, m, int(20 * k), cv2.LINE_AA)
    else:                                                          # an eight-pointed star in a ring of dots
        for R, w in ((330, 1), (215, 0)):
            p = []
            for j in range(16):
                a = j * math.pi / 8 + math.pi / 2
                q = (R if j % 2 == 0 else R * .40) * k
                p.append((c[0] + math.cos(a) * q, c[1] - math.sin(a) * q))
            cv2.fillPoly(x, [np.int32(p)], m if w else T.hx("#f0c04a"), cv2.LINE_AA)
        for j in range(24):
            a = j * math.pi / 12
            cv2.circle(x, (int(c[0] + math.cos(a) * 385 * k), int(c[1] + math.sin(a) * 385 * k)), int(17 * k), m, -1, cv2.LINE_AA)
    for j in range(1, 7):                                          # sewn panels
        q = int(j * n / 7)
        cv2.line(x, (q, 0), (q, n), T.hx(cloth, .64), 4, cv2.LINE_AA)
        for y in range(10, n, 30):
            cv2.line(x, (q - 7, y), (q + 7, y + 8), T.hx(cloth, .56), 2, cv2.LINE_AA)
    return x


def shield_tex(a, b, c, kind, n=512, seed=3):
    """a round painted shield with its bronze rim; the picture fills the disc"""
    x = np.ones((n, n, 3), np.float32) * T.rgb(a)
    m = (n // 2, n // 2)
    B, C = T.hx(b), T.hx(c)
    if kind == 0:                                                  # sun wheel
        for j in range(12):
            q = j * math.pi / 6
            cv2.fillPoly(x, [np.int32([(m[0] + math.cos(q + d) * R, m[1] + math.sin(q + d) * R) for d, R in ((-.13, 70), (0, 205), (.13, 70))])], B, cv2.LINE_AA)
        cv2.circle(x, m, 78, B, -1, cv2.LINE_AA)
        cv2.circle(x, m, 40, C, -1, cv2.LINE_AA)
    elif kind == 1:                                                # three legs of a spiral
        for j in range(3):
            q = np.linspace(0, 3.3, 40)
            p = np.stack([m[0] + np.cos(q + j * 2.094) * q * 56, m[1] + np.sin(q + j * 2.094) * q * 56], 1)
            cv2.polylines(x, [np.int32(p)], False, B, 38, cv2.LINE_AA)
    elif kind == 2:                                                # rings
        for R, k in ((180, B), (125, C), (70, B)):
            cv2.circle(x, m, R, k, 26 if R > 80 else -1, cv2.LINE_AA)
    else:                                                          # a wave cut in half
        u = np.linspace(0, n, 60)
        cv2.fillPoly(x, [np.int32(np.vstack([np.stack([u, m[1] + 34 * np.sin(u / 40)], 1), [[n, n], [0, n]]]))], B, cv2.LINE_AA)
        cv2.circle(x, (m[0], 150), 48, C, -1, cv2.LINE_AA)
    x *= (1 + .16 * (T.noise(n, 6, seed, 4) - .5) + .08 * T.strokes(n, 700, 90, 5, .6, .5, seed))[..., None]
    cv2.circle(x, m, n // 2 - 14, T.hx("#d79a3a"), 30, cv2.LINE_AA)
    cv2.circle(x, m, n // 2 - 32, T.hx("#6b4420"), 5, cv2.LINE_AA)
    return T.done(x)


def mats(S):
    P.mats(S)
    if "gl_deck" in S.mats:
        return
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    S.mat("gl_deck", "#ffffff", g("gl_deck2", PA.boards, "#bd7f45", 2048, 8, 31), 2.4, .78)
    S.mat("gl_beam", "#ffffff", g("gl_beam2", PA.timber, "#8f5830", 1024, 32), 1.5, .8)
    S.mat("gl_oar", "#ffffff", g("gl_oar2", PA.timber, "#b97c45", 1024, 33), 1.5, .8)
    S.mat("gl_gold", "#e3a336", rough=.34, metal=.6, emit=.10)
    S.mat("gl_bronze", "#c07a35", rough=.36, metal=.65, emit=.06)
    S.mat("gl_bronze_d", "#7c4a24", rough=.45, metal=.5)
    S.mat("gl_white", "#fff8ea", rough=.6)
    S.mat("gl_black", "#1d1822", rough=.5)
    S.mat("gl_rope", "#d8b078", rough=.95)
    S.mat("gl_iron", "#4a4652", rough=.45, metal=.5)
    S.mat("gl_hide", "#b58a5e", rough=.95)
    S.mat("gl_plank", "#ffffff", g("gl_plank", PA.boards, "#8a4f2c", 2048, 6, 35, "#3a2018", 2, .10, 4), 1.8, .8)
    S.mat("gl_purple", "#7a3fae", rough=.85)
    S.mat("gl_purple_d", "#4d2478", rough=.85)
    S.mat("gl_coal", "#ff8a3a", kind="flat", emit=1.4)
    S.mat("gl_wash", "#ffffff", g("gl_wash", foam_tex), 1.0, .85, alpha=.99, emit=.10, flow=(.10, 0))
    S.mat("gl_skin", "#fbf4ea", rough=.8)
    for t, c in TEAM.items():
        S.mat(f"gl_side_{t}", "#ffffff", g(f"gl_side_{t}", side_tex, c["main"], c["band"], c["low"]), 1.0, .6, bump=.45)
        S.mat(f"gl_sail_{t}", "#ffffff", g(f"gl_sail_{t}", sail_tex, c["sail"], c["mark"], "red" if t == "red" else "blue"), 1.0, .9)
        S.mat(f"gl_sailf_{t}", "#ffdca4", S.mats[f"gl_sail_{t}"]["tex"], 1.0, .9, emit=.18)      # our own sail: we see its shadow side, light comes through the cloth
        S.mat(f"gl_main_{t}", c["main"], rough=.6)
        S.mat(f"gl_band_{t}", c["band"], rough=.6)
        for k in range(4):
            a, b, d = [c["sh"][(k + j) % 3] for j in range(3)]
            S.mat(f"gl_sh_{t}{k}", "#ffffff", g(f"gl_sh_{t}{k}", shield_tex, a, b, d, k), 1.0, .5, bump=.3)


def shield(r=.42, seg=20):
    """a domed disc facing +z with a picture that fills it"""
    q = np.array([(1.0, -.02), (1.0, .03), (.86, .05), (.80, .035), (.5, .13), (.2, .17), (.001, .18)])
    m = lathe(np.stack([q[:, 0] * r, q[:, 1]], 1), seg).move((0, 0, 0), (90, 0, 0))
    m.uv = np.stack([.5 + m.v[:, 0] / r * .5, .5 + m.v[:, 1] / r * .5], 1)
    return m


def oar():
    """one oar along +z with its pivot at the origin; the blade ends in the water"""
    a, b = np.array([0, .42, -1.0]), np.array([0, -1.98, 4.4])
    d = (b - a) / np.linalg.norm(b - a)
    m = tube([a, b - d * 1.25], [.055, .045], 7)
    p = b - d * 1.35
    s = np.array([1.0, 0, 0])
    pts = [p - s * .05, p + s * .05, p + d * .35 + s * .15, b + s * .13, b - s * .13, p + d * .35 - s * .15]
    n = np.cross(s, d) * .025
    F = np.array([q + n for q in pts] + [q - n for q in pts])
    I = [[0, k, k + 1] for k in range(1, 5)] + [[6, 6 + k + 1, 6 + k] for k in range(1, 5)] + [t for k in range(6) for t in ([k, (k + 1) % 6, 6 + (k + 1) % 6], [k, 6 + (k + 1) % 6, 6 + k])]
    q = Mesh(F, I)
    return m + Mesh(q.v[q.i.ravel()], np.arange(len(q.i) * 3)) + Mesh(q.v[q.i[:, ::-1].ravel()], np.arange(len(q.i) * 3))


def edge(x, dz=0.0, y=None):
    x = np.asarray(x, float)
    return np.stack([x, top(x) if y is None else np.full(x.shape, y), half(x) + dz], -1)


def amphora(h=.62):
    """the outline of a plain jar, for the ship's own water and oil"""
    q = np.array([(.001, 0), (.10, .01), (.20, .16), (.27, .42), (.25, .62), (.12, .80), (.09, .92), (.13, 1.0), (.08, 1.0)])
    return lathe(np.stack([q[:, 0] * h, q[:, 1] * h], 1), 14)


def foam_tex(n=1024, seed=51):
    """broken white water: v = 1 solid at the hull, torn into threads and holes at v = 0; repeats along u. RGBA"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    k = 15
    p = r.uniform(0, 1, (k * k, 2))
    q = np.vstack([p + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    y, x = np.mgrid[0:n, 0:n] / n
    d, _ = cKDTree(q).query(np.stack([(x + .10 * (T.noise(n, 12, seed + 1, 3) - .5)).ravel(), (y + .10 * (T.noise(n, 12, seed + 2, 3) - .5)).ravel()], 1), k=2)
    c = ((d[:, 1] - d[:, 0]) * k).reshape(n, n)
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, n))
    al = np.clip(((v * 1.7 + T.noise(n, 7, seed + 3, 4) * .8 - .72) - np.clip(c, 0, .9) * (1.2 - v)) * 5, 0, 1) * np.clip(v * 14, 0, 1)
    sh = np.clip(.62 + .5 * T.noise(n, 24, seed + 4, 3) + .1 * v, 0, 1)
    return np.dstack([T.done(T.rgb("#a4d8e2") + (T.rgb("#ffffff") - T.rgb("#a4d8e2")) * sh[..., None]), T.done(al * 255)])


def _strip(rows, u):
    """rows of points from the hull outwards; the picture runs from solid to torn"""
    Q = np.array(rows)
    m = sheet(Q).outward((0, -99, 0))
    m.uv = np.stack([np.tile(u, len(Q)), np.repeat(np.linspace(1, 0, len(Q)), len(u))], 1)
    return m


def foam(S, node, wake=True, seed=1, full=True):
    """white water round the hull: a torn collar, a low rolling bow wave on both sides, a wake that opens behind"""
    n = 70 if full else 30
    for sg in (1, -1):
        x = np.linspace(-13.3, 13.0, n)
        z = half(x) * .90
        w = (.75 + .20 * np.sin(x * 1.3 + seed)) * (1 + .5 * np.clip((x - 5) / 7, 0, 1))
        S.add(_strip([np.stack([x - k * .5, np.full(n, .10 - .05 * k), sg * (z - .3 + (w + .3) * k)], 1) for k in (0, .5, 1)], x / 4.0), "gl_wash", node=node, shadow=False)
        if wake:
            t = np.linspace(0, 1, 30)                              # the bow wave: leaves the stem, swells and sinks away
            cx, cz = 13.2 - 9.5 * t, .15 + half(13.2 - 9.5 * t) * .92 + 1.5 * t ** 1.4
            h = .50 * np.sin(np.pi * np.clip(t * 1.02 + .05, 0, 1)) ** .7
            S.add(_strip([np.stack([cx, h * a - .03 * k, sg * (cz + b * (.5 + .7 * t))], 1) for k, (a, b) in enumerate(((.1, -.5), (.75, -.25), (1, 0), (.62, .32), (.06, .75), (0, 1.3)))], t * 2.4 + seed * .3), "gl_wash", node=node, shadow=False)
            a = np.linspace(0, 1, 24)
            xx = -12.4 - 17 * a
            m = _strip([np.stack([xx, a * 0 + .06 + .004 * k, sg * (.25 + 1.6 * a + (.5 + 1.3 * a) * k)], 1) for k in (0, .25, .5, .75, 1)], a * 5)
            m.uv[:, 1] = np.concatenate([(1 - a) ** .7 * (.72 - .42 * abs(k - .4)) for k in (0, .25, .5, .75, 1)])     # solid at the stern, torn and gone at the end
            S.add(m, "gl_wash", node=node, shadow=False)
    if wake:
        a = np.linspace(0, 1, 24)
        S.add(_strip([np.stack([a * 0 - 12.6 - 10 * q, a * 0 + .055, (a - .5) * (1.6 + 1.2 * q)], 1) for q in (0, .5, 1)], a * 1.0), "gl_wash", node=node, shadow=False)


def galley(S, node, team="red", at=(0, 0, 0), rot=(0, 0, 0), full=True, sail=True, gear=True, seed=1, wake=True, crew=0, oars=True, fore=True):
    mats(S)
    S.node(node, at, rot)
    c = TEAM[team]
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), ink=0.0, **k: S.add(m, mat, p, r, node=k.pop("node", node), ink=ink if full else 0, edge=0, keep_ink=full and ink > 0 and not mat.startswith("gl_side"), **k)
    ln = lambda p, w=.016, mat="gl_rope": S.line(p, w, node=node, mat=mat)
    main, band, side = f"gl_main_{team}", f"gl_band_{team}", f"gl_side_{team}"
    rg = np.random.default_rng(seed)
    X, V = hull(54 if full else 22, 12 if full else 7)
    m = sheet(V).outward((0, 1.2, 0))
    ky, ty = V[..., 1].min(1), V[..., 1].max(1)
    m.uv = np.stack([np.repeat(X / 7.0, V.shape[1]), ((V[..., 1] + 1.0) / (ty + 1.0)[:, None]).ravel()], 1)
    A(m, side, ink=.05)
    for i in (0, -1):                                              # close the ends
        q = V[i]
        k = Mesh(np.vstack([q.mean(0), q]), [[0, j + 1, j + 2] for j in range(len(q) - 1)]).outward((0, 1.2, 0))
        A(k, main)
    # decks
    xs = np.linspace(XP, 12.4, 30 if full else 10)
    D = np.array([np.stack([xs, xs * 0 + DECK, half(xs) * z], 1) for z in (-1, 0, 1)])
    d = sheet(D).outward((0, -99, 0))
    d.uv = np.stack([d.v[:, 0], d.v[:, 2]], 1)
    A(d, "gl_deck")
    xs = np.linspace(-13.0, XP, 10)
    D = np.array([np.stack([xs, xs * 0 + POOP, half(xs) * z], 1) for z in (-1, 0, 1)])
    d = sheet(D).outward((0, -99, 0))
    d.uv = np.stack([d.v[:, 0], d.v[:, 2]], 1)
    A(d, "gl_deck")
    w = float(half(XP))
    A(box(.10, POOP - DECK, w * 2, .01), main, (XP, DECK, 0), ink=.012)
    # bulwark: posts, two boards, a cap; and the long box the oars go through
    xr = np.linspace(-12.6, 13.0, 44 if full else 16)
    if full:
        S.node(f"{node}_rail", parent=node)                        # the rail of the near side with its shields: park it for pictures taken on deck
    for sg in (1, -1):
        nr = f"{node}_rail" if sg > 0 and full else node
        e = edge(xr) * [1, 1, sg]
        base = np.where(xr < XP, POOP, DECK)
        base = np.maximum(base, top(xr) - .30)                      # the rail stands on the side of the ship, which climbs at both ends
        h = np.where(xr < XP, POOP + RAIL * .9, DECK + RAIL) + .85 * np.clip((xr - 9) / 4.0, 0, 1) ** 1.5 + .9 * np.clip((-10.5 - xr) / 2.5, 0, 1) ** 1.6
        o = np.stack([xr, base - .1, e[:, 2] + .03 * sg], 1)
        u = np.stack([xr, h, e[:, 2] + .06 * sg], 1)
        inn = np.stack([xr, h, e[:, 2] - .06 * sg], 1)
        ib = np.stack([xr, base - .1, e[:, 2] - .06 * sg], 1)
        A(sheet(np.array([o, u])).outward((0, 1, 0)), band if team == "red" else main, node=nr)
        q = sheet(np.array([ib, inn]))
        q = q if (q.n[:, 2] * sg).mean() < 0 else Mesh(q.v, q.i[:, ::-1])
        q.uv = np.stack([q.v[:, 0], q.v[:, 1]], 1)
        A(q, "gl_beam", node=nr)
        A(tube((u + inn) / 2, .085, 7 if full else 4), "gl_beam", ink=.016, node=nr)
        if full:
            for x in np.arange(-11.5, 11.0, 1.15):
                y0 = POOP if x < XP else DECK
                A(box(.10, float(np.interp(x, xr, h)) - y0, .09, .012), "gl_beam", (x, y0, sg * (float(half(x)) - .10)), ink=.008, node=nr)
            A(tube(edge(np.linspace(-13.2, 12.9, 40), .02, None) * [1, 1, sg] - [0, .06, 0], .07, 6), "gl_gold", ink=.012)
        z0, z1 = 2.35, OARZ
        A(box(OARX[-1] - OARX[0] + 1.9, .50, z1 - z0 + .3, .04), main, (.1, OARY - .24, sg * (z0 + z1 - .3) / 2), ink=.022)
        A(box(OARX[-1] - OARX[0] + 2.1, .09, z1 - z0 + .4, .02), "gl_gold", (.1, OARY + .27, sg * (z0 + z1 - .3) / 2), ink=.010)
        if full:
            for x in OARX:
                A(cyl(.15, .05, .15, 14), "gl_black", (x, OARY, sg * (OARZ - .01)), (90 * sg, 0, 0))
                A(lathe([(.15, 0), (.20, .01), (.20, .07), (.15, .08)], 14), "gl_bronze", (x, OARY, sg * (OARZ - .02)), (90 * sg, 0, 0), ink=.006)
        # shields hung along the rail
        n = 15 if full else 10
        for j, x in enumerate(np.linspace(-7.6, 8.2, n)):
            A(shield(.44, 22 if full else 9), f"gl_sh_{team}{(j * 3 + (sg > 0)) % 4}", (x, DECK + .38, sg * (float(half(x)) + .13)), (0, 0 if sg > 0 else 180, 0), ink=.012, node=nr)
        # the eye at the bow
        for q, (mat, a, b, off) in enumerate((("gl_black", .62, .36, .0), ("gl_white", .56, .30, .03), (main, .25, .25, .06), ("gl_black", .13, .13, .09), ("gl_white", .045, .045, .115))):
            x0 = 10.35 + (.02 if q > 1 else 0) - (.05 if q == 4 else 0)
            t = np.linspace(0, 2 * math.pi, 21)[:-1]
            y = np.sin(t) * b * (1 if q > 1 else (1 - .35 * np.abs(np.cos(t)) ** 3)) + (.05 if q == 4 else 0)
            p = np.stack([np.cos(t) * a, y], 1)
            zz = float(np.interp(1.55, V[np.argmin(abs(X - x0)), :V.shape[1] // 2 + 1, 1][::-1], V[np.argmin(abs(X - x0)), :V.shape[1] // 2 + 1, 2][::-1]))
            yaw = math.degrees(math.atan2(float(half(x0 - .6) - half(x0 + .6)), 1.2))
            A(extrude(p, .05), mat, (x0, 1.62, sg * (zz + .05 + off)), (0, sg * yaw * 1.0, 0) if sg > 0 else (0, -yaw, 0), shadow=False)
        # steering oar
        A(tube([(-11.2, POOP + .95, sg * 1.55), (-12.5, -.9, sg * 2.5)], [.06, .07], 7), "gl_oar", ink=.012)
        A(box(.62, 1.7, .07, .02), "gl_oar", (-12.35, -1.0, sg * 2.42), (0, 0, -20 * 1), ink=.012)
        if full:
            A(tube([(-11.2, POOP + .95, sg * 1.55), (-10.4, POOP + 1.0, sg * 1.2)], .035, 6), "gl_oar", ink=.008)
    # bronze ram: three stacked blades on a tapering socket
    A(tube([(11.4, .05, 0), (13.4, .08, 0), (14.6, .10, 0)], [.62, .42, .30], 10), "gl_bronze", ink=.02)
    for y, ln_ in ((.38, 1.15), (.10, 1.45), (-.18, 1.15)):
        A(extrude([(0, -.52), (ln_ * .8, -.40), (ln_, -.18), (ln_, .18), (ln_ * .8, .40), (0, .52)], .10).move((0, 0, 0), (90, 0, 0)), "gl_bronze", (14.2, y, 0), ink=.014)
    # curling stem and stern
    t = np.linspace(0, 1, 16)
    st = np.stack([13.05 + .9 * np.sin(t * 2.2) - .35 * t, 2.9 + 2.3 * t ** .9, t * 0], 1)
    sp = np.stack([st[-1, 0] - .34 * (1 - np.cos(t * 4.6)) * (1 - .25 * t) + .10 * np.sin(t * 4.6), st[-1, 1] + .42 * np.sin(t * 4.6) * (1 - .35 * t), t * 0], 1)
    A(tube([(12.9, .3, 0), (13.15, 1.6, 0), *st], [.26, .28, *np.linspace(.27, .17, 16)], 9), main, ink=.024)
    A(tube(np.vstack([st[-1:], sp]), [.17, *np.linspace(.17, .09, 16)], 9), "gl_gold", ink=.018)
    A(sphere(.12, 10, 8), "gl_gold", tuple(sp[-1]), ink=.012)
    for j in range(5 if full else 3):
        k = j / (4 if full else 2)
        q = np.stack([-13.1 - (.55 + .35 * k) * np.sin(t * 1.9) + (1.0 + 1.3 * k) * t ** 2.6, 4.2 + (2.3 - .75 * k) * np.sin(t * 1.75), t * 0 + (k - .5) * .55 * t], 1)
        A(tube(q, np.linspace(.17, .06, 16), 7), "gl_gold" if j % 2 == 0 else main, ink=.014)
    if full:
        A(cyl(.34, .10, .34, 20).move((0, -.05, 0), (90, 0, 0)), "gl_gold", (-13.35, 5.0, 0), ink=.014)
    # mast, yard, sail, ropes
    if sail:
        A(tube([(MASTX, DECK, 0), (MASTX, DECK + MASTH, 0)], [.30, .17], 16 if full else 8), "gl_oar", ink=.022)
        ys, yb, hw = (DECK + 9.2, DECK + 4.9, 3.6) if full else (DECK + MASTH * .93, DECK + MASTH * .23, 4.9)
        A(tube([(MASTX + .24, ys + .25, -hw - .5), (MASTX + .24, ys + .05, -hw * .5), (MASTX + .24, ys, 0), (MASTX + .24, ys + .05, hw * .5), (MASTX + .24, ys + .25, hw + .5)], [.05, .10, .13, .10, .05], 8), "gl_beam", ink=.018)
        nu, nv = (19, 15) if full else (9, 7)
        u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))
        bl = 1.25 * np.sin(math.pi * np.clip(v * .9 + .08, 0, 1)) * (1 - np.abs(u) ** 2.6)
        G = np.stack([MASTX + .34 + bl, yb + (ys - yb) * v + (1 - v) * (.55 * (1 - u * u) + (.16 * np.abs(np.sin(u * 7.8)) if full else 0)), u * hw * (.93 + .07 * v)], 2)
        g = sheet(G)
        g.uv = np.stack([1 - (u + 1) / 2, v], 2).reshape(-1, 2)
        A(P.both(g), f"gl_sailf_{team}" if full else f"gl_sail_{team}")
        ln([G[0], G[-1], G[:, 0], G[:, -1]], .035)
        S.node(f"{node}_rig", parent=node)                         # the ropes of the near side: park them when they hang before a face
        for sg in (-1, 1):
            tp = np.array([MASTX, DECK + MASTH * .93, 0])
            ln = lambda p, w=.016, mat="gl_rope", sg=sg: S.line(p, w, node=f"{node}_rig" if sg > 0 and full else node, mat=mat)
            for q in ((-2.2, -1.1, 0, 1.0) if full else (-2, 1)):
                b = np.array([MASTX + q, DECK + RAIL, sg * float(half(MASTX + q))])
                ln([[b, tp]], .024)
            ln([[G[0, 0 if sg < 0 else -1], (MASTX - 5.2, DECK + RAIL, sg * float(half(MASTX - 5.2)))], [(MASTX + .24, ys + .25, sg * (hw + .4)), (MASTX - 7.5, DECK + RAIL, sg * float(half(MASTX - 7.5)))]], .018)
        ln = lambda p, w=.016, mat="gl_rope": S.line(p, w, node=node, mat=mat)
        ln([[(MASTX, DECK + MASTH, 0), (13.3, 4.6, 0)], [(MASTX, DECK + MASTH, 0), (-12.9, POOP + 1.6, 0)]], .024)
        a = np.linspace(0, 1, 14)
        fl = np.array([[(MASTX - .1 + 2.5 * q, DECK + MASTH + .15 + (.34 * (1 - .75 * q)) * z + .10 * math.sin(q * 8), .24 * math.sin(q * 7) * q) for q in a] for z in (-1, 1)])
        A(P.both(sheet(fl)), main if team != "king" else "gl_gold")
        A(tube([(MASTX, DECK + MASTH - .1, 0), (MASTX, DECK + MASTH + .75, 0)], .04, 6), "gl_beam")
        A(sphere(.13, 10, 7), "gl_gold", (MASTX, DECK + MASTH + .8, 0), ink=.01)
        if not full:                                               # a pointed top sail and a small square one leaning over the bow: the fleet becomes a wall of cloth
            u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 5))
            q = sheet(np.stack([MASTX + .30 + .55 * np.sin(math.pi * v) * (1 - u * u), DECK + MASTH * .96 + 3.0 * v, u * 3.9 * (1 - v)], 2))
            A(P.both(q), f"gl_band_{team}")
            A(tube([(MASTX, DECK + MASTH, 0), (MASTX, DECK + MASTH + 3.2, 0)], [.15, .07], 6), "gl_oar")
            if fore: A(tube([(10.2, DECK, 0), (13.0, DECK + 5.4, 0)], [.16, .09], 7), "gl_oar")
            if not fore: v = v * 0 - 9
            q = np.stack([12.95 + .25 + .5 * np.sin(math.pi * np.clip(v, .05, 1)) * (1 - u * u) - .9 * (1 - v), DECK + 2.0 + 3.1 * v, u * 2.1], 2)
            f = sheet(q); f.uv = np.stack([1 - (u + 1) / 2, v], 2).reshape(-1, 2)
            A(P.both(f), f"gl_sail_{team}")
            if fore: A(tube([(13.1, DECK + 5.15, -2.4), (13.1, DECK + 5.15, 2.4)], .07, 6), "gl_beam")
    # oars
    o = oar()
    if full:
        for j, x in enumerate(OARX):
            S.node(f"{node}_o{j}", (x, OARY, OARZ), parent=node)
            S.add(o, "gl_oar", node=f"{node}_o{j}", ink=.012)
            S.node(f"{node}_f{j}", (x, OARY, -OARZ), parent=node)
            S.add(o.move((0, 0, 0), (0, 0, 0), (1, 1, -1)), "gl_oar", node=f"{node}_f{j}", ink=.012)
    else:
        for sg, nm in ((1, "a"), (-1, "b")) if oars else ():                       # one side = one part, it dips and lifts together
            S.node(f"{node}_{nm}", (0, OARY, sg * OARZ), parent=node)
            q = Mesh(o.v * [1, 1, sg], o.i if sg > 0 else o.i[:, ::-1])
            S.add(many(q, [((x, 0, 0), (0, 0, 0), 1) for x in OARX]), "gl_oar", node=f"{node}_{nm}")
    foam(S, node, wake, seed, full)
    n0, S.into = S.into, node
    if team == "king" or not full:                                 # a tent on the stern
        k = "gl_purple" if team == "king" else main
        t = np.linspace(0, math.pi, 13)
        for j, x in enumerate(np.linspace(-12.2, -9.6, 6)):
            pass
        G = np.array([np.stack([np.full(13, x), POOP + 1.35 + 1.0 * np.sin(t), 1.35 * np.cos(t)], 1) for x in (-12.4, -11.5, -10.6, -9.7)])
        S.add(P.both(sheet(G)), k, node=node)
        for x in (-12.4, -9.7):
            S.add(tube(np.stack([np.full(13, x), POOP + 1.35 + 1.0 * np.sin(t), 1.35 * np.cos(t)], 1), .06, 6), "gl_gold", node=node)
            for sg in (-1, 1):
                S.add(tube([(x, POOP, sg * 1.35), (x, POOP + 1.4, sg * 1.35)], .05, 6), "gl_gold", node=node)
    if crew:
        r = np.random.default_rng(seed + 50)
        q = [(r.uniform(-7, 11.0), r.uniform(-.75, .75)) for _ in range(crew)]
        at_ = np.array([(x, DECK, z * float(half(x))) for x, z in q])
        S.scatter(cyl(.24, .72, .20, 9), main, at_ + [0, .55, 0], node=node)
        S.scatter(sphere(.30, 11, 8), "gl_skin", at_ + [0, 1.50, 0], node=node)
        S.scatter(lathe([(.31, 0), (.32, .05), (.24, .20), (.001, .28)], 11), "gl_bronze", at_ + [0, 1.56, 0], node=node)
        S.scatter(tube([(0, 0, 0), (0, 2.5, 0)], .022, 4), "gl_beam", at_[::2] + [.34, 0, .1], node=node)
    if full and gear:
        # hatch with a ladder, spear rack, water jars, coils, baskets, a lantern at the stern
        A(box(1.9, .20, 1.5, .03), "gl_beam", (-2.6, DECK, 0), ink=.014)
        for j in range(5):
            A(box(1.7, .05, .10, .01), "gl_deck", (-2.6, DECK + .20, -.56 + j * .28), ink=.006)
        for x, z, t_ in ((-5.2, 1.75, 0), (-7.4, 1.55, 1)):
            P.coil(S, (x, DECK + .02, z), .30, 4)
        for x in ():                                     # spears lean in a rack on the far side
            A(box(.09, 1.25, .09, .01), "gl_beam", (x, DECK, -2.05), ink=.008)
        for j in range(0):
            x = -7.55 + j * .22
            A(tube([(x, DECK + .02, -1.8), (x, DECK + 2.6, -2.2)], .022, 6), "gl_oar", ink=.005)
            A(lathe([(.001, .30), (.055, .08), (.02, 0)], 8), "gl_bronze", (x, DECK + 2.58, -2.2), (-9, 0, 0), ink=.005)
        for x, z, s in ((6.9, -1.35, 1.0), (7.25, -1.0, .86), (-8.05, 1.7, .9)):
            S.add(amphora(.8 * s), "gl_oar", (x, DECK, z), node=node, ink=.012)
        A(box(.8, .5, .6, .03), "gl_beam", (8.35, DECK, -1.5), (0, 14, 0), ink=.012)
        for j, a in enumerate(np.linspace(0, 6.28, 5)[:-1]):
            pass
        y = POOP
        A(tube([(-12.9, y + .9, 0), (-13.0, y + 2.3, 0)], .04, 6), "gl_bronze", ink=.008)
        A(lathe([(.12, 0), (.20, .08), (.20, .42), (.08, .56), (.001, .62)], 8), "lamp_on", (-13.0, y + 2.3, 0), ink=.012, shadow=False)
    S.into = n0
    return dict(deck=DECK, poop=POOP)


def row(node, t0=0.0, secs=3.2, full=True, amp=17, dip=8, at=-5, sides=("o", "f")):
    """plan keys: the oars pull together. Phase runs from the film's own clock t0, so cuts do not make the stroke jump"""
    if not full:
        return {f"{node}_a": [dict(at=at, swing=[[dip, 0, 0], [0, 0, 0], secs])], f"{node}_b": [dict(at=at, swing=[[-dip, 0, 0], [0, 0, 0], secs])]}
    return {f"{node}_{s}{j}": [dict(at=at, swing=[[dip * (1 if s == "o" else -1), amp * (1 if s == "o" else -1), 0], [.25, 0, 0], secs])] for s in sides for j in range(13)}
