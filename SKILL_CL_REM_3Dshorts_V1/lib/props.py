"""Ready-made objects. Each function adds one thing to a Scene; `at` is where it stands, `yaw` turns it."""
import math
import numpy as np
import tex as T
from kit import box, cyl, lathe, sphere, sheet, ground, extrude, tube, sag, many, Mesh, trs

INKW = .022


def mats(S):
    """the shared material list; call once per set"""
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    S.mat("wood", "#ffffff", g("wood", T.planks, "#c98743"), 1.6, .70, bump=.5)
    S.mat("wood_dark", "#ffffff", g("wood_dark", T.planks, "#7d4d2b", seed=5), 1.8, .6, bump=.4)
    S.mat("wood_grey", "#ffffff", g("wood_grey", T.planks, "#a39077", seed=7, gap="#4a3d33"), 2.0, .85, bump=.4)
    S.mat("wood_red", "#ffffff", g("wood_red", T.planks, "#c9452c", seed=8), 1.8, .7, bump=.4)
    S.mat("wood_teal", "#ffffff", g("wood_teal", T.planks, "#239c96", seed=9, gap="#12383a"), 1.8, .7, bump=.4)
    S.mat("sack", "#ffffff", g("sack", T.sacks), .8, .95, bump=.5)
    S.mat("stone", "#ffffff", g("stone", T.slabs), 6.0, .80, bump=.7)
    S.mat("concrete", "#ffffff", g("concrete", T.slabs, "#cdc6b6", "#77705f", k=3, seed=13, stagger=False), 7.0, .80, bump=.6)
    S.mat("brick", "#ffffff", g("brick", T.bricks), 3.2, .9, bump=.5)
    S.mat("quaywall", "#ffffff", g("quaywall", T.bricks, "#a8957a", "#6f614f", rows=8, seed=14), 5.0, .9, bump=.6)
    S.mat("ribs_blue", "#ffffff", g("ribs_blue", T.ribs), 2.4, .5, .2, bump=.4)
    S.mat("ribs_red", "#ffffff", g("ribs_red", T.ribs, "#c5432d", seed=15), 2.4, .5, .2, bump=.4)
    S.mat("ribs_grey", "#ffffff", g("ribs_grey", T.ribs, "#a9b3b8", seed=16), 2.4, .5, .3, bump=.4)
    S.mat("steel_dark", "#ffffff", g("steel_dark", T.plates), 6.0, .5, .3, bump=.3)
    S.mat("steel_red", "#ffffff", g("steel_red", T.plates, "#a8382b", rust=.35, seed=17), 6.0, .55, .2, bump=.3)
    S.mat("steel_white", "#ffffff", g("steel_white", T.plates, "#e9e4d6", rust=.40, rivet=False, seed=18), 6.0, .5, bump=.2)
    S.mat("steel_green", "#ffffff", g("steel_green", T.plates, "#5b8f77", rust=.45, seed=19), 6.0, .6, .1, bump=.3)
    for n, c, r, m in (("iron", "#2c2a35", .5, .5), ("yellow", "#f2b32a", .45, .1), ("red", "#d23b2b", .45, 0), ("blue", "#2d64a8", .45, 0), ("cream", "#f3ead6", .6, 0), ("rubber", "#26232b", .85, 0),
                       ("brass", "#d9a441", .3, .8), ("rope", "#c9a36a", .95, 0), ("leaf", "#4da83a", .75, 0), ("leaf_dark", "#27752f", .85, 0), ("leaf_light", "#a5d64a", .7, 0), ("green", "#2f9a5a", .5, 0), ("white", "#fffdf8", .6, 0), ("steel_grey", "#9aa8b6", .5, .1), ("clay", "#c4683c", .85, 0), ("flask", "#58c9a6", .12, 0), ("net", "#3f6f5c", .95, 0), ("trunk", "#8a6746", .95, 0), ("orange", "#ea8326", .5, 0), ("silver", "#c4ccd6", .35, .6), ("foam", "#fffaf2", .55, 0)):
        S.mat(n, c, rough=r, metal=m)
    S.mat("bark", "#ffffff", g("bark", T.planks, "#8d6a48", 1024, 9, 45, "#4a3122", False), .9, .95, bump=.8)
    for n, a, b, seed in (("cloth_red", "#e0432f", "#fff4e0", 0), ("cloth_blue", "#2f74c4", "#fff4e0", 0), ("cloth_green", "#2f9a66", "#fff4e0", 0), ("cloth_gold", "#f0b02e", "#fff4e0", 0)):
        S.mat(n, "#ffffff", g(n, T.print_cloth, a, b, k=12), 1.0, .9)
    S.mat("puddle", "#4f7288", rough=.05, metal=.1, alpha=.62)
    S.mat("pane", "#5f9cc6", rough=.12, metal=.2)
    S.mat("lamp_on", "#ffe2a0", kind="flat", emit=2.2)


def crate(S, at, w=1.0, yaw=0, mat="wood", h=None):
    h = h or w
    S.add(box(w * .94, h * .94, w * .94, .02), mat, (at[0], at[1] + h * .03, at[2]), (0, yaw, 0))
    m = []
    t = w * .09
    for x in (-1, 1):
        for z in (-1, 1):
            m.append(box(t, h, t, .01).move((x * (w - t) / 2, 0, z * (w - t) / 2)))
        for y in (0, h - t):
            m.append(box(w, t, t, .01).move((0, y, x * (w - t) / 2)))
            m.append(box(t, t, w, .01).move((x * (w - t) / 2, y, 0)))
        m.append(box(t * .9, math.hypot(w, h) * .80, t * .5, .005).move((-math.sin(math.atan2(w, h)) * math.hypot(w, h) * .40, h / 2 - math.cos(math.atan2(w, h)) * math.hypot(w, h) * .40, x * (w - t * .4) / 2), (0, 0, -math.degrees(math.atan2(w, h)))))
    M = m[0]
    for q in m[1:]:
        M = M + q
    S.add(M, "wood_dark" if mat == "wood" else mat, at, (0, yaw, 0), ink=INKW)


def barrel(S, at, h=1.05, mat="wood_dark", tilt=0, yaw=0):
    r = h * .34
    y = np.linspace(0, 1, 9)
    S.add(lathe([(.001, .02)] + [(r * (.82 + .18 * math.sin(math.pi * k)), h * k) for k in y] + [(r * .74, h), (r * .74, h * .96), (.001, h * .96)], 18), mat, at, (tilt, yaw, 0), ink=INKW)
    for k in (.14, .34, .66, .86):
        q = r * (.82 + .18 * math.sin(math.pi * k)) * 1.03
        S.add(lathe([(q, h * k - .03), (q + .012, h * k), (q, h * k + .03)], 18), "iron", at, (tilt, yaw, 0))


def drum(S, at, mat="blue", h=.95):
    S.add(cyl(.30, h, seg=20), mat, at, ink=INKW)
    for k in (.02, .34, .66, .98):
        S.add(lathe([(.30, h * k - .025), (.325, h * k), (.30, h * k + .025)], 20), mat, at)


def sack(S, at, yaw=0, s=1.0, rot=0, mat="sack"):
    u, v = np.linspace(0, 2 * np.pi, 19), np.linspace(-np.pi / 2, np.pi / 2, 11)
    pw = lambda q, e: np.sign(q) * np.abs(q) ** e
    P = np.stack([pw(np.outer(np.cos(v), np.cos(u)), .55) * .46, np.outer(pw(np.sin(v), .8), np.ones(19)) * .17 + .17, pw(np.outer(np.cos(v), np.sin(u)), .55) * .28], 2)
    S.add(sheet(P, flip=True), mat, at, (rot, yaw, 0), s, ink=INKW)


def sack_pile(S, at, rows=4, cols=4, yaw=0, mat="sack", s=1.0):
    c, n = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    for r in range(rows):
        for k in range(cols - r):
            for d in range(2):
                x = (k - (cols - r - 1) / 2) * .86 * s
                z = (d - .5) * .54 * s
                j = S.rng.normal(0, 1, 3)
                S_at = (at[0] + x * c + z * n, at[1] + r * .31 * s, at[2] - x * n + z * c)
                sack(S, S_at, yaw + j[0] * 5, s * (1 + j[1] * .03), mat=mat)


def bollard(S, at):
    S.add(lathe([(.30, 0), (.30, .08), (.17, .16), (.16, .46), (.27, .54), (.27, .64), (.16, .72), (.001, .72)], 18), "iron", at, ink=INKW)


def coil(S, at, r=.42, turns=4):
    a = np.linspace(0, turns * 2 * np.pi, turns * 22)
    S.add(tube(np.stack([np.cos(a) * r * (1 + .05 * np.sin(a * .7)), .05 + a / (turns * 2 * np.pi) * .28, np.sin(a) * r], 1), .05, 6), "rope", at, ink=.012)


def lamp_post(S, at, h=4.2, yaw=0):
    S.add(lathe([(.16, 0), (.16, .18), (.07, .3), (.055, h), (.001, h)], 12), "iron", at, ink=.016)
    S.add(tube([(0, h - .1, 0), (0, h + .25, .1), (0, h + .3, .5), (0, h + .1, .75)], .035, 6), "iron", at, (0, yaw, 0))
    S.add(lathe([(.001, .19), (.22, 0), (.26, 0), (.04, .22), (.001, .23)], 14), "iron", (at[0] + math.sin(math.radians(yaw)) * .75, at[1] + h - .1, at[2] + math.cos(math.radians(yaw)) * .75), ink=.014)
    S.add(sphere(.12, 10, 6), "lamp_on", (at[0] + math.sin(math.radians(yaw)) * .75, at[1] + h - .13, at[2] + math.cos(math.radians(yaw)) * .75), shadow=False)
    S.lamp((at[0] + math.sin(math.radians(yaw)) * .75, at[1] + h - .5, at[2] + math.cos(math.radians(yaw)) * .75), "#ffc57a", 7.0, 10.0)


def board(S, text, at, w=3.0, yaw=0, name=None, bg="#1f5f4a", fg="#fff6df", sub=None, posts=0.0, ratio=.30, size=.62, node=None):
    """a sign. posts = leg length in metres (0 = hangs on a wall)"""
    key = name or "sign_" + "".join(c for c in text.lower() if c.isalnum())[:24]
    h = w * ratio
    f = T.get(S.texdir, key, T.sign, text, 1024, int(1024 * ratio), bg, fg, sub=sub, size=size)
    S.mat(key, "#ffffff", f, 1.0, .7)
    q = Mesh([[-w / 2, 0, .045], [w / 2, 0, .045], [w / 2, h, .045], [-w / 2, h, .045]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
    a = (at[0], at[1] + posts, at[2])
    S.add(q, key, a, (0, yaw, 0), node=node)
    S.add(box(w + .05, h + .05, .08, .01), "wood_dark", (a[0], a[1] - .025, a[2]), (0, yaw, 0), ink=INKW * 1.2, node=node)
    if posts:
        for s in (-1, 1):
            o = trs(at, (0, yaw, 0)) @ np.array([s * w * .38, 0, -.07, 1])
            S.add(box(.11, posts + h * .9, .11, .01), "wood_dark", o[:3], (0, yaw, 0), ink=INKW * .8, node=node)


def quad(S, mat, at, w, h, yaw=0, pitch=0, node=None, shadow=False):
    """flat picture standing up, centred on its bottom edge, with the whole texture on it"""
    S.add(Mesh([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, h, 0], [-w / 2, h, 0]], [[0, 1, 2], [0, 2, 3]], uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * S.mats[mat]["uv"]), mat, at, (pitch, yaw, 0), node=node, shadow=shadow)


def house(S, at, w=8, h=7, d=7, yaw=0, wall="#e3cfa6", floors=2, cols=3, seed=1, roof="flat", lit=.34, ink=.05, brick=None, glow=True):
    """a building. brick = brick colour for an all-brick front ("#a9533a"); lit = share of windows lit after dark;
    glow = its lit windows also throw a little light on the street at night"""
    key = "facade_%s_%d_%d_%d%s" % (wall[1:], floors, cols, int(lit * 10), "_b" + brick[1:] if brick else "")
    S.mat(key, "#ffffff", T.get(S.texdir, key, T.facade, wall, 2048, floors, cols, seed + 20, lit=lit, brick=brick), 1.0, .9, bump=.4)
    if glow and lit > 0:
        f = trs(at, (0, yaw, 0)) @ np.array([0, h * .3, d / 2 + 1.2, 1])
        S.lamp(f[:3], "#ffb760", 2.0 + 4 * lit, 7.0, ("night", "dusk", "firenight"))
    S.mats[key]["lit"] = key + "_g.png"
    S.mat("wall_" + wall[1:], wall, rough=.95)
    W = []
    for yy, ww, dd in ((0, w, d / 2), (180, w, d / 2), (90, d, w / 2), (-90, d, w / 2)):
        W.append(Mesh([[-ww / 2, 0, dd], [ww / 2, 0, dd], [ww / 2, h, dd], [-ww / 2, h, dd]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [ww / w, 0], [ww / w, 1], [0, 1]]).move((0, 0, 0), (0, yy, 0)))
    M = W[0] + W[1] + W[2] + W[3]
    S.add(M, key, at, (0, yaw, 0), ink=ink)
    if roof == "flat":
        S.add(box(w + .3, .45, d + .3, .06), "wall_" + wall[1:], (at[0], at[1] + h, at[2]), (0, yaw, 0), ink=ink)
        for k in range(int(S.rng.integers(1, 4))):
            o = trs(at, (0, yaw, 0)) @ np.array([S.rng.uniform(-.35, .35) * w, h + .4, S.rng.uniform(-.35, .2) * d, 1])
            if k == 0:
                S.add(cyl(.5, .9, seg=14), "steel_white", o[:3], ink=ink * .6)
            else:
                S.add(box(1.4, 1.0, 1.3, .05), "wall_" + wall[1:], o[:3], (0, yaw, 0), ink=ink * .6)
    elif roof == "dome":
        S.add(box(w + .3, .45, d + .3, .06), "wall_" + wall[1:], (at[0], at[1] + h, at[2]), (0, yaw, 0), ink=ink)
        r = min(w, d) * .36
        S.add(lathe([(r, 0), (r, r * .25)] + [(r * 1.05 * math.cos(a), r * .25 + r * 1.15 * math.sin(a)) for a in np.linspace(.1, 1.5, 9)] + [(.02, r * 1.75)], 22), "dome", (at[0], at[1] + h + .4, at[2]), ink=ink)
    else:
        z = d / 2 + .4
        S.add(extrude([(-z, 0), (z, 0), (0, d * .42)], w + .6), "tiles", (at[0], at[1] + h, at[2]), (0, yaw + 90, 0), ink=ink)


def both(m):
    """a thin sheet that can be seen from either side"""
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def leaves(S, at, R, n, mats=("leaf_dark", "leaf", "leaf_light"), size=.26, seed=1, squash=.8):
    """a cloud of separate leaves round a ball; light ones sit on top, so a crown gets a lit and a shaded side"""
    r = np.random.default_rng(seed)
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    c = d * [R, R * squash, R] * r.uniform(.86, 1.14, (n, 1))
    a = np.cross(d, r.normal(0, 1, (n, 3)))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    L, W = size * r.uniform(.7, 1.3, (n, 1)), size * .46 * r.uniform(.7, 1.2, (n, 1))
    lift = d * L * .30
    V = np.stack([c - a * L, c + b * W + lift, c + a * L, c - b * W + lift], 1)
    lit = d[:, 1] + d[:, 0] * .25 + r.normal(0, .35, n)
    for k, m in enumerate(mats):
        q = np.digitize(lit, [-.15, .55]) == k
        if q.any():
            v = V[q].reshape(-1, 3)
            i = np.arange(q.sum())[:, None] * 4
            nn = np.repeat(d[q] + [0, .35, 0], 4, 0)
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            T_ = np.vstack([i + [0, 1, 2], i + [0, 2, 3], i + [2, 1, 0], i + [3, 2, 0]])
            S.add(Mesh(v, T_, nn), m, at)


def palm(S, at, h=5.0, seed=1):
    """trunk with rings, split fronds, a few coconuts"""
    r = np.random.default_rng(seed)
    b = r.uniform(-.8, .8, 2)
    t = np.linspace(0, 1, 23)
    p = np.stack([b[0] * t * t, h * t, b[1] * t * t], 1)
    S.add(tube(p, np.linspace(.21, .11, 23) * (1 + .16 * (np.arange(23) % 2)), 10), "bark", at, ink=INKW)
    top = np.array([at[0] + p[-1, 0], at[1] + h, at[2] + p[-1, 2]])
    for k in range(5):
        a = k * 1.3
        S.add(sphere(.12, 10, 7), "trunk", top + [math.cos(a) * .17, -.12, math.sin(a) * .17], ink=.015)
    for k in range(13):
        a, dr, L = k * 2 * math.pi / 13 + r.uniform(-.2, .2), r.uniform(.35, 1.15), h * .42 * r.uniform(.85, 1.1)
        t = np.linspace(0, 1, 15)
        cx = np.stack([np.cos(a) * L * t, .75 * t - (dr + .6) * 1.15 * t ** 2, np.sin(a) * L * t], 1)
        sd = np.array([-math.sin(a), 0, math.cos(a)])
        S.add(tube(cx, np.linspace(.035, .008, 15), 5), "leaf_dark", top)
        V, I = [], []
        for j in range(1, 14):
            w = math.sin(math.pi * min(1, t[j] * .86 + .12)) ** .6 * .55 * h / 5.5
            g = cx[min(14, j + 1)] - cx[j - 1]
            g /= np.linalg.norm(g)
            for s in (-1, 1):
                tip = cx[j] + sd * s * w + g * w * .55 - [0, w * .42, 0]
                o = len(V)
                V += [cx[j] - g * .075, cx[j] + g * .075, tip]
                I += [[o, o + 1, o + 2], [o + 2, o + 1, o]]
        m = Mesh(V, I, np.tile([0, .95, .31], (len(V), 1)))
        S.add(m, ("leaf", "leaf_light", "leaf_dark")[k % 3], top)


def tree(S, at, h=5.0, seed=1, n=230):
    """trunk with roots and branches, a crown of balls covered in separate leaves"""
    r = np.random.default_rng(seed)
    S.add(tube([(0, 0, 0), (.04, h * .12, 0), (.06, h * .32, 0), (-.05, h * .6, .05)], [.30, .19, .15, .08], 10), "bark", at, ink=INKW)
    for k in range(4):
        a = k * 1.57 + r.uniform(-.4, .4)
        S.add(tube([(0, .22, 0), (math.cos(a) * .22, .08, math.sin(a) * .22), (math.cos(a) * .46, -.03, math.sin(a) * .46)], [.13, .09, .03], 7), "bark", at, ink=.014)
    for k in range(7):
        q = r.normal(0, 1, 3) * [.15, .085, .15] * h
        q = np.clip(q, -.24 * h, .24 * h)
        s = r.uniform(.75, 1.2) * h * .18
        c = np.array([at[0] + q[0], at[1] + h * .74 + q[1], at[2] + q[2]])
        if k < 4:
            S.add(tube([(0, h * .36, 0), tuple(q * .45 + [0, h * .56, 0]), tuple(q * .9 + [0, h * .72, 0])], [.09, .06, .03], 6), "bark", at, ink=.012)
        m = sphere(s * .90, 12, 8)
        m.v *= 1 + .12 * np.sin(m.v[:, :1] * 7 + k) * np.cos(m.v[:, 1:2] * 6)
        S.add(Mesh(m.v, m.i), "leaf_dark", c, ink=INKW * 1.2)
        if n:
            leaves(S, c, s, n, size=h * .032, seed=seed * 13 + k)


def bush(S, at, r=.6, seed=1, flowers=None):
    g = np.random.default_rng(seed)
    for k in range(3):
        c = np.array(at) + [g.uniform(-.6, .6) * r, r * .45, g.uniform(-.3, .3) * r]
        S.add(sphere(r * .62, 12, 8), "leaf_dark", c, ink=.018)
        leaves(S, c, r * .70, 170, size=r * .15, seed=seed * 7 + k)
        if flowers:
            for _ in range(9):
                d = g.normal(0, 1, 3)
                d[1] = abs(d[1])
                S.add(sphere(r * .07, 7, 5), flowers, c + d / np.linalg.norm(d) * r * .78)


def tufts(S, spots, h=.28, mats=("leaf_light", "leaf"), seed=3, blades=11):
    """clumps of grass; spots = list of (x, y, z)"""
    r = np.random.default_rng(seed)
    for k, m in enumerate(mats):
        V, I = [], []
        for p in spots[k::len(mats)]:
            for _ in range(blades):
                a, L, w = r.uniform(0, 6.28), h * r.uniform(.5, 1.25), h * r.uniform(.05, .09)
                b = np.array(p) + [r.normal(0, h * .32), 0, r.normal(0, h * .32)]
                o, d = len(V), np.array([math.cos(a), 0, math.sin(a)])
                e = np.array([-d[2], 0, d[0]]) * w
                mid, tip = b + d * L * .14 + [0, L * .6, 0], b + d * L * .46 + [0, L, 0]
                V += [b - e, b + e, mid + e * .8, mid - e * .8, tip]
                T_ = [[o, o + 1, o + 2], [o, o + 2, o + 3], [o + 3, o + 2, o + 4]]
                I += T_ + [t[::-1] for t in T_]
        if V:
            S.add(Mesh(V, I, np.tile([.2, .95, .2], (len(V), 1))), m)


def container(S, at, yaw=0, mat="ribs_blue", L=6.0, text=None):
    """shipping container with frame, doors and lock rods"""
    R = trs(at, (0, yaw, 0))
    P = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    S.add(box(L, 2.5, 2.4, .03), mat, P(0, .05, 0), (0, yaw, 0), ink=.035)
    q = []
    for y in (0, 2.46):
        for z in (-1.2, 1.2):
            q.append(box(L + .10, .13, .13, .01).move((0, y, z)))
        for x in (-L / 2, L / 2):
            q.append(box(.13, .13, 2.5, .01).move((x, y, 0)))
    for x in (-L / 2, L / 2):
        for z in (-1.2, 1.2):
            q.append(box(.15, 2.6, .15, .01).move((x, 0, z)))
    for z in (-.75, -.25, .25, .75):
        q.append(cyl(.025, 2.3, seg=6).move((L / 2 + .07, .14, z)))
    for m in q:
        S.add(m, "steel_dark", at, (0, yaw, 0), ink=.012)
    if text:
        board(S, text, P(0, 1.35, 1.24), 2.3, yaw, ratio=.28, bg="#f3ead6", fg="#2c2430", size=.8)


def bunting(S, a, b, n=14, drop=.7, seed=1, size=.34):
    """a string of small flags"""
    r = np.random.default_rng(seed)
    p = sag(a, b, drop, n * 2 + 1)
    S.add(tube(p, .012, 5), "rope")
    d = np.array(b, float) - a
    d[1] = 0
    d /= np.linalg.norm(d)
    for k in range(n):
        c, w = p[k * 2 + 1], size * .46
        o = np.cross(d, [0, 1, 0]) * r.uniform(-.14, .14)
        S.add(both(Mesh([c - d * w, c + d * w, c + o - [0, size, 0]], [[0, 1, 2]])), ("red", "yellow", "blue", "cream", "green")[k % 5])


def awning(S, at, w=3.0, d=1.2, yaw=0, mat="cloth_red"):
    """striped shop awning with a scalloped edge; at = middle of the wall side"""
    u = np.linspace(0, 1, 25)
    rows = [np.stack([(u - .5) * w, np.full(25, -.0), np.zeros(25)], 1), np.stack([(u - .5) * w, np.full(25, -.42 * d), np.full(25, d)], 1), np.stack([(u - .5) * w, -.42 * d - .13 - .07 * np.abs(np.sin(u * 8 * np.pi)), np.full(25, d + .01)], 1)]
    m = sheet(np.array(rows))
    m.uv = np.stack([np.tile(u, 3), np.repeat([0, .8, 1.0], 25)], 1)
    S.add(both(m), mat, at, (0, yaw, 0))
    R = trs(at, (0, yaw, 0))
    for s in (-1, 1):
        S.add(tube([(R @ [s * w * .48, -.75 * d, 0, 1])[:3], (R @ [s * w * .48, -.42 * d, d, 1])[:3]], .022, 5), "iron", ink=.008)


def stall(S, at, yaw=0, mat="cloth_red", goods=("orange", "red", "leaf_light"), seed=1):
    """market stall with crates of fruit"""
    r = np.random.default_rng(seed)
    R = trs(at, (0, yaw, 0))
    P = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    for x in (-1.25, 1.25):
        for z, h in ((-.55, 2.5), (.55, 2.1)):
            S.add(box(.09, h, .09, .01), "wood_dark", P(x, 0, z), (0, yaw, 0), ink=.014)
    S.add(box(2.7, .85, 1.0, .02), "wood", P(0, 0, .05), (0, yaw, 0), ink=INKW)
    awning(S, P(0, 2.55, -.62), 3.0, 1.5, yaw, mat)
    for k, g in enumerate(goods):
        x = (k - (len(goods) - 1) / 2) * .86
        S.add(box(.78, .22, .62, .01), "wood_grey", P(x, .86, .1), (0, yaw, 0), ink=.012)
        for _ in range(26):
            S.add(sphere(.075, 8, 6), g, P(x + r.uniform(-.32, .32), 1.09 + abs(r.normal(0, .035)), .1 + r.uniform(-.24, .24)), ink=.008)


def pallet(S, at, yaw=0):
    R = trs(at, (0, yaw, 0))
    for k in range(6):
        S.add(box(1.2, .03, .13, .005), "wood_grey", (R @ [0, .11, -.5 + k * .2, 1])[:3], (0, yaw, 0), ink=.010)
    for x in (-.52, 0, .52):
        S.add(box(.10, .11, 1.1, .005), "wood_grey", (R @ [x, 0, 0, 1])[:3], (0, yaw, 0), ink=.010)


def lifebuoy(S, at, yaw=0, r=.34):
    a = np.linspace(0, 2 * np.pi, 33)
    for k in range(8):
        q = a[k * 4:k * 4 + 5]
        S.add(tube(np.stack([np.cos(q) * r, np.sin(q) * r, q * 0], 1), .085, 10), "red" if k % 2 else "cream", at, (0, yaw, 0), ink=.014)


def net(S, at, r=.9, seed=1):
    """heap of fishing net with floats"""
    g = np.random.default_rng(seed)
    f = lambda a, t: np.array([math.cos(a) * r * t, .42 * r * (1 - t ** 2) * (1 + .25 * math.sin(a * 3 + seed)), math.sin(a) * r * t * .8])
    S.add(sheet(np.array([[f(a, t) * .96 for a in np.linspace(0, 6.283, 25)] for t in np.linspace(.02, 1, 7)])), "net", at, ink=.02)
    for k in range(30):
        a = k * 6.283 / 30
        S.add(tube([f(a + .5 * t + .05 * math.sin(t * 9 + k), t) for t in np.linspace(.05, 1.03, 9)], .012, 4), "rope", at)
        S.add(tube([f(a - .5 * t, t) for t in np.linspace(.05, 1.03, 9)], .012, 4), "rope", at)
    for _ in range(9):
        S.add(sphere(.085, 9, 6), ("orange", "red", "cream")[int(g.integers(3))], np.array(at) + f(g.uniform(0, 6.28), g.uniform(.4, 1.05)) + [0, .05, 0], ink=.012)


def gull(S, at, yaw=0, s=1.0, fly=False):
    """sea bird, standing or gliding"""
    b = sphere(.13, 12, 8).move(scale=(1.7, .9, .9))
    S.add(b, "white", (at[0], at[1] + (.24 if not fly else 0) * s, at[2]), (0, yaw, 0), s, ink=.012)
    R = trs((at[0], at[1] + (.24 if not fly else 0) * s, at[2]), (0, yaw, 0), s)
    P = lambda *q: (R @ [*q, 1])[:3]
    S.add(sphere(.085, 10, 7), "white", P(.21, .13, 0), scale=s, ink=.010)
    S.add(lathe([(.028, 0), (.001, .12)], 7), "yellow", P(.28, .12, 0), (0, yaw, -95), s, ink=.006)
    for z in (-1, 1):
        S.add(sphere(.014, 6, 4), "ink", P(.27, .155, .055 * z), scale=s)
        if fly:
            w = np.array([[(.10 - .05 * t, .05 + .22 * math.sin(t * 2.4), z * (.08 + .75 * t)), (-.14 - .16 * t * t, .05 + .22 * math.sin(t * 2.4), z * (.08 + .75 * t))] for t in np.linspace(0, 1, 7)])
            S.add(both(sheet(w)), "steel_grey", (at[0], at[1], at[2]), (0, yaw, 0), s)
        else:
            S.add(sphere(.10, 10, 6).move(scale=(1.9, .75, .35)), "steel_grey", P(-.05, .02, z * .10), (0, yaw, 0), s)
            S.add(tube([(.02, -.10, z * .05), (.02, -.24, z * .05), (.07, -.24, z * .05)], .011, 5), "orange", (R[:3, 3]), (0, yaw, 0), s)


def puddle(S, at, r=.7, seed=1):
    a = np.linspace(0, 2 * np.pi, 37)
    g = np.random.default_rng(seed).uniform(0, 6, 3)
    q = r * (1 + .20 * np.sin(a * 2 + g[0]) + .10 * np.sin(a * 5 + g[1]))
    V = np.vstack([[[0, 0, 0]], np.stack([np.cos(a) * q * 1.4, a * 0, np.sin(a) * q * .7], 1)])
    S.add(Mesh(V, [[0, k + 1, k] for k in range(1, 37)]), "puddle", (at[0], at[1] + .012, at[2]), shadow=False)


def cone(S, at, h=.6):
    S.add(box(h * .62, .05, h * .62, .01), "rubber", at, ink=.012)
    S.add(lathe([(h * .24, .05), (h * .05, h), (.001, h)], 16), "orange", at, ink=.016)
    for a, b in ((.34, .50), (.66, .78)):
        f = lambda t: h * (.24 - .19 * (t * h - .05) / (h - .05)) + .006
        S.add(lathe([(f(a), h * a), (f(b), h * b)], 16), "cream", at)


def bench(S, at, yaw=0, w=1.7):
    R = trs(at, (0, yaw, 0))
    P = lambda *q: (R @ [*q, 1])[:3]
    for k in range(4):
        S.add(box(w, .045, .10, .008), "wood", P(0, .44, -.18 + k * .125), (0, yaw, 0), ink=.012)
    for k in range(3):
        S.add(box(w, .10, .045, .008), "wood", P(0, .58 + k * .14, -.27 - k * .035), (0, yaw, 0), ink=.012)
    for x in (-.4, .4):
        S.add(tube([P(x * w, 0, .22), P(x * w, .42, .20), P(x * w, .43, -.24), P(x * w, .98, -.38)], .032, 6), "iron", ink=.010)
        S.add(tube([P(x * w, 0, -.30), P(x * w, .43, -.22)], .032, 6), "iron", ink=.010)


def pot(S, at, r=.26, seed=1, flowers="red", mat="clay"):
    S.add(lathe([(r * .62, 0), (r * .92, r * 1.3), (r * 1.08, r * 1.3), (r * 1.08, r * 1.6), (r * .9, r * 1.6), (.001, r * 1.45)], 18), mat, at, ink=.014)
    bush(S, (at[0], at[1] + r * 1.5, at[2]), r * 1.25, seed, flowers)


def postbox(S, at, yaw=0):
    S.add(lathe([(.30, 0), (.30, .10), (.25, .12), (.25, 1.20), (.31, 1.24), (.31, 1.32), (.20, 1.44), (.001, 1.48)], 22), "red", at, ink=.02)
    R = trs(at, (0, yaw, 0))
    S.add(box(.28, .05, .05, .01), "ink", (R @ [0, 1.02, .235, 1])[:3], (0, yaw, 0))
    S.add(box(.22, .16, .04, .01), "cream", (R @ [0, .74, .235, 1])[:3], (0, yaw, 0), ink=.008)


def hydrant(S, at):
    S.add(lathe([(.19, 0), (.19, .06), (.12, .08), (.12, .50), (.17, .52), (.17, .57), (.12, .60), (.09, .70), (.04, .73), (.04, .79), (.001, .80)], 18), "red", at, ink=.016)
    for s in (-1, 1):
        S.add(cyl(.065, .12, seg=12), "yellow", (at[0] + s * .11, at[1] + .38, at[2]), (0, 0, -90 * s), ink=.010)
    S.add(cyl(.08, .12, seg=12), "yellow", (at[0], at[1] + .36, at[2] + .10), (90, 0, 0), ink=.010)


def handcart(S, at, yaw=0):
    R = trs(at, (0, yaw, 0))
    P = lambda *q: (R @ [*q, 1])[:3]
    S.add(box(1.5, .10, .9, .01), "wood", P(0, .48, 0), (0, yaw, 0), ink=INKW)
    for z in (-.42, .42):
        S.add(box(1.5, .26, .06, .01), "wood_teal", P(0, .58, z), (0, yaw, 0), ink=.014)
        S.add(tube([P(.7, .52, z * .8), P(1.5, .80, z * .8)], .030, 6), "wood_dark", ink=.010)
        wheel(S, P(-.25, .36, z * 1.28), .36, .07, yaw)
    S.add(tube([P(.55, .5, 0), P(.58, 0, 0)], .035, 6), "wood_dark", ink=.010)


def fish(S, at, yaw=0, s=.4, mat="orange", pitch=0, node=None):
    """small swimming fish with fins and an eye"""
    t = np.linspace(0, 1, 13)
    w = np.sin(np.pi * t ** .75) ** .8
    V = np.array([[(x * 1.0 - .5, math.sin(a) * .30 * k, math.cos(a) * .13 * k) for a in np.linspace(0, 2 * np.pi, 13)] for x, k in zip(t[::-1], w[::-1] + 1e-3)])
    S.add(sheet(V), mat, at, (0, yaw, pitch), s, ink=.016, node=node)
    q = both(Mesh([[-.46, 0, 0], [-.80, .26, 0], [-.70, 0, 0], [-.80, -.26, 0]], [[0, 1, 2], [0, 2, 3]])) + both(Mesh([[.10, .26, 0], [-.28, .22, 0], [-.22, .46, 0]], [[0, 1, 2]]))
    S.add(q, "yellow", at, (0, yaw, pitch), s, node=node)
    R = trs(at, (0, yaw, pitch), s)
    for z in (-1, 1):
        S.add(sphere(.062, 9, 6), "white", (R @ [.29, .07, z * .085, 1])[:3], scale=s, node=node)
        S.add(sphere(.034, 7, 5), "ink", (R @ [.315, .07, z * .125, 1])[:3], scale=s, node=node)


def star(S, at, r=.22, yaw=0, mat="orange"):
    """starfish lying on the ground"""
    a = np.linspace(0, 2 * np.pi, 21)[:-1]
    q = np.where(np.arange(20) % 4 == 0, 1, np.where(np.arange(20) % 4 == 2, .42, .58)) * r
    V = np.vstack([[[0, .30 * r, 0]], np.stack([np.cos(a) * q, a * 0, np.sin(a) * q], 1)])
    S.add(Mesh(V, [[0, 1 + (k + 1) % 20, 1 + k] for k in range(20)]), mat, at, (0, yaw, 0), ink=.014)


def kelp(S, at, h=2.5, seed=1, mat="weed"):
    """tall weed: a wavy stem with paired blades"""
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6)
    n = int(h * 6)
    t = np.linspace(0, 1, n)
    c = np.stack([.24 * np.sin(t * 4 + ph), t * h, .14 * np.cos(t * 3 + ph)], 1)
    S.add(tube(c, np.linspace(.035, .012, n), 5), "weed_dark", at)
    V, I, N = [], [], []
    for k in range(1, n - 1):
        for s in (-1, 1):
            a, L = ph + k * 1.1, .34 * (1.1 - t[k] * .6) * r.uniform(.7, 1.2)
            d = np.array([math.cos(a) * s, .75, math.sin(a) * s])
            d /= np.linalg.norm(d)
            e = np.cross(d, [0, 1, 0]) * .07
            o, m = len(V), c[k] + d * L * .5
            V += [c[k], m + e, c[k] + d * L, m - e]
            T_ = [[o, o + 1, o + 2], [o, o + 2, o + 3]]
            I += T_ + [q[::-1] for q in T_]
            f = np.cross(e, d) * (1 if np.cross(e, d)[1] >= 0 else -1)
            f = f / np.linalg.norm(f) + [0, .35, .45]
            N += [f / np.linalg.norm(f)] * 4
    S.add(Mesh(V, I, N), mat, at)


def fan(S, at, r=.6, yaw=0, mat="coral"):
    """branching sea fan"""
    def grow(p, a, L, w, k):
        q = p + np.array([math.sin(a) * L, math.cos(a) * L, 0])
        S.add(tube([p, (p + q) / 2 + [0, .02, .02], q], [w, w * .85, w * .7], 6), mat, at, (0, yaw, 0), ink=.010)
        if k:
            for s in (-.5, .05, .55):
                grow(q, a + s, L * .72, w * .62, k - 1)
    grow(np.zeros(3), 0, r * .42, r * .085, 3)


def clutter(S, at, w=1.2, d=.5, seed=1, kinds=("book", "jar", "gear", "mug", "paper", "flask")):
    """small things on a table top"""
    r = np.random.default_rng(seed)
    n = len(kinds)
    for k, q in enumerate(kinds):
        x, z, y = (k + .5) / n * w - w / 2 + r.uniform(-.03, .03), r.uniform(-.4, .4) * d, at[1]
        p = (at[0] + x, y, at[2] + z)
        if q == "book":
            for j in range(3):
                S.add(box(.24, .05, .17, .008), ("red", "blue", "leaf_dark")[j], (p[0], y + j * .05, p[2]), (0, r.uniform(-25, 25), 0), ink=.007)
        elif q == "jar":
            S.add(lathe([(.06, 0), (.065, .03), (.065, .15), (.045, .18)], 14), "pane", p, ink=.007)
            S.add(cyl(.05, .035, seg=12), "brass", (p[0], y + .18, p[2]), ink=.006)
        elif q == "gear":
            a = np.linspace(0, 2 * np.pi, 49)[:-1]
            g = np.where((np.arange(48) // 2) % 2, .10, .125)
            S.add(extrude(np.stack([np.cos(a) * g, np.sin(a) * g], 1), .03), "brass", (p[0], y + .02, p[2]), (90, 0, 0), ink=.006)
        elif q == "mug":
            S.add(lathe([(.045, 0), (.05, .10), (.043, .10), (.043, .085), (.001, .085)], 14), "red", p, ink=.007)
            a = np.linspace(-1.4, 1.4, 8)
            S.add(tube(np.stack([.05 + np.cos(a) * .03, .05 + np.sin(a) * .03, a * 0], 1), .009, 5), "red", p, ink=.005)
        elif q == "paper":
            for j in range(3):
                S.add(box(.21, .004, .29, .001), ("cream", "white")[j % 2], (p[0] + r.uniform(-.05, .05), y + j * .005, p[2]), (0, r.uniform(-40, 40), 0), ink=.004)
        elif q == "flask":
            S.add(lathe([(.075, 0), (.08, .02), (.025, .13), (.025, .20), (.032, .205)], 14), "flask", p, ink=.007)


def bulbs(S, a, b, n=9, drop=.35):
    """string of warm light bulbs"""
    p = sag(a, b, drop, n * 2 + 1)
    S.add(tube(p, .010, 5), "ink")
    for k in range(n):
        c = p[k * 2 + 1]
        S.add(cyl(.016, .04, seg=7), "iron", c - [0, .05, 0])
        S.add(sphere(.042, 10, 7), "lamp_on", c - [0, .085, 0], shadow=False)


def wheel(S, at, r=.42, w=.28, yaw=0, node=None):
    S.add(lathe([(.001, -w / 2), (r * .8, -w / 2), (r, -w * .32), (r, w * .32), (r * .8, w / 2), (.001, w / 2)], 22), "rubber", at, (90, yaw, 0), ink=INKW, node=node)
    S.add(lathe([(.001, -w * .56), (r * .48, -w * .54), (r * .5, 0), (r * .48, w * .54), (.001, w * .56)], 16), "silver", at, (90, yaw, 0), node=node)


def crane(S, at, h=13, reach=12, yaw=0, node="crane"):
    """dockside jib crane; the top turns with its node, the hook block is node + '_hook'"""
    S.node(node, (at[0], at[1] + h * .55, at[2]), (0, yaw, 0))
    L = 1.3
    lines = []
    for x in (-L, L):
        for z in (-L, L):
            lines.append([(x, 0, z), (x * .6, h * .55, z * .6)])
    for k in range(4):
        y0, y1 = k / 4, (k + 1) / 4
        for s in (-1, 1):
            f0, f1 = 1 - .4 * y0, 1 - .4 * y1
            lines += [[(-L * f0, y0 * h * .55, s * L * f0), (L * f1, y1 * h * .55, s * L * f1)], [(s * L * f0, y0 * h * .55, -L * f0), (s * L * f1, y1 * h * .55, L * f1)]]
    for q in lines:
        S.add(tube(q, .085, 6), "yellow", at, ink=.02)
    S.add(box(2.2, .3, 2.2, .04), "iron", (0, 0, 0), ink=.03, node=node)
    S.add(box(1.9, 1.8, 2.2, .08), "yellow", (0, .3, -.3), ink=.035, node=node)
    S.add(box(1.5, .75, .06, .02), "pane", (0, 1.1, .84), node=node, ink=.02)
    S.add(box(1.7, 1.1, 1.5, .08), "iron", (0, .3, -2.0), ink=.03, node=node)
    e = np.array([0, h * .62, reach])
    for x in (-.45, .45):
        for dy in (0, .55):
            S.add(tube([(x, .9 + dy, .8), (x * .3, e[1] + dy * .4, e[2])], .06, 6), "yellow", node=node, ink=.018)
        for k in range(9):
            a, b = k / 9, (k + 1) / 9
            p = lambda t, dy: np.array([x + (x * .3 - x) * t, .9 + dy + (e[1] - .9 - dy * .6) * t, .8 + (e[2] - .8) * t])
            S.add(tube([p(a, 0), p(b, .55)], .035, 5), "yellow", node=node)
    S.add(tube([(0, 2.1, -1.2), (0, 4.6, -1.2), (0, e[1] + .2, e[2])], .03, 5), "iron", node=node)
    S.add(tube([(0, 2.1, -1.2), (0, 4.6, -1.2)], .09, 6), "yellow", node=node, ink=.02)
    S.node(node + "_hook", (0, e[1] * .45, e[2]), parent=node)
    S.add(tube([(0, 0, 0), (0, e[1] * .55, 0)], .025, 5), "iron", node=node + "_hook")
    S.add(box(.35, .5, .3, .04), "red", (0, -.4, 0), node=node + "_hook", ink=.02)
    a = np.linspace(math.pi * .5, -math.pi * .8, 12)
    S.add(tube(np.stack([np.cos(a) * .22, np.sin(a) * .22 - .65, a * 0], 1), .05, 6), "iron", node=node + "_hook", ink=.014)


def hull_sections(L, B, H, n=26, m=11, sheer=1.0):
    """ship hull points: rows bow to stern, cols port rail - keel - starboard rail"""
    V = []
    for t in np.linspace(0, 1, n):
        w = B / 2 * np.clip(1 - np.clip((t - .72) / .28, 0, 1) ** 2.2, .02, 1) * np.clip(.62 + .38 * np.clip(t / .16, 0, 1) ** .7, 0, 1)
        top = H + sheer * ((t - .45) * 2) ** 2 * (1.0 if t > .45 else .45)
        u = np.linspace(-1, 1, 2 * m - 1)
        fine = np.clip((t - .55) / .45, 0, 1)
        p = 2.0 + 2.6 * (1 - fine)
        rake = 2.6 * fine ** 3
        x = np.sign(u) * w * np.minimum(1, np.abs(np.sin(np.abs(u) * np.pi / 2)) ** (2 / p) if t < 1 else np.abs(u))
        y = top * np.where(np.abs(u) > .0, (1 - np.cos(np.abs(u) * np.pi / 2)) ** (.62 + .5 * (1 - fine)), 0)
        V.append(np.stack([(t - .5) * L + rake * y / H, y, x], 1))
    return np.array(V)


def ship(S, at, L=44.0, B=9.0, H=7.0, rot=(0, 0, 0), node="ship", name=None, hull="steel_dark", sign_bg="#3d4f6b"):
    """cargo steamer, bow towards +x, keel at y=0 of its node"""
    S.node(node, at, rot)
    V = hull_sections(L, B, H)
    M = sheet(V).outward((0, H * .6, 0))
    M.uv = np.stack([(M.v[:, 0] + L / 2) / 22.0, np.clip(M.v[:, 1] / (H + 1.0), 0, 1)], 1)
    S.mat("hullpaint", "#ffffff", T.get(S.texdir, "hullpaint", T.hull, "#3d68ae", wl=.46 * H / (H + 1.0)), 1.0, .5, .2, bump=.3)
    S.add(M, "hullpaint", node=node)
    S.parts.setdefault((node, "ink", False), []).append(M.shell(.10))
    stern = V[0]
    S.add(Mesh(np.vstack([[stern.mean(0)], stern]), [[0, j + 1, j + 2] for j in range(len(stern) - 1)] + [[0, len(stern), 1]]).outward((0, H * .6, 0)), hull, node=node, ink=.08)
    rail = np.concatenate([V[:, :1], V[:, -1:]], 1)
    dk = rail.copy()
    dk[..., 1] -= .75
    dk[..., 2] *= .985
    d = sheet(dk).outward((0, -99, 0))
    d.uv = np.stack([d.v[:, 2], d.v[:, 0]], 1)
    S.add(d, "wood", node=node)
    for s in (0, 1):                                              # inside of the ship's side
        S.add(sheet(np.stack([rail[:, s] * [1, 1, .985], dk[:, s]], 1)).outward((0, H, -99 if s == 0 else 99)), "cream", node=node)
    for s in (0, 1):
        S.add(tube(rail[:, s], .12, 6), "steel_white", node=node, ink=.03)
        for q in rail[1:-1:2, s]:
            S.add(cyl(.035, 1.0, seg=5), "steel_white", q, node=node)
        for yy in (.5, 1.0):
            S.add(tube(rail[1:-1, s] + [0, yy, 0], .03, 5), "steel_white", node=node)
    D = H - .75
    for x, w in ((6.5, 7.5), (-3.2, 6.5)):                        # cargo hatches
        S.add(box(w, .75, B * .52, .06), "steel_green", (x, D, 0), node=node, ink=.05)
        S.add(box(w * .96, .12, B * .50, .03), "wood_dark", (x, D + .75, 0), node=node, ink=.03)
    for x in (1.9, 12.2):                                         # masts and booms
        S.add(tube([(x, D, 0), (x, D + 9.5, 0)], [.22, .11], 8), "orange", node=node, ink=.04)
        for s in (-1, 1):
            S.add(tube([(x, D + 1.3, 0), (x + s * 4.6, D + 6.0, 1.2)], .08, 6), "orange", node=node, ink=.03)
            S.add(tube([(x, D + 9.2, 0), (x + s * 4.6, D + 6.0, 1.2)], .025, 4), "iron", node=node)
            S.add(tube([(x, D + 9.2, 0), (x + s * .4, D, B * .42 * s)], .022, 4), "iron", node=node)
    bx = -L * .33
    S.add(box(8.6, 2.6, B * .84, .10), "steel_white", (bx, D, 0), node=node, ink=.06)
    S.add(box(6.4, 2.3, B * .70, .10), "steel_white", (bx + .4, D + 2.6, 0), node=node, ink=.06)
    S.add(box(3.6, 2.2, B * .78, .10), "steel_white", (bx + 1.6, D + 4.9, 0), node=node, ink=.06)
    S.add(box(4.2, .16, B * .86, .04), "steel_red", (bx + 1.6, D + 7.1, 0), node=node, ink=.04)
    for y, x1, w, n, z in ((D + 1.4, bx, 7.6, 6, B * .42), (D + 3.8, bx + .4, 5.4, 4, B * .35)):
        for s in (-1, 1):
            for k in np.linspace(-.5, .5, n):
                S.add(cyl(.34, .06, seg=14), "brass", (x1 + k * w, y, s * z), (90 * s, 0, 0), node=node, ink=.02)
                S.add(cyl(.25, .09, seg=14), "pane", (x1 + k * w, y, s * z), (90 * s, 0, 0), node=node)
    for s in (-1, 1):
        S.add(box(3.0, .8, .05, .02), "pane", (bx + 1.6, D + 5.9, s * B * .39), node=node, ink=.03)
    S.add(box(.05, .85, B * .70, .02), "pane", (bx + 3.42, D + 5.85, 0), node=node, ink=.03)
    S.add(lathe([(1.15, 0), (1.05, 4.2), (.9, 4.2), (.9, 3.9), (.001, 3.9)], 20), "orange", (bx - 2.0, D + 4.9, 0), (0, 0, 6), node=node, ink=.06)
    S.add(lathe([(1.12, 2.5), (1.12, 3.5)], 20), "cream", (bx - 2.0, D + 4.9, 0), (0, 0, 6), node=node)
    for s in (-1, 1):                                             # lifeboats
        S.add(sphere(1, 14, 8).move(scale=(1.9, .55, .62)), "orange", (bx - 1.8, D + 3.9, s * B * .46), node=node, ink=.04)
    S.add(tube([(L * .47, H + .9, 0), (L * .47, H + 3.2, 0)], .05, 5), "steel_white", node=node)
    if name:
        for s in (-1, 1):
            key = "shipname"
            S.mat(key, "#ffffff", T.get(S.texdir, "shipname_" + "".join(c for c in name.lower() if c.isalnum()), T.sign, name, 1024, 200, sign_bg, "#f4ecd8", None, .8), 1.0, .6)
            quad(S, key, (L * .235, H * .70, s * B * .512), 6.4, 1.25, 0 if s > 0 else 180, node=node)


def boat(S, at, L=4.2, yaw=0, mat="wood_red", node=None, sail=False, oars=False, trim="cream"):
    """open wooden boat, bow towards +x: planked sides, flat stern, floor, ribs, seats. Its floor lies L * .075 above `at`, so sink it less than that.
    oars=True adds two moving parts, <node>_oarL (z < 0) and <node>_oarR (z > 0), that rest along the sides. Their handles end at (0, 0, .62) / (0, 0, -.62)
    inside the boat; turn them on y to swing and on x to dip."""
    B, H = L * .37, L * .165
    R, base = trs(at, (0, yaw, 0)), (0, yaw, 0)
    put = lambda m, mt, ink=.02, **k: S.add(m, mt, at, base, node=node, ink=ink, **k)
    T_ = np.linspace(0, 1, 23)
    half = lambda t: B / 2 * (.74 + .26 * np.sin(np.clip(t / .42, 0, 1) * np.pi / 2)) * np.clip(1 - np.clip((t - .42) / .58, 0, 1) ** 2.3, 0, 1)
    top = lambda t: H * (1 + .10 * (1 - np.clip(t / .4, 0, 1)) ** 2 + .42 * np.clip((t - .4) / .6, 0, 1) ** 2)
    keel = lambda t: H * .34 * np.clip((t - .78) / .22, 0, 1) ** 2
    side = np.array([(0, 0), (.50, .02), (.72, .16), (.80, .20), (.86, .46), (.91, .50), (.95, .78), (.985, .80), (1.0, 1.0)])      # half a section: the steps are the planks
    def skin(dy=0.0, k=1.0):
        V = []
        for t in T_:
            w, h0, h1 = half(t) * k + .012, keel(t) + dy, top(t)
            x = (t - .5) * L + .07 * L * side[:, 1] * np.clip((t - .55) / .45, 0, 1) ** 2 - .035 * L * side[:, 1] * (t < .001)
            q = np.stack([x, h0 + (h1 - h0) * side[:, 1], w * side[:, 0]], 1)
            V.append(np.vstack([(q * [1, 1, -1])[::-1], q[1:]]))
        return np.array(V)
    V, Vi = skin(), skin(.03, .95)
    mid = (0, H * .9, 0)
    out = sheet(V).outward(mid)
    put(out, mat, .035)
    inn = sheet(Vi).outward(mid)
    put(Mesh(inn.v, inn.i[:, ::-1], -inn.n), "wood", 0)
    for s in (0, -1):                                             # gunwale and the painted line under it
        put(tube(V[:, s], .045, 7), trim, .016)
        e = V[:, 2 if s == 0 else -3] + [0, 0, -.012 if s == 0 else .012]
        put(tube(e, .016, 5), trim, 0)
    st = V[0]                                                     # flat stern, a thick board
    st = st[np.r_[True, np.hypot(*np.diff(st[:, 1:], axis=0).T) > 1e-4]]
    n = len(st)
    c = st.mean(0) * [1, 1.1, 0] + [0, 0, 0]
    def slab(off):
        return np.vstack([[c + [off, 0, 0]], st + [off, 0, 0]])
    f = [[0, j + 1, j + 2] for j in range(n - 1)] + [[0, n, 1]]
    for off, sgn in ((-.03, -1), (.04, 1)):
        m = Mesh(slab(off), f)
        w = np.cross(m.v[2] - m.v[0], m.v[n // 2] - m.v[0])[0]
        m = m if w * sgn > 0 else Mesh(m.v, np.asarray(m.i)[:, ::-1])
        q = Mesh(m.v, np.asarray(m.i)[:, ::-1])
        put(m, mat if sgn < 0 else "wood", .03 if sgn < 0 else 0)
        put(q, mat if sgn < 0 else "wood", 0)
    put(tube([st[0] + [.005, 0, 0], st[-1] + [.005, 0, 0]], .05, 7), trim, .016)
    put(tube([(L * .5 - .10 * L, H * .02, 0), (L * .5 - .02, H * .5, 0), (L * .57 + .01, H * 1.50, 0)], .045, 7), trim, .016)      # stem post
    fl = np.linspace(.03, .80, 12)
    yy = L * .075
    wf = np.array([np.interp(np.interp(yy, [keel(t), top(t)], [0, 1]), side[:, 1], side[:, 0]) * half(t) * .93 for t in fl])
    m = sheet(np.array([np.stack([(fl - .5) * L, np.full(12, yy), s * wf], 1) for s in (-1, 1)])).outward((0, -99, 0))
    m.uv = np.stack([m.v[:, 2], m.v[:, 0]], 1)
    put(m, "wood", 0)
    S.line([np.stack([(fl - .5) * L, np.full(12, yy + .008), wf * k], 1) for k in (-.66, -.33, 0, .33, .66)], .012, at, base, node=node)
    for t in (.16, .30, .44, .58, .72):                           # ribs
        q = np.array([np.interp(t, T_, Vi[:, j, a]) for j in range(Vi.shape[1]) for a in range(3)]).reshape(-1, 3) * [1, 1, .985]
        q = q[q[:, 1] >= yy * .9]
        for s in (-1, 1):
            e = q[q[:, 2] * s > 0]
            if len(e) > 1:
                put(tube(e, .022, 5), "wood_dark", 0)
    for t, w in ((.10, .34), (.46, .26), (.76, .24)):             # seats
        h = H * .60
        z = float(np.interp(.62, side[:, 1], side[:, 0]) * half(t)) * 1.9
        S.add(box(w, .045, z, .012), "wood_dark", (R @ [(t - .5) * L, h, 0, 1])[:3], base, node=node, ink=.014)
    if oars and node:
        t = .38
        for s, nm in ((-1, "_oarL"), (1, "_oarR")):
            p = np.array([(t - .5) * L, float(top(t)) + .07, s * float(half(t))])
            put(cyl(.020, .10, seg=6).move(p + [0, -.07, 0]), "iron", .008)
            a_ = np.linspace(math.pi, 2 * math.pi, 9)
            put(tube(np.stack([p[0] + np.cos(a_) * .055, p[1] + .05 + np.sin(a_) * .055, a_ * 0 + p[2]], 1), .013, 5), "iron", .006)
            S.node(node + nm, tuple((R @ [*p, 1])[:3]), (4 * s, 78 * s, 0), parent=node)
            o = lambda m, mt, ink: S.add(m, mt, node=node + nm, ink=ink)
            o(tube([(0, 0, -s * .68), (0, 0, s * 1.35)], .026, 7), "wood", .014)
            o(tube([(0, 0, -s * .72), (0, 0, -s * .50)], .034, 7), "wood_dark", .012)
            o(tube([(0, 0, -s * .06), (0, 0, s * .10)], .036, 7), "rubber", 0)
            z = np.linspace(1.22, 1.98, 9)
            wd = np.array([.03, .05, .085, .105, .11, .11, .11, .10, .07])
            bl = sheet(np.array([np.stack([z * 0 + k * .012, wd * j, s * z], 1) for k, j in ((1, -1), (1.6, 0), (1, 1), (-1, 1), (-1.6, 0), (-1, -1), (1, -1))]))
            o(bl.outward((0, 0, s * 1.6)), "wood", .016)
            o(sheet(np.array([np.stack([z[5:] * 0 + k * .016, wd[5:] * j * 1.02, s * z[5:]], 1) for k, j in ((1, -1), (1.5, 0), (1, 1), (-1, 1), (-1.5, 0), (-1, -1), (1, -1))])).outward((0, 0, s * 1.8)), trim, 0)
    if sail:
        S.add(tube([(0, .1, 0), (.15, L * .95, 0)], .06, 6), "wood_dark", at, (0, yaw, 0), node=node, ink=.02)
        m = sheet(np.array([[[L * .52 * a - L * .22, L * (.22 + .70 * b), .35 * math.sin(math.pi * b) * (1 - a)] for a in np.linspace(0, 1 - b * .92, 8)] for b in np.linspace(0, 1, 8)]))
        S.add(m + Mesh(m.v, m.i[:, ::-1]), "cream", at, (0, yaw, 0), node=node)


def shelf(S, at, w=2.2, h=2.4, yaw=0, seed=1, jars=True):
    """bookcase filled with books, boxes and jars"""
    r = np.random.default_rng(seed)
    R = trs(at, (0, yaw, 0))
    P = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    S.add(box(w, h, .05, .01), "wood_dark", P(0, 0, -.19), (0, yaw, 0))
    for x in (-w / 2, w / 2):
        S.add(box(.07, h, .42, .012), "wood_dark", P(x, 0, 0), (0, yaw, 0), ink=INKW * .8)
    n = 5
    for k in range(n + 1):
        y = k * (h - .06) / n
        S.add(box(w, .06, .42, .012), "wood_dark", P(0, y, 0), (0, yaw, 0), ink=INKW * .8)
        if k == n:
            break
        x = -w / 2 + .08
        while x < w / 2 - .16:
            q = r.random()
            H = h / n - .12
            if q < .74 or not jars:
                t = r.uniform(.04, .085)
                c = ["red", "blue", "cream", "orange", "leaf_dark", "brass", "wood_red", "wood_teal"][int(r.integers(8))]
                S.add(box(t, H * r.uniform(.66, .98), .26, .008), c, P(x + t / 2, y + .06, .02), (0, yaw, r.choice([0, 0, 0, -7])), ink=.008)
                x += t + .008
            elif q < .9:
                S.add(lathe([(.085, 0), (.09, .04), (.09, .18), (.06, .22), (.06, .25), (.001, .25)], 12), ["pane", "brass", "cream"][int(r.integers(3))], P(x + .1, y + .06, .04), ink=.009)
                x += .22
            else:
                S.add(box(.26, .20, .26, .01), "wood", P(x + .15, y + .06, .02), (0, yaw, 0), ink=.009)
                x += .31


def table(S, at, w=2.0, d=.9, h=.82, yaw=0, mat="wood_red"):
    R = trs(at, (0, yaw, 0))
    P = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    S.add(box(w, .08, d, .02), mat, P(0, h - .08, 0), (0, yaw, 0), ink=INKW)
    S.add(box(w * .92, .13, d * .86, .01), mat, P(0, h - .20, 0), (0, yaw, 0), ink=INKW * .6)
    for x in (-1, 1):
        for z in (-1, 1):
            S.add(box(.09, h - .1, .09, .012), mat, P(x * (w / 2 - .1), 0, z * (d / 2 - .1)), (0, yaw, 0), ink=INKW * .8)


def desk_lamp(S, at, yaw=0):
    S.add(lathe([(.13, 0), (.12, .03), (.02, .05), (.02, .30)], 14), "brass", at, ink=.01)
    S.add(tube([(0, .28, 0), (.06, .44, .04), (.18, .46, .08)], .014, 6), "brass", at, (0, yaw, 0), ink=.008)
    S.add(lathe([(.02, .10), (.10, 0), (.12, 0), (.04, .12)], 14), "leaf_dark", trs(at, (0, yaw, 0))[:3] @ [.2, .36, .08, 1], ink=.01)
    S.add(sphere(.045, 8, 6), "lamp_on", trs(at, (0, yaw, 0))[:3] @ [.2, .38, .08, 1], shadow=False)


def frame(S, at, w, h, mat, yaw=0):
    """picture in a wooden frame"""
    S.add(box(w + .12, h + .12, .05, .012), "wood_dark", at, (0, yaw, 0), ink=.012)
    quad(S, mat, trs(at, (0, yaw, 0))[:3] @ [0, .06, .03, 1], w, h, yaw)


def dress(S, density=1.0, radius=9.0, season=None, seed=5, skip=()):
    """small life on the ground round every named spot of a place: pebbles, grass tufts, wildflowers, twigs and,
    in autumn, fallen leaves. density 1 = about what successful Shorts show; 0 = none. skip = spot names left bare
    (a road, a deck, an indoor floor)."""
    if density <= 0:
        return
    spots = S.spots or {"middle": dict(at=[0.0, 0.0, 0.0])}
    r = np.random.default_rng(seed)
    if "pebble" not in S.mats:
        S.mat("pebble", "#a39b8f", rough=.9)
        S.mat("pebble_dark", "#7d756c", rough=.9)
        S.mat("twig", "#6e4c30", rough=.95)
        S.mat("fallen_a", "#d9762c", rough=.8)
        S.mat("fallen_b", "#b8432a", rough=.8)
        S.mat("fallen_c", "#e9b64a", rough=.8)
    x0, x1, _, _, z0, z1 = S.room
    pts = []
    for k, s in spots.items():
        if k in skip:
            continue
        c = np.array(s["at"], float)
        n = int(60 * density)
        a, d = r.uniform(0, 6.28, n), radius * np.sqrt(r.uniform(.02, 1, n))
        for ai, di in zip(a, d):
            p = c + [math.cos(ai) * di, 0, math.sin(ai) * di]
            if x0 - 20 < p[0] < x1 + 20 and z0 - 20 < p[2] < z1 + 20 and np.hypot(p[0] - c[0], p[2] - c[2]) > .7:   # never under the feet
                pts.append(p)
    if not pts:
        return
    pts = np.array(pts)
    r.shuffle(pts)
    k = len(pts)
    stone = sphere(1, 7, 5, .7).move(scale=(1, .55, 1))
    peb = [(p, (r.uniform(-15, 15), r.uniform(0, 360), 0), (lambda q: (q * r.uniform(.8, 1.3), q, q * r.uniform(.8, 1.2)))(r.uniform(.04, .12))) for p in pts[: k * 4 // 10]]
    S.add(many(stone, peb[::2]), "pebble", ink=.006)
    S.add(many(stone, peb[1::2]), "pebble_dark", ink=.006)
    if season != "winter":
        tufts(S, [tuple(p) for p in pts[k * 4 // 10: k * 7 // 10]], h=.22, seed=seed + 3, blades=9)
        if season != "autumn":
            fl = pts[k * 7 // 10: k * 8 // 10]
            for j, m in enumerate(("petal_white", "petal_yellow", "petal_pink", "petal_blue")):
                if m not in S.mats:
                    S.mat(m, {"petal_white": "#fffaf0", "petal_yellow": "#f8cf3a", "petal_pink": "#ee86a6", "petal_blue": "#5a86e0"}[m], rough=.7)
                S.add(many(sphere(.035, 6, 4), [(p + [0, .04, 0], (0, 0, 0), 1.0) for p in fl[j::4]]), m, shadow=False)
    tw = pts[k * 8 // 10: k * 9 // 10]
    S.add(many(cyl(.012, .32, seg=5).move(rot=(0, 0, 90)), [(p + [0, .012, 0], (0, r.uniform(0, 360), r.uniform(-8, 8)), r.uniform(.6, 1.4)) for p in tw]), "twig", ink=.004)
    if season == "autumn":
        lf = pts[k * 6 // 10:]
        for j, m in enumerate(("fallen_a", "fallen_b", "fallen_c")):
            S.add(many(box(.09, .006, .06), [(p + [r.normal(0, .3), .008, r.normal(0, .3)], (r.uniform(-12, 12), r.uniform(0, 360), r.uniform(-12, 12)), 1.0) for p in lf[j::3]]), m, shadow=False)


def rocks(S, spots, mat, seed=1):
    r = np.random.default_rng(seed)
    for at, s in spots:
        m = sphere(1, 9, 6, .7)
        j = r.normal(0, .12, (len(np.unique(np.round(m.v, 3), axis=0)), 3))
        _, inv = np.unique(np.round(m.v, 3), axis=0, return_inverse=True)
        S.add(Mesh(m.v + j[inv.ravel()], m.i).flat(), mat, at, (0, r.uniform(0, 360), 0), s, ink=.03 * min(1, s))
