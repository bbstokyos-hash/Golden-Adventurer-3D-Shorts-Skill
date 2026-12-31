"""Wooden sailing ship. Keel at y = 0 of its node, bow to +x; people can stand on deck at the height given by the returned dictionary."""
import math
import numpy as np
import cv2
import tex as T
from kit import box, cyl, lathe, sphere, sheet, tube, many, Mesh
import props as P
from rides import mats, paintm, slug, decal, spoked


def planked(low="#7a4a2c", main="#c23227", band="#f3e7cb", dark="#33201f", n=2048, seed=110, wl=.30):
    """ship side: plank by plank, in horizontal bands of colour; v = 0 at the keel, 1 at the rail"""
    r = np.random.default_rng(seed)
    v = 1 - np.linspace(0, 1, n, endpoint=False)
    x = np.zeros((n, n, 3), np.float32)
    for a, b, c in ((0, wl, low), (wl, .55, main), (.55, .60, dark), (.60, .80, band), (.80, .845, dark), (.845, 1.01, main)):
        x[(v >= a) & (v < b)] = T.rgb(c)
    rows = 30
    k = np.floor(v * rows).astype(int)
    u = np.arange(n)
    for q in range(rows):
        m = np.where(k == q)[0]
        j = np.sort(r.integers(0, n, 3))
        x[m] *= r.uniform(.86, 1.10, 4)[np.searchsorted(j, u)][None, :, None]
        y = int(m.min())
        x[y:y + 4] *= .48
        x[y + 4:y + 8] *= 1.16
        for z in j:
            x[m.min():m.max(), z:z + 4] *= .5
            for d in (-14, 18):
                cv2.circle(x, (int(z + d) % n, int((m.min() + m.max()) / 2)), 4, [40, 30, 30], -1, cv2.LINE_AA)
    x = x * (1 + .10 * T.strokes(n, 2600, 170, 6, 0, .04, seed + 1) + .16 * (T.noise(n, 6, seed + 2, 4) - .5))[..., None]
    f = np.clip(T.rust_runs(n, 40, seed + 3, 10, 240), 0, 1)[..., None] * .35
    return T.done(x * (1 - f * .6))


def sailcloth(a="#f6ead0", b=None, n=1024, seed=112):
    """canvas: sewn panels, seams, a few patches, wind shading; b = second colour for stripes"""
    r = np.random.default_rng(seed)
    x = np.ones((n, n, 1)) * T.rgb(a)
    if b:
        s = (np.arange(n) * 7 // n) % 2
        x = np.where(s[None, :, None] > 0, x, T.rgb(b)[None, None])
    x = x * (1 + .10 * T.strokes(n, 1200, 170, 9, np.pi / 2, .15, seed) + .14 * (T.noise(n, 4, seed + 1, 4) - .5))[..., None]
    x = T.done(x)
    for k in range(1, 7):
        c = int(k * n / 7)
        cv2.line(x, (c, 0), (c, n), T.hx(a, .62), 4, cv2.LINE_AA)
        for y in range(10, n, 30):
            cv2.line(x, (c - 7, y), (c + 7, y + 8), T.hx(a, .55), 2, cv2.LINE_AA)
    for _ in range(3):
        p = r.integers(80, n - 220, 2)
        w, h = r.integers(90, 170, 2)
        cv2.rectangle(x, tuple(int(v) for v in p), (int(p[0] + w), int(p[1] + h)), T.hx(a, r.uniform(.78, .9)), -1)
        for q in range(0, int(w), 16):
            for y in (p[1], p[1] + h):
                cv2.line(x, (int(p[0] + q), int(y - 7)), (int(p[0] + q), int(y + 7)), T.hx(a, .45), 2, cv2.LINE_AA)
        for q in range(0, int(h), 16):
            for z in (p[0], p[0] + w):
                cv2.line(x, (int(z - 7), int(p[1] + q)), (int(z + 7), int(p[1] + q)), T.hx(a, .45), 2, cv2.LINE_AA)
    return x


def sailship(S, at, L=24.0, B=7.0, H=5.2, rot=(0, 0, 0), node="sailer", name=None, main="#c23227", band="#f3e7cb", sail="#f6ead0", stripe="#cf3a2f", flag="#24304f", masts=2, boat_foam=True):
    """two- or three-masted ship with planked coloured sides, gold port rings, raised stern, wheel, rigging and striped sails"""
    mats(S)
    S.node(node, at, rot)
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=node, **k)
    ln = lambda p, w=.014, mat="ink": S.line(p, w, node=node, mat=mat)
    V = P.hull_sections(L, B, H, 34, 12, 1.5)
    t = np.linspace(0, 1, 34)
    top = V[:, 0, 1]
    raise_ = 1.35 * np.clip((.30 - t) / .04, 0, 1)                # the stern stands higher
    V[..., 1] *= ((top + raise_) / top)[:, None]
    m = sheet(V).outward((0, H * .6, 0))
    frac = V[..., 1] / V[:, :1, 1]
    m.uv = np.stack([np.repeat(V[:, 6, 0] / 9.0, V.shape[1]), frac.ravel()], 1)
    k = "shipside_" + main[1:]
    S.mat(k, "#ffffff", T.get(S.texdir, k, planked, "#8a5732", main, band), 1.0, .62, bump=.5)
    A(m, k, ink=.06)
    st = V[0]
    c = st.mean(0)
    q = Mesh(np.vstack([[c], st]), [[0, j + 1, j + 2] for j in range(len(st) - 1)] + [[0, len(st), 1]]).outward((0, H * .5, 0))
    q.uv = np.stack([q.v[:, 2] / 9, q.v[:, 1] / st[0, 1]], 1)
    A(q, k, ink=.06)
    for j in (.575, .82):                                         # thick wales that follow the bands
        for s in (0, 1):
            h = V[:, :12][:, ::-1] if s == 0 else V[:, 11:]
            p = []
            for row in h:
                y = row[:, 1]
                o = np.argsort(y)
                yy = j * row[:, 1].max()
                p.append([np.interp(yy, y[o], row[o, 0]), yy, np.interp(yy, y[o], row[o, 2]) * 1.012])
            A(tube(p, .085, 6), "wood_dark", ink=.022)
            if j < .6:
                continue
            for x in np.linspace(5, 27, 7).astype(int):           # gold port rings on the pale band
                row = h[x]
                y = row[:, 1]
                o = np.argsort(y)
                yy = .70 * y.max()
                z = np.interp(yy, y[o], row[o, 2])
                px = np.interp(yy, y[o], row[o, 0])
                sg = 1 if z > 0 else -1
                A(lathe([(.34, -.05), (.36, .08), (.28, .12), (.23, .02)], 20), "gold", (px, yy, z), (90 * sg, 0, 0), ink=.022)
                A(lathe([(.23, .04), (.001, .04)], 16), "pane", (px, yy, z), (90 * sg, 0, 0))
    rail = V[:, [0, -1]]
    dk = lambda i: rail[i, 0, 1] - .95
    split = int(.30 * 33)
    D = []
    for a, b, y in ((0, split, rail[2, 0, 1] - .95), (split, 34, None)):
        g = rail[a:b + 1].copy() if b < 34 else rail[a:b].copy()
        g[..., 1] = y if y else (rail[split + 3:, 0, 1].min() - .95)
        g[..., 2] *= .985
        d = sheet(g).outward((0, -99, 0))
        d.uv = np.stack([d.v[:, 2], d.v[:, 0]], 1)
        A(d, "wood")
        D.append(g[0, 0, 1])
    hi, lo = D
    xs = rail[split, 0, 0]
    bw = abs(rail[split, 0, 2]) * 2
    wall = box(.10, hi - lo, bw * .98, .01)
    A(wall, "wood_dark", (xs, lo, 0), ink=.02)                    # cabin front under the stern deck
    from land import door, window, mats as lm
    lm(S)
    F = lambda mm, mt, p=(0, 0, 0), r=(0, 0, 0), **kk: S.add(mm.move(p, r), mt, node=node, **kk)
    door(F, xs + .06, lo, 0, .8, min(1.7, hi - lo - .12), "wood_red", "gold", yaw=90)
    for s in (-1, 1):
        for y in range(4):                                        # stairs to the stern deck
            A(box(.30, .06, .8, .01), "wood", (xs + .2 + (3 - y) * .27, lo + (y + 1) * (hi - lo) / 4.6, s * bw * .33), ink=.012)
        inner = rail[:, 0 if s < 0 else 1].copy()
        w = np.stack([inner * [1, 1, .975], np.where(np.arange(34)[:, None] < split, inner * [1, 0, .975] + [0, hi, 0], inner * [1, 0, .975] + [0, lo, 0])], 1)
        A(sheet(w).outward((0, H * .9, s * 99)), paintm(S, "#2f6b5a"))
        A(tube(inner + [0, .05, 0], .12, 7), "wood_dark", ink=.03)
        ln([[w[i, 0] * [1, 1, .995], w[i, 1] * [1, 1, .995]] for i in range(1, 33)], .014)
    # stern windows and lanterns
    for z in (-1.5, -.5, .5, 1.5):
        window(F, -L / 2 - .02, H * .86, z * B * .155, .62, .85, "gold", yaw=-90)
    for z in (-1, 1):
        A(tube([(-L / 2 + .1, rail[0, 0, 1], z * B * .22), (-L / 2 - .1, rail[0, 0, 1] + .5, z * B * .22)], .04, 6), "iron", ink=.012)
        A(lathe([(.10, 0), (.20, .10), (.20, .42), (.08, .58), (.001, .62)], 8), "lamp_on", (-L / 2 - .1, rail[0, 0, 1] + .48, z * B * .22), ink=.018, shadow=False)
    # wheel, hatch, barrels
    wx = -L * .30
    A(box(.5, .95, .4, .03), "wood_dark", (wx, hi, 0), ink=.018)
    A(spoked(.62, .09, 8), "wood", (wx - .32, hi + 1.05, 0), (0, 90, 0), ink=.018)
    for j in range(8):
        a = j * math.pi / 4
        A(tube([(0, math.sin(a) * .60, math.cos(a) * .60), (0, math.sin(a) * .84, math.cos(a) * .84)], .035, 6), "wood", (wx - .32, hi + 1.05, 0), ink=.010)
    A(box(2.2, .28, 1.7, .03), "wood_dark", (L * .085, lo, 0), ink=.02)
    for j in range(6):
        A(box(2.1, .03, .05, .005), "iron", (L * .085, lo + .29, -.7 + j * .28), edge=0)
    n0 = S.into
    S.into = node
    for p, hh in (((L * .20, lo, -B * .24), .95), ((L * .235, lo, -B * .16), .95), ((-L * .13, lo, B * .28), .9)):
        P.barrel(S, p, hh)
    P.crate(S, (L * .02, lo, B * .28), .8, 12)
    P.coil(S, (L * .16, lo, B * .22), .34, 4)
    S.into = n0
    # masts, yards, sails
    ck = "sail_" + sail[1:] + (stripe or "")[1:]
    S.mat(ck, "#ffffff", T.get(S.texdir, ck, sailcloth, sail, stripe), 1.0, .9)
    S.mat("sail_" + sail[1:], "#ffffff", T.get(S.texdir, "sail_" + sail[1:], sailcloth, sail, None), 1.0, .9)
    M = {2: ((L * .24, 1.0), (-L * .12, 1.12)), 3: ((L * .30, .92), (L * .02, 1.15), (-L * .24, .88))}[masts]
    for j, (x, s) in enumerate(M):
        h = L * .78 * s
        A(tube([(x, 0 if j == 0 else lo, 0), (x - .02 * h, lo + h, 0)], [.24, .09], 12), "bark", ink=.03)
        for y in np.arange(.12, .95, .16):
            A(cyl(.25 - .13 * y, .12, seg=12), "iron", (x - .02 * h * y, lo + h * y, 0), ink=.010)
        A(lathe([(.50, 0), (.72, .10), (.74, .62), (.68, .62), (.66, .14), (.001, .12)], 18), "wood", (x - .014 * h, lo + h * .70, 0), ink=.022)
        for a, b, w0, w1, st_ in ((.22, .64, B * .78, B * .62, False), (.76, .97, B * .58, B * .42, True)):
            ya, yb = lo + h * a, lo + h * b
            for y, w in ((yb, w1), (ya, w0)):
                A(tube([(x + .22, y, -w), (x + .22, y, w)], .085, 8), "bark", ink=.020)
            u, v = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(0, 1, 11), indexing="xy")
            wv = (w0 + (w1 - w0) * v) * .94
            bl = (1 - np.abs(u) ** 2.4) * np.sin(math.pi * np.clip(v * .92 + .06, 0, 1)) * (yb - ya) * .30
            G = np.stack([x + .30 + bl, ya + (yb - ya) * v + (1 - v) * .10 * (1 - u * u) * 3, u * wv], 2)
            g = sheet(G)
            g.uv = np.stack([(u + 1) / 2, v], 2).reshape(-1, 2)
            A(P.both(g), ck if st_ or (j == len(M) - 1 and stripe) else "sail_" + sail[1:])
            ln([G[0], G[-1], G[:, 0], G[:, -1]], .03)
        for z in (-1, 1):                                         # shrouds with rope ladders
            e = np.array([x - .014 * h, lo + h * .70, z * .5])
            f = [np.array([x - 1.5 + q * .75, rail[0, 0, 1] * 0 + float(np.interp(x - 1.5 + q * .75, rail[:, 0, 0], rail[:, 0, 1])) + .05, z * float(np.interp(x, rail[:, 1, 0], np.abs(rail[:, 1, 2])))]) for q in range(4)]
            ln([[p, e] for p in f], .022)
            ln([[p + (e - p) * g_ for p in f] for g_ in np.linspace(.06, .92, 15)], .014)
            for p in f:
                A(sphere(.09, 8, 6), "wood_dark", p + (e - p) * .035, ink=.012)
        tp = (x - .02 * h, lo + h, 0)
        ln([[tp, (L * .5 + 3.2, H + 2.8, 0)] if j == 0 else [tp, (M[j - 1][0] - .02 * L, lo + L * .55, 0)], [tp, (-L / 2, rail[0, 0, 1], 0)]], .020)
        fk = f"{node}_flag{j}"
        S.node(fk, tp, parent=node)
        a = np.linspace(0, 1, 12)
        fl = np.array([[(-1.9 * q, .10 + (.62 * (1 - .35 * q)) * z, .16 * math.sin(q * 7) * q) for q in a] for z in (0, 1)])
        S.add(P.both(sheet(fl)), paintm(S, flag), node=fk, ink=0)
    bow = np.array([L / 2 + 1.6, float(V[-1, 0, 1]) + .1, 0])
    A(tube([bow + [-3.4, -.5, 0], bow + [3.4, 1.5, 0]], [.20, .09], 10), "bark", ink=.028)
    x, s = M[0]
    h = L * .78 * s
    a, b, c = np.array([x + 1.1, lo + 1.6, 0]), np.array([x + .4, lo + h * .86, 0]), bow + [3.2, 1.6, 0]
    G = np.array([[(a * (1 - v) + b * v) * (1 - u) + c * u + [0, 0, .9 * math.sin(math.pi * u) * math.sin(math.pi * v) + .02] for u in np.linspace(0, 1, 11)] for v in np.linspace(0, 1, 11)])
    g = sheet(G)
    g.uv = np.array([[u, v] for v in np.linspace(0, 1, 11) for u in np.linspace(0, 1, 11)])
    A(P.both(g), ck)
    ln([G[0], G[-1], G[:, 0]], .026)
    if name:
        kk = "sailname_" + slug(name)
        S.mat(kk, "#ffffff", T.get(S.texdir, kk, T.sign, name, 1024, 180, "#33201f", "#f2c354", "#f2c354", .85, None, .05), 1.0, .5)
        y = H * 1.10
        A(decal([(-L / 2 - .10, y, -1.5), (-L / 2 - .10, y, 1.5), (-L / 2 - .10, y + .52, 1.5), (-L / 2 - .10, y + .52, -1.5)]), kk, shadow=False)
    return dict(deck=lo, stern=hi)


def foam(S, L, B, node=None, at=(0, 0, 0), yaw=0, seed=1):
    """white broken ring where a hull meets the water; y = 0 at the surface"""
    r = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, 121)
    x = np.cos(a) * L / 2 * 1.02
    z = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .62 * B / 2 * 1.02
    ph = r.uniform(0, 6, 4)
    w = .16 + .16 * np.abs(np.sin(a * 9 + ph[0])) + .12 * np.abs(np.sin(a * 23 + ph[1])) + .5 * np.clip(-np.cos(a) - .6, 0, 1)
    w[-1] = w[0]
    o = np.stack([np.cos(a), np.sin(a)], 1)
    q = np.stack([np.stack([x, x * 0, z], 1), np.stack([x + o[:, 0] * w, x * 0, z + o[:, 1] * w], 1)], 0)
    S.mat("foam_ring", "#fbfffd", kind="flat", emit=0)
    S.add(sheet(q).outward((0, -99, 0)), "foam_ring", at, (0, yaw, 0), node=node, shadow=False)
    o2 = q[1] + np.stack([o[:, 0], o[:, 0] * 0, o[:, 1]], 1) * .35
    S.add(sheet(np.array([o2, o2 + np.stack([o[:, 0], o[:, 0] * 0, o[:, 1]], 1) * (.06 + .05 * np.sin(a * 13 + ph[2]))[:, None]])).outward((0, -99, 0)), "foam_ring", at, (0, yaw, 0), node=node, shadow=False)
