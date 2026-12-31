"""An old harbour at the foot of dry southern hills: jetty, houses climbing the slope, cypresses, olives.
shore(S, node)  jetty top at JY, z -3.7 .. -8.2 along the far side of the ship at the origin; land rises behind it from z = -11"""
import math

import numpy as np

import land as LD
import props as P
import tex as T
import claypots as PO
from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, tube

JY, J0, J1 = 2.30, -3.75, -8.2


def HT(x, z):
    """height of the land"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    d = np.clip(-11.0 - z, 0, None)
    bay = 3.5 * np.sin(x * .05 + 1.0) + 2.0 * np.sin(x * .13)
    d = np.clip(d + bay * .3 - .95 * np.clip(x - 24, 0, None) * np.where(d > 0, 1, 0), 0, None)      # east of the harbour the coast turns away: open sea for the fleets
    return -1.4 + 3.4 * np.clip(d / 3.0, 0, 1) ** .7 + .22 * np.clip(d - 4, 0, 60) + 1.6 * np.sin(x * .07 + z * .05) * np.clip(d / 25, 0, 1) + 9 * np.clip((d - 40) / 60, 0, 1)


def mats(S):
    P.mats(S), LD.mats(S), PO.mats(S)
    if "hb_wall" in S.mats:
        return
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    S.mat("hb_wall", "#ffffff", g("hb_wall", T.blotch, "#f2e4c8", "#d9bf96", "#fff8e8", 1024, 5, 61, 40, "#c9a878"), 3.0, .9, bump=.5)
    S.mat("hb_wall2", "#ffffff", g("hb_wall2", T.blotch, "#e6b98a", "#c08a5e", "#f6d8ae", 1024, 5, 62, 40, "#a87850"), 3.0, .9, bump=.5)
    S.mat("hb_roof", "#ffffff", g("hb_roof", T.shingles, "#d2673a", seed=63), 2.2, .85, bump=.7)
    S.mat("hb_soil", "#ffffff", g("hb_soil", T.blotch, "#d8b577", "#a9854f", "#efd6a0", 1024, 6, 64, 120, "#8f7448"), 7.0, .95, bump=.6)
    S.mat("hb_dry", "#ffffff", g("hb_dry", T.grass, "#a8a84a", "#6f7a34", "#dcd07a", 2048, 65), 7.0, .95, bump=.5)
    S.mat("hb_dark", "#3a2a30", rough=.9)
    S.mat("hb_olive", "#8fa069", rough=.9)
    S.mat("hb_olive_l", "#b9c790", rough=.9)
    S.mat("hb_cyp", "#2f6a4c", rough=.9)
    S.mat("hb_cyp_l", "#4a8a58", rough=.9)


def house(S, node, x, z, w=4.6, d=3.8, h=3.0, yaw=0, wall="hb_wall", seed=1, y=None):
    r = np.random.default_rng(seed)
    y = float(HT(x, z)) - .3 if y is None else y
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    at = lambda a, b, q: (x + a * c + q * s, y + b, z - a * s + q * c)
    A = lambda m, mat, a, b, q, ink=.02: S.add(m, mat, at(a, b, q), (0, yaw, 0), node=node, ink=ink)
    A(box(w, h + .3, d, .04), wall, 0, 0, 0, .03)
    e = [(-d / 2 - .4, 0), (0, d * .30), (d / 2 + .4, 0), (d / 2 + .4, -.14), (0, d * .30 - .14), (-d / 2 - .4, -.14)]
    m = extrude(e, w + .7).move((0, 0, 0), (0, 90, 0))
    A(m, "hb_roof", 0 if abs(m.v[:, 0].mean()) < .1 else -m.v[:, 0].mean(), h + .30, 0, .03)
    A(Mesh(np.array([(w / 2 - .01, 0, -d / 2), (w / 2 - .01, 0, d / 2), (w / 2 - .01, d * .28, 0), (-w / 2 + .01, 0, d / 2), (-w / 2 + .01, 0, -d / 2), (-w / 2 + .01, d * .28, 0)]), [[1, 0, 2], [4, 3, 5]]).flat(), wall, 0, h + .28, 0, 0)
    A(box(.95, 1.9, .10, .02), "wood_dark", -w * .22, .3, d / 2, .016)
    A(box(1.15, .14, .22, .02), "wood", -w * .22, 2.2, d / 2, .012)
    for a in (w * .16, w * .36):
        A(box(.55, .62, .08, .01), "hb_dark", a, 1.55, d / 2, .014)
        A(box(.12, .66, .12, .01), "wood_teal", a + .36, 1.53, d / 2 + .02, .008)
    if r.random() < .6:                                            # awning
        q = np.array([[(a, 2.35 - .5 * t + .05 * math.sin(a * 5), d / 2 + 1.35 * t) for a in np.linspace(-w * .02, w * .5, 9)] for t in (0, .5, 1)])
        S.add(P.both(sheet(q)).move((0, 0, 0), (0, yaw, 0)), ("cloth_red", "cloth_blue", "cloth_gold")[seed % 3], (x, y, z), node=node)
        for a in (0, w * .48):
            A(tube([(0, 0, 0), (0, 1.85, 0)], .04, 6), "wood", a, 0, d / 2 + 1.3, .010)


def cypress(S, node, spots):
    q = [(.001, 0), (.10, .02), (.20, .12), (.25, .30), (.21, .55), (.12, .80), (.001, 1.0)]
    m = lathe(q, 14)
    r = np.random.default_rng(5)
    spots = [p for p in spots if HT(p[0], p[1]) > 1.2]
    m.v = m.v * (1 + .10 * np.sin(m.v[:, [1]] * 40 + np.arctan2(m.v[:, [2]], m.v[:, [0]]) * 3) * [1, 0, 1])
    pl = [((x, float(HT(x, z)) - .1, z), (0, r.uniform(0, 360), 0), h) for x, z, h in spots]
    S.add(many(m, pl), "hb_cyp", node=node, ink=.05)
    S.add(many(Mesh(m.v * [.80, .92, .80] + [-.045, .05, .045], m.i), pl), "hb_cyp_l", node=node)


def olives(S, node, spots, seed=7):
    """twisted trunks with silvery crowns"""
    r = np.random.default_rng(seed)
    A, B = [], []
    spots = [p for p in spots if HT(p[0], p[1]) > 1.2]
    for x, z, h in spots:
        y = float(HT(x, z))
        S.add(tube([(x, y - .1, z), (x + .12 * h, y + h * .22, z), (x - .05 * h, y + h * .42, z + .04 * h), (x + .10 * h, y + h * .62, z)], [h * .075, h * .055, h * .045, h * .03], 7), "bark", node=node, ink=.02)
        for _ in range(9):
            a, q = r.uniform(0, 6.28), r.uniform(.05, .34) * h
            c = (x + math.cos(a) * q, y + h * r.uniform(.56, .92), z + math.sin(a) * q)
            A.append((c, (r.uniform(0, 90), r.uniform(0, 360), 0), h * r.uniform(.13, .21)))
            B.append(((c[0] - .06 * h, c[1] + .08 * h, c[2] + .06 * h), (0, r.uniform(0, 360), 0), h * r.uniform(.09, .14)))
    s = sphere(1, 9, 7, .8)
    s.v = s.v * (1 + .10 * np.sin(s.v[:, [0]] * 9 + 1) * np.sin(s.v[:, [2]] * 8))
    S.add(many(s, A), "hb_olive", node=node, ink=.05)
    S.add(many(s, B), "hb_olive_l", node=node)


def shore(S, node="port", jetty="jetty"):
    mats(S)
    S.node(node)
    S.node(jetty)
    r = np.random.default_rng(21)
    xs, zs = np.linspace(-95, 95, 77), np.concatenate([np.linspace(-9.5, -30, 26), np.linspace(-34, -120, 16)])
    X, Z = np.meshgrid(xs, zs)
    G = np.stack([X, HT(X, Z), Z], 2)
    for a, b, mat in ((0, 13, "hb_soil"), (12, 42, "hb_dry")):
        m = sheet(G[a:b]).outward((0, -9999, 0))
        m.uv = m.v[:, [0, 2]]
        S.add(m, mat, node=node, shadow=False)
    sp = [((x, float(HT(x, z)), z), s) for x, z, s in [(r.uniform(-50, 50), r.uniform(-13.2, -10.6), r.uniform(.4, 1.3)) for _ in range(46)]]
    n0, S.into = getattr(S, "into", None), node
    P.rocks(S, sp, "rock_grey", 3)
    gr = [(x, float(HT(x, z)), z) for x, z in [(r.uniform(-34, 34), r.uniform(-40, -15)) for _ in range(420)] if HT(x, z) > .9]
    P.tufts(S, gr, .55, ("leaf_light", "hb_olive"), 4, 7)
    S.into = n0
    k = 0
    for row, z in enumerate((-19.5, -27.0, -35.5)):
        for x in np.arange(-34 + row * 3.5, 36, 8.4 - row * .6):
            k += 1
            x += r.uniform(-1.2, 1.2)
            if HT(x + 3, z + 2) < 1.6:                              # nobody builds in the water
                continue
            house(S, node, float(x), z + float(r.uniform(-1.2, 1.2)), r.uniform(4.0, 5.8), r.uniform(3.4, 4.4), r.uniform(2.7, 4.2), float(r.uniform(-14, 14)), "hb_wall" if r.random() < .68 else "hb_wall2", k)
    cypress(S, node, [(float(r.uniform(-42, 42)), float(r.choice([-23.3, -31.5, -41, -46]) + r.uniform(-1, 1)), float(r.uniform(5, 8.5))) for _ in range(26)])
    olives(S, node, [(float(r.uniform(-38, 38)), float(r.choice([-15.6, -23.0, -40]) + r.uniform(-.8, .8)), float(r.uniform(3.2, 4.6))) for _ in range(16)])
    # the jetty: planks across, piles, a ramp to the land
    J = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), ink=.0, **o: S.add(m, mat, at, rot, node=jetty, ink=ink, **o)
    m = box(44, .16, J0 - J1, .01)
    m.uv = np.stack([m.v[:, 2], m.v[:, 0]], 1)
    J(m, "wood", (0, JY - .16, (J0 + J1) / 2), ink=.03)
    for z in (J0 - .12, J1 + .12):
        J(box(44, .30, .22, .02), "wood_dark", (0, JY - .46, z), ink=.02)
    pl = [((x, -2.2, z), (0, 0, 0), 1) for x in np.arange(-21, 22, 4.2) for z in (J0 - .1, J1 + .1)]
    J(many(cyl(.17, 5.15, .15, 9), pl), "wood_dark", ink=.02)
    J(many(cyl(.19, .06, .19, 9), [((x, 2.95, z), q, 1) for (x, _, z), q, _s in pl]), "rope", ink=.01)
    ramp = box(3.0, .16, 5.4, .01)
    J(ramp, "wood", (6, 2.05, -10.6), (4, 0, 0), ink=.02)
    S.into, n0 = jetty, getattr(S, "into", None)
    for x, z, s in ((-8.6, -6.9, 0), (-7.3, -7.2, 14), (-8.1, -6.2, 40), (4.2, -7.3, 8), (12.4, -6.6, 20)):
        P.crate(S, (x, JY, z), .95, s) if hasattr(P, "crate") else None
    P.crate(S, (-7.95, JY + .95, -6.95), .8, 24)
    for x, z in ((-4.2, -7.3), (-3.3, -7.5), (8.3, -7.2)):
        P.barrel(S, (x, JY, z))
    for x, z in ((9.6, -6.9), (10.2, -7.3), (-11.2, -7.0)):
        P.sack(S, (x, JY, z))
    for x, z in ((2.2, -7.2), (-12.6, -5.2)):
        P.coil(S, (x, JY + .02, z), .34, 5)
    S.into = n0
    PO.heap(S, [(x + .53 * i + (.26 if lay else 0), JY + .60 * lay, z - .5 * j, (i * 77 + j * 31) % 360) for x, z in ((-1.4, -6.6), (5.6, -6.9)) for lay in (0,) for j in range(3 - lay) for i in range(5 - lay)], node=jetty)
