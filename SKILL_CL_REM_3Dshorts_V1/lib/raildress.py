"""The second layer of the railway places and vehicles: big trees with leaf shade, tall grass and flowers in front, a full middle distance; worn paint and fittings on the wagons.
paint(S) after monorail.mats(S): wood and iron with chips and rust; dress_flat(S, "wg"), dress_coach(S, "co"): lanterns, chains, springs; fern, seedheads: near plants.
"""
import math
import numpy as np
import stationbog as I
import seasideend as B
import tex as T
import monorail as TN
from kit import box, cyl, lathe, sphere, tube, many

G, TR = I.G, I.TR


# ------------------------------------------------------------------ painted surfaces
def paint_wood(base, n=1024, rows=4, seed=1, bare="#b98f5e", chips=1.0, gap=True):
    """painted boards after years outdoors: brush marks, sun-bleached patches, chips down to bare wood along the edges, dirt from below"""
    r = np.random.default_rng(seed)
    y = np.linspace(0, rows, n, endpoint=False)
    k, f = y.astype(int) % rows, y % 1
    wide = lambda c, s, o=4: np.clip(T.cv2.resize(T.noise(n, c, s, o, w=max(16, n // 10)), (n, n), interpolation=T.cv2.INTER_CUBIC), 0, 1)
    v = 1 + r.uniform(-.13, .13, rows)[k][:, None] + .26 * (wide(40, seed + 1) - .5) + .30 * (T.noise(n, 5, seed + 2, 4) - .5)
    x = T.rgb(base) * v[..., None]
    bl = np.clip((T.noise(n, 4, seed + 3, 4) - .56) * 4, 0, 1)[..., None] * .26
    x = x * (1 - bl) + (T.rgb(base) * .55 + np.array([235, 205, 180], np.float32) * .45) * bl
    edge = np.exp(-np.minimum(f, 1 - f) / .10)[:, None]
    m = np.clip((wide(22, seed + 5, 5) * .75 + T.noise(n, 60, seed + 6, 3) * .25 + .20 * edge - (.80 - .05 * chips)) * 16, 0, 1)[..., None]
    wood = T.rgb(bare) * (.72 + .5 * wide(70, seed + 7))[..., None]
    rim = np.clip(np.roll(m, 3, 0) - m, 0, 1)
    x = (x * (1 - m) + wood * m) * (1 - .45 * rim)
    x = x * (1 - .24 * np.clip((T.noise(n, 9, seed + 8, 5) - .5) * 3, 0, 1)[..., None])
    if gap:
        x = np.where((np.minimum(f, 1 - f) < .022)[:, None, None], x * .42, x)
        x = np.where(((f > .022) & (f < .06))[:, None, None], x * 1.14, x)
    return T.done(x)


def paint_iron(base, n=1024, seed=1, rust="#7d4a30", chips=1.0):
    """painted iron: soft clouds, rubbed spots, small chips with a rust rim"""
    x = T.rgb(base) * (1 + .26 * (T.noise(n, 5, seed, 4) - .5) + .12 * (T.noise(n, 60, seed + 1, 3) - .5))[..., None]
    s = T.noise(n, 26, seed + 2, 5)
    m = np.clip((s - (.735 - .02 * chips)) * 22, 0, 1)[..., None]
    halo = np.clip((s - .66) * 9, 0, 1)[..., None] * .35
    x = x * (1 - halo) + T.rgb(rust) * .8 * halo
    x = x * (1 - m) + T.rgb(rust) * (.75 + .5 * T.noise(n, 80, seed + 3, 3))[..., None] * m
    return T.done(x)


def paint(S):
    g = lambda name, fn, *a, **k: T.get(S.texdir, "rich_" + name, fn, *a, **k)
    # our own livery (user, 2026-12-26: the green-and-gold engine and red wagon were too close to a reference video):
    # ochre engine with a dark iron boiler and slate lining, cream and slate-blue coach, sea-blue wagon worn to the wood; matt, no gold
    S.mat("mr_red", "#ffffff", g("sea3", paint_iron, "#4f8793", 1024, 5, "#6b4a38", -.4), 1.1, .78, .05, bump=.45)            # wagon frame
    S.mat("mr_board", "#ffffff", g("sea2", paint_wood, "#6fa3a6", 1024, 4, 7, "#a98a66", 2.6), .80, .90, bump=.9)             # wagon boards
    S.mat("mr_maroon", "#ffffff", g("slate1", paint_wood, "#3f5a78", 1024, 4, 9, "#a08462", 1.0), .90, .80, bump=.6)          # coach
    S.mat("mr_deck", "#ffffff", g("deck3", paint_wood, "#a8906c", 1024, 4, 11, "#cdb893", 2.0), .92, .92, bump=.9)
    S.mat("mr_green", "#ffffff", g("ochre3", paint_iron, "#cb9436", 1024, 13, "#b07a2c", -4), 1.4, .66, .04, bump=.22)         # engine
    S.mat("mr_green_dk", "#ffffff", g("iron4", paint_iron, "#4a4652", 1024, 15, "#5a4640", -2), 1.4, .72, .12, bump=.3)      # its frame
    S.mat("mr_black", "#ffffff", g("black2", paint_iron, "#3b3843", 1024, 17, "#7a4d38"), 1.0, .60, .25, bump=.25)
    S.mat("mr_scar", "#33465f", rough=.62)                        # wheels and lining
    S.mat("mr_gold", "#4a4a52", rough=.55, metal=.45)             # bolts and the thin second line
    S.mat("mr_brass", "#8d7a5a", rough=.50, metal=.55)            # fittings: old bronze
    S.mat("mr_copper", "#8a5a44", rough=.50, metal=.55)
    S.mat("rich_sail", "#ffffff", g("sail", T.sacks, "#d9c79c"), .8, .95, bump=.5)
    S.mat("rich_lamp", "#ffe2a0", rough=.2, emit=.55)
    S.mat("rich_hide", "#7a4526", rough=.6)


# ------------------------------------------------------------------ fittings
def lantern(S, node, at, s=1.0):
    """a brass oil lamp on a hook: cage, glass, chimney cap, ring"""
    A = lambda m, mat: S.add(m, mat, at, (0, 0, 0), s, node=node, ink=.010) if mat != "rich_lamp" else S.add(m, mat, at, (0, 0, 0), s, node=node)
    A(lathe([(.001, -.30), (.075, -.30), (.085, -.27), (.070, -.235), (.055, -.225), (.001, -.225)], 18), "mr_brass")
    A(lathe([(.048, -.225), (.066, -.17), (.060, -.10), (.040, -.07)], 16), "rich_lamp")
    A(lathe([(.001, 0), (.018, -.005), (.028, -.03), (.066, -.052), (.072, -.075), (.001, -.075)], 18), "mr_brass")
    for q in np.arange(4) * math.pi / 2 + .4:
        c, d = math.cos(q), math.sin(q)
        A(tube([(c * .070, -.235, d * .070), (c * .080, -.15, d * .080), (c * .066, -.07, d * .066)], .006, 5), "mr_brass")
    A(tube([(math.cos(q) * .035, .032 + math.sin(q) * .035, 0) for q in np.linspace(0, 6.283, 13)], .006, 5), "mr_iron")


def coil(S, node, at, R=.13, axis="x", turns=5, mat="rope"):
    """a coil of rope hung on a peg"""
    t = np.linspace(0, turns * 2 * math.pi, turns * 18)
    rr = R * (1 + .06 * np.sin(t * .37)) + .008 * np.sin(t * 2.1)
    a, b, c = np.sin(t) * rr, np.cos(t) * rr * 1.35 - R, np.linspace(-.035, .035, len(t))
    P = np.stack([c, b, a], 1) if axis == "x" else np.stack([a, b, c], 1)
    S.add(tube(P, .013, 6), mat, at, node=node, ink=.005)


def spring(S, node, x, z, L=.62, n=5):
    """a leaf spring with its buckle under the edge of a floor"""
    for k in range(n):
        l = L * (1 - k * .17) / 2
        q = np.linspace(-l, l, 9)
        S.add(TN.bar(np.stack([x + q, -.70 - .020 * k + .10 * (q / (L / 2)) ** 2, q * 0 + z], 1), .055, .016, side=(0, 0, 1)), "mr_iron", node=node)
    S.add(TN.bx(x - .035, x + .035, -.80, -.66, z - .036, z + .036, .006), "mr_black", node=node)


def dress_flat(S, name="wg", full=True):
    """what a goods wagon carries on its frame: rolled canvas on the ridge, lamps, rope, springs, number plates, straps, a hay net"""
    E, F = 1.47, TN.FLOOR
    top = TN.ARCH_Y + TN.ARCH_H
    q = np.linspace(-1.36, 1.36, 40)                               # the rolled canvas, tied down
    roll = tube(np.stack([q, top + .115 + .010 * np.sin(q * 9), .02 * np.sin(q * 5)], 1), .082, 12)
    S.add(roll, "rich_sail", node=name, ink=.012)
    for x in (-1.15, -.58, 0, .58, 1.15):
        a = np.linspace(0, 6.283, 17)
        S.add(tube(np.stack([a * 0 + x, top + .115 + np.cos(a) * .094, np.sin(a) * .094], 1), .011, 5), "rich_hide", node=name)
    for x in (-1.37, 1.37):
        t = np.linspace(0, 5 * math.pi, 40)
        S.add(tube(np.stack([t * 0 + x, top + .115 + np.sin(t) * t * .0050, np.cos(t) * t * .0050], 1), .007, 4), "rich_hide", node=name)
    for z in (-1, 1):
        spring(S, name, -.95, z * 1.10), spring(S, name, .95, z * 1.10)
        for x in (-1, 1):                                          # corner straps on the floor edge
            S.add(TN.bx(x * 1.30 - .03, x * 1.30 + .03, F - .11, F + .02, z * 1.625, z * 1.640, .004), "mr_iron", node=name)
    if full:
        lantern(S, name, (-E, .74, 1.80), .95), lantern(S, name, (-E, .74, -1.80), .95)      # outside the hoop, clear of every face
        for z in (-1, 1):
            S.add(tube([(-E, .70, z * 1.65), (-E, .84, z * 1.70), (-E, .86, z * 1.79), (-E, .80, z * 1.80)], .011, 6), "mr_iron", node=name)
        coil(S, name, (E - .06, .62, 1.60), axis="x")
        coil(S, name, (E - .06, .62, -1.60), axis="x")
    TN.cast_plate(S, name, "num7", "No 7", (0, F - .045, 1.625), .30, .085, 1), TN.cast_plate(S, name, "num7", "No 7", (0, F - .045, -1.625), .30, .085, -1)


def dress_coach(S, name="co"):
    for x in (-1.9, 0, 1.9):
        for z in (-1, 1):
            spring(S, name, x, z * 1.12, .56, 4)


# ------------------------------------------------------------------ green things in front of the viewer
def seedheads(S, inside, H, box_, n, h=.75, seed=1):
    """thin tall grass stems with feathery tops that stand above the lawn"""
    q = G.sprinkle(inside, box_, n, seed, .75)
    r = np.random.default_rng(seed)
    G._stalks(S, q[:, 0], q[:, 1], H, h, r, None)


def fern(S, at, s=.7, seed=1):
    """one fern: arching fronds with paired leaflets"""
    r = np.random.default_rng(seed)
    P_, U, Z = [], [], []
    for k in range(11):
        a, L = k * 2.4 + r.uniform(-.3, .3), s * r.uniform(.8, 1.15)
        t = np.linspace(.16, 1, 13)
        x = np.stack([np.cos(a) * L * t, L * (.95 * t - .72 * t ** 2.3), np.sin(a) * L * t], 1)
        S.add(tube(x, .006, 4), "gw_stem", at)
        side = np.array([-math.sin(a), 0, math.cos(a)])
        for i, p in enumerate(x):
            w = .20 * s * math.sin(math.pi * min(1, .18 + .82 * (1 - t[i]) + .1))
            for d in (-1, 1):
                P_.append(p), U.append(side * d + [math.cos(a) * .35, -.12, math.sin(a) * .35]), Z.append(w)
    lf = tube([(0, 0, 0), (0, .5, .0), (0, 1, 0)], .001, 3)
    V = np.array([[0, 0, 0], [.17, .35, .02], [.13, .7, .02], [0, 1, 0], [-.13, .7, .02], [-.17, .35, .02]])
    from kit import Mesh
    lf = Mesh(np.vstack([V, V]), [[0, 1, 5], [1, 2, 5], [2, 4, 5], [2, 3, 4], [6, 11, 7], [7, 11, 8], [8, 11, 10], [8, 10, 9]], n=np.tile([0, 1., .2], (12, 1)))
    n = len(P_)
    S.scatter(lf, "rich_fern", np.array(P_) + np.asarray(at, float), up=np.array(U), spin=0, scale=np.array(Z), color=r.uniform(.78, 1.2, (n, 1)) * [1.04, 1, .85], shadow=False)


def green_mats(S):
    S.mat("rich_fern", "#5fa53a", rough=.8, leafy=True, wind=.02)


# ------------------------------------------------------------------ the three places
def hillstation(S):
    green_mats(S)
    H = lambda x, z: I._lowel(x, z) - .06
    TR.old_oak(S, (22.4, 0, 7.6), "oakA", seed=4)
    S.node("oakA_ice", (0, -90, 0), parent="oakA"), S.node("oakA_ice2", (0, -90, 0), parent="oakA_limb")      # its winter ice stays below the ground
    TR.new_oak(S, (-13.9, 0, 3.0), "oakB", h=15.0)
    for at, h, sd, kd in (((-9.4, 0, -17.2), 14.5, 21, "oak"), ((-2.6, 0, -18.4), 15.5, 22, "maple"), ((3.6, 0, -17.6), 14.0, 23, "oak"), ((10.6, 0, -18.0), 13.0, 24, "maple"), ((17.2, 0, -14.6), 13.5, 25, "oak"),
                          ((26.0, 0, -8.6), 13.5, 26, "maple"), ((36, 0, -9.0), 12.5, 27, "oak"), ((38, 0, 10.5), 12, 28, "maple"), ((-29.5, 0, -9.5), 12.5, 29, "oak"), ((-31, 0, 8.6), 12.5, 30, "oak")):
        TR.street_tree(S, at, h=h, seed=sd, kind=kd)
    front = lambda x, z: ~I._yard(x, z, .12) & ~I._near_lane(x, z) & (np.asarray(z) > 7.1)
    G.lawn(S, front, H, box=(-9.5, 9.6, 7.1, 12.6), n=15000, h=.27, seed=51, under=False)
    seedheads(S, lambda x, z: front(x, z) & (np.asarray(z) < 8.0) & (np.abs(np.asarray(x) - 6.6) > 1.5), H, (-12, 9.5, 7.15, 8.0), 150, .52, 52)
    verge = lambda x, z: (np.abs(np.asarray(z)) > 1.95) & (np.abs(np.asarray(z)) < 2.7) & (np.asarray(x) > 9.6) & ~I._near_lane(x, z)
    G.meadow(S, verge, H, box=(9.6, 34, -2.7, 2.7), n=3600, h=.34, seed=53, under=False)
    for kind, n, sd in (("poppy", 60, 1), ("daisy", 110, 2), ("blue", 60, 3)):
        G.flowers(S, G.sprinkle(verge, (9.6, 30, -2.7, 2.7), n, 80 + sd, .8), kind, H)
    for k, (x, z) in enumerate(((-9.6, 7.7), (-3.9, 7.5), (2.9, 7.55), (9.7, 7.6), (10.4, 2.05), (-12.9, 1.95))):
        fern(S, (x, float(H(x, z)), z), .55 + .08 * (k % 3), 90 + k)


def moor(S):
    green_mats(S)
    H = I.HB
    r = np.random.default_rng(5)
    groves = ((-38, -13.5, 4), (-22, -15, 5), (-7.5, -16.5, 4), (9, -13.2, 4), (24.5, -14.2, 5), (38, -15.5, 5), (52, -14, 4), (66, -15, 4), (-55, -15, 4))
    k = 0
    for gx, gz, n in groves:
        for i in range(n):
            x, z = gx + r.uniform(-4.2, 4.2), gz - r.uniform(-1.8, 5.0)
            if I._pool(x, z) < 1.15 or I._cut(x, z) > .05 or abs(x - I.BRIDGE) < 3.4:
                continue
            k += 1
            TR.street_tree(S, (x, float(H(x, z)) - .06, z), h=r.uniform(6.5, 11), seed=200 + k, kind=("maple", "oak", "maple")[k % 3])
    for x, z, h in ((-30, 14, 9), (-9, 21, 8.5), (28, 20, 10), (44, 18, 9), (-48, 17, 9.5)):
        TR.street_tree(S, (x, float(H(x, z)) - .06, z), h=h, seed=int(x + 300), kind="oak")
    TR.tree_wall(S, [(-90, -34), (-50, -37), (-14, -36)], h=9, seed=31, step=5)
    TR.tree_wall(S, [(8, -38), (40, -35), (92, -36)], h=9.5, seed=32, step=5)
    grow = lambda x, z: (np.abs(z) > 2.05) & (I._cut(x, z) < .1) & (I._pool(x, z) > 1.06) & (np.abs(np.asarray(x) - I.BRIDGE) > 2.6)
    G.meadow(S, grow, lambda x, z: H(x, z) - .02, box=(-46, 46, -8.5, 11.5), n=17000, h=.34, seed=61, mat="blade", under=False)
    seedheads(S, grow, H, (-46, 46, -7, 10), 900, .60, 62)
    for kind, n, sd in (("daisy", 420, 1), ("dandelion", 260, 2), ("clover", 300, 3), ("violet", 200, 4)):
        G.flowers(S, G.sprinkle(grow, (-46, 46, -8, 10), n, 70 + sd, .85), kind, H)
    for j in range(34):
        x, z = r.uniform(-45, 45), r.choice([-1, 1]) * r.uniform(2.9, 9)
        if grow(np.array([x]), np.array([z]))[0]:
            fern(S, (x, float(H(x, z)) - .02, z), r.uniform(.45, .8), 300 + j)
    for j in range(26):                                            # low bushes along the wall
        x, z = r.uniform(-58, 60), r.uniform(-20.6, -11)
        if grow(np.array([x]), np.array([z]))[0]:
            TR.shrub(S, (x, float(H(x, z)) - .05, z), r.uniform(.7, 1.5), 400 + j, (None, "white", "pink", None)[j % 4], dense=.5)


def seaside(S):
    green_mats(S)
    H = lambda x, z: B.H(x, z) - .03
    y = lambda x, z: float(H(np.array([x], float), np.array([z], float))[0])
    setts = [(-13.5, 3.42), (-2, 3.42), (9.6, 3.42)]                # a paved strip in front of the line, like at the other station
    G.cobbles(S, setts, 3.3, lambda x, z: np.full(np.broadcast(x, z).shape, -.047), seed=8)
    I.mats(S)
    I._ballast(S, -34, 1.0, n=1100, seed=9)
    r = np.random.default_rng(12)
    q = np.c_[r.uniform(-13, 9.4, 900), r.choice([-1, 1], 900) * r.uniform(1.52, 1.80, 900)]
    I.clumps(S, q[:, 0], q[:, 1], lambda x, z: np.asarray(x) * 0 - .02, .15, "blade", 24)
    TR.new_oak(S, (3.4, 0, 3.7), "oakS", h=11.0)
    for x, z, h, sd, kd in ((21.5, -4.6, 8.5, 1, "oak"), (24.5, 5.8, 10, 2, "maple"), (22.4, 11.0, 9.5, 3, "oak"), (27.5, 17.5, 10.5, 4, "oak"), (1.5, 25.5, 10.5, 5, "oak"), (8.6, 27.0, 11.5, 6, "maple"), (14.6, 24.0, 10.5, 7, "oak"),
                            (-9.5, 25.5, 10, 8, "maple"), (-20.5, 27, 10.5, 9, "oak"), (3.8, 33.5, 11, 10, "maple"), (-33, 13.5, 9.5, 11, "oak")):
        TR.street_tree(S, (x, y(x, z), z), h=h, seed=500 + sd, kind=kd)
    gr = lambda x, z: (B.yard(x, z) < .25)
    G.lawn(S, lambda x, z: gr(x, z) & (np.asarray(z) > 5), H, box=(-13, 3, 5, 11), n=11000, h=.24, seed=71, under=False)
    strip = lambda x, z: (np.asarray(z) > 5.02 + .10 * np.sin(np.asarray(x) * 2.1)) & (np.asarray(z) < 7.2) & ((np.asarray(x) < 4.7) | (np.asarray(x) > 7.4)) & ((np.asarray(z) < 6.4) | (np.asarray(x) < 3))
    G.lawn(S, strip, lambda x, z: H(x, z) + .035, box=(-13.5, 9.6, 4.9, 7.2), n=9000, h=.20, seed=73)      # grass right up to the paving
    seedheads(S, lambda x, z: gr(x, z) & (np.asarray(z) > 5.4), H, (-13, 14, 5.4, 9), 130, .48, 72)
    for k, (x, z) in enumerate(((4.4, 6.6), (7.9, 6.7), (3.3, 5.4), (9.0, 7.0), (-9.8, 6.6))):
        TR.shrub(S, (x, y(x, z), z), .42 + .07 * (k % 3), 520 + k, ("pink", "white", "violet", "red", "yellow")[k])
    for k, (x, z) in enumerate(((4.0, 7.4), (8.6, 6.2), (-1.8, 6.9), (-10.8, 6.0))):
        fern(S, (x, y(x, z), z), .55, 530 + k)
