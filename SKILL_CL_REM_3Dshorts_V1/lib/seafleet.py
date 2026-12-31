"""An old sea war, three places: galleydeck, foedeck, bayhills. Metres, y up, the water is y = 0.

galleydeck  a war galley h0 at the origin, bow to +x (deck y = wargalley.DECK, stern deck POOP), dressed with tower, screens, awning and stores, in the middle of its own anchored
            fleet own0..22 (red); the enemy fleet foe0..14 (blue) lies in the east, bows to -x; foe0 has a platform for its leaders
foedeck     the same kind of ship in blue with its fleet bl*, the red ships rd* on the left; throne, sword, pots p0..5, broken pots br0..5, snakes sn0..9, coiled ones ck0..3, letter lt, roll lr
bayhills    a path along a stony ridge with olives, cypresses, a dry wall; the red fleet waits in the bay far below; sticks with sacks st0..2
Moving parts that wait at y -60: pots p0..13, an open pot po with its lid pol, sack sk, rowing boat rb with the letter roll lr, bundles st0..2 (st0_s swings), lamps (night lanterns)
Looks: noon, seanight. How it was played: pots passed along a line of people, thrown in true curves (moveit.fly), oars pull together (wargalley.row), snakes follow a path (claypots.crawl).
A camera that travels sideways past the ships goes about 14 m in 1.75 s; the wake is a foam picture that fades out, never white strips.
"""
import math

import numpy as np

import calmpaint as PA
import claypots as PO
import galleydeck as SK
import oldharbour as HB
import outdoors as O
import props as P
import tex as T
import wargalley as G
from kit import Mesh, box, cyl, ground, lathe, many, sheet, sphere, tube

DK = G.DECK
# the enemy: three rows, wide of each other, so that sails fill the picture behind the first ship
FOES = [(50, -3), (60, 12), (63, -17), (76, 4), (80, 24), (82, -30), (92, -11), (96, 14), (99, 36), (101, -44), (112, 2), (114, 24), (116, -24), (118, 48), (120, -58)]
# the own ships: (x, z, turn). Bows towards us on the far side, astern in our wake, two on the near side
OWN = [(-15, -20, -84), (-4.6, -22, -95), (5.6, -20.5, -88), (16, -23, -80), (-26, -24, -100), (27, -30, -92),
       (-10, -44, -90), (1.5, -47, -86), (13, -45, -96), (-22, -48, -92), (25, -50, -84), (-34, -46, -90), (7, -68, -90), (-6, -70, -90), (-19, -69, -90), (20, -71, -90),
       (-36, -5, 4), (-38, 9, -5), (-60, 1, 0), (-62, 16, 0), (-61, -15, 3), (-9, 52, 88), (12, 55, 95)]


def deck_h(x, z):
    """the ground people stand on"""
    if -13 <= x <= 12.4 and abs(z) <= float(G.half(x)): return G.POOP if x < G.XP else G.DECK
    return 0.0


def sea(S):
    S.mat("sea", "#ffffff", T.get(S.texdir, "sea_v2", PA.sea), 15, .42, flow=(-.004, .009))
    S.add(ground(900, 900, 1), "sea", shadow=False)


def rackpots(S):
    """the pots already on deck: two long racks along the far rail"""
    q = [(-5.0 + .56 * i, G.DECK + .10, -1.45 - .50 * j, (i * 83 + j * 47) % 360) for i in range(11) for j in range(2) if not (3 < i < 6 and j == 0)]
    q += [(3.0 + .56 * i, G.DECK + .10, -1.45 - .50 * j, (i * 59 + j * 31) % 360) for i in range(6) for j in range(2)]
    PO.heap(S, q, node="stacks")
    b = lambda *a, ink=.012: S.add(*a, node="stacks", ink=ink, edge=0, keep_ink=True)
    b(box(3.6, .10, 1.15, .02), "gl_beam", (4.4, G.DECK, -1.72))
    b(box(3.6, .10, .10, .02), "gl_oar", (4.4, G.DECK + .42, -1.13))
    for x in (2.7, 4.4, 6.1): b(box(.12, .56, .12, .02), "gl_beam", (x, G.DECK, -1.13))
    b(box(6.2, .10, 1.15, .02), "gl_beam", (-2.2, G.DECK, -1.72))
    b(box(6.2, .10, .10, .02), "gl_oar", (-2.2, G.DECK + .42, -1.13))
    for x in (-5.2, -3.1, -1.1, .8): b(box(.12, .56, .12, .02), "gl_beam", (x, G.DECK, -1.13))


def galleydeck(S):
    O._base(S, ("noon", "seanight"), (-300, 300, .6, 90, -200, 200))
    S.mat("sky_noon", "#ffffff", T.get(S.texdir, "sky_v2", PA.sky), 1.0, kind="sky")
    sea(S)
    G.galley(S, "h0", "red")
    SK.dress(S, "h0")
    S.node("stacks")
    rackpots(S)
    for k, (x, z, y) in enumerate(OWN):
        G.galley(S, f"own{k}", "red", (x, 0, z), (0, y, 0), full=False, crew=10 if k < 8 else 0, seed=20 + k, wake=False, oars=False)
    for k, (x, z) in enumerate(FOES):
        G.galley(S, f"foe{k}", "blue", (x, 0, z), (0, 180 + (k * 37 % 9) - 4, 0), full=False, crew=18 if 0 < k < 6 else 0, seed=40 + k, fore=k > 0)
    S.add(box(3.4, .95, 2.3, .03), "gl_plank", (9.3, G.DECK, 0), node="foe0", ink=.014, edge=0, keep_ink=True)      # the platform of the leaders on the first enemy ship
    S.add(box(3.6, .14, 2.5, .03), "gl_gold", (9.3, G.DECK + .84, 0), node="foe0")
    for k in range(14):
        PO.pot(S, f"p{k}", (0, -60, 0))
    PO.pot(S, "po", (0, -60, 0), lidnode="pol"); sack(S, "sk")      # the open pot of the night and the sack it is filled from
    rowboat(S); PO.roll(S, "lr", parent="rb")
    for k in range(3): bundle(S, f"st{k}")
    N = near(S, S.node("lamps", (0, -60, 0)))                   # the night lanterns: two poles at the far rail and one on a rope, parked by day
    for x, y, z in ((2.55, 1.95, -1.05), (6.05, 1.95, -1.05), (-1.6, 1.95, -1.05)):
        N(tube([(x, 0, z), (x, y + .55, z), (x + .30, y + .62, z + .05)], .035, 7), "gl_beam", ink=.008)
        N(lathe([(.001, 0), (.11, .01), (.14, .06), (.14, .30), (.06, .40), (.001, .42)], 10), "lamp_on", (x + .30, y, z + .05), ink=.008, shadow=False)
        N(cyl(.15, .05, .12, 10), "gl_iron", (x + .30, y - .03, z + .05), ink=.006)
        N(cyl(.16, .09, .03, 10), "gl_iron", (x + .30, y + .36, z + .05), ink=.006)
        S.lamp((x + .30, G.DECK + y + .15, z + .75), "#ffb45e", 9.0, 7.5, ("seanight",))
    S.mat("hl_far", "#9cc3dd", rough=1)
    S.mat("hl_mid", "#7fae9a", rough=1)
    O.hills(S, "a", "hl_far", 5, 210, 330, 44, (-180, 180), -2, sharp=.7)
    O.hills(S, "b", "hl_mid", 8, 150, 210, 17, (-180, 180), -2)
    S.land = deck_h


def smooth(q):
    q = np.clip(q, 0, 1)
    return q * q * (3 - 2 * q)


def near(S, node):
    return lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), ink=.010, **k: S.add(m, mat, at, rot, ink=ink, edge=0, keep_ink=ink > 0, node=k.pop("node", node), **k)


def bundle(S, node):
    """a peeled stick, 1.5 m along x from the hands (0) to its tip, and a hide sack tied to the tip: <node>_s swings about its knot"""
    PO.mats(S)
    S.node(node, (0, -60, 0))
    A = near(S, node)
    x = np.linspace(-.55, 1.0, 9)
    A(tube(np.stack([x, .025 * np.sin(x * 5), .012 * np.cos(x * 7)], 1), [.030, .031, .030, .028, .029, .026, .025, .022, .018], 8), "gl_oar", ink=.008)
    S.node(f"{node}_s", (.93, 0, 0), parent=node)
    sack_(S, f"{node}_s")


def sack(S, node):
    S.node(node, (0, -60, 0))
    sack_(S, node)


def sack_(S, node):
    B = near(S, node)
    q = [(.001, -.74), (.12, -.73), (.21, -.64), (.245, -.50), (.215, -.34), (.13, -.20), (.055, -.12), (.050, -.08), (.095, .0), (.075, .02)]
    m = lathe(q, 22)
    a = np.arctan2(m.v[:, 2], m.v[:, 0])
    m.v = m.v * (1 + .045 * np.sin(a * 5 + m.v[:, 1] * 9)[:, None] * [1, 0, 1])
    B(m, "gl_hide", ink=.013)
    B(tube([(math.cos(t) * .060, -.10, math.sin(t) * .060) for t in np.linspace(0, 6.283, 15)], .017, 6, caps=False), "gl_rope", ink=.005)
    for k in (-1, 1): B(tube([(0, -.10, .05), (k * .05, -.16, .09), (k * .07, -.25, .12)], .010, 5), "gl_rope", ink=.004)
    B(box(.13, .11, .012, .004), "pt_rope", (.03, -.50, .235), (6, 5, 9), ink=.005)               # a sewn patch


def rowboat(S, node="rb"):
    S.node(node, (0, -60, 0))
    P.boat(S, (0, 0, 0), 4.3, 0, "gl_oar", node=node, oars=True, trim="gl_beam")
    A = near(S, node)
    t = np.linspace(0, 1, 12)
    for sg in (-1, 1):                                             # water parting at the bow, a wake that opens
        t = np.linspace(0, 1, 30)
        m = G._strip([np.stack([2.25 - 5.4 * t, 0 * t + .30, sg * (.06 + 1.25 * t ** .8 + w * (.16 + .55 * t))], 1) for w in (0, .25, .5, .75, 1)], t * 2.2)
        m.uv[:, 1] = np.concatenate([(1 - t) ** .6 * (.90 - .46 * abs(w - .3)) for w in (0, .25, .5, .75, 1)])
        S.add(m, "gl_wash", node=node, shadow=False)


def throne(S, node="throne"):
    S.node(node, (0, -60, 0))
    A = near(S, node)
    A(box(2.3, .16, 1.5, .03), "gl_gold", ink=.014)
    A(box(2.05, .16, 1.3, .03), "gl_purple", (0, .16, -.05), ink=.014)
    A(box(.92, .42, .72, .04), "gl_gold", (0, .32, -.18), ink=.014)
    A(box(.84, .10, .66, .04), "gl_purple", (0, .73, -.15), ink=.010)
    A(box(1.0, 1.75, .14, .05), "gl_gold", (0, .32, -.58), ink=.016)
    A(box(.76, 1.30, .05, .03), "gl_purple", (0, .62, -.49), ink=.010)
    for s in (-1, 1):
        A(box(.13, .52, .70, .03), "gl_gold", (s * .50, .32, -.18), ink=.012)
        A(sphere(.10, 12, 8), "gl_gold", (s * .50, .90, .15), ink=.010)
        A(sphere(.13, 12, 8), "gl_gold", (s * .46, 2.14, -.58), ink=.012)
    A(PO_star(.23), "gl_white", (0, 1.62, -.44), ink=.006)


def PO_star(r, d=.05, n=8):
    from kit import extrude
    a = np.arange(2 * n) * math.pi / n
    return extrude([(math.sin(t) * r * (1 if k % 2 == 0 else .42), math.cos(t) * r * (1 if k % 2 == 0 else .42)) for k, t in enumerate(a)], d)


def sword(S, node="swd"):
    S.node(node, (0, -60, 0))
    A = near(S, node)
    A(tube([(0, -.10, 0), (0, .10, 0)], .024, 8), "gl_beam", ink=.006)
    A(sphere(.042, 10, 8), "gl_gold", (0, -.13, 0), ink=.007)
    A(box(.24, .05, .07, .015), "gl_gold", (0, .10, 0), ink=.007)
    from kit import extrude
    A(extrude([(-.048, 0), (.048, 0), (.062, .40), (0, .72), (-.062, .40)], .022), "gl_iron_l", (0, .15, 0), ink=.009)
    A(box(.014, .50, .030, .004), "gl_white", (0, .17, 0), ink=0)


def sherds(seed):
    """the resting places of the pieces pots.broken(parts=True) makes, in the same order of random numbers"""
    r, o = np.random.default_rng(seed), []
    for k in range(5):
        a = k * 1.256 + r.uniform(-.3, .3); d = r.uniform(.40, .66); r.uniform(.8, 1.25); r.uniform(-9, 9)
        o.append((math.cos(a) * d, .055, math.sin(a) * d))
    return o


def recolour(S, a, b, fn):
    add = S.add
    S.add = lambda m, mat, *q, **k: add(m, mat.replace(a, b), *q, **k)
    try: fn()
    finally: del S.add


# the red ships lie to the left, the blue fleet stands behind
BLUE = [(-6, -20, -84), (4.6, -22, -95), (14.6, -20.5, -88), (25, -23, -80), (35, -27, -92), (-2, -44, -86), (9, -47, -96), (20, -45, -90), (31, -50, -84), (44, -40, -92), (2, -68, -90), (15, -70, -90), (28, -71, -90), (39, 5, 184), (52, -10, 178)]
RED = [(-20, -23, -70), (-31, -31, -62), (-15, -45, -84), (-29, -58, -76), (-36, -6, 6), (-46, -20, 10), (-58, 6, 0)]


def foedeck(S):
    O._base(S, ("noon",), (-300, 300, .6, 90, -200, 200))
    S.mat("sky_noon", "#ffffff", T.get(S.texdir, "sky_v2", PA.sky), 1.0, kind="sky")
    sea(S)
    G.galley(S, "h0", "blue")
    recolour(S, "_red", "_blue", lambda: SK.dress(S, "h0"))
    for k, (x, z, y) in enumerate(BLUE): G.galley(S, f"bl{k}", "blue", (x, 0, z), (0, y, 0), full=False, crew=10 if k < 6 else 0, seed=60 + k, wake=False, oars=False)
    for k, (x, z, y) in enumerate(RED): G.galley(S, f"rd{k}", "red", (x, 0, z), (0, y, 0), full=False, crew=10 if k < 3 else 0, seed=80 + k, wake=False, oars=False)
    PO.mats(S)
    S.mat("gl_iron_l", "#c9d3de", rough=.35)
    inked(S, lambda: things(S))
    O_hills(S)
    S.land = deck_h


def inked(S, fn):
    """near things keep their dark line in this look"""
    add = S.add
    S.add = lambda m, mat, *q, **k: add(m, mat, *q, **{**k, "keep_ink": k.get("ink", 0) > 0, "edge": 0})
    try: fn()
    finally: S.__dict__.pop("add", None) if "add" in S.__dict__ else None


def things(S):
    throne(S); sword(S)
    for k in range(6): PO.pot(S, f"p{k}", (0, -60, 0))
    for k in range(6): PO.broken(S, f"br{k}", (0, -60, 0), seed=3 + k, parts=True)
    for k in range(10): PO.snake(S, f"sn{k}")
    for k in range(4):
        S.node(f"ck{k}", (0, -60, 0))
        PO.coiled(S, (0, 0, 0), yaw=k * 80, seed=4 + k, size=1.0, node=f"ck{k}")
    PO.letter(S, "lt"); PO.roll(S, "lr")
    S.node("cr0", (0, -60, 0)); SK.crate(near(S, "cr0"), 0, 0, 0, .95, .62, 0, "cr0")
    S.node("cr1", (0, -60, 0)); SK.crate(near(S, "cr1"), 0, 0, 0, .8, .55, 0, "cr1")


def O_hills(S, y=-2):
    S.mat("hl_far", "#9cc3dd", rough=1); S.mat("hl_mid", "#7fae9a", rough=1)
    O.hills(S, "a", "hl_far", 5, 210, 330, 44, (-180, 180), y, sharp=.7)
    O.hills(S, "b", "hl_mid", 8, 150, 210, 17, (-180, 180), y)


# ---------------------------------------------------------------- the hills
def hill_h(x, z):
    """a path along a ridge: rocks climb on the left, on the right the ground drops away to the bay"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    d = np.clip(-1.35 - z, 0, None)
    b = smooth((1.5 - x) / (8.0 + 1.3 * d) + .02 * d)
    up = 1.15 * smooth(d / 1.3) + 3.2 * smooth(d / 11)
    dn = -.10 * d - .42 * np.clip(d - 1.6, 0, None)
    h = b * up + (1 - b) * dn
    h = h + .22 * np.sin(x * 1.3 + z * .9) * np.clip(d / 3, 0, 1) + .5 * np.sin(x * .33 + z * .27) * np.clip(d / 9, 0, 1)
    f = np.clip(z - 2.3, 0, None)
    h = h - .30 * f
    h = np.clip(h, -19, 13)
    return float(h) if h.ndim == 0 else h


def bayhills(S):
    O._base(S, ("noon",), (-300, 300, .6, 90, -200, 200))
    S.mat("sky_noon", "#ffffff", T.get(S.texdir, "sky_v2", PA.sky), 1.0, kind="sky")
    HB.mats(S); G.mats(S); PO.mats(S)
    S.mat("sea", "#ffffff", T.get(S.texdir, "sea_v2", PA.sea), 15, .42, flow=(-.004, .009))
    S.add(ground(900, 900, 1), "sea", (0, -14, 0), shadow=False)
    A = near(S, S.node("land"))
    r = np.random.default_rng(12)
    for x0, x1, z0, z1, n, m in ((-26, 30, -3.4, 7, 150, 40), (-60, 70, -60, -3.3, 110, 62)):
        X, Z = np.meshgrid(np.linspace(x0, x1, n), np.linspace(z0, z1, m))
        g = sheet(np.stack([X, hill_h(X, Z) - (.02 if z1 < 0 else 0), Z], 2)).outward((0, -9999, 0))
        g.uv = g.v[:, [0, 2]]
        A(g, "hb_dry", ink=0, shadow=False)
    # the trodden path: soil with a ragged edge
    x = np.linspace(-24, 28, 160)
    e0, e1 = -.95 + .16 * np.sin(x * 1.9) + .08 * np.sin(x * 5.1), 1.55 + .20 * np.sin(x * 1.4 + 1) + .09 * np.sin(x * 4.3)
    g = sheet(np.array([np.stack([x, 0 * x + .012, e0 + (e1 - e0) * k], 1) for k in (0, .33, .66, 1)])).outward((0, -99, 0))
    g.uv = g.v[:, [0, 2]]
    A(g, "hb_soil", ink=0, shadow=False)
    # rocks: big ones in the bank, small ones along the path, dark cracks between them
    S.mat("hs_rock", "#ffffff", T.get(S.texdir, "hs_rock", T.blotch, "#c9b193", "#93775e", "#ecdcc0", 1024, 5, 71, 60, "#6b5344"), 2.4, .95, bump=.5)
    def rock(x, z, s, sq=.72, seed=1, sink=.25, ink=.014, mat="hs_rock"):
        q = np.random.default_rng(seed)
        m = sphere(1, 9, 6, sq)
        u, inv = np.unique(np.round(m.v, 3), axis=0, return_inverse=True)
        A(Mesh((m.v + q.normal(0, .11, (len(u), 3))[inv.ravel()]) * s, m.i).flat(), mat, (x, hill_h(x, z) + s * (sq - sink) * .5, z), (0, q.uniform(0, 360), 0), ink=ink)
    for k in range(26): rock(-13 + k * .72 + r.uniform(-.2, .2), -2.0 - r.uniform(0, .9), r.uniform(.42, 1.05), seed=k) if -13 + k * .72 < 3.4 else None
    for k in range(20): rock(r.uniform(-15, 0), -3.8 - r.uniform(0, 5), r.uniform(.7, 1.9), seed=60 + k)
    for k in range(60): rock(r.uniform(-12, 14), r.choice([-1.12, 1.75]) + r.uniform(-.2, .25), r.uniform(.07, .24), seed=100 + k, ink=.008)
    for k in range(12): rock(r.uniform(3, 15), -2.1 - r.uniform(0, 2), r.uniform(.25, .7), seed=200 + k)
    # grass, thyme, flowers
    n0, S.into = S.into, "land"
    sp = [(a, hill_h(a, b), b) for a, b in [(r.uniform(-14, 15), r.uniform(-5.5, -1.05)) for _ in range(420)] + [(r.uniform(-13, 14), r.uniform(1.65, 3.6)) for _ in range(300)]]
    P.tufts(S, sp, .34, ("leaf_light", "hb_olive", "hb_olive_l"), 4, 8)
    for k in range(22):
        a, b = r.uniform(-13, 14), r.uniform(-4.5, -1.7)
        P.bush(S, (a, hill_h(a, b) - .05, b), r.uniform(.28, .55), seed=k, flowers=("cloth_gold", "gl_purple", None)[k % 3])
    # olives on the bank and below the edge
    sph = sphere(1, 10, 8, .8); sph.v = sph.v * (1 + .10 * np.sin(sph.v[:, [0]] * 9 + 1) * np.sin(sph.v[:, [2]] * 8))
    L1, L2 = [], []
    for k, (a, b, h) in enumerate(((-11, -5, 4.2), (-7.6, -4.6, 3.6), (-4.2, -5.8, 4.4), (-1.0, -5.0, 3.2), (-13, -9, 5), (-6, -10, 5), (5.4, -4.4, 3.4), (10.6, -5.2, 3.8), (14, -4, 3.2), (-2.2, -11, 5), (8, -10, 4), (17, -9, 4))):
        y = hill_h(a, b)
        A(tube([(a, y - .1, b), (a + .12 * h, y + h * .22, b), (a - .05 * h, y + h * .42, b + .04 * h), (a + .10 * h, y + h * .62, b)], [h * .075, h * .055, h * .045, h * .03], 8), "bark", ink=.014)
        for _ in range(11):
            t, q = r.uniform(0, 6.28), r.uniform(.05, .34) * h
            c = (a + math.cos(t) * q, y + h * r.uniform(.56, .92), b + math.sin(t) * q)
            L1.append((c, (r.uniform(0, 90), r.uniform(0, 360), 0), h * r.uniform(.12, .19))); L2.append(((c[0] - .05 * h, c[1] + .07 * h, c[2] + .05 * h), (0, 0, 0), h * r.uniform(.08, .12)))
            P.leaves(S, c, h * .19, 60, ("hb_olive", "hb_olive_l", "leaf"), h * .035, seed=k * 13 + len(L1))
    A(many(sph, L1), "hb_olive", ink=.022); A(many(sph, L2), "hb_olive_l", ink=0)
    c = lathe([(.001, 0), (.10, .02), (.20, .12), (.25, .30), (.21, .55), (.12, .80), (.001, 1.0)], 16)
    c.v = c.v * (1 + .10 * np.sin(c.v[:, [1]] * 40 + np.arctan2(c.v[:, [2]], c.v[:, [0]]) * 3) * [1, 0, 1])
    pl = [((a, hill_h(a, b) - .1, b), (0, a * 40, 0), h) for a, b, h in ((-9.4, -7, 6.5), (-8.5, -7.6, 5.4), (-3, -8.4, 7), (1.8, -7.5, 5), (12.5, -8, 6), (6.9, -8, 5.2), (-14.5, -6, 7))]
    A(many(Mesh(c.v * [.86, .97, .86], c.i), pl), "hb_cyp", ink=.03)
    fl = lathe([(.001, 0), (.075, .05), (.095, .13), (.06, .24), (.001, .36)], 7)                       # a cypress is a bundle of flames, dark below, light at the tips
    for m_, sh, k_ in (("hb_cyp", 1.0, 150), ("hb_cyp_l", .80, 110), ("hb_olive", .52, 40)):
        P_, U_, S_ = [], [], []
        for (a, y, b), _, h in pl:
            u = r.uniform(.02, .93, k_); t = r.uniform(0, 6.283, k_)
            R_ = np.interp(u, [0, .02, .12, .30, .55, .80, 1], [0, .10, .20, .25, .21, .12, 0]) * h
            P_.append(np.stack([a + np.cos(t) * R_ * .92, y + u * h, b + np.sin(t) * R_ * .92], 1)); U_.append(np.stack([np.cos(t) * .28, np.ones(k_), np.sin(t) * .28], 1)); S_.append(h * .30 * sh * r.uniform(.7, 1.15, k_))
        S.scatter(fl, m_, np.vstack(P_), up=np.vstack(U_), scale=np.concatenate(S_), color=r.uniform(.8, 1.2, (len(np.concatenate(S_)), 1)), node="land")
    S.into = n0
    # a dry stone wall and an old pot by the path
    q = [(3.2 + i * .42 + (j % 2) * .2, .02 + j * .24, -1.55 + r.uniform(-.04, .04)) for j in range(3) for i in range(13 - j)]
    for i, p in enumerate(q): A(box(.42, .25, .40, .07), "hs_rock", p, (0, r.uniform(-7, 7), r.uniform(-3, 3)), ink=.010)
    # the bay: the red fleet waits far below
    for k, (a, b, y) in enumerate(((13, -46, -70), (24, -50, -84), (35, -47, -95), (18, -66, -80), (30, -70, -90), (43, -66, -98), (6, -60, -80), (52, -52, -100), (-6, -76, -75))): G.galley(S, f"own{k}", "red", (a, -14, b), (0, y, 0), full=False, crew=0, seed=20 + k, wake=False, oars=False)
    for k in range(3): bundle(S, f"st{k}")
    O_hills(S, -16)
    S.land = hill_h
