"""Ready places in and around a small town. Every place is built from groundwork.py, trees.py, houses.py and wheels.py: read one of them to see how a rich place is put together.

corner       a street corner today: a tall old tree on a round plot with stone posts and a chain, asphalt that turns into stone setts, coloured houses, parked cars
oldcorner    the same corner in the days of the first cars: a wide old tree, a clay road, wooden houses, a mule cart
emptycorner  the same corner a generation later: the round plot stands empty; a loaded lorry, old cars waiting to be driven in
porchevening the same corner on an evening, seen from a porch across the street
hilltop      a grassy hill with one huge old tree, a cart track, a stump, woods and hills far away
garden       a garden behind a wooden house: gate, washing line, vegetable beds, pump, shed, a small tree in the middle
recordroom   a room full of drawers with a desk, a green lamp and a huge book

The three corners share one layout (towncorner.py), so a picture of one time can blend into the same picture of another ("blend" + "same_cam").

SETTINGS (plan.json: "setup": {"corner": {...}})
  "without": ["tree", ...]   leaves things out. corner: tree plot stone barrow cars wires flowers; oldcorner: tree plot stone cart cars wires flowers acorns;
                             emptycorner: plot stone lorry cars wires flowers; porchevening: tree plot stone wires; hilltop: tree stump felled acorns track;
                             garden: tree washing beds shed gate flowers; recordroom: plant
  "lines": ["TEXT", ...]     words cut into the stone slab of the corners (up to nine short lines); without it the slab has worn marks that spell nothing
  "car": "#d8281e"           corner: colour of the open car
  "grow": true               corner, emptycorner: also builds `sapling` and `youngoak`, far below the ground, for a shot in which a tree grows (trees.growth())
  "ribbon": true             a red ribbon on the small tree (part `ribbon`), so that it is known again
  "snow": true               oldcorner, emptycorner: fresh snow on ground and roofs (part `snow`); goes with the look "frostday"
  "ice": true                oldcorner, porchevening: ice and icicles on the low limbs of the old tree (parts oldoak_ice, oldoak_ice2); "snow" brings it too
  "frost", "weeds", "creeper": true   emptycorner: rime on the soil, tall weeds on the plot, a creeper on one post; each grows by its scale: [1, 0.001, 1] to 1
  "roadwork": true           oldcorner: grass strips gr0 to gr13 lie over the road strips rd0 to rd13 (viewer to back), for a shot in which the road is laid piece by piece:
                             move rd<i> up from [0, -0.17, 0] to [0, 0, 0] and then gr<i> down to [0, -0.6, 0]
  "ring": true               hilltop: a circle of 28 pieces of dug earth er0 to er27 round the tree with 14 pieces of grass hg0 to hg13 over it, for somebody who draws a line on the ground
  "paper": true              hilltop: a sealed paper lies on the stump (part `paper`)
  "season": "autumn"         autumn or winter colours of leaves and grass in every outdoor place (bare trees: hide their leaf parts, see trees.py)

MOVING PARTS (nose of every vehicle = its own +x; sizes, seats and wheels: wheels.py)
  corner       newoak (tree) and newoak_leaves, car (open car), bluecar (waits below the ground), barrow, ring with its posts ring_p0..7 and chains ring_c0..7, stone, mulch
  oldcorner    oldoak with oldoak_a, _b, _c (leaves) and oldoak_limb (a limb that can break off), rd0..13, cart (mule cart), oldcar (waits below), ho0..ho4 (houses), wires, acorn_drop
  emptycorner  ring, lorry (with a log), opencar, sedan, coupe (all three wait below), ho0..ho4, wires
  porchevening oldoak (falls: turn it about its foot), porchlamp, rocker
  hilltop      oldoak, felled (another tree, far left: turn it to let it fall), woods, copse
  garden       gate (turn it 0 to 96 degrees to open), washing (swing), sapling
  recordroom   drawer, book, potoak: see houses.record_room
  Parts that wait lie 80 m below the ground: a node key with "pos" brings them into the picture.
"""
import math

import numpy as np

import towncorner as Q
import groundwork as G
import houses as HO
import tex as T
import outdoors as O
import trees as TR
import wheels as WH
from towncorner import H, R

AWAY = (0, -80, 0)


def _no(S, what):
    """is this thing left out by the setting "without"?"""
    return what in S.opt.get("without", ())


def _ice(S):
    """ice on the low limbs of the old tree, only when the place is asked for it"""
    return bool(S.opt.get("ice") or S.opt.get("snow"))


def _season(S):
    """autumn or winter colours for leaves, grass and flowers"""
    k = S.opt.get("season")
    for m, c in {**TR.PAINT.get(k, {}), **G.PAINT.get(k, {})}.items():
        if m in S.mats:
            S.mats[m]["color"] = c


# ------------------------------------------------------------------ parts the corners share
STRIPS = 14                                                       # pieces of the clay road, viewer to back
KR = Q.KERB_R - .16
POSTS = [Q.R * np.array([math.cos(math.radians(22.5 + 45 * i)), math.sin(math.radians(22.5 + 45 * i))]) for i in range(8)]
HOUSE_AT = [((5.4, 0, -22.5), -8), ((-10.4, .3, -21.5), 16), ((12.6, .28, -3.5), -66), ((-17.0, .75, 2.5), 72), ((-2.3, -.3, -38), 0)]


def _mats(S):
    G.mats(S), TR.mats(S), WH.mats(S), HO.mats(S)


def _ground(S, grass, seed=1, n=46000, flowers=True, road=None, bare=()):
    """turf, thick grass near the viewer, thinner far away, drifts of flowers. grass(x, z) = where it grows"""
    G.terrain(S, lambda x, z: H(x, z) - .06 * ~grass(x, z), -48, 48, -54, 46)
    G.terrain(S, lambda x, z: H(x, z) - .40, -130, 130, -100, -36, step=4)      # no stripe of sky between the gardens and the far town
    near = lambda x, z: (np.abs(x) < 12) & (z > -10)
    G.lawn(S, lambda x, z: grass(x, z) & near(x, z), H, box=(-12, 12, -10, 15), n=n, seed=seed, posts=POSTS, focus=(-1, 14))
    G.lawn(S, lambda x, z: grass(x, z) & ~near(x, z), H, box=(-26, 26, -34, 13), n=int(n * .40), h=.32, seed=seed + 1)
    if flowers and not _no(S, "flowers"):
        for kind, k, sd in (("daisy", 230, 1), ("dandelion", 110, 2), ("violet", 90, 3), ("clover", 150, 4)):
            q = G.sprinkle(grass, (-11.5, 11.5, -9, 14), k, seed + sd, .85)
            for x, z, rad in bare:                                # no flower in front of somebody who stands there
                q = q[np.hypot(q[:, 0] - x, q[:, 1] - z) > rad]
            G.flowers(S, q, kind, H)


def _far(S, seed=3):
    HO.far_town(S, z=-66)
    TR.tree_wall(S, [(-46, -31), (-31, -36), (-17, -35)], h=11, seed=seed)
    TR.tree_wall(S, [(15, -36), (29, -34), (46, -29)], h=12, seed=seed + 1)
    TR.tree_wall(S, [(-24, 14), (-23, -4), (-26, -21)], h=12, seed=seed + 2)
    TR.tree_wall(S, [(22, 14), (23, 0), (24, -19)], h=11, seed=seed + 3)


def _plot(S):
    if not _no(S, "plot"):
        G.bare_soil(S, (0, 0, 0), Q.KERB_R - .02, "soil")
        G.ring(S, (0, 0, 0), R)
    if not _no(S, "stone"):
        G.tablet(S, (1.45, 0, 1.30), 28, node="stone", lines=S.opt.get("lines"))


def _snow(S, node="snow"):
    """a hand of fresh snow over gardens and verges; the wheel ruts and the soil round the tree stay bare, grass tips look out"""
    S.node(node, (0, 0, 0))
    def top(x, z):
        f = G.vn(x, z, 1.1, 701) * .6 + G.vn(x, z, .34, 702) * .4 - .5
        y = .100 + .10 * f
        d = np.abs(x - Q.lane_x(z))
        rut = np.exp(-((d - .72) / .30) ** 2)
        y = np.where(Q.on_road(x, z) | Q.on_lane(x, z), .045 + .12 * f - .20 * rut, y)
        return H(x, z) + np.where(np.hypot(x, z) < Q.KERB_R + .06, -.20, y)
    G.terrain(S, top, -24, 24, -30, 18, mat="frost", step=.22, node=node)
    for m in S.roofsnow or ():
        m.uv = m.v[:, [0, 2]] * .8
        S.add(m, "frost", node=node, shadow=False)
    S.roofsnow = None


def _acorns(S, n=26, seed=5):
    r = np.random.default_rng(seed)
    a, d = r.uniform(0, 6.283, n), r.uniform(1.6, 4.2, n)
    TR.acorn_scatter(S, [(float(q * math.cos(b)), float(q * math.sin(b))) for q, b in zip(d, a)])


def _worn_road(S):
    """mended patches, cracks with weeds and fallen leaves on the asphalt, so that the empty road in front has something to look at"""
    def top(x, z, u=None):
        a, b = Q.edge(z, -1), Q.edge(z, 1)
        q = np.clip((np.asarray(x) - a) / (b - a), 0, 1)
        return H(x, z) + .04 + .05 * (1 - (2 * q - 1) ** 2)
    ins = lambda x, z: (np.asarray(x) > Q.edge(z, -1) + .12) & (np.asarray(x) < Q.edge(z, 1) - .12) & (np.asarray(z) < 6.6)
    mid = [(float((Q.edge(z, -1) + Q.edge(z, 1)) / 2), float(z)) for z in np.linspace(6.5, -10.5, 40)]
    G.wear(S, mid, 6.0, top, seed=7, patches=.30, cracks=1.5, stains=False, inside=ins)
    r = np.random.default_rng(12)
    x, z = r.uniform(-7, 5, 2600), r.uniform(-9, 6.55, 2600)
    k = ins(x, z) & (r.random(2600) < np.clip(G.vn(x, z, 1.7, 4) * 1.7 - .75, .03, .5))
    x, z = x[k], z[k]
    G._leaves(S, x, top(x, z) + .012, z, r, .17, None, tilt=9)


def corner(S):
    """a street corner today with a tall old tree on a round plot (looks clearday, day)"""
    O._base(S, ("clearday", "day"), [-40, 40, .15, 60, -50, 44])
    S.land = "towncorner.street_y"
    _mats(S)
    _ground(S, Q.turf, 11)
    Q.road_sheet(S, "asphalt", y=.04, z1=7.0)
    _worn_road(S)
    G.cobbles(S, [(-.45, 6.8), (-.45, 12), (-.45, 26)], 7.9, H)
    G.kerb(S, Q.side_line(-1, 26, -11.0), H, side=-1)
    G.kerb(S, Q.side_line(1, 26, 6.8), H, side=1)
    G.kerb(S, Q.side_line(1, -5.8, -11.0, n=24), H, side=1)
    G.kerb(S, Q.arc(Q.KERB_R, 0, 360, 72), H, side=1, grass=.5)
    G.leaves_along(S, Q.side_line(1, 24, 7.0), H, 260, side=-1)
    _plot(S)
    if not _no(S, "plot"):
        G.mulch(S, (0, 0, 0), KR - .2, node="mulch")
    if not _no(S, "tree"):
        TR.new_oak(S, (0, 0, 0))
    _growing(S)
    for f, (at, yaw) in zip((HO.house_white, HO.house_cape, HO.house_yellow, None, HO.house_blue), HOUSE_AT):
        if f:
            f(S, at, yaw)
        else:
            HO.house_old(S, at, yaw, kind=3, name="h3")
    _far(S)
    TR.ivy_bank(S, (-7.7, 17), (-7.7, 6.0), 1.0)
    for at, h, sd, kind in (((-9.8, .75, 9.0), 9, 2, "maple"), ((-9.4, .75, -6.6), 10, 3, "oak"), ((7.6, .28, 7.6), 5.2, 4, "myrtle"), ((9.0, .28, 12.5), 5.0, 5, "myrtle"), ((9.4, .28, -12.5), 9, 6, "magnolia"),
                            ((-6.4, .2, -19.5), 9, 7, "maple"), ((1.0, 0, -19.5), 4.6, 8, "myrtle")):
        TR.street_tree(S, at, h=h, seed=sd, kind=kind)
    TR.hedge(S, (4.9, 1.2), (6.0, 9.0), .9, .8)
    if not _no(S, "wires"):
        HO.pole_line(S, [(-7.0, 30), (-6.9, 12), (-6.7, -8.6), (-7.6, -26)], h=8.5)
        HO.pole_line(S, [(-34, -10.4), (-14, -10.4), (7.4, -10.4), (26, -10.4)], h=8.0)
    HO.stop_sign(S, (float(Q.edge(-9.6, 1)) + 2.1, 0, -9.6), -4)
    HO.mailbox(S, (4.6, .1, 10.8), -90)
    HO.bins(S, (8.6, .28, 1.4), -70, kind="new")
    if not _no(S, "cars"):
        WH.closed_car(S, (13.5, 0, -14.9), 0, None, "wagon", "#e8e2d2")
        WH.closed_car(S, (-13, .5, -12.9), 180, None, "hatch", "#e9b23a")
        WH.open_car(S, (-4.2, 0, -2.6), -92, "car", "today", S.opt.get("car", "#d8281e"))
        WH.closed_car(S, (-3.9, -80, -4), -90, "bluecar", "hatch", "#2f7fd0")
    if not _no(S, "barrow"):
        WH.wheelbarrow(S, (2.95, 0, 3.75), 40, "barrow")
    _spots(S, Q.street_y)
    _season(S)


def _spots(S, y):
    for n, x, z, yaw in (("plot", .4, 3.6, 0), ("street", -2.0, 6.6, 0), ("lawn", 5.6, 3.4, 0), ("lane", -4.3, 0, 0), ("downhill", -.6, 12.0, 0), ("behind", 2.6, -4.4, 0)):
        S.spot(n, (x, round(float(y(x, z)), 3), z), yaw)


def _growing(S):
    if S.opt.get("grow"):
        TR.sapling(S, AWAY)
        TR.young_oak(S, AWAY)
        if S.opt.get("ribbon"):
            _ribbon(S)


def _old_corner(S, later=False):
    """what oldcorner and emptycorner share"""
    _ground(S, Q.turf_old, 11, bare=[(.42, 3.5, .62), (-.52, 3.9, .6), (-1.62, 4.1, .6)] if later else ())
    S.roofsnow = [] if S.opt.get("snow") else None
    for i, (at, yaw) in enumerate(HOUSE_AT):
        S.roofoff = at
        S.node(f"ho{i}", (at[0], at[1], at[2]), (0, 0, 0))
        S.into = f"ho{i}"
        HO.house_blue(S, (0, 0, 0), yaw) if later and i == 4 else HO.house_old(S, (0, 0, 0), yaw, kind=(0, 1, 2, 3, 2)[i], name=f"h{i}")
        S.into = None
    S.roofoff = (0, 0, 0)
    _far(S)
    _plot(S)
    if not _no(S, "wires"):
        S.node("wires", (0, 0, 0))                                # a part of its own: a very young town has none
        S.into = "wires"
        HO.pole_line(S, [(-34, -10.4), (-14, -10.4), (7.4, -10.4), (26, -10.4)], h=8.0)
        S.into = None
    G.dirt_road(S, [(-44, -14), (-20, -14), (0, -14), (20, -14), (44, -14)], 3.2, lambda x, z: H(np.asarray(x) * 0, z) + Q._side(x))
    TR.street_tree(S, (-9.4, .75, -6.6), h=8.5, seed=3, kind="oak")
    TR.street_tree(S, (9.4, .28, -12.5), h=7.5, seed=6, kind="magnolia")
    HO.picket_fence(S, (5.4, .2, 1.0), (6.4, .2, 9.5))


def oldcorner(S):
    """the corner in the days of the first cars: clay road, wide old tree, wooden houses (looks warmday, frostday)"""
    O._base(S, ("warmday", "frostday"), [-40, 40, .15, 60, -50, 44])
    S.land = "towncorner.lane_y"
    _mats(S)
    _old_corner(S)
    z = np.linspace(26, -12.6, STRIPS + 1)
    for i in range(STRIPS):
        S.node(f"rd{i}", (0, 0, 0))
        G.dirt_road(S, Q.lane_path(z[i] + .15, z[i + 1] - .15), Q.LANE_W, H, seed=i + 1, node=f"rd{i}")
        if S.opt.get("roadwork"):
            S.node(f"gr{i}", (0, -.02, 0))
            inside = lambda x, q, a=z[i + 1], b=z[i]: Q.on_lane(x, q, .05) & (q > a) & (q <= b) & (q > -12.4)
            G.lawn(S, inside, H, box=(-7, 2, z[i + 1], z[i]), n=1500, seed=40 + i, node=f"gr{i}")
    if not _no(S, "tree"):
        TR.old_oak(S, (0, 0, 0), ice=_ice(S))
    HO.house_old(S, (15.8, .25, 8.6), -86, kind=1, name="hx1")      # seen behind the cart and the first car
    HO.house_old(S, (19.5, .25, -12.5), -78, kind=3, name="hx2")
    if S.opt.get("snow"):
        _snow(S)
    TR.tree_wall(S, [(27, 12), (28, -2), (27, -12)], h=9, seed=31)
    for x, z, q in ((24.6, 8.4, 1.5), (25.2, 5.6, 1.9), (24.4, 2.8, 1.6), (25.4, .4, 2.0), (24.6, -2.4, 1.7), (25.0, -5.2, 1.9)):
        TR.shrub(S, (x, .1, z), q, int(z * 10) % 97, None)
    if not _no(S, "acorns"):
        _acorns(S)
        TR.acorn(S, AWAY, "acorn_drop", s=5.0)                    # five times its size, for a close look at one that falls
    if not _no(S, "cart"):
        WH.mule_cart(S, (-3.9, 0, -8), -90, "cart")
    if not _no(S, "cars"):
        WH.open_car(S, (-3.9, -80, -8), -90, "oldcar", "tourer15", "#23232a")
    _spots(S, Q.lane_y)
    _season(S)


def emptycorner(S):
    """the corner a generation later: the round plot stands empty (looks warmday, frostday, clearday)"""
    O._base(S, ("warmday", "frostday", "clearday"), [-40, 40, .15, 70, -50, 44])
    S.land = "towncorner.lane_y"
    _mats(S)
    _old_corner(S, True)
    G.dirt_road(S, Q.lane_path(40, -12.6, 40), Q.LANE_W, H)
    if S.opt.get("frost"):
        G.frost(S, (0, 0, 0), KR, "frost")
    HO.house_old(S, (-32, .75, -21), 57, kind=1, name="hx3")       # fills the open end of the cross street
    if S.opt.get("snow"):
        _snow(S)
    for x, z, q in ((-27.5, -23.5, 1.3), (-29.4, -14.6, 1.6), (-31.6, -12.0, 1.9), (-25.4, -26.6, 1.7)):
        TR.shrub(S, (x, .7, z), q, int(-x * 10) % 97, None)
    if S.opt.get("weeds"):
        G.weeds(S, (0, 0, 0), KR, "weeds", 200)
    if S.opt.get("creeper"):
        G.vine(S, (float(POSTS[1][0]), 0, float(POSTS[1][1])), "creeper", k=1)
    _growing(S)
    if not _no(S, "wires"):
        HO.pole_line(S, [(-7.0, 30), (-6.9, 12), (-6.7, -8.6), (-7.6, -26)], h=8.5)
    if not _no(S, "lorry"):
        WH.log_truck(S, (-3.9, 0, 0), -90, "lorry")
    if not _no(S, "cars"):
        WH.closed_car(S, (13.5, 0, -17.4), 0, None, "sedan40", "#3c4f63")
        WH.open_car(S, (-3.9, -80, -8), -90, "opencar", "tourer40", "#3f8a4c")
        WH.closed_car(S, (-3.9, -80, -8), -90, "sedan", "sedan40", "#d8a83a")
        WH.closed_car(S, (-3.9, -80, -8), -90, "coupe", "sedan30", "#a83c34")
    _spots(S, Q.lane_y)
    _season(S)


PORCH = (3.4, 30.0)                                               # the porch stands across the street, down the hill


def porchevening(S):
    """the corner on an evening, seen from a porch across the street: camera inside the porch near (3.4, 1.0, 32.6), looking at the tree (look warmdusk)"""
    O._base(S, ("warmdusk",), [-40, 40, -1.4, 60, -50, 44])
    S.land = "towncorner.lane_y"
    _mats(S)
    _ground(S, Q.turf_old, 11, n=24000, flowers=False)
    G.lawn(S, lambda x, z: Q.turf_old(x, z) & (z > 13.5) & ((z < 29.2) | (np.abs(x - PORCH[0]) > 2.7)), H, box=(-10, 12, 13.5, 30.5), n=30000, h=.27, seed=9, focus=(PORCH[0] - 1, 29))      # the lawn in front of the porch
    G.dirt_road(S, Q.lane_path(40, -12.6, 40), Q.LANE_W, H)
    _plot(S)
    if not _no(S, "tree"):
        TR.old_oak(S, (0, 0, 0), ice=_ice(S))
    for i, kind in ((0, 0), (1, 1), (2, 2)):
        HO.house_old(S, *HOUSE_AT[i], kind=kind, name=f"h{i}")
    HO.house_blue(S, *HOUSE_AT[4])
    _far(S)
    TR.hedge(S, (4.2, 14.0), (12.0, 14.6), .9, .8)
    if not _no(S, "wires"):
        HO.pole_line(S, [(-34, -10.4), (-14, -10.4), (7.4, -10.4), (26, -10.4)], h=8.0)
    HO.porch_view(S, (PORCH[0], float(H(*PORCH)), PORCH[1]), 180)
    S.spot("porch", (PORCH[0] - .9, round(float(H(*PORCH)) + .55, 3), PORCH[1] + 1.0), 180)
    _spots(S, Q.lane_y)
    _season(S)


def hill_y(x, z):
    """height of the hill: a rounded top with the tree, falling away on every side"""
    d = np.hypot(np.asarray(x, float) * .9, np.asarray(z, float))
    return -7.5 * Q._s((d - 5) / 46) - .03 * np.maximum(d - 46, 0) + .10 * np.sin(np.asarray(x) * .5) * Q._s((d - 4) / 6)


def hilltop(S):
    """a grassy hill with one huge old tree, woods and hills far away (looks highday, day)"""
    O._base(S, ("highday", "day"), [-60, 60, -6, 60, -60, 50])
    S.land = "town.hill_y"
    dug, stump = bool(S.opt.get("ring")), not _no(S, "stump")
    track = (lambda x, z: np.zeros(np.broadcast(np.asarray(x), np.asarray(z)).shape, bool)) if _no(S, "track") else _track
    _mats(S)
    G.terrain(S, hill_y, -70, 70, -80, 46)
    rad = lambda x, z: np.hypot(np.asarray(x), np.asarray(z))
    G.meadow(S, lambda x, z: (rad(x, z) > 4.1) & ~track(x, z) & (~np.bool_(stump) | (rad(np.asarray(x) - 3.15, np.asarray(z) - 3.75) > .72)), hill_y, box=(-14, 14, -13, 15), n=50000)
    G.lawn(S, lambda x, z: (rad(x, z) < 4.3) & (rad(x, z) > .8) & (~np.bool_(dug) | (np.abs(rad(x, z) - R) > .30)), hill_y, box=(-4.4, 4.4, -4.4, 4.4), n=26000, h=.15, seed=5)      # short grass in the shade of the tree
    if not _no(S, "track"):
        G.lawn(S, _track, hill_y, box=(-14, 0, -6, 24), n=16000, h=.10, seed=6)
    for j in range(14) if dug else ():                            # the strip that is dug over: grass hg0..hg13 gives way to the earth er0..er27
        a0, a1 = j * 2 * math.pi / 14, (j + 1) * 2 * math.pi / 14
        q = [(rr * math.cos(t), rr * math.sin(t)) for rr in (R - .32, R + .32) for t in np.linspace(a0, a1, 5)]
        mx, mz = R * math.cos((a0 + a1) / 2), R * math.sin((a0 + a1) / 2)
        S.node(f"hg{j}", (0, float(hill_y(mx, mz)) - .01, 0))
        G.lawn(S, lambda x, z, a0=a0, a1=a1: (np.abs(rad(x, z) - R) <= .30) & (np.mod(np.arctan2(z, x), 2 * math.pi) >= a0) & (np.mod(np.arctan2(z, x), 2 * math.pi) < a1), lambda x, z, y=float(hill_y(mx, mz)) - .01: hill_y(x, z) - y,
               box=(min(v[0] for v in q), max(v[0] for v in q), min(v[1] for v in q), max(v[1] for v in q)), n=700, h=.15, seed=20 + j, node=f"hg{j}", under=False)
    G.meadow(S, lambda x, z: ~((np.abs(x) < 14) & (z > -13)) & ~track(x, z), hill_y, box=(-40, 40, -46, 14), n=34000)
    if not _no(S, "tree"):
        TR.old_oak(S, (0, 0, 0), ice=_ice(S))
    if dug:
        G.earth_ring(S, (0, 0, 0), R, start=360 / 56)              # er k lies at (k + .5) * 360 / 28 degrees
    if not _no(S, "acorns"):
        _acorns(S, 18)
    if not _no(S, "felled"):
        S.node("felled", (-9.0, float(hill_y(-9.0, -8.2)), -8.2))
        S.into = "felled"
        TR.street_tree(S, (0, 0, 0), h=8.5, seed=9, kind="oak")
        S.into = None
    if stump:
        _stump(S, (3.15, float(hill_y(3.15, 3.75)), 3.75), .34, .72)
        if S.opt.get("paper"):
            paper(S, (3.12, float(hill_y(3.15, 3.75)) + .735, 3.76))
    S.node("woods", (0, -8.2, 0))                                 # they stand on the lower ground round the hill
    S.into = "woods"
    TR.tree_wall(S, [(-60, -46), (-34, -58), (-10, -62)], h=14, seed=3)
    TR.tree_wall(S, [(16, -60), (38, -56), (62, -42)], h=14, seed=4)
    S.into = None
    S.node("copse", (0, -4.6, 0))
    S.into = "copse"
    TR.tree_wall(S, [(-31, -17), (-24, -27), (-15, -31)], h=7.5, seed=8)
    S.into = None
    for x, z, q in ((-12.6, -11.2, .8), (-10.9, -12.6, 1.0), (-15.2, -10.0, .9), (-13.8, -13.4, 1.1), (-6.2, -13.2, .8), (-17.5, -12.6, 1.2), (-8.0, -15.4, 1.0)):
        TR.shrub(S, (x, float(hill_y(x, z)) - .1, z), q, int(abs(x * 10)), None)
    S.mat("hill_fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 90.0, .95)
    S.mat("hill_core", "#2f6b34", rough=1)
    S.mat("hill_green", "#74ab7c", rough=1)
    S.mat("hill_blue", "#7fa9c6", rough=1)
    O.hills(S, "h1", "hill_fields", 4, 84, 150, 15, trees=210, y=-9, crowns=_crowns())
    O.hills(S, "h2", "hill_green", 5, 150, 240, 34, sharp=.7, y=-9)
    O.hills(S, "h3", "hill_blue", 23, 250, 350, 62, sharp=.5, y=-9)
    for n, x, z in (("tree", 1.4, 3.4), ("stump", 2.2, 3.9), ("left", -3.2, 3.6), ("track", -6.0, 5.0), ("front", .4, 7.5)):
        S.spot(n, (x, round(float(hill_y(x, z)), 3), z))
    _season(S)


def _crowns():
    """a small far tree, radius 1: a dark core and some ninety pointed leaf tufts"""
    from kit import Mesh, sphere
    r = np.random.default_rng(77)
    V, I, N = [], [], []
    for i in range(92):
        y = 1 - (i + .5) / 92 * 1.8
        g = math.sqrt(max(0, 1 - y * y))
        d = np.array([math.cos(i * 2.39996) * g, y, math.sin(i * 2.39996) * g])
        a = np.cross(d, [.3, 1, .2])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        c, t, z = d * r.uniform(.80, 1.02) * [1, .92, 1], r.uniform(0, 6.283), r.uniform(.24, .36)
        k = len(V)
        for j in range(8):
            q, rr = t + j * math.pi / 4, z * (1 if j % 2 else .52)
            V.append(c + (a * math.cos(q) + b * math.sin(q)) * rr + d * .10 * (j % 2))
            N.append(d * .8 + [0, .5, 0])
        I += [[k, k + j, k + j + 1] for j in range(1, 7)]
    V, N = np.array(V), np.array(N)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return [(sphere(.84, 9, 7, .92), "hill_core"), (Mesh(V, np.array(I), N, V[:, [0, 2]] * .5), "leaf_bg")]


def _ribbon(S, node="sapling", k=1.0):
    """a red ribbon tied round a small tree, so that everybody knows it again"""
    from kit import lathe, tube
    S.mat("ribbon", "#e02a2a", rough=.45)
    S.node("ribbon", (.012 * k, .52 * k, .01 * k), (0, 0, 0), parent=node)
    S.add(lathe([(.030, -.020), (.036, 0), (.030, .020)], 14), "ribbon", node="ribbon", ink=.004)
    for sd in (-1, 1):
        S.add(tube([(0, 0, .034), (sd * .055, .052, .050), (sd * .115, .040, .046), (sd * .110, -.012, .046), (sd * .050, -.018, .048), (0, 0, .034)], [.008, .016, .018, .016, .012, .008], 7).move((0, 0, 0), (0, 0, 0), (1, 1, .8)), "ribbon", node="ribbon", ink=.004)
        S.add(tube([(0, -.004, .036), (sd * .030, -.070, .052), (sd * .058, -.135, .044)], [.010, .015, .017], 6), "ribbon", node="ribbon", ink=.004)


def _seedling(S, at):
    """a very small tree in a clay pot"""
    from kit import lathe
    S.mat("clay_pot", "#c4643a", rough=.85)
    S.mat("pot_soil", "#4a3226", rough=.95)
    S.add(lathe([(.001, 0), (.052, 0), (.072, .10), (.082, .10), (.084, .128), (.070, .128), (.066, .110), (.001, .110)], 22), "clay_pot", at, ink=.006)
    S.add(lathe([(.066, .112), (.001, .118)], 16), "pot_soil", at)
    TR.sapling(S, (at[0], at[1] + .115, at[2]), node="potoak", h=.40, ball=False)


def paper(S, at, yaw=-14, node="paper"):
    """an important paper, .46 x .36 m, lying at `at`: curled ends, brown writing, a red seal"""
    from kit import lathe, sheet
    S.mat("paper_paper", "#ffedb4", rough=.9, emit=.72)
    S.mat("paper_ink", "#5a3a22", rough=.9)
    S.mat("paper_seal", "#d8332a", rough=.4, emit=.45)
    S.node(node, at, (0, yaw, 0))
    u, v = np.meshgrid(np.linspace(-.5, .5, 15), np.linspace(-.5, .5, 5), indexing="ij")
    V = np.stack([u * .46, .010 + 0 * u, v * .36], 2)
    for d in (0, -.004):                                          # both faces
        S.add(sheet(V + [0, d, 0]).outward((0, -9 if d == 0 else 9, 0)), "paper_paper", node=node)
    from kit import tube
    for s_ in (-1, 1):                                            # the rolls at both ends
        S.add(tube([(s_ * .235, .030, -.20), (s_ * .235, .030, .20)], .028, 12), "paper_paper", node=node, ink=.005)
    for i, w in enumerate((.26, .29, .27, .19)):
        S.line([[(x, .0145, -.115 + .060 * i + .005 * math.sin(x * 160)) for x in np.linspace(-.15, -.15 + w, 24)]], .0040, node=node, mat="paper_ink")
    S.add(lathe([(.030, 0), (.034, .006), (.024, .012), (.001, .013)], 14), "paper_seal", (.12, .012, .115), node=node, scale=1.25)


def _stump(S, at, r, h):
    """a sawn stump to write on, with year rings and roots"""
    from kit import lathe, tube
    S.add(lathe([(r * 1.7, -.05), (r * 1.35, .06), (r * 1.08, .22), (r, h * .7), (r * 1.02, h - .03), (r * .97, h)], 22), "bark_old", at, ink=.014)
    S.add(lathe([(r * .97, h - .002), (r * .5, h + .004), (.001, h + .004)], 26), "oak_wood", at)
    for q in (.3, .5, .68, .84):
        S.line([[(r * q * math.cos(a) * (1 + .05 * math.sin(3 * a)), h + .008, r * q * math.sin(a)) for a in np.linspace(0, 6.283, 40)]], .006, at)
    for k in range(5):
        a = k * 1.256 + .4
        S.add(tube([(r * .9 * math.cos(a), .10, r * .9 * math.sin(a)), (r * 1.8 * math.cos(a), .02, r * 1.8 * math.sin(a)), (r * 2.5 * math.cos(a + .2), -.08, r * 2.5 * math.sin(a + .2))], [.11, .07, .03], 7), "bark_old", at)


def _track(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    c = -7.5 + 2.6 * np.sin((z + 6) * .09)
    return np.abs(x - c) < .85


def garden(S):
    """a garden behind a wooden house; the gate is on the +z side (looks warmday, day)"""
    O._base(S, ("warmday", "day"), [-30, 30, .15, 40, -30, 24])
    _mats(S)
    flat = lambda x, z: np.zeros(np.broadcast(np.asarray(x), np.asarray(z)).shape)
    path = lambda x, z: np.abs(np.asarray(x) - .5 * np.sin(np.asarray(z) * .7)) < .55
    G.terrain(S, flat, -40, 40, -44, 30)
    G.lawn(S, lambda x, z: ~(path(x, z) & (z > .6)), flat, box=(-9, 9, -7, 11), n=48000, h=.20)
    for kind, k, sd in (("daisy", 150, 1), ("dandelion", 60, 2), ("clover", 90, 3), ("violet", 70, 4)) if not _no(S, "flowers") else ():
        G.flowers(S, G.sprinkle(lambda x, z: ~(path(x, z) & (z > .6)) & (np.hypot(x, z) > .5), (-8, 8, -6, 9), k, sd, .8), kind, flat)
    HO.house_old(S, (-3.8, 0, -10.6), 6, kind=1, name="h1")
    if not _no(S, "tree"):
        TR.sapling(S, (0, 0, 0))
        if S.opt.get("ribbon"):
            _ribbon(S)
    if not _no(S, "washing"):
        HO.washing_line(S, (-3.4, 0, -2.6), (2.6, 0, -2.2), "washing")
    if not _no(S, "gate"):
        HO.garden_gate(S, (0, 0, 6.4), 0, "gate", wings=0)
    HO.picket_fence(S, (-9.0, 0, 6.4), (-.85, 0, 6.4))
    HO.picket_fence(S, (.85, 0, 6.4), (9.0, 0, 6.4))
    HO.stepping_path(S, [(.5 * math.sin(q * .7), 0, q) for q in np.linspace(6.0, .9, 9)])
    if not _no(S, "beds"):
        HO.vegetable_bed(S, (3.9, 0, -.6), -14)
        HO.vegetable_bed(S, (-4.6, 0, .9), 12)
    HO.bird_bath(S, (-2.7, 0, 3.2), 20)
    HO.pump(S, (4.6, 0, 2.6), -40)
    HO.watering_can(S, (.95, 0, .75), 25)
    if not _no(S, "shed"):
        HO.shed(S, (6.4, 0, -6.5), -22)
    HO.woodpile(S, (-7.6, 0, -3.2), 60)
    TR.street_tree(S, (-7.8, 0, -7.4), h=7.5, seed=12, kind="maple")
    TR.street_tree(S, (8.8, 0, -11.5), h=9, seed=13, kind="oak")
    TR.street_tree(S, (5.6, 0, 1.2), h=4.4, seed=14, kind="myrtle")
    for x, z, q, c in ((-1.9, 5.7, .55, "pink"), (2.2, 5.6, .6, "red"), (-3.9, 5.5, .5, "white"), (4.2, 5.4, .55, "violet"), (-6.2, 4.6, .7, "yellow"), (-1.6, -7.2, .6, "pink"), (1.6, -7.6, .7, "white")):
        TR.shrub(S, (x, 0, z), q, int(abs(x * 10)), c)
    TR.hedge(S, (-10.5, -13.5), (12, -14.5), 1.5, .9)
    HO.picket_fence(S, (9.0, 0, 6.4), (9.6, 0, -12))
    TR.tree_wall(S, [(-26, -20), (-8, -24), (12, -24), (28, -19)], h=11, seed=5)
    HO.far_town(S, z=-46)
    for n, x, z in (("tree", 1.0, .9), ("left", -1.2, 1.2), ("path", .1, 4.2), ("washing", -.6, -1.6), ("gate", 0, 7.4)):
        S.spot(n, (x, 0, z))
    _season(S)


def recordroom(S):
    """a room full of drawers: desk, green lamp, huge book, ladder (look indoor)"""
    HO.record_room(S)
    if not _no(S, "plant"):
        _seedling(S, (.93, .834, .08))
    S.room = [-3.3, 3.3, .25, 4.2, -3.2, 8.5]                     # the camera also looks at things close to the drawers


PLACES = dict(corner=corner, oldcorner=oldcorner, emptycorner=emptycorner, porchevening=porchevening, hilltop=hilltop, garden=garden, recordroom=recordroom)
