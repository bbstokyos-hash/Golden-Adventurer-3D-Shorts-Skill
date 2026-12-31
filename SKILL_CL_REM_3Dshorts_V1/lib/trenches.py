"""Two lines of trenches in dry hills above a beach, one continuous place: our trench (runs along z at x = 0), open ground with wire (+x), the other trench (x = 13.4),
and behind us (-x) a slope down to the beach, rowing boats, two ships and the sea.

height(x, z) = the open ground: 1.2 between the trenches, trench floors 0, beach about -7.6, sea -8.2.
Moving parts (k = 0..5; rifle k lies on the sandbags at z = -3.2 k):
  rif_k    rifle, pivot at its trigger (kick: pos x -.07, rot z +4);  flash_k  muzzle flash, child of rif_k (show at [1.06, .02, 0])
  trig_k   trigger, child of rif_k (pull: rot z -35)
  gear_k   a post with two tins and a string that pulls the trigger by itself when enough water has dripped;  top_k, tin_k its tins (children), tin_k falls .07 and tips
  cut      the same post cut open, for an explanation: cut_top, cut_tin, water levels wt0..2 (top) and wb0..5 (bottom)
  drop, drop2  one drop of water;  bottle  a water bottle;  boat0..3 rowing boats;  ship0, ship1
Setting: "setup": {"trenches": {"gear": false}} leaves out the posts with tins.
How it was played: at night with warm lanterns, a rifle fires alone (flash 2 frames, kick, smoke puff), men walk along the trench and climb down to the boats; a close look follows one drop.
"""
import math

import numpy as np

import land as L
import outdoors as O
import props as P
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, sheet, sphere, tube

AWAY = (0, -60, 0)
N_RIFLES, STEP = 6, 3.2
TX = .10                                                          # the tins hang at this x
RIFLE = (.55, 1.60)                                               # trigger of a rifle: x, y
Z0, Z1 = -34.0, 14.0                                              # the part of the trenches that is built


def bumps(x, z):
    return .10 * np.sin(x * 1.3 + z * .7) * np.sin(z * 1.1 + 1) + .06 * np.sin(x * 2.9 + 2) * np.sin(z * 2.3) + .03 * np.sin(x * 6.1) * np.sin(z * 5.3 + 2)


def height(x, z):
    """the open ground; the trenches are left out of it"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    s = lambda a, b, q: (lambda k: k * k * (3 - 2 * k))(np.clip((q - a) / (b - a), 0, 1))
    y = 1.2 - 8.7 * s(-5, -31, x) - 2.6 * s(-31, -50, x) + 1.5 * s(17, 30, x) + 14 * s(26, 110, x)
    near = np.minimum.reduce([np.abs(x - e) for e in (-1.15, 1.02, 12.2, 14.7)])
    k = np.clip((near - .15) / 1.0, 0, 1)
    big = np.clip((np.abs(x) - 8) / 25, 0, 1) * 1.1 * np.sin(x * .16 + 1) * np.sin(z * .13)
    shore = np.clip((x + 33) / 8, 0, 1)
    return y + bumps(x, z) * k * (.4 + .6 * shore) + big * shore * k


def mats(S):
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    S.mat("tr_soil", "#ffffff", g("tr_soil", T.blotch, "#b98a56", "#86603a", "#dcb47c", 1024, 7, 811, 300, "#e8caa0"), 3.4, .95, bump=.7)
    S.mat("tr_sand_b", "#ffffff", g("tr_sand", T.blotch, "#e2c48c", "#c39d66", "#f4deb0", 1024, 6, 812, 260, "#fff0cc"), 5.0, .95, bump=.4)
    S.mat("tr_mud", "#ffffff", g("tr_mud", T.blotch, "#7c5a3e", "#553a29", "#a27c56", 1024, 7, 813, 180, "#b48e66"), 2.4, .9, bump=.7)
    S.mat("tr_boards", "#ffffff", g("tr_boards", T.planks, "#9a7048", 1024, 6, 814, "#3a2418"), 1.5, .85, bump=.6)
    S.mat("tr_boards2", "#ffffff", g("tr_boards2", T.planks, "#7a6a5c", 1024, 6, 815, "#2c2420"), 1.5, .85, bump=.6)
    S.mat("tr_bag", "#ffffff", g("tr_bag", T.sacks, "#d9bd86"), .8, .95, bump=.55)
    S.mat("tr_bag2", "#ffffff", g("tr_bag2", T.sacks, "#a9a08c"), .8, .95, bump=.55)
    S.mat("tr_stock", "#ffffff", g("tr_stock", T.planks, "#a4562a", 512, 3, 816, "#6b3016", False), .5, .45, bump=.2)
    S.mat("tr_gun", "#3a3f50", rough=.35, metal=.35)
    S.mat("tr_gun_l", "#7d879c", rough=.3, metal=.4)
    S.mat("tr_tin", "#cfd6de", rough=.32, metal=.25)
    S.mat("tr_tin_in", "#98a3b0", rough=.6)
    S.mat("tr_label", "#e0432c", rough=.55)
    S.mat("tr_label2", "#ffe7b0", rough=.6)
    S.mat("tr_cord", "#f4e2b4", rough=.9, emit=.12)
    S.mat("tr_waterb", "#3fb4f4", rough=.15, emit=.34)
    S.mat("tr_watert", "#a4e6ff", rough=.1, emit=.45)
    S.mat("tr_dropm", "#a8e8ff", kind="flat")
    S.mat("tr_flash_a", "#fff6c8", kind="flat", emit=2.4)
    S.mat("tr_flash_b", "#ffb03a", kind="flat", emit=1.8)
    S.mat("tr_wire", "#6d6f7c", rough=.6, metal=.3)
    S.mat("tr_flaskm", "#4f7fb8", rough=.6)
    S.mat("tr_hull_n", "#33405e", rough=.8)
    S.mat("tr_scrub_a", "#5d7a3c", rough=.85)
    S.mat("tr_scrub_b", "#8da552", rough=.85)
    S.mat("tr_scrub_c", "#3f5c34", rough=.9)
    S.mat("tr_sea", "#ffffff", g("tr_sea", T.water, "#12588e", "#1f86b4", "#c8f4f6"), 15, .18, bump=.55, flow=(.007, .012))
    S.mat("tr_hill_a", "#8c9a5c", rough=1)
    S.mat("tr_hill_b", "#8e8f78", rough=1)
    S.mat("tr_hill_c", "#8296b4", rough=1)


# ---------------------------------------------------------------- the ground
def land(S):
    zs = np.r_[np.linspace(-190, Z0 - 4, 30), np.linspace(Z0 - 3, Z1 + 3, 120), np.linspace(Z1 + 5, 110, 16)]
    def strip(xs, mat):
        X, Z = np.meshgrid(xs, zs)
        S.add(sheet(np.stack([X, height(X, Z), Z], 2), flip=True).outward((0, -9999, 0)), mat)
    strip(np.r_[np.linspace(-31, -5, 46), np.linspace(-4.6, -1.15, 12)], "tr_soil")
    strip(np.linspace(-66, -31, 40), "tr_sand_b")
    strip(np.linspace(1.02, 12.2, 44), "tr_soil")
    strip(np.r_[np.linspace(14.7, 30, 30), np.linspace(32, 190, 44)], "tr_soil")
    for a, b in ((-1.15, 1.02), (12.2, 14.7)):
        S.add(box(b - a, .1, Z1 - Z0 + 8, 0), "tr_mud", ((a + b) / 2, -.1, (Z0 + Z1) / 2))
    S.add(sheet([[(-420, -8.2, 320), (-34, -8.2, 320)], [(-420, -8.2, -320), (-34, -8.2, -320)]]).outward((0, -9999, 0)), "tr_sea", shadow=False)
    q = np.random.default_rng(3)                                  # foam line on the beach
    z = np.linspace(-60, 60, 160)
    x = -38.2 + .5 * np.sin(z * .5) + .25 * np.sin(z * 1.7 + 1)
    w = .26 + .12 * np.sin(z * 2.3)
    S.add(P.both(sheet([np.stack([x - w, np.full_like(z, -8.14), z], 1), np.stack([x + w, np.full_like(z, -8.13), z], 1)])), "foam", shadow=False)
    pts = []
    for _ in range(420):
        sx = float(q.choice([q.uniform(2, 11.5), q.uniform(15.5, 60), q.uniform(-28, -2)]))
        pts.append((sx, 0, float(q.uniform(-70, 12))))
    for j, (sx, _, sz) in enumerate(pts):
        if 2 < sx < 11.6 and j % 3:
            continue
        y = float(height(sx, sz))
        if j % 2:
            P.tufts(S, [(sx, y, sz)], .30, mats=("tr_scrub_b", "tr_scrub_a"), seed=j)
        else:
            r = float(q.uniform(.25, .6)) * (1 if sx > -2 else 1.3)
            P.leaves(S, (sx, y + r * .5, sz), r, 46, ("tr_scrub_c", "tr_scrub_a", "tr_scrub_b"), .17, j)


def trench(S, xl, xr, side, boards, bag, seed):
    """revetted walls, duckboards and a row of sandbags; side = +1: the front wall is the right one"""
    q = np.random.default_rng(seed)
    mid, n = (Z0 + Z1) / 2, Z1 - Z0
    for x, s in ((xl, 1), (xr, -1)):
        S.add(box(.06, 1.22, n, .01), boards, (x + s * .0, 0, mid))
        for y in (.30, .61, .92):
            S.add(box(.012, .022, n, 0), "ink", (x + s * .032, y, mid), shadow=False)
        for z in np.arange(Z0, Z1, 1.6):
            S.add(cyl(.065, 1.36 + q.uniform(-.06, .1), .06, 10), "wood_dark", (x + s * .09, 0, z + .8 + q.uniform(-.08, .08)), (0, 0, q.uniform(-2, 2)), ink=.012)
    for z in np.arange(Z0, Z1, .24):
        S.add(box(.92, .05, .17, .012), "wood", ((xl + xr) / 2 + q.uniform(-.02, .02), .05, z), (0, q.uniform(-2.5, 2.5), 0), ink=.006)
    for x in (-.32, .32):
        S.add(box(.07, .05, n, 0), "wood_dark", ((xl + xr) / 2 + x, 0, mid))
    front, rear = (xr, xl) if side > 0 else (xl, xr)
    m = []
    for z in np.arange(Z0, Z1, .72):
        P.sack(S, (front + side * .30, 1.16, z + q.normal(0, .02)), 90 + q.normal(0, 5), .80, mat=bag)
        P.sack(S, (front + side * .72, 1.14, z + .36 + q.normal(0, .02)), 90 + q.normal(0, 6), .80, mat=bag)
        if side < 0 or (z % STEP) > 9:
            pass
        if q.random() < .75:
            P.sack(S, (rear - side * .34, 1.14, z + q.normal(0, .03)), 90 + q.normal(0, 8), .80, mat=bag)
    for k in range(0, 11):                                       # a second layer between the rifles
        z = -STEP * k + STEP / 2
        if Z0 < z < Z1 - 2:
            P.sack(S, (front + side * .48, 1.40, z + .3), 90 + q.normal(0, 6), .80, mat=bag)
            P.sack(S, (front + side * .48, 1.40, z - .34), 90 + q.normal(0, 6), .80, mat=bag)
    return m


def lantern(S, x, y, z, s=1):
    S.add(tube([(x, y + .42, z), (x + s * .16, y + .46, z), (x + s * .22, y + .34, z)], .014, 5), "iron")
    c = (x + s * .22, y, z)
    S.add(cyl(.07, .04, .085, 12), "iron", c, ink=.008)
    S.add(cyl(.062, .18, .062, 12), "lamp_on", (c[0], c[1] + .04, c[2]), shadow=False)
    S.add(lathe([(.085, 0), (.075, .03), (.03, .09), (.001, .10)], 12), "iron", (c[0], c[1] + .22, c[2]), ink=.008)
    S.lamp((c[0] + s * .25, c[1] + .15, c[2] + .25), "#ffb45e", 3.2, 5.5, looks=("trenchnight",))


def wires(S):
    q = np.random.default_rng(8)
    for x0, a in ((4.2, 0), (9.2, 2)):
        t = np.linspace(0, 1, 1500)
        z = -30 + 42 * t
        an = t * 42 / .55 * 2 * math.pi
        r = .34 + .05 * np.sin(z * 1.7)
        x = x0 + .5 * np.sin(z * .5 + a) + np.cos(an) * r
        S.add(tube(np.stack([x, height(x, z) * 0 + 1.2 + .34 + np.sin(an) * r, z], 1), .011, 4, False), "tr_wire")
        for zz in np.arange(-30, 12, 2.4):
            S.add(cyl(.045, 1.05, .035, 8), "wood_dark", (x0 + .5 * math.sin(zz * .5 + a), 1.1, zz), (q.uniform(-8, 8), 0, q.uniform(-10, 10)), ink=.01)


# ---------------------------------------------------------------- the rifle and its tins
def star(r, n, k=.42, seed=1):
    q = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, n * 2, endpoint=False)
    rr = np.where(np.arange(n * 2) % 2, r * k, r * q.uniform(.78, 1.12, n * 2))
    return np.stack([np.cos(a) * rr * 1.25, np.sin(a) * rr], 1)


def rifle(S, k, z):
    n = f"rif_{k}"
    S.node(n, (RIFLE[0], RIFLE[1], z))
    A = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), **o: S.add(m, mat, at, rot, node=n, **o)
    st = [(-.40, -.17), (-.385, .015), (-.20, .030), (-.06, .052), (.30, .052), (.80, .040), (.80, -.012), (.30, -.022), (.02, -.030), (-.06, -.052), (-.13, -.050), (-.20, -.075)]
    A(extrude(st, .052), "tr_stock", ink=.012)
    A(box(.016, .19, .056, .004, False), "tr_gun", (-.40, -.078, 0), ink=.006)
    A(tube([(.0, .060, 0), (.955, .052, 0)], .016, 10), "tr_gun", ink=.008)
    A(box(.20, .046, .050, .01, False), "tr_gun", (.02, .066, 0), ink=.008)
    A(tube([(-.02, .075, .02), (-.02, .085, .075), (-.02, .05, .10)], .010, 6), "tr_gun_l", ink=.005)
    A(sphere(.020, 10, 8), "tr_gun_l", (-.02, .045, .102), ink=.005)
    A(box(.10, .085, .040, .01, False), "tr_gun", (.10, -.055, 0), ink=.008)
    for x in (.34, .62, .79):
        A(tube([(x, .020, 0), (x + .025, .020, 0)], .042, 10), "tr_gun", ink=.005)
    A(tube([(.045, -.030, 0), (.035, -.095, 0), (-.020, -.105, 0), (-.060, -.055, 0)], .007, 6), "tr_gun", ink=.004)
    A(box(.012, .035, .012, .002), "tr_gun", (.92, .065, 0))
    S.node(f"trig_{k}", (0, -.035, 0), parent=n)
    S.add(tube([(0, 0, 0), (.008, -.028, 0), (-.004, -.052, 0)], .0075, 6), "tr_gun_l", node=f"trig_{k}", ink=.004)
    f = f"flash_{k}"
    S.node(f, AWAY, parent=n)
    for sd, rx in ((1, 0), (2, 60), (3, -60)):
        S.add(P.both(extrude(star(.30, 8, .38, sd + k), .004)), "tr_flash_b", (.06, .05, -.004), (rx, 0, 0), node=f, shadow=False)
        S.add(P.both(extrude(star(.17, 7, .46, sd + 4 + k), .008)), "tr_flash_a", (.03, .05, 0), (rx, 0, 0), node=f, shadow=False)


def can(S, node, y=0.0, r=.10, h=.20, arc=360, label="tr_label"):
    """a ration tin standing on y; arc = 180 leaves its front open"""
    o = [(r * .97, 0), (r, .006), (r, h * .10), (r * .965, h * .13), (r * .965, h * .87), (r, h * .90), (r, h), (r * .90, h), (r * .90, .010), (.001, .010)]
    m = lathe(o, 28, arc=arc)
    S.add(P.both(m) if arc < 360 else m, "tr_tin", (0, y, 0), node=node, ink=.009 if arc == 360 else 0)
    S.add(P.both(lathe([(r * .985, h * .20), (r * .985, h * .80)], 28, arc=arc)), label, (0, y, 0), node=node)
    S.add(P.both(lathe([(r * .992, h * .40), (r * .992, h * .60)], 28, arc=arc)), "tr_label2", (0, y, 0), node=node)
    S.add(cyl(r * .97, .008, seg=24), "tr_tin", (0, y, 0), node=node)


def stand(S, n, node_top, node_tin, node_str, arc=360):
    """post and bracket in node n; its tins and the string in their own nodes"""
    S.add(box(.085, 1.62, .085, .012), "wood_dark", (-.17, 0, -.16), node=n, ink=.012)
    S.add(box(.34, .035, .20, .008), "wood", (-.05, 1.10, -.06), node=n, ink=.010)
    S.add(tube([(-.14, .92, -.14), (-.02, 1.09, -.08)], .016, 6), "wood_dark", node=n, ink=.006)
    S.add(box(.22, .045, .06, .008), "wood_dark", (-.08, 1.555, -.15), node=n, ink=.008)
    S.add(cyl(.045, .022, seg=16).move((0, 0, 0), (90, 0, 0)), "tr_gun_l", (0, 1.555, -.12), node=n, ink=.006)
    S.node(node_top, (0, 1.135, 0), parent=n)
    can(S, node_top, arc=arc)
    S.node(node_tin, (0, 1.02, 0), parent=n)
    can(S, node_tin, -.30, arc=arc)
    a = np.linspace(0, math.pi, 11)
    S.add(tube(np.stack([np.cos(a) * .098, -.11 + np.sin(a) * .10, np.zeros(11)], 1), .0055, 5), "tr_gun_l", node=node_tin)
    S.add(tube([(0, -.01, 0), (0, .06, -.115), (0, .54, -.115)], .0095, 6), "tr_cord", node=node_tin)
    S.node(node_str, (0, 0, 0), parent=n)
    S.add(tube([(0, 1.602, -.12), (.22, 1.575, -.07), (RIFLE[0] - TX - .002, RIFLE[1] - .078, 0)], .0095, 6), "tr_cord", node=node_str)
    S.add(sphere(.017, 8, 6), "tr_cord", (RIFLE[0] - TX, RIFLE[1] - .078, 0), node=node_str)


def water(S, node, h, r=.088):
    """half a round of water, flat side to the viewer"""
    S.add(P.both(lathe([(r, 0), (r, h)], 20, arc=180)), "tr_waterb", node=node, shadow=False)
    S.add(box(r * 2, h, .004, 0), "tr_waterb", (0, 0, 0), node=node, shadow=False)
    a = np.linspace(0, math.pi, 17)
    top = np.vstack([[[0, h, 0]], np.stack([np.cos(a) * r, np.full(17, h), -np.sin(a) * r], 1)])
    S.add(P.both(Mesh(top, [[0, k, k + 1] for k in range(1, 17)])), "tr_watert", (0, .001, 0), node=node, shadow=False)
    S.add(box(r * 2, .007, .006, 0), "tr_watert", (0, h - .004, .001), node=node, shadow=False)


def gear(S):
    for k in range(N_RIFLES):
        z = -STEP * k
        rifle(S, k, z)
        if S.opt.get("gear", True):
            S.node(f"gear_{k}", (TX, 0, z))
            stand(S, f"gear_{k}", f"top_{k}", f"tin_{k}", f"str_{k}")
    S.node("cut", AWAY)
    stand(S, "cut", "cut_top", "cut_tin", "cut_str", arc=180)
    for j, h in enumerate((.17, .135, .10)):
        S.node(f"wt{j}", AWAY, parent="cut_top")
        water(S, f"wt{j}", h)
    for j, h in enumerate((.02, .05, .08, .11, .14, .17)):
        S.node(f"wb{j}", AWAY, parent="cut_tin")
        water(S, f"wb{j}", h)
    for n in ("drop", "drop2"):
        S.node(n, AWAY)
        S.add(lathe([(.001, -.020), (.012, -.015), (.0165, -.003), (.013, .010), (.005, .026), (.001, .038)], 14), "tr_dropm", node=n, shadow=False)
    S.node("bottle", AWAY)
    S.add(lathe([(.001, -.055), (.10, -.052), (.125, -.03), (.125, .03), (.10, .052), (.001, .055)], 26).move((0, 0, 0), (90, 0, 0)), "tr_flaskm", node="bottle", ink=.012)
    S.add(cyl(.028, .06, .026, 12), "tr_tin", (0, .115, 0), node="bottle", ink=.008)
    S.add(cyl(.032, .035, seg=12), "wood_dark", (0, .165, 0), node="bottle", ink=.008)
    a = np.linspace(0, 2 * math.pi, 30)
    S.add(tube(np.stack([np.cos(a) * .128, np.sin(a) * .128, np.zeros(30)], 1), .012, 5), "tr_cord", node="bottle")
    S.add(tube([(.09, .08, 0), (0, .30, 0), (-.09, .08, 0)], .010, 5), "tr_cord", node="bottle")


def boats(S):
    for k, (x, z, yaw) in enumerate(((-41.2, -2.5, 178), (-41.0, 3.4, 184), (-47, -9, 170), (-56, -3, 186))):
        S.node(f"boat{k}", (x, -8.34, z), (0, yaw, 0))
        P.boat(S, (0, 0, 0), 5.4, 0, "wood_teal" if k % 2 else "wood_red", node=f"boat{k}")
    for k, (x, z) in enumerate(((-150, -46), (-190, 40))):
        n = f"ship{k}"
        S.node(n, (x, -10.5, z), (0, 96, 0))
        S.add(extrude([(-22, 0), (21, 0), (25, 7.5), (14, 6.2), (-16, 6.2), (-23, 7.2)], 7), "tr_hull_n", node=n, ink=.10)
        S.add(box(16, 4, 5, .1), "tr_hull_n", (-2, 6, 0), node=n, ink=.08)
        S.add(box(7, 3, 4, .1), "tr_hull_n", (2, 10, 0), node=n, ink=.08)
        for x2 in (-7, -1):
            S.add(cyl(1.2, 7, 1.1, 14), "tr_hull_n", (x2, 9.5, 0), node=n, ink=.08)
        for x2 in (-16, 15):
            S.add(cyl(.22, 16, .12, 6), "tr_hull_n", (x2, 6, 0), node=n)
        for j in range(6):
            S.add(box(.7, .6, 7.2, 0), "lamp_on", (-12 + j * 4.4, 4.2, 0), node=n, shadow=False)


def ridge(S, mat, seed, r0, r1, h, arc, y):
    """far land that sinks softly into the sea at both ends"""
    q = np.random.default_rng(seed)
    ph = q.uniform(0, 6, 8)
    u = np.linspace(0, 1, 170)
    a = np.radians(arc[0] + (arc[1] - arc[0]) * u)
    e = np.clip(np.minimum(u, 1 - u) / .22, 0, 1)
    e = e * e * (3 - 2 * e)
    rows = []
    for t in np.linspace(0, 1, 18):
        f = .5 + .5 * sum(np.sin(a * k * 2.1 + p + t * .9) / k ** .8 for k, p in zip((1, 2, 4, 7, 12), ph)) / 2.2
        R = r0 + (r1 - r0) * t
        rows.append(np.stack([np.sin(a) * R, y - 2 + (h * math.sin(math.pi * .5 * min(1, t * 1.25)) * (.25 + .75 * np.clip(f, 0, 1.2)) + 2) * e, -np.cos(a) * R], 1))
    m = sheet(np.array(rows)).outward((0, -9999, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, mat, shadow=False)


def trenches(S):
    O._base(S, ("trenchnight", "day", "morning"), [-84, 46, -7.7, 44, -70, 24])
    mats(S)
    land(S)
    trench(S, -1.15, 1.02, 1, "tr_boards", "tr_bag", 1)
    trench(S, 12.2, 14.7, -1, "tr_boards2", "tr_bag2", 2)
    wires(S)
    for z in (-4.8, -11.2, -17.6, -24):
        lantern(S, -1.05, 1.02, z, 1)
    S.add(cyl(.018, .26, .012, 8).move((0, 0, 0), (0, 0, 90)), "wood_dark", (1.00, 1.26, -1.78), ink=.006)
    S.add(sphere(.024, 8, 6), "wood_dark", (.75, 1.26, -1.78))
    for z in (1.2, -5, -11):
        lantern(S, 14.6, 1.02, z, -1)
    for a in (-32.5,):                                            # the far ends are closed by a wall of bags
        for x0 in (0, 13.45):
            for r in range(9):
                for j in range(4):
                    P.sack(S, (x0 - 1.0 + j * .66 + (r % 2) * .3, r * .25, a), 3 * (j - 1), .85, mat="tr_bag")
    P.crate(S, (-.82, .08, -2.35), .42, 8)
    P.crate(S, (-.80, .08, -8.2), .46, -6)
    P.crate(S, (14.2, .08, -3.4), .46, 5)
    gear(S)
    boats(S)
    for j, (x, z) in enumerate(((-35.0, -7), (-34.4, 6.5), (-33.8, 7.4))):
        P.crate(S, (x, float(height(x, z)) - .04, z), .8, 12 * j)
    ridge(S, "tr_hill_a", 5, 120, 190, 17, (-14, 165), -3)
    ridge(S, "tr_hill_b", 7, 190, 270, 40, (-34, 160), -9)
    ridge(S, "tr_hill_c", 9, 280, 380, 66, (-50, 160), -10)
    S.spot("trench", (-.2, .1, 0))
    S.spot("trench2", (13.5, .1, 0))
    S.spot("beach", (-35, -7.6, 0))
