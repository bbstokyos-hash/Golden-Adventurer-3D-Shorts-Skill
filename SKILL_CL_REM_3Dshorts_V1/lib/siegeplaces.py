"""Places of an old siege: a walled Greek town, the field before it with a rolling siege tower, the market square, ships, and a wet field of today.
One set of axes for siegewall, siegefield and wallwork: the wall runs along z (inner face x 1.2, outer face x 2.2), the town is on x < 1.2, the field on x > 2.2.

siegewall    everything: wall with a hole (blk0..5 close it), town, field, camp, the tower (node "tower", rest (70, 0, 0), front to -x). Looks greekday (inside), greekout (outside)
siegefield   the wall, the field, the tower, wet mud before the wall (node "mud", parked), earth squeezed up round the wheels "squeeze", stone balls ball0..3, a toy tower "toy"
wallwork     inside the wall at the hole, day and night: pipes in it, a trough "trough" over them, jars jar0..4 that pour (fall0..2), six jets outside (gush, pictures gu_f0..), torches
greeksquare  the market square: temple, houses, stalls, a marble table with a toy crane (tc, tc_arm; tip(yaw, up) = the end of its arm) and a toy wall, a bag of gold "bag", coin0..5
towersquare  the same square with the real tower standing in it and a stone that is carved line by line (stone0..3), chisel, mallet
sailhome     the shore seen from the sea: a king's ship "ship" and its fleet flt0..2, the tower left behind on the field
mudlorry     today: a wet field with a loaded lorry "truck" (wheels.log_truck) sunk to its axles, squeezed earth "squeeze"

Settings ("setup" of the place): siegewall: tower = false leaves the tower out (faster). towersquare: lines = up to three short lines for the stone.
Where people stand: S.land knows the paving (3.5 cm), the first scaffold floor (2.11 m), the wall walk (9 m) and the dry ditch.
Parked parts wait at y -60. Pushing the tower: siegetower.PUSH, push_world, push_grip, roll_keys.
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

import citywall as W
import greektown as G
import groundwork as GW
import kit
import land as L
import looks
import outdoors as O
import pourwater as J
import siegetower as TW
import tex as T
from kit import Mesh, box, cyl, ground, lathe, sheet, sphere, tube

TOWER_AT = (70, 0, 0)
AWAY = (0, -60, 0)
FLOOR = G.PAVE_Y                                                  # top of the street's paving inside the wall


INK = dict(keep_ink=True, edge=0)


def near(S, node):
    return lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), ink=.010, **k: S.add(m, mat, at, rot, ink=ink, node=k.pop("node", node), **(INK if ink else {}), **k)


def land(x, z):
    """the ground people stand on (a top-level def: a lambda cannot be stored)"""
    if .15 <= x <= 1.15 and -6.6 <= z <= -2.9:
        return 2.11                                               # the first plank floor of the masons' scaffold
    if x < W.XI:
        return FLOOR
    if x <= W.XO:
        return W.WALK                                             # the wall walk
    return W.land(x, z)


# ---------------------------------------------------------------- the whole place
def _sledge(S):
    """node "sledge": a solid mason's sledge to lean on the wall while nobody holds the drawn one; its zero is the lower end of the haft, the haft goes up +y, the head lies along x"""
    S.mat("sl_iron", "#565a6e", rough=.55, metal=.35)
    S.mat("sl_iron_lit", "#a9b0c6", rough=.5, metal=.35)
    S.mat("sl_ash", "#c9a064", rough=.8)
    S.mat("sl_hide", "#7a4a2a", rough=.9)
    S.node("sledge", AWAY)
    S.add(lathe([(.001, 0), (.023, .005), (.021, .5), (.024, 1.0), (.001, 1.005)], 10), "sl_ash", node="sledge", ink=.006, keep_ink=True, edge=0)
    S.add(lathe([(.028, .60), (.028, .70)], 10), "sl_hide", node="sledge")
    S.add(box(.45, .25, .16, .022), "sl_iron", (0, .735, 0), node="sledge", ink=.007, keep_ink=True, edge=0)
    for sx in (-1, 1):
        S.add(box(.012, .20, .12, .004), "sl_iron_lit", (sx * .226, .76, 0), node="sledge")


def _far_town(S):
    """light houses, cypresses and olives behind the three rows of the town builder, so that a high camera never looks at bare land. Nothing here comes near a camera"""
    r = np.random.default_rng(305)
    walls = ("gt_pl_w", "gt_pl_o", "gt_pl_s", "gt_pl_r", "gt_pl_y", "gt_pl_w")
    shut = ("gt_blue", "gt_ox", "gt_green")
    k = 0
    for xf in (-28.5, -37.0, -46.0, -56.0, -67.5, -80.0, -94.0):       # fronts of the rows, further and further inland
        z = 72.0 - float(r.uniform(0, 5))
        while z > -60:
            w, d, h = float(r.uniform(6.0, 9.5)), float(r.uniform(5.4, 7.0)), float(r.choice([3.3, 5.2, 5.6, 6.0]))
            gap = float(r.choice([.6, .6, 1.6, 4.5]))
            if z - w < -60:
                break
            H = G.House(S, (xf - d / 2 + float(r.uniform(-.8, .8)), 0, z - w / 2), 90, w, d, h, walls[k % len(walls)], 0, 300 + k, None)
            H.door("front", w * (.3 if k % 2 else .7), mat=shut[k % 3])
            if h > 4:
                for u in (w * .25, w * .75):
                    H.window("front", u, 3.4, w=.8, h=1.05, shut=shut[k % 3])
            (H.flat if k % 4 == 3 else (lambda: H.gable(17, "x")) if k % 2 else (lambda: H.gable(18, "z")))()
            if r.random() < .45:
                G.cypress(S, (xf - d - float(r.uniform(1.0, 2.5)), .02, z - float(r.uniform(0, w))), float(r.uniform(7.5, 10.5)), 400 + k, 0)
            elif r.random() < .4:
                G.olive(S, (xf - d - float(r.uniform(1.0, 2.5)), .02, z - float(r.uniform(0, w))), float(r.uniform(4.0, 5.2)), 400 + k, 0)
            z -= w + gap
            k += 1


def siegewall(S):
    W.base(S)
    W.wall(S)
    W.outside(S)
    G.inside(S)
    _far_town(S)
    if S.opt.get("tower", True):
        TW.siege_tower(S, TOWER_AT, 180, "tower")
    _sledge(S)
    S.land = land


# ---------------------------------------------------------------- wet ground
def tx_mud(n=2048, seed=611, base="#6f4c2e", dark="#4a3020", light="#94693f", sky="#9db6c6", wet=.60):
    """churned wet earth: lumps with a lit edge, dark hollows, puddles that show the sky"""
    f = np.clip(T.noise(n, 7, seed, 5) * .7 + T.noise(n, 40, seed + 1, 3) * .3, 0, 1)
    x = T.paint(base, dark, light, f)
    gy, gx = np.gradient(cv2.GaussianBlur(f.astype(np.float32), (0, 0), 3))
    lit = np.clip((-gy - gx * .5) * 60, -1, 1)[..., None]
    x = x * (1 + .34 * lit)
    q = T.noise(n, 5, seed + 5, 4) + .16 * (T.noise(n, 26, seed + 6, 3) - .5)
    q = (q - q.min()) / (q.max() - q.min())
    k = np.clip((q - wet) / .012, 0, 1)[..., None]
    rim = np.clip(1 - np.abs(q - wet + .010) / .016, 0, 1)[..., None]
    rip = T.noise(n, 9, seed + 8, 3)
    pool = T.rgb("#6d7f88") * (1 - rip[..., None]) + T.rgb(sky) * rip[..., None]
    streak = np.clip((T.noise(n, 14, seed + 9, 2) - .70) * 9, 0, 1)[..., None]
    pool = pool * (1 - streak * .7) + T.rgb("#eef6f6") * streak * .7
    x = x * (1 - rim * .5)
    return T.done(x * (1 - k) + pool * k)


def mud_mats(S):
    if "mu_wet" in S.mats:
        return
    S.mat("mu_wet", "#ffffff", T.get(S.texdir, "mu_wet", tx_mud), 7.0, .30, bump=.55)
    S.mat("mu_damp", "#a88a64", T.get(S.texdir, "mu_wet", tx_mud), 9.0, .75, bump=.4)
    S.mat("mu_lump", "#6b482b", rough=.38)
    S.mat("mu_lump_d", "#54371f", rough=.38)
    S.mat("mu_water", "#ffffff", T.get(S.texdir, "mu_water", T.water, "#4e3a22", "#806240", "#d9c49a", 1024, 31), 1.4, .10, bump=.4, flow=(.10, .02))
    S.mat("mu_flow", "#b98f58", T.get(S.texdir, "wa_fall", J.paint), 1.0, .08, emit=.10)
    S.mat("mu_foam", "#d8bf92", rough=.3, emit=.08, alpha=.75)


def patch(S, node, x0, x1, half, y=.047, seed=5, mats=("mu_damp", "mu_wet"), lumps=170, tongue=True):
    """a wet place with ragged rims on a node of its own whose zero is the ground at x = 0, z = 0"""
    mud_mats(S)
    r = np.random.default_rng(seed)
    xs = np.linspace(x0, x1, 420)
    for k, mat in enumerate(mats):
        g = (.9 if k == 0 else 0)
        e = np.clip(np.minimum((xs - x0) / 3.2 + (.25 if tongue else 0), (x1 - xs) / 4.0), 0, 1) ** .6
        h = [half * e * (1 + .10 * np.sin(xs * .7 + s * 2 + 1) + .045 * np.sin(xs * 1.9 + s)) + (.22 * np.sin(xs * 4.3 + 3 * s + k) + .11 * np.sin(xs * 9.1 + s + 2 * k) + g * (.75 + .35 * np.sin(xs * 2.7 + s))) * e for s in (0, 1)]
        rows = [np.stack([xs, np.full(420, y - .012 * (1 - k)), -h[0] + (h[0] + h[1]) * u], 1) for u in np.linspace(0, 1, 5)]
        m = sheet(np.array(rows)).outward((0, -999, 0))
        m.uv = np.stack([m.v[:, 0] * .96 + m.v[:, 2] * .28, m.v[:, 2] * .96 - m.v[:, 0] * .28], 1)
        S.add(m, mat, node=node, shadow=False)
    xz = np.c_[r.uniform(x0 + 1, x1 - 2, lumps), r.uniform(-half, half, lumps)]
    s = r.lognormal(math.log(.085), .5, lumps).clip(.03, .26)
    for k, mat in enumerate(("mu_lump", "mu_lump_d")):
        q = np.arange(lumps) % 2 == k
        S.scatter(G._lump(70 + k, 8, 5, .2, .55), mat, np.c_[xz[q, 0], np.full(q.sum(), y), xz[q, 1]], np.c_[np.zeros(q.sum()), r.uniform(0, 360, q.sum()), np.zeros(q.sum())], np.c_[s[q] * 1.5, s[q] * .6, s[q]], node=node)


def ridge(S, node, places, seed=3, k=1.0):
    """earth squeezed up round wheels: places = [(x, z, half length, half width), ...] in the node's own metres"""
    mud_mats(S)
    S.node(node, AWAY)
    r = np.random.default_rng(seed)
    for j, (x, z, a, b) in enumerate(places):
        t = np.linspace(0, 2 * math.pi, 27)
        w = .30 * k * (1 + .35 * np.sin(t * 5 + j) + .25 * np.sin(t * 9 + 2 * j))
        rows = []
        for o, h in ((-.5, .0), (-.25, .7), (.1, 1.0), (.55, .55), (1.3, .02)):
            hh = .34 * k * h * (1 + .3 * np.sin(t * 7 + j * 2 + o))
            rows.append(np.stack([x + (a + o * w) * np.cos(t), hh, z + (b + o * w) * np.sin(t)], 1))
        m = sheet(np.array(rows)).outward((x, -9, z))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "mu_wet", node=node)
        n = 26
        tt = r.uniform(0, 6.28, n)
        s = r.uniform(.05, .17, n) * k
        S.scatter(G._lump(80 + j, 8, 5, .2, .7), "mu_lump", np.c_[x + (a + r.uniform(-.1, .5, n)) * np.cos(tt), .10 * k + r.uniform(0, .16, n) * k, z + (b + r.uniform(-.05, .4, n)) * np.sin(tt)], np.c_[tt * 0, tt * 57, tt * 0],
                  np.c_[s * 1.3, s * .8, s], node=node)


# ---------------------------------------------------------------- things
def balls(S, n=4, r=.24):
    for k in range(n):
        S.node(f"ball{k}", AWAY)
        m = G._lump(90 + k, 14, 9, .05, 1.0)
        m = m.move(scale=r / np.abs(m.v).max())
        S.add(m, ("cw_w1", "cw_grey", "cw_w5", "cw_grey2")[k % 4], node=f"ball{k}", ink=.010, **INK)


def toytower(S, node="toy", s=1.0):
    """a wooden model of the siege tower, .46 m high; its zero is the middle of its foot"""
    S.node(node, AWAY)
    A = near(S, node)
    S.mat("ty_wood", "#d8a45c", rough=.6)
    S.mat("ty_dark", "#7a4526", rough=.6)
    S.mat("ty_red", "#c23b2c", rough=.5)
    S.mat("ty_gold", "#e8b93a", rough=.35, metal=.5)
    for j in range(5):
        w = (.24 - .026 * j) * s
        A(box(w, .068 * s, w, .006), "ty_wood", (0, (.055 + .076 * j) * s, 0), ink=.006)
        A(box(w + .018 * s, .012 * s, w + .018 * s, .003), "ty_dark", (0, (.047 + .076 * j) * s, 0), ink=.004)
        for sx in (-1, 1):
            for sg in (-1, 1):
                A(box(.032 * s, .036 * s, .012 * s, .002), "ty_dark", (sx * w * .24, (.070 + .076 * j) * s, sg * w * .5), ink=0)
                A(box(.012 * s, .036 * s, .032 * s, .002), "ty_dark", (sg * w * .5, (.070 + .076 * j) * s, sx * w * .24), ink=0)
    A(box(.14 * s, .014 * s, .14 * s, .003), "ty_dark", (0, .430 * s, 0), ink=.004)
    A(tube([(0, .44 * s, 0), (0, .54 * s, 0)], .005 * s, 6), "ty_dark", ink=0)
    A(box(.075 * s, .042 * s, .008 * s, .002), "ty_red", (.040 * s, .495 * s, 0), ink=.004)
    for sx in (-1, 1):
        for sz in (-1, 1):
            A(cyl(.040 * s, .024 * s, seg=14).move((0, 0, 0), (90, 0, 0)), "ty_dark", (sx * .080 * s, .040 * s, sz * .125 * s - (.0 if sz > 0 else .024 * s)), ink=.005)
            A(sphere(.010 * s, 6, 4), "ty_gold", (sx * .080 * s, .040 * s, sz * .152 * s), ink=0)


JH, JR = .44, .30                                                 # handles of a jar: height over its foot, reach


def jar(S, node, mat="gt_clay", kind=0):
    """a two-handled water jar (kind 0) or a wooden slop bucket (kind 1), .56 m high, full of brown water. Zero = its foot"""
    S.node(node, AWAY)
    A = near(S, node)
    if kind == 0:
        A(lathe([(.001, 0), (.10, 0), (.115, .02), (.20, .16), (.238, .28), (.225, .37), (.165, .45), (.140, .49), (.150, .54), (.172, .56), (.160, .565), (.132, .52), (.001, .50)], 22), mat)
        for sx in (-1, 1):
            A(tube([(sx * .205, .30, 0), (sx * .275, .36, 0), (sx * .300, .44, 0), (sx * .245, .50, 0), (sx * .150, .505, 0)], .020, 8), mat, ink=.007)
        A(lathe([(.240, .265), (.243, .28), (.240, .295)], 22), "gt_glaze", ink=0)
        S.add(lathe([(.001, .508), (.128, .508)], 16), "mu_water", node=node, shadow=False)
    else:
        A(lathe([(.001, 0), (.17, 0), (.215, .40), (.225, .42), (.205, .42), (.200, .36), (.001, .36)], 18), "gt_wood")
        for y, r in ((.07, .184), (.33, .212)):
            A(lathe([(r, y - .02), (r + .010, y - .018), (r + .010, y + .018), (r, y + .02)], 18), "gt_iron", ink=.004)
        for sx in (-1, 1):
            A(box(.05, .16, .10, .01), "gt_wood_dk", (sx * .235, .34, 0), ink=.006)
            A(tube([(sx * .23, .44, 0), (sx * .30, .44, 0)], .020, 7), "gt_wood_dk", ink=.005)
        S.add(lathe([(.001, .385), (.205, .385)], 16), "mu_water", node=node, shadow=False)


def pigeons(S, spots):
    for k, (x, z, yaw) in enumerate(spots):
        G.pigeon(S, f"pg{k}", (x, .02, z), yaw, k % 2 == 0, 50 + k)


# ---------------------------------------------------------------- field
def field_land(x, z):
    return 0.0 if x > W.XO else land(x, z)


def siegefield(S):
    W.base(S)
    W.wall(S)
    W.outside(S)
    G.mats(S)
    TW.siege_tower(S, TOWER_AT, 180, "tower")
    S.node("mud", AWAY)
    patch(S, "mud", 2.3, 47, 14.5, seed=5, lumps=420)
    ridge(S, "squeeze", [(sx * 1.0, sz * 8.6, 1.55, .62) for sx in (-7.2, -2.4) for sz in (1, -1)], 3, 1.25)
    balls(S)
    toytower(S)
    S.land = field_land


# ---------------------------------------------------------------- the hole at work
PIPES = [(z, y) for y in (.50, 1.02) for z in (-.47, 0.0, .47)]   # the six pipes in the hole
PX = 1.95                                                         # middle of a pipe that lies in the hole: its spout looks out at x = 3.25
TRX, TRY = .34, 1.30                                              # the trough: middle, height of its rim


def trough(S):
    """a long wooden trough on trestles over the inner ends of the pipes"""
    S.node("trough", AWAY)
    A = near(S, "trough")
    z = 1.45
    A(box(.52, .05, 2 * z, .012), "gt_wood", (0, .90, 0))
    for sx in (-1, 1):
        A(box(.055, .36, 2 * z + .06, .012), "gt_wood", (sx * .27, .94, 0))
        A(box(.075, .035, 2 * z + .10, .010), "gt_wood_dk", (sx * .27, 1.295, 0), ink=.006)
    for sz in (-1, 1):
        A(box(.56, .36, .055, .012), "gt_wood_dk", (0, .94, sz * z))
    for k in (-1.2, -.4, .4, 1.2):
        A(box(.62, .06, .08, .01), "gt_wood_dk", (0, .86, k), ink=.006)
        for sx in (-1, 1):
            A(box(.075, .90, .075, .01), "gt_wood_dk", (sx * .27, 0, k), (0, 0, sx * 4), ink=.007)
    m = sheet(np.array([[(-.24, 1.20, -z + .03), (-.24, 1.20, z - .03)], [(.24, 1.20, -z + .03), (.24, 1.20, z - .03)]])).outward((0, -99, 0))
    m.uv = m.v[:, [2, 0]]
    S.add(m, "mu_water", node="trough", shadow=False)


def torch(S, x, z, h=1.95):
    A = near(S, "torches")
    A(tube([(x, 0, z), (x, h, z)], [.045, .035], 8), "gt_wood_dk", ink=.008)
    for k in range(3):
        a = k * 2.09 + .5
        A(tube([(x, .55, z), (x + .30 * math.cos(a), 0, z + .30 * math.sin(a))], .025, 6), "gt_wood_dk", ink=.006)
    A(lathe([(.05, 0), (.15, .10), (.17, .20), (.15, .20), (.04, .06)], 12), "gt_iron", (x, h, z), ink=.007)
    A(G._lump(5, 9, 6, .2, .7).move(scale=.13), "gt_torch", (x, h + .15, z), ink=0)
    S.lamp((x, h + .45, z + .05), "#ffb062", k=7, range=8, looks=("greeknight",))


TORCHES = ((-2.55, -2.3), (.72, -2.55), (-3.2, 3.0), (4.6, 2.5), (5.6, -3.0))
JET = dict(h=.96, r0=.066, vx=2.1)


def wallwork(S):
    W.base(S)
    looks.dome(S, "greeknight")
    W.wall(S)
    W.outside(S)
    G.inside(S)
    mud_mats(S)
    S.mat("gt_torch", "#ffb45a", rough=1, emit=1.4)
    S.node("torches", AWAY)
    for x, z in TORCHES:
        torch(S, x, z)
    S.node("mud", AWAY)
    patch(S, "mud", 2.3, 34, 9.0, seed=7, lumps=260)
    trough(S)
    for k in range(5):
        jar(S, f"jar{k}", ("gt_clay", "gt_clay", "gt_clay_p", "gt_clay_b", "gt_clay_d")[k], 1 if k == 1 else 0)
    S.node("fall", AWAY)                                          # the pouring stream over the trough: three of them, own parents
    for k in range(3):
        S.node(f"fall{k}", AWAY)
        J.pour(S, kit, f"fall{k}", f"fl{k}", .50, .050, vx=.45, mat="mu_flow", back=False)
    # all six jets on one node, one picture a frame, each jet in another phase
    S.node("gush", AWAY)
    for q in range(J.LOOP):
        n = f"gu_f{q}"
        S.node(n, (0, -900, 0), parent="gush")
        for j, (z, y) in enumerate(PIPES):
            h = y - .05
            ph = ((q + 5 * j) % J.LOOP) / J.FPS
            m = J.strand(kit, (PX + 1.28, h, 0), h, ph, 0, J.fall_time(h) + .012, j % 6, JET["r0"], late=.35, vx=JET["vx"])
            m2 = J.strand(kit, (PX + 1.28, h, 0), h, ph + .13, .10, J.fall_time(h) + .012, (j + 3) % 6, .022, vz=.12, dv=.14, off=.02, wide=0, vx=JET["vx"])
            g = J._sum([m, m2])
            o = g.move((0, .05, z), (0, 0, 0))
            o.uv = g.uv
            S.add(o, "mu_flow", node=n, shadow=False)
            x = PX + 1.28 + JET["vx"] * J.fall_time(h)
            for a, s in ((0, 1.7), (77, 1.1)):
                S.add(J._crown(kit, 0, 0, ph + a * .002).move((x, .06, z), (0, a, 0), (s, s * .9, s)), "mu_foam", node=n, shadow=False)
    xs = np.linspace(3.4, 13, 40)                                 # the brook that runs away from the hole
    w = .55 + .16 * (xs - 3.4) + .10 * np.sin(xs * 1.7)
    c = .25 * np.sin(xs * .6)
    m = sheet(np.array([np.stack([xs, np.full(40, .062), c + w * u], 1) for u in (-1, 0, 1)])).outward((0, -99, 0))
    m.uv = np.stack([-m.v[:, 0], m.v[:, 2]], 1)
    S.add(m, "mu_water", node="mud", shadow=False)
    S.land = land


# ---------------------------------------------------------------- the square
TABLE = (0, 0, 0)
TOP = .84                                                         # its top
CRANE = (-.62, TOP + .05, -.04)                                   # foot of the toy crane's mast
ARM, MAST, ROPE = 1.0, .40, .16


def tx_stone(lines=(), n=1024, seed=71):
    """a pale marble face with words cut into it"""
    x = T.paint("#e6dcc6", "#cfc2a6", "#f6f0e0", np.clip(T.noise(n, 5, seed, 5), 0, 1))
    if lines:
        im = Image.new("L", (n, n), 0)
        d = ImageDraw.Draw(im)
        size = int(n * .165)
        while size > 20 and max(d.textlength(t, font=GW._font(size)) for t in lines) > n * .92:
            size -= 6
        f = GW._font(size)
        for j, t in enumerate(lines):
            w = d.textlength(t, font=f)
            d.text(((n - w) / 2, n * (.10 + .28 * j)), t, 255, font=f)
        m = np.asarray(im, np.float32) / 255
        up, dn = np.roll(m, (-7, -5), (0, 1)), np.roll(m, (7, 5), (0, 1))
        x = x * (1 + .16 * np.clip(dn - m, 0, 1))[..., None]
        x = x * (1 - m[..., None]) + T.rgb("#7a4a2c") * m[..., None]
        x = x * (1 - .45 * (m * (1 - dn)))[..., None]
    return T.done(x)


def house_row(S, xf, side, zs, seed):
    """houses with their fronts on the line x = xf, looking towards the middle"""
    r = np.random.default_rng(seed)
    pl = ("gt_pl_w", "gt_pl_o", "gt_pl_r", "gt_pl_s", "gt_pl_y")
    sh = ("gt_blue", "gt_ox", "gt_green")
    for k, (z0, w, h) in enumerate(zs):
        d = 6.0
        near_ = z0 > -15
        H = G.House(S, (xf + side * d / 2, 0, z0), -90 * side, w, d, h, pl[(k + seed) % 5], 2 if near_ else 1, seed * 10 + k, ("gt_dado_r" if k % 2 else "gt_dado_b", 1.0) if near_ else None)
        H.door("front", w * (.30 if k % 2 else .68), mat=sh[k % 3])
        H.window("front", w * (.72 if k % 2 else .26), 1.2, w=.8, h=1.0, shut=sh[k % 3])
        if h > 4.4:
            for u in (.24, .52, .78):
                H.window("front", w * u, 3.5, w=.8, h=1.1, shut=sh[(k + 1) % 3])
        (H.flat if k % 3 == 2 else (lambda: H.gable(17, "x")))()
        if near_ and k % 2 == 0:
            G._awning(H.F, (w * .10, 0, d / 2), w * .55, 1.7, 2.35, 2.85, "gt_awn_" + "abc"[k % 3])
    del r


def stall(S, x, z, yaw, mat, seed):
    F = G.Fr(S, (x, 0, z), yaw)
    for sx in (-1, 1):
        for sz, h in ((-.7, 2.7), (.7, 2.25)):
            F.add(tube([(sx * 1.15, 0, sz), (sx * 1.15, h, sz)], .045, 7), "gt_pole", ink=.008)
    G._awning(F, (0, 0, -.75), 2.6, 1.9, 2.15, 2.72, mat)
    F.add(box(2.2, .07, .9, .012), "gt_wood", (0, .80, 0), ink=.009)
    for sx in (-1, 1):
        F.add(box(.08, .80, .8, .012), "gt_wood_dk", (sx * .95, 0, 0), ink=.007)
    for k, f in enumerate(("gt_f_grape", "gt_f_bread", "gt_f_grape")):
        G.basket(F, (-.72 + .72 * k, .87, .05), .95, f, 20 * k, seed=seed + k)
    G.pot(F, "amphora", (-1.45, 0, .45), (0, 20, 0), mat="gt_clay")
    G.pot(F, "hydria", (1.50, 0, .55), (0, 60, 0), mat="gt_clay_b", band="gt_glaze")
    G.sack(F, (.5, 0, .75), 40, .9, 5, seed=seed)
    G.basket(F, (-.35, 0, .85), 1.0, "gt_f_bread", 0, seed=seed + 7)


def temple(S, at, yaw=0, w=15.0, d=9.0, n=6, h=6.0):
    F = G.Fr(S, at, yaw)
    for k in range(4):
        o = .45 * (3 - k)
        F.add(box(w + 2 * o, .26, d + 2 * o, .02), "gt_marble", (0, .26 * k, 0), ink=.010)
    fy = 1.04
    xs = np.linspace(-w / 2 + .7, w / 2 - .7, n)
    G._colonnade(F, [(x, fy, d / 2 - .7) for x in xs], h, .46, 2, ink=.012)
    G._colonnade(F, [(sx * (w / 2 - .7), fy, z) for sx in (-1, 1) for z in (d / 2 - 3.0, d / 2 - 5.3)], h, .46, 1, ink=0)
    F.add(box(w - 3.6, h, d - 4.2, .02), "gt_pl_o", (0, fy, -1.0), ink=0)
    F.add(box(2.6, 4.4, .16, .02), "gt_blue", (0, fy, d / 2 - 3.06), ink=.012)
    for sx in (-1, 1):
        F.add(box(.28, 4.7, .24, .02), "gt_marble", (sx * 1.44, fy, d / 2 - 3.04), ink=.008)
        F.add(lathe([(.10, 0), (.16, .05), (.08, .2), (.07, 1.1), (.30, 1.3), (.34, 1.42), (.28, 1.42), (.02, 1.3)], 14), "gt_bronze", (sx * 2.9, fy, d / 2 - 1.7), ink=.008)
    F.add(box(3.2, .36, .26, .02), "gt_marble", (0, fy + 4.4, d / 2 - 3.04), ink=.008)
    top = G._entablature(F, -w / 2 + .1, w / 2 - .1, fy + h, d / 2 - .7, .96, 2, 1.36)
    F.add(box(w - .2, .99, d - 1.2, .02), "gt_marble", (0, fy + h, -.6), ink=0)
    R = F.sub((0, 0, 0), 90)
    hh = G._roof_gable(R, d + .6, w + .4, top, 15, .35, .3, 1, 176)
    z = d / 2 - .25
    m = Mesh([(-w / 2 + .1, top, z), (w / 2 - .1, top, z), (0, top + hh - .1, z)], [[0, 1, 2]])
    F.add(m.outward((0, top, -9)), "gt_paint_b")
    for x, s in ((0, 1.0), (-2.3, .62), (2.3, .62), (-4.2, .36), (4.2, .36)):       # gilt shields in the gable
        F.add(lathe([(.001, 0), (.60, 0), (.52, .05), (.30, .13), (.001, .16)], 20).move((0, 0, 0), (90, 0, 0), s), "gt_gold", (x, top + .22 + .62 * s, z + .02), ink=.010)
    return F


def square(S, end=False):
    O._base(S, ("greekday",), [-60, 60, .25, 70, -60, 60])
    S.mat("sky_greekday", "#ffffff", T.get(S.texdir, "cw_sky", W.sky_paint), 1.0, kind="sky")
    W.mats(S)
    G.mats(S)
    S.add(ground(130, 130, 1, y=0), "cw_pave")
    S.add(ground(900, 900, 1, y=-.05), "cw_earth", shadow=False)
    r = np.random.default_rng(91)
    n = 420                                                       # what lies about: pebbles, straw, chips of stone
    xz = np.c_[r.uniform(-12, 12, n), r.uniform(-12, 9, n)]
    S.scatter(G._lump(9, 6, 4, .2, .6), "gt_block", np.c_[xz[:200, 0], np.full(200, .006), xz[:200, 1]], np.c_[np.zeros(200), r.uniform(0, 360, 200), np.zeros(200)], r.uniform(.012, .045, 200))
    S.scatter(box(.16, .006, .010, .001), "gt_straw", np.c_[xz[200:, 0], np.full(220, .008), xz[200:, 1]], np.c_[np.zeros(220), r.uniform(0, 360, 220), np.zeros(220)], 1.0, shadow=False)
    zb = -24 if not end else -46
    house_row(S, -10.5, -1, [(5.6, 6.6, 5.6), (-1.6, 7.0, 3.4), (-8.8, 6.6, 6.0), (-16.2, 7.4, 5.2), (-24.2, 7.6, 6.0), (-32.4, 7.6, 5.0), (-40.6, 7.6, 6.0)], 3)
    house_row(S, 10.5 if not end else 12.0, 1, [(6.2, 6.8, 3.4), (-1.0, 6.8, 6.0), (-8.4, 7.2, 5.4), (-16.4, 7.6, 6.0), (-24.8, 7.8, 5.2), (-33.0, 7.6, 6.0), (-41.2, 7.6, 5.0)], 4)
    temple(S, (0, 0, zb))
    pl = ("gt_pl_w", "gt_pl_o", "gt_pl_r")
    for j, z in enumerate((zb - 12, zb - 21, zb - 31)):           # the town climbs behind the temple
        x = -46.0 + 3 * j
        k = 0
        while x < 46:
            w = float(r.uniform(6, 9))
            H = G.House(S, (x + w / 2, 1.2 * j, z), 0, w, 6, float(r.choice([4.6, 5.8, 6.6])), pl[(k + j) % 3], 0, 700 + 20 * j + k, None)
            for u in (.25, .75):
                H.window("front", w * u, 3.2, w=.8, h=1.05, shut="gt_blue" if k % 2 else "gt_ox")
            H.gable(17, "x")
            x += w + float(r.uniform(.3, 1.4))
            k += 1
    for x, z, h, s in ((-8.6, -12.4, 9, 3), (8.7, -12.6, 10, 4), (-9.0, -20.5, 11, 5), (9.6, -21, 10, 6), (-13, zb - 7, 13, 7), (13, zb - 7, 12, 8)):
        if not (end and abs(x) < 10.2 and z < -11):
            G.cypress(S, (x, 0, z), h, s, 1)
    if not end:
        G.olive(S, (-6.6, 0, -9.6), 4.4, 21, 2)
        G.olive(S, (6.9, 0, -10.8), 4.8, 22, 2)
        stall(S, -6.2, -4.6, 38, "gt_awn_a", 41)
        stall(S, 5.9, -5.2, -34, "gt_awn_b", 51)
        stall(S, 7.6, 1.8, -80, "gt_awn_c", 61)
    else:
        stall(S, -8.2, -4.0, 60, "gt_awn_a", 41)
        stall(S, 8.8, -5.0, -62, "gt_awn_b", 51)
    for sx in (-1, 1):                                            # two votive columns with bronze bowls
        for m, mat in G.column(3.0, .24, lod=2):
            S.add(m, mat, (sx * 4.3, .3, -13.6 if not end else -9.5), ink=.010, **INK)
        S.add(box(1.0, .30, 1.0, .02), "gt_marble", (sx * 4.3, 0, -13.6 if not end else -9.5), ink=.010, **INK)
        S.add(lathe([(.10, 0), (.14, .06), (.42, .26), (.46, .34), (.40, .34), (.02, .14)], 18), "gt_bronze", (sx * 4.3, 3.3, -13.6 if not end else -9.5), ink=.010, **INK)
    W._hills(S, "cw_hill_b", 8, 268, 335, 62, (-150, 118), sharp=.7) if "cw_hill_b" in S.mats else None
    S.mat("sq_hill", "#8fa07e", rough=1)
    S.mat("sq_hill2", "#9db4cc", rough=1)
    O.hills(S, "sqa", "sq_hill", 12, 110, 170, 26, (-120, 120), trees=60)
    O.hills(S, "sqb", "sq_hill2", 17, 230, 330, 62, (-120, 120), sharp=.7)
    pigeons(S, ((-2.6, 2.7, 20), (-3.0, 2.2, 140), (2.9, 3.1, 200), (3.3, -3.2, 90)))


def toycrane(S):
    """the marble table with the toy wall and the crane. Nodes: table, tc (turns on y: the mast), tc_arm (tilts on z: rot 0 = level), toy, bag"""
    S.node("table", TABLE)
    A = near(S, "table")
    A(box(2.10, .09, .92, .02), "gt_marble", (0, TOP - .09, 0), ink=.012)
    for sx in (-1, 1):
        A(box(.20, TOP - .09, .70, .03), "gt_marble", (sx * .78, 0, 0), ink=.012)
        A(lathe([(.09, 0), (.12, 0), (.12, .03), (.09, .03), (.09, 0)], 14), "gt_gold", (sx * .78, TOP - .22, .36), (90, 0, 0), ink=.005)
    # the toy wall runs away from us, with its battlements and a gate
    S.mat("ty_stone", "#e2b878", rough=.8)
    S.mat("ty_stone_d", "#b98a50", rough=.8)
    A(box(.13, .20, .80, .006), "ty_stone", (.02, TOP, 0), ink=.008)
    for k in range(4):
        for j in range(8):
            A(box(.136, .044, .092, .004), "ty_stone" if (j + k) % 3 else "ty_stone_d", (.02, TOP + .004 + .049 * k, -.35 + .1 * j + (.03 if k % 2 else 0) - .015), ink=.0025)
    for j in range(6):
        A(box(.13, .055, .07, .005), "ty_stone", (.02, TOP + .20, -.35 + .14 * j), ink=.006)
    for z in (-.40, .40):
        A(box(.20, .30, .16, .008), "ty_stone_d", (.02, TOP, z), ink=.008)
        for a in (-1, 1):
            for b in (-1, 1):
                A(box(.05, .05, .045, .004), "ty_stone", (.02 + a * .072, TOP + .30, z + b * .055), ink=.004)
    toytower(S)
    A(cyl(.17, .05, seg=20), "ty_dark", (CRANE[0], TOP, CRANE[2]), ink=.008)
    S.node("tc", CRANE)
    B = near(S, "tc")
    B(cyl(.12, .045, seg=20), "ty_wood", ink=.007)
    for sz in (-1, 1):
        B(tube([(0, .03, sz * .07), (0, MAST + .02, sz * .035)], .016, 7), "ty_wood", ink=.005)
    B(cyl(.026, .13, seg=10).move((0, -.065, 0), (90, 0, 0)), "ty_dark", (0, MAST, 0), ink=.005)
    B(tube([(-.02, .14, .07), (-.02, .14, .17)], .010, 6), "ty_dark", ink=.004)
    B(tube([(-.02, .14, .16), (-.02, .22, .16), (-.02, .22, .21)], .010, 6), "ty_gold", ink=.004)
    S.node("tc_arm", (0, MAST, 0), parent="tc")
    C = near(S, "tc_arm")
    for sz in (-1, 1):
        C(tube([(-.26, 0, sz * .030), (ARM, 0, sz * .012)], [.015, .010], 7), "ty_wood", ink=.005)
    for x in np.linspace(-.1, ARM - .1, 7):
        C(box(.012, .012, .06 - .03 * x, .002), "ty_dark", (x, -.006, 0), ink=0)
    C(box(.12, .12, .11, .012), "ty_dark", (-.27, -.07, 0), ink=.006)
    C(cyl(.024, .05, seg=12).move((0, -.025, 0), (90, 0, 0)), "ty_gold", (ARM, 0, 0), ink=.004)
    S.node("trope", AWAY)                                         # the rope from the tip down to the toy tower
    D = near(S, "trope")
    D(tube([(0, 0, 0), (0, -ROPE, 0)], .006, 6), "gt_rope", ink=0)
    for sx in (-1, 1):
        D(tube([(0, -ROPE, 0), (sx * .06, -ROPE - .07, 0)], .005, 5), "gt_rope", ink=0)


def tip(yaw, up):
    """world place of the tip of the toy crane's arm: yaw = turn of the mast, up = tilt of the arm (degrees)"""
    a, b = math.radians(yaw), math.radians(up)
    return np.array([CRANE[0] + ARM * math.cos(b) * math.cos(a), CRANE[1] + MAST + ARM * math.sin(b), CRANE[2] - ARM * math.cos(b) * math.sin(a)])


TOYTOP = .55                                                      # the rope ends here over the toy tower's foot


def bag(S):
    """the yearly pay: a leather bag, open, full of gold. Zero = its bottom; .34 high, handles as two ears at (+-.17, .20)"""
    S.node("bag", AWAY)
    S.mat("bg_hide", "#a8562c", rough=.6)
    S.mat("bg_gold", "#f0c040", rough=.28, metal=.6, emit=.10)
    A = near(S, "bag")
    A(lathe([(.001, 0), (.10, .005), (.165, .06), (.180, .13), (.150, .20), (.105, .235), (.118, .27), (.145, .30), (.128, .30), (.100, .26), (.001, .25)], 20), "bg_hide", ink=.010)
    A(lathe([(.108, .225), (.122, .235), (.108, .247)], 18), "gt_rope", ink=.004)
    r = np.random.default_rng(7)
    c = cyl(.034, .010, seg=14)
    for k in range(26):
        a, d = r.uniform(0, 6.28), .095 * math.sqrt(r.uniform(0, 1))
        A(c, "bg_gold", (d * math.cos(a), .285 + .055 * (1 - d / .1) + r.uniform(0, .012), d * math.sin(a)), (r.uniform(-28, 28), 0, r.uniform(-28, 28)), ink=.0035)
    for k in range(6):
        S.node(f"coin{k}", AWAY)
        S.add(c.move((0, -.005, 0)), "bg_gold", node=f"coin{k}", ink=.004, **INK)


def greeksquare(S):
    square(S)
    toycrane(S)
    bag(S)


LINES = ("THANK", "YOU", "ALL")                                   # setting "lines": other words for the stone
STONE = (.62, 0, -2.0)                                            # the carved stone: its foot


def towersquare(S):
    square(S, True)
    TW.siege_tower(S, (0, 0, -19.5), -90, "tower")
    S.add(box(2.3, .30, .95, .03), "gt_marble", (STONE[0], 0, STONE[2]), ink=.014, **INK)
    words = tuple(S.opt.get("lines", LINES))[:3]
    for k in range(len(words) + 1):
        S.node(f"stone{k}", (STONE[0], .30, STONE[2]) if k == 0 else AWAY)
        S.mat(f"sq_face{k}", "#ffffff", T.get(S.texdir, f"sq_face{k}", tx_stone, words[:k]), 1.0, .7, bump=.7)
        A = near(S, f"stone{k}")
        A(box(1.86, 1.42, .30, .03), "gt_marble", ink=.016)
        f = Mesh([(-.86, .06, .154), (.86, .06, .154), (.86, 1.36, .154), (-.86, 1.36, .154)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
        A(f, f"sq_face{k}", ink=0)
    S.node("chisel", AWAY)
    A = near(S, "chisel")
    A(cyl(.016, .24, seg=8).move((0, 0, 0), (0, 0, 0)), "gt_iron", ink=.006)
    A(cyl(.024, .05, seg=8), "gt_bronze", (0, .22, 0), ink=.005)
    S.node("mallet", AWAY)
    A = near(S, "mallet")
    A(tube([(0, -.10, 0), (0, .22, 0)], .017, 8), "gt_wood", ink=.006)
    A(box(.20, .13, .13, .02), "gt_wood_dk", (0, .20, 0), ink=.008)


# ---------------------------------------------------------------- the ships sail home
SHIP = (22.0, -.40, 121.0)


def sailhome(S):
    import wargalley as GA
    W.base(S)
    W.wall(S)
    W.outside(S)
    TW.siege_tower(S, (30, 0, 0), 180, "tower")
    S.room = [-120, 215, .2, 70, -100, 190]
    GA.galley(S, "ship", "king", SHIP, (0, 0, 0), True, True, True, 1, True, 0)
    for k, (x, z) in enumerate(((-24, 140), (52, 112), (78, 128))):
        GA.galley(S, f"flt{k}", "king", (x, -.40, z), (0, 0, 0), False, True, False, 5 + k, True, 10)
    S.land = field_land


# ---------------------------------------------------------------- today: a wet field and a loaded lorry
LANE = 3.4                                                        # the lane runs along x at this z


def wet_h(x, z):
    return 0.0


def mudlorry(S):
    import wheels as WH
    import works as WK
    O._base(S, ("warmday",), [-60, 60, .25, 50, -30, 50])
    GW.mats(S)
    G.mats(S)
    W.mats(S)
    S.mat("fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 120.0, .95)
    S.mat("far_blue", "#7ba3b4", rough=1)
    S.mat("far_green", "#5f9f76", rough=1)
    S.add(ground(420, 420, 1), "grass")
    L.ribbon(S, [(x, -7.5 + .5 * math.sin(x * .09)) for x in np.linspace(-70, 70, 80)], 5.0, L.road_mat(S, "dirt"), y=.018)
    S.node("mud", (0, 0, 0))
    patch(S, "mud", -7.5, 17, 5.2, y=.035, seed=9, lumps=300, tongue=False)
    r = np.random.default_rng(15)
    for z in np.arange(-4.4, 4.8, 1.1):                            # furrows: low ridges of wet earth
        xs = np.linspace(-5.2, 13.5, 60)
        rows = [np.stack([xs, .03 + h * (1 + .5 * np.sin(xs * 2.3 + z)), z + o + .06 * np.sin(xs * 1.3 + z)], 1) for o, h in ((-.26, 0), (-.10, .055), (.06, .06), (.24, 0))]
        m = sheet(np.array(rows)).outward((0, -99, 0))
        m.uv = m.v[:, [0, 2]]
        S.add(m, "mu_damp", shadow=False)
        n = 34
        S.scatter(GW._clump(7, 5, .22, .024, .058, .50, 2), "blade", np.c_[r.uniform(-5, 13, n), np.full(n, .05), z + r.normal(0, .06, n)], np.c_[np.zeros(n), r.uniform(0, 360, n), np.zeros(n)], r.uniform(.6, 1.1, n))
    inside = lambda x, z: ((np.abs(z) > 5.4 + .5 * np.sin(x * .9)) | (x < -7.0) | (x > 16.0)) & (np.abs(z + 7.5) > 2.9)
    GW.lawn(S, inside, None, (-16, 20, -12, 12), 15000, .26, 4, focus=(0, 5), fall=11)
    L.flowers(S, [(x, 0, z) for x, z in zip(r.uniform(-14, 18, 120), r.uniform(5.8, 10, 120))], .34, 3)
    L.rail_fence(S, (-20, 0, -10.6), (26, 0, -10.9))
    L.cottage(S, (-9.5, 0, -21), 12, 9, 6.4, 3.0, 2, "#f3ead2", "roof_red", "#3f7a8c", True, seed=1)
    L.barn(S, (10.5, 0, -22), -14)
    L.oak(S, (1.0, 0, -17.5), 9.0, 5, 420, 1.1)
    L.oak(S, (20, 0, -15), 8.0, 2, 300)
    for x, z in ((-4.6, -13.2), (4.6, -14.0), (17, -12.8)):
        WK.haystack(S, (x, 0, z), 1.5)
    L.telegraph(S, [(x, 0, -29) for x in range(-84, 90, 21)], 8.2, 0, drop=.7)
    O.far_trees(S, -70, 70, -44, 14, 9, 5)
    O.hills(S, "near", "fields", 12, 62, 150, 14, (-180, 180), trees=70)
    O.hills(S, "mid", "far_green", 17, 150, 240, 34, (-180, 180), sharp=.7)
    O.hills(S, "far", "far_blue", 23, 250, 350, 66, (-180, 180), sharp=.5)
    WH.log_truck(S, (-9, .03, 0), 0, "truck", "#d8452c", "#26303c", True)
    ridge(S, "squeeze", [(x, sz * .87, .60, .30) for x in (2.28, -1.85) for sz in (1, -1)], 4, .62)
    S.land = wet_h
