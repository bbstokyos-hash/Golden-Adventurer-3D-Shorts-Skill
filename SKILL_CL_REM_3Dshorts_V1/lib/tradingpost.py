"""A trading post in the far north at the end of winter: a log post with its yard, a propeller workshop in the open, two ski planes (skiplane.py), spruce
forest, a frozen river with a stern-wheeler locked in the ice. And a quiet gallery wall with a propeller on it. Everything is original and made by code.
Own materials start with "tp_", the others are the snow kit's (snowkit.py). The light list of all this is index_tradingpost.py.

PLACE tradingpost   (looks northday, northgold, northgrey; every other outdoor look works too)
  The level yard and landing field is x -34..44, z -10..14.6 at y = 0, the river's ice lies at y = -.7 from z = 17 to 58, the forest is behind (-z).
  Log post (-15, -6.5) with its sign, a pile of oak boards (-9.6, -2.2), workshop bench (-6, 2), glue fire (-10.6, 3.6), balance stand (-2.6, 3.4),
  planeA (4.5, -3.5) yaw 25, planeB (14, 8.4) yaw 180, the boat (-9, 31). The runway is the lane z = 8 to 11. Ground height: height(x, z) and hy(x, z).
  Settings:  "sign": words on the yard's sign (default TRADING POST);  "planes": two sets of settings for skiplane.skiplane(), such as
    [{"name": "JUNO", "reg": "SKI-1", "trim": "blue"}, {...}];  "without": ["planes", "boat"]
  Moving parts:
    planeA, planeB   with all their own parts, see skiplane.py
    bench            the two sawhorses; on it (their zero is the middle of the work surface, .86 up) wait 80 m down: bd0 .. bd6 seven boards,
                     blank the glued block in clamps, traced the block with a drawn outline, tracer the broken propeller to draw round, rough the hewn
                     one, finished the propeller, curlsA, curlsB, curlsC more and more shavings on the snow. bench_keys(...) shows them (z = -.2, nearer the men)
    planer, wrench, pencilN, brush, ladle, book, carryF (a whole propeller to carry), blade (the piece that flew off)   loose tools, 80 m down
    balprop          the propeller on the balance stand: shown at (-2.6, 1.08, 3.4) with rot x 90 = level; it swings and settles at 117 when one blade is heavier
    standA, standB   crates and a plank to stand on beside a nose; the zero is where the feet go, .95 up
    relics           two broken propellers leaning on the post's wall;  flag  (swing it)
    icesheet, floes  the river in winter (icesheet away, floes at [0, 0, 0] = broken ice on dark water);  slush, drop0 .. drop2  a thaw
  Standing points: work, boards, fire, pot, balance, field, bank, boat, relics, planeA_nose, planeB_nose, planeA, planeB, smoke1 (the chimney's mouth).
  Planing: a person at [-7.10, 0, 1.42] with "lean": .25, "stance": .6 and "grip": [["planer", [.13, .06, 0]], ["planer", [-.14, .08, 0]]], with
    strokes([.2, .8, 1.4]); nearer to the work the elbows jump, with a longer stroke the hand falls short.  Stirring: [["ladle", [0, -.32, 0]], None].
  Where people stood: at the bench (-7.10, 1.42) and (-5.0, 1.42), at the fire (-11.2, 3.55) and (-9.75, 3.15), at the scale (-3.4, 2.72) and (-3.4, 4.08).

PLACE gallery   (look indoor)   the propeller level on two brass brackets, a rope, framed pictures, a bench.
  Settings: "exhibit": "handmade" or "factory";  "plaque": words on the brass plate (default MADE BY HAND). Part: exhibit. Standing point: wall.
"""
import math

import numpy as np

import looks
import outdoors as O
import props as P
import skiplane as J
import snowkit as K
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, tube
from snowkit import _join, helix, loft, lump


def mats(S):
    """the snow kit's materials and a few of this module's own; call it first in a place of yours"""
    K.mats(S)
    S.mat("tp_curl", "#ecc88e", rough=.7)
    S.mat("tp_slab", "#c4e4f6", rough=.16, emit=.10)
    S.mat("tp_hill_w", "#dfe7f4", rough=1)
    S.mat("tp_hill_b", "#b7c9e8", rough=1)


class Grp:
    """a group of shapes built in its own metres, then stood somewhere and turned; or hung on a moving part"""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0, node=None, parent=None, rot=None):
        s.S, s.at, s.yaw, s.node = S, tuple(float(v) for v in at), yaw, node
        if node:
            S.node(node, at, rot or (0, yaw, 0), parent=parent)

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, **k):
        if tuple(at) != (0, 0, 0) or tuple(rot) != (0, 0, 0) or not np.isscalar(scale) or scale != 1.0:
            m = m.move(at, rot, scale)
        if s.node:
            s.S.add(m, mat, node=s.node, **k)
        else:
            s.S.add(m.move(rot=(0, s.yaw, 0)), mat, s.at, **k)

    def line(s, paths, w=.008):
        if s.node:
            s.S.line(paths, w, node=s.node)
        else:
            s.S.line(paths, w, s.at, (0, s.yaw, 0))

    def world(s, p):
        a = math.radians(s.yaw)
        return (s.at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), s.at[1] + p[1], s.at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))


ICICLE = lathe([(.002, -1.0), (.022, -.45), (.040, 0)], 6)


def icicles(g, a, b, n, seed=1, long=(.18, .62)):
    """a row of icicles hanging between two points"""
    r = np.random.default_rng(seed)
    a, b = np.array(a, float), np.array(b, float)
    sp = []
    for u in np.sort(r.uniform(0, 1, n)):
        L = r.uniform(*long) * (.6 + .4 * math.sin(u * math.pi))
        w = r.uniform(.7, 1.3)
        sp.append((a + (b - a) * u, (0, r.uniform(0, 360), 0), (w, L, w)))
    g.add(many(ICICLE, sp), "icicle", shadow=False)


def snowcap(g, w, d, at, th=.22, rot=(0, 0, 0), seed=1, lumps=5):
    """a pillow of snow lying on something flat"""
    g.add(box(w, th, d, min(th * .46, .12)), "snow_soft", at, rot)
    r = np.random.default_rng(seed)
    sp = [((at[0] + r.uniform(-.42, .42) * w, at[1] + th * .55, at[2] + r.uniform(-.38, .38) * d), (0, r.uniform(0, 360), 0), (lambda q: (q * 1.5, q * .55, q * 1.2))(r.uniform(.12, .22) * min(w, d, 2.0))) for _ in range(lumps)]
    if rot == (0, 0, 0) and lumps:
        g.add(many(lump(1, .6, 10, 6), sp), "snow_soft")


def antlers(g, at, s=1.0, rot=(0, 0, 0)):
    """broad antlers: a broad palm each side with points along its edge"""
    ms = []
    for sd in (-1, 1):
        ms.append(tube([(0, 0, 0), (sd * .16, .05, .02), (sd * .34, .16, .04)], [.040, .036, .034], 7))
        ms.append(sphere(1, 12, 7).move((sd * .58, .34, .05), (0, 0, sd * -28), (.32, .22, .05)))
        for k, a in enumerate(np.linspace(-20, 115, 6)):
            q = math.radians(a)
            b = np.array([sd * (.58 + .27 * math.cos(q)), .34 + .19 * math.sin(q) + .05 * math.cos(q), .05])
            e = b + [sd * .20 * math.cos(q + .25), .22 * math.sin(q + .25) + .04, .03]
            ms.append(tube([b - (e - b) * .3, e], [.040, .012], 6))
        ms.append(tube([(sd * .30, .13, .04), (sd * .36, .10, .22), (sd * .42, .16, .34)], [.028, .02, .006], 5))
    g.add(_join(ms).move(rot=rot, scale=s), "antler", at)
    g.add(sphere(.10, 10, 6).move(scale=(1.0 * s, .8 * s, .7 * s)), "leather_dk", at)


def barrel(g, at, s=1.0, snow=True, seed=1):
    g.add(lathe([(.25, 0), (.31, .22), (.33, .45), (.31, .68), (.25, .9)], 16).move(scale=s), "pine_w", at)
    g.add(cyl(.245, .02, seg=16).move((0, .86 * s, 0), scale=s), "pine_w", at)
    g.add(_join([lathe([(R + .006, y), (R + .010, y + .045)], 16) for y, R in ((.08, .272), (.30, .322), (.56, .322), (.78, .272))]).move(scale=s), "iron", at)
    if snow:
        g.add(lump(.25 * s, .5, 12, 6), "snow_soft", (at[0], at[1] + .88 * s, at[2]))


def firewood(g, at, rows=4, cols=9, L=.8, seed=1, rot=0):
    r = np.random.default_rng(seed)
    sp, ends = [], []
    for j in range(rows):
        for i in range(cols - j % 2):
            x, y, rr = (i - cols / 2 + .5 + .5 * (j % 2)) * .2, .1 + j * .175, r.uniform(.085, .105)
            z = r.uniform(-.04, .04)
            sp.append(((x, y, z - L / 2), (90, 0, 0), (rr / .1, 1, rr / .1)))
            ends += [((x, y, z + L / 2), (90, 0, 0), rr / .1), ((x, y, z - L / 2 - .012), (90, 0, 0), rr / .1)]
    g.add(many(cyl(.1, L, seg=8), sp).move(rot=(0, rot, 0)), "log", at)
    g.add(many(cyl(.082, .012, seg=8), ends).move(rot=(0, rot, 0)), "log_end", at)
    g.add(box(cols * .2 + .1, .16, L + .1, .07).move(rot=(0, rot, 0)), "snow_soft", (at[0], at[1] + rows * .175 + .03, at[2]))


def bales(g, at, n=3, seed=1):
    r = np.random.default_rng(seed)
    for k in range(n):
        p = (at[0] + (k % 2) * .9 - .45 * (n > 1), at[1] + (k // 2) * .52, at[2] + r.uniform(-.06, .06))
        g.add(box(.82, .5, .56, .12), "fur_m", p, (0, r.uniform(-8, 8), 0))
        g.add(_join([tube([(x, .02, -.29), (x, .26, -.30), (x, .50, -.2), (x, .51, .2), (x, .26, .30), (x, .02, .29)], .014, 4) for x in (-.2, .2)]), "rope_p", p)


def snowshoes(g, at, rot=(0, 0, 0)):
    a = np.linspace(0, 2 * np.pi, 26)
    loop = np.stack([np.sin(a) * .19 * (1 - .35 * (np.cos(a) < 0) * np.cos(a) ** 2), .46 + np.cos(a) * .46 - .2 * np.clip(-np.cos(a), 0, 1) ** 3, a * 0], 1)
    m = _join([tube(loop, .016, 5, caps=False), tube([(0, .0, 0), (0, -.26, 0)], .022, 5), tube([(-.16, .62, 0), (.16, .62, 0)], .013, 4), tube([(-.17, .36, 0), (.17, .36, 0)], .013, 4)])
    web = _join([tube([(x, .37, 0), (x * .9, .61, 0)], .005, 3, caps=False) for x in np.linspace(-.13, .13, 5)] + [tube([(-.16, y, 0), (.16, y, 0)], .005, 3, caps=False) for y in np.linspace(.40, .58, 4)])
    for dx, rz in ((-.14, 9), (.16, -7)):
        g.add(m.move((dx, 0, 0), (0, 0, rz)).move(rot=rot), "ski_wood", at)
        g.add(web.move((dx, 0, 0), (0, 0, rz)).move(rot=rot), "rope_p", at, shadow=False)


def toboggan(g, at, rot=(0, 0, 0), L=2.6, w=.42):
    """a freight toboggan: thin oak boards, the front curled right over"""
    path = [(x, 0) for x in np.linspace(0, L - .5, 6)]
    for a in np.radians(np.linspace(15, 250, 12)):
        path.append((L - .5 + math.sin(a) * .24, .24 - math.cos(a) * .24))
    path = np.array(path)
    d = np.gradient(path, axis=0)
    nr = np.stack([-d[:, 1], d[:, 0]], 1)
    nr /= np.linalg.norm(nr, axis=1)[:, None]
    rings = [np.array([[p[0] + n[0] * .011, p[1] + n[1] * .011, -w / 2], [p[0] + n[0] * .011, p[1] + n[1] * .011, w / 2], [p[0] - n[0] * .011, p[1] - n[1] * .011, w / 2], [p[0] - n[0] * .011, p[1] - n[1] * .011, -w / 2]]) for p, n in zip(path, nr)]
    m = loft(rings)
    m.uv = m.uv[:, ::-1]
    parts = [(m.outward(), "oak_board"), (many(box(.05, .03, w + .02, .006), [((x, .012, 0), (0, 0, 0), 1.0) for x in np.linspace(.25, L - .7, 5)]), "pine_w"),
             (_join([tube([(.25, .05, sz * w * .46), (L - .7, .05, sz * w * .46), (L - .42, .40, sz * w * .46)], .010, 4) for sz in (-1, 1)]), "rope_p")]
    for m, mat in parts:
        g.add(m.move(rot=rot), mat, at)


def board_stack(g, at, n=9, L=3.0, seed=1, yaw=0):
    """sawn oak sled boards waiting in a stack, on two bearers"""
    r = np.random.default_rng(seed)
    ms = []
    for k in range(n):
        ms.append(box(L * r.uniform(.94, 1.0), .028, .24, .004).move((r.uniform(-.05, .05), .12 + k * .030, r.uniform(-.025, .025)), (0, r.uniform(-1.6, 1.6), 0)))
    bx = _join(ms)
    bx.uv = np.stack([bx.v[:, 0], bx.v[:, 2] + bx.v[:, 1] * 3], 1)
    g.add(bx.move(rot=(0, yaw, 0)), "oak_board", at)
    g.add(many(box(.12, .12, .5, .01), [((x, 0, 0), (0, 0, 0), 1.0) for x in (-L * .32, L * .32)]).move(rot=(0, yaw, 0)), "pine_w", at)


def hide_frame(g, at, yaw=0, w=2.2, h=2.3):
    """a hide laced into a pole frame to dry"""
    fr = _join([tube([(sx * w / 2, 0, 0), (sx * w / 2, h, 0)], .05, 7) for sx in (-1, 1)] + [tube([(-w / 2 - .15, y, 0), (w / 2 + .15, y, 0)], .042, 7) for y in (.35, h - .1)])
    g.add(fr.move(rot=(0, yaw, 0)), "log", at)
    a = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    rr = 1 + .16 * np.sin(a * 4) + .10 * np.sin(a * 2 + 1)
    P = np.stack([np.cos(a) * w * .36 * rr, (.35 + h - .1) / 2 + np.sin(a) * h * .32 * rr, a * 0], 1)
    V = np.vstack([[[0, (.35 + h - .1) / 2, 0]], P])
    tri = [[0, 1 + k, 1 + (k + 1) % 22] for k in range(22)]
    hide = Mesh(V, tri, uv=V[:, :2]) + Mesh(V, [t[::-1] for t in tri], uv=V[:, :2])
    g.add(hide.move(rot=(0, yaw, 0)), "hide", at)
    lace = []
    for p in P[::2]:
        e = np.array([np.clip(p[0] * 1.6, -w / 2, w / 2), np.clip((p[1] - 1.3) * 1.5 + 1.3, .35, h - .1), 0])
        lace.append(tube([p, e], .008, 3, caps=False))
    g.add(_join(lace).move(rot=(0, yaw, 0)), "rope_p", at, shadow=False)


def sign(g, at, text, w=2.8, h=.62, yaw=0, name="tp_sign", post=2.3):
    """a solid painted board on two posts, lettered on both faces"""
    S = g.S
    gg = Grp(S, g.world(at), g.yaw + yaw)
    gg.add(_join([cyl(.07, post, seg=8).move((sx * (w / 2 - .22), 0, -.07)) for sx in (-1, 1)]), "log")
    gg.add(box(w, h, .07, .012), "cream_p", (0, post - h - .12, 0))
    gg.add(_join([box(w + .08, .06, .10, .01).move((0, y, 0)) for y in (post - h - .16, post - .14)] + [box(.06, h + .06, .10, .01).move((sx * w / 2, post - h - .14, 0)) for sx in (-1, 1)]), "red_p")
    tname = T.get(S.texdir, name, J.text_tex, text, 1024, 220, "#1c1a22")
    S.mat(name, "#ffffff", tname, 1.0, .6, alpha=.995)
    y0, y1 = post - h - .08, post - .16
    for sd in (1, -1):
        V = [[-sd * w * .46, y0, sd * .041], [sd * w * .46, y0, sd * .041], [sd * w * .46, y1, sd * .041], [-sd * w * .46, y1, sd * .041]]
        gg.add(Mesh(V, [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), name, shadow=False)
    snowcap(gg, w + .2, .22, (0, post - .1, 0), .14, lumps=0)


def log_house(S, at, yaw, w=9.0, d=6.0, h=3.0, pitch=33.0, door=0.0, wins=(-2.7, 2.7), porch=True, chimney=True, seed=1, side_win=True):
    """a squared-log building with a snow-loaded roof, icicles, a plank door and lit windows; its front looks along its own +z"""
    g = Grp(S, at, yaw)
    r = .15
    n = int(round(h / (2 * r)))
    top = n * 2 * r
    ys = [r + 2 * r * k for k in range(n)]
    Lx, Lz = w + .7, d + .7
    g.add(many(cyl(r, Lx, seg=10), [((-Lx / 2, y, sz * d / 2), (0, 0, -90), 1.0) for y in ys for sz in (-1, 1)]), "log")
    g.add(many(cyl(r, Lz, seg=10), [((sx * w / 2, y + r, -Lz / 2), (90, 0, 0), 1.0) for y in ys[:-1] for sx in (-1, 1)]), "log")
    e1 = [((sx * Lx / 2 - (.012 if sx < 0 else 0), y, sz * d / 2), (0, 0, -90), 1.0) for y in ys for sz in (-1, 1) for sx in (-1, 1)]
    e2 = [((sx * w / 2, y + r, sz * Lz / 2 - (.012 if sz < 0 else 0)), (90, 0, 0), 1.0) for y in ys[:-1] for sx in (-1, 1) for sz in (-1, 1)]
    g.add(many(cyl(r * .84, .012, seg=10), e1 + e2), "log_end")
    g.add(box(w - .1, top, d - .1, .01), "pit")
    over = .75
    tn = math.tan(math.radians(pitch))
    gh = (d / 2 + .16) * tn
    for sx in (-1, 1):                                            # plank gables
        g.add(extrude([(-d / 2 - .16, 0), (d / 2 + .16, 0), (0, gh)], .10).move(rot=(0, 90, 0)), "pine_w", (sx * w / 2, top, 0))
        g.line([[(sx * (w / 2 + .052), top + gh * (1 - abs(z) / (d / 2 + .16)) - .02, z), (sx * (w / 2 + .052), top + .01, z)] for z in np.arange(-d / 2, d / 2 + .01, .42)], .008)
    yr, ye = top + (d / 2) * tn + .08, top - over * tn + .08
    sl = (d / 2 + over) / math.cos(math.radians(pitch))
    rr = np.random.default_rng(seed)
    for sz in (-1, 1):
        zc, yc = sz * (d / 2 + over) / 2, (yr + ye) / 2
        g.add(box(w + 1.3, .09, sl, .01), "pine_w", (0, yc - .05, zc), (sz * pitch, 0, 0))
        g.add(box(w + 1.5, .34, sl + .2, .15), "snow_soft", (0, yc + .03, zc), (sz * pitch, 0, 0))
        pts = [g.world((x, ye + .12 + rr.uniform(-.03, .05), sz * (d / 2 + over + rr.uniform(-.1, .04)))) for x in np.linspace(-w / 2 - .5, w / 2 + .5, 13)]
        K.drift_lumps(S, pts, seed + 3 + sz, (.22, .40))
        icicles(g, (-w / 2 - .6, ye - .04, sz * (d / 2 + over + .06)), (w / 2 + .6, ye - .04, sz * (d / 2 + over + .06)), 34, seed + 8 + sz)
    K.drift_lumps(S, [g.world((x, yr + .22, rr.uniform(-.08, .08))) for x in np.linspace(-w / 2 - .4, w / 2 + .4, 9)], seed + 5, (.26, .42))
    zf = d / 2 + r * .72
    # door
    g.add(box(1.22, 2.12, .14, .012), "pine_w", (door, 0, zf - .03))
    g.add(box(1.0, 1.98, .10, .008), "oak_board", (door, .02, zf + .02))
    g.add(many(box(1.0, .11, .03, .006), [((door, y, zf + .08), (0, 0, 0), 1.0) for y in (.3, 1.0, 1.7)]), "pine_w")
    g.add(box(.05, .16, .06, .01), "iron", (door + .36, .98, zf + .10))
    g.add(many(box(.22, .05, .02, .004), [((door - .40, y, zf + .10), (0, 0, 0), 1.0) for y in (.32, 1.02, 1.72)]), "iron")
    g.add(box(1.5, .14, .7, .03), "pine_w", (door, 0, zf + .42))
    g.add(box(1.5, .10, .7, .05), "snow_soft", (door, .13, zf + .42))
    for x in wins:                                                # windows: lamp light inside, snow on the sill
        g.add(box(1.16, 1.0, .16, .012), "pine_w", (x, 1.05, zf - .04))
        g.add(box(.96, .80, .06, .006), "warm_win", (x, 1.15, zf + .03))
        g.add(_join([box(.045, .80, .03, .004).move((0, 1.15, 0)), box(.96, .045, .03, .004).move((0, 1.53, 0))]), "pine_w", (x, 0, zf + .07))
        g.add(box(1.24, .07, .14, .01), "pine_w", (x, 1.02, zf + .08))
        g.add(lump(1, .5, 10, 6).move(scale=(.56, .14, .12)), "snow_soft", (x, 1.10, zf + .09))
    if side_win:
        for sx in (-1, 1):
            g.add(box(.16, 1.0, 1.16, .012), "pine_w", (sx * (w / 2 + r * .7 - .04), 1.05, 0))
            g.add(box(.06, .80, .96, .006), "warm_win", (sx * (w / 2 + r * .7 + .03), 1.15, 0))
            g.add(_join([box(.03, .80, .045, .004).move((0, 1.15, 0)), box(.03, .045, .96, .004).move((0, 1.53, 0))]), "pine_w", (sx * (w / 2 + r * .7 + .07), 0, 0))
    if porch:                                                     # a little roof on two posts over the door
        g.add(_join([cyl(.075, 2.3, seg=8).move((door + sx * .95, 0, zf + 1.25)) for sx in (-1, 1)]), "log")
        g.add(box(2.5, .08, 1.7, .01), "pine_w", (door, 2.36, zf + .62), (14, 0, 0))
        g.add(box(2.62, .26, 1.8, .12), "snow_soft", (door, 2.42, zf + .62), (14, 0, 0))
        icicles(g, (door - 1.25, 2.20, zf + 1.48), (door + 1.25, 2.20, zf + 1.48), 12, seed + 20, (.12, .36))
    if chimney:
        cx, cz = w * .28, -d * .12
        cy = yr - abs(cz) * tn - .3
        g.add(box(.78, 1.5, .78, .03), "stone_p", (cx, cy, cz))
        g.add(box(.9, .14, .9, .03), "stone_p", (cx, cy + 1.42, cz))
        g.add(box(.5, .05, .5, .01), "soot", (cx, cy + 1.56, cz))
        g.add(lump(1, .5, 10, 6).move(scale=(.5, .16, .2)), "snow_soft", (cx, cy + 1.55, cz - .32))
        S.spot(f"smoke{seed}", g.world((cx, cy + 1.7, cz)))
    # the snow lies banked up against the walls
    pts = [g.world((x, -.05, sz * (d / 2 + .5 + rr.uniform(0, .3)))) for sz in (-1, 1) for x in np.linspace(-w / 2 - .4, w / 2 + .4, 9) if not (sz > 0 and abs(x - door) < 1.3)]
    pts += [g.world((sx * (w / 2 + .5 + rr.uniform(0, .3)), -.05, z)) for sx in (-1, 1) for z in np.linspace(-d / 2, d / 2, 6)]
    K.drift_lumps(S, pts, seed + 30, (.5, .95))
    return g, dict(top=top, zf=zf, ye=ye, yr=yr)


def church(S, at, yaw=0):
    """a church far behind: white boards, a small steeple"""
    g = Grp(S, at, yaw)
    g.add(box(6, 4.2, 10, .03), "cream_p")
    g.add(extrude([(-3.1, 0), (3.1, 0), (0, 2.6)], 10.4), "snow_soft", (0, 4.2, 0))
    g.add(box(2.2, 7.2, 2.2, .03), "cream_p", (0, 0, 5.4))
    g.add(lathe([(1.7, 0), (.02, 3.4)], 4).move(rot=(0, 45, 0)), "snow_soft", (0, 7.2, 5.4))
    g.add(_join([box(.09, 1.3, .09, .01), box(.7, .09, .09, .01).move((0, .85, 0))]), "black_p", (0, 10.5, 5.4))
    g.add(many(box(.7, 1.5, .08, .01), [((x, 1.6, 6.52), (0, 0, 0), 1.0) for x in (0,)] + [((sx * 3.02, 1.7, z), (0, 90, 0), 1.0) for sx in (-1, 1) for z in (-3, 0, 3)]), "warm_win")


# ---------------------------------------------------------------- workshop
BENCH_H = .86


def sawhorses(S, at, yaw, node="bench"):
    """two sawhorses; the work lies across them. The node's zero is the middle of the work surface"""
    g = Grp(S, (at[0], BENCH_H, at[2]), yaw, node)
    for x in (-.95, .95):
        g.add(box(.11, .10, 1.0, .01), "pine_s", (x, -.10, 0))
        g.add(_join([tube([(x + sx * .05, -.08, sz * .34), (x + sx * .26, -BENCH_H, sz * .46)], .032, 6) for sx in (-1, 1) for sz in (-1, 1)]), "pine_s")
        g.add(_join([tube([(x - .2, -.52, sz * .41), (x + .2, -.52, sz * .41)], .020, 5) for sz in (-1, 1)]), "pine_s")
    return g


def clamp(g, x, h=.26, d=.30):
    """a wooden handscrew: two jaws, two threaded spindles with handles"""
    g.add(_join([box(.07, .07, d + .22, .008).move((x, y, 0)) for y in (-.075, h + .005)]), "pine_w")
    g.add(_join([tube([(x, -.16, z), (x, h + .16, z)], .014, 6) for z in (-d / 2 - .04, d / 2 + .04)]), "steel")
    g.add(_join([cyl(.028, .12, seg=8).move((x, y, z)) for z, y in ((-d / 2 - .04, h + .12), (d / 2 + .04, -.24))]), "pine_w")


def prop_flat(parts, rz=-90):
    """a propeller turned so it lies flat: blades along x, shaft upright"""
    return [(m.move(rot=(0, 0, rz)), mat) for m, mat in parts]


def workshop(S, at, yaw):
    """everything the propeller is made from and with. Parts hang on 'bench' and wait 80 m underground until a shot shows them:
    bd0..bd6 boards, blank (glued block in clamps), traced (block with the outline), tracer (the broken propeller lying on it),
    rough (hewn to shape), finished (the propeller), curlsA/B/C (shavings on the snow)"""
    b = sawhorses(S, at, yaw)
    L, Wd, Hh = 2.96, .25, .22
    N = 7
    for k in range(N):
        g = Grp(S, (0, -80, 0), 0, f"bd{k}", "bench", rot=(0, 0, 0))
        m = box(L, Hh / N - .002, Wd, .003)
        m.uv = np.stack([m.v[:, 0], m.v[:, 2] + m.v[:, 1] * 4 + k * .37], 1)
        g.add(m, "oak_board")

    def block(g, lines=False):
        m = box(L, Hh, Wd, .004)
        m.uv = np.stack([m.v[:, 0] * .5 + m.v[:, 2] * .2, m.v[:, 1] / Hh * (7 / 6.0)], 1)      # seven boards: six glue lines on every side
        g.add(m, "oak_lam")
        top = box(L - .01, .004, Wd - .01, .001)
        top.uv = np.stack([top.v[:, 0], top.v[:, 2]], 1)
        g.add(top, "oak_board", (0, Hh - .002, 0))
    g = Grp(S, (0, -80, 0), 0, "blank", "bench", rot=(0, 0, 0))
    block(g)
    r = np.random.default_rng(5)
    g.add(many(sphere(.011, 6, 4), [((x, Hh / N * k - .006, sz * (Wd / 2 + .003)), (0, 0, 0), (r.uniform(.7, 1.3), r.uniform(1.6, 4.2), .55)) for k in range(1, N) for x in r.uniform(-L / 2, L / 2, 5) for sz in (-1, 1)]), "glue", shadow=False)   # glue squeezed out of the joints, a few drips
    for x in (-1.25, -.45, .45, 1.25):
        clamp(g, x, Hh, Wd)
    g = Grp(S, (0, -80, 0), 0, "traced", "bench", rot=(0, 0, 0))
    block(g)
    out = []
    for sd in (-1, 1):                                            # the pencil line: the outline of a propeller seen from above
        xs = np.linspace(.12, L / 2 - .03, 22)
        wv = np.array([(.15 + .30 * math.sin(math.pi * min(1, (x / (L / 2)) * .98) ** .82) ** 1.1) * (1 - .55 * max(0, x / (L / 2) - .86) / .14) for x in xs]) * .40
        out.append([(sd * x, Hh + .004, w_) for x, w_ in zip(xs, wv)] + [(sd * x, Hh + .004, -w_ * .8) for x, w_ in zip(xs[::-1], wv[::-1])])
    a = np.linspace(0, 2 * np.pi, 20)
    out.append([(math.cos(q) * .12, Hh + .004, math.sin(q) * .12) for q in a])
    S.line(out, .012, node="traced", mat="pencil")
    g = Grp(S, (0, -80, 0), 0, "tracer", "bench", rot=(0, 0, 0))
    hub, piece = J.prop_broken()
    for m, mat in prop_flat(hub, 90):
        g.add(m, mat)
    g = Grp(S, (0, -80, 0), 0, "rough", "bench", rot=(0, 0, 0))
    bl = J._blade(fat=1.42, m=6, n=12).flat()
    bl.uv = np.stack([bl.v[:, 1], bl.v[:, 0] * 4 + bl.v[:, 2] * 4], 1)
    for m, mat in prop_flat([(bl, "oak_lam"), (bl.move(rot=(180, 0, 0)), "oak_lam"), (cyl(.20, .26, seg=8).move((-.13, 0, 0), (0, 0, -90)).flat(), "oak_lam")]):
        g.add(m, mat, (0, .13, 0))
    g = Grp(S, (0, -80, 0), 0, "finished", "bench", rot=(0, 0, 0))
    for m, mat in prop_flat(J.propeller("handmade")):
        g.add(m, mat, (0, .125, 0))
    for nm, sd in (("curlsA", 1), ("curlsB", 2), ("curlsC", 3)):  # shavings, more of them each time
        g = Grp(S, (0, -80, 0), 0, nm, "bench", rot=(0, 0, 0))
        r = np.random.default_rng(40 + sd)
        ms = []
        for _ in range(16 + sd * 8):
            c = helix(r.uniform(.03, .055), r.uniform(1.2, 3.2), r.uniform(.03, .06), r.uniform(.025, .04))
            c = c + Mesh(c.v, c.i[:, ::-1])
            ms.append(c.move((r.normal(0, .75), -BENCH_H + r.uniform(.03, .08) + .05 * (sd - 1) * r.uniform(0, 1), r.normal(.1, .34)), (r.uniform(0, 360), r.uniform(0, 360), r.uniform(0, 360))))
        g.add(_join(ms), "tp_curl", shadow=False)
    S.spot("work", (at[0], 0, at[2]), yaw)
    return b


def tools(S):
    """loose tools, each its own moving part, waiting underground: planer, wrench, pencilN, brush, ladle, book, carryF (a whole factory propeller to carry)"""
    g = Grp(S, (0, -80, 0), 0, "planer")                         # jack plane: zero at the middle of the sole
    g.add(box(.42, .075, .075, .008), "pine_w")
    g.add(box(.02, .12, .06, .003), "steel_lt", (.03, .06, 0), (0, 0, -42))
    g.add(box(.06, .09, .05, .01), "pine_w", (.06, .07, 0), (0, 0, -30))
    g.add(_join([tube([(-.14, .07, 0), (-.16, .15, 0), (-.10, .18, 0)], .017, 6), cyl(.022, .07, seg=8).move((.15, .07, 0))]), "oak_end")
    g = Grp(S, (0, -80, 0), 0, "wrench")
    g.add(_join([box(.30, .022, .04, .006).move((0, -.011, 0)), cyl(.045, .022, seg=8).move((.17, -.011, 0)), cyl(.03, .022, seg=8).move((-.16, -.011, 0))]), "steel_lt")
    g.add(cyl(.024, .028, seg=6).move((.17, -.014, 0)), "iron")
    g = Grp(S, (0, -80, 0), 0, "pencilN")
    g.add(cyl(.011, .16, seg=6), "brass_p")
    g.add(lathe([(.001, -.03), (.011, 0)], 6), "oak_end")
    g = Grp(S, (0, -80, 0), 0, "brush")
    g.add(cyl(.016, .22, seg=6).move((0, .07, 0)), "pine_w")
    g.add(box(.07, .08, .03, .006), "black_p")
    g.add(box(.075, .035, .034, .006), "glue", (0, -.012, 0))
    g = Grp(S, (0, -80, 0), 0, "ladle")                          # zero at the top of the handle; the bowl hangs below
    g.add(tube([(0, 0, 0), (0, -.82, 0)], .016, 6), "iron")
    g.add(lathe([(.012, -.94), (.075, -.90), (.085, -.82)], 10), "iron")
    g.add(cyl(.074, .012, seg=10).move((0, -.835, 0)), "glue")
    g.add(tube([(.06, -.84, 0), (.065, -1.05, 0), (.06, -1.3, 0)], [.014, .009, .004], 5), "glue", shadow=False)
    g = Grp(S, (0, -80, 0), 0, "book")
    g.add(box(.24, .035, .17, .006), "leather_p")
    g.add(box(.22, .022, .155, .003), "cream_p", (0, .022, 0))
    S.line([[(-.08, .046, z), (.08 - .03 * (i % 2), .046, z)] for i, z in enumerate(np.linspace(-.05, .05, 5))], .005, node="book", mat="pencil")
    g = Grp(S, (0, -80, 0), 0, "carryF")
    for m, mat in prop_flat(J.propeller("factory")):
        g.add(m, mat)
    g = Grp(S, (0, -80, 0), 0, "blade")                          # the piece that flies off
    hub, piece = J.prop_broken()
    for m, mat in piece:
        g.add(m.move((0, .95, 0)), mat)


def glue_fire(S, at, yaw=0):
    """a cooking fire: stones, logs, a tripod with a black pot of glue, hide and hooves waiting beside it"""
    g = Grp(S, at, yaw)
    r = np.random.default_rng(9)
    g.add(many(lump(1, .7, 8, 5), [((math.cos(a) * .55, .02, math.sin(a) * .55), (0, r.uniform(0, 360), 0), (r.uniform(.11, .16), r.uniform(.09, .13), r.uniform(.11, .16))) for a in np.linspace(0, 6.28, 12, endpoint=False)]), "stone_p")
    g.add(many(cyl(.06, .7, seg=7), [((math.cos(a) * .36, .05, math.sin(a) * .36), (62, -math.degrees(a) - 90, 0), 1.0) for a in np.linspace(0, 6.28, 6, endpoint=False)]), "log")
    g.add(cyl(.36, .03, seg=12), "soot")
    g.add(many(sphere(.05, 6, 4), [((r.normal(0, .14), .06, r.normal(0, .14)), (0, 0, 0), 1.0) for _ in range(9)]), "ember", shadow=False)
    top = (0, 1.75, 0)
    g.add(_join([tube([(math.cos(a) * .85, 0, math.sin(a) * .85), top], .03, 6) for a in (.5, 2.6, 4.7)]), "log")
    g.add(tube([top, (0, .98, 0)], .010, 4), "iron")
    g.add(lathe([(.03, .42), (.20, .46), (.27, .58), (.28, .76), (.25, .88), (.27, .90)], 14), "iron")
    g.add(lathe([(.268, .90), (.245, .885), (.26, .76), (.19, .50)], 14), "soot")
    g.add(tube([(-.26, .88, 0), (-.16, 1.0, 0), (0, 1.04, 0), (.16, 1.0, 0), (.26, .88, 0)], .010, 4), "iron")
    g.add(cyl(.245, .012, seg=14).move((0, .82, 0)), "glue")
    g.add(many(sphere(.03, 6, 4), [((r.uniform(-.16, .16), .832, r.uniform(-.16, .16)), (0, 0, 0), (1, .45, 1)) for _ in range(7)]), "glue", shadow=False)
    hd = box(.16, .012, .7, .004)
    g.add(hd, "hide", (.27, .86, .05), (0, 0, -64))
    # a plank with what goes in: strips of hide, four hooves
    g.add(box(.9, .05, .34, .008), "pine_w", (1.05, .26, .25), (0, 24, 0))
    g.add(_join([box(.3, .14, .3, .02).move((1.05 + sx * .3, 0, .25 + sx * .13)) for sx in (-1, 1)]).move(rot=(0, 0, 0)), "log")
    g.add(many(lathe([(.045, 0), (.058, .03), (.05, .09), (.03, .12)], 8), [((1.05 + dx, .31, .25 + dz), (0, a, 8), 1.0) for dx, dz, a in ((-.3, -.06, 20), (-.16, .0, 80), (-.02, -.02, 140), (.1, .06, 30))]), "black_p")
    g.add(_join([box(.34, .014, .09, .004).move((1.33, .315 + k * .014, .36 + k * .03), (0, 20 + k * 25, 0)) for k in range(4)]), "hide")
    g.add(lathe([(.14, 0), (.17, .3)], 12), "pine_w", (-1.0, 0, .5))
    g.add(_join([lathe([(.172, .26), (.176, .3)], 12), lathe([(.146, .03), (.15, .07)], 12)]), "iron", (-1.0, 0, .5))
    S.spot("fire", at, yaw)
    S.spot("pot", (at[0], .85, at[2]))
    return g


BAL_H = 1.08


def stand(S, node):
    """something to stand on beside a plane's nose: two crates and a plank (a moving part, underground until needed); its zero is where the feet go"""
    g = Grp(S, (0, -80, 0), 0, node)
    g.add(box(1.5, .06, .5, .01), "pine_w", (0, -.06, 0))
    g.add(_join([box(.62, .86, .5, .02).move((sx * .42, -.94, 0)) for sx in (-1, 1)]), "pine_w")
    g.line([[(sx * .42 - .31, -.94 + y, .252), (sx * .42 + .31, -.94 + y, .252)] for sx in (-1, 1) for y in (.2, .43, .66)], .010)
    g.add(_join([box(.07, .86, .03, .005).move((sx * .42 + dx, -.94, .25)) for sx in (-1, 1) for dx in (-.27, .27)]), "pine_w")


def balance(S, at, yaw=0):
    """two posts with a steel rod between them; the propeller hangs on the rod by its hub and shows which blade is heavier (part 'balprop' turns on x)"""
    g = Grp(S, at, yaw)
    g.add(_join([cyl(.055, BAL_H + .07, seg=8).move((sx * .30, 0, 0)) for sx in (-1, 1)]), "log")
    g.add(_join([tube([(sx * .30, .5, 0), (sx * .30, .03, dz)], .035, 5) for sx in (-1, 1) for dz in (-.45, .45)]), "log")
    g.add(_join([tube([(sx * .30, .03, -.5), (sx * .30, .03, .5)], .04, 5) for sx in (-1, 1)]), "log")
    g.add(tube([(-.36, BAL_H, 0), (.36, BAL_H, 0)], .022, 6), "steel_lt")
    n = Grp(S, (0, -80, 0), 0, "balprop")
    for m, mat in J.propeller("handmade"):
        n.add(m, mat)
    S.spot("balance", (at[0], BAL_H, at[2]), yaw)


# ---------------------------------------------------------------- river steamer
def steamer(S, at, yaw=0, L=27.0):
    """a stern-wheel river boat frozen in for the winter: two decks, wheelhouse, two tall funnels, the paddle wheel at the back"""
    g = Grp(S, at, yaw)
    hull = [(-L / 2, -3.0), (L / 2 - 6, -3.0), (L / 2 - 2.2, -2.2), (L / 2, 0), (L / 2 - 2.2, 2.2), (L / 2 - 6, 3.0), (-L / 2, 3.0)]
    g.add(extrude(hull, 1.5).move(rot=(90, 0, 0)), "red_p", (0, .55, 0))
    g.add(extrude([(x * 1.01 + .1, z * 1.03) for x, z in hull], .22).move(rot=(90, 0, 0)), "cream_p", (0, 1.36, 0))
    # main deck house
    g.add(box(17, 2.5, 4.6, .03), "cream_p", (-1.5, 1.45, 0))
    g.add(many(box(.62, .9, .06, .01), [((x, 2.35, sz * 2.31), (0, 0, 0), 1.0) for sz in (-1, 1) for x in np.arange(-9, 6.1, 1.5)]), "glass_p")
    g.add(many(box(.8, 1.9, .06, .01), [((x, 1.5, sz * 2.31), (0, 0, 0), 1.0) for sz in (-1, 1) for x in (-6.75, -.75, 5.25)]), "pine_w")
    # upper deck: a wide roof with railings, the texas and the wheelhouse on top
    g.add(box(21, .16, 6.4, .03), "pine_w", (-1.5, 3.95, 0))
    snowcap(g, 21.2, 6.5, (-1.5, 4.08, 0), .26, seed=3, lumps=14)
    posts = [((x, 1.45, sz * 3.0), (0, 0, 0), 1.0) for sz in (-1, 1) for x in np.arange(-11.5, 8.6, 2.0)]
    g.add(many(cyl(.06, 2.5, seg=6), posts), "cream_p")
    rail = _join([tube([(-12, y, sz * 3.12), (9, y, sz * 3.12)], .03, 5) for sz in (-1, 1) for y in (4.75, 5.15)] + [tube([(9, y, -3.12), (9, y, 3.12)], .03, 5) for y in (4.75, 5.15)])
    g.add(rail, "cream_p")
    g.add(many(cyl(.035, 1.0, seg=5), [((x, 4.2, sz * 3.12), (0, 0, 0), 1.0) for sz in (-1, 1) for x in np.arange(-12, 9.1, 1.5)]), "cream_p")
    g.add(box(10, 2.1, 3.2, .03), "cream_p", (-3, 4.1, 0))
    g.add(many(box(.5, .7, .06, .01), [((x, 4.95, sz * 1.61), (0, 0, 0), 1.0) for sz in (-1, 1) for x in np.arange(-7, 1.1, 1.3)]), "glass_p")
    g.add(box(10.6, .12, 3.8, .03), "pine_w", (-3, 6.2, 0))
    snowcap(g, 10.7, 3.9, (-3, 6.3, 0), .24, seed=4, lumps=8)
    g.add(box(2.7, 2.1, 2.5, .03), "cream_p", (3.2, 6.3, 0))
    g.add(_join([box(2.3, .9, .06, .01).move((3.2, 7.15, sz * 1.26)) for sz in (-1, 1)] + [box(.06, .9, 2.1, .01).move((3.2 + sx * 1.36, 7.15, 0)) for sx in (-1, 1)]), "glass_p")
    g.add(box(3.2, .12, 3.0, .03), "red_p", (3.2, 8.4, 0))
    snowcap(g, 3.3, 3.1, (3.2, 8.5, 0), .22, seed=5, lumps=3)
    for sz in (-1, 1):                                            # funnels with crowns and stays
        g.add(cyl(.42, 6.4, seg=14), "black_p", (6.6, 4.1, sz * 1.25))
        g.add(_join([lathe([(.44, y), (.50, y + .1), (.44, y + .2)], 14) for y in (5.9, 6.2)]), "red_p", (6.6, 4.1, sz * 1.25))
        g.add(lump(.4, .45, 10, 5), "snow_soft", (6.6, 10.5, sz * 1.25))
        g.add(_join([tube([(6.6, 9.8, sz * 1.25), (6.6 + dx, 4.3, sz * 3.0)], .012, 3) for dx in (-3, 3)]), "iron", shadow=False)
    # the stern wheel
    wx = -L / 2 - 2.1
    g.add(_join([tube([(-L / 2, 1.5, sz * 2.9), (wx, 2.0, sz * 2.9)], .12, 6) for sz in (-1, 1)] + [tube([(-L / 2, 3.8, sz * 2.9), (wx, 2.0, sz * 2.9)], .08, 6) for sz in (-1, 1)]), "pine_w")
    g.add(cyl(.14, 6.0, seg=8).move((wx, 2.0, -3.0), (90, 0, 0)), "iron")
    wheel = []
    for q in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        c, s_ = math.cos(q), math.sin(q)
        wheel.append(box(.07, .62, 5.2, .01).move((wx + c * 1.85, 2.0 + s_ * 1.85 - .31 * 0, 0), (0, 0, math.degrees(q) - 90)))
        for z in (-2.3, 0, 2.3):
            wheel.append(tube([(wx, 2.0, z), (wx + c * 2.1, 2.0 + s_ * 2.1, z)], .04, 4))
    g.add(_join(wheel), "red_p")
    for z in (-2.3, 0, 2.3):
        a = np.linspace(0, 2 * np.pi, 30)
        g.add(tube(np.stack([wx + np.cos(a) * 1.55, 2.0 + np.sin(a) * 1.55, a * 0 + z], 1), .05, 5, caps=False), "red_p")
    # winter on board: snow on the fore deck, icicles from every edge
    snowcap(g, 5.0, 5.0, (9.3, 1.5, 0), .26, seed=6, lumps=5)
    for sz in (-1, 1):
        icicles(g, (-12, 3.95, sz * 3.2), (9, 3.95, sz * 3.2), 60, 50 + sz, (.2, .8))
        icicles(g, (-8.3, 6.2, sz * 1.9), (2.3, 6.2, sz * 1.9), 26, 60 + sz, (.15, .5))
    icicles(g, (9, 3.95, -3.2), (9, 3.95, 3.2), 16, 70, (.2, .7))
    # ice pushed up round the hull, snow drifted against it
    r = np.random.default_rng(12)
    slabs = []
    for k in range(46):
        u = r.uniform(-1, 1)
        sz = 1 if k % 2 else -1
        x = u * (L / 2 + 2.5)
        z = sz * (3.3 + r.uniform(0, 1.5)) if abs(u) < .92 else r.uniform(-3, 3)
        slabs.append(box(r.uniform(.8, 2.2), r.uniform(.10, .2), r.uniform(.6, 1.6), .03).move((x, r.uniform(-.1, .25), z), (r.uniform(-34, 34), r.uniform(0, 360), r.uniform(-28, 28))))
    g.add(_join(slabs), "tp_slab")
    K.drift_lumps(S, [g.world((r.uniform(-1, 1) * (L / 2 + 1), -.05, sz * (3.4 + r.uniform(0, .8)))) for sz in (-1, 1) for _ in range(16)], 13, (.5, 1.3))
    S.spot("boat", at, yaw)
    return g


# ---------------------------------------------------------------- the land
RECT = (-34.0, 44.0, -10.0, 14.6)                                 # x0, x1, z0, z1: the level yard and field where the story plays
PLANE_A, YAW_A = (4.5, 0.0, -3.5), 25.0
PLANE_B, YAW_B = (14.0, 0.0, 8.4), 180.0
WORK, FIRE = (-6.0, 0.0, 2.0), (-10.6, 0.0, 3.6)
POST = (-15.0, 0.0, -6.5)
BAL = (-2.6, 0.0, 3.4)
BOAT = (-9.0, -.70, 31.0)
ICE_Y = -.70
# where skis ran: centre lines of the pairs of grooves
TRACKS = [[(-34, 10.8), (-14, 10.8), (-8, 10.2), (-3, 8.0), (1.0, 3.0), (3.4, -1.2), (4.5, -3.5)],
          [(44, 8.6), (30, 8.5), (17, 8.4), (14.2, 8.4)],
          [(-18, 9.6), (-10, 9.6), (-4, 9.5)]]


def _ss(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def height(x, z):
    """the land: drifts and humps, level where the story plays, a wide river trough in front, rising to the forest behind"""
    h = .55 * np.sin(x * .11 + 1.3) * np.cos(z * .09 - .4) + .30 * np.sin(x * .27 - z * .21 + 2.0) + .16 * np.sin(x * .61 + z * .47) + .07 * np.sin(x * 1.3 - z * 1.7 + .5) + .5
    dx = np.maximum(np.maximum(RECT[0] - x, x - RECT[1]), 0)
    dz = np.maximum(np.maximum(RECT[2] - z, z - RECT[3]), 0)
    k = _ss(np.hypot(dx, dz) / 7.0)
    back = np.clip((-z - 18) / 22, 0, 1)
    y = h * k * (1 + .8 * back) + 2.4 * back ** 1.5
    riv = _ss((z - 14.8) / 3.2) * (1 - _ss((z - 58) / 5.0))
    y = y * (1 - riv) - 1.3 * riv
    return y + 3.5 * np.clip((z - 63) / 30, 0, 1) ** 1.3


def hy(x, z):
    return float(height(np.array([float(x)]), np.array([float(z)]))[0])


def _dist(px, pz, line):
    """distance of every point to a bent line"""
    d = np.full(px.shape, 1e9)
    for (ax, az), (bx, bz) in zip(line[:-1], line[1:]):
        ex, ez = bx - ax, bz - az
        t = np.clip(((px - ax) * ex + (pz - az) * ez) / (ex * ex + ez * ez + 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(px - ax - t * ex, pz - az - t * ez))
    return d


def _smooth(line, n=8):
    p = np.array(line, float)
    out = []
    for a, b in zip(p[:-1], p[1:]):
        out += [a + (b - a) * u for u in np.linspace(0, 1, n, endpoint=False)]
    q = np.array(out + [p[-1]])
    for _ in range(3):
        q[1:-1] = (q[:-2] + q[1:-1] * 2 + q[2:]) / 4
    return q


def _offset(q, d):
    t = np.gradient(q, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1)[:, None]
    return q + n * d


LEVEL = [(-6.0, 2.0, 3.0), (-10.6, 3.6, 2.0), (5.9, -2.95, 2.2), (-9.6, -2.2, 2.0), (-2.6, 3.4, 1.6), (11.3, 8.4, 1.6), (17.6, 9.3, 1.6)]    # x, z, radius: the snow stays level where work lies on it


def marks(x, z):
    """the trodden field close up: a soft swell (never below the level people stand on), low wind ripples, the grooves skis have cut with the snow pushed up beside them, two dents where a nose dug in"""
    y = .014 * np.sin(x * 1.9 + .6 * np.sin(z * .7)) * np.sin(z * 2.3 + 1.0) + .012 * np.sin(x * .45 + 1.0) * np.sin(z * .38 + .4)
    keep = np.ones(np.shape(x))
    for cx, cz, rr in LEVEL:
        keep = np.minimum(keep, _ss((np.hypot(x - cx, z - cz) - rr) / 1.6))
    y = y + (.028 + .028 * np.sin(x * .83 + 1.7 * np.sin(z * .31)) * np.sin(z * .97 + .8) + .010 * np.sin(x * 2.3 - z * 1.1)) * keep
    for tr in TRACKS:
        q = _smooth(tr)
        for off in (-1.16, 1.16):
            d = _dist(x, z, _offset(q, off))
            y += -.060 * np.exp(-(d / .20) ** 4) + .030 * np.exp(-((d - .36) / .11) ** 2)
    for cx, cz, dp in ((11.3, 8.4, .12), (17.6, 9.3, .14)):
        d = np.hypot(x - cx, z - cz)
        y += -dp * np.exp(-(d / .7) ** 2) + .05 * np.exp(-((d - 1.05) / .3) ** 2)
    return y


def _grid(x0, x1, z0, z1, cell, fn):
    x, z = np.meshgrid(np.arange(x0, x1 + cell * .5, cell), np.arange(z0, z1 + cell * .5, cell))
    m = sheet(np.stack([x, fn(x, z), z], 2), flip=True)
    m.uv = m.v[:, [0, 2]].copy()
    return m


def _split(S, m, parts, **k):
    """one piece of ground, several surfaces: each triangle goes to the first rule that holds for its middle"""
    c = m.v[m.i].mean(1)
    left = np.ones(len(c), bool)
    for mat, rule in parts:
        sel = left & (rule(c[:, 0], c[:, 2]) if rule else True)
        if sel.any():
            S.add(Mesh(m.v, m.i[sel], m.n, m.uv), mat, **k)
        left &= ~sel


KEEP = [(-6, 2, 2.6), (-2.9, 3.4, 1.9), (-10.5, 3.5, 2.2), (-9.4, -2.0, 2.2), (4.5, -3.5, 3.2), (7.4, -4.9, 2.4), (5.9, -2.9, 2.0), (14, 8.4, 3.2), (15.5, 9.0, 3.2)]


def _free(x, z):
    """no drift here: work places, the runway, the line plane A takes off on, the grooves it came in on"""
    if any(math.hypot(x - a, z - b) < c for a, b, c in KEEP):
        return False
    if (abs(z - 9.6) < 2.6 and x > -20) or (abs(z - 1.0) < 1.9 and x > -1):
        return False
    return float(_dist(np.array([x]), np.array([z]), _smooth(TRACKS[0]))[0]) > 1.9


def gy(x, z):
    return float(marks(np.array([float(x)]), np.array([float(z)]))[0])


def mounds(S, pts, seed, r0=(.45, 1.15), flat=(.10, .17), mat="snow_drift"):
    """broad, low drifts: only the cap of each shows, so it runs into the ground without a step"""
    r = np.random.default_rng(seed)
    for v in range(4):                                            # four shapes with a wandering edge, so no drift is a clean oval
        m = K.lump(1, 1.0, 24, 9)
        a, ph = np.arctan2(m.v[:, 2], m.v[:, 0]), r.uniform(0, 6.28, 3)
        kk = 1 + .17 * np.sin(2 * a + ph[0]) + .11 * np.sin(3 * a + ph[1]) + .06 * np.sin(5 * a + ph[2])
        m.v[:, 0] *= kk
        m.v[:, 2] *= kk
        out = []
        for p in pts[v::4]:
            q = r.uniform(*r0)
            sy = q * r.uniform(*flat)
            out.append(((p[0], p[1] - .45 * sy, p[2]), (0, r.uniform(0, 360), 0), (q * r.uniform(1.0, 1.7), sy, q * r.uniform(.7, 1.0))))
        if out:
            S.add(many(m, out), mat)


def land(S):
    def coarse(x, z):
        inn = np.minimum(np.minimum(x - RECT[0], RECT[1] - x), np.minimum(z - RECT[2], RECT[3] - z))
        return height(x, z) - .12 * _ss(inn / 1.2)
    out = _grid(-104, 104, -78, 112, .9, coarse)
    out.normals()
    _split(S, out, [("snow", None)])

    def fine(x, z):
        inn = np.minimum(np.minimum(x - RECT[0], RECT[1] - x), np.minimum(z - RECT[2], RECT[3] - z))
        return marks(x, z) * _ss(inn / 1.5)
    yard_ = _grid(RECT[0], RECT[1], RECT[2], RECT[3], .125, fine)
    yard_.normals()

    def near(pts, rad):
        return lambda x, z: np.min([np.hypot(x - p[0], z - p[1]) / q for p, q in zip(pts, rad)], 0) < 1
    trod = near([(WORK[0], WORK[2]), (FIRE[0], FIRE[2]), (POST[0] + 1, POST[2] + 5.5), (PLANE_A[0] + 2.5, PLANE_A[2] - .5), (15.5, 8.8), (-22, 4)], [6.0, 4.0, 5.5, 5.0, 5.5, 4.0])
    _split(S, yard_, [("snow_trod", trod), ("snow_track", lambda x, z: np.abs(z - 9.6) < 2.8), ("snow", None)])
    r = np.random.default_rng(7)
    pts = []
    while len(pts) < 230:                                         # drifts and humps out on the open land
        x, z = r.uniform(-60, 70), r.uniform(-30, 14)
        if not (RECT[0] - 1 < x < RECT[1] + 1 and RECT[2] - 1 < z < RECT[3] + .5):
            pts.append((x, hy(x, z), z))
    K.drift_lumps(S, pts[:150], 3, (.25, .9))
    K.reeds(S, pts[150:], 5, .5)
    yardp = [(r.uniform(RECT[0] + 2, RECT[1] - 2), 0, r.uniform(RECT[2] + 1, RECT[3] - 1)) for _ in range(900)]
    clear = [(WORK[0], WORK[2], 2.2), (PLANE_A[0], PLANE_A[2], 2.0), (PLANE_B[0], PLANE_B[2], 2.0), (FIRE[0], FIRE[2], 1.4)]
    yardp = [p for p in yardp if all(math.hypot(p[0] - c[0], p[2] - c[1]) > c[2] for c in clear)]
    K.drift_lumps(S, [(p[0], gy(p[0], p[2]), p[2]) for p in yardp[:300]], 4, (.035, .10), mat="snow_drift")      # clods kicked out of the trodden snow
    mounds(S, [(p[0], gy(p[0], p[2]), p[2]) for p in yardp[520:] if _free(p[0], p[2])][:64], 6)
    K.reeds(S, [p for p in yardp[640:] if p[2] > 12.0 or p[2] < -7.5][:40], 8, .42)
    for i, tr in enumerate(TRACKS):                               # the pushed-up edges of the ski grooves break into lumps here and there
        q = _smooth(tr)
        e = np.vstack([_offset(q, o) for o in (-1.56, -.78, .78, 1.56)])
        pick = e[r.choice(len(e), min(len(e), 110), replace=False)]
        K.drift_lumps(S, [(p[0] + r.normal(0, .06), .03, p[1] + r.normal(0, .06)) for p in pick], 20 + i, (.04, .10), mat="snow_drift")
    bank = [(x, hy(x, z), z) for x, z in zip(r.uniform(-70, 80, 90), r.uniform(15.2, 17.6, 90))]
    K.reeds(S, bank, 9, .75)
    K.drift_lumps(S, bank[:50], 10, (.2, .6))


def river(S):
    """the frozen river: wind-swept ice with snow lying on it; a second state for the thaw, dark water full of floes (part 'floes')"""
    S.node("icesheet", (0, 0, 0))
    S.add(_grid(-104, 104, 16.0, 61.0, 4.0, lambda x, z: x * 0 + ICE_Y), "ice", node="icesheet")
    r = np.random.default_rng(15)
    sp = []
    for _ in range(150):                                          # snow lying on the ice in long thin patches: only the cap of each shows
        q = r.uniform(.8, 3.6)
        sy = .08 + q * .05
        sp.append(((r.uniform(-90, 90), ICE_Y - .35 * sy, r.uniform(18, 59)), (0, r.uniform(0, 360), 0), (q * r.uniform(1.2, 2.6), sy, q)))
    S.add(many(K.lump(1, .6, 28, 8), sp), "snow_ice", node="icesheet", shadow=False)
    ridge = []
    for x in np.arange(-90, 90, .9):                              # a pressure ridge down the middle
        z = 38 + 5 * math.sin(x * .05) + r.normal(0, .5)
        ridge.append(box(r.uniform(.6, 1.9), r.uniform(.08, .2), r.uniform(.5, 1.3), .03).move((x, ICE_Y + r.uniform(0, .25), z), (r.uniform(-40, 40), r.uniform(0, 360), r.uniform(-30, 30))))
    S.add(K._join(ridge), "tp_slab", node="icesheet")
    S.node("floes", (0, -80, 0))
    S.add(_grid(-104, 104, 16.0, 61.0, 6.0, lambda x, z: x * 0 + ICE_Y - .10), "water_d", node="floes")
    def blob(h, r2, ph):
        """a floe: a low drum with a wandering edge"""
        m = cyl(1, h, r2=r2, seg=22)
        a = np.arctan2(m.v[:, 2], m.v[:, 0])
        kk = 1 + .20 * np.sin(2 * a + ph[0]) + .12 * np.sin(3 * a + ph[1]) + .07 * np.sin(5 * a + ph[2])
        m.v[:, 0] *= kk
        m.v[:, 2] *= kk
        return m
    for v in range(6):
        ph = r.uniform(0, 6.28, 3)
        sp, cap = [], []
        for _ in range(58):
            x, z, q, a = r.uniform(-20, 95), r.uniform(17.5, 59.5), r.uniform(1.0, 4.4), r.uniform(0, 360)
            sx, sz = q * r.uniform(.75, 1.3), q * r.uniform(.75, 1.3)
            sp.append(((x, ICE_Y - .16, z), (0, a, 0), (sx, 1, sz)))
            cap.append(((x, ICE_Y + .06, z), (0, a, 0), (sx * .86, 1, sz * .86)))
        S.add(many(blob(.24, 1.0, ph), sp), "tp_slab", node="floes")
        S.add(many(blob(.07, .9, ph), cap), "snow_ice", node="floes", shadow=False)
    br = [((r.uniform(-20, 95), ICE_Y - .13, r.uniform(17.5, 59.5)), (r.uniform(-12, 12), r.uniform(0, 360), r.uniform(-12, 12)), (q, r.uniform(.10, .2), q * r.uniform(.6, 1.2))) for q in r.uniform(.15, .55, 700)]
    S.add(many(box(1, 1, 1, .08), br), "tp_slab", node="floes")     # small broken ice between the floes


def forest(S):
    r = np.random.default_rng(11)
    near = [(-8.5, -12, 7.6), (-3.5, -9.8, 6.2), (1.5, -13, 8.6), (9.8, -9.6, 6.8), (13.5, -13, 8.2), (19, -8.6, 7.4), (25, -11, 7.0), (31, -7.6, 6.4), (37, -10, 7.8), (-21, -13, 8.0), (-28, -9, 7.0), (-33.5, -3, 6.5),
            (42, -4, 6.0), (-24, -11.5, 5.4), (5.5, -11.5, 5.0)]
    for k, (x, z, h) in enumerate(near):
        K.fir(S, (x, hy(x, z) - .1, z), h, 20 + k)
    for k in range(78):
        x, z = r.uniform(-62, 72), r.uniform(-42, -14.5)
        K.fir(S, (x, hy(x, z) - .1, z), r.uniform(5.5, 10), 60 + k, tiers=6)
    for k in range(30):                                           # the edges of the clearing, left and right
        x, z = (r.uniform(-62, -38) if k % 2 else r.uniform(48, 74)), r.uniform(-14, 13.5)
        K.fir(S, (x, hy(x, z) - .1, z), r.uniform(5, 9), 160 + k, tiers=6)
    for k, (x, z) in enumerate(((-11.5, -11.8), (22.2, -6.8), (34.5, -5.5), (-30, -6.5), (6.8, -9.2), (-36, 6), (46, 3))):
        K.birch(S, (x, hy(x, z), z), 5.2 + (k % 3) * .5, 30 + k)
    pts = [(x, hy(x, z) - .2, z) for x, z in zip(r.uniform(-100, 100, 620), r.uniform(-76, -36, 620))]
    pts += [(x, hy(x, z) - .2, z) for x, z in zip(r.uniform(-100, 100, 520), r.uniform(63, 110, 520))]
    pts += [(sd * x, hy(sd * x, z) - .2, z) for sd in (-1, 1) for x, z in zip(r.uniform(70, 102, 160), r.uniform(-40, 16, 160))]
    K.fir_far(S, pts, 12)
    O.hills(S, "h1", "tp_hill_w", 31, 104, 160, 17, arc=(-180, 180), y=-1)
    O.hills(S, "h2", "tp_hill_b", 32, 150, 235, 34, arc=(-180, 180), y=-2)
    a = np.radians(r.uniform(-180, 180, 900))
    d = r.uniform(108, 150, 900)
    K.fir_far(S, [(math.sin(q) * w, 1.2 + (w - 104) * .17, -math.cos(q) * w) for q, w in zip(a, d)], 13, (7, 12))
    O.peaks(S, 5, 240, 340, 78, arc=(-180, 180), snow=.40, forest=.16)


def yard(S):
    """the trading post and everything lying about it"""
    g, q = log_house(S, POST, 12, 10.0, 6.5, 3.0, door=-1.0, wins=(-3.7, 2.3), seed=1)
    zf = q["zf"]
    barrel(g, (3.9, 0, zf + .55), 1.0, seed=1)
    barrel(g, (4.62, 0, zf + .75), .92, seed=2)
    barrel(g, (4.2, 0, zf + 1.3), .8, seed=3)
    bales(g, (.65, 0, zf + .5), 3)
    snowshoes(g, (.75, 1.95, zf + .16), (0, 0, 180))
    firewood(g, (-6.1, 0, .6), 5, 10, .85, 2, rot=90)
    toboggan(g, (-3.75, .02, zf + .52), (-9, 90, 82))
    toboggan(g, (-4.35, .02, zf + .60), (-13, 96, 80), 2.3, .38)
    g0 = Grp(S)
    sign(g0, (-13.47, 0, -.54), S.opt.get("sign", "TRADING POST"), 3.0, .64, 20)
    board_stack(g0, (-9.6, 0, -2.2), 10, 3.0, 2, 24)
    S.spot("boards", (-9.6, 0, -2.2))
    log_house(S, (-26.5, 0, 3.4), 80, 6.4, 4.4, 2.4, door=0.0, wins=(), porch=False, chimney=False, seed=2, side_win=False)
    hide_frame(g0, (-20.8, 0, 7.6), 38)
    church(S, (-44, hy(-44, -24) - .2, -24), 24)
    g0.add(cyl(.07, 8.0, seg=8), "birch_p", (-19.6, 0, -1.0))    # flag on a tall pole: part 'flag' swings
    g0.add(sphere(.11, 8, 6), "brass_p", (-19.6, 8.05, -1.0))
    S.node("flag", (-19.6, 7.2, -1.0), (0, 20, 0))
    xs, ys = np.linspace(0, 1.7, 12), np.linspace(-.5, .5, 6)
    f = sheet(np.array([[[x, y - .10 * x, .10 * math.sin(x * 4.2) * x] for x in xs] for y in ys]))
    S.add(f + Mesh(f.v, f.i[:, ::-1]), "red_p", node="flag")
    workshop(S, WORK, 0)                                        # the workshop out in the yard, a tool chest and a chopping block beside it
    tools(S)
    glue_fire(S, FIRE, 0)
    balance(S, BAL, 0)
    stand(S, "standA")
    stand(S, "standB")
    g0.add(box(.9, .42, .46, .02), "blue_p", (WORK[0] + 2.5, 0, WORK[2] - 1.5), (0, -18, 0))
    g0.add(box(.94, .05, .50, .01), "steel", (WORK[0] + 2.5, .42, WORK[2] - 1.5), (0, -18, 0))
    cb = (WORK[0] - 2.87, 0, WORK[2] - 1.09)                         # the chopping block: an axe left in it, split billets round it
    g0.add(cyl(.3, .5, seg=18), "log", cb)
    g0.add(cyl(.27, .012, seg=18), "log_end", (cb[0], .5, cb[2]))
    g0.add(tube([(.02, .50, 0), (-.16, .86, .04), (-.30, 1.16, .06)], [.024, .021, .026], 7), "pine_s", cb)
    g0.add(box(.20, .13, .035, .008), "steel", (cb[0] + .06, .56, cb[2]), (0, 0, 28))
    g0.add(K._join([cyl(.07, .42, seg=7).move((dx, .07, dz), (90, a, 0)) for dx, dz, a in ((.55, .25, 30), (.62, -.1, 75), (-.5, .35, -20), (.2, .55, 110))]), "log", cb)
    tb = Grp(S, (-6.05, 0, 3.7), 20)                            # a carpenter's open box of tools on the snow in front of the bench
    tb.add(box(.62, .22, .26, .012), "pine_w")
    tb.add(K._join([box(.03, .32, .22, .006).move((sx * .30, 0, 0)) for sx in (-1, 1)]), "pine_w")
    tb.add(cyl(.016, .64, seg=7).move(rot=(0, 0, 90)).move((.32, .30, 0)), "pine_s")
    tb.add(box(.36, .025, .06, .006), "steel", (-.04, .22, .03), (0, 14, 9))
    g0.add(box(.6, .5, .4, .02), "pine_w", (FIRE[0] - 1.9, 0, FIRE[2] - .9), (0, 30, 0))
    rp = g.world((2.75, 0, zf + .30))                             # two broken propellers, leaning on the wall (part 'relics', underground until the end)
    S.node("relics", (rp[0], -80, rp[2]), (0, 12, 0))
    S.spot("relics", rp)
    hub, piece = J.prop_broken()
    for dx, lean in ((0, 13), (.62, 9)):
        for m, mat in hub:
            S.add(m.move((0, .56, 0)).move(rot=(0, -90, lean)).move((dx, 0, 0)), mat, node="relics")


def _no(S, what):
    return what in S.opt.get("without", ())


def tradingpost(S):
    bad = [k for k in S.opt.get("without", ()) if k not in ("planes", "boat")]
    if bad:
        raise SystemExit(f"tradingpost: nothing called {', '.join(bad)}; \"without\" takes planes, boat")
    O._base(S, ("northday",), [-70, 80, .25, 85, -60, 72])
    for k in ("northday", "northgold", "northgrey"):
        looks.dome(S, k)
    mats(S)
    land(S)
    river(S)
    forest(S)
    yard(S)
    if not _no(S, "planes"):
        two = (list(S.opt.get("planes", ())) + [{}, {}])[:2]
        J.skiplane(S, "planeA", PLANE_A, YAW_A, **{"trim": "blue", "name": "JUNO", "reg": "SKI-1", **two[0]})
        J.skiplane(S, "planeB", PLANE_B, YAW_B, **{"trim": "red", "name": "KIRA", "reg": "SKI-2", **two[1]})
    if not _no(S, "boat"):
        steamer(S, BOAT, 52)
    S.node("slush", (0, -80, 0))                                  # a thaw under a ski: a dark wet patch, and three drops to fall from the wing (parts 'slush', 'drop0..2')
    a = np.linspace(0, 2 * np.pi, 26, endpoint=False)
    rr = 1 + .22 * np.sin(a * 3 + 1) + .12 * np.sin(a * 7)
    V = np.vstack([[[0, .012, 0]], np.stack([np.cos(a) * 1.25 * rr, a * 0 + .012, np.sin(a) * .7 * rr], 1)])
    S.add(Mesh(V, [[0, 1 + (k + 1) % 26, 1 + k] for k in range(26)]), "water_d", node="slush", shadow=False)
    S.add(many(K.lump(1, .5, 8, 5), [((math.cos(q) * 1.3 * w, 0, math.sin(q) * .78 * w), (0, 0, 0), (.16, .07, .12)) for q, w in zip(a[::2], rr[::2])]), "snow_blue", node="slush")
    for k in range(3):
        S.node(f"drop{k}", (0, -80, 0))
        S.add(lathe([(.002, -.03), (.016, -.022), (.026, 0), (.022, .03), (.002, .09)], 8), "glass_p", node=f"drop{k}", shadow=False)
    S.spot("field", (0, 0, 9.6))
    S.spot("bank", (-6, 0, 13.5))
    S.spot("work", WORK)
    S.spot("planeA", PLANE_A)
    S.spot("planeB", PLANE_B)


def gallery(S):
    """a gallery wall: the oak propeller on brass brackets, a rope in front of it, a bench, framed pictures"""
    S.room = [-4.6, 4.6, .2, 4.0, -2.4, 7.0]
    P.mats(S)
    looks.dome(S, "indoor")
    mats(S)
    S.mat("tp_mus_wall", "#2c4a63", rough=.92)
    S.mat("tp_mus_dado", "#e9dcc0", rough=.8)
    S.mat("tp_mus_floor", "#ffffff", T.get(S.texdir, "tp_floor", K.tex_board, 1024, 15, "#d8b47c", "#9a7040"), 1.3, .35, bump=.3)
    S.mat("tp_rope_red", "#a3262b", rough=.8)
    W, H, D = 11.0, 8.0, 7.0
    fl = sheet(np.array([[[x, 0, z] for x in (-W / 2 - 3, W / 2 + 3)] for z in (-D / 2, D / 2 + 5)]), flip=True)
    fl.uv = fl.v[:, [2, 0]].copy()
    S.add(fl, "tp_mus_floor")
    zb = -D / 2
    S.add(Mesh([[-W / 2, 0, zb], [W / 2, 0, zb], [W / 2, H, zb], [-W / 2, H, zb]], [[0, 1, 2], [0, 2, 3]]), "tp_mus_wall")
    for sx in (-1, 1):
        S.add(Mesh([[sx * W / 2, 0, D / 2 + 5], [sx * W / 2, 0, zb], [sx * W / 2, H, zb], [sx * W / 2, H, D / 2 + 5]], [[0, 1, 2], [0, 2, 3]] if sx < 0 else [[2, 1, 0], [3, 2, 0]]), "tp_mus_wall")
    S.add(box(W, 1.0, .06, .01), "tp_mus_dado", (0, 0, zb + .03))
    S.add(box(W, .07, .10, .02), "pine_w", (0, 1.0, zb + .05))
    S.add(box(W, .16, .08, .02), "pine_w", (0, 0, zb + .08))
    S.node("exhibit", (0, 2.35, zb + .26), (0, 0, 0))             # the propeller, level on two brass brackets, lit from above
    for m, mat in J.propeller(S.opt.get("exhibit", "handmade")):
        S.add(m.move(rot=(90, 0, 90)), mat, node="exhibit")
    for sx in (-1, 1):
        S.add(K._join([box(.06, .34, .05, .01).move((sx * .62, -.30, -.22)), box(.06, .05, .30, .01).move((sx * .62, -.20, -.10)), tube([(sx * .62, -.16, .04), (sx * .62, .02, .06)], .018, 6)]), "brass_p", node="exhibit")
    S.add(box(.92, .26, .02, .006), "brass_p", (0, 1.37, zb + .08), (-12, 0, 0))
    tname = T.get(S.texdir, "tp_plaque", J.text_tex, S.opt.get("plaque", "MADE BY HAND"), 1024, 200, "#2a1c10")
    S.mat("tp_plaque", "#ffffff", tname, 1.0, .5, alpha=.995)
    S.add(Mesh([[-.42, 1.395, zb + .118], [.42, 1.395, zb + .118], [.42, 1.60, zb + .074], [-.42, 1.60, zb + .074]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), "tp_plaque", shadow=False)
    for x, w, h in ((-2.2, .9, .7), (2.25, .7, .9)):            # old photographs in dark frames
        S.add(box(w + .14, h + .14, .05, .012), "leather_dk", (x, 1.9, zb + .03))
        S.add(box(w, h, .02, .004), "canvas", (x, 1.97, zb + .06))
        S.add(box(w * .7, h * .34, .01, .003), "stone_p", (x, 2.0 + h * .12, zb + .075))
    for sx in (-1, 1):                                            # brass posts and a red rope
        S.add(lathe([(.16, 0), (.15, .03), (.03, .07), (.028, .92), (.05, .95), (.05, 1.0), (.012, 1.04)], 12), "brass_p", (sx * 2.2, 0, zb + 1.5))
    S.add(tube(sag((-2.2, .96, zb + 1.5), (2.2, .96, zb + 1.5), .26, 18), .028, 6), "tp_rope_red")
    S.add(box(1.8, .08, .45, .02), "pine_w", (2.9, .42, 1.2))
    S.add(K._join([box(.08, .42, .40, .01).move((2.9 + sx * .75, 0, 1.2)) for sx in (-1, 1)]), "black_p")
    S.lamp((0, 3.7, zb + 1.6), "#ffe2b0", 7.0, 9.0)
    S.lamp((-3, 3.4, 1.0), "#ffd9a0", 3.0, 8.0)
    S.spot("wall", (0, 0, zb + 2.4))


# ---------------------------------------------------------------- keys for the plan (import tradingpost in mkplan.py)
def strokes(times, x0=-6.95, x1=-6.48, y=1.07, z=1.8, back=.22, fwd=.28):
    """the carpenter's plane (part `planer`) pushed along the work at each of these seconds, lifted back in between"""
    q = [dict(at=-5, pos=[x0, y, z], rot=[0, 0, 0])]
    for t in times:
        q.append(dict(at=t, pos=[x1, y, z], dur=fwd, ease="in"))
        q.append(dict(at=round(t + fwd + .03, 3), pos=[x0, y + .05, z], dur=back, ease="smooth"))
    return {"planer": q}


def bench_keys(*names):
    """what lies on the bench or under it in this shot: blank, traced, tracer, rough, finished, curlsA, curlsB, curlsC, bd0 .. bd6"""
    return {n: [dict(at=-5, pos=[0, int(n[2]) * .0314 if n.startswith("bd") else 0, 0 if n.startswith("curls") else -.2])] for n in names}


PLACES = {"tradingpost": tradingpost, "gallery": gallery}
