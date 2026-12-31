"""A seated stone colossus lashed to a wooden sledge, with its tow ropes and moving parts.

giant(S, node, at, stone="alabaster", ropes=(-.75, .75), rope_len=7.5, fan=0.0)
    builds everything on the node `node` (the plan moves this one node; +x is the way it travels and the way the statue looks).
    Child nodes, all parked out of sight until the plan keys them (positions are in the sledge's own metres):
      node_heap   the hill of dry sand the runners push up in front           show at HEAP_ON, hide at HEAP_OFF
      node_jug    the water jug the boy holds in front of the statue's feet   upright at JUG, pours when turned about z to JUG_TIP
      node_pour   the falling water from the tipped jug                       show at (0, 0, 0)
People ride `node`: the water boy stands at BOY, haulers stand along the ropes (hauler(i, line) gives a place and the two grip points).
"""
import math

import numpy as np

import tex as T
import kit
import pourwater as WA
from kit import box, cyl, sphere, lathe, tube, extrude, many, sheet

OFF = (0, -60, 0)
DECK = .58                                                       # top of the sledge planks
BASE = DECK + .55                                                # top of the statue's base block
BOY = (2.72, DECK, .0)                                           # where the water boy stands, in front of the stone feet
JUG = (3.21, 1.23, .0)                                           # middle of the jug when he holds it
JUG_TIP = -74                                                    # degrees about z: the mouth goes down towards the sand
POUR_FOOT = (3.99, 0, 0)                                         # where the water lands, just in front of the runner noses
MOUTH = (3.21 + .235 * math.sin(math.radians(74)), 1.23 + .235 * math.cos(math.radians(74)) - .03, 0)   # the lowest point of the tipped lip, a little inside
HEAP_ON, HEAP_OFF = (4.35, 0, 0), (4.35, -1.5, 0)
NOSE = 3.85                                                      # front end of the runners
ROPE_X0, ROPE_Y = 6.0, .95                                       # where the ropes reach hand height
FACE = (-.62, 5.45, 0)                                           # the stone face, for close pictures
TOP = 6.25
STEP = 1.28                                                      # metres between two haulers on one rope

STONE = {"alabaster": ("#cdb98e", "#a8905f", "#e3d3ab", "#8d774c"), "granite": ("#a9614c", "#80402f", "#c2826a", "#55302a")}


def mats(S, lane="dsand"):
    g = lambda n, f, *a, **k: T.get(S.texdir, "gi_" + n, f, *a, **k)
    for k, (b, d, l, sp) in STONE.items():
        if "gi_" + k not in S.mats:
            S.mat("gi_" + k, "#ffffff", g(k + "2", T.blotch, b, d, l, 1024, 5, 41 + len(k), 46, d), 3.4, .82, bump=.30)
            S.mat("gi_" + k + "_d", d, rough=.85)                # the same stone in shade colour, for small raised detail
    if "gi_wood" in S.mats:
        return
    S.mat("gi_wood", "#ffffff", g("wood", T.planks, "#8a5a34", 1024, 6, 77, "#3c2416"), 2.4, .78, bump=.6)
    S.mat("gi_beam", "#ffffff", g("beam", T.planks, "#6e4426", 1024, 2, 78, "#2a180e"), 3.0, .8, bump=.6)
    S.mat("gi_rope", "#c9a468", rough=.9)
    S.mat("gi_gold", "#d9a426", rough=.42, metal=.35)
    S.mat("gi_blue", "#2a4fa0", rough=.6)
    S.mat("gi_red", "#b23a2a", rough=.7)
    S.mat("gi_dark", "#2a2030", rough=.8)
    S.mat("gi_fist", "#17111c", rough=.38)
    S.mat("gi_clay", "#ffffff", g("clay", T.blotch, "#b5653a", "#8a4526", "#cf8452", 512, 5, 91, 60, "#6e3a20"), .8, .7, bump=.3)
    S.mat("gi_clay_wet", "#6e3a24", rough=.45)
    S.mat("gi_water", "#8fd0ee", rough=.12, emit=.16, alpha=.78)
    S.mat("gi_deep", "#2f7f9f", rough=.12)
    S.mat("gi_eye", "#eadfc6", rough=.6)
    S.mat("gi_wet", "#ffffff", g("wetb", T.blotch, "#a26d3c", "#8b5a30", "#b57d48", 1024, 5, 93, 90, "#7a4d28"), 5.0, .5, bump=.3)
    S.mat("gi_damp", "#ffffff", g("damp", T.blotch, "#c48f52", "#b07d44", "#d39f60", 1024, 5, 97, 90, "#9d6d3a"), 5.0, .8, bump=.3)
    S.mat("gi_wetcap", "#ffffff", g("wetcap", T.blotch, "#a26d3c", "#8b5a30", "#b57d48", 1024, 5, 93, 0), 5.0, .5, bump=.12)      # the moving front of the wet trail: no pebbles, they would travel with it
    S.mat("gi_dampcap", "#ffffff", g("dampcap", T.blotch, "#c48f52", "#b07d44", "#d39f60", 1024, 5, 97, 0), 5.0, .8, bump=.12)
    S.mat("gi_heap", "#ffffff", g("heap", T.blotch, "#dcae6c", "#c1904f", "#edc98e", 512, 6, 95, 120, "#b9853f"), 2.0, .95, bump=.5)


FIST_GROUPS = {2: [(0, 6), (6, 10)], 3: [(0, 6), (6, 10), (10, 12)]}      # by the number of ropes: which men share a node of fists


def hauler(i, line, fan=0.0, n=1):
    """place of hauler i (0 = nearest the sledge) on the rope whose z at the nose is `line`: (at, grip points) in the sledge's metres"""
    x = ROPE_X0 + .55 + STEP * i
    z = line + fan * (x - NOSE) * (1 if line > 0 else -1 if line < 0 else 0)
    return [round(x, 2), 0, round(z - .16, 2)], [[round(x + .40, 2), ROPE_Y, round(z, 2)], [round(x + .12, 2), ROPE_Y, round(z, 2)]]


def jug(S, node):
    """the clay water jug, built round the origin of `node` (about .56 high); its handle is on +x, it pours when turned about z"""
    jar = lathe([(.07, -.26), (.17, -.20), (.215, -.04), (.20, .10), (.12, .20), (.085, .25), (.115, .30)], 16)
    S.add(jar, "gi_clay", node=node)
    S.add(cyl(.218, .05, seg=16).move((0, -.07, 0)), "gi_clay_wet", node=node)
    S.add(tube([(.10, .22, 0), (.25, .14, 0), (.21, -.02, 0)], .022, 6), "gi_clay", node=node)
    S.add(cyl(.088, .008, seg=16).move((0, .245, 0)), "gi_dark", node=node, shadow=False)      # the dark inside, seen when it is empty
    S.node(node + "_w", (0, 0, 0), parent=node)                    # the water in its neck; the plan takes it away when the jug is dry
    S.add(cyl(.09, .010, seg=16).move((0, .262, 0)), "gi_deep", node=node + "_w", shadow=False)


def _ring(pts, r, seg=6):
    return tube(list(pts) + [pts[0]], r, seg, False)


def _smooth(p, n=5):
    """a soft curve through the points"""
    p = np.asarray(p, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = [p[0]]
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:]):
        for u in np.linspace(0, 1, n + 1)[1:]:
            out.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3))
    return np.array(out)


# ---------------------------------------------------------------- the wet trail: it lies still on the road and grows at the water's foot
WET_SEG, WET_N, WET_P, WET_Y = .5, 32, 5.0, .017                  # step of the growing end, how many steps, the pattern's period, height
WET_BODY = (5, 10, 20, 40)                                       # ready-made long pieces that go behind the growing end


def _edge(x, s):
    w = 2 * math.pi / WET_P
    return 1.42 + .10 * math.sin(w * x + s) + .08 * math.sin(3 * w * x + 1 + 2 * s) + .030 * math.sin(7 * w * x + 2 + s) + .008 * math.sin(17 * w * x + 3 * s)


def strip(x0, x1, half=_edge, k=1.0, extra=0.0, step=.0625, z0=0.0):
    """a flat ragged strip along x; half(x, side) gives its half width"""
    xs = np.linspace(x0, x1, max(2, int(round((x1 - x0) / step)) + 1))
    zs = np.linspace(-1, 1, 5)
    V = np.array([[(x, 0, z0 + q * (half(x, 1 if q >= 0 else -1) * k + extra)) for q in zs] for x in xs])
    return sheet(V, False)


def blob(rx, rz, seed=0, n=72, amp=.04):
    """a flat round patch with a ragged edge"""
    a = np.linspace(0, 2 * np.pi, n + 1)
    f = 1 + amp * np.sin(3 * a + seed) + amp * .7 * np.sin(7 * a + 2 * seed) + amp * .5 * np.sin(13 * a + seed)
    return sheet(np.array([[(0, 0, 0)] * (n + 1), np.stack([np.cos(a) * f * rx, a * 0, np.sin(a) * f * rz], 1)]), False)


def wet_road(S):
    """nodes wr0..wr31 (steps of the growing end, each built in place behind the origin), wrb5/10/20/40 (long pieces that end at their own x = 0) and wrcap (its round front)"""
    def put(m_in, m_out, nd, dy=-.004, cap=""):
        S.node(nd, OFF)
        S.add(m_out, "gi_damp" + cap, (0, dy, 0), node=nd, shadow=False)
        S.add(m_in, "gi_wet" + cap, node=nd, shadow=False)
    for k in range(WET_N):
        a, b = k * WET_SEG, (k + 1) * WET_SEG
        put(strip(a, b), strip(a, b, extra=.20), f"wr{k}")
    for n in WET_BODY:
        put(strip(-n, 0, step=.125), strip(-n, 0, extra=.20, step=.125), f"wrb{n}")
    def front(rf, rb, rz, seed):                                  # short in front of the water, long behind it
        m = blob(1.0, rz, seed)
        m.v[:, 0] *= np.where(m.v[:, 0] > 0, rf, rb)
        m.uv = m.boxuv()
        return m
    put(front(.80, 1.1, 1.52, 1), front(.98, 1.3, 1.72, 2), "wrcap", -.0115, "cap")      # its pale ring lies clearly under every wet piece
    for k, (rx, rz) in enumerate(((.15, .14), (.24, .22), (.33, .31), (.42, .41), (.51, .52), (.60, .64))):      # the first water on dry sand: a patch that grows, frame by frame
        put(blob(rx, rz, 3 + k, amp=.06), blob(rx + .10, rz + .10, 5 + k, amp=.06), f"wrs{k}")


def giant(S, node, at, stone="alabaster", ropes=(-.75, .75), rope_len=7.5, fan=0.0, yaw=0):
    mats(S)
    st, sd = "gi_" + stone, "gi_" + stone + "_d"
    S.node(node, at, (0, yaw, 0))
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m.move(p, r) if (p != (0, 0, 0) or r != (0, 0, 0)) else m, mat, node=node, **k)

    # ---- the sledge: two runners with turned-up noses, cross beams pegged through, a deck of planks
    prof = [(-3.55, 0), (2.9, 0), (3.5, .22), (NOSE, .60), (3.62, .70), (3.22, .44), (2.8, .32), (-3.55, .32)]
    run = extrude(prof, .34)
    A(many(run, [((0, 0, z), (0, 0, 0), 1) for z in (-.98, .98)]), "gi_beam")
    A(many(box(.26, .20, 2.56, .03), [((x, .30, 0), (0, 0, 0), 1) for x in (-3.2, -2.2, -1.2, -.2, .8, 1.8, 2.75)]), "gi_beam")
    A(many(box(.46, .10, 2.30, .015), [((x, .48, 0), (0, 0, 0), 1) for x in np.arange(-3.3, 3.05, .485)]), "gi_wood")
    A(many(cyl(.045, .10, seg=8), [((x, .50, z), (0, 0, 0), 1) for x in (-3.2, -2.2, -1.2, -.2, .8, 1.8, 2.75) for z in (-.98, .98)]), "gi_dark")   # pegs
    lash = []
    for x in (-3.2, -1.2, .8, 2.75):                             # rope lashings of beam to runner
        for z in (-.98, .98):
            lash.append(_ring([(x - .16, .02, z - .2), (x - .16, .54, z - .2), (x - .16, .54, z + .2), (x - .16, .02, z + .2)], .022))
            lash.append(_ring([(x + .16, .02, z - .2), (x + .16, .54, z - .2), (x + .16, .54, z + .2), (x + .16, .02, z + .2)], .022))
    A(sum(lash[1:], lash[0]), "gi_rope")
    A(many(box(.5, .26, .3, .02), [((2.0, DECK, z), (0, 20 * s, 0), 1) for z, s in ((-.95, 1), (.95, -1))] + [((-3.0, DECK, z), (0, -20 * s, 0), 1) for z, s in ((-.95, 1), (.95, -1))]), "gi_beam")   # wedges at the corners of the base

    # ---- the statue: base, seat with a high back, a seated lord with his hands on his knees
    A(box(5.0, .55, 2.06, .05), st, (-.3, DECK, 0))
    A(box(4.86, .07, 1.92, .01), sd, (-.3, DECK + .20, 0))        # a cut band round the base
    A(box(2.0, 1.85, 1.86, .05), st, (-1.5, BASE, 0))             # the seat
    A(box(.62, 4.35, 1.62, .05), st, (-2.42, BASE, 0))            # back pillar
    A(box(.50, .30, 1.74, .04), st, (-2.42, BASE + 4.33, 0))
    for z in (-.94, .94):                                         # raised frames and signs on the sides of the seat
        A(_ring([(-2.3, BASE + .2, z), (-.7, BASE + .2, z), (-.7, BASE + 1.65, z), (-2.3, BASE + 1.65, z)], .035, 4), sd)
        A(many(box(.16, .16, .05, .01), [((-2.05 + .33 * i, BASE + .38 + .30 * j, z), (0, 0, 0), .6 + .4 * ((i * 7 + j * 3) % 3) / 2) for i in range(4) for j in range(4)]), sd)
    A(many(box(.2, .16, .05, .01), [((-2.42, BASE + .5 + .42 * j, z), (0, 0, 0), 1) for j in range(9) for z in (-.83, .83)]), sd)                   # signs up the back pillar
    A(many(box(.58, 1.72, .56, .08), [((.22, BASE + .10, z), (0, 0, 4 * 0), 1) for z in (-.46, .46)]), st)        # shins
    A(many(box(1.05, .30, .54, .08), [((.62, BASE, z), (0, 0, 0), 1) for z in (-.46, .46)]), st)                  # feet
    A(many(box(1.62, .62, .60, .10), [((-.62, BASE + 1.72, z), (0, 0, 0), 1) for z in (-.46, .46)]), st)          # thighs
    A(box(1.50, .52, 1.66, .10), st, (-.78, BASE + 1.78, 0))      # the kilt across the lap
    A(many(box(.03, .46, .05, .0), [((-.02, BASE + 1.82, z), (0, 0, 0), 1) for z in np.linspace(-.7, .7, 11)]), sd)            # kilt folds
    A(box(1.02, 1.72, 1.52, .24), st, (-1.52, BASE + 1.85, 0))    # body
    A(box(1.06, .50, 1.92, .18), st, (-1.52, BASE + 3.10, 0))     # shoulders
    A(box(.30, .16, 1.60, .04), "gi_gold", (-1.06, BASE + 2.02, 0))             # belt
    A(many(cyl(.27, 1.28, .24, 12), [((-1.5, BASE + 1.98, z), (0, 0, 0), 1) for z in (-.98, .98)]), st)           # upper arms
    A(many(box(1.22, .40, .42, .10), [((-.78, BASE + 2.30, z), (0, 0, 0), 1) for z in (-.86, .86)]), st)          # forearms on the thighs
    A(many(box(.56, .17, .40, .07), [((-.02, BASE + 2.34, z), (0, 0, 0), 1) for z in (-.86, .86)]), st)             # hands flat on the knees
    A(many(box(.30, .02, .012, .0), [((.10, BASE + 2.505, z + dz), (0, 0, 0), 1) for z in (-.86, .86) for dz in (-.10, 0, .10)]), sd)   # fingers
    A(many(sphere(.36, 14, 10), [((-1.5, BASE + 3.30, z), (0, 0, 0), 1) for z in (-.96, .96)]), st)              # round shoulders
    A(many(sphere(.30, 12, 8), [((.22, BASE + 1.80, z), (0, 0, 0), 1) for z in (-.46, .46)]), st)                 # knees
    A(many(cyl(.30, .14, seg=14), [((-1.5, BASE + 2.74, z), (0, 0, 0), 1) for z in (-.98, .98)]), "gi_gold")   # armlets
    A(many(cyl(.235, .12, seg=12), [((-.44, BASE + 2.44, z), (0, 0, 90), 1) for z in (-.86, .86)]), "gi_gold")    # wristbands
    # broad collar: three coloured arcs lying on the chest
    for k, (r, m) in enumerate(((.50, "gi_gold"), (.62, "gi_blue"), (.74, "gi_red"), (.86, "gi_gold"))):
        pts = [(-1.00 + .012 * k, BASE + 3.62 - r * math.cos(a) * .55, r * math.sin(a)) for a in np.linspace(-1.25, 1.25, 16)]
        A(tube(pts, .055, 6), m)
    A(cyl(.34, .30, seg=14), st, (-1.5, BASE + 3.55, 0))          # neck
    HY = BASE + 4.32                                             # middle of the head
    A(sphere(.62, 22, 16, 1.12), st, (-1.36, HY, 0))
    A(extrude([(0, 0), (.21, 0), (.03, .40)], .15), st, (-.80, HY - .22, 0))    # nose
    A(many(box(.10, .30, .12, .04), [((-1.36, HY - .14, z), (0, 0, 0), 1) for z in (-.64, .64)]), st)             # ears
    A(cyl(.085, .52, .12, 10), st, (-.90, HY - 1.00, 0), (0, 0, -4))  # the long chin beard
    A(many(cyl(.125, .028, seg=10), [((-.90 + .007 * i, HY - .96 + .11 * i, 0), (0, 0, -4), 1 - .05 * i) for i in range(1, 5)]), sd)
    # painted eyes: pale almond, dark middle, a long dark line; brows and a small calm mouth
    A(many(sphere(.15, 12, 8), [((-.80, HY + .08, z), (0, 0, 0), (.22, .55, 1.0)) for z in (-.25, .25)]), "gi_eye", shadow=False)
    A(many(sphere(.075, 10, 6), [((-.775, HY + .08, z), (0, 0, 0), (.25, 1.0, 1.0)) for z in (-.24, .24)]), "gi_dark", shadow=False)
    lines = []
    for z in (-.25, .25):
        s_ = 1 if z > 0 else -1
        sk = lambda dy, zz, o=.030: (-1.36 + math.sqrt(max(.01, .62 ** 2 - zz * zz - (dy / 1.12) ** 2)) + o, HY + dy, zz)      # a point just outside the skin
        arc = lambda pts, r_: tube([sk(np.interp(u, [0, .45, 1], [q[0] for q in pts]) + pts[1][2] * math.sin(math.pi * u), np.interp(u, [0, 1], [pts[0][1], pts[2][1]])) for u in np.linspace(0, 1, 9)], r_, 5)
        lines.append(arc([(.10, z - .17 * s_), (.12, 0, .055), (.09, z + .22 * s_)], .020))
        lines.append(arc([(.06, z - .17 * s_), (.05, 0, -.045), (.08, z + .17 * s_)], .016))
        lines.append(arc([(.27, z - .17 * s_), (.28, 0, .030), (.24, z + .20 * s_)], .026))
    lines.append(tube([(-.775, HY - .37, -.17), (-.745, HY - .40, 0), (-.775, HY - .37, .17)], .022, 5))
    A(sum(lines[1:], lines[0]), "gi_dark", shadow=False)
    # the striped headcloth: a hood over the head and two flaps down to the chest
    A(sphere(.76, 22, 14, 1.0), "gi_gold", (-1.50, HY + .10, 0))
    A(box(.62, 1.50, 1.56, .12), "gi_gold", (-1.92, HY - 1.02, 0))
    A(many(box(.30, 1.34, .40, .08), [((-1.10, HY - 1.30, z), (0, 0, 0), 1) for z in (-.60, .60)]), "gi_gold")
    hoops = [tube([(-1.50 + .762 * math.cos(b_) * math.cos(a_), HY + .10 + .762 * math.sin(b_), .762 * math.cos(b_) * math.sin(a_)) for a_ in np.linspace(-2.25, 2.25, 26)], .022, 5) for b_ in np.linspace(.12, 1.25, 7)]
    A(sum(hoops[1:], hoops[0]), "gi_blue")
    A(many(box(.312, .06, .412, .0), [((-1.10, HY - 1.22 + .2 * j, z), (0, 0, 0), 1) for j in range(6) for z in (-.60, .60)]), "gi_blue")
    A(many(box(.632, .06, 1.572, .0), [((-1.92, HY - .95 + .24 * j, 0), (0, 0, 0), 1) for j in range(6)]), "gi_blue")
    A(tube([(-1.50 + .71 * math.cos(a_), HY + .40, .71 * math.sin(a_)) for a_ in np.linspace(-1.9, 1.9, 18)], .05, 6), "gi_gold")   # brow band
    A(tube([(-.80, HY + .42, 0), (-.70, HY + .60, 0), (-.74, HY + .78, 0), (-.66, HY + .84, 0)], [.06, .07, .08, .05], 7), "gi_gold")   # the brow snake

    # ---- ropes that hold the statue down, and the tow ropes
    hold = []
    for x in (-.9, -.2):
        half_ = [(x, .40, 1.18), (x, BASE + .2, 1.12), (x, BASE + 1.4, 1.13), (x, BASE + 2.45, 1.13), (x, BASE + 2.68, 1.08), (x, BASE + 2.755, .92), (x, BASE + 2.755, .78), (x, BASE + 2.66, .62), (x, BASE + 2.40, .52), (x, BASE + 2.345, .30)]
        hold.append(tube([(p, q, -r) for p, q, r in half_] + half_[::-1], .04, 6))
    hold.append(tube([(1.9, .40, -1.18), (1.5, BASE + .06, -1.06), (.9, BASE + .34, -.5), (.9, BASE + .34, .5), (1.5, BASE + .06, 1.06), (1.9, .40, 1.18)], .04, 6))
    hold.append(tube([(-3.2, .40, -1.18), (-2.75, BASE + 2.2, -.85), (-2.75, BASE + 2.2, .85), (-3.2, .40, 1.18)], .04, 6))
    A(sum(hold[1:], hold[0]), "gi_rope")
    tow = []
    for z in ropes:
        z1 = z + fan * (ROPE_X0 + rope_len - NOSE) * (1 if z > 0 else -1 if z < 0 else 0)
        zm = z + fan * (ROPE_X0 - NOSE) * (1 if z > 0 else -1 if z < 0 else 0)
        z0 = max(-.98, min(.98, z * 1.25))
        pts = [(3.55, .50, z0), (4.3, .66, z0 + (zm - z0) * .3), (5.1, .80, z0 + (zm - z0) * .7), (ROPE_X0, ROPE_Y - .03, zm)]
        n_ = int(rope_len / (STEP / 2))
        for q in range(1, n_ + 1):                               # the rope dips a little between two men
            u = q / n_
            pts.append((ROPE_X0 + rope_len * u, ROPE_Y - (.05 if q % 2 == 0 else 0), zm + (z1 - zm) * u))
        xe, sd_ = ROPE_X0 + rope_len, 1 if z >= 0 else -1
        pts += [(xe + .30, ROPE_Y - .16, z1), (xe + .52, .52, z1 + .03 * sd_), (xe + .66, .20, z1 + .06 * sd_), (xe + .84, .055, z1 + .12 * sd_), (xe + 1.15, .045, z1 + .26 * sd_), (xe + 1.5, .045, z1 + .24 * sd_), (xe + 1.8, .045, z1 + .05 * sd_), (xe + 2.1, .045, z1 + .02 * sd_)]
        tow.append(tube(_smooth(pts), .036, 7))
        A(_ring([(3.50, .30, z0 - .2), (3.50, .66, z0 - .2), (3.50, .66, z0 + .2), (3.50, .30, z0 + .2)], .05), "gi_rope")
        tow.append(sphere(.075, 10, 7).move((3.66, .53, z0)))     # the knot at the sledge's nose
    S.node(node + "_tow", (0, 0, 0), parent=node)
    S.add(sum(tow[1:], tow[0]), "gi_rope", node=node + "_tow")
    if fan:                                                       # the same ropes let go: `node`_stub hangs from the nose, `node`_slack lies in curves on the ground (it does not ride the sledge)
        S.node(node + "_stub", (0, -900, 0), parent=node)
        S.node(node + "_slack", OFF)
        for i, z in enumerate(ropes):
            z0, sg = max(-.98, min(.98, z * 1.25)), 1 if z >= 0 else -1
            S.add(tube(_smooth([(3.55, .50, z0), (3.78, .36, z0), (3.86, .14, z0 + .02), (3.98, -.10, z0 + .04)]), .036, 7) + sphere(.075, 10, 7).move((3.66, .50, z0)), "gi_rope", node=node + "_stub")
            pts = [(3.9 + .55 * q, .045, z0 + (z * (1 + fan * 2.2) - z0) * min(1, q / 5) + (.16 * math.sin(1.15 * q + 1.7 * i) + .07 * math.sin(2.6 * q + i)) * min(1, q / 3)) for q in range(15)]
            S.add(tube(_smooth(pts), .036, 7), "gi_rope", node=node + "_slack")

    # ---- the haulers' closed fists round the rope (the bodies stand behind it), one node for each group of men so that they leave with their men
    for g_, (a_, b_) in enumerate(FIST_GROUPS[len(ropes)]):
        S.node(f"{node}_fist{g_}", (0, -900, 0), parent=node)
        for j in range(a_, b_):
            for x, y, z in hauler(j // len(ropes), ropes[j % len(ropes)], fan)[1]:
                S.add(sphere(.058, 12, 8).move((x, y - .012, z)), "gi_fist", node=f"{node}_fist{g_}", shadow=False)

    # ---- moving parts
    S.node(node + "_heap", HEAP_OFF, parent=node)
    hp = lathe([(1.75, 0), (1.5, .22), (1.05, .52), (.55, .74), (.001, .82)], 20)
    S.add(hp.move((0, 0, 0), (0, 0, 0), (.62, 1, 1.0)), "gi_heap", node=node + "_heap")
    S.add(many(sphere(.07, 6, 4), [((.5 * math.cos(a * 2.4) * (1 - a / 14), .15 + .045 * a, 1.2 * math.sin(a * 1.7) * (1 - a / 16)), (0, 0, 0), .6 + .5 * (a % 3) / 2) for a in range(14)]), "gi_heap", node=node + "_heap", shadow=False)

    S.node(node + "_jug", OFF, parent=node)
    jug(S, node + "_jug")

    S.node(node + "_pour", OFF, parent=node)
    if node == "sledA":
        WA.build(S, kit, T, node, MOUTH, POUR_FOOT)
