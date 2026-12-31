"""An engine test shed of the 1940s in winter: the tilting test stand with the V12, the instrument board, bench, lathe, drawing board, the engine makers' gadget, an airfield outside.

    PLACES = {"engineshed": engineshed.engineshed}            # best look "indoor"; also "day", "dusk", "night"

Metres, y up, floor y = 0. The engine stands in the middle with its nose to +x (towards the open doors); the usual camera stands at +z and looks to -z.
Room: x -8 to 8, z -6 (back wall) to 10, eaves 4.7, ridge 7.0. Doors in the right wall, z -1.4 to 3.6.

Poses that fit together (each returns {part: {"rot": ..} or {"pos": ..}}, put them into a shot's nodes with "at" and "dur"):
    tilt_pose(t)           t = 0 level .. -55 nose down: rig, crank, crank_shaft, pinion, and the fuel behind the porthole that stays level
    fuel_up(t)             the fuel behind the porthole thrown to the top, at the tilt t
    gadget_pose(where, t)  where = 0 on the trolley, 1 on the engine (at the tilt t)
    pop_pose(o)            the gadget's lid: 0 = shut, 1 = thrown open, spring out
    dial_pose(a, b, c)     the three big needles: 0 = zero, .5 = good, 1 = red
    door_pose(o)           0 = shut, 1 = open (as built)
    bag_pose(shut)         the tool bag: 0 = open (as built), 1 = shut
    bag_swap(True)         shows `toolbag_open` in place of `toolbag`
    handle(t)              where the crank's wooden handle is at the tilt t; rim(t, k) = points on its rim
All texture and material names start with sh_ (shared sets of the library: wh_, ha_, fg_).
"""
import copy
import math

import cv2
import numpy as np

import forge as F
import haulers as H
import highsky as HV
import looks
import bigengine as ML
import tex as T
import wheels as W
from haulers import bx, rod, strut
from kit import Mesh, box, cyl, extrude, ground, lathe, many, sag, sheet, sphere, trs, tube
from snowkit import helix, loft

PI = math.pi
J = W.join
X0, X1, ZB, ZF, EAVE, RIDGE = -8.0, 8.0, -6.0, 10.0, 4.7, 7.0
DADO = 1.35                                                       # top of the brick part of the walls
DOOR = (-1.4, 3.6, 4.05)                                          # the door opening in the right wall: z from, z to, height
TRUSS = (-4.6, -1.8, 1.0, 3.8, 6.6, 9.4)
PIVOT = (0.0, 1.75, 0.0)                                          # the trunnions' axis (along z) = the middle of the engine
FRAME_Z = .86                                                     # the two A-frames of the stand
QUAD_R, QUAD_Z, QUAD_N = .78, -.64, 96                            # toothed quadrant: pitch radius, its plane, teeth of a full circle
PIN_A, PIN_N = 235.0, 12                                          # the small gear: direction from the pivot, teeth
GEAR = QUAD_N / PIN_N                                             # 8 turns of the small gear for one of the engine
TURN = 20.0                                                       # degrees of the hand wheel for one degree of tilt (18 degrees of tilt a turn)
CRANK, CRANK_YAW, CRANK_R = (-2.52, 1.06, -.86), -131.0, .36       # hand wheel: middle, direction of its axis (towards the person), radius
TROLLEY = (2.75, 0.0, -1.25)
GADGET_ON = (-.90, .60, 0.0)                                      # where the gadget sits on the engine, in the engine's own metres
BOARD = (1.35, -3.05)                                             # instrument board: x, z
DIALS = [(BOARD[0] + d, 2.02, BOARD[1] + .115) for d in (-.70, 0.0, .70)]
LATHE = (-5.35, -1.5)
CHUCK = (LATHE[0] - .40, 1.13, LATHE[1])
THIMBLE = (LATHE[0] - .165, 1.13, LATHE[1])                       # the end of the brass bar where the thimble is turned
CARRIAGE = (THIMBLE[0] + .055, 0.0, LATHE[1])                       # the lathe's carriage as built (slides along x)
TAILSTOCK = (LATHE[0] + .87, 0.0, LATHE[1])                       # the lathe's tailstock as built, at the right end of the bed (slides along x)
LATHE_HANDS = {"carriage": (.125, 1.195, .045), "tailstock": (-.02, 1.275, -.04), "tail_wheel": (.045, .055, 0.0)}      # where hands rest, each in the metres of its part
BENCH = (-5.35, -5.42)
CLOTH = (-4.55, .93, -5.32)
BIKE = (5.45, 0.0, 1.05)
BAG = (3.75, 0.0, .95)
CRATE = (3.71, 0.0, 1.03)                                         # the crate that carries the bag: 1.0 x .78, .50 high, turned by -6
CLOCK = (-3.30, 3.68)                                             # the wall clock: x, y
SPANNER = (3.42, .80, 1.45)                                       # where the hidden big spanner waits
FLAP_OPEN = -196.0                                                 # the tool bag's lid laid back (0 = shut)
STOVE = (6.75, 0.0, -4.75)


# ---------------------------------------------------------------- painted surfaces
def tex_floor(n=2048, seed=301):
    """8 m of old workshop concrete: four slabs with dark joints, trowel clouds, cracks, mended patches, soaked-in oil, scuffs of boots and tyres"""
    r = np.random.default_rng(seed)
    a, b, c = T.noise(n, 5, seed, 5), T.noise(n, 26, seed + 1, 4), T.noise(n, 90, seed + 2, 2)
    im = T.paint("#a69a88", "#7f7466", "#c2b6a2", np.clip(a * .6 + b * .3 + .06, 0, 1)) * (.94 + .12 * c)[..., None]
    for k in range(2):
        for j in range(2):
            im[k * n // 2:(k + 1) * n // 2, j * n // 2:(j + 1) * n // 2] *= r.uniform(.93, 1.05)
    k = np.clip((T.noise(n, 7, seed + 3, 5) - .60) / .16, 0, 1)[..., None] * .55
    im = im * (1 - k) + T.rgb("#4a423c") * k                      # soaked-in oil
    im = im + np.clip(T.strokes(n, 420, 130, 3, .2, 1.5, seed + 4), -1, 1)[..., None] * 9
    im = T.done(im)
    for q in range(2):                                            # tyre rubber
        x = int(r.uniform(.2, .8) * n)
        p = np.array([[x + 70 * math.sin(t * 3 + q * 2), t * n] for t in np.linspace(-.02, 1.02, 40)])
        ov = im.copy()
        for d in (-18, 18):
            cv2.polylines(ov, [np.int32(p + [d, 0])], False, T.hx("#5b5249"), 16, cv2.LINE_AA)
        im = cv2.addWeighted(ov, .22, im, .78, 0)
    im = T.cracks(im, n, 9, T.hx("#4d453d"), seed + 5, 22, 2)
    im = np.ascontiguousarray(im if im is not None else np.zeros((n, n, 3), np.uint8))
    for v in (0, n // 2):
        for f in ((lambda t: (int(t), v)), (lambda t: (v, int(t)))):
            cv2.line(im, f(0), f(n), T.hx("#4a4038"), 15, cv2.LINE_AA)
            cv2.line(im, tuple(q + 9 for q in f(0)), tuple(q + 9 for q in f(n)), T.hx("#c9bda8"), 3, cv2.LINE_AA)
    return im


def tex_grain(base="#b27c46", n=1024, seed=308):
    """one piece of planed wood: flowing grain along x, darker pores, a worn sheen; no joints, so that small parts look cut from one piece"""
    y = np.mgrid[0:n, 0:n][0].astype(np.float32) / n
    w, c = T.noise(n, 3, seed, 4), T.noise(n, 6, seed + 1, 3)
    v = y * 9 + (w - .5) * 1.5
    line = np.clip(1 - np.abs((v * 2) % 1 - .5) * 2 / .42, 0, 1)
    fine = np.clip(T.strokes(n, 2600, 120, 1, 0, .05, seed + 2), -1, 1)
    im = T.rgb(base) * (.90 + .20 * c - .12 * line * (.4 + .6 * w))[..., None]
    return T.done(im + fine[..., None] * 9)


def tex_draw(w=1280, h=896, seed=311):
    """the engineer's drawing: the round tank of the carburettor cut open, its float on a lever, the tap needle, the pipe; beside it the thimble with its hole, ringed in red. Lines and arrows, no words"""
    im = np.zeros((h, w, 3), np.float32) + T.rgb("#efe4c8")
    im *= (.95 + .08 * T.noise(w, 4, seed, 4)[:h, :w])[..., None]
    im = T.done(im)
    blue, dark, red, pale = T.hx("#2f4f86"), T.hx("#2b2f45"), T.hx("#c8362a"), T.hx("#b9c3cf")
    for x in range(0, w, 40):
        cv2.line(im, (x, 0), (x, h), pale if x % 200 else T.hx("#9fb0c2"), 1, cv2.LINE_AA)
    for y in range(0, h, 40):
        cv2.line(im, (0, y), (w, y), pale if y % 200 else T.hx("#9fb0c2"), 1, cv2.LINE_AA)
    cv2.rectangle(im, (24, 24), (w - 24, h - 24), dark, 4, cv2.LINE_AA)
    c, R = (430, 470), 270
    lv = 430
    fuel = np.zeros((h, w), np.uint8)
    cv2.circle(fuel, c, R - 16, 255, -1)
    fuel[:lv] = 0
    im[fuel > 0] = (im[fuel > 0] * .35 + np.array(T.rgb("#f0b24a")) * .65).astype(np.uint8)
    for q in range(-20, 40):                                      # hatched wall
        t = q / 40 * 2 * PI
        p = (int(c[0] + math.cos(t) * (R + 22)), int(c[1] + math.sin(t) * (R + 22)))
        s = (int(c[0] + math.cos(t + .09) * (R - 12)), int(c[1] + math.sin(t + .09) * (R - 12)))
        cv2.line(im, p, s, blue, 3, cv2.LINE_AA)
    for r_ in (R - 14, R + 24):
        cv2.circle(im, c, r_, dark, 9, cv2.LINE_AA)
    cv2.line(im, (c[0] - R + 30, lv), (c[0] + R - 30, lv), blue, 5, cv2.LINE_AA)
    cv2.circle(im, (360, 420), 86, T.hx("#f7edd4"), -1, cv2.LINE_AA)
    cv2.circle(im, (360, 420), 86, dark, 9, cv2.LINE_AA)
    cv2.circle(im, (360, 420), 10, dark, -1, cv2.LINE_AA)
    cv2.line(im, (360, 420), (600, 330), dark, 12, cv2.LINE_AA)
    cv2.circle(im, (600, 330), 17, T.hx("#f7edd4"), -1, cv2.LINE_AA)
    cv2.circle(im, (600, 330), 17, dark, 7, cv2.LINE_AA)
    cv2.line(im, (600, 330), (575, 250), dark, 10, cv2.LINE_AA)
    cv2.fillPoly(im, [np.int32([(556, 262), (594, 262), (582, 178), (568, 178)])], blue, cv2.LINE_AA)
    for x in (552, 598):
        cv2.line(im, (x, 60), (x, 200), dark, 9, cv2.LINE_AA)
    for x0, y0, x1, y1 in ((575, 70, 575, 150), (360, 420, 360, 560), (360, 420, 360, 290)):
        cv2.arrowedLine(im, (x0, y0), (x1, y1), red, 8, cv2.LINE_AA, 0, .28)
    # the thimble, large, with its hole and a red ring
    tx, ty = 985, 330
    body = np.int32([(tx - 95, ty + 130), (tx - 74, ty - 80), (tx - 40, ty - 118), (tx + 40, ty - 118), (tx + 74, ty - 80), (tx + 95, ty + 130)])
    cv2.fillPoly(im, [body], T.hx("#e6b452"), cv2.LINE_AA)
    cv2.polylines(im, [body], True, dark, 9, cv2.LINE_AA)
    cv2.rectangle(im, (tx - 112, ty + 128), (tx + 112, ty + 158), T.hx("#e6b452"), -1)
    cv2.rectangle(im, (tx - 112, ty + 128), (tx + 112, ty + 158), dark, 8, cv2.LINE_AA)
    cv2.ellipse(im, (tx, ty - 96), (24, 11), 0, 0, 360, dark, -1, cv2.LINE_AA)
    cv2.ellipse(im, (tx + 4, ty - 92), (86, 52), -8, 0, 350, red, 8, cv2.LINE_AA)
    cv2.line(im, (tx, ty - 200), (tx, ty + 200), blue, 2, cv2.LINE_AA)
    cv2.circle(im, (tx, 690), 104, T.hx("#e6b452"), -1, cv2.LINE_AA)
    cv2.circle(im, (tx, 690), 104, dark, 9, cv2.LINE_AA)
    cv2.circle(im, (tx, 690), 74, dark, 4, cv2.LINE_AA)
    cv2.circle(im, (tx, 690), 24, dark, -1, cv2.LINE_AA)
    for s in (-1, 1):
        cv2.arrowedLine(im, (tx + s * 40, 830), (tx + s * 104, 830), blue, 4, cv2.LINE_AA, 0, .3)
        cv2.line(im, (tx + s * 104, 700), (tx + s * 104, 846), blue, 3, cv2.LINE_AA)
        cv2.arrowedLine(im, (c[0] + s * 60, 812), (c[0] + s * R, 812), blue, 4, cv2.LINE_AA, 0, .12)
    cv2.circle(im, (1180, 800), 46, T.hx("#c9a878"), 6, cv2.LINE_AA)                          # a tea ring
    return im


def tex_dial(kind=0, n=512):
    """face of a big instrument: ticks, a green arc for good, red for bad, a small picture of what it measures (0 = fuel, 1 = turning propeller, 2 = heat). Zero lies at 120 degrees to the left of the top, red to the right"""
    im = np.zeros((n, n, 3), np.uint8) + np.array(T.hx("#f6eed8"), np.uint8)
    c, dark = n // 2, (38, 34, 42)
    arc = lambda a, b, col, r=.80, w=.085: cv2.ellipse(im, (c, c), (int(c * r), int(c * r)), -90, a, b, T.hx(col), int(c * w * 2), cv2.LINE_AA)
    arc(-34, 38, "#3f9a55")
    arc(72, 121, "#d23a2a")
    if kind == 0:
        arc(-121, -78, "#d23a2a")
    for k in range(25):
        a = math.radians(-120 + 10 * k)
        big = k % 4 == 0
        p = lambda r: (int(c + math.sin(a) * c * r), int(c - math.cos(a) * c * r))
        cv2.line(im, p(.66 if big else .74), p(.90), dark, 13 if big else 5, cv2.LINE_AA)
    y = int(n * .74)
    if kind == 0:
        cv2.circle(im, (c, y + 8), 27, T.hx("#e8a02a"), -1, cv2.LINE_AA)
        cv2.fillPoly(im, [np.int32([(c - 24, y - 4), (c + 24, y - 4), (c, y - 54)])], T.hx("#e8a02a"), cv2.LINE_AA)
    elif kind == 1:
        for q in range(4):
            cv2.ellipse(im, (int(c + 25 * math.cos(q * PI / 2 + .78)), int(y + 25 * math.sin(q * PI / 2 + .78))), (26, 9), 45 + 90 * q, 0, 360, T.hx("#b5762f"), -1, cv2.LINE_AA)
        cv2.circle(im, (c, y), 10, dark, -1, cv2.LINE_AA)
    else:
        cv2.line(im, (c, y - 44), (c, y + 14), T.hx("#d23a2a"), 15, cv2.LINE_AA)
        cv2.circle(im, (c, y + 20), 19, T.hx("#d23a2a"), -1, cv2.LINE_AA)
    cv2.circle(im, (c, c), c - 4, dark, 8, cv2.LINE_AA)
    return im


def tex_clock(n=512):
    x = np.full((n, n, 3), 0, np.uint8)
    c = n // 2
    x[:] = T.hx("#f4ecd8")
    for k in range(60):
        a = k / 60 * 2 * PI
        r0 = c * (.72 if k % 5 == 0 else .86)
        cv2.line(x, (int(c + math.sin(a) * r0), int(c - math.cos(a) * r0)), (int(c + math.sin(a) * c * .92), int(c - math.cos(a) * c * .92)), (40, 34, 40), 16 if k % 5 == 0 else 4, cv2.LINE_AA)
    return x


def tex_iron(base="#b9b3a2", n=1024, k=9, seed=331):
    return T.ribs(base, n, k, seed, .25)


def tex_grass(n=2048, seed=341):
    """a winter airfield: dull green and straw grass, wheel tracks, worn earth"""
    a, b = T.noise(n, 5, seed, 5), T.noise(n, 60, seed + 1, 3)
    im = T.paint("#82994c", "#5c7a3a", "#b3b263", np.clip(a * .75 + b * .3 - .02, 0, 1))
    im = im + np.clip(T.strokes(n, 5200, 34, 3, PI / 2, .5, seed + 2), -1, 1)[..., None] * 26
    k = np.clip((T.noise(n, 9, seed + 3, 4) - .70) / .1, 0, 1)[..., None] * .5
    return T.done(im * (1 - k) + T.rgb("#8c7a55") * k)


def tex_leather(base="#8a5230", n=512, seed=351):
    f = T.noise(n, 40, seed, 3)
    im = T.rgb(base) * (.80 + .36 * T.noise(n, 5, seed + 1, 4) + .16 * (f - .5))[..., None]
    return T.done(im + np.clip(T.strokes(n, 160, 40, 2, .4, 1.5, seed + 2), 0, 1)[..., None] * 24)


def tex_coat(base="#4d7a63", n=1024, seed=361):
    """thick machine paint: brush clouds, oily finger marks, chips down to bare iron"""
    r = np.random.default_rng(seed)
    im = T.rgb(base) * (.90 + .16 * T.noise(n, 5, seed, 4) + .06 * (T.noise(n, 50, seed + 1, 2) - .5))[..., None]
    k = (np.clip((T.noise(n, 11, seed + 2, 4) - .64) / .2, 0, 1) * .45)[..., None]
    im = im * (1 - k) + T.rgb("#3a342c") * k
    im = np.ascontiguousarray(im)
    for _ in range(120):
        c, s = r.integers(0, n, 2), r.uniform(1.5, 5)
        p = np.int32([[c[0] + math.cos(a) * s * r.uniform(.5, 1.5), c[1] + math.sin(a) * s * r.uniform(.5, 1.3)] for a in np.linspace(0, 6.28, 8)[:-1]])
        cv2.fillPoly(im, [p], (92, 74, 58), cv2.LINE_AA)
    return T.done(im)


def mats(S):
    """every surface of the shed; safe to call more than once"""
    if "sh_floor" in S.mats:
        return
    F.basics(S)
    ML.mats(S)
    g = lambda name, fn, *a, **k: T.get(S.texdir, "sh_" + name, fn, *a, **k)
    m = lambda name, f, uv=1.0, rough=.8, metal=0.0, **k: S.mat("sh_" + name, k.pop("color", "#ffffff"), f, uv, rough, metal, **k)
    m("floor", g("floor", tex_floor), 8.0, .80, bump=.5)
    m("brick", g("brick18", T.bricks, "#a5543c", "#c9b594", 2048, 18, 304), 1.35, .92, bump=.6)
    m("wall", g("wall", F.tex_boards, "#c8b588", 1024, 305, 6, .30, "#a59a80", .30), 1.25, .88, bump=.55)
    m("roof", g("roof", F.tex_boards, "#b9a47c", 1024, 306, 7, .30, "#8f8468", .30), 1.4, .92, bump=.5)
    m("door", g("door", F.tex_boards, "#4c7060", 1024, 307, 6, .45, "#a08a66", .30), 1.15, .82, bump=.6)
    m("wood", g("grain", tex_grain, "#b27c46", 1024, 308), .8, .62, bump=.25)
    m("woodd", g("graind", tex_grain, "#7d5232", 1024, 309), .8, .70, bump=.25)
    m("redc", g("redc", tex_coat, "#b5352a", 1024, 367), 1.1, .40, .08, bump=.12)
    m("crate", g("grainl", tex_grain, "#c99c62", 1024, 310), .7, .85, bump=.35)
    m("lam", g("lam", T.planks, "#c07f3c", 1024, 9, 312, "#7a4a22", False), .32, .30, bump=.2)
    m("green", g("green", tex_coat, "#4a7f66"), 1.1, .40, .12, bump=.15)
    m("blue", g("blue", tex_coat, "#4f7790", 1024, 363), 1.1, .40, .12, bump=.15)
    m("steelwork", g("steelwork", tex_coat, "#66756c", 1024, 364), 1.6, .55, .15, bump=.2)
    m("iron", g("iron", tex_coat, "#4a5058", 1024, 365), 1.1, .46, .25, bump=.2)
    m("draw", g("draw", tex_draw), 1.0, .75)
    for k in range(3):
        m("dial%d" % k, g("dial%d" % k, tex_dial, k), 1.0, .5, emit=.08)
    m("clock", g("clock", tex_clock), 1.0, .6)
    m("grass", g("grass", tex_grass), 7.0, .95, bump=.5)
    m("apron", g("floor", tex_floor), 8.0, .88, bump=.5, color="#efe8da")
    m("corr", g("corr", tex_iron, "#8f9a94"), 2.0, .6, .2, bump=.5)
    m("leather", g("leather", tex_leather), .5, .48, bump=.3)
    m("cloth", g("cloth", F.tex_cloth, "#ded2b0", 1024, 366, .45), .9, .95, bump=.3)
    m("sack", g("sack", T.sacks), .7, .95, bump=.5)
    for k, (seed, col, am) in enumerate(((371, (26, 22, 24), .72), (372, (44, 34, 26), .5))):
        m("stain%d" % k, g("stain%d" % k, _stain, 512, seed, col, am), 1.0, .30 if k == 0 else .75, alpha=.995)
    S.mat("sh_beam", "#ffeec4", T.get(S.texdir, "sh_shaft", T.shaft), 1.0, kind="glow", alpha=.24)
    for n, c, r, me in (("black", "#24262c", .40, .1), ("dark", "#1b191e", .95, 0), ("steel", "#adb5bd", .24, .85), ("steeld", "#7d858e", .42, .5), ("brass", "#cf9734", .22, .9), ("copper", "#cd7340", .24, .75),
                        ("red", "#c0352a", .36, 0), ("yellow", "#e6b02e", .42, 0), ("cream", "#efe5cc", .5, 0), ("enamel", "#2f6a55", .22, .05), ("white", "#f3eee2", .32, 0), ("rubber", "#2b2a2f", .8, 0),
                        ("tape", "#e9dfc3", .9, 0), ("coal", "#23211f", .8, 0), ("rope", "#c4a56c", .95, 0), ("tweed", "#7a6a50", .95, 0), ("navy", "#34466b", .95, 0), ("paper", "#f1e8cf", .9, 0),
                        ("bread", "#d79f55", .9, 0), ("ham", "#d97a68", .7, 0), ("tea", "#7a4218", .3, 0), ("cat", "#d98f3e", .95, 0), ("catl", "#f4e2c2", .95, 0), ("pencil", "#e0a52c", .5, 0),
                        ("outline", "#3e4a44", .9, 0), ("pegboard", "#8fa593", .85, 0), ("chalk", "#f5f0e4", .9, 0), ("saw", "#dcb876", .95, 0), ("saw2", "#c79a58", .95, 0), ("tin", "#8e969d", .34, .6), ("oil", "#2a211b", .10, .1), ("hedge", "#4c5a34", 1, 0), ("bark", "#6e5f55", 1, 0),
                        ("rust", "#8a4a2a", .85, 0), ("burnt", "#3a3230", .8, .1), ("shaving", "#f2c050", .22, .8), ("far", "#8fa79b", 1, 0), ("far2", "#a8bcc0", 1, 0), ("hat", "#5a4636", .9, 0)):
        S.mat("sh_" + n, c, rough=r, metal=me)
    S.mat("sh_glass", "#d8ebec", rough=.06, metal=.1, alpha=.20)
    S.mat("sh_jar", "#cfe9ea", rough=.05, metal=.1, alpha=.26)
    S.mat("sh_hose", "#ffe9b8", rough=.12, alpha=.34)
    S.mat("sh_fuel", "#f0a62c", rough=.2, emit=.25)
    S.mat("sh_bulb", "#ffe9b0", kind="flat", emit=1.7)
    S.mat("sh_dust", "#ffeec2", kind="flat", alpha=.35)
    S.mat("sh_ember", "#ff7a2a", kind="flat", emit=1.5)
    S.mat("sh_blade", "#93a659", rough=.95, leafy=True, wind=.03, root=True)


def _stain(n, seed, col, amax):
    """spilt oil: an uneven blot, darker inside, drops round it (RGBA)"""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n * 2 - 1
    a, rr, ph = np.arctan2(yy, xx), np.hypot(xx, yy), r.uniform(0, 6.28, 4)
    e = .60 * (1 + .22 * np.sin(2 * a + ph[0]) + .14 * np.sin(3 * a + ph[1]) + .08 * np.sin(5 * a + ph[2]) + .05 * np.sin(9 * a + ph[3]))
    al = (np.clip((e - rr) / .22, 0, 1) * (.5 + .5 * T.noise(n, 6, seed, 3)) * amax * 255).astype(np.float32)
    for _ in range(16):
        q, d = r.uniform(0, 6.28), r.uniform(.62, .92)
        cv2.circle(al, (int((.5 + .5 * d * math.cos(q)) * n), int((.5 + .5 * d * math.sin(q)) * n)), int(r.integers(2, 9)), float(amax * 200), -1, cv2.LINE_AA)
    return np.dstack([np.full((n, n), c, np.float32) for c in col] + [cv2.GaussianBlur(al, (0, 0), 1.5)]).astype(np.uint8)


# ---------------------------------------------------------------- frames and small shapes
class At:
    """a thing's own metres: everything added is turned by yaw and set at `at` (or lies in the part `node`)"""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0, node=None):
        s.S, s.at, s.yaw, s.node = S, tuple(float(v) for v in at), yaw, node

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, shadow=True):
        if any(np.ravel(at)) or any(np.ravel(rot)) or np.any(np.asarray(scale) != 1.0):
            m = m.move(at, rot, scale)
        s.S.add(m, mat, s.at, (0, s.yaw, 0), node=s.node, shadow=shadow)

    def world(s, p):
        return tuple(float(v) for v in (trs(s.at, (0, s.yaw, 0)) @ [*p, 1.0])[:3])

    def sub(s, at=(0, 0, 0), yaw=0.0):
        return At(s.S, s.world(at), s.yaw + yaw, s.node)


def lay(w, d, y=.004):
    """a picture lying on the floor, facing up"""
    return Mesh([[-w / 2, y, d / 2], [w / 2, y, d / 2], [w / 2, y, -d / 2], [-w / 2, y, -d / 2]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


def disc_z(r, z=0.0, n=40):
    """a round picture that faces +z, the whole texture on it"""
    a = np.linspace(0, 2 * PI, n, endpoint=False)
    V = np.vstack([[[0, 0, z]], np.c_[np.cos(a) * r, np.sin(a) * r, np.full(n, z)]])
    return Mesh(V, [[0, 1 + k, 1 + (k + 1) % n] for k in range(n)], uv=np.vstack([[[.5, .5]], np.c_[.5 + np.cos(a) / 2, .5 + np.sin(a) / 2]]))


def face_z(w, h, z=0.0):
    """a picture standing up, facing +z, middle at 0"""
    return Mesh([[-w / 2, -h / 2, z], [w / 2, -h / 2, z], [w / 2, h / 2, z], [-w / 2, h / 2, z]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


def ibeam(a, b, h=.18, w=.12):
    return F.beam(a, b, h, w, .016)


def bolts(pts, axis="z", r=.012):
    return H.nuts(pts, r, {"z": (90, 0, 0), "-z": (-90, 0, 0), "y": (0, 0, 0), "x": (0, 0, -90), "-x": (0, 0, 90)}[axis])


def bend(pts, r, n=7, seg=8, caps=False):
    return tube(W.crv(pts, n), r, seg, caps)


def handwheel(r, th=.018, spokes=5, axis=0.0):
    """a valve or machine hand wheel round z: rim, dished spokes, hub"""
    m = [W.torus(r, th, 30, 8), W.zlathe([(.001, axis - .03), (r * .22, axis - .03), (r * .24, axis - .01), (r * .20, axis + .03), (.001, axis + .035)][::1], 16)]
    m += [tube([(math.cos(a) * r * .16, math.sin(a) * r * .16, axis), (math.cos(a) * r * .6, math.sin(a) * r * .6, axis * .5), (math.cos(a) * r * .98, math.sin(a) * r * .98, 0)], th * .62, 7) for a in np.arange(spokes) * 2 * PI / spokes]
    return J(m)


# ---------------------------------------------------------------- the building
def _window(g, x, y, w, h, cols=4, rows=4, tape=True, blind=True, open_=None):
    """a steel factory window in a wall frame g (x along the wall, z into the room): frame, bars, glass, paper tape crosses, a rolled black-out blind, a sill"""
    fr = [box(w, .06, .10, .008).move((x, y, -.10)), box(w, .06, .10, .008).move((x, y + h - .06, -.10))] + [box(.06, h, .10, .008).move((x + s * (w / 2 - .03), y, -.10)) for s in (-1, 1)]
    xs, ys = np.linspace(x - w / 2 + .03, x + w / 2 - .03, cols + 1), np.linspace(y + .03, y + h - .03, rows + 1)
    fr += [box(.026, h - .1, .045, .005).move((q, y + .05, -.10)) for q in xs[1:-1]] + [box(w - .1, .026, .045, .005, False).move((x, q, -.10)) for q in ys[1:-1]]
    g.add(J(fr), "sh_steelwork")
    g.add(face_z(w - .08, h - .08, -.112).move((x, y + h / 2, 0)), "sh_glass", shadow=False)
    if tape:
        t = []
        for i in range(cols):
            for k in range(rows):
                a, b, c, d = xs[i] + .02, xs[i + 1] - .02, ys[k] + .02, ys[k + 1] - .02
                for p, q in (((a, c), (b, d)), ((a, d), (b, c))):
                    L = math.hypot(q[0] - p[0], q[1] - p[1])
                    t.append(box(L, .020, .003, 0, False).move((0, 0, 0), (0, 0, math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])))).move(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, -.106)))
        g.add(J(t), "sh_tape", shadow=False)
    if blind:
        g.add(cyl(.055, w + .10, None, 12).move((0, -(w + .1) / 2, 0)).move(rot=(0, 0, 90)).move((x, y + h + .02, .03)), "sh_dark")
        g.add(J([box(.03, .16, .11, .006, False).move((x + s * (w / 2 + .06), y + h + .02, .02)) for s in (-1, 1)]), "sh_woodd")
        g.add(tube([(x + w / 2 - .12, y + h, .06), (x + w / 2 - .11, y + h - .55, .055)], .005, 5) + sphere(.018, 8, 6).move((x + w / 2 - .11, y + h - .57, .055)), "sh_rope")
    g.add(box(w + .24, .055, .24, .012).move((x, y - .055, .02)), "sh_wood")


def _walls(S):
    """four walls: brick low down, painted boards above, steel posts, windows, the great door opening"""
    back, right, left, front = At(S, (0, 0, ZB)), At(S, (X1, 0, 0), -90), At(S, (X0, 0, 0), 90), At(S, (0, 0, ZF), 180)
    z0, z1, dh = DOOR
    win_b = [(-4.9, 2.42, 2.3, 2.0), (-1.7, 2.42, 2.3, 2.0), (1.5, 2.42, 2.3, 2.0), (4.7, 2.42, 2.3, 2.0)]
    win_l = [(-x, 1.95, 2.2, 2.2) for x in (-2.9, 1.9, 5.3)]                                  # local x of the left wall is -z
    win_r = [(6.9, 1.95, 2.2, 2.2), (-4.2, 1.95, 2.0, 2.2)]
    win_f = [(-4.5, 1.95, 2.4, 2.2), (0, 1.95, 2.4, 2.2), (4.5, 1.95, 2.4, 2.2)]
    gab = [(-1.55, 5.05), (1.55, 5.05), (1.55, 5.78), (0, 6.32), (-1.55, 5.78)]
    for g, a, b, wins, gable, door in ((back, X0, X1, win_b, True, None), (right, ZB, ZF, win_r, False, (z0, z1, dh)), (left, -ZF, -ZB, win_l, False, None), (front, -X1, -X0, win_f, True, None)):
        sh = g is not front
        brick = [(a, b)] if not door else [(a, door[0]), (door[1], b)]
        for u, v in brick:
            g.add(F.holed(F.rect(u - (.16 if u == a else 0), v + (.16 if v == b else 0), -.05, DADO), [], .26).move((0, 0, -.13)), "sh_brick", shadow=sh)
            g.add(box(v - u, .075, .13, .012).move(((u + v) / 2, DADO, -.03)), "sh_woodd", shadow=sh)
            g.add(box(v - u, .16, .05, .01).move(((u + v) / 2, 0, .02)), "sh_black", shadow=sh)               # a tarred foot
        P = []                                                    # the boarded part in plain pieces round the openings
        e = .16                                                   # the walls run on a little past the corners
        cut = sorted([(q[0] - q[2] / 2, q[0] + q[2] / 2, q[1], q[1] + q[3]) for q in wins] + ([(door[0], door[1], DADO, door[2])] if door else []))
        u = a - e
        for x0, x1, y0, y1 in cut:
            P += [F.rect(u, x0, DADO, EAVE), F.rect(x0, x1, y1, EAVE)] + ([F.rect(x0, x1, DADO, y0)] if y0 > DADO else [])
            u = x1
        P.append(F.rect(u, b + e, DADO, EAVE))
        if gable:
            k, gx = (RIDGE - EAVE) / X1, 1.55
            yr = RIDGE - k * gx
            P += [[(-X1 - e, EAVE), (-gx, EAVE), (-gx, yr)], [(gx, EAVE), (X1 + e, EAVE), (gx, yr)], F.rect(-gx, gx, EAVE, 5.05), [(-gx, 5.78), (0, 6.32), (0, RIDGE), (-gx, yr)], [(0, 6.32), (gx, 5.78), (gx, yr), (0, RIDGE)]]
        g.add(J([F.holed(q, [], .12) for q in P]).move((0, 0, -.10)), "sh_wall", shadow=sh)
        for q in wins:
            _window(g, *q, blind=g is not front)
        if gable:                                                 # the window in the gable
            g.add(F.ring(gab, .035, 6).move((0, 0, -.08)), "sh_steelwork")
            g.add(J([box(.03, 1.3 - abs(x) * .345, .05, .005).move((x, 5.05, -.10)) for x in (-1.0, -.5, 0, .5, 1.0)] + [box(3.1, .03, .05, .005, False).move((0, y, -.10)) for y in (5.42, 5.78)]), "sh_steelwork")
            g.add(extrude(gab, .004).move((0, 0, -.12)), "sh_glass", shadow=False)
        g.add(box(b - a, .16, .12, .015, False).move(((a + b) / 2, EAVE - .02, .02)), "sh_steelwork", shadow=sh)                             # wall plate
        if not gable:
            rail = [(a, b)] if not door else [(a, door[0] - .1), (door[1] + .1, b)]
            for u, v in rail:
                g.add(box(v - u, .09, .06, .01, False).move(((u + v) / 2, 1.82, -.01)), "sh_woodd", shadow=sh)
    # steel posts under the trusses, with foot plates
    for z in TRUSS:
        for x, s in ((X0, 1), (X1, -1)):
            if s < 0 and DOOR[0] - .2 < z < DOOR[1] + .1:
                continue
            S.add(ibeam((x + s * .11, .02, z), (x + s * .11, EAVE, z), .18, .15), "sh_steelwork")
            S.add(box(.30, .03, .28, .005).move((x + s * .13, 0, z)), "sh_steelwork")
            S.add(bolts([(x + s * .13 + i * .10, .045, z + k * .10) for i in (-1, 1) for k in (-1, 1)], "y", .014), "sh_steeld")
    # door frame of steel channels with rivets
    p = [box(.16, dh + .1, .18, .012).move((X1 - .02, 0, z)) for z in (z0 - .09, z1 + .09)] + [box(.18, .22, z1 - z0 + .36, .012).move((X1 - .02, dh, (z0 + z1) / 2))]
    S.add(J(p), "sh_steelwork")
    S.add(H.studs([(X1 - .105, y, z) for y in np.arange(.2, dh, .22) for z in (z0 - .09, z1 + .09)], .014), "sh_steelwork")


def _doors(S):
    """two great board doors on a rail inside the right wall, both slid open; `door` is the far one (towards the back wall), `door2` the near one"""
    z0, z1, dh = DOOR
    w, h = (z1 - z0) / 2 + .06, dh + .02
    x = X1 - .20
    S.add(box(.05, .10, (z1 - z0) * 2 + .1, .008).move((x, dh + .16, (z0 + z1) / 2)), "sh_steeld")
    S.add(box(.09, .02, (z1 - z0) * 2 + .1, .004).move((x, dh + .26, (z0 + z1) / 2)), "sh_steelwork")
    S.add(J([box(.16, .05, .06, .006).move((x + .06, dh + .18, z)) for z in np.linspace(z0 - 2.3, z1 + 2.3, 9)]), "sh_steelwork")
    for name, zc in (("door", (z0 + (z0 + z1) / 2) / 2), ("door2", (z1 + (z0 + z1) / 2) / 2)):
        s = -1 if name == "door" else 1
        S.node(name, (x, 0, zc + s * w), (0, 0, 0))
        A = lambda m, mt: S.add(m, mt, node=name)
        A(bx(-.03, .03, .06, h, -w / 2, w / 2, .008), "sh_door")
        fr = [bx(-.065, -.03, y, y + .17, -w / 2, w / 2, .01) for y in (.06, h * .48, h - .17)] + [bx(-.065, -.03, .06, h, z - .08, z + .08, .01) for z in (-w / 2 + .08, w / 2 - .08)]
        for a, b in ((.23, h * .48), (h * .48 + .17, h - .17)):
            fr.append(strut((-.048, a + .04, -w / 2 + .18), (-.048, b - .04, w / 2 - .18), .034, .15, .008))
        A(J(fr), "sh_woodd")
        A(bolts([(-.068, y, z) for y in (.15, h * .48 + .085, h - .085) for z in np.linspace(-w / 2 + .08, w / 2 - .08, 6)], "-x", .018), "sh_steeld")
        A(J([box(.03, .42, .07, .006).move((-.055, h - .16, z)) for z in (-w * .32, w * .32)] + [W.xlathe([(.001, -.03), (.075, -.03), (.075, -.012), (.055, -.008), (.055, .008), (.075, .012), (.075, .03), (.001, .03)], 18).move((0, h + .22, z)) for z in (-w * .32, w * .32)]), "sh_steeld")
        A(bend([(-.07, 1.0, -s * (w / 2 - .30)), (-.14, 1.02, -s * (w / 2 - .30)), (-.14, 1.30, -s * (w / 2 - .30)), (-.07, 1.32, -s * (w / 2 - .30))], .014, 5), "sh_steeld")
        A(box(.045, .13, .30, .006).move((-.052, 1.09, -s * (w / 2 - .55))), "sh_steeld")
        A(bx(-.075, -.031, .06, .34, -w / 2 + .16, w / 2 - .16, .004), "sh_corr")                             # kick plate
    S.add(bx(X1 - .55, X1 + .25, -.02, .012, z0 - .1, z1 + .1, .004), "sh_steeld")                                  # threshold plate


def _roof(S):
    """board roof on purlins with a wide strip of glass in each slope, six riveted steel trusses, a runway beam"""
    k = (RIDGE - EAVE) / X1
    y = lambda x, o=0.0: RIDGE - k * abs(x) + o
    zc, L = (ZB + ZF) / 2, ZF - ZB + .5
    ang = math.degrees(math.atan(k))
    ga, gb = 1.9, 6.4                                             # the glass lies between these distances from the ridge
    for s in (-1, 1):
        for a, b in ((0, ga), (gb, X1 + .35)):
            m = box(math.hypot(b - a, k * (b - a)) + .02, .05, L, .004, False)
            S.add(m.move(((a + b) / 2 * s, y((a + b) / 2, .055), zc), (0, 0, -ang * s)), "sh_roof")
        zs = np.linspace(ZB - .1, ZF + .1, 27)
        S.add(J([strut((ga * s, y(ga, .03), z), (gb * s, y(gb, .03), z), .030, .055) for z in zs]), "sh_steelwork")
        P = [[s * ga, y(ga, .05), ZB - .1], [s * ga, y(ga, .05), ZF + .1], [s * gb, y(gb, .05), ZF + .1], [s * gb, y(gb, .05), ZB - .1]]
        q = Mesh(P, [[0, 1, 2], [0, 2, 3]])
        S.add(q if q.n[0][1] < 0 else Mesh(q.v, q.i[:, ::-1], -q.n, q.uv), "sh_glass", shadow=False)
        S.add(J([box(.075, .14, L, .01, False).move((x * s, y(x, -.05), zc)) for x in (.12, ga, 3.4, 4.9, gb, 7.7)]), "sh_woodd")
    S.add(box(.05, .26, L, .008, False).move((0, y(0, -.10), zc)), "sh_woodd")
    A = []
    G = []
    for z in TRUSS:
        ch = EAVE + .06
        for d in (-.05, .05):
            A += [strut((X0 + .1, ch, z + d), (X1 - .1, ch, z + d), .012, .10, .003)]
            for s in (-1, 1):
                A.append(strut((s * (X1 - .1), y(X1 - .1, -.20), z + d), (0, y(0, -.20), z + d), .012, .10, .003))
        nodes = [0, 2.0, 4.0, 6.0]
        for x in nodes:
            for s in ((-1, 1) if x else (1,)):
                A.append(strut((x * s, ch, z), (x * s, y(x, -.20), z), .055, .055, .004))
                G += [(x * s, ch + .02, z), (x * s, y(x, -.22), z)]
        for s in (-1, 1):
            for a, b in ((0, 2.0), (2.0, 4.0), (4.0, 6.0)):
                A.append(strut((a * s, ch, z), (b * s, y(b, -.20), z), .045, .045, .004))
    S.add(J(A), "sh_steelwork")
    S.add(many(box(.34, .22, .030, .004, False), [(p, (0, 0, 0), 1.0) for p in G]), "sh_steelwork")
    S.add(many(H.DOME, [((p[0] + i * .115, p[1] + j * .065, p[2] + e * .015), (90 * e, 0, 0), .014) for p in G for i in (-1, 0, 1) for j in (-1, 1) for e in (1,)]), "sh_steelwork")
    # the runway beam of the chain hoist under the trusses
    x = -.55
    S.add(ibeam((x, 4.50, ZB + .2), (x, 4.50, 6.9), .24, .14), "sh_yellow")
    S.add(J([box(.10, .16, .10, .01).move((x, 4.60, z)) for z in TRUSS[:-1]]), "sh_steelwork")


def _hoist(S):
    """chain block on the runway beam: part `hoist` runs along z"""
    S.node("hoist", (-.55, 4.38, -1.55))
    A = lambda m, mt, **k: S.add(m, mt, node="hoist", **k)
    A(J([box(.02, .30, .26, .004, False).move((s * .095, -.02, 0)) for s in (-1, 1)]), "sh_steeld")
    A(J([W.xlathe([(.001, -.02), (.055, -.02), (.05, .02), (.001, .02)], 14).move((s * .065, .06, z)) for s in (-1, 1) for z in (-.08, .08)]), "sh_steel")
    A(cyl(.020, .24, None, 10).move((0, -.12, 0)).move(rot=(0, 0, 90)).move((0, -.14, 0)), "sh_steel")
    A(W.zlathe([(.001, -.09), (.12, -.09), (.155, -.06), (.155, .06), (.12, .09), (.001, .09)], 24).move((0, -.32, 0)), "sh_red")
    A(W.zlathe([(.10, .09), (.19, .095), (.19, .125), (.10, .13), (.001, .13)], 26).move((0, -.32, 0)), "sh_steeld")
    A(bolts([(math.cos(a) * .09, -.32 + math.sin(a) * .09, .135) for a in np.arange(6) * PI / 3], "z", .012), "sh_steel")
    A(W.chain([(0, -.46, 0), (0, -1.02, 0)], .062, .0085, 8, 4), "sh_steeld")
    loop = [(-.17, -.32, .11), (-.175, -1.0, .115), (-.17, -1.75, .12), (-.10, -1.86, .12), (.05, -1.80, .12), (.15, -1.0, .115), (.17, -.32, .11)]
    A(W.chain(W.crv(loop, 6), .040, .0045, 6, 3), "sh_steel", shadow=False)
    A(lathe([(.02, 0), (.055, .02), (.06, .07), (.03, .12)], 14).move((0, -1.14, 0)), "sh_red")
    a = np.linspace(-.5, 4.0, 16)
    A(tube(np.c_[np.sin(a) * .062 - .01, -1.235 - np.cos(a) * -.062 * -1, a * 0], np.linspace(.019, .010, 16), 9), "sh_steeld")


def _floor(S):
    """the concrete floor, plinth, cable covers, drain, stains, sawdust, chalk"""
    r = np.random.default_rng(7)
    S.add(ground(X1 - X0 + .2, ZF - ZB + .2, 16).move((0, 0, (ZB + ZF) / 2)), "sh_floor")
    S.add(extrude(W.rpoly([(-1.55, -.94), (1.75, -.94), (1.75, 1.22), (-1.55, 1.22)], .10, 4), .07).move(rot=(-90, 0, 0)).move((0, .035, 0)), "sh_apron")
    S.add(J([strut((a, .072, b), (c, .072, d), .006, .05, .002) for a, b, c, d in ((-1.5, .900, 1.7, .900), (-1.5, -1.17, 1.7, -1.17), (-1.5, -1.17, -1.5, .900), (1.7, -1.17, 1.7, .900))]), "sh_yellow")
    # covered cable ducts of chequer plate: from the stand to the board and to the wall
    duct = []
    for a, b in (((.55, -1.25), (.55, -2.75)), ((-1.6, -.30), (-7.6, -.30)), ((.9, .97), (.9, 9.6))):
        a, b = np.array(a), np.array(b)
        L = np.linalg.norm(b - a)
        n = max(1, int(L / 1.2))
        for k in range(n):
            c, sz = a + (b - a) * (k + .5) / n, L / n - .012
            duct.append(box(sz if abs(b[0] - a[0]) > .1 else .30, .012, .30 if abs(b[0] - a[0]) > .1 else sz, .004).move((c[0], .002, c[1])))
    S.add(J(duct), "ha_checker")
    S.add(J([box(.022, .012, .34, .003).move((3.2 + k * .045, .002, 4.6)) for k in range(12)] + [box(.56, .014, .03, .003).move((3.45, .002, 4.6 + s * .18)) for s in (-1, 1)]), "sh_iron")
    for k, (x, z, w, y) in enumerate(((-.96, .42, .85, .074), (.7, .2, .9, .074), (-2.1, 1.7, 1.5, .006), (2.85, 1.85, 1.1, .006), (4.9, 1.9, 1.0, .006), (-4.4, 2.6, 1.6, .006), (-5.1, -.6, 1.2, .006), (.6, 4.6, 1.8, .006), (3.4, -2.6, 1.3, .006),
                                       (-2.4, -3.2, 1.4, .006), (6.1, 4.4, 1.5, .006), (-1.0, 6.9, 1.7, .006))):
        S.add(lay(w, w * .8, 0).move((x, y + .0006 * k, z), (0, k * 67, 0)), "sh_stain%d" % (k % 2), shadow=False)
    # sawdust thrown on the oil, wood chips
    for x, z, rad, n in ((-1.95, 1.95, .55, 700), (2.85, 1.85, .42, 420), (-4.9, -.55, .40, 260), (.62, 4.62, .5, 420)):
        q, d = r.uniform(0, 2 * PI, n), rad * np.sqrt(r.uniform(0, 1, n)) * (1 + .3 * np.sin(r.uniform(0, 6, n)))
        at = np.c_[x + np.cos(q) * d, np.full(n, .010), z + np.sin(q) * d * .8]
        S.scatter(box(.020, .004, .009, 0), "sh_saw", at, rot=np.c_[r.uniform(-25, 25, n), r.uniform(0, 360, n), r.uniform(-25, 25, n)], scale=r.uniform(.6, 1.7, n), color=np.repeat(r.uniform(.75, 1.15, n)[:, None], 3, 1), shadow=False)
    # small lost things: nuts, washers, pebbles, coal crumbs
    n = 170
    at = np.c_[r.uniform(X0 + .5, X1 - .5, n), np.full(n, .006), r.uniform(ZB + .5, 8, n)]
    S.scatter(H.NUT, "sh_steeld", at[:60], rot=np.c_[np.zeros(60), r.uniform(0, 360, 60), np.zeros(60)], scale=r.uniform(.009, .016, 60), shadow=False)
    S.scatter(sphere(1, 6, 4, .6), "sh_steelwork", at[60:], scale=r.uniform(.006, .014, 110), color=np.repeat(r.uniform(.5, 1.2, 110)[:, None], 3, 1), shadow=False)


def _outside(S):
    """what is seen through the doors and windows: apron, winter grass, a hangar, huts, trees, a parked fighter, a windsock, a fence"""
    import planes as PL
    import woods as WD
    r = np.random.default_rng(17)
    S.add(ground(620, 620, 8).move((60, -.09, 0)), "sh_grass")
    S.add(bx(8.02, 15.5, -.12, -.02, -5.5, 8.0, .02) + bx(15.5, 90, -.12, -.03, -2.4, 3.2, .02), "sh_apron")                    # apron and taxi track
    n = 5200
    x, z = 8 + 34 * r.uniform(0, 1, n) ** 1.5, r.uniform(-24, 16, n)
    ok = ~(((x < 15.8) & (z > -5.7) & (z < 8.2)) | ((z > -2.6) & (z < 3.4)))
    at = np.c_[x, np.full(n, -.10), z][ok]
    k = len(at)
    V, I = [], []
    for j in range(7):                                            # one tuft: seven bent blades
        a, h, l = r.uniform(0, 6.28), r.uniform(.12, .24), r.uniform(.03, .09)
        c, d = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]) * .010
        b = c * r.uniform(0, .05)
        o = len(V)
        V += [b - d, b + d, b + c * l * .5 + [0, h * .6, 0] + d * .7, b + c * l * .5 + [0, h * .6, 0] - d * .7, b + c * l * 1.4 + [0, h, 0]]
        I += [[o, o + 1, o + 2], [o, o + 2, o + 3], [o + 3, o + 2, o + 4]]
    tuft = Mesh(V, I)
    tuft.uv = np.c_[tuft.v[:, 0], tuft.v[:, 1] / .24]
    S.scatter(tuft, "sh_blade", at, rot=np.c_[np.zeros(k), r.uniform(0, 360, k), np.zeros(k)], scale=r.uniform(.8, 1.9, k), color=np.c_[r.uniform(.75, 1.25, k), r.uniform(.8, 1.12, k), r.uniform(.6, 1.0, k)], shadow=False)
    # the hangar: brick piers, green sliding doors, a round roof
    g = At(S, (74, -.09, -27), -62)
    a = np.linspace(0, PI, 25)
    arch = np.c_[np.cos(a) * 17, 6.2 + np.sin(a) * 5.4]
    ends = np.vstack([[(-17, 0), (17, 0)], arch])
    g.add(F.holed(ends, [F.rect(-13, 13, .02, 6.4)], .5).move((0, 0, -.25)), "sh_wall")
    V = np.stack([np.c_[arch * [1.03, 1.0] + [0, .25], np.full(25, z)] for z in (.7, -40)])
    m = sheet(V)
    g.add(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_corr")
    g.add(box(.5, 6.4, 40, .05).move((-17, 0, -20)) + box(.5, 6.4, 40, .05).move((17, 0, -20)), "sh_brick")
    g.add(J([box(1.1, 7.2, .9, .05).move((s * 14.6, 0, .1)) for s in (-1, 1)] + [box(28.2, .9, .8, .05).move((0, 6.4, .1))]), "sh_brick")
    g.add(J([box(6.3, 6.3, .25, .03).move((x_, 0, -.5 - .3 * (j % 2))) for j, x_ in enumerate((-9.9, -6.4, 9.9))]), "sh_door")
    g.add(box(26, 6.2, .3, .02).move((0, .02, -22)), "sh_dark")
    g.add(J([strut((-13, 6.2, -2.0 - j * 4), (13, 6.2, -2.0 - j * 4), .2, .2) for j in range(4)]), "sh_steelwork")
    # huts and a control hut with a balcony
    for x_, z_, w, d, h, yaw, wall in ((58, 17, 12, 5, 2.6, -70, "sh_corr"), (66, 29, 14, 5.4, 2.8, -76, "sh_wall")):
        g = At(S, (x_, -.09, z_), yaw)
        b = np.linspace(0, PI, 13)
        half = np.c_[np.cos(b) * d / 2, np.sin(b) * h * 1.25]
        if wall == "sh_corr":
            m = sheet(np.stack([np.c_[np.full(13, q), half[:, 1], half[:, 0]] for q in (-w / 2, w / 2)]))
            g.add(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_corr")
            for s in (-1, 1):
                g.add(extrude(half, .1).move(rot=(0, 90, 0)).move((s * w / 2, 0, 0)), "sh_wall")
        else:
            g.add(box(w, h, d, .04), "sh_wall")
            g.add(F.slope(-w / 2 - .3, w / 2 + .3, (h - .1, d / 2 + .4), (h + 1.6, 0)) + F.slope(-w / 2 - .3, w / 2 + .3, (h - .1, -d / 2 - .4), (h + 1.6, 0)), "sh_corr")
        g.add(J([box(1.1, 1.0, .06, .01).move((q, 1.0, d / 2 + .02)) for q in np.linspace(-w / 2 + 1.4, w / 2 - 1.4, 5)]) if wall != "sh_corr" else J([box(.06, 1.0, .9, .01).move((s * (w / 2 + .06), .9, q)) for s in (-1, 1) for q in (-1.2, 1.2)]), "fg_pane")
    # windsock
    S.add(tube([(33, -.1, 6.4), (33, 6.2, 6.4)], .06, 8), "sh_white")
    for j in range(5):
        r0, r1 = .42 - .055 * j, .42 - .055 * (j + 1)
        p0, p1 = np.array([33.1 + .62 * j, 5.95 - .05 * j * j, 6.4 - .2 * j]), np.array([33.1 + .62 * (j + 1), 5.95 - .05 * (j + 1) ** 2, 6.4 - .2 * (j + 1)])
        S.add(H.twin(tube([p0, p1], [r0, r1], 14, False)), "sh_red" if j % 2 == 0 else "sh_white")
    # a parked fighter, a fuel bowser made of simple parts, drums, a fence
    PL.fighter(S, (31, -.09, -8.2), -152, node=None, scheme="olive", code="", nose="#3a3d40", tips="#e2b13c")
    R = H.Rig()
    for x_, z_, m_ in ((14.2, -4.6, "sh_red"), (14.85, -4.4, "sh_blue"), (14.4, -3.95, "sh_green"), (17.4, 5.4, "sh_green")):
        H._drum(R, (x_, -.04, z_), m_)
    H._crate(R, (17.8, -.09, 6.5), 1.1, .8, .8, 24, "sh_crate")
    _battens(R)
    W.put(S, R, (0, 0, 0), 0, None)
    for x_ in np.arange(20, 58, 3.4):
        S.add(box(.12, 1.25, .12, .015).move((x_, -.1, -21 + .04 * x_)), "sh_white")
    for y_ in (.55, 1.0):
        S.add(strut((18.6, y_ - .1, -20.3), (56.6, y_ - .1, -18.7), .10, .035), "sh_white")
    # trees: bare winter oaks in rows (three shapes, many times), a few full ones and pines nearer
    for j in range(3):
        rows = [(118 + 6 * math.sin(k * 1.7), -.1, -118 + k * 8.2) for k in range(j, 27, 3)] + [(58 + 7 * k, -.1, 44 + 4 * math.sin(k * 1.3)) for k in range(j, 9, 3)]
        n = len(rows)
        S.scatter(_bare_tree(40 + j), "sh_bark", np.array(rows), rot=np.c_[np.zeros(n), r.uniform(0, 360, n), np.zeros(n)], scale=r.uniform(10.5, 15.5, n), color=np.repeat(r.uniform(.85, 1.2, n)[:, None], 3, 1), shadow=False)
    for path in ([(114, -130), (117, -60), (113, 0), (116, 60), (110, 110)], [(-90, -74), (-10, -78), (50, -72), (95, -78)], [(54, 42), (90, 45), (118, 41)]):      # dark hedges under them
        q = W.crv(np.array([(x_, .55, z_) for x_, z_ in path], float), 22)
        q = q + np.c_[r.normal(0, .35, len(q)), r.normal(0, .12, len(q)), r.normal(0, .35, len(q))]
        S.add(tube(q, 1.25 + r.uniform(-.25, .35, len(q)), 7), "sh_hedge", shadow=False)
    for j, (x_, z_, h) in enumerate(((52, 9.5, 10.5), (47, -26, 11))):
        WD.broadleaf(S, (x_, -.1, z_), h, seed=3 + j, season="winter", detail=0)
    for j, (x_, z_, h) in enumerate(((56, 13.5, 13), (60, 8.2, 11), (43, -29, 14), (39, -32, 12), (98, -6, 15), (102, 3, 13))):
        WD.pine(S, (x_, -.1, z_), h, seed=5 + j, detail=0)
    _works(S)
    for x_, z_ in ((-7.5, -12.5), (-2, -13.4), (3.4, -12.6)):    # a brick store behind the shed, below the windows' view
        S.add(box(.1, .1, .1, .01).move((x_, -.2, z_)), "sh_brick")


def _works(S):
    """behind the back windows: the test houses of the works in the low sun: saw-tooth roofs, brick halls, chimneys, a water tower, an engine run-up tower, two barrage balloons, poplars far off"""
    r = np.random.default_rng(8)
    HALF = lambda w, h, d: box(w, h, d, .03)
    g = At(S, (0, -.09, -25), 0)
    # a long brick hall with a saw-tooth roof
    g.add(HALF(26, 4.6, 9).move((-9, 0, 0)), "sh_brick")
    for k in range(6):
        x = -9 - 13 + 4.33 * k
        g.add(extrude([(0, 0), (4.33, 0), (.35, 2.3), (0, 2.3)], 9.3).move((x, 4.6, 0)), "sh_corr")
        g.add(box(.05, 1.75, 8.6, 0).move((x - .03, 4.85, 0)), "fg_pane", shadow=False)
    g.add(J([box(26.5, .28, 9.4, .03).move((-9, 4.45, 0))] + [box(.55, 4.7, .28, .02).move((-9 - 12.8 + 3.2 * k, 0, 4.55)) for k in range(9)]), "sh_wall")
    g.add(J([box(1.7, 2.1, .10, .02).move((-9 - 11.2 + 3.2 * k, 1.5, 4.52)) for k in range(8)]), "fg_pane", shadow=False)
    g.add(J([box(1.9, .12, .22, .02).move((-9 - 11.2 + 3.2 * k, y, 4.58)) for k in range(8) for y in (1.38, 3.6)] + [box(.05, 2.1, .14, 0, False).move((-9 - 11.2 + 3.2 * k + q, 1.5, 4.56)) for k in range(8) for q in (-.42, 0, .42)]), "sh_white")
    # a gabled test house with a tall louvred stack for the noise
    h = At(S, (11.5, -.09, -23.5), -8)
    h.add(HALF(9, 4.2, 8), "sh_brick")
    h.add(F.slope(-4.8, 4.8, (4.1, 4.5), (6.6, 0)) + F.slope(-4.8, 4.8, (4.1, -4.5), (6.6, 0)), "sh_tiles" if "sh_tiles" in S.mats else "sh_corr")
    h.add(extrude([(-4, 4.2), (4, 4.2), (0, 6.5)], .24).move(rot=(0, 90, 0)).move((-4.38, 0, 0)) + extrude([(-4, 4.2), (4, 4.2), (0, 6.5)], .24).move(rot=(0, 90, 0)).move((4.38, 0, 0)), "sh_brick")
    h.add(J([box(1.3, 1.6, .1, .02).move((q, 1.6, 4.02)) for q in (-2.8, 0, 2.8)]), "fg_pane", shadow=False)
    h.add(J([box(1.5, .12, .2, .02).move((q, y, 4.06)) for q in (-2.8, 0, 2.8) for y in (1.5, 3.2)]), "sh_white")
    h.add(HALF(2.6, 9.4, 2.6).move((2.2, 0, -5.2)), "sh_wall")
    h.add(J([box(2.75, .16, 2.75, .02).move((2.2, 5.6 + .62 * k, -5.2)) for k in range(7)]), "sh_steelwork")
    # chimneys with bands, a water tower on steel legs
    for x, z, H_, q in ((-17.5, -36, 21, 1.15), (3.4, -39, 25, 1.3)):
        S.add(lathe([(q, 0), (q * .97, .2), (q * .62, H_ - 1.2), (q * .78, H_ - .9), (q * .78, H_ - .3), (q * .66, H_), (q * .5, H_), (q * .5, H_ - 1)], 20).move((x, -.1, z)), "sh_brick")
        S.add(J([lathe([(q * (.985 - .36 * t), H_ * t - .12), (q * (1.02 - .36 * t), H_ * t), (q * (.985 - .36 * t), H_ * t + .12)], 20).move((x, -.1, z)) for t in (.35, .6, .82)]), "sh_steelwork")
    w = At(S, (-6.0, -.09, -37), 20)
    w.add(J([strut((sx * 1.9, 0, sz * 1.9), (sx * 1.35, 10.4, sz * 1.35), .22, .22, .02) for sx in (-1, 1) for sz in (-1, 1)] + [strut((a[0] * q0, y0, a[1] * q0), (b[0] * q1, y1, b[1] * q1), .09, .09) for y0, y1, q0, q1 in ((.6, 5, 1.85, 1.62), (5, 10, 1.62, 1.38)) for a, b in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1)))]
            + [box(3.6, .18, 3.6, .02).move((0, 10.3, 0))]), "sh_steelwork")
    w.add(lathe([(0, 10.2), (1.0, 10.35), (2.15, 11.0), (2.2, 11.1), (2.2, 13.4)], 26), "sh_red")
    w.add(lathe([(2.34, 13.35), (2.36, 13.5), (.3, 14.6), (.12, 14.7), (.10, 15.1), (0, 15.15)], 26), "sh_steeld")
    w.add(J([lathe([(2.2, y - .05), (2.26, y), (2.2, y + .05)], 26) for y in (11.5, 12.3, 13.1)]), "sh_steelwork")
    # barrage balloons on their cables, a line of poplars behind everything
    for x, y, z, yaw, s in ((-24, 30, -88, 25, 1.0), (19, 38, -104, 12, 1.0)):
        b = At(S, (x, y, z), yaw)
        P = np.array([(-6.2, .02), (-5.6, 1.2), (-4.2, 2.1), (-1.8, 2.75), (.8, 2.8), (3.4, 2.3), (5.6, 1.3), (6.8, .45), (7.1, .02)]) * s
        b.add(lathe([(q, x_) for x_, q in P], 24).move(rot=(0, 0, -90)), "sh_tin")
        for a in (90, 215, 325):                                  # three fat fins at its tail
            q = lathe([(.02, -2.0), (.55, -1.6), (.8, -.4), (.72, .8), (.3, 1.7), (.02, 1.9)], 12).move(rot=(0, 0, -90)).move((-5.4, 0, 0), scale=(1, 1, 1))
            b.add(q.move((0, 1.9 * math.sin(math.radians(a)), 1.9 * math.cos(math.radians(a)))), "sh_tin")
        S.add(tube([(x, y - 2.6, z), (x + 1.5, y / 2, z + 2), (x + 2, -.1, z + 3)], .035, 4), "sh_steelwork", shadow=False)
    lob = lathe([(.02, 0), (.10, .02), (.17, .22), (.19, .45), (.14, .78), (.05, .96), (0, 1.0)], 10)
    k = 34
    at = np.c_[np.linspace(-95, 95, k) + r.uniform(-2, 2, k), np.full(k, -.3), -70 - 5 * np.sin(np.arange(k) * 1.3)]
    S.scatter(lob, "sh_hedge", at, rot=np.c_[np.zeros(k), r.uniform(0, 360, k), np.zeros(k)], scale=r.uniform(8, 14, k), color=np.repeat(r.uniform(.8, 1.25, k)[:, None], 3, 1), shadow=False)


def _bare_tree(seed, spread=1.0):
    """a leafless tree about 1 high: trunk, limbs, branches and fine twigs as tapering sticks"""
    r = np.random.default_rng(seed)
    V, N, I = [], [], []

    def stick(a, b, ra, rb, k):
        d = (b - a) / np.linalg.norm(b - a)
        u = np.cross(d, [0.3, .2, 1.0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        q = np.arange(k) * 2 * PI / k
        c = np.outer(np.cos(q), u) + np.outer(np.sin(q), w)
        o = len(V)
        V.extend(np.vstack([a + c * ra, b + c * rb]))
        N.extend(np.vstack([c, c]))
        I.extend([t for j in range(k) for t in ((o + j, o + (j + 1) % k, o + k + j), (o + (j + 1) % k, o + k + (j + 1) % k, o + k + j))])

    def grow(p, d, L, ra, lev):
        stick(p, p + d * L, ra, ra * .62, (7, 5, 4, 3, 3)[lev])
        if lev == 4:
            return
        a0 = r.uniform(0, 6.28)
        for j in range((5, 4, 4, 3)[lev]):
            t = 1.0 if j == 0 else r.uniform(.45, .98)
            a = a0 + j * 2.4
            s = np.cross(d, [math.cos(a), .15, math.sin(a)])
            s /= np.linalg.norm(s) + 1e-9
            q = d + s * r.uniform(.45, .95) * (.35 if j == 0 else 1) * spread + [0, .16, 0]
            grow(p + d * L * t, q / np.linalg.norm(q), L * r.uniform(.56, .74), ra * (.62 if j == 0 else .44), lev + 1)
    grow(np.array([0, -.02, 0.0]), np.array([0, 1.0, 0]), .32, .024, 0)
    V = np.array(V)
    return Mesh(V, np.array(I), np.array(N), V[:, :2])


# ---------------------------------------------------------------- the tilting stand
def _sector():
    """the toothed quadrant as an outline round the pivot, with real holes in it"""
    st = 360 / QUAD_N
    a0, n = PIN_A - 2.5 * st, 21
    out, h = [], .017
    for k in range(n):                                            # gaps at PIN_A + k * st, teeth half way between
        c = a0 + (k + .5) * st + 0.0
        for d, r in ((-.32, -h), (-.13, h), (.13, h), (.32, -h)):
            t = math.radians(c + d * st)
            out.append((math.cos(t) * (QUAD_R + r), math.sin(t) * (QUAD_R + r)))
    a1 = a0 + n * st
    lo, hi = math.radians(a0 - 1.2), math.radians(a1 + 1.2)
    out = [(math.cos(lo) * (QUAD_R - .02), math.sin(lo) * (QUAD_R - .02))] + out + [(math.cos(hi) * (QUAD_R - .02), math.sin(hi) * (QUAD_R - .02))]
    hub = [(math.cos(t) * .125, math.sin(t) * .125) for t in np.linspace(hi + .35, lo - .35 + 2 * PI, 16)]
    holes = []
    m = (a0 + a1) / 2
    for a, b in ((a0 + 6, m - 15), (m - 10, m + 10), (m + 15, a1 - 6)):
        p = [(math.cos(math.radians(t)) * .66, math.sin(math.radians(t)) * .66) for t in np.linspace(a, b, 8)] + [(math.cos(math.radians(t)) * .24, math.sin(math.radians(t)) * .24) for t in np.linspace(b, a, 5)]
        holes.append(W.rpoly(np.array(p)[[0, 3, 4, 7, 8, 10, 12]], .03, 4))
    return np.array(out + hub), holes


def _pinion():
    """outline of the small gear"""
    r, h, st = QUAD_R / GEAR, .017, 360 / PIN_N
    out = []
    for k in range(PIN_N):
        c = PIN_A - 180 + k * st
        for d, q in ((-.29, -h), (-.10, h), (.10, h), (.29, -h)):
            t = math.radians(c + d * st)
            out.append((math.cos(t) * (r + q), math.sin(t) * (r + q)))
    return np.array(out)


def _stand(S):
    """two riveted A-frames with bearings, the tilting cradle `rig` with the engine, quadrant and small gear, drive shaft and the hand wheel `crank`"""
    px, py, pz = PIVOT
    top = .07                                                     # the plinth's height
    # A-frames
    for s in (1, -1):
        z = s * FRAME_Z
        A = [strut((px + d * .085, py - .11, z), (px + d * .66, top + .05, z), .11, .10, .012) for d in (-1, 1)]
        A += [strut((px - .66 - .12, top + .05, z), (px + .66 + .12, top + .05, z), .10, .16, .012), strut((px - .40, .72, z), (px + .40, .72, z), .085, .07, .01)]
        S.add(J(A), "sh_green")
        gus = [(-.20, py - .36), (.20, py - .36), (.155, py - .02), (.115, py + .10), (-.115, py + .10), (-.155, py - .02)]
        for e in (-1, 1):
            S.add(F.holed(gus, [[(math.cos(t) * .070, py + math.sin(t) * .070) for t in np.linspace(0, 2 * PI, 20, endpoint=False)]], .014).move((0, 0, z + e * .062)), "sh_green")
            S.add(many(H.DOME, [((x, y, z + e * .070), (90 * e, 0, 0), .014) for x, y in ((-.165, py - .32), (-.055, py - .32), (.055, py - .32), (.165, py - .32), (-.155, py - .20), (.155, py - .20), (-.135, py - .08), (.135, py - .08))]), "sh_green")
            foot = [(px + d * (.60 + q), top + .05 + w, z + e * .083) for d in (-1, 1) for q in (-.10, .02, .14) for w in (-.02, .02)]
            S.add(many(H.DOME, [(p, (90 * e, 0, 0), .012) for p in foot]), "sh_green")
        S.add(J([box(.24, .022, .18, .005).move((px + d * .66, top, z)) for d in (-1, 1)]), "sh_steeld")
        S.add(bolts([(px + d * .66 + i * .085, top + .035, z + k * .069) for d in (-1, 1) for i in (-1, 1) for k in (-1, 1)], "y", .015), "sh_steel")
        # the bearing: a split housing round the trunnion, four bolts, a grease cup
        S.add(W.zlathe([(.062, -.085), (.105, -.085), (.112, -.075), (.112, .075), (.105, .085), (.062, .085)], 32).move((px, py, z)), "sh_iron")
        S.add(J([box(.29, .045, .13, .01, False).move((px, py + d * .025, z)) for d in (-1, 1)]), "sh_iron")
        S.add(bolts([(px + d * .125, py + .055, z + e * .04) for d in (-1, 1) for e in (-1, 1)], "y", .015), "sh_steel")
        S.add(lathe([(.014, 0), (.014, .03), (.026, .032), (.026, .062), (.020, .070), (.001, .070)], 14).move((px, py + .110, z)), "sh_brass")
    S.add(J([strut((px + d * .66, top + .05, -FRAME_Z), (px + d * .66, top + .05, FRAME_Z), .10, .10, .012) for d in (-1, 1)]), "sh_green")
    # drip tray under the engine, with a little oil
    S.add(J([bx(-.52, .56, top + .012, top + .024, -.42, .42, .003)] + [bx(-.53, .57, top + .012, top + .075, s * .42 - .006, s * .42 + .006, .003) for s in (-1, 1)] + [bx(x - .006, x + .006, top + .012, top + .075, -.42, .42, .003) for x in (-.525, .565)]), "sh_steeld")
    q = np.linspace(0, 2 * PI, 48, endpoint=False)
    f = .15 * (1 + .22 * np.sin(2 * q + 1) + .12 * np.sin(3 * q) + .06 * np.sin(5 * q + 2))
    S.add(J([extrude(np.c_[np.cos(q) * f * 1.35, np.sin(q) * f], .003).move(rot=(-90, 0, 0)).move((-.12, top + .0258, .05))] + [cyl(k, .0025, None, 14).move((x_, top + .0245, z_)) for x_, z_, k in ((.16, .20, .022), (.20, .13, .012), (-.38, -.12, .017), (.30, -.18, .026), (.06, -.22, .010))]), "sh_oil")
    # the brass scale of the tilt on the front bearing, and its marks
    a = np.radians(np.linspace(-62, 10, 25))
    sc = np.vstack([np.c_[np.cos(a) * .245, np.sin(a) * .245], np.c_[np.cos(a[::-1]) * .190, np.sin(a[::-1]) * .190]])
    zf = FRAME_Z + .098
    S.add(extrude(sc, .008).move((px, py, zf)), "sh_brass")
    S.add(J([box(.016 if k % 2 else .032, .0045, .003, 0, False).move((.232 if k % 2 else .222, 0, 0)).move(rot=(0, 0, -5.0 * k)).move((px, py, zf + .005)) for k in range(12)]), "sh_dark")
    S.add(J([strut((px + math.cos(q) * .105, py + math.sin(q) * .105, zf - .012), (px + math.cos(q) * .20, py + math.sin(q) * .20, zf - .006), .010, .022, .002) for q in np.radians((-52, -26, 2))]), "sh_steeld")
    # ------------------------------------------------ everything that tilts
    S.node("rig", PIVOT, (0, 0, 0))
    A = lambda m, mt, **k: S.add(m, mt, node="rig", **k)
    pts = ML.engine(S, (0, 0, 0), (0, 0, 0), "engine", parent="rig")
    for s in (1, -1):
        z = s * .50
        A(bx(-.60, .84, -.150 - .115, -.150, z - .038, z + .038, .006), "sh_blue")
        A(bx(-.60, .84, -.158, -.146, z - .058, z + .058, .003) + bx(-.60, .84, -.268, -.256, z - .058, z + .058, .003), "sh_blue")
        A(many(H.DOME, [((x, y, z + s * .040), (90 * s, 0, 0), .0105) for x in np.linspace(-.55, .79, 15) for y in (-.182, -.234)]), "sh_blue")
        # a stout triangle from the rail up to the trunnion
        plate = [(-.26, -.265), (.26, -.265), (.26, -.165), (.085, .070), (.045, .100), (-.045, .100), (-.085, .070), (-.26, -.165)]
        A(F.holed(plate, [[(math.cos(t) * .050 + d, math.sin(t) * .050 - .150) for t in np.linspace(0, 2 * PI, 16, endpoint=False)] for d in (-.115, .115)], .030).move((0, 0, s * .565)), "sh_blue")
        A(many(H.DOME, [((x, -.238, s * .581), (90 * s, 0, 0), .013) for x in np.linspace(-.22, .22, 6)] + [((x, .062, s * .581), (90 * s, 0, 0), .012) for x in (-.05, .05)]), "sh_blue")
        A(cyl(.058, .42, None, 28).move((0, -.21, 0)).move(rot=(90, 0, 0)).move((0, 0, s * .765)), "sh_steel")
        A(W.zlathe([(.094, -.012), (.094, .010), (.060, .016)] if s > 0 else [(.060, -.016), (.094, -.010), (.094, .012)], 28).move((0, 0, s * .60)), "sh_steeld")
        A(bolts([(math.cos(q) * .078, math.sin(q) * .078, s * .614) for q in np.arange(6) * PI / 3 + .5], "z" if s > 0 else "-z", .010), "sh_steel")
    for x in (.10, .70):                                          # two yokes that pass under the sump
        p = [(x, -.265, .50), (x, -.44, .47), (x, -.515, .36), (x, -.515, -.36), (x, -.44, -.47), (x, -.265, -.50)]
        q = W.crv(p, 5)
        A(tube(q, .032, 12), "sh_blue")
        A(J([W.zlathe([(.032, -.012), (.046, -.012), (.046, .012), (.032, .012)], 18).move((x, -.515, z)) for z in (-.22, .22)]), "sh_steeld")
        A(J([strut((x, -.485, z), (x, -.40 if x < .3 else -.28, z), .05, .05, .006) for z in (-.09, .09)]), "sh_blue")
    # pointer on the front trunnion
    A(W.zlathe([(.001, .986), (.034, .985), (.040, .975), (.040, .955)][::-1], 20), "sh_red")
    A(extrude([(.02, -.012), (.205, -.004), (.215, 0), (.205, .004), (.02, .012)], .006).move((0, 0, .972)), "sh_red")
    # quadrant
    out, holes = _sector()
    A(F.holed(out, holes, .036).move((0, 0, QUAD_Z)), "sh_steeld")
    A(W.zlathe([(.060, -.030), (.115, -.030), (.115, .030), (.060, .030)], 28).move((0, 0, QUAD_Z)), "sh_steel")
    st = 360 / QUAD_N
    m = PIN_A - 2.5 * st + 10.5 * st
    A(J([strut((math.cos(math.radians(m + d)) * .70, math.sin(math.radians(m + d)) * .70, QUAD_Z + .03), (d * -.0 + (.16 if d > 0 else -.16), -.25, -.548), .030, .030, .004) for d in (-26, 26)]), "sh_blue")
    # the fuel line on the rig: clear hose with fuel in it, from the trunnion under the engine to the copper pipe
    f = np.array(pts["fuel_in"])
    hose = W.crv([f + [.035, 0, 0], f + [.10, -.02, -.03], (-.06, -.535, .18), (-.045, -.545, -.02), (-.045, -.540, -.26), (-.035, -.46, -.47), (-.010, -.32, -.572), (0, -.18, -.592), (0, -.085, -.592)], 7)
    A(tube(hose, .0175, 10, False), "sh_hose", shadow=False)
    A(tube(hose, .0105, 8, False), "sh_fuel")
    A(ML.along(ML.hexunion(.026, .05), (0, -.052, -.592), (0, -1, 0)), "sh_brass")
    # a steel seat over the blower for things that are tried on the engine (part `gadget_seat`): four posts, a frame, four pads
    S.node("gadget_seat", (GADGET_ON[0], 0, 0), (0, 0, 0), parent="rig")
    B = lambda m, mt: S.add(m, mt, node="gadget_seat")
    y = GADGET_ON[1] - .125
    foot = {-1: -.180, 1: .335}                                   # the rear posts stand on the lid of the carburettor, the front ones on the blower's case
    B(J([rod((sx * .16, foot[sx], sz * .15), (sx * .16, y - .03, sz * .15), .0125, 10) for sx in (-1, 1) for sz in (-1, 1)]), "sh_steel")
    B(J([W.zlathe([(.001, 0), (.026, 0), (.026, .012), (.014, .016)], 14).move(rot=(-90, 0, 0)).move((-.16, foot[-1], sz * .15)) for sz in (-1, 1)]), "sh_steeld")
    B(J([bx(-.20, .20, y - .032, y - .008, sz * .15 - .02, sz * .15 + .02, .004) for sz in (-1, 1)] + [bx(sx * .16 - .02, sx * .16 + .02, y - .030, y - .010, -.17, .17, .004) for sx in (-1, 1)] + [rod((-.16, foot[-1] + .06, sz * .15), (.16, y - .05, sz * .15), .007, 7) for sz in (-1, 1)]), "sh_blue")
    B(J([cyl(.042, .012, None, 18).move((sx * .16, y - .012, sz * .15)) for sx in (-1, 1) for sz in (-1, 1)]), "sh_brass")
    # propeller club and its guard
    _club(S)
    g = []
    gx, sy = 1.33, ML.SHAFT_Y
    ring = lambda r, x, t: W.torus(r, t, 44, 7).move(rot=(0, 90, 0)).move((x, sy, 0))
    g += [ring(.745, gx - .30, .014), ring(.745, gx, .014), ring(.52, gx + .035, .0055), ring(.30, gx + .055, .0055), ring(.10, gx + .062, .009)]
    for t in np.arange(16) * PI / 8 + PI / 16:
        c, s = math.cos(t), math.sin(t)
        g.append(tube([(gx - .30, sy + s * .745, c * .745), (gx, sy + s * .745, c * .745)], .0055, 6))
        g.append(tube([(gx, sy + s * .745, c * .745), (gx + .035, sy + s * .52, c * .52), (gx + .062, sy + s * .10, c * .10)], .0050, 6))
    A(J(g), "sh_yellow")
    for s in (1, -1):
        A(rod((.80, -.20, s * .50), (gx - .30, sy - .745 * math.sin(.62), s * .745 * math.cos(.62)), .016, 10) + rod((.80, -.20, s * .50), (gx - .30, sy + .745 * math.sin(.10), s * .745 * math.cos(.10)), .013, 10), "sh_steeld")
    # ------------------------------------------------ the drive: small gear, gear box on the back frame's leg, long shaft, pedestal, hand wheel
    d = QUAD_R + QUAD_R / GEAR
    gx, gy = px + math.cos(math.radians(PIN_A)) * d, py + math.sin(math.radians(PIN_A)) * d
    S.node("pinion", (gx, gy, QUAD_Z))
    S.add(F.holed(_pinion(), [], .052), "sh_brass", node="pinion")
    S.add(W.zlathe([(.045, -.04), (.045, .040), (.030, .046), (.001, .046)], 18), "sh_steel", node="pinion")
    S.add(box(.012, .05, .006, .001, False).move((0, .03, .046)), "sh_red", node="pinion")
    S.add(cyl(.026, .22, None, 14).move(rot=(-90, 0, 0)), "sh_steel", (gx, gy, QUAD_Z - .02))
    zb = -.90
    S.add(H.pebble(.25, .24, .20, 6, 24, 12).move((gx, gy, zb)), "sh_iron")
    S.add(J([W.zlathe([(.001, .0), (.085, .0), (.085, .018), (.060, .024), (.060, .06), (.001, .06)], 22).move((gx, gy, zb + .085)), bx(gx - .02, gx + .24, gy - .06, gy + .06, -.90, -.83, .008)]), "sh_iron")
    S.add(bolts([(gx + math.cos(t) * .072, gy + math.sin(t) * .072, zb + .106) for t in np.arange(6) * PI / 3], "z", .010) + bolts([(gx + .16 + i * .04, gy + j * .035, -.825) for i in (-1, 1) for j in (-1, 1)], "z", .011), "sh_steel")
    bxx = CRANK[0] - .30 * math.sin(math.radians(CRANK_YAW))
    S.node("crank_shaft", ((bxx + gx) / 2, gy, zb))
    L = gx - bxx - .20
    S.add(W.xlathe([(.024, -L / 2), (.024, L / 2)], 14), "sh_steel", node="crank_shaft")
    for x in (-L / 2 + .16, 0, L / 2 - .16):                      # couplings with bolts: they show the turning
        S.add(W.xlathe([(.024, -.034), (.060, -.032), (.060, -.004), (.054, -.002), (.054, .002), (.060, .004), (.060, .032), (.024, .034)], 20).move((x, 0, 0)), "sh_red" if x == 0 else "sh_iron", node="crank_shaft")
        S.add(bolts([(x + .036, math.cos(t) * .043, math.sin(t) * .043) for t in np.arange(4) * PI / 2], "x", .010), "sh_steel", node="crank_shaft")
    S.add(box(L * .8, .006, .010, .001, False).move((0, .0245, 0)), "sh_brass", node="crank_shaft")
    # pedestal: a cast column with ribs, a bevel gear box, the wheel's short axle
    ped = At(S, (bxx, 0, zb))
    ped.add(lathe([(.20, 0), (.20, .03), (.165, .05), (.10, .12), (.072, .30), (.066, .75), (.085, .88), (.11, .93), (.11, .95)], 26), "sh_green")
    ped.add(J([box(.012, .20, .08, .004).move((0, .04, .12)).move(rot=(0, a, 0)) for a in np.arange(6) * 60]), "sh_green")
    ped.add(bolts([(math.cos(a) * .17, .040, math.sin(a) * .17) for a in np.arange(6) * PI / 3 + .5], "y", .014), "sh_steel")
    ped.add(H.pebble(.25, .24, .25, 5, 26, 14).move((0, gy, 0)), "sh_iron")
    ped.add(W.xlathe([(.030, .10), (.062, .11), (.062, .135), (.030, .14)], 18).move((0, gy, 0)), "sh_iron")
    ax = np.array([math.sin(math.radians(CRANK_YAW)), 0, math.cos(math.radians(CRANK_YAW))])
    o = np.array([bxx, gy, zb])
    S.add(rod(o + ax * .08, o + ax * .33, .024, 14), "sh_steel")
    S.add(W.zlathe([(.026, .105), (.062, .11), (.062, .135), (.026, .15)], 18).move((0, 0, 0), (0, CRANK_YAW, 0)).move(o), "sh_iron")
    S.add(lathe([(.012, 0), (.012, .02), (.022, .022), (.022, .05), (.001, .056)], 12).move((bxx, gy + .115, zb)), "sh_brass")
    c = o + ax * .30
    S.node("crank", c, (0, CRANK_YAW, 0))
    S.add(handwheel(CRANK_R, .019, 5, -.030), "sh_red", node="crank")
    S.add(W.torus(CRANK_R, .0205, 34, 8, 20, 70), "sh_cream", node="crank")                                          # a worn, light piece of the rim: shows the turning
    S.add(W.zlathe([(.001, .0), (.030, .0), (.030, .020), (.018, .024), (.018, .040), (.001, .042)], 14), "sh_brass", node="crank")
    S.add(rod((0, CRANK_R - .03, 0), (0, CRANK_R - .03, .055), .012, 10), "sh_steel", node="crank")
    S.add(W.zlathe([(.012, .035), (.020, .040), (.026, .075), (.024, .125), (.027, .150), (.018, .165), (.001, .168)], 16).move((0, CRANK_R - .03, 0)), "sh_wood", node="crank")
    return pts, tuple(float(v) for v in c)


def _club(S):
    """the test propeller: four short broad blades of laminated wood with brass tips, on a bolted hub; part `club` spins on x"""
    S.node("club", (1.155, ML.SHAFT_Y, 0), (0, 0, 0), parent="rig")
    A = lambda m, mt: S.add(m, mt, node="club")
    R = .64
    st = [(.05, .050, .046, 62), (.10, .060, .040, 60), (.17, .085, .034, 54), (.27, .105, .028, 45), (.38, .112, .023, 37), (.48, .108, .019, 31), (.56, .098, .016, 27), (.61, .078, .013, 25), (.636, .045, .009, 24), (.64, .015, .004, 24)]
    a = np.linspace(0, 2 * PI, 18, endpoint=False)

    def rings(rows, g=0.0):
        out = []
        for r, c, t, tw in rows:
            u, v = np.cos(a) * (c + g), np.sin(a) * (t + g) * (1 - .18 * np.cos(a))
            q = math.radians(tw)
            out.append(np.c_[u * math.sin(q) + v * math.cos(q), np.full(18, r), u * math.cos(q) - v * math.sin(q)])
        return out
    blade = loft(rings(st)).outward((0, .3, 0))
    blade.uv = np.c_[blade.v[:, 1], blade.v[:, 0] + blade.v[:, 2] * .35]
    f = lambda r: [float(np.interp(r, [q[0] for q in st], [q[k] for q in st])) for k in (1, 2, 3)]
    tip = loft(rings([(r, *f(r)) for r in (.50, .515, .56, .60, .625, .638)] + [(.644, .014, .004, 24)], .0022)).outward((0, .58, 0))
    riv = []
    for k in range(4):
        A(blade.move(rot=(90 * k, 0, 0)), "sh_lam")
        A(tip.move(rot=(90 * k, 0, 0)), "sh_brass")
        for r in (.52, .55, .58):
            c, t, tw = f(r)
            q = math.radians(tw)
            for e in (-.6, 0, .6):
                u, v = e * c, t * .9
                riv.append(np.array([u * math.sin(q) + v * math.cos(q), r, u * math.cos(q) - v * math.sin(q)]) @ trs((0, 0, 0), (90 * k, 0, 0))[:3, :3].T)
    A(many(sphere(.0055, 7, 5), [(p, (0, 0, 0), 1.0) for p in riv]), "sh_steel")
    A(W.xlathe([(.001, -.062), (.105, -.062), (.112, -.054), (.112, .044), (.105, .052), (.001, .052)], 32), "sh_lam")
    A(W.xlathe([(.094, .050), (.094, .066), (.088, .070), (.040, .070), (.040, .092), (.032, .10), (.001, .10)], 30), "sh_steel")
    A(bolts([(.074, math.cos(t) * .070, math.sin(t) * .070) for t in np.arange(8) * PI / 4], "x", .012), "sh_steeld")


def _fuel(S):
    """the small header tank on the back wall with its sight glass, and the clear hose down to the trunnion"""
    g = At(S, (-3.30, 0, ZB))
    y = 2.72
    g.add(J([strut((s * .20, y - .03, .02), (s * .20, y - .03, .46), .05, .04, .005) for s in (-1, 1)] + [strut((s * .20, y - .36, .03), (s * .20, y - .05, .42), .04, .03, .005) for s in (-1, 1)]), "sh_steelwork")
    prof = [(.001, -.30), (.10, -.295), (.155, -.27), (.175, -.23), (.175, .23), (.155, .27), (.10, .295), (.001, .30)]
    g.add(W.xlathe(prof, 32).move((0, y + .18, .25)), "sh_yellow")
    g.add(J([W.xlathe([(.175, q - .012), (.182, q - .010), (.182, q + .010), (.175, q + .012)], 32).move((0, y + .18, .25)) for q in (-.20, .20)]), "sh_steeld")
    g.add(lathe([(.045, 0), (.045, .03), (.062, .032), (.062, .055), (.05, .064), (.001, .066)], 18).move((-.12, y + .345, .25)), "sh_brass")
    # sight glass on the front: a glass pipe between two brass cocks, fuel up to two thirds, a red mark
    x, z = .06, .25 + .205
    g.add(cyl(.021, .30, None, 14).move((x, y + .03, z)), "sh_jar", shadow=False)
    g.add(cyl(.0135, .19, None, 12).move((x, y + .035, z)), "sh_fuel", shadow=False)
    g.add(J([cyl(.030, .045, None, 6).move((x, q, z)) for q in (y + .0, y + .315)] + [rod((x, q + .02, z), (x, q + .02, z - .05), .016, 10) for q in (y + .0, y + .315)] + [rod((x, y + .02, z), (x + .07, y + .02, z), .008, 8)]), "sh_brass")
    g.add(J([box(.030, .006, .004, .001).move((x + .040, y + .07 + k * .045, z - .012)) for k in range(6)] + [box(.004, .27, .003, .001).move((x + .056, y + .05, z - .014))]), "sh_black")
    # pipe with a tap, then the clear hose
    g.add(bend([(.16, y + .01, .25), (.16, y - .10, .25), (.17, y - .15, .28), (.19, y - .17, .34)], .014, 5, 10), "sh_copper")
    g.add(ML.along(ML.hexunion(.030, .07), (.165, y - .11, .262), (0.1, -1, .3)), "sh_brass")
    g.add(handwheel(.05, .007, 4, 0).move((.165, y - .08, .335)), "sh_red")
    a, post, tr = np.array(g.world((.20, y - .17, .37))), np.array([-1.42, 2.74, -2.95]), np.array([0, PIVOT[1], -(FRAME_Z + .135)])
    p = np.vstack([sag(a, post, .30, 14), sag(post, tr + [-.25, -.22, -.50], .10, 12)[1:-1], W.crv([tr + [-.25, -.22, -.50], tr + [-.10, -.18, -.28], tr + [0, -.05, -.12], tr + [0, 0, -.02]], 5)])
    p = W.crv(p[::2] if len(p) % 2 else np.vstack([p[:-1][::2], p[-1:]]), 4)
    S.add(tube(p, .0185, 10, False), "sh_hose", shadow=False)
    S.add(tube(p, .0110, 8, False), "sh_fuel")
    S.add(ML.along(ML.hexunion(.034, .08), tr + [0, 0, .02], (0, 0, -1)), "sh_brass")
    S.add(lathe([(.17, 0), (.17, .02), (.05, .035), (.022, .06), (.020, 2.70), (.026, 2.72), (.001, 2.74)], 18).move((post[0], 0, post[2])), "sh_steeld")
    S.add(bend([post + [0, -.05, 0], post + [.02, .045, .02], post + [.0, .055, .06], post + [-.02, .01, .07]], .008, 5), "sh_steeld")


# ---------------------------------------------------------------- the instrument board
def _board(S):
    """a desk-high frame with a thick panel: three big round instruments, small gauges, switches, levers, copper pipes down to the floor duct"""
    x, z = BOARD
    g = At(S, (x, 0, z))
    w, y0, y1 = 2.36, 1.10, 2.52
    g.add(J([box(.09, 2.60, .09, .008).move((s * (w / 2 + .03), 0, -.02)) for s in (-1, 1)] + [strut((s * (w / 2 + .03), 0, -.85), (s * (w / 2 + .03), 2.1, -.05), .06, .06, .006) for s in (-1, 1)] + [box(w, .08, .07, .008).move((0, .30, -.03))]), "sh_steelwork")
    g.add(box(w, y1 - y0, .06, .012).move((0, y0, 0)), "sh_green")
    g.add(J([box(w + .10, .07, .11, .012).move((0, y, 0)) for y in (y0 - .06, y1 - .01)]), "sh_woodd")
    g.add(bolts([(s * (w / 2 - .06), y, .034) for s in (-1, 1) for y in (y0 + .08, (y0 + y1) / 2, y1 - .08)], "z", .015), "sh_steel")
    for k, (dx, dy, dz) in enumerate(DIALS):
        c = (dx - x, dy, 0)
        R = .300
        g.add(W.zlathe([(R + .040, .030), (R + .040, .070), (R + .028, .100), (R + .008, .108), (R - .006, .100), (R - .012, .070)][::1], 48).move(c), "sh_brass")
        g.add(disc_z(R - .004, .062, 48).move(c), "sh_dial%d" % k)
        g.add(bolts([(c[0] + math.cos(a) * (R + .024), c[1] + math.sin(a) * (R + .024), .100) for a in np.arange(8) * PI / 4 + PI / 8], "z", .010), "sh_steel")
        n = f"dial{k}"
        S.node(n, (dx, dy, z + .078), (0, 0, 120))
        S.add(extrude([(-.014, -.075), (.014, -.075), (.012, .10), (.007, .205), (0, .238), (-.007, .205), (-.012, .10)], .008), "sh_black", node=n)
        S.add(W.zlathe([(.030, -.012), (.030, .012), (.022, .018), (.001, .019)], 20), "sh_red", node=n)
        g.add(W.zlathe([(r, .096 + .012 * (1 - (r / R) ** 2)) for r in np.linspace(R - .012, .001, 5)], 40).move(c), "be_glass", shadow=False)
        g.add(W.zlathe([(.001, -.17), (.20, -.17), (.215, -.155), (.215, 0)], 30).move(c), "sh_iron")                          # the cans behind the board, with their pipes
        g.add(bend([(c[0], c[1], -.17), (c[0], c[1], -.23), (c[0] * .9, c[1] - .20, -.24), (c[0] * .5, 1.25, -.18), (c[0] * .4 - .2, .62, -.10)], .010, 6, 8), "sh_copper")
    # a row of small gauges, switches with lamps, three levers
    for k in range(5):
        c = (-.90 + .24 * k, 1.42, 0)
        g.add(W.zlathe([(.078, .030), (.078, .052), (.068, .060), (.062, .050)], 26).move(c), "sh_brass" if k % 2 else "sh_steel")
        g.add(disc_z(.064, .046, 26).move(c), "sh_dial%d" % (k % 3))
        a = 60 - 34 * k
        g.add(box(.006, .050, .004, .001).move((0, -.006, .050)).move(rot=(0, 0, a)).move(c), "sh_black")
    for k in range(5):
        c = (.36 + .15 * k, 1.44, .030)
        g.add(W.zlathe([(.030, 0), (.030, .014), (.022, .018), (.001, .018)], 16).move(c), "sh_black")
        g.add(rod((c[0], c[1], c[2] + .015), (c[0], c[1] + (.018 if k % 2 else -.018), c[2] + .055), .0065, 8), "sh_steel")
        g.add(W.zlathe([(.020, 0), (.020, .008), (.012, .020), (.001, .022)], 14).move((c[0], c[1] + .10, .030)), "fg_greenlamp" if k in (0, 1, 3) else "fg_redlamp")
    g.add(bx(-1.05, 1.05, 1.02, 1.05, .02, .34, .008), "sh_wood")                                                     # a writing shelf
    for k in range(3):
        x_ = -.62 + .18 * k
        g.add(box(.05, .035, .16, .008).move((x_, 1.05, .16)), "sh_iron")
        g.add(rod((x_, 1.07, .16), (x_, 1.21, .16 + .05 - .03 * k), .009, 8), "sh_steel")
        g.add(sphere(.022, 12, 8).move((x_, 1.225, .16 + .055 - .03 * k)), ("sh_red", "sh_yellow", "sh_black")[k])
    _book(g.sub((.30, 1.05, .19), 12), .24, .02, .17, "sh_cream", True)
    g.add(cyl(.0045, .17, None, 6).move((.52, 1.057, .10), (90, 0, 24)), "sh_pencil")
    _mug(g.sub((.86, 1.05, .17)), "sh_white")
    for k in range(7):                                            # copper pipes from the dials' backs down in front of the frame's foot
        x_ = -.40 + .11 * k
        g.add(bend([(x_, y0 - .02, .0), (x_, .85, .0), (x_ * .55 - .1, .55, -.01), (x_ * .25 - .55, .25, .02), (x_ * .22 - .78, .02, .10 + .02 * k)], .007, 5, 6), "sh_copper" if k % 3 else "sh_steel")
    g.add(box(.62, .05, .06, .006).move((-.25, .62, -.02)), "sh_steelwork")
    g.add(J([bend([(-1.0 + .5 * k, y1 + .03, 0), (-1.0 + .5 * k, y1 + .16, .06), (-1.0 + .5 * k, y1 + .20, .17)], .013, 5) for k in (1, 3)]), "sh_brass")
    for k in (1, 3):
        g.add(lathe([(.030, .055), (.080, .0), (.085, .0), (.034, .065), (.030, .07), (.001, .072)], 20).move((-1.0 + .5 * k, y1 + .125, .19), (24, 0, 0)), "sh_enamel")
        g.add(sphere(.028, 10, 8).move((-1.0 + .5 * k, y1 + .14, .195)), "sh_bulb", shadow=False)


# ---------------------------------------------------------------- small household things
def _mug(g, mat="sh_white", s=1.0):
    g.add(lathe([(.001, 0), (.040, 0), (.045, .008), (.045, .098), (.041, .100), (.038, .094), (.038, .080)], 20), mat, scale=s)
    g.add(lathe([(.0455, .092), (.047, .097), (.0455, .102)], 20), "sh_navy", scale=s)
    g.add(cyl(.038, .002, None, 18).move((0, .080, 0)), "sh_tea", scale=s)
    g.add(bend([(.043, .080, 0), (.075, .078, 0), (.078, .040, 0), (.043, .024, 0)], .0065, 6), mat, scale=s)


def _book(g, w=.22, h=.035, d=.16, mat="sh_red", open_=False):
    if open_:
        for s in (-1, 1):
            t = np.linspace(0, 1, 8)
            top = np.c_[s * t * w / 2, .010 + .018 * np.sin(t * PI) * (1 - t * .4)]
            poly = np.vstack([top, [(s * w / 2, .004), (0, .004)]])
            g.add(extrude(poly, d), "sh_paper")
        g.add(box(w + .02, .005, d + .014, .002), mat)
        g.add(J([box(w * .36, .0015, .003, 0).move((s * w * .25, .027, z)) for s in (-1, 1) for z in np.linspace(-d * .36, d * .36, 8)]), "sh_outline", shadow=False)
        return
    g.add(bx(-w / 2 + .004, w / 2 - .006, .004, h - .004, -d / 2 + .005, d / 2 - .005, .002), "sh_paper")
    g.add(J([bx(-w / 2, w / 2, y, y + .005, -d / 2, d / 2, .002) for y in (0, h - .005)] + [bx(-w / 2 - .003, -w / 2 + .004, 0, h, -d / 2, d / 2, .002)]), mat)


def _tin(g, w=.24, h=.10, d=.16, open_=True):
    """a sandwich tin with its lid leaning, two sandwiches and an apple"""
    g.add(J([bx(-w / 2, w / 2, 0, .005, -d / 2, d / 2, .002)] + [bx(-w / 2, w / 2, 0, h, s * d / 2 - .004, s * d / 2, .001) for s in (-1, 1)] + [bx(s * w / 2 - .004, s * w / 2, 0, h, -d / 2, d / 2, .001) for s in (-1, 1)]), "sh_enamel")
    if open_:
        g.add(bx(-w / 2, w / 2, 0, .02, -d / 2, d / 2, .004).move(rot=(-72, 0, 0)).move((0, h * .1 + .07, -d / 2 - .05)), "sh_enamel")
        for x in (-.055, .035):
            tri = [(-.045, 0), (.045, 0), (-.045, .085)]
            for z, m, t in ((-.022, "sh_bread", .016), (-.008, "sh_ham", .010), (.006, "sh_bread", .016)):
                g.add(extrude(tri, t).move((x, .03, z), (0, 12, 0)), m)
        g.add(lathe([(.004, .004), (.026, .0), (.038, .022), (.036, .048), (.018, .062), (.003, .056)], 16).move((.085, .04, .03)), "sh_red")


def _jar(g, r=.05, h=.13, kind=0, seed=1):
    """a glass jar of screws, nuts or washers with a tin lid"""
    rr = np.random.default_rng(seed)
    g.add(lathe([(r * .9, .002), (r, .012), (r, h * .84), (r * .84, h * .95)], 20), "sh_jar", shadow=False)
    g.add(cyl(r * .90, .024, None, 18).move((0, h * .94, 0)), ("sh_red", "sh_tin", "sh_brass")[kind % 3])
    n, mt = 70, ("sh_steel", "sh_brass", "sh_steeld")[kind % 3]
    m = (cyl(.007, .006, None, 6), rod((0, -.014, 0), (0, .014, 0), .0036, 5) + cyl(.0075, .005, None, 8).move((0, .012, 0)), W.torus(.008, .0028, 9, 4))[kind % 3]
    q, d, y = rr.uniform(0, 6.28, n), r * .82 * np.sqrt(rr.uniform(0, 1, n)), rr.uniform(.012, h * .58, n)
    g.add(many(m, [((math.cos(a) * c, b, math.sin(a) * c), tuple(rr.uniform(0, 360, 3)), 1.0) for a, c, b in zip(q, d, y)]), mt, shadow=False)
    g.add(cyl(r * .80, h * .50, None, 14).move((0, .008, 0)), "sh_iron", shadow=False)


def _battens(R):
    """gives the crates of a Rig battens of plain grain (the library's have a plank joint every few centimetres)"""
    R.p = [(q[0], "sh_wood" if q[1] == "ha_crate" else q[1], *q[2:]) for q in R.p]


# ---------------------------------------------------------------- tools
def _spanner(L, w=.020):
    a = np.radians(np.linspace(40, 320, 12))
    def head(r, s):
        p = np.c_[np.cos(a) * r, np.sin(a) * r]
        n = r * .46
        return np.vstack([p, [(r * .55, -n), (-r * .12, -n), (-r * .30, 0), (-r * .12, n), (r * .55, n)]])
    m = extrude(head(w * 1.7, 1), .012).move(rot=(0, 0, 100)).move((0, -w * 1.2, 0))
    m = m + extrude(head(w * 1.4, 1), .011).move(rot=(0, 0, -80)).move((0, -L + w * 1.2, 0))
    return [(m + bx(-w * .5, w * .5, -L + w * 2.2, -w * 2.2, -.0045, .0045, .003), "sh_steel")]


def _hammer(L):
    return [(lathe([(.001, -L), (.014, -L), (.016, -L + .03), (.011, -L * .55), (.010, -.02), (.008, .012)], 12).move(scale=(1, 1, .8)), "sh_wood"),
            (W.xlathe([(.001, -.060), (.021, -.060), (.023, -.055), (.023, -.035), (.015, -.028), (.016, .020), (.013, .030), (.004, .062), (.001, .062)], 16), "sh_steeld")]


def _driver(L, mat="sh_red"):
    h = L * .40
    return [(lathe([(.001, -h), (.007, -h), (.013, -h + .012), (.016, -h * .6), (.015, -h * .2), (.010, -.004), (.001, 0)], 12), mat), (rod((0, -h, 0), (0, -L + .014, 0), .0042, 8) + box(.010, .018, .003, .001).move((0, -L, 0)), "sh_steel")]


def _file(L):
    return [(lathe([(.001, -.105), (.007, -.105), (.013, -.08), (.012, -.03), (.007, 0), (.001, 0)], 12), "sh_wood"), (extrude([(-.012, -.105), (.012, -.105), (.012, -L * .8), (.006, -L), (-.006, -L), (-.012, -L * .8)], .005), "sh_steeld")]


def _pliers(L):
    m = []
    for s in (-1, 1):
        m.append(bend([(s * .006, -L * .32, 0), (s * .026, -L * .45, 0), (s * .030, -L * .75, 0), (s * .016, -L, 0)], .0062, 5, 7))
        m.append(extrude([(s * .001, 0), (s * .010, -.004), (s * .016, -L * .22), (s * .010, -L * .34), (s * .001, -L * .30)], .012))
    return [(J(m) + W.zlathe([(.012, -.008), (.012, .008), (.001, .010)], 12).move((0, -L * .29, 0)), "sh_steeld"), (J([bend([(s * .028, -L * .52, 0), (s * .030, -L * .75, 0), (s * .016, -L * 1.0, 0)], .0085, 5, 7, True) for s in (-1, 1)]), "sh_red")]


def _hacksaw(L):
    return [(tube(W.crv([(-L * .42, -.10, 0), (-L * .42, -.02, 0), (-L * .38, 0, 0), (L * .38, 0, 0), (L * .42, -.02, 0), (L * .42, -.10, 0)], 4), .0065, 7), "sh_blue"), (bx(-L * .42, L * .42, -.112, -.096, -.0012, .0012, 0), "sh_steel"),
            (tube(W.crv([(L * .42, -.03, 0), (L * .50, -.02, 0), (L * .55, -.06, 0), (L * .52, -.12, 0), (L * .43, -.105, 0)], 4), .010, 8), "sh_wood")]


def _square(L):
    return [(bx(-.012, .012, -L, 0, -.003, .003, .001) + bx(-.012, L * .6, -.022, 0, -.008, .008, .002), "sh_steel")]


def _calipers(L):
    a = np.linspace(0, 1, 12)
    m = [tube(np.c_[s * (.004 + .055 * np.sin(a * PI) ** .8), -a * L, a * 0], np.linspace(.006, .003, 12), 6) for s in (-1, 1)]
    return [(J(m) + W.zlathe([(.014, -.007), (.014, .007), (.001, .009)], 14), "sh_steel")]


def _clamp(L):
    return [(tube([(0, 0, 0), (-L * .5, 0, 0), (-L * .55, -.03, 0), (-L * .55, -L * .7, 0), (-L * .5, -L * .76, 0), (0, -L * .76, 0)], .010, 8), "sh_red"), (rod((0, -L * .98, 0), (0, -L * .2, 0), .007, 8) + rod((-.035, -L * .95, 0), (.035, -L * .95, 0), .004, 6), "sh_steel")]


def _outline(ms, grow=.011):
    """the painted shadow of a tool on the wall: its shape, a little larger, as a thin plate"""
    s = 700.0
    v = np.vstack([m.v for m, _ in ms])
    lo = v[:, :2].min(0) - .03
    w, h = np.int32(np.ceil((v[:, :2].max(0) + .03 - lo) * s))
    im = np.zeros((h, w), np.uint8)
    for m, _ in ms:
        for t in m.i:
            cv2.fillConvexPoly(im, np.int32((m.v[t][:, :2] - lo) * s), 255)
    k = int(grow * s) * 2 + 1
    im = cv2.dilate(cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    out = []
    C, tree = cv2.findContours(im, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    P = [cv2.approxPolyDP(c, 1.6, True)[:, 0].astype(float) / s + lo for c in C]
    for k, p in enumerate(P):
        if tree[0][k][3] < 0 and len(p) > 3:                      # an outer line; the openings in it stay open
            hs = [P[j] for j in range(len(P)) if tree[0][j][3] == k and len(P[j]) > 3 and cv2.contourArea(C[j]) > 500]
            out.append(F.holed(p, hs, .003))
    return out


def _toolwall(g, x0, x1, y0, y1, seed=1):
    """a board of tools in rows, each with its painted outline; g: x along the wall, z out of it"""
    g.add(box(x1 - x0, y1 - y0, .03, .006).move(((x0 + x1) / 2, y0, .015)), "sh_pegboard")
    g.add(J([box(x1 - x0 + .06, .05, .05, .006).move(((x0 + x1) / 2, y, .02)) for y in (y0 - .03, y1 - .02)] + [box(.05, y1 - y0, .05, .006).move((x, y0, .02)) for x in (x0, x1)]), "sh_woodd")
    top = [_hammer(.32), _hammer(.27), _spanner(.34, .024), _spanner(.30, .022), _spanner(.26, .020), _spanner(.22, .018), _spanner(.19, .016), _pliers(.21), _pliers(.19), _calipers(.24), _square(.24), _clamp(.24), _spanner(.36, .026)]
    low = [_driver(.30), _driver(.26, "sh_yellow"), _driver(.23, "sh_wood"), _driver(.20), _file(.32), _file(.30), _file(.26), _hacksaw(.36), _calipers(.20), _spanner(.24, .020), _driver(.27, "sh_yellow"), _hammer(.24), _square(.18)]
    for row, y in ((top, y1 - .07), (low, (y0 + y1) / 2 - .05)):
        w = np.array([max(.07, np.ptp(np.vstack([m.v for m, _ in t])[:, 0])) for t in row])
        gap = (x1 - x0 - .12 - w.sum()) / (len(row) - 1)
        x = x0 + .06
        for t, q in zip(row, w):
            c = np.vstack([m.v for m, _ in t])[:, 0]
            at = (x + q / 2 - (c.min() + c.max()) / 2, y, .056)
            for m in _outline(t):
                g.add(m.move((at[0], y, .0325)), "sh_outline", shadow=False)
            for m, mt in t:
                g.add(m.move(at), mt)
            g.add(rod((at[0], y - .010, .03), (at[0], y - .004, .075), .003, 6), "sh_steeld", shadow=False)
            x += q + gap


def _vice(g):
    """a big engineer's vice, jaws open towards +z"""
    g.add(lathe([(.12, 0), (.12, .02), (.085, .035), (.06, .07), (.06, .09)], 22), "sh_blue")
    g.add(bx(-.07, .07, .08, .19, -.12, .05, .014) + bx(-.085, .085, .17, .255, -.03, .045, .010) + bx(-.045, .045, .10, .165, -.02, .22, .008), "sh_blue")
    g.add(bx(-.085, .085, .165, .255, .10, .17, .010) + bx(-.055, .055, .09, .19, .11, .22, .010), "sh_blue")
    g.add(bx(-.085, .085, .215, .262, .036, .050, .002) + bx(-.085, .085, .215, .262, .096, .110, .002), "sh_steel")
    g.add(rod((0, .13, .20), (0, .13, .30), .016, 12) + rod((-.13, .13, .285), (.13, .13, .285), .008, 8) + sphere(.014, 8, 6).move((-.13, .13, .285)) + sphere(.014, 8, 6).move((.13, .13, .285)), "sh_steel")
    g.add(bolts([(math.cos(a) * .10, .028, math.sin(a) * .10) for a in (.6, 2.2, 3.9, 5.4)], "y", .012), "sh_steeld")


def _lampost(S, g, at, reach=(.28, .42), yaw=0.0, k=2.6, name=None):
    """an adjustable work lamp with two arms, springs and an enamel shade; lit"""
    q = g.sub(at, yaw)
    a, b, c = np.array([0, .03, 0]), np.array([-reach[0] * .45, .03 + reach[1] * .62, 0]), np.array([reach[0], .03 + reach[1], .05])
    q.add(lathe([(.001, 0), (.085, 0), (.088, .012), (.070, .022), (.022, .030), (.018, .050), (.001, .052)], 24), "sh_black")
    for u, v in ((a, b), (b, c)):
        q.add(J([rod(u + [0, 0, s * .012], v + [0, 0, s * .012], .0048, 7) for s in (-1, 1)]), "sh_steel")
        t = np.linspace(.10, .42, 40)
        w = (v - u) / np.linalg.norm(v - u)
        n1, n2 = np.cross(w, [0, 0, 1]), np.array([0, 0, 1.0])
        q.add(tube(u + np.outer(t, v - u) + np.outer(np.cos(t * 160) * .008 - .016, n1) + np.outer(np.sin(t * 160) * .008, n2), .0018, 4, False), "sh_steeld", shadow=False)
    q.add(W.zlathe([(.016, -.022), (.016, .022), (.001, .024)], 14).move(b) + W.zlathe([(.014, -.02), (.014, .02), (.001, .022)], 14).move(c), "sh_brass")
    d = c + [.035, -.055, .012]
    q.add(lathe([(.020, .085), (.026, .080), (.036, .050), (.085, -.030), (.088, -.030), (.040, .058), (.028, .092), (.001, .094)], 26).move(d, (0, 0, 16)), "sh_enamel")
    q.add(lathe([(.001, .050), (.034, .046), (.084, -.030)], 26).move(d, (0, 0, 16)), "sh_cream", shadow=False)
    q.add(sphere(.027, 12, 9).move(d + [.004, -.004, 0]), "sh_bulb", shadow=False)
    p = q.world(d + [0, -.10, .02])
    S.lamp(p, "#ffd08a", k, 4.5, ("indoor", "day", "dusk", "night", "grey", "morning", "sunset", "shop", "stormy"))
    return p


def _failed(g):
    """the failed parts on their cloth: a bent valve, a burnt piston, a cracked ring, squashed float, broken spring, odd washers, a twisted rod"""
    r = np.random.default_rng(5)
    nx, nz = 34, 20
    X, Z = np.meshgrid(np.linspace(-.56, .56, nx), np.linspace(-.27, .27, nz), indexing="ij")
    y = .006 + .006 * np.abs(np.sin(X * 23 + 3 * np.sin(Z * 9))) * (.3 + .7 * (np.abs(X) / .56) ** 3 + .7 * (np.abs(Z) / .27) ** 3) + r.uniform(0, .0012, X.shape)
    P = np.stack([X + .012 * np.sin(Z * 21), y, Z + .010 * np.sin(X * 17)], 2)
    m = sheet(P)
    g.add(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_cloth")
    g.add(tube(np.c_[P[:, -1, 0], P[:, -1, 1] + .002, P[:, -1, 2]], .004, 5) + tube(np.c_[P[:, 0, 0], P[:, 0, 1] + .002, P[:, 0, 2]], .004, 5), "sh_red")
    y = .014
    # bent valves
    for x, z, bend_, yaw in ((-.46, .02, .05, 12), (-.36, -.03, .015, -6)):
        t = np.linspace(0, 1, 10)
        st = np.c_[t * .20, bend_ * t ** 2 * 1.3, t * 0]
        q = g.sub((x, y + .012, z), 90 + yaw)
        q.add(tube(st, .0075, 9).move(rot=(90, 0, 0)), "sh_steel")
        q.add(W.xlathe([(.001, -.020), (.036, -.018), (.037, -.012), (.018, .004), (.008, .022)], 22).move((0, .018, 0)), "sh_rust" if yaw > 0 else "sh_steeld")
    # a burnt piston with a hole through its crown
    q = g.sub((-.21, y, .02), 20)
    q.add(lathe([(.060, .0), (.064, .004), (.064, .050), (.061, .051), (.061, .055), (.064, .056), (.064, .066), (.061, .067), (.061, .071), (.064, .072), (.064, .088), (.060, .092), (.026, .088), (.020, .078), (.016, .050)], 28), "be_alloy")
    q.add(lathe([(.020, .079), (.030, .0895), (.052, .0935), (.054, .0915)][::-1], 16, True), "sh_burnt")
    q.add(cyl(.018, .004, None, 14).move((0, .050, 0)), "sh_dark")
    q.add(W.zlathe([(.018, .058), (.018, .066), (.010, .066), (.010, .058)], 16), "sh_steeld")
    # a cracked ring, washers, a broken spring
    g.add(W.torus(.048, .006, 26, 6, 14, 338).move(rot=(-90, 0, 0)).move((-.06, y + .006, .10)), "sh_steeld")
    g.add(J([W.torus(rr, .0045, 18, 5).move((0, 0, 0), (-90, 0, 0), (1, 1, 1)).move((x, y + .004, z)) for x, z, rr in ((-.06, -.09, .022), (.0, -.13, .017), (.045, -.07, .026), (-.115, -.15, .014))]), "sh_brass")
    a = np.linspace(0, 7 * 2 * PI, 90)
    g.add(tube(np.c_[a / 44 * .10, .020 + np.sin(a) * .018 + .010 * (a / 44) ** 2, np.cos(a) * .018], .0035, 5).move((.02, y, .10), (0, -24, 0)), "sh_steel")
    # a squashed float with a dent, a burnt valve cap, a con rod bent like a banana
    q = g.sub((.17, y, -.02), -14)
    a = np.linspace(0, 2 * PI, 24, endpoint=False)
    R = []
    for x, k in ((-.055, .3), (-.052, .92), (-.02, 1), (.0, .82), (.022, 1), (.052, .92), (.055, .3)):
        R.append(np.c_[np.full(24, x) + .008 * np.sin(a * 2) * (k < 1), .036 + np.sin(a) * .036 * k, np.cos(a) * .042 * (1 + .12 * (k == .82))])
    q.add(loft(R).outward((0, .036, 0)), "sh_copper")
    q = g.sub((.34, y, .02), 70)
    t = np.linspace(-1, 1, 14)
    path = np.c_[t * .085, .014 + 0 * t, .030 * (1 - t ** 2)]
    q.add(W.sweep(path, [(-.013, -.010), (.013, -.010), (.013, .010), (-.013, .010)]), "sh_steeld")
    q.add(J([lathe([(ri, 0), (ro, 0), (ro, .024), (ri, .024), (ri, 0)], 24).move((x, .0, 0)) for x, ri, ro in ((-.115, .020, .036), (.108, .012, .024))]), "sh_steeld")
    q = g.sub((.47, y, -.03), 0)
    q.add(lathe([(.001, 0), (.030, 0), (.034, .006), (.030, .040), (.016, .052), (.012, .050), (.012, .02)], 18).move((0, .0, 0), (0, 0, 9)), "sh_burnt")
    q.add(H.nuts([(-.02, .006, .11), (.03, .006, .09), (.02, .006, -.12), (-.04, .006, -.10)], .014, (0, 0, 0)), "sh_rust")
    q.add(W.torus(.026, .004, 18, 5, 0, 300).move(rot=(-90, 0, 0)).move((-.05, .005, .05)), "sh_copper")
    # paper tags on strings: no words, a red cross each
    for x, z, w in ((-.41, .16, 14), (-.19, .16, -8), (.17, .15, 10), (.36, .17, -14)):
        q = g.sub((x, y + .002, z), w)
        q.add(extrude([(-.045, -.022), (.036, -.022), (.048, 0), (.036, .022), (-.045, .022)], .002).move(rot=(-90, 0, 0)), "sh_paper")
        q.add(J([strut((-.024, .002, s * .012), (.008, .002, -s * .012), .0015, .005, 0) for s in (-1, 1)]), "sh_red", shadow=False)


# ---------------------------------------------------------------- bench, lathe, drawing board
def _bench(S):
    """the long workbench on the back wall: vice, drawers, tools above, lamp, jars, tea and sandwiches, the failed parts on a cloth"""
    x, z = BENCH
    g = At(S, (x, 0, z))
    w, d, h = 4.6, .92, .93
    g.add(J([bx(-w / 2, w / 2, h - .085, h, -d / 2 + k * d / 4, -d / 2 + (k + 1) * d / 4 - .006, .008) for k in range(4)]), "sh_wood")
    g.add(box(w, .15, .05, .008).move((0, h - .24, d / 2 - .05)), "sh_woodd")
    g.add(J([box(.12, h - .085, .12, .01).move((sx, 0, sz)) for sx in (-w / 2 + .1, -.75, .75, w / 2 - .1) for sz in (-d / 2 + .1, d / 2 - .11)] + [box(w - .1, .04, d - .16, .008).move((0, .20, 0))]), "sh_woodd")
    for x0 in (-1.45, 1.55):                                      # two chests of drawers under the top
        g.add(bx(x0 - .52, x0 + .52, .24, h - .10, -d / 2 + .1, d / 2 - .10, .01), "sh_woodd")
        for k in range(3):
            g.add(bx(x0 - .49, x0 + .49, .26 + k * .19, .435 + k * .19, d / 2 - .11, d / 2 - .075, .008), "sh_wood")
            g.add(bend([(x0 - .06, .35 + k * .19, d / 2 - .075), (x0 - .055, .345 + k * .19, d / 2 - .045), (x0 + .055, .345 + k * .19, d / 2 - .045), (x0 + .06, .35 + k * .19, d / 2 - .075)], .007, 5), "sh_brass")
    r = np.random.default_rng(3)                                  # boxes, tins and rods on the shelf between them
    for k, x_ in enumerate((-.62, -.30, .05, .42, .70)):
        ww, hh = r.uniform(.20, .30), r.uniform(.16, .34)
        g.add(box(ww, hh, .34, .01).move((x_, .24, r.uniform(-.1, .1)), (0, r.uniform(-8, 8), 0)), ("sh_crate", "sh_red", "sh_green", "sh_crate", "sh_blue")[k])
    # tool wall
    t = At(S, (x, 0, ZB))
    _toolwall(t, -w / 2 + .02, w / 2 - .25, 1.40, 2.26)
    t.add(bx(-w / 2, w / 2, 1.24, 1.275, .0, .20, .006), "sh_wood")
    for k in range(9):                                            # jars on the narrow shelf
        _jar(t.sub((-w / 2 + .18 + k * .16, 1.275, .11)), .046 + .006 * (k % 2), .105 + .012 * (k % 3), k, k + 2)
    for k, m in enumerate(("sh_red", "sh_yellow", "sh_enamel", "sh_navy", "sh_red", "sh_cream")):
        t.add(cyl(.042, .10, None, 16).move((-.55 + k * .115, 1.275, .11)), m)
        t.add(cyl(.043, .012, None, 16).move((-.55 + k * .115, 1.372, .11)), "sh_tin")
    for k, (m, bw) in enumerate((("sh_navy", .045), ("sh_red", .035), ("sh_enamel", .052), ("sh_leather", .040), ("sh_yellow", .030), ("sh_navy", .038), ("sh_red", .05))):
        t.add(bx(.36 + k * .058, .36 + k * .058 + bw, 1.275, 1.275 + .17 + .02 * (k % 3), .02, .17, .004), m)
        t.add(J([bx(.36 + k * .058 + .001, .36 + k * .058 + bw - .001, y_, y_ + .006, .168, .1725, .001) for y_ in (1.305, 1.40 + .02 * (k % 3), 1.415 + .02 * (k % 3))]), "sh_brass" if k % 2 else "sh_cream")
    # on the bench
    _vice(g.sub((-1.75, h, .24)))
    _failed(At(S, CLOTH))
    lamp = _lampost(S, g, (.02, h, -.18), (.30, .50), -28, 1.3)
    _tin(g.sub((1.86, h, .10), -16))
    _mug(g.sub((1.62, h, -.06), 30))
    b = g.sub((-.62, h, -.16), 8)
    for k, (m, q) in enumerate((("sh_navy", 3), ("sh_red", -6), ("sh_enamel", 9))):
        _book(b.sub((0, .040 * k, 0), q), .24 - .02 * k, .036, .17, m)
    # oil can, an open jar, a bearing, a hand drill, rags, a tray of nuts
    o = g.sub((-.24, h, .10))
    o.add(lathe([(.001, 0), (.058, 0), (.060, .008), (.050, .060), (.026, .078), (.014, .086), (.010, .10)], 20), "sh_copper")
    o.add(tube([(0, .09, 0), (.045, .155, 0), (.10, .195, 0)], [.008, .0055, .003], 8), "sh_copper")
    _jar(g.sub((-.95, h, .06)), .055, .13, 1, 21)
    _jar(g.sub((-1.10, h, -.08)), .050, .12, 0, 22)
    g.add(J([lathe([(.030, 0), (.062, 0), (.064, .004), (.064, .024), (.062, .028), (.030, .028), (.030, 0)], 26), many(sphere(.0095, 8, 6), [((math.cos(a) * .046, .029, math.sin(a) * .046), (0, 0, 0), 1.0) for a in np.arange(11) * 2 * PI / 11])]).move((-1.36, h, .20)), "sh_steel")
    g.add(J([bx(-.15, .15, 0, .006, -.09, .09, .002)] + [bx(-.15, .15, 0, .03, s * .09 - .003, s * .09 + .003, .001) for s in (-1, 1)] + [bx(s * .15 - .003, s * .15 + .003, 0, .03, -.09, .09, .001) for s in (-1, 1)]).move((-1.22, h, .30), (0, 10, 0)), "sh_tin")
    q = r.uniform(-1, 1, (46, 2)) * [.13, .075]
    g.add(many(H.NUT, [((-1.22 + a, h + .010 + r.uniform(0, .008), .30 + b_), tuple(r.uniform(0, 60, 3)), r.uniform(.008, .013)) for a, b_ in q]), "sh_brass", shadow=False)
    a = np.linspace(0, 2 * PI, 40)
    rag = loft([np.c_[np.cos(a[:-1]) * (.10 + .02 * np.sin(a[:-1] * 5)) * k, np.full(39, y_) + .012 * np.sin(a[:-1] * 7) * k, np.sin(a[:-1]) * (.075 + .018 * np.cos(a[:-1] * 4)) * k] for k, y_ in ((1, .006), (.95, .022), (.6, .042), (.2, .046))])
    g.add(rag.outward((0, .02, 0)).move((-2.10, h, .16)), "sh_red")
    g.add(J([cyl(.004, .18, None, 6).move((-.30 + .02 * k, h + .006, .30 + .012 * k), (90, 0, 40 + 9 * k)) for k in range(3)]), "sh_pencil")
    S.spot("bench", (CLOTH[0], 0, -4.42), 180)
    S.spot("bench_vice", (x - 1.75, 0, -4.40), 180)
    return lamp


def _lathe(S):
    """a metal lathe: bed on two cast feet, headstock with belt cone, `chuck` with a brass bar in it, `carriage` with tool post and `tailstock` that slide along x, `tail_wheel` on the tailstock, chip tray full of shavings"""
    x, z = LATHE
    g = At(S, (x, 0, z))
    cy = CHUCK[1]
    # stand: two cast legs, a tray, a cupboard
    for s in (-.62, .80):
        leg = [(-.27, 0), (.27, 0), (.24, .05), (.15, .16), (.13, .58), (.19, .70), (-.19, .70), (-.13, .58), (-.15, .16), (-.24, .05)]
        g.add(F.holed(leg, [W.rpoly([(-.075, .18), (.075, .18), (.065, .55), (-.065, .55)], .03, 4)], .10).move(rot=(0, 90, 0)).move((s, 0, 0)), "sh_green")
        g.add(bolts([(s, .055, k * .235) for k in (-1, 1)], "y", .015), "sh_steel")
    g.add(J([bx(-.95, 1.13, .70, .712, -.30, .30, .004)] + [bx(-.95, 1.13, .70, .765, k * .30 - .006, k * .30 + .006, .003) for k in (-1, 1)] + [bx(k - .006, k + .006, .70, .765, -.30, .30, .003) for k in (-.95, 1.13)]), "sh_tin")
    g.add(bx(-.50, .68, .16, .56, -.18, .18, .012), "sh_woodd")
    # bed with two ways
    g.add(J([bx(-.80, 1.00, .80, .905, k * .085 - .028, k * .085 + .028, .008) for k in (-1, 1)] + [bx(q - .02, q + .02, .81, .88, -.09, .09, .004) for q in np.linspace(-.7, .9, 7)] + [bx(q - .09, q + .09, .712, .81, -.13, .13, .012) for q in (-.62, .80)]), "sh_green")
    g.add(J([bx(-.79, .99, .905, .918, k * .085 - .024, k * .085 + .024, .004) for k in (-1, 1)]), "sh_steel")
    g.add(rod((-.76, .835, .140), (.96, .835, .140), .013, 12), "sh_steel")                                           # lead screw
    a = np.linspace(0, 2 * PI * 55, 55 * 7)
    g.add(tube(np.c_[np.linspace(-.40, .80, len(a)), .835 + np.cos(a) * .0135, .140 + np.sin(a) * .0135], .0028, 3, False), "sh_steeld", shadow=False)
    # headstock: a cast box with a rounded top, belt cone behind the chuck, oil cups, a speed plate
    hx = -.62
    ring = lambda q, k=1.0: np.array([(q, .905 + (yy - .905) * 1.0, zz * k) for yy, zz in W.rpoly([(.905, -.135), (.905, .135), (1.12, .150), (1.275, .085), (1.275, -.085), (1.12, -.150)], [.005, .005, .05, .06, .06, .05], 5)])
    g.add(loft([ring(hx - .155, .96), ring(hx - .145), ring(hx - .07), ring(hx - .065, .97)]).outward((hx - .11, 1.08, 0)) + loft([ring(hx + .07, .97), ring(hx + .075), ring(hx + .125), ring(hx + .135, .96)]).outward((hx + .10, 1.08, 0)), "sh_green")
    g.add(W.xlathe([(.001, -.062), (.095, -.062), (.095, -.024), (.075, -.022), (.075, .018), (.055, .020), (.055, .060), (.001, .060)], 28).move((hx, cy, 0)), "sh_steeld")
    g.add(J([lathe([(.010, 0), (.010, .016), (.018, .018), (.018, .040), (.001, .046)], 12).move((hx + q, 1.272, 0)) for q in (-.11, .10)]), "sh_brass")
    bt = [(hx - .043, cy + .097, .0), (hx - .043, cy + .10, -.03), (hx - .043, .62, -.42), (hx - .043, .42, -.44), (hx - .043, .36, -.38), (hx - .043, .42, -.30), (hx - .043, cy - .06, .090), (hx - .043, cy + .06, .080)]
    g.add(tube(np.vstack([W.crv(bt, 5, True), bt[:1]]), .010, 7, False), "sh_leather")
    g.add(W.xlathe([(.001, -.10), (.085, -.10), (.095, -.08), (.095, .08), (.085, .10), (.001, .10)], 22).move((hx + .06, .42, -.38)) + bx(hx - .04, hx + .16, .0, .36, -.46, -.30, .01), "sh_iron")
    g.add(W.xlathe([(.055, -.02), (.055, .02), (.001, .022)], 18).move((hx - .043, .42, -.38)), "sh_steel")
    g.add(box(.09, .06, .006, .002, False).move((hx + .102, 1.12, .152)), "sh_brass")
    # chuck: a drum with three jaws, holding the brass bar; everything on it spins on x
    S.node("chuck", CHUCK)
    C = lambda m, mt, **k: S.add(m, mt, node="chuck", **k)
    C(W.xlathe([(.001, -.085), (.060, -.085), (.060, -.050), (.112, -.046), (.118, -.040), (.118, .024), (.112, .030), (.040, .030)], 34), "sh_steeld")
    C(W.xlathe([(.1185, -.024), (.121, -.022), (.121, -.010), (.1185, -.008)], 34), "sh_steel")
    for k in range(3):
        j = J([bx(.028, .075, .026, .060, -.014, .014, .003), bx(.028, .056, .058, .086, -.014, .014, .003), bx(.028, .040, .084, .108, -.014, .014, .003)])
        C(j.move(rot=(120 * k, 0, 0)), "sh_steel")
        C(W.zlathe([(.001, 0), (.011, 0), (.011, .006), (.001, .006)], 4).move(rot=(-90, 0, 0)).move((-.006, .115, 0)).move(rot=(120 * k + 60, 0, 0)), "sh_dark")
    x0 = THIMBLE[0] - CHUCK[0]
    C(W.xlathe([(.027, -.02), (.027, x0 - .085), (.0225, x0 - .083), (.0225, x0 - .070), (.034, x0 - .068), (.034, x0 - .056), (.031, x0 - .054), (.027, x0 - .010), (.022, x0 - .001), (.017, x0), (.007, x0), (.007, x0 - .02), (.001, x0 - .02)], 30), "sh_brass")
    C(box(.012, .004, .010, .001, False).move((x0 - .062, .034, 0)), "sh_dark")                                         # a mark on the rim that shows the spin
    # carriage with cross slide, tool post, two hand wheels; its long lever leans to the right, where the person's hand is
    sx = CARRIAGE[0] - x
    S.node("carriage", CARRIAGE)
    c = At(S, node="carriage")
    c.add(bx(-.11, .13, .918, .955, -.135, .135, .008) + bx(-.11, .13, .78, .93, .135, .185, .008), "sh_green")
    c.add(bx(-.05, .05, .955, .990, -.12, .17, .006) + bx(-.035, .10, .990, 1.022, .03, .115, .005), "sh_steeld")
    c.add(bx(-.035, .035, 1.022, 1.10, .035, .105, .006), "sh_steel")
    c.add(bolts([(i * .022, 1.105, .07 + k * .022) for i in (-1, 1) for k in (-1, 1)], "y", .008) + cyl(.014, .05, None, 6).move((0, 1.10, .07)), "sh_steeld")
    c.add(rod((0, 1.14, .07), LATHE_HANDS["carriage"], .0075, 9), "sh_steel")
    c.add(sphere(.019, 14, 10).move(LATHE_HANDS["carriage"]), "sh_red")
    c.add(extrude([(-.055, -.010), (.04, -.010), (.04, .008), (-.040, .008), (-.058, .004)], .016).move((-.030, 1.115, .052), (0, 34, 0)), "sh_steel")
    c.add(handwheel(.075, .009, 4, 0).move((-.05, .86, .215)), "sh_steel")
    c.add(rod((-.05, .86, .18), (-.05, .86, .22), .012, 10) + rod((-.05, .925, .22), (-.05, .925, .27), .008, 8), "sh_steel")
    c.add(rod((0, .972, .17), (0, .972, .235), .010, 10) + rod((0, .972 + .03, .225), (0, .972 - .05, .225), .007, 8) + rod((0, .925, .225), (0, .925, .265), .007, 8), "sh_steel")
    c.add(sphere(.016, 10, 8).move((-.05, .925, .28)) + sphere(.013, 10, 8).move((0, .925, .272)), "sh_red")
    # tailstock at the right end of the bed, its hand wheel turns on x
    S.node("tailstock", TAILSTOCK)
    c, tx = At(S, node="tailstock"), 0.0
    c.add(loft([np.array([(q, yy, zz * k) for yy, zz in W.rpoly([(.918, -.10), (.918, .10), (.97, .075), (1.10, .062), (1.185, .035), (1.185, -.035), (1.10, -.062), (.97, -.075)], .02, 4)]) for q, k in ((tx - .09, .95), (tx - .08, 1), (tx + .08, 1), (tx + .09, .95))]).outward((tx, 1.05, 0)), "sh_green")
    c.add(W.xlathe([(.001, -.235), (.004, -.235), (.024, -.185), (.024, -.09), (.032, -.09), (.032, .09), (.020, .10), (.020, .15), (.001, .15)], 20).move((tx, cy, 0)), "sh_steel")
    c.add(rod((-.02, 1.17, 0), LATHE_HANDS["tailstock"], .0075, 9) + lathe([(.016, 0), (.016, .010), (.010, .014)], 12).move((-.02, 1.180, 0)), "sh_steel")
    c.add(sphere(.019, 14, 10).move(LATHE_HANDS["tailstock"]), "sh_red")
    S.node("tail_wheel", (.150, cy, 0), parent="tailstock")
    c = At(S, node="tail_wheel")
    c.add(handwheel(.072, .009, 4, 0).move(rot=(0, 90, 0)) + rod((0, .055, 0), (.025, .055, 0), .007, 8), "sh_steel")
    c.add(rod((.022, .055, 0), (.068, .055, 0), .0115, 10), "sh_wood")
    # brass shavings: curls and chips in the tray, on the bed and under the tool, some on the floor
    r = np.random.default_rng(12)
    curls = [helix(.011, 4, .012, .006, n=30), helix(.016, 3, .016, .008, n=26), helix(.008, 6, .009, .005, n=34)]
    for k, c in enumerate(curls):
        n = 34
        at = np.c_[x + sx + r.normal(-.10, .20, n), np.where(r.random(n) < .85, .722 + r.uniform(0, .035, n), .925), z + r.normal(.05, .12, n)]
        at[:, 2] = np.clip(at[:, 2], z - .27, z + .27)
        S.scatter(c, "sh_shaving", at, rot=np.c_[r.uniform(-30, 30, n), r.uniform(0, 360, n), r.uniform(-30, 30, n)], scale=r.uniform(.8, 1.7, n), shadow=False)
        n = 10
        S.scatter(c, "sh_shaving", np.c_[x + r.normal(-.1, .35, n), np.full(n, .012), z + .45 + r.uniform(0, .4, n)], rot=np.c_[r.uniform(-20, 20, n), r.uniform(0, 360, n), np.zeros(n)], scale=r.uniform(.8, 1.5, n), shadow=False)
    n = 420
    S.scatter(box(.007, .0015, .004, 0), "sh_shaving", np.c_[x + sx + r.normal(-.06, .20, n), np.full(n, .7135) + r.uniform(0, .004, n), z + np.clip(r.normal(.05, .11, n), -.28, .28)], rot=np.c_[np.zeros(n), r.uniform(0, 360, n), r.uniform(-20, 20, n)], scale=r.uniform(.6, 1.8, n), shadow=False)
    # lamp on an arm behind the headstock, an oil pot that drips, a tin of finished thimbles
    lamp = _lampost(S, g, (-.38, .712, -.235), (.32, .74), 14, 1.7)
    q = g.sub((.40, .918, .0))
    q.add(lathe([(.001, 0), (.05, 0), (.052, .006), (.052, .05), (.048, .052), (.046, .01), (.001, .01)], 20), "sh_tin")
    th = lathe([(.0165, 0), (.018, .002), (.016, .004), (.013, .026), (.009, .031), (.004, .032)], 16)
    q.add(many(th, [((-.02, .012, .015), (0, 0, 70), 1.0), ((.018, .012, -.012), (20, 40, 0), 1.0), ((.012, .030, .018), (80, 0, 20), 1.0)]), "sh_brass")
    S.spot("lathe", (THIMBLE[0] + .12, 0, z + .62), 180)
    S.spot("lathe_back", (THIMBLE[0] + .12, 0, z - .62), 0)
    return lamp


def _drawing(S):
    """the drawing board: a tilting board on an iron stand, the big drawing in a solid frame, a T-square, pencils, a set square, a stool"""
    g = At(S, (-6.05, 0, 2.05), 58)
    g.add(J([strut((s * .52, 0, -.36), (s * .52, 0, .36), .07, .07, .01) for s in (-1, 1)] + [strut((s * .52, .06, 0), (s * .52, 1.05, 0), .075, .055, .01) for s in (-1, 1)] + [strut((-.52, .32, 0), (.52, .32, 0), .06, .05, .008)]), "sh_woodd")
    g.add(J([W.xlathe([(.001, -.05), (.05, -.05), (.05, .05), (.001, .05)], 16).move((s * .565, 1.05, 0)) for s in (-1, 1)]), "sh_iron")
    t = -24.0
    P = lambda m: m.move(rot=(t, 0, 0)).move((0, 1.30, .02))
    w, h = 1.72, 1.20
    g.add(P(box(w + .16, h + .16, .045, .008, False)), "sh_wood")
    g.add(P(face_z(w, h, .026)), "sh_draw")
    fr = [box(w + .17, .055, .05, .008, False).move((0, s * (h / 2 + .045), .02)) for s in (-1, 1)] + [box(.055, h + .05, .05, .008, False).move((s * (w / 2 + .045), 0, .02)) for s in (-1, 1)]
    g.add(P(J(fr)), "sh_woodd")
    g.add(P(J([W.zlathe([(.014, .024), (.014, .030), (.006, .034), (.001, .034)], 12).move((sx * (w / 2 - .035), sy * (h / 2 - .035), 0)) for sx in (-1, 1) for sy in (-1, 1)])), "sh_brass")
    g.add(P(J([bx(-.86, .72, -.595, -.560, .028, .034, .002), bx(-.90, -.84, -.70, -.46, .024, .046, .004)])), "sh_wood")                          # T-square
    tri = F.holed([(0, 0), (.19, 0), (0, .19)], [[(.028, .028), (.11, .028), (.028, .11)]], .005)
    g.add(P(tri.move((-.835, -.555, .032))), "sh_yellow")
    g.add(P(bx(-.70, .70, -.745, -.715, .02, .11, .005)), "sh_wood")
    g.add(P(J([rod((-.30 + .10 * k, -.708, .05), (-.16 + .10 * k, -.708, .058), .0055, 6) for k in range(3)])), "sh_pencil")
    g.add(P(box(.05, .018, .03, .004).move((.32, -.714, .06))), "sh_red")
    q = g.sub((.15, 0, .95), 20)                                  # a round stool
    q.add(lathe([(.001, .66), (.17, .66), (.18, .672), (.18, .69), (.16, .705), (.001, .708)], 26), "sh_wood")
    q.add(J([rod((math.cos(a) * .10, .665, math.sin(a) * .10), (math.cos(a) * .20, 0, math.sin(a) * .20), .016, 9) for a in np.arange(4) * PI / 2 + .6]) + W.torus(.165, .009, 28, 6).move(rot=(90, 0, 0)).move((0, .24, 0)), "sh_woodd")
    q = g.sub((.98, 0, .05), 0)                                   # rolled drawings in a tall basket
    q.add(lathe([(.14, 0), (.16, .02), (.18, .46), (.19, .48), (.175, .48), (.15, .04), (.001, .03)], 20), "sh_sack")
    for k in range(6):
        a = k * 1.05
        q.add(tube([(math.cos(a) * .07, .05, math.sin(a) * .07), (math.cos(a) * .13, .78 + .06 * (k % 3), math.sin(a) * .13)], .028, 12), "sh_paper")
        q.add(cyl(.020, .003, None, 12).move((math.cos(a) * .1305, .781 + .06 * (k % 3), math.sin(a) * .1305)), "sh_dark", shadow=False)
    S.spot("drawing", g.world((-.62, 0, .72)), 58 + 180)
    S.spot("stool", g.world((.15, 0, .95)), 58 + 180)             # seat .71 high, faces the drawing


# ---------------------------------------------------------------- the makers' gadget
def _gadget(S):
    """the better part of the engine makers on its steel trolley: a brass drum full of valves, dials and pipes. Parts: trolley (rolls), gadget (lifted off), gadget_dial (needle), gadget_pop (lid with a spring that flies open)"""
    S.node("trolley", TROLLEY, (0, 0, 0))
    A = lambda m, mt, **k: S.add(m, mt, node="trolley", **k)
    A(J([bx(-.46, .46, y, y + .022, -.32, .32, .005) for y in (.20, .70)] + [bx(-.46, .46, y, y + .05, s * .32 - .008, s * .32 + .008, .003) for y in (.20, .70) for s in (-1, 1)] + [bx(s * .46 - .008, s * .46 + .008, y, y + .05, -.32, .32, .003) for y in (.20, .70) for s in (-1, 1)]), "sh_blue")
    A(J([box(.040, .62, .040, .006).move((sx * .43, .14, sz * .29)) for sx in (-1, 1) for sz in (-1, 1)]), "sh_steelwork")
    A(bend([(.45, .72, -.27), (.60, .90, -.27), (.62, .95, -.20), (.62, .95, .20), (.60, .90, .27), (.45, .72, .27)], .015, 6, 10), "sh_steel")
    for sx in (-1, 1):
        for sz in (-1, 1):
            A(W.zlathe([(.001, -.022), (.052, -.022), (.062, -.014), (.062, .014), (.052, .022), (.001, .022)], 20).move((sx * .43, .062, sz * .29)), "sh_rubber")
            A(J([bx(sx * .43 - .014, sx * .43 + .014, .055, .15, sz * .29 + q * .032 - .003, sz * .29 + q * .032 + .003, .001) for q in (-1, 1)]), "sh_steel")
    A(J([box(.34, .135, .30, .012).move((-.20, .222, 0)), box(.348, .062, .308, .012).move((-.20, .360, 0))]), "sh_redc")
    A(J([box(.05, .05, .012, .003).move((-.20 + d, .335, .156)) for d in (-.09, .09)]), "sh_brass")
    A(bend([(-.28, .42, 0), (-.26, .475, 0), (-.14, .475, 0), (-.12, .42, 0)], .008, 5), "sh_steel")
    A(J([_h.move((.20 + .06 * k, .235, -.10 + .07 * k), (90, 0, 90)) for k, _h in enumerate((_spanner(.26)[0][0], _spanner(.22)[0][0]))]), "sh_steel")
    # ---- the gadget: origin under the middle of its base plate; four legs reach .125 below
    S.node("gadget", gadget_pose(0)["gadget"]["pos"], (0, 0, 0))
    G = lambda m, mt, **k: S.add(m, mt, node="gadget", **k)
    G(bx(-.35, .35, 0, .024, -.225, .225, .006), "sh_steel")
    G(bolts([(sx * .32, .030, sz * .195) for sx in (-1, 1) for sz in (-1, 1)], "y", .015), "sh_brass")
    G(J([lathe([(.036, -.125), (.036, -.110), (.018, -.100), (.018, 0)], 16).move((sx * .16, 0, sz * .15)) for sx in (-1, 1) for sz in (-1, 1)]), "sh_steel")
    # the lying drum, with bands, end covers and a round window
    c = np.array([-.02, .215, -.02])
    G(W.xlathe([(.001, -.265), (.095, -.262), (.135, -.245), (.150, -.215), (.150, .215), (.135, .245), (.095, .262), (.001, .265)], 40).move(c), "sh_brass")
    G(J([W.xlathe([(.150, q - .014), (.158, q - .011), (.158, q + .011), (.150, q + .014)], 40).move(c) for q in (-.17, .0, .17)]), "sh_copper")
    G(many(H.DOME, [((c[0] + q, c[1] + math.sin(a) * .157, c[2] + math.cos(a) * .157), (90 - math.degrees(a), 0, 0), .0085) for q in (-.17, 0, .17) for a in np.arange(18) * PI / 9]), "sh_steel")
    for s in (-1, 1):
        G(bolts([(c[0] + s * .250, c[1] + math.cos(t) * .108, c[2] + math.sin(t) * .108) for t in np.arange(10) * PI / 5], "x" if s > 0 else "-x", .011), "sh_steel")
        G(bx(c[0] + s * .15 - .02, c[0] + s * .15 + .02, .02, .10, -.15, .11, .006), "sh_steel")
    # front: three dials (the middle one moves), red valve wheels, a row of levers
    for k, (x, y, r) in enumerate(((-.20, .225, .066), (-.02, .235, .088), (.165, .225, .066))):
        z = .150
        G(W.zlathe([(r * .7, -.05), (r * .7, .0), (r + .012, .0), (r + .014, .016), (r + .004, .024), (r - .003, .014)], 30).move((x, y, z)), "sh_steel" if k == 1 else "sh_copper")
        G(disc_z(r, .010, 30).move((x, y, z)), "sh_dial%d" % ((k + 1) % 3))
        nd = extrude([(-.006, -r * .3), (.006, -r * .3), (.002, r * .82), (-.002, r * .82)], .004)
        if k == 1:
            S.node("gadget_dial", (x, y, z + .017), (0, 0, 20), parent="gadget")
            S.add(nd, "sh_red", node="gadget_dial")
            S.add(W.zlathe([(.012, -.004), (.012, .005), (.001, .007)], 12), "sh_brass", node="gadget_dial")
        else:
            G(nd.move(rot=(0, 0, 70 - 60 * k)).move((x, y, z + .017)), "sh_black")
    for x, y, z, r in ((-.28, .085, .20, .048), (.27, .095, .20, .055), (.06, .075, .205, .042)):
        G(rod((x, y, z - .10), (x, y, z), .012, 10) + W.zlathe([(.024, -.07), (.024, -.04), (.018, -.035)], 6).move((x, y, z)), "sh_brass")
        G(handwheel(r, .0075, 5, 0).move((x, y, z)), "sh_red")
    for k in range(4):
        x = -.17 + .055 * k
        G(rod((x, .055, .19), (x, .055 + .075, .205 + .012 * (k % 2)), .005, 7), "sh_steel")
        G(sphere(.0125, 10, 7).move((x, .137, .207 + .012 * (k % 2))), ("sh_yellow", "sh_red", "sh_cream", "sh_navy")[k])
    G(bx(-.20, .02, .024, .062, .165, .215, .005), "sh_black")
    # on top: a glass dome with a coil in it, a safety valve, two horns and a tangle of copper pipes
    a = np.linspace(0, 5 * 2 * PI, 90)
    G(lathe([(.074, 0), (.074, .018), (.064, .022), (.064, .030)], 28).move((-.20, .358, -.02)), "sh_steel")
    G(lathe([(.060, 0), (.060, .080), (.050, .112), (.028, .130), (.001, .135)], 26).move((-.20, .382, -.02)), "sh_jar", shadow=False)
    G(tube(np.c_[-.20 + np.cos(a) * .034, .392 + a / a[-1] * .085, -.02 + np.sin(a) * .034], .0055, 6), "sh_copper")
    G(sphere(.014, 10, 8).move((-.20, .492, -.02)), "sh_bulb", shadow=False)
    G(lathe([(.030, 0), (.030, .05), (.022, .055), (.022, .10), (.034, .104), (.034, .118), (.012, .126), (.012, .15), (.001, .152)], 18).move((.215, .345, -.06)), "sh_brass")
    for s in (-1, 1):
        G(bend([(.10 + s * .03, .35, -.10), (.10 + s * .04, .46, -.12), (.10 + s * .08, .52, -.09)], .011, 6, 9), "sh_brass")
        G(ML.along(W.xlathe([(.011, 0), (.016, .02), (.034, .045), (.038, .050), (.030, .046), (.010, .01)], 20), (.10 + s * .08, .52, -.09), (s * .8, .55, .35)), "sh_brass")
    for q in ([(-.30, .02, -.17), (-.36, .12, -.19), (-.33, .32, -.18), (-.20, .40, -.16), (-.05, .37, -.12)], [(.30, .03, -.17), (.36, .14, -.17), (.345, .30, -.14), (.26, .40, -.10), (.215, .40, -.07)],
              [(.28, .20, .02), (.345, .22, .06), (.335, .10, .15), (.27, .095, .12)], [(-.30, .20, .0), (-.35, .26, .06), (-.325, .36, .10), (-.21, .372, .055)], [(.0, .36, .06), (.05, .41, .09), (.14, .38, .08), (.17, .30, .10)],
              [(-.13, .30, .12), (-.10, .36, .15), (.02, .365, .13), (.05, .33, .10)]):
        G(bend(q, .0105, 7, 9), "sh_copper")
        for p, d in ((q[0], np.array(q[1]) - q[0]), (q[-1], np.array(q[-2]) - q[-1])):
            G(ML.along(ML.hexunion(.018, .032), p, d), "sh_brass")
    # the lid that fails: a round cover on a hinge with a strong spring under it
    h = (.045, .368, -.075)
    G(lathe([(.056, -.02), (.056, .014), (.046, .016), (.046, -.01)], 26).move((h[0], h[1] - .010, h[2] + .066)) + bx(h[0] - .03, h[0] + .03, h[1] - .012, h[1] + .006, h[2] - .014, h[2] + .010, .002), "sh_steel")
    G(cyl(.045, .004, None, 22).move((h[0], h[1] - .012, h[2] + .066)), "sh_dark")
    S.node("gadget_pop", h, (0, 0, 0), parent="gadget")
    Q = lambda m, mt: S.add(m, mt, node="gadget_pop")
    Q(lathe([(.001, .004), (.060, .004), (.063, .008), (.063, .018), (.052, .026), (.020, .032), (.016, .046), (.020, .052), (.001, .058)], 26).move((0, 0, .066)), "sh_red")
    Q(bx(-.022, .022, .004, .016, -.006, .03, .002) + cyl(.007, .06, None, 10).move((0, -.03, 0)).move(rot=(0, 0, 90)).move((0, .006, 0)), "sh_steel")
    S.node("gadget_spring", (h[0], h[1] - .008, h[2] + .066), (0, 0, 0), parent="gadget", scale=(1, .12, 1))
    b = np.linspace(0, 6 * 2 * PI, 96)
    S.add(tube(np.c_[np.cos(b) * .030, b / b[-1] * .20, np.sin(b) * .030], .0045, 6), "sh_steel", node="gadget_spring")
    x, z = TROLLEY[0], TROLLEY[2]
    S.spot("trolley_l", (x - .82, 0, z + .18), 0)
    S.spot("trolley_r", (x + .98, 0, z + .12), 0)


# ---------------------------------------------------------------- the rest of the shed
def _big(tool, k=1.25):
    return [(m.move(scale=k), mt) for m, mt in tool]


def _lay(tool, at, yaw=0.0, k=1.25):
    """a tool lying down, its head at `at`, its tail to +x, turned by yaw"""
    return [(m.move(scale=k).move(rot=(0, 0, 90)).move(rot=(-90, 0, 0)).move(at, (0, yaw, 0)), mt) for m, mt in tool]


def _bag():
    """the open leather bag: list of (mesh, material), origin in the middle of its bottom"""
    P = []
    A = lambda m, mt: P.append((m, mt))
    n, a = 36, np.linspace(0, 2 * PI, 36, endpoint=False)
    f = lambda q, p: np.sign(q) * np.abs(q) ** (2 / p)
    ring = lambda w, d, y, p=4.5: np.c_[w * f(np.cos(a), p), np.full(n, y) + .008 * np.sin(a * 3 + y * 20), d * f(np.sin(a), p)]
    prof = [(.255, .135, .002), (.285, .160, .022), (.292, .166, .09), (.282, .150, .17), (.262, .128, .225)]
    A(loft([ring(*q) for q in prof], caps=False).outward((0, .1, 0)), "sh_leather")
    m = loft([ring(q[0] - .012, q[1] - .012, q[2]) for q in prof], caps=False).outward((0, .1, 0))
    A(Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_hat")
    A(extrude(ring(.26, .14, 0)[:, [0, 2]], .006).move(rot=(-90, 0, 0)).move((0, .045, 0)), "sh_hat")
    top = ring(.256, .122, .226)
    A(tube(np.vstack([top, top[:2]]), .0085, 7, False), "sh_leather")
    for s in (-1, 1):                                             # straps, buckles, corner caps
        A(J([bx(s * .15 - .017, s * .15 + .017, .01, .20, .158, .172, .003), bx(s * .15 - .017, s * .15 + .017, .01, .21, -.172, -.158, .003)]), "sh_hat")
        A(F.holed(F.rect(s * .15 - .026, s * .15 + .026, .115, .165), [F.rect(s * .15 - .017, s * .15 + .017, .124, .156)], .006).move((0, 0, .177)), "sh_brass")
    A(bend([(-.09, .215, .130), (-.085, .16, .185), (0, .125, .200), (.085, .16, .185), (.09, .215, .130)], .010, 6, 9), "sh_hat")
    return P


def _bag_tools():
    """the big tools that look out of the bag, and a rolled red cloth"""
    P = []
    for tool, at, rot in ((_big(_spanner(.30, .027), 1.2), (-.185, .41, .035), (7, 0, 12)), (_big(_hammer(.29), 1.35), (.030, .425, .010), (3, 12, -5)), (_big(_driver(.26), 1.45), (.125, .430, .040), (5, 0, -7)),
                          (_big(_driver(.24, "sh_yellow"), 1.45), (-.095, .405, .050), (6, 0, 5)), (_big(_pliers(.21), 1.2), (.205, .365, -.020), (-4, -10, -13)), (_big(_file(.26), 1.3), (-.060, .435, -.060), (-7, 0, 3))):
        P += [(m.move(at, rot), mt) for m, mt in tool]
    return P + [(tube([(-.22, .20, -.075), (.20, .245, -.07)], .030, 12), "sh_red")]


def _bag_lid():
    """the bag's lid in the metres of its hinge, lying shut"""
    P = []
    c = W.crv([(0, 0, 0), (0, .046, .050), (0, .064, .140), (0, .046, .228), (0, .004, .274), (0, -.052, .286)], 5)        # its curve when shut
    n = len(c)
    V = lambda off, w: np.stack([np.c_[np.full(n, x), c[:, 1] + off, c[:, 2]] for x in np.linspace(-w, w, 8)])
    up = sheet(V(.006, .268))
    P.append((up if up.n[:, 1].mean() > 0 else Mesh(up.v, up.i[:, ::-1], -up.n, up.uv), "sh_leather"))
    lo = sheet(V(-.003, .268))
    P.append((lo if lo.n[:, 1].mean() < 0 else Mesh(lo.v, lo.i[:, ::-1], -lo.n, lo.uv), "sh_hat"))
    e = np.vstack([np.c_[np.full(n, -.268), c[:, 1] + .0015, c[:, 2]], np.c_[np.full(n, .268), c[::-1, 1] + .0015, c[::-1, 2]], [[-.268, .0015, 0]]])
    P.append((tube(e, .0065, 6), "sh_leather"))
    for sx in (-.15, .15):                                        # two straps over the lid, their ends reach the buckles
        k = c + [sx, 0, 0]
        P.append((W.sweep(np.vstack([k[2:], k[-1] + [0, -.055, .004]]) + [0, .009, 0], [(-.015, -.002), (.015, -.002), (.015, .002), (-.015, .002)]), "sh_hat"))
    return P


def _toolbag(S):
    """a leather tool bag on a crate: `toolbag` with its tools `toolbag_tools` and its lid `toolbag_flap`; `toolbag_open`, the same bag wide open as one part (hidden); a roll with big tools; `spanner`, a big spanner for a hand (hidden)"""
    R = H.Rig()
    H._crate(R, CRATE, 1.0, .50, .78, -6, "sh_crate")
    _battens(R)
    W.put(S, R, (0, 0, 0), 0, None)
    at, hinge = (BAG[0], .504, BAG[2]), (0, .226, -.132)
    S.node("toolbag", at, (0, -6, 0))
    S.node("toolbag_tools", (0, 0, 0), (0, 0, 0), parent="toolbag")                                                      # scale .001 when the bag is shut
    S.node("toolbag_flap", hinge, (FLAP_OPEN, 0, 0), parent="toolbag")                                      # rot x: 0 = shut over the bag, FLAP_OPEN = laid back
    S.node("toolbag_open", at, (0, -6, 0), scale=.001)
    body, tools, lid = _bag(), _bag_tools(), _bag_lid()
    for part, ps in (("toolbag", body), ("toolbag_tools", tools), ("toolbag_flap", lid), ("toolbag_open", body + tools + [(m.move(hinge, (FLAP_OPEN, 0, 0)), mt) for m, mt in lid])):
        for m, mt in ps:
            S.add(m, mt, node=part)
    # the big spanner: its grip lies at its own zero, the jaw points up
    S.node("spanner", SPANNER, (0, 0, 0), scale=.001)
    for m, mt in _spanner(.34, .031):
        S.add(m.move((0, .205, 0), scale=(1, 1, 1.35)), mt, node="spanner")
    # a tool roll spread out in front of the bag, big tools on it
    g = At(S, (CRATE[0], .504, CRATE[2]), -6)
    g.add(bx(-.47, .40, 0, .008, .108, .374, .003), "sh_sack")
    g.add(tube([(.425, .030, .108), (.425, .030, .374)], .030, 16), "sh_sack")                                       # its rolled end
    g.add(J([bx(-.47, .40, .008, .011, z - .004, z + .004, .001) for z in (.122, .360)]), "sh_hat", shadow=False)       # the seams
    for tool in (_lay(_spanner(.28, .025), (-.425, .018, .170), -3, 1.2), _lay(_driver(.25), (.005, .031, .152), 3, 1.4), _lay(_driver(.22, "sh_yellow"), (.030, .031, .214), -4, 1.4),
                 _lay(_hammer(.27), (-.350, .040, .300), 2, 1.3), _lay(_pliers(.22), (.075, .020, .308), -5, 1.2)):
        for m, mt in tool:
            g.add(m, mt)
    S.spot("bag", (BAG[0] + .10, 0, BAG[2] + .85), 180)


def _stove(S):
    """a round coal stove with glowing slots, its pipe through the roof, a coal scuttle, a kettle, a cat in a basket, an old armchair of wood"""
    g = At(S, STOVE, -38)
    g.add(bx(-.62, .62, 0, .03, -.55, .62, .008), "sh_brick")
    g.add(J([rod((math.cos(a) * .23, .20, math.sin(a) * .23), (math.cos(a) * .29, .03, math.sin(a) * .29), .022, 10) for a in np.arange(4) * PI / 2 + PI / 4]), "sh_iron")
    g.add(lathe([(.001, .18), (.24, .18), (.27, .20), (.27, .26), (.245, .28), (.26, .42), (.275, .60), (.262, .80), (.245, .92), (.285, .94), (.285, .975), (.24, .985), (.24, 1.0), (.001, 1.0)], 34), "sh_iron")
    g.add(J([lathe([(r, y - .010), (r + .012, y - .008), (r + .012, y + .008), (r, y + .010)], 34) for r, y in ((.247, .30), (.276, .60), (.250, .90))]), "sh_steeld")
    g.add(F.holed(W.rpoly([(-.13, .43), (.13, .43), (.13, .66), (-.13, .66)], .05, 5), [W.rpoly([(-.09, y), (.09, y), (.09, y + .022), (-.09, y + .022)], .008, 2) for y in (.475, .525, .575, .62)], .03).move((0, 0, .276)), "sh_steeld")
    g.add(face_z(.22, .20, .262).move((0, .555, 0)), "sh_ember", shadow=False)
    g.add(rod((.10, .54, .29), (.10, .54, .34), .010, 8) + rod((.07, .54, .335), (.16, .54, .335), .009, 8), "sh_brass")
    k = (RIDGE - EAVE) / X1
    w = g.world((0, 0, -.12))
    y1 = RIDGE - k * abs(w[0]) + .3
    g.add(cyl(.075, y1 - .98, None, 20).move((0, .98, -.12)), "sh_iron")
    g.add(J([lathe([(.075, y - .02), (.084, y - .016), (.084, y + .016), (.075, y + .02)], 20).move((0, 0, -.12)) for y in np.arange(1.5, y1, .85)]), "sh_steeld")
    # kettle
    q = g.sub((.07, 1.0, .08), 30)
    q.add(lathe([(.001, 0), (.092, 0), (.100, .012), (.098, .06), (.070, .105), (.040, .118), (.038, .126), (.012, .134), (.012, .148), (.001, .152)], 24), "sh_enamel")
    q.add(tube(W.crv([(.085, .045, 0), (.135, .075, 0), (.150, .120, 0)], 5), np.linspace(.018, .010, 11), 9), "sh_enamel")
    q.add(bend([(-.07, .10, 0), (-.05, .185, 0), (.05, .185, 0), (.07, .10, 0)], .007, 6), "sh_steel")
    # scuttle with coal
    q = g.sub((-.78, 0, .18), 20)
    q.add(lathe([(.001, .02), (.11, .02), (.12, .0), (.15, .20), (.175, .30), (.182, .305), (.165, .30), (.115, .03)], 22), "sh_black")
    q.add(bend([(-.17, .29, 0), (-.13, .44, 0), (.13, .44, 0), (.17, .29, 0)], .008, 6), "sh_steel")
    r = np.random.default_rng(8)
    q.add(many(sphere(.045, 6, 4, .8).flat(), [((r.normal(0, .06), .25 + r.uniform(0, .07), r.normal(0, .06)), tuple(r.uniform(0, 360, 3)), r.uniform(.6, 1.1)) for _ in range(26)]), "sh_coal")
    # basket with a sleeping cat
    q = g.sub((-.34, 0, 1.02), 35)
    for j in range(6):
        t = np.linspace(0, 2 * PI, 49)
        q.add(tube(np.c_[np.cos(t) * (.27 + .012 * j), .02 + .030 * j + .006 * np.sin(t * 12 + j * PI), np.sin(t) * (.21 + .012 * j)], .017, 7, False), "sh_crate")
    q.add(cyl(.26, .05, None, 24).move((0, .01, 0), scale=(1, 1, .78)), "sh_red")
    t = np.linspace(0, 1.55 * PI, 22)
    body = np.c_[np.cos(t) * .125, .115 + .012 * np.sin(t), np.sin(t) * .095]
    q.add(tube(body, .062 * (1 - .55 * np.clip((t / t[-1] - .72) / .28, 0, 1)) * np.clip(t / t[-1] * 7 + .45, 0, 1), 14), "sh_cat")
    q.add(H.pebble(.115, .095, .105, 2.3, 18, 10).move((.115, .165, -.045)), "sh_cat")
    q.add(J([extrude([(-.020, 0), (.020, 0), (0, .038)], .010).move((.115 + s * .034, .203, -.045), (0, 20, -s * 10)) for s in (-1, 1)]), "sh_cat")
    q.add(H.pebble(.045, .032, .03, 2.2, 12, 8).move((.120, .150, .008)), "sh_catl")
    t = np.linspace(-.6, 1.2 * PI, 18)
    q.add(tube(np.c_[np.cos(t) * .185, np.full(18, .125), np.sin(t) * .150], np.linspace(.022, .013, 18), 9), "sh_cat")
    # a wooden chair with a jacket over it
    q = g.sub((.92, 0, .72), -150)
    _chair(q)
    S.spot("chair", q.at, q.yaw)                                  # seat .475 high


def _chair(g, coat="sh_tweed"):
    g.add(box(.44, .035, .42, .012).move((0, .44, 0)), "sh_wood")
    g.add(J([rod((sx * .19, 0, sz * .18), (sx * .175, .45 if sz > 0 else .95, sz * .165 - (.05 if sz < 0 else 0)), .018, 9) for sx in (-1, 1) for sz in (-1, 1)] + [rod((-.18, y, z), (.18, y, z), .010, 7) for y, z in ((.20, .17), (.16, -.17))] + [rod((sx * .185, .22, -.17), (sx * .185, .22, .17), .010, 7) for sx in (-1, 1)]), "sh_woodd")
    g.add(J([bx(-.19, .19, y, y + .07, -.232, -.212, .006) for y in (.62, .78, .92)]), "sh_wood")
    if coat:
        t = np.linspace(-1, 1, 15)
        R = []
        for z, y, w in ((-.13, .52, .21), (-.165, .74, .225), (-.200, .93, .20), (-.225, 1.005, .165), (-.255, .985, .17), (-.290, .74, .235), (-.300, .40, .25)):
            R.append(np.c_[t * w, y + .012 * np.sin(t * 7 + z * 40) - .03 * np.abs(t) ** 3, z + .010 * np.sin(t * 9 + y * 11)])
        m = sheet(np.array(R))
        g.add(H.twin(m), coat)


def _lockers(S):
    """four steel lockers, coats and caps on hooks, gas-mask bags"""
    g = At(S, (4.55, 0, ZB + .30))
    for k in range(4):
        x = -.72 + .48 * k
        g.add(bx(x - .235, x + .235, .10, 1.98, -.24, .22, .008), "sh_green")
        g.add(bx(x - .215, x + .215, .13, 1.95, .22, .238, .006), "sh_green")
        g.add(J([bx(x - .12, x + .12, y, y + .010, .238, .246, .002) for y in (1.62, 1.66, 1.70, 1.74)]), "sh_iron")
        g.add(bx(x + .14, x + .165, 1.05, 1.16, .238, .262, .004), "sh_brass")
        g.add(bx(x - .05, x + .05, 1.80, 1.85, .238, .243, .001), "sh_cream")
    g.add(bx(-.96, .96, 0, .10, -.22, .20, .006), "sh_black")
    r = np.random.default_rng(14)                                 # on top: a suitcase, boxes, a helmet
    g.add(bx(-.80, -.25, 1.98, 2.20, -.18, .16, .02), "sh_leather")
    g.add(J([bx(q - .012, q + .012, 1.98, 2.204, -.184, .164, .004) for q in (-.66, -.39)]), "sh_hat")
    g.add(lathe([(.165, 0), (.170, .006), (.150, .020), (.135, .070), (.090, .115), (.001, .130)], 26).move((.16, 1.98, 0)), "sh_iron")
    g.add(box(.36, .24, .30, .008).move((.62, 1.98, 0), (0, 8, 0)), "sh_crate")
    # coats on hooks
    c = At(S, (6.47, 0, ZB))
    c.add(box(1.62, .12, .03, .006).move((0, 1.78, .02)), "sh_woodd")
    for x, m, L, w in ((-.60, "sh_tweed", 1.10, .205), (0.0, "sh_navy", 1.20, .21), (.60, "sh_hat", .95, .20)):          # far enough apart that no sleeve touches the next coat
        c.add(bend([(x, 1.84, .035), (x, 1.83, .11), (x, 1.87, .13)], .007, 5), "sh_brass")
        t = np.linspace(0, 2 * PI, 30, endpoint=False)
        R = []
        for s, ww, dd in ((0, .03, .03), (.05, .12, .055), (.13, w * .92, .075), (.30, w * .95, .085), (.60, w * 1.0, .095), (.85, w * 1.06, .105), (1.0, w * 1.08, .105)):
            R.append(np.c_[x + np.cos(t) * ww * (1 + .05 * np.sin(t * 6)), np.full(30, 1.83 - s * L), .115 + np.sin(t) * dd * (1 + .16 * np.sin(t * 7 + s * 2))])
        c.add(loft(R).outward((x, 1.4, .115)), m)
        for s in (-1, 1):                                         # sleeves that come out of the shoulders, with cuffs, and a pocket flap
            c.add(tube(W.crv([(x + s * w * .60, 1.675, .122), (x + s * w * .93, 1.56, .135), (x + s * w * 1.02, 1.38, .150), (x + s * w * 1.03, 1.14, .165)], 5), np.r_[np.linspace(.034, .052, 5), np.linspace(.053, .044, 11)], 14), m)
            c.add(lathe([(.030, 0), (.047, .002), (.050, .010), (.049, .060), (.044, .064)], 16).move((x + s * w * 1.03, 1.135, .165)), m)
            c.add(box(.105, .038, .030, .006).move((x + s * .098, 1.10, .195), (0, s * 14, 0)), m)
        c.add(tube(np.c_[x + np.cos(t[:29] + PI / 2 + .12) * .060, 1.795 - .030 * np.clip(np.sin(t[:29] + PI / 2 + .12), 0, 1), .118 + np.sin(t[:29] + PI / 2 + .12) * .052], .019, 9), m)        # its collar
        c.add(J([W.zlathe([(.010, 0), (.010, .004), (.001, .005)], 8).move((x + .03, 1.62 - .14 * j, .206)) for j in range(4)]), "sh_brass")
    c.add(lathe([(.001, .075), (.09, .070), (.115, .045), (.118, .015), (.110, 0)][::-1], 24).move((0, 1.86, .12), (8, 0, 0)), "sh_navy")


def _wallthings(S):
    """clock, fire buckets, spare propeller blades, wall lamps and conduit, a rack with ladders, the bicycle, a broom"""
    # clock with moving hands
    c = (CLOCK[0], CLOCK[1], ZB)
    S.add(W.zlathe([(.36, 0), (.36, .08), (.335, .105), (.31, .105), (.30, .06)], 44), "sh_woodd", c)
    S.add(disc_z(.302, .058, 44), "sh_clock", c)
    for n, L, w, a in (("clock_hr", .16, .022, -75), ("clock_min", .25, .014, 60)):
        S.node(n, (c[0], c[1], c[2] + (.070 if n[-1] == "r" else .080)), (0, 0, a))
        S.add(extrude([(-w * .6, -.035), (w * .6, -.035), (w / 2, L * .7), (0, L), (-w / 2, L * .7)], .006), "sh_black", node=n)
    S.add(W.zlathe([(.018, .06), (.018, .092), (.001, .096)], 14), "sh_brass", c)
    # fire buckets on a red board
    g = At(S, (3.05, 0, ZB))
    g.add(box(1.0, .10, .04, .008).move((0, 1.62, .02)), "sh_red")
    for k in range(3):
        x = -.33 + .33 * k
        g.add(bend([(x, 1.67, .04), (x, 1.66, .10), (x, 1.70, .12)], .007, 5), "sh_steel")
        g.add(lathe([(.001, 0), (.085, 0), (.09, .006), (.125, .22), (.132, .224), (.132, .234), (.120, .232), (.082, .012)], 22).move((x, 1.31, .165)), "sh_red")
        a = np.linspace(0, PI, 11)
        g.add(tube(np.c_[x + np.cos(a) * .125, 1.535 + np.sin(a) * .16, np.full(11, .165) - .04 * np.sin(a)], .005, 6), "sh_steel")
        g.add(cyl(.114, .02, None, 20).move((x, 1.50, .165)), "sh_saw")
    # spare three-blade propeller and a single blade on the wall
    g = At(S, (X0, 0, -3.55), 90)
    a = np.linspace(0, 2 * PI, 16, endpoint=False)
    st = [(.06, .040, .040, 70), (.16, .045, .036, 66), (.30, .085, .026, 55), (.55, .105, .020, 42), (.80, .100, .015, 32), (.98, .082, .011, 26), (1.08, .050, .007, 24), (1.10, .012, .003, 24)]
    blade = loft([np.c_[np.cos(a) * c_ * math.cos(math.radians(tw - 24)) + np.sin(a) * t_ * math.sin(math.radians(tw - 24)), np.full(16, r_), -np.cos(a) * c_ * math.sin(math.radians(tw - 24)) + np.sin(a) * t_ * math.cos(math.radians(tw - 24))] for r_, c_, t_, tw in st]).outward((0, .5, 0))
    cut = blade.v[:, 1] > .955
    for k in range(3):
        m = blade.move(rot=(0, 0, 120 * k + 8)).move((0, 3.05, .16))
        hi = cut[m.i].all(1)
        g.add(Mesh(m.v, m.i[~hi], m.n, m.uv), "sh_black")
        g.add(Mesh(m.v, m.i[hi], m.n, m.uv), "sh_yellow")
    g.add(W.zlathe([(.001, .05), (.105, .05), (.115, .07), (.115, .22), (.08, .27), (.03, .30), (.001, .302)], 26).move((0, 3.05, 0)), "sh_steel")
    g.add(J([bx(-.35, .35, 2.98, 3.12, 0, .05, .008), bx(-.05, .05, 2.6, 3.5, 0, .045, .008)]), "sh_woodd")
    # two loose blades leaning in a rack on the right of the board
    g = At(S, (2.0, 0, ZB + .10))
    for k, x in enumerate((-.35, .05)):
        m = blade.move(scale=(1.25, 1.45, 1.25)).move(rot=(-9, 20 - 34 * k, 0)).move((x, .12, .32))
        q = np.r_[np.tile(cut, 1)]
        hi = q[m.i].all(1)
        g.add(Mesh(m.v, m.i[~hi], m.n, m.uv), "sh_black")
        g.add(Mesh(m.v, m.i[hi], m.n, m.uv), "sh_yellow")
        g.add(cyl(.062, .10, None, 20).move((x, .10, .32)), "sh_steel")
    g.add(J([bx(-.62, .32, .0, .10, .18, .46, .01), bx(-.62, .32, 1.30, 1.37, .0, .06, .008)]), "sh_woodd")
    # conduits with clips, switch boxes, wall lamps
    pipe = [[(X0 + .30, 4.40, ZB + .10), (X1 - .30, 4.40, ZB + .10)], [(3.32, 4.40, ZB + .10), (3.32, 1.70, ZB + .10)], [(-7.45, 4.40, ZB + .10), (-7.45, 1.30, ZB + .10)], [(X0 + .24, 4.40, ZB + .2), (X0 + .24, 4.40, 9.6)], [(X1 - .24, 4.42, -5.8), (X1 - .24, 4.42, 9.6)]]
    S.add(J([tube(p, .016, 8) for p in pipe]), "sh_steeld")
    S.add(J([bx(x - .07, x + .07, y - .10, y + .10, ZB + .01, ZB + .11, .01) for x, y in ((3.32, 1.62), (-7.45, 1.25))]), "sh_black")
    S.add(rod((3.32, 1.62, ZB + .11), (3.32, 1.68, ZB + .17), .008, 7), "sh_red")
    # bicycle against the left wall, ladder, broom, shovel
    W.mats(S)
    R = copy.copy(W.made(("small", "bicycle"), W._bicycle))      # the library's bicycle without the flowers in its basket
    R.p = [q for q in R.p if not (q[2] == "steer" and q[1] in ("wh_leaf_c", "wh_tail", "wh_yellow", "wh_ivory"))]
    W.put(S, R, (X0 + .42, 0, 5.9), 84, None, dict(PAINT=W.paintm(S, "#2f5d4a")))
    g = At(S, (X0 + .16, 0, 7.9), 90)
    g.add(J([strut((s * .20, .0, .42), (s * .20, 3.3, .06), .035, .07, .006) for s in (-1, 1)] + [rod((-.20, .28 + k * .30, .42 - (.28 + k * .30) * .109), (.20, .28 + k * .30, .42 - (.28 + k * .30) * .109), .014, 8) for k in range(10)]), "sh_crate")
    g = At(S, (X1 - .16, 0, -4.02), -90)
    for x, m in ((-.05, "sh_saw"), ):
        g.add(rod((x, .10, .30), (x + .05, 1.55, .06), .013, 9), "sh_wood")
        g.add(box(.36, .045, .07, .008).move((x, .10, .30)), "sh_woodd")
        g.add(J([box(.012, .10, .010, .001).move((x - .165 + .015 * j, .005, .28 + .013 * k)) for j in range(23) for k in range(4)]), m)


def _dress(S):
    """drums, crates, tyres, a tool chest on wheels, trestles with a cowling, sacks, steps: the lived-in layers in front and at the sides"""
    R = H.Rig()
    D = lambda x, z, m, y=0.0: H._drum(R, (x, y, z), m)
    for x, z, m in ((6.95, 5.35, "sh_red"), (7.25, 6.0, "sh_blue"), (6.55, 6.05, "sh_green"), (-2.45, 5.15, "sh_blue"), (-3.12, 5.45, "sh_red"), (-7.35, -2.6, "sh_green"), (7.35, -3.05, "sh_yellow")):
        D(x, z, m)
    C = lambda x, z, w, h, d, yaw, y=0.0, m="sh_crate": H._crate(R, (x, y, z), w, h, d, yaw, m)
    C(2.55, 5.35, .95, .62, .75, 14)
    C(2.62, 5.40, .62, .42, .52, -8, .624)
    C(3.55, 5.75, .85, .80, .80, -10)
    C(-4.35, 6.3, 1.2, .8, .9, 8)
    C(-4.45, 6.35, .8, .55, .7, -12, .804)
    C(-7.2, 4.05, .9, .7, .8, 4)
    C(5.6, 8.6, 1.3, .9, 1.0, 10)
    C(-1.0, 9.2, 1.2, .9, .9, -6)
    C(.45, 9.3, .8, .6, .8, 12)
    H._cask(R, (-6.55, 0, 7.6), .9, .29)
    for k, (y, dx) in enumerate(((.0, 0), (.20, .02), (.40, -.015))):                                                      # three small aircraft tyres in a pile, one leaning
        R.add(H._tyre(.36, .19, 0, .52, 30), "ha_tyre", (4.65 + dx, y + .10, 4.75), (90, 0, 0))
    R.add(H._tyre(.36, .19, 0, .52, 30), "ha_tyre", (4.18, .345, 4.95), (-14, 62, 0))
    _battens(R)
    W.put(S, R, (0, 0, 0), 0, None)
    # funnel and a jug on the near blue drum
    g = At(S, (-2.45, .86, 5.15), 20)
    g.add(lathe([(.012, 0), (.018, .09), (.11, .20), (.116, .20), (.116, .215), (.108, .213), (.014, .09)], 22).move((.06, -.01, .06)), "sh_tin")
    g.add(lathe([(.001, 0), (.075, 0), (.08, .01), (.075, .16), (.05, .20), (.052, .24), (.044, .238), (.046, .19), (.001, .15)], 22).move((-.11, 0, -.06)), "sh_tin")
    g.add(bend([(-.18, .16, -.06), (-.235, .15, -.06), (-.225, .06, -.06), (-.185, .04, -.06)], .008, 6), "sh_tin")
    # a lantern and gloves on the near crate
    g = At(S, (2.66, 1.05, 5.42), 0)
    g.add(lathe([(.001, 0), (.075, 0), (.08, .01), (.08, .045), (.055, .06), (.055, .07)], 20) + lathe([(.050, .19), (.06, .20), (.045, .235), (.03, .24), (.03, .262), (.001, .265)], 20), "sh_red")
    g.add(lathe([(.045, .07), (.055, .10), (.055, .15), (.045, .19)], 18), "sh_jar", shadow=False)
    g.add(lathe([(.001, .08), (.014, .095), (.016, .115), (.001, .15)], 10), "sh_bulb", shadow=False)
    g.add(bend([(-.075, .05, 0), (-.095, .20, 0), (-.04, .33, 0), (.04, .33, 0), (.095, .20, 0), (.075, .05, 0)], .005, 6) + J([rod((s * .062, .06, 0), (s * .058, .20, 0), .004, 6) for s in (-1, 1)]), "sh_steel")
    # red tool chest on wheels behind the engine
    g = At(S, (-1.05, 0, -2.35), 8)
    g.add(bx(-.44, .44, .16, .80, -.24, .24, .012), "sh_redc")
    for k in range(4):
        g.add(bx(-.41, .41, .19 + .15 * k, .325 + .15 * k, .24, .258, .005), "sh_redc")
        g.add(bx(-.30, .30, .295 + .15 * k, .310 + .15 * k, .258, .276, .003), "sh_steel")
    g.add(J([bx(-.45, .45, .80, .812, -.25, .25, .003)] + [bx(-.45, .45, .80, .85, s * .25 - .005, s * .25 + .005, .002) for s in (-1, 1)] + [bx(s * .45 - .005, s * .45 + .005, .80, .85, -.25, .25, .002) for s in (-1, 1)]), "sh_steeld")
    g.add(J([W.zlathe([(.001, -.02), (.07, -.02), (.08, -.012), (.08, .012), (.07, .02), (.001, .02)], 20).move((sx * .36, .08, sz * .20)) for sx in (-1, 1) for sz in (-1, 1)]), "sh_rubber")
    for t, at, rot in ((_hammer(.30), (-.20, .835, .02), (90, 0, 80)), (_spanner(.30, .024), (.12, .826, .10), (90, 0, 70)), (_spanner(.24, .020), (.10, .826, -.06), (90, 0, 95)), (_pliers(.20), (.34, .828, .08), (90, 0, 10))):
        for m, mt in t:
            g.add(m.move(at, rot), mt)
    q = g.sub((-.30, .812, -.12))
    q.add(lathe([(.001, 0), (.058, 0), (.060, .008), (.050, .060), (.026, .078), (.014, .086), (.010, .10)], 20) + tube([(0, .09, 0), (.045, .155, 0), (.10, .195, 0)], [.008, .0055, .003], 8), "sh_copper")
    # wooden steps: part `steps`, a stand of three treads for looking into the tilted porthole
    S.node("steps", (3.35, 0, -4.15), (0, -20, 0))
    P = lambda m, mt: S.add(m, mt, node="steps")
    for k in range(3):
        P(bx(-.34, .34, .235 * (k + 1), .235 * (k + 1) + .035, .40 - .27 * (k + 1), .40 - .27 * k + (.02 if k < 2 else .0), .006), "sh_wood")
    P(bx(-.34, .34, .705, .740, -.62, -.13, .006), "sh_wood")
    for s in (-1, 1):
        P(J([strut((s * .30, .02, .40), (s * .30, .70, -.20), .035, .10, .006), strut((s * .30, 0, -.58), (s * .30, .705, -.58), .05, .05, .006), strut((s * .30, .06, -.56), (s * .30, .30, .10), .03, .06, .006), rod((s * .32, .72, -.58), (s * .32, 1.45, -.58), .016, 9)]), "sh_woodd")
    P(rod((-.32, 1.45, -.58), (.32, 1.45, -.58), .016, 9), "sh_woodd")
    # sacks of sawdust by the door
    import props as PR
    mt = "sh_sack"
    for x, z, yaw, s in ((7.25, -2.2, 10, .55), ):
        PR.sack(S, (x, 0, z), yaw, s, 0, mt)
    # trestle table with a cowling panel
    g = At(S, (5.35, 0, -2.75), 12)
    g.add(box(1.7, .05, .7, .008).move((0, .74, 0)), "sh_wood")
    g.add(J([strut((sx * .65 + e * .16, 0, sz * .28), (sx * .65, .74, sz * .24), .05, .05, .006) for sx in (-1, 1) for sz in (-1, 1) for e in (-1, 1)]), "sh_woodd")
    t = np.linspace(.15 * PI, .85 * PI, 16)
    arc = np.c_[np.cos(t) * .35, .794 + (np.sin(t) - math.sin(.15 * PI)) * .35]
    m = sheet(np.stack([np.c_[np.full(16, x), arc[:, 1], arc[:, 0]] for x in (-.7, 0, .7)]))
    g.add(H.twin(m), "sh_blue")
    # cables: thick black leads from the gear to the wall box, a coil of hose
    S.add(bend([(.10, .09, -1.15), (.0, .02, -1.5), (-.4, .018, -2.0), (-1.6, .018, -3.1), (-2.6, .018, -4.6), (-2.75, .02, -5.8)], .016, 9, 8), "sh_rubber")
    S.add(bend([(1.50, .05, .88), (1.62, .020, 1.12), (2.0, .018, 1.9), (2.9, .018, 2.2), (3.6, .018, 3.4), (5.2, .018, 4.0), (7.6, .018, 4.1)], .014, 9, 8), "sh_rubber")
    a = np.linspace(0, 4 * 2 * PI, 120)
    S.add(tube(np.c_[3.1 + np.cos(a) * (.27 - .012 * np.sin(a * .3)), .03 + a / a[-1] * .075, -4.9 + np.sin(a) * .27], .020, 8), "sh_red")


def _front(S):
    """low things in front of the stand for wide views: engine parts taken off and laid on a sheet, a box of cotton waste, an oil jug, a small ladder stool"""
    g = At(S, (1.95, 0, 3.25), -14)
    n = 18
    X, Z = np.meshgrid(np.linspace(-.72, .72, n), np.linspace(-.44, .44, n), indexing="ij")
    P = np.stack([X + .02 * np.sin(Z * 9), .010 + .006 * np.abs(np.sin(X * 13 + 2 * np.sin(Z * 7))), Z + .02 * np.sin(X * 8)], 2)
    m = sheet(P)
    g.add(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), "sh_cloth")
    pis = lathe([(.060, .0), (.064, .004), (.064, .050), (.061, .051), (.061, .055), (.064, .056), (.064, .066), (.061, .067), (.061, .071), (.064, .072), (.064, .088), (.060, .092), (.001, .094)], 26)
    for k in range(4):                                            # four pistons in a row, two with their rods
        g.add(pis.move((-.54 + .19 * k, .016, -.24)), "be_alloy")
    for k in range(2):
        g.add(J([lathe([(.022, 0), (.040, 0), (.040, .026), (.022, .026), (.022, 0)], 22).move((x, .016, .02 + .15 * k)) for x in (-.56,)] + [lathe([(.014, 0), (.026, 0), (.026, .026), (.014, .026), (.014, 0)], 18).move((-.27, .016, .02 + .15 * k)), bx(-.53, -.29, .020, .038, .008 + .15 * k, .032 + .15 * k, .004)]), "sh_steel")
    g.add(J([rod((.02 + .055 * k, .022, .04), (.02 + .055 * k, .022, .20), .0055, 7) + cyl(.026, .006, None, 16).move((0, 0, 0), (90, 0, 0)).move((.02 + .055 * k, .024, .20)) for k in range(6)]), "sh_steel")
    g.add(J([W.torus(.062, .005, 26, 6).move(rot=(-90, 0, 0)).move((.44, .022 + .010 * k, -.20 + .012 * k)) for k in range(3)]), "sh_steeld")
    q = g.sub((.50, .014, .16), 30)                                # a carburettor flange with its studs
    q.add(F.holed(W.rpoly([(-.13, -.09), (.13, -.09), (.13, .09), (-.13, .09)], .03, 4), [[(math.cos(t) * .06, math.sin(t) * .06) for t in np.linspace(0, 2 * PI, 22, endpoint=False)]], .022).move(rot=(-90, 0, 0)).move((0, .011, 0)), "be_alloy")
    q.add(J([rod((sx * .105, .01, sz * .065), (sx * .105, .062, sz * .065), .007, 8) for sx in (-1, 1) for sz in (-1, 1)]), "sh_brass")
    g = At(S, (-1.30, 0, 3.75), 16)
    R = H.Rig()
    H._crate(R, (-1.30, 0, 3.75), .56, .34, .42, 16, "sh_crate")
    _battens(R)
    W.put(S, R, (0, 0, 0), 0, None)
    a = np.linspace(0, 2 * PI, 30, endpoint=False)
    heap = loft([np.c_[np.cos(a) * .22 * k * (1 + .10 * np.sin(5 * a + y * 30)), np.full(30, .335 + y) + .012 * np.sin(4 * a), np.sin(a) * .155 * k * (1 + .12 * np.cos(4 * a + y * 40))] for k, y in ((1, .0), (.93, .035), (.72, .07), (.40, .095), (.12, .102))])
    g.add(heap.outward((0, .36, 0)), "sh_cloth")
    q = g.sub((-.50, 0, .06), 0)
    q.add(lathe([(.001, 0), (.105, 0), (.112, .012), (.108, .22), (.070, .28), (.072, .33), (.062, .328), (.060, .29), (.001, .24)], 26), "sh_tin")
    q.add(bend([(-.10, .22, 0), (-.18, .20, 0), (-.17, .08, 0), (-.108, .05, 0)], .011, 6), "sh_tin")
    q.add(J([lathe([(.1085, y - .006), (.114, y), (.1085, y + .006)], 26) for y in (.06, .17)]), "sh_brass")


def _lamps(S, extra):
    """green enamel lamps on long rods, all lit"""
    spots = [(-2.6, 1.0), (2.6, 1.0), (.2, -1.8), (-5.35, -1.8), (4.6, -1.8), (-5.2, 3.8), (3.4, -4.6), (-1.9, -4.6), (.0, 6.6)]
    for x, z in spots:
        y = 3.72
        S.add(rod((x, y + .20, z), (x, EAVE, z), .010, 8), "sh_steeld")
        S.add(lathe([(.030, .22), (.042, .215), (.050, .155), (.30, .015), (.305, .0), (.292, .0), (.046, .140), (.001, .150)][::-1], 34).move((x, y, z)), "sh_enamel")
        S.add(lathe([(.001, .134), (.046, .128), (.281, .002)], 34).move((x, y, z)), "sh_white", shadow=False)
        S.add(sphere(.055, 16, 12, 1.15).move((x, y + .035, z)), "sh_bulb", shadow=False)
    lk = ("indoor", "dusk", "night", "grey", "stormy", "shop", "sunset", "morning")
    for x, z, k in ((-2.6, 1.0, 7.0), (2.6, 1.0, 7.0), (.2, -1.9, 7.5), (-5.2, -2.6, 6.5), (4.6, -3.4, 7.0), (-5.2, 3.8, 6.5), (.5, 5.6, 6.0)):
        S.lamp((x, 3.30, z), "#ffd39a", k, 8.0, lk)
    S.lamp((STOVE[0] - .5, .75, STOVE[2] + .7), "#ff8a3c", 2.6, 3.5, lk)
    del extra


def _beams(S):
    """soft shafts of daylight from the glass in the roof and the open door (part `beams`: scale 0 hides them), specks of dust in them"""
    S.node("beams", (0, 0, 0))
    d = -np.array(looks.sun_dir(looks.LOOKS["indoor"]))
    k = (RIDGE - EAVE) / X1
    r = np.random.default_rng(31)
    for x, z, w in ((3.1, -2.2, 1.1), (4.5, .2, 1.3), (3.3, 2.4, 1.0), (5.2, 3.5, 1.2), (4.9, -1.0, .9), (2.6, 5.0, 1.2)):
        y = RIDGE - k * x - .05
        t = y / -d[1]
        a = np.array([x, y, z])
        u = np.array([w / 2, -k * w / 2, 0]) * .9 + np.array([0, 0, .35])
        q = Mesh([a - u, a + u, a + u + d * t, a - u + d * t], [[0, 1, 2], [0, 2, 3]], uv=[[0, 1], [1, 1], [1, 0], [0, 0]])
        S.add(q, "sh_beam", node="beams", shadow=False)
    n = 150
    x, z, f = r.uniform(2.4, 6.0, n), r.uniform(-3.5, 5.0, n), r.uniform(.15, .9, n)
    y = RIDGE - k * x
    p = np.c_[x, y, z] + d[None] * (f * y / -d[1])[:, None]
    S.scatter(sphere(1, 8, 5), "sh_dust", p, scale=r.uniform(.0010, .0019, n), node="beams", shadow=False)


# ---------------------------------------------------------------- poses that fit together
def tilt_pose(t, level=True):
    """parts for the tilt t (0 = level, -55 = nose down as in a dive)"""
    out = {"rig": dict(rot=[0, 0, t]), "crank": dict(rot=[0, CRANK_YAW, round(TURN * t, 2)]), "crank_shaft": dict(rot=[round(-TURN * t, 2), 0, 0]), "pinion": dict(rot=[0, 0, round(-GEAR * t, 2)])}
    if level:
        out["engine_fuel"] = dict(rot=[0, 0, -t])
    return out


def fuel_up(t):
    """the fuel behind the porthole thrown to the top of its chamber"""
    return {"engine_fuel": dict(rot=[0, 0, 180 - t])}


def on_rig(p, t=0.0):
    """a point of the engine's own metres in the shed, at the tilt t"""
    return tuple(round(float(v), 4) for v in (trs(PIVOT, (0, 0, t)) @ [*p, 1.0])[:3])


def gadget_pose(where=0.0, t=0.0):
    """the gadget on its trolley (0), on the engine (1), or on the way (lifted between)"""
    a, b = np.array([TROLLEY[0], .722 + .125, TROLLEY[2]]), np.array(on_rig(GADGET_ON, t))
    p = a + (b - a) * where + [0, .55 * math.sin(PI * where), 0]
    return {"gadget": dict(pos=[round(float(v), 4) for v in p], rot=[0, 0, round(t * where, 2)])}


def pop_pose(o=0.0):
    """the gadget's lid: 0 = shut, 1 = thrown open with its spring sticking out"""
    return {"gadget_pop": dict(rot=[round(-112.0 * o, 2), 0, 0]), "gadget_spring": dict(scale=[1, round(.12 + .88 * o, 3), 1])}


def dial_pose(a=0.0, b=0.0, c=0.0):
    """needles of the three big dials: 0 = zero, .5 = good, 1 = red"""
    return {f"dial{k}": dict(rot=[0, 0, round(120 - 240 * v if v <= .5 else -200 * (v - .5), 2)]) for k, v in enumerate((a, b, c))}


def bag_pose(shut=0.0):
    """the tool bag: 0 = lying open with the tools in it, 1 = shut (the tools are hidden for the last part of the way)"""
    return {"toolbag_flap": dict(rot=[round(FLAP_OPEN * (1 - shut), 2), 0, 0]), "toolbag_tools": dict(scale=[1, 1, 1] if shut < .6 else [.001, .001, .001])}


def bag_swap(open_=True):
    """which bag is seen: True = `toolbag_open` (lid back, tools sticking out), False = the usual `toolbag`"""
    a, b = [1, 1, 1], [.001, .001, .001]
    return {"toolbag_open": dict(scale=a if open_ else b), "toolbag": dict(scale=b if open_ else a)}


def door_pose(o=1.0):
    """the two sliding doors: 0 = shut, 1 = open"""
    z0, z1, _ = DOOR
    w, m = (z1 - z0) / 2 + .06, (z0 + z1) / 2
    return {"door": dict(pos=[X1 - .20, 0, round((z0 + m) / 2 - w * o, 3)]), "door2": dict(pos=[X1 - .20, 0, round((z1 + m) / 2 + w * o, 3)])}


def rim(t=0.0, k=0.0, r=CRANK_R, out=0.0):
    """a point on the hand wheel's rim at the tilt t, k degrees round from the handle; out = metres towards the person"""
    a = math.radians(90 + k)
    M = trs(CRANK_AT[0], (0, CRANK_YAW, TURN * t))
    return tuple(round(float(v), 4) for v in (M @ [math.cos(a) * r, math.sin(a) * r, out, 1.0])[:3])


def handle(t=0.0):
    """the middle of the wooden handle at the tilt t"""
    return rim(t, 0.0, CRANK_R - .03, .10)


def _crank_at():
    d = QUAD_R + QUAD_R / GEAR
    gy = PIVOT[1] + math.sin(math.radians(PIN_A)) * d
    s, c = math.sin(math.radians(CRANK_YAW)), math.cos(math.radians(CRANK_YAW))
    return (CRANK[0] - .30 * s + .30 * s, gy, -.90 + .30 * c)


CRANK_AT = [_crank_at()]


def engineshed(S):
    """the whole place"""
    S.room = [X0 + .4, 34.0, .12, 5.6, ZB + .45, ZF - .3]
    mats(S)
    HV.backdrop(S, ("indoor",), 23, foot=16, tag="_nofog")
    _floor(S)
    _walls(S)
    _doors(S)
    _roof(S)
    _hoist(S)
    pts, c = _stand(S)
    CRANK_AT[0] = c
    _fuel(S)
    _board(S)
    l1 = _bench(S)
    l2 = _lathe(S)
    _drawing(S)
    _gadget(S)
    _toolbag(S)
    _stove(S)
    _lockers(S)
    _wallthings(S)
    _dress(S)
    _front(S)
    _lamps(S, (l1, l2))
    _beams(S)
    _outside(S)
    ax = (math.sin(math.radians(CRANK_YAW)), math.cos(math.radians(CRANK_YAW)))
    S.spot("crank", (c[0] + ax[0] * .52, 0, c[2] + ax[1] * .52), CRANK_YAW + 180)   # behind the wheel: faces the engine and a camera at +z
    S.spot("look_in", (-1.78, 0, .58), 90)                        # leans to the right, looks into the porthole from its side
    S.spot("look_in_r", (-.32, 0, 1.18), -90)
    S.spot("look_front", (-1.0, 0, 1.12), 180)
    S.spot("engine_front", (.55, 0, 1.55), 180)
    S.spot("engine_back", (.55, 0, -1.55), 0)
    S.spot("board", (BOARD[0] + .95, 0, BOARD[1] + .78), 200)
    S.spot("board_l", (BOARD[0] - .95, 0, BOARD[1] + .78), 160)
    S.spot("door", (7.2, 0, 1.1), -90)
    S.spot("door_out", (9.6, -.02, 1.1), -90)
    S.spot("bike", BIKE, 0)
    S.spot("stove", (5.75, 0, -4.0), 0)
    S.spot("middle", (2.0, 0, 2.6), 0)
    return pts
