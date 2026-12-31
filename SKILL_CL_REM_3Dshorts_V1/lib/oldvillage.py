"""An old mountain village in autumn: tiled halls, a pagoda, a white wall with a gate, bamboo, red maples, a paved road that bends at a
hillside, a valley. Everything is original and made by code. Own materials start with "ov_". The light list of all this is index_oldvillage.py.

PLACES (all three are the same village; looks day, morning, sunset, moonnight)
  mountainvillage   the village alone. Setting "with": any of ["rock", "house_frame", "cart" or "forges"]
  boulderbend       with a big rock on the road, a long bamboo lever, a loaded rice cart and a timber house being built
  forgesquare       with two open-air sword forges on the square, blades that bend and break, a straw post for a test cut
  The paved road comes from the village (-x) along z = 0, 6.2 m wide, reaches the bend at x = 0 and turns towards the viewer (+z). Behind the
  bend rises a steep bank with a brown scar; right of x = 5 the hillside drops into the valley (ground there: -.55 * (x - 5) ** 1.12).
  The village square is x -32.5 to -8.5, z -8 to 5.7. People stand at y = 0 (the road lies at .03). The camera stays inside x -27..24, z -9..40.
  Standing points: square, bend, barn (at the cart), site (at the house frame), forge1, forge2.

MOVING PARTS
  everywhere      fence   the length of rail at (4.7, 0, 0) that the rock can smash;  slip  carries people whose feet slide ("ride": "slip")
  rock            boulder turns on its lower right edge (rot z negative lifts its left side), child `rock` spins about its middle;
                  ropeband (child) = two turns of rope round it, shown at pos [0, 0, 0];  fulcrum the small stone;  pebble  a smaller one;
                  pole the bamboo on the small stone, far end to -x (rot z negative lifts it), children pole_end, seg_short and seg_long
                  (the two arms painted orange and blue, shown at [0, 0, 0]);  hang  carries a person on the pole's end;
                  bambooA  a loose pole to drag along;  arrow_up, arrow_dn  solid green arrows
  cart            cart with cart_w0, cart_w1: 102 degrees of rot z for each metre;  house_frame  beam and lever2
  forges          kat (a finished blade with a handle), hot (glowing), hotc (glowing, clay on its back), clayb (cold, clay on its back),
                  mac_h, mac_c (thick ones for a close-up, hot and cold): node NAME is where blade and handle meet, the blade runs to +x,
                  edge down; it is a chain of links NAME_1 .. NAME_12, each turned a little on rot z (bend_keys);
                  brk_a, brk_b (a blade in two halves), stub, glowbar (the hot core inside a thick blade), arw_l, arw_r (small arrows);
                  post (stand and lower part of the rolled straw), post_hi (the part above the cut, 1.07 above the foot);  hide  a plank screen
  Forges: hearth (-18.8, -2.4), anvil (-17.2, -.9), trough (-15.5, -.8) and hearth (-9.2, -2.6), anvil (-10.6, -.9), trough (-12.3, -2.6).
  Hot coal lies at y = .98 of a hearth, anvil tops at .93, the troughs' water at .62.
  What is away waits 60 m down: key it to where it is wanted.

HOW IT WAS PLAYED (the helpers at the end of this file write the keys: import oldvillage in your mkplan.py)
  Lifting the rock:   nodes = {**lever_keys((-5, 0, 28), (.5, .3, 24, "back")), **rock_keys((-5, 0, 0), (.5, .4, 6, "back"))}
  Hanging on the pole: a person at [-.06, -1.88, .10] with "ride": "hang" and "grip": [["pole", [-5.08, 0, 0]], ["pole", [-5.44, 0, 0]]],
                      "work": {"kind": "run", "per": .9} for the kicking legs. The head stays below the bamboo.
  Rolling away:       roll_keys(.3)
  A test cut:         kat from (-15.5, 1.78, .34), 105 degrees, to (-15.45, 1.02, .34), -38 degrees in .13 s; post_hi waits .17 s, slides, then falls.
  Holding a blade:    "grip": [["kat", [-.06, 0, 0]], ["kat", [-.20, 0, 0]]]
  Bending:            bend_keys("hot", (-5, 0, 0), (.4, .12, 1.0, "back"), (1.2, .12, 2.1, "back")): a little at every blow of the hammer.
  Breaking:           brk_a at pos, rz and brk_b at half(pos, rz) look like one blade; on the crack brk_b turns and drops.
  Quenching:          blade into the trough in .28 s, a tall "splash" flame, puffs of steam behind the blade, never over it.
"""
import math

import numpy as np

import land as L
import outdoors as O
import props as P
import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, tube

AWAY = (0, -60, 0)
FULC = (-1.04, 0.0, 0.0)
EDGE = 5.0                                                        # x where the hillside begins


def mats(S):
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    S.mat("ov_flag", "#ffffff", g("ov_flag", T.slabs, "#b09a92", "#5d4c50", k=4, seed=501, vary=.16, ncracks=20), 5.2, .30, bump=.75)
    S.mat("ov_flag_edge", "#8e7f80", rough=.8)
    S.mat("ov_verm", "#c8402c", rough=.55)
    S.mat("ov_verm_dark", "#8e2a22", rough=.6)
    S.mat("ov_plaster", "#ffffff", g("ov_plaster", T.blotch, "#f2e6cf", "#d9c6a4", "#fffaf0", 1024, 5, 502, 30, "#cdb892"), 4.0, .95, bump=.2)
    S.mat("ov_tile", "#ffffff", g("ov_tile", T.shingles, "#4b5f74", seed=503), 2.2, .55, bump=.8)
    S.mat("ov_tile_lip", "#33414f", rough=.5)
    S.mat("ov_thatch", "#ffffff", g("ov_thatch", T.planks, "#b3924f", 1024, 18, 504, "#7d6230", False), 1.6, .95, bump=.9)
    S.mat("ov_beamwood", "#ffffff", g("ov_beam", T.planks, "#6a4430", 1024, 8, 505), 1.8, .75, bump=.5)
    S.mat("ov_newwood", "#ffffff", g("ov_new", T.planks, "#dcae6c", 1024, 6, 506), 1.8, .7, bump=.4)
    S.mat("ov_shoji", "#fff3d6", rough=.9, emit=.12)
    S.mat("ov_gold2", "#e6b84a", rough=.3, metal=.5)
    S.mat("ov_rock_b", "#ffffff", g("ov_rock", T.blotch, "#9b9aa2", "#5c5d6c", "#d6d2cc", 1024, 4, 517, 46, "#eceae4"), 3.4, .9, bump=.95)
    S.mat("ov_moss", "#ffffff", g("ov_moss", T.blotch, "#7c9a3c", "#4f6f2a", "#b4c860", 1024, 8, 508, 200, "#cfe07a"), 1.2, .95, bump=.8)
    S.mat("ov_earth", "#ffffff", g("ov_earth", T.blotch, "#9a6a44", "#6b432c", "#c8955f", 1024, 8, 509, 320, "#d9b184"), 3.0, .95, bump=.9)
    S.mat("ov_rock_dull", "#a39488", rough=.95)
    S.mat("ov_stone_l", "#b9b2a8", rough=.9)
    S.mat("ov_culm", "#8fb63e", rough=.4)
    S.mat("ov_culm2", "#6f9c38", rough=.45)
    S.mat("ov_culm_ring", "#d9e6a0", rough=.5)
    S.mat("ov_pole_g", "#b7c94a", rough=.35)
    S.mat("ov_pole_ring", "#6f7f2a", rough=.5)
    S.mat("ov_bam_a", "#5d9a3a", rough=.7)
    S.mat("ov_bam_b", "#8fc24c", rough=.7)
    S.mat("ov_bam_c", "#3d7434", rough=.8)
    for n, a, b, c in (("ov_mr", "#a82c1e", "#dc4a26", "#f58a3c"), ("ov_mo", "#c25a1c", "#ee8a28", "#ffc24a"), ("ov_my", "#c78a1c", "#f0b52e", "#ffe07a")):
        for k, q in zip("dml", (a, b, c)):
            S.mat(n + k, q, rough=.75)
    S.mat("ov_straw_b", "#ffffff", g("ov_straw", T.sacks, "#dcb868"), .7, .95, bump=.7)
    S.mat("ov_cordage", "#8a5f30", rough=.95)
    S.mat("ov_paper", "#ffe9b8", rough=.8, emit=.45)
    S.mat("ov_paper_red", "#e8583a", rough=.8, emit=.30)
    S.mat("ov_arrow", "#4fd83a", kind="flat")
    S.mat("ov_seg_a", "#ff7a2a", rough=.5, emit=.35)
    S.mat("ov_seg_b", "#38b6ff", rough=.5, emit=.30)
    S.mat("ov_terrace", "#ffffff", g("ov_fields", T.fields), 90.0, .95)
    S.mat("ov_far_g", "#6f9a78", rough=1)
    S.mat("ov_far_o", "#8f9c66", rough=1)
    S.mat("ov_far_b", "#86a6bf", rough=1)
    S.mat("ov_steel_b", "#aeb9c9", rough=.28, metal=.7)
    S.mat("ov_matroll", "#cfd0a2", rough=.97)
    S.mat("ov_steel_e", "#f1f6ff", rough=.2, metal=.4, emit=.12)
    S.mat("ov_hot_b", "#ff6a1e", rough=.5, emit=.95)
    S.mat("ov_hot_e", "#ffc44a", rough=.5, emit=1.0)
    S.mat("ov_cold_e", "#dff4ff", rough=.25, emit=.30)
    S.mat("ov_claycoat", "#c2ab8c", rough=.98)
    S.mat("ov_mud", "#b89f7e", rough=.6)
    S.mat("ov_hilt", "#26324f", rough=.7)
    S.mat("ov_coal_hot", "#ff7a22", rough=.8, emit=.95)
    S.mat("ov_glow_o", "#ff9a3a", rough=.5, emit=1.0)
    S.mat("ov_quench", "#ffffff", T.get(S.texdir, "ov_quench", T.water, "#1d5f86", "#3a94bd", "#e6fbff", seed=611), 1.6, .12, bump=.5, flow=(.012, .006))


# ---------------------------------------------------------------- buildings
def roof(S, at, w, d, h, yaw=0, over=.9, top=(.5, .02), lift=.45, mat="ov_tile", lip="ov_tile_lip", node=None):
    """hipped roof with a hollow slope and corners that turn up; `at` = middle of the walls' top. top = ridge size as a share of w and d"""
    a, b, a2, b2 = w / 2 + over, d / 2 + over, w * top[0] / 2, d * top[1] / 2
    s, t = np.linspace(-1, 1, 19), np.linspace(0, 1, 11)
    eaves, M = [], None
    for k in range(4):
        e, e2, f, f2 = (a, a2, b, b2) if k % 2 == 0 else (b, b2, a, a2)
        rows = []
        for q in t:
            x = (e + (e2 - e) * q) * s
            z = np.full_like(s, f + (f2 - f) * q)
            y = h * (.35 * q + .65 * q ** 2.0) + lift * np.abs(s) ** 4 * (1 - q) ** 2
            rows.append(np.stack([x, y, z], 1))
        G = np.array(rows)
        an = k * math.pi / 2
        R = np.array([[math.cos(an), 0, math.sin(an)], [0, 1, 0], [-math.sin(an), 0, math.cos(an)]])
        G = G @ R.T
        m = sheet(G)
        m.uv = np.stack([np.tile(s * e, len(t)), np.repeat(t * math.hypot(h, f - f2), len(s))], 1)
        S.add(P.both(m), mat, at, (0, yaw, 0), node=node)
        under = G.copy()
        under[:, :, 1] -= .16
        S.add(P.both(sheet(under[:3])), "ov_beamwood", at, (0, yaw, 0), node=node)
        eaves.append(G[0] - [0, .07, 0])
        S.add(tube(G[:, -1] + [0, .05, 0], np.linspace(.11, .08, len(t)), 7), lip, at, (0, yaw, 0), node=node, ink=.02)
    for e in eaves:
        S.add(tube(e, .10, 6), lip, at, (0, yaw, 0), node=node, ink=.02)
    if a2 > .15:
        S.add(tube([(-a2 - .15, h + .10, 0), (0, h + .06, 0), (a2 + .15, h + .10, 0)], .16, 8), lip, at, (0, yaw, 0), node=node, ink=.02)


def hall(S, at, yaw=0, w=9.0, d=6.0, h=3.0, wall="ov_plaster", post="ov_verm", roofm="ov_tile", bays=5, rh=2.4, lit=True, node=None):
    """wooden hall: posts, beams, paper windows, stone base, wide roof"""
    A = L.frame(S, at, yaw, node)
    A(box(w + .8, .5, d + .8, .05), "ov_stone_l", ink=.03)
    A(box(w, h, d, .03), wall, (0, .5, 0), ink=.03)
    for sd in (1, -1):
        for x in np.linspace(-w / 2, w / 2, bays + 1):
            A(box(.24, h, .24, .03), post, (x, .5, sd * d / 2), ink=.02)
        A(box(w + .3, .24, .20, .03), post, (0, .5 + h - .34, sd * d / 2), ink=.02)
        A(box(w + .3, .18, .20, .03), post, (0, .5 + .75, sd * d / 2), ink=.02)
    for sd in (1, -1):
        for z in np.linspace(-d / 2, d / 2, 4):
            A(box(.22, h, .22, .03), post, (sd * w / 2, .5, z), ink=.02)
        A(box(.20, .24, d + .3, .03), post, (sd * w / 2, .5 + h - .34, 0), ink=.02)
    bw = w / bays
    for k in range(bays):
        x = -w / 2 + bw * (k + .5)
        z = d / 2 + .02
        if k == bays // 2:
            A(box(bw * .80, h - .55, .08, .02), "ov_beamwood", (x, .5, z), ink=.02)
            for q in (-.22, .22):
                A(box(bw * .34, h - 1.0, .05, .01), "ov_shoji", (x + bw * q * .9, .75, z + .04))
            continue
        A(box(bw * .74, 1.25, .05, .01), "ov_shoji", (x, 1.45, z))
        for q in np.linspace(-.36, .36, 5):
            A(box(.045, 1.25, .04, .005), "ov_beamwood", (x + bw * q, 1.45, z + .03))
        for y in (1.45, 1.86, 2.27, 2.66):
            A(box(bw * .74, .045, .04, .005), "ov_beamwood", (x, y, z + .03))
    roof(S, (at[0], at[1] + .5 + h, at[2]), w, d, rh, yaw, 1.15, (.55, .02), .5, roofm, "ov_tile_lip" if roofm == "ov_tile" else "ov_thatch", node)
    if lit:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        S.lamp((at[0] + s * (d / 2 + 1.2), at[1] + 2.2, at[2] + c * (d / 2 + 1.2)), "#ffc27a", 5, 8)


def pagoda(S, at, levels=5, w=5.4, yaw=12):
    """slim tower of stacked roofs with a golden ringed mast"""
    y = at[1]
    S.add(box(w + 2.2, .9, w + 2.2, .08), "ov_stone_l", (at[0], y, at[2]), (0, yaw, 0), ink=.04)
    y += .9
    for k in range(levels):
        q = w * (1 - .105 * k)
        hh = 2.5 - .16 * k
        A = L.frame(S, (at[0], y, at[2]), yaw)
        A(box(q, hh, q, .04), "ov_plaster", ink=.04)
        for sx in (-1, -.36, .36, 1):
            for sd in (1, -1):
                A(box(.26, hh, .26, .03), "ov_verm", (sx * q / 2, 0, sd * q / 2), ink=.03)
                A(box(.26, hh, .26, .03), "ov_verm", (sd * q / 2, 0, sx * q / 2), ink=.03)
        for yy in (.0, hh - .36):
            A(box(q + .34, .30, q + .34, .03), "ov_verm", (0, yy, 0), ink=.03)
        A(box(q * .30, hh * .62, q + .12, .02), "ov_verm_dark", (0, .3, 0), ink=.02)
        if k:                                                     # balcony rail
            for sd in (1, -1):
                for yy in (.30, .62):
                    A(box(q + 1.1, .08, .08, .01), "ov_verm_dark", (0, yy, sd * (q / 2 + .5)), ink=.015)
                    A(box(.08, .08, q + 1.1, .01), "ov_verm_dark", (sd * (q / 2 + .5), yy, 0), ink=.015)
        y += hh
        roof(S, (at[0], y, at[2]), q, q, 1.5 if k < levels - 1 else 2.2, yaw, 1.55 - .10 * k, (.52, .52) if k < levels - 1 else (.04, .04), .55)
        y += 1.05 if k < levels - 1 else 2.2
    S.add(cyl(.10, 4.6, .04, 10), "ov_gold2", (at[0], y - .1, at[2]), ink=.03)
    for k in range(7):
        S.add(lathe([(.10, 0), (.46 - .035 * k, .06), (.10, .13)], 16), "ov_gold2", (at[0], y + .5 + k * .42, at[2]), ink=.02)
    S.add(sphere(.22, 12, 8), "ov_gold2", (at[0], y + 4.4, at[2]), ink=.03)


def wall(S, a, b, h=2.1):
    """white garden wall with a tiled cap and red posts, from a to b (x, z)"""
    a, b = np.array(a, float), np.array(b, float)
    n = float(np.hypot(*(b - a)))
    yaw = -math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    c = (a + b) / 2
    A = L.frame(S, (c[0], 0, c[1]), yaw)
    A(box(n, .5, .62, .03), "ov_stone_l", ink=.02)
    A(box(n, h - .5, .40, .02), "ov_plaster", (0, .5, 0), ink=.02)
    for x in np.linspace(-n / 2, n / 2, max(2, int(n / 2.6) + 1)):
        A(box(.20, h, .50, .02), "ov_beamwood", (x, 0, 0), ink=.015)
    A(box(n, .12, .46, .02), "ov_beamwood", (0, h - .75, 0), ink=.01)
    prof = np.array([(-.62, h - .06), (-.30, h + .16), (0, h + .46), (.30, h + .16), (.62, h - .06)])
    G = np.stack([np.stack([np.full(5, x), prof[:, 1], prof[:, 0]], 1) for x in np.linspace(-n / 2, n / 2, 12)])
    m = P.both(sheet(G))
    A(m, "ov_tile")
    A(tube([(-n / 2, h + .50, 0), (n / 2, h + .50, 0)], .11, 7), "ov_tile_lip", ink=.02)
    for sd in (-1, 1):
        A(tube([(-n / 2, h - .06, sd * .62), (n / 2, h - .06, sd * .62)], .06, 6), "ov_tile_lip", ink=.015)


def gate(S, at, yaw=0):
    """village gate: two thick posts, a double roof beam"""
    A = L.frame(S, at, yaw)
    for x in (-2.3, 2.3):
        A(cyl(.30, .5, .34, 14), "ov_stone_l", (x, 0, 0), ink=.02)
        A(cyl(.22, 4.2, .19, 14), "ov_verm", (x, .3, 0), ink=.03)
    A(box(5.6, .30, .30, .03), "ov_verm", (0, 3.35, 0), ink=.03)
    p = np.array([(x, 4.45 + .05 * x * x, 0) for x in np.linspace(-3.4, 3.4, 15)])
    G = np.stack([p + [0, -.18, -.28], p + [0, -.18, .28], p + [0, .16, .28], p + [0, .16, -.28], p + [0, -.18, -.28]])
    A(P.both(sheet(G)), "ov_verm", ink=0)
    G2 = np.stack([p + [0, .16, -.42], p + [0, .34, 0], p + [0, .16, .42]])
    A(P.both(sheet(G2)), "ov_tile_lip")
    A(box(.7, .75, .16, .03), "ov_beamwood", (0, 3.62, 0), ink=.02)


def stone_lantern(S, at, s=1.0, yaw=0):
    A = lambda m, mat, p=(0, 0, 0), **k: S.add(m.move(p, (0, 0, 0)).move((0, 0, 0), (0, yaw, 0), s), mat, at, **k)
    A(cyl(.34, .16, .30, 6), "ov_stone_l", ink=.02)
    A(cyl(.13, .85, .12, 10), "ov_stone_l", (0, .14, 0), ink=.015)
    A(cyl(.20, .14, .32, 6), "ov_stone_l", (0, .97, 0), ink=.015)
    A(cyl(.20, .32, .20, 6), "ov_paper", (0, 1.11, 0))
    for k in range(6):
        an = k * math.pi / 3
        A(box(.07, .32, .07, .01), "ov_stone_l", (math.cos(an) * .21, 1.11, math.sin(an) * .21))
    A(lathe([(.50, .02), (.44, .10), (.20, .24), (.07, .32), (.10, .40), (.001, .50)], 6, False), "ov_stone_l", (0, 1.42, 0), ink=.02)
    A(cyl(.44, .05, .48, 6), "ov_stone_l", (0, 1.40, 0))
    S.lamp((at[0], at[1] + 1.3 * s, at[2] + .4), "#ffc27a", 4, 6)


def lanterns(S, a, b, n=7, drop=.6, red=3):
    """paper lanterns on a cord"""
    p = sag(a, b, drop, n * 2 + 1)
    S.add(tube(p, .016, 5), "ov_cordage")
    body = lathe([(.07, -.02), (.13, -.06), (.185, -.16), (.195, -.25), (.185, -.34), (.13, -.44), (.07, -.48)], 14)
    for k in range(n):
        c = p[k * 2 + 1]
        S.add(body, "ov_paper_red" if k % red == 1 else "ov_paper", c, ink=.014, shadow=True)
        for y, r in ((-.02, .085), (-.48, .085)):
            S.add(cyl(r, .05, seg=12), "ov_beamwood", c + [0, y - .025, 0])
        for y, r in ((-.12, .170), (-.25, .199), (-.38, .170)):
            a_ = np.linspace(0, 2 * math.pi, 17)
            S.add(tube(np.stack([np.cos(a_) * r, np.full(17, y), np.sin(a_) * r], 1), .006, 4), "ov_cordage", c)


# ---------------------------------------------------------------- nature
def culm(S, at, h, r, lean=(0, 0), mat="ov_culm", seed=1, leaves=True):
    """one bamboo: jointed stalk, side twigs, bunches of blades"""
    q = np.random.default_rng(seed)
    n = int(h / .42)
    t = np.linspace(0, 1, n * 3 + 1)
    bend = t ** 2.2
    p = np.stack([lean[0] * bend, h * t - .10 * h * bend * (abs(lean[0]) + abs(lean[1])) / 3, lean[1] * bend], 1)
    rr = r * (1 - .62 * t) * np.where(np.arange(len(t)) % 3 == 0, 1.16, 1)
    S.add(tube(p, rr, 9), mat, at, ink=.014)
    for k in range(3, n * 3, 3):
        S.add(tube([p[k] - [0, .018, 0], p[k] + [0, .018, 0]], rr[k] * 1.10, 9), "ov_culm_ring", at)
    if not leaves:
        return
    V, I, N = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
    for k in range(int(n * 1.05), n * 3, 2):
        an = q.uniform(0, 6.28)
        d = np.array([math.cos(an), .35, math.sin(an)])
        L_ = q.uniform(.45, 1.0) * (1 - .25 * t[k])
        tip = p[k] + d * L_
        S.add(tube([p[k], tip], [.014, .005], 4), "ov_culm2", at, shadow=False)
        for j in range(15):
            b = p[k] + d * L_ * q.uniform(.35, 1.05)
            v = np.array([math.cos(an) + q.normal(0, .7), -q.uniform(.35, 1.1), math.sin(an) + q.normal(0, .7)])
            v /= np.linalg.norm(v)
            w = np.cross(v, q.normal(0, 1, 3))
            w /= np.linalg.norm(w)
            ln = q.uniform(.26, .46)
            m = int(q.integers(0, 3))
            o = len(V[m])
            V[m] += [b, b + v * ln * .4 + w * .030, b + v * ln, b + v * ln * .4 - w * .030]
            I[m] += [[o, o + 1, o + 2], [o, o + 2, o + 3], [o + 2, o + 1, o], [o + 3, o + 2, o]]
            N[m] += [d * .6 + [0, .8, 0]] * 4
    for m, mm in enumerate(("ov_bam_a", "ov_bam_b", "ov_bam_c")):
        if V[m]:
            S.add(Mesh(V[m], I[m], N[m]), mm, at)


def grove(S, c, n, rad, h=8.0, seed=1):
    q = np.random.default_rng(seed)
    for k in range(n):
        a, r = k * 2.4 + q.uniform(-.4, .4), rad * math.sqrt((k + .6) / n)
        culm(S, (c[0] + math.cos(a) * r, 0, c[1] + math.sin(a) * r * .7), h * q.uniform(.78, 1.15), q.uniform(.055, .085), (q.uniform(-1.3, 1.3), q.uniform(-.8, .8)), ("ov_culm", "ov_culm2")[k % 2], seed * 50 + k)
    P.tufts(S, [(c[0] + q.normal(0, rad * .6), 0, c[1] + q.normal(0, rad * .5)) for _ in range(n * 3)], .34, seed=seed + 3)


def maple(S, at, h, kind="ov_mr", seed=1, n=420):
    """an autumn maple: ov_mr red, ov_mo orange, ov_my yellow"""
    L.oak(S, at, h, seed, n, 1.05, (kind + "d", kind + "m", kind + "l"))


def rock_mesh():
    """lumpy, a little flat below, one big chipped face"""
    u, v = np.linspace(0, 2 * math.pi, 73), np.linspace(-math.pi / 2, math.pi / 2, 41)
    U, V_ = np.meshgrid(u, v)
    D = np.stack([np.cos(V_) * np.cos(U), np.sin(V_), -np.cos(V_) * np.sin(U)], 2)
    e = 2.7
    k = (np.abs(D) ** e).sum(2) ** (-1 / e)
    f = lambda a, b, c, p: np.sin(D[..., 0] * a + p) * np.sin(D[..., 1] * b + p * 1.7) * np.sin(D[..., 2] * c + p * 2.3)
    k = k * (1 + .055 * f(3, 2.6, 3.4, .7) + .030 * f(7, 6, 6.5, 2.1) + .014 * f(15, 13, 14, 4.0))
    G = D * k[..., None] * [1.16, 1.05, 1.10]
    for n_, d_ in (((.55, .50, .67), 1.09), ((-.72, .60, .35), 1.10), ((.1, .55, -.83), 1.06), ((-.50, -.10, .86), 1.10), ((.86, -.2, .47), 1.12), ((-.30, .20, .93), 1.02), ((.35, -.45, .82), 1.06), ((-.80, -.45, .40), 1.08), ((.30, .93, .20), 1.00), ((.95, .25, .1), 1.08)):      # chipped flat faces
        n_ = np.array(n_) / np.linalg.norm(n_)
        over = np.clip(G @ n_ - d_, 0, None)
        G = G - over[..., None] * n_ * .97
    G[..., 1] = np.maximum(G[..., 1], -1.05)
    G[:, -1] = G[:, 0]
    return sheet(G).outward((0, 0, 0)), G


# ---------------------------------------------------------------- the big rock, the lever, the cart, the house frame
def boulder(S, name="boulder"):
    """a mossy rock, 2.3 m wide and 2.1 high, at the zero: node `boulder` turns on its lower right edge, `rock` spins about its middle, `ropeband` = rope round it"""
    S.node(name, (.72, 0, 0))
    S.node("rock", (-.72, 1.05, 0), parent=name)
    m, G = rock_mesh()
    S.add(m, "ov_rock_b", node="rock", ink=.035)
    q = np.random.default_rng(5)
    up = (G[..., 1] > .55)                                        # moss lies on top like a torn cap
    top = G.copy()
    nn = top / np.linalg.norm(top, axis=2, keepdims=True)
    ang = np.arctan2(G[..., 2], G[..., 0])
    lim = .86 - .55 * np.exp(-((ang - 2.2) / .55) ** 2) - .30 * np.exp(-((ang + .9) / .4) ** 2) + .06 * np.sin(ang * 9) + .04 * np.sin(ang * 23)
    mask = (G[..., 1] > lim) & (np.sin(G[..., 0] * 5.5 + 1) * np.sin(G[..., 2] * 6.3) + .30 * np.sin(ang * 13) < .42)
    top = top + nn * .035
    idx = np.arange(mask.size).reshape(mask.shape)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    ok = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, 1:] & mask[1:, :-1]
    tr = np.vstack([np.stack([a[ok], b[ok], c[ok]], 1), np.stack([a[ok], c[ok], d[ok]], 1)])
    S.add(P.both(Mesh(top.reshape(-1, 3), tr)), "ov_moss", node="rock")
    del up
    for k in range(8):                                            # drawn cracks
        an, y = q.uniform(0, 6.28), q.uniform(-.5, .5)
        pts = []
        for j in range(10):
            an += q.uniform(-.10, .16)
            y += q.uniform(-.16, .10)
            i = int(np.argmin(np.abs(np.arcsin(np.clip(y, -1, 1)) - np.linspace(-math.pi / 2, math.pi / 2, 41))))
            pts.append(G[i, int((an % (2 * math.pi)) / (2 * math.pi) * 72)] * 1.004)
        S.line([pts], .022, node="rock")
    S.node("ropeband", AWAY, parent="rock")                       # two turns of rope round the middle
    for y in (-.06, .07):
        a_ = np.linspace(0, 2 * math.pi, 49)
        i = int(round((math.asin(max(-1, min(1, y))) + math.pi / 2) / math.pi * 40))
        ringp = G[i, (np.linspace(0, 72, 49)).astype(int)] * [1.035, 1, 1.035] + [0, 0, 0]
        S.add(tube(ringp, .042, 7), "rope", node="ropeband", ink=.014)
        del a_
    S.add(sphere(.11, 10, 8), "rope", (-1.20, 0, 0), node="ropeband", ink=.014)


def bamboo_bar(S, node, x0, x1, r0=.062, r1=.050):
    """a bamboo pole along x from x0 to x1 on a moving part"""
    n = int(abs(x1 - x0) / .42)
    t = np.linspace(0, 1, n * 3 + 1)
    p = np.stack([x0 + (x1 - x0) * t, np.zeros_like(t), np.zeros_like(t)], 1)
    rr = (r0 + (r1 - r0) * t) * np.where(np.arange(len(t)) % 3 == 0, 1.14, 1)
    S.add(tube(p, rr, 10), "ov_pole_g", node=node, ink=.016)
    for k in range(0, n * 3 + 1, 3):
        S.add(tube([p[k] - [.016, 0, 0], p[k] + [.016, 0, 0]], rr[k] * 1.08, 10), "ov_pole_ring", node=node)


def arrow(S, node, up):
    """a solid green arrow, up or down, for showing a force (a moving part, away until it is keyed)"""
    s = 1 if up else -1
    q = [(-.16, -.55 * s), (.16, -.55 * s), (.16, .10 * s), (.40, .10 * s), (0, .62 * s), (-.40, .10 * s), (-.16, .10 * s)]
    S.node(node, AWAY)
    g = np.array(q) * 1.16
    S.add(extrude(g, .06), "ink", (0, -.0, -.05), node=node, shadow=False)
    S.add(extrude(q, .08), "ov_arrow", node=node, shadow=False)


def lever(S):
    """a bamboo pole over a small stone, reaching under the rock; see lever_keys"""
    S.node("fulcrum", FULC)
    m = sphere(.17, 14, 10, .72)
    m.v *= 1 + .10 * np.sin(m.v[:, :1] * 31 + 1) * np.cos(m.v[:, 2:] * 27)
    S.add(Mesh(m.v, m.i), "ov_stone_l", (0, .115, 0), node="fulcrum", ink=.018)
    S.node("pole", (FULC[0], .295, 0), (0, 0, -24))
    bamboo_bar(S, "pole", .34, -5.5)
    S.node("pole_end", (-5.1, 0, 0), parent="pole")
    S.node("seg_short", AWAY, parent="pole")
    S.add(tube([(.36, 0, 0), (.02, 0, 0)], .078, 12), "ov_seg_a", node="seg_short", ink=.016)
    S.node("seg_long", AWAY, parent="pole")
    S.add(tube([(-.02, 0, 0), (-5.5, 0, 0)], [.076, .064], 12), "ov_seg_b", node="seg_long", ink=.016)
    for k in range(1, 20):
        S.add(tube([(-.02 - k * .274 - .012, 0, 0), (-.02 - k * .274 + .012, 0, 0)], .080, 12), "trim", node="seg_long")
    S.node("pebble", AWAY)
    q = sphere(.12, 12, 8, .75)
    q.v *= 1 + .12 * np.sin(q.v[:, :1] * 40) * np.cos(q.v[:, 2:] * 33)
    S.add(Mesh(q.v, q.i), "ov_rock_dull", (0, .08, 0), node="pebble", ink=.016)
    S.node("bambooA", AWAY)
    bamboo_bar(S, "bambooA", 0, -5.8)
    arrow(S, "arrow_dn", False)
    arrow(S, "arrow_up", True)


def bale(S, at, yaw=0, node=None, s=1.0):
    """straw rice bale lying along x"""
    A = lambda m, mat, **k: S.add(m.move((0, 0, 0), (0, 0, 90)).move((0, .27 * s, 0), (0, 0, 0), s).move((0, 0, 0), (0, yaw, 0)), mat, at, node=node, **k)
    A(lathe([(.001, -.46), (.20, -.45), (.26, -.38), (.275, 0), (.26, .38), (.20, .45), (.001, .46)], 18), "ov_straw_b", ink=.016)
    for x in (-.30, -.10, .10, .30):
        a = np.linspace(0, 2 * math.pi, 21)
        A(tube(np.stack([np.cos(a) * .285, np.full(21, x), np.sin(a) * .285], 1), .016, 5), "ov_cordage")


def cart(S, at, yaw=0, node="cart"):
    """two-wheeled rice cart, shafts towards +x, stacked with bales; stands level"""
    S.node(node, at, (0, yaw, 0))
    S.add(box(2.6, .12, 1.36, .02), "ov_beamwood", (0, .86, 0), node=node, ink=.02)
    for z in (-.62, .62):
        S.add(tube([(-1.3, .84, z), (1.3, .84, z), (2.9, .92, z * .9)], .055, 8), "ov_newwood", node=node, ink=.016)
        for x in (-1.2, 0, 1.2):
            S.add(box(.07, .42, .07, .01), "ov_beamwood", (x, .95, z), node=node, ink=.012)
        S.add(box(2.6, .07, .06, .01), "ov_beamwood", (0, 1.28, z), node=node, ink=.012)
    S.add(tube([(2.8, .92, -.62), (2.8, .92, .62)], .045, 8), "ov_newwood", node=node, ink=.016)
    for k, z in enumerate((.80, -.80)):
        w = f"{node}_w{k}"
        S.node(w, (-.1, .62, z), parent=node)
        a = np.linspace(0, 2 * math.pi, 33)
        S.add(tube(np.stack([np.cos(a) * .56, np.sin(a) * .56, a * 0], 1), .06, 8), "ov_beamwood", node=w, ink=.018)
        S.add(cyl(.12, .22, seg=14).move((0, 0, -.11), (90, 0, 0)), "ov_newwood", node=w, ink=.014)
        for j in range(8):
            q = j * math.pi / 4
            S.add(tube([(0, 0, 0), (math.cos(q) * .54, math.sin(q) * .54, 0)], .030, 6), "ov_newwood", node=w, ink=.01)
    for y, xs, zs in ((.95, (-.78, .22), (-.36, .24)), (1.44, (-.78, .22), (-.06,))):
        for x in xs:
            for z in zs:
                bale(S, (x + .25, y, z), 2 if x > 0 else -3, node)
    bale(S, (-.95, 1.44, .34), 4, node, .9)


def frame_house(S, at):
    """the carpenters' site: an open timber frame, a roof beam (node `beam`) on its way up and the pole that lifts it (node `lever2`)"""
    A = L.frame(S, at, 0)
    for x in (-2.6, 0, 2.6):
        for z in (-1.4, -4.4):
            A(box(.24, 3.0, .24, .02), "ov_newwood", (x, 0, z), ink=.02)
    for z in (-1.4, -4.4):
        A(box(5.8, .24, .24, .02), "ov_newwood", (0, 3.0, z), ink=.02)
    for x in (-2.6, 0, 2.6):
        A(box(.22, .22, 3.5, .02), "ov_newwood", (x, 3.22, -2.9), ink=.02)
    A(box(1.3, .7, .5, .03), "wood_dark", (.15, 0, .25), ink=.02)                  # trestle
    A(box(.5, .22, .5, .03), "ov_newwood", (.15, .70, .25), ink=.02)
    S.node("lever2", (at[0] + .15, 1.02, at[2] + .25), (0, 0, -18))
    S.add(tube([(-2.5, 0, 0), (1.0, 0, 0)], [.05, .06], 10), "ov_pole_g", node="lever2", ink=.016)
    S.node("beam", (at[0] + 2.2, .95, at[2] + .25), (0, 0, 0))
    S.add(box(3.2, .34, .34, .02), "ov_newwood", (.55, 0, 0), node="beam", ink=.022)
    for k, (x, z) in enumerate(((-3.4, .6), (-3.2, 1.0), (-3.6, 1.1))):
        S.add(box(2.2, .16, .22, .01), "ov_newwood", (at[0] + x, .0 + .16 * (k // 2), at[2] + z), (0, 6 * k, 0), ink=.014)


def bank(S):
    """the steep slope behind the bend, with a brown scar where earth has slid down"""
    r = np.random.default_rng(31)
    X, Zt = np.linspace(-3.5, 13, 56), np.linspace(0, 1, 26)
    rows = []
    for t in Zt:
        z = -3.7 - 9.5 * t
        hump = np.clip((X + 3.5) / 3.2, 0, 1) ** .8 * np.clip((13 - X) / 4.0, 0, 1) ** .7
        y = 9.0 * (t ** .72) * hump * (1 + .10 * np.sin(X * 1.7 + t * 4)) - .05
        y = y - .55 * np.clip(X - EDGE, 0, None) ** 1.12 * (1 - .45 * t)             # the foot follows the hillside down
        zz = z - .5 * np.sin(X * 1.1) * t + .25 * np.sin(X * 3.1 + t * 9) * (t > 0)
        scar = np.exp(-((X - .9 - 1.4 * t) / (1.25 + .5 * t)) ** 2)
        rows.append(np.stack([X, y - scar * .55 * math.sin(math.pi * min(1, t * 1.1)), zz], 1))
    G = np.array(rows)
    T_ = np.repeat(Zt[:, None], len(X), 1)
    sc = np.abs(X[None, :] - .9 - 1.4 * T_ + .22 * np.sin(T_ * 17) + .12 * np.sin(T_ * 41)) < 1.25 + .5 * T_
    idx = np.arange(sc.size).reshape(sc.shape)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    m0 = sheet(G).outward((4, -50, -20))
    m0.uv = np.stack([np.tile(X, len(Zt)), np.repeat(Zt * 13.0, len(X))], 1)
    for mat, ok in (("ov_earth", sc[:-1, :-1]), ("grass", ~sc[:-1, :-1])):
        tr = np.vstack([np.stack([a[ok], b[ok], c[ok]], 1), np.stack([a[ok], c[ok], d[ok]], 1)])
        S.add(P.both(Mesh(m0.v, tr, m0.n if m0.n[:, 1].mean() > 0 else -m0.n, m0.uv)), mat)
    at = lambda x, t: G[int(t * 25), int(np.argmin(np.abs(X - x)))]
    P.rocks(S, [((*at(.9 + 1.4 * t + r.uniform(-1.1, 1.1), t),), r.uniform(.12, .42)) for t in r.uniform(.03, .95, 22)], "ov_rock_dull", 8)
    P.rocks(S, [((x, .02, z), s) for x, z, s in ((-.9, -3.1, .26), (.6, -3.4, .42), (1.7, -3.0, .30), (2.4, -3.3, .5), (-1.6, -3.4, .2), (3.0, -2.6, .18), (1.1, -2.5, .14))], "ov_rock_dull", 9)
    for x, t, h, k in ((-2.0, .35, 4.6, "ov_mo"), (4.8, .42, 5.6, "ov_mr"), (7.4, .25, 5.0, "ov_my"), (6.4, .80, 6.0, "ov_mo"), (-.8, .92, 5.5, "ov_mr"), (9.6, .55, 5.2, "ov_mr"), (3.6, .95, 6.0, "ov_my")):
        maple(S, tuple(at(x, t) - [0, .15, 0]), h, k, int(x * 10) + 90, 260)
    P.tufts(S, [tuple(at(x, t)) for x, t in zip(r.uniform(-3, 12, 240), r.uniform(0, .9, 240)) if abs(x - .9 - 1.4 * t) > 1.6 + .5 * t], .38, seed=41)


def land_mesh(S):
    """the ground: level round the village, falling into the valley beyond EDGE"""
    x = np.r_[np.linspace(-140, -30, 12), np.linspace(-28, EDGE, 22), np.linspace(EDGE + .6, 60, 40), np.linspace(66, 160, 8)]
    z = np.r_[np.linspace(-140, -30, 10), np.linspace(-27, 27, 36), np.linspace(32, 140, 10)]
    X, Z = np.meshgrid(x, z)
    s = np.clip(X - EDGE - .5 * np.sin(Z * .35), 0, None)
    Y = -np.minimum(.55 * s ** 1.12, 22) + .25 * np.sin(X * .7 + Z * .5) * (s > 1)
    m = sheet(np.stack([X, Y, Z], 2)).outward((0, -9999, 0))
    m.uv = m.v[:, [0, 2]]
    S.add(m, "grass")


# ---------------------------------------------------------------- the forges and the blades
SEG, BH, BT, NSEG = .07, .066, .016, 11


def _link(mat_back, mat_edge, k, hs=1.0):
    """one link of a blade from x = 0 to SEG: back above, edge below; the last one is the point. hs makes it taller (close-up blades)"""
    H = BH * hs
    if k == NSEG + 1:
        return [(extrude([(0, -H / 2), (SEG * 1.7, H / 2), (0, H / 2)], BT), mat_edge), (extrude([(0, H * .06), (SEG * 1.7, H / 2), (0, H / 2)], BT * 1.5), mat_back)]
    return [(box(SEG + .004, H * .56, BT * 1.5, .003, False).move((SEG / 2, H * .22, 0)), mat_back), (box(SEG + .004, H * .46, BT, .003, False).move((SEG / 2, -H * .27, 0)), mat_edge)]


def blade(S, name, back="ov_steel_b", edge="ov_steel_e", bend=0.0, handle=False, hs=1.0):
    """a blade made of links, so that it can bend: node `name` is where blade and tang meet, the blade runs to +x, links name_1 .. name_12"""
    S.node(name, AWAY)
    if handle:
        S.add(box(.26, .052, .036, .012, False).move((-.15, 0, 0)), "ov_hilt", node=name, ink=.012)
        for x in (-.07, -.13, -.19, -.25):
            S.add(box(.022, .056, .040, .004, False).move((x, 0, 0)), "ov_gold2", node=name)
        S.add(box(.024, .13, .085, .01, False).move((-.012, 0, 0)), "ov_gold2", node=name, ink=.01)
    else:
        S.add(box(.22, .034 * hs, .012, .003, False).move((-.11, 0, 0)), "iron", node=name, ink=.008)
    par = name
    for k in range(1, NSEG + 2):
        n = f"{name}_{k}"
        S.node(n, (0 if k == 1 else SEG, 0, 0), (0, 0, 0 if k == 1 else bend), parent=par)
        for m, mat in _link(back, edge, k, hs):
            S.add(m, mat, node=n, ink=.006)
        par = n


def piece(k0, k1, bend, back="ov_steel_b", edge="ov_steel_e", tang=False):
    """a fixed part of a blade (links k0..k1) as (mesh, material) pairs, starting at x = 0"""
    out, x, y, a = [], 0.0, 0.0, 0.0
    if tang:
        out.append((box(.22, .034, .012, .003, False).move((-.11, 0, 0)), "iron"))
    for k in range(k0, k1 + 1):
        for m, mat in _link(back, edge, k):
            out.append((m.move((x, y, 0), (0, 0, a)), mat))
        x, y, a = x + SEG * math.cos(math.radians(a)), y + SEG * math.sin(math.radians(a)), a + bend
    return out


def hearth(S, at, yaw=0):
    """brick forge: glowing coal bed, back wall, hood and chimney"""
    A = L.frame(S, at, yaw)
    A(box(1.8, .85, 1.25, .04), "brick", ink=.03)
    A(box(1.9, .10, 1.35, .03), "ov_stone_l", (0, .85, 0), ink=.02)
    A(box(1.3, .10, .78, .04), "ov_coal_hot", (0, .93, .12))
    r = np.random.default_rng(int(abs(at[0] * 10)))
    for k in range(16):
        A(sphere(r.uniform(.06, .11), 7, 5, .7), "ov_coal_hot" if k % 3 else "coal", (r.uniform(-.55, .55), 1.0, r.uniform(-.18, .42)))
    A(box(1.8, 1.55, .32, .04), "brick", (0, .95, -.46), ink=.03)
    A(box(1.95, .34, 1.25, .05), "brick", (0, 2.5, 0), ink=.03)
    A(box(.62, 1.5, .55, .04), "brick", (0, 2.84, -.25), ink=.03)
    A(box(.76, .14, .68, .03), "ov_stone_l", (0, 4.34, -.25), ink=.02)
    for x in (-.86, .86):
        A(box(.16, 1.56, .16, .02), "ov_beamwood", (x, .95, .46), ink=.02)
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    S.lamp((at[0] + s_ * .9, at[1] + 1.5, at[2] + c * .9), "#ff9a4a", 7, 8, looks=("night", "dusk", "moonnight", "sunset"))


def anvil(S, at, yaw=0):
    """an anvil on a wood block; its top lies at y = .93"""
    A = L.frame(S, at, yaw)
    A(cyl(.36, .52, .33, 14), "bark", ink=.03)
    A(cyl(.33, .03, .33, 14), "ov_newwood", (0, .52, 0))
    A(box(.40, .10, .26, .02), "steel_dark", (0, .55, 0), ink=.02)
    A(box(.22, .13, .15, .02), "steel_dark", (0, .65, 0), ink=.015)
    A(box(.66, .14, .22, .025), "steel_dark", (0, .78, 0), ink=.02)
    A(box(.60, .012, .17, .004), "steel_grey", (0, .92, 0))
    A(tube([(.32, .85, 0), (.50, .86, 0), (.62, .89, 0)], [.065, .04, .008], 10), "steel_dark", ink=.015)


def trough(S, at):
    """the quench trough: planks, iron bands, water to the brim. Its water lies at y = .62"""
    A = L.frame(S, at, 0)
    A(box(1.7, .60, .70, .03), "wood_dark", ink=.03)
    A(box(1.56, .03, .56, .0), "ov_quench", (0, .59, 0), shadow=False)
    for x in (-.86, .86):
        A(box(.07, .70, .78, .01), "ov_beamwood", (x, 0, 0), ink=.015)
    for x in (-.45, .45):
        A(box(.05, .62, .74, .008), "iron", (x, 0, 0))
    A(box(1.7, .06, .07, .01), "ov_beamwood", (0, .58, .34), ink=.012)
    A(box(1.7, .06, .07, .01), "ov_beamwood", (0, .58, -.34), ink=.012)


def bucket(S, at, mat="ov_mud"):
    """a wooden bucket, full of wet clay (ov_mud) or water (ov_quench)"""
    S.add(cyl(.21, .34, .26, 14), "ov_newwood", at, ink=.02)
    for y in (.07, .26):
        S.add(lathe([(.215 + y * .15, y - .02), (.225 + y * .15, y), (.215 + y * .15, y + .02)], 14), "iron", at)
    S.add(cyl(.235, .02, .235, 14), mat, (at[0], at[1] + .33, at[2]))


def rack(S, at):
    """four finished blades on a stand"""
    A = L.frame(S, at, 0)
    for x in (-.62, .62):
        A(box(.10, 1.95, .10, .02), "ov_beamwood", (x, 0, 0), ink=.02)
        A(box(.5, .08, .34, .02), "ov_beamwood", (x, 0, 0), ink=.015)
    A(box(1.4, .08, .08, .015), "ov_beamwood", (0, 1.9, 0), ink=.015)
    for k, y in enumerate((.72, 1.06, 1.40, 1.72)):
        for x in (-.62, .62):
            A(box(.06, .05, .22, .01), "ov_beamwood", (x, y - .06, .12))
        for m, mat in piece(1, NSEG + 1, 2.1):
            A(m.move((-.38, y - .05, .14), (0, 0, -11)), mat, ink=.006)
        A(box(.24, .05, .034, .01, False).move((-.50, y - .03, .14), (0, 0, -11)), "ov_hilt", ink=.01)


def _shear(m, sel, k):
    """tilts one end of a round bar: every point whose height passes `sel` moves up by k times its x"""
    v = m.v.copy()
    q = sel(v[:, 1])
    v[q, 1] += v[q, 0] * k
    e = []
    for pts in m.e:
        pts = np.array(pts, float)
        q = sel(pts[:, 1])
        pts[q, 1] += pts[q, 0] * k
        e.append(pts)
    return type(m)(v, m.i, e=e)


def straw_post(S):
    """a rolled straw mat on a stand for a test cut. `post` = stand and lower part; `post_hi` = the part above the cut, its origin in the middle of the cut (1.07 above the foot)"""
    k = math.tan(math.radians(-25))
    ring = lambda y: tube(np.stack([np.cos(np.linspace(0, 2 * math.pi, 21)) * .125, np.full(21, y), np.sin(np.linspace(0, 2 * math.pi, 21)) * .125], 1), .014, 5)
    S.node("post", AWAY)
    S.add(box(.44, .07, .44, .015), "ov_beamwood", node="post", ink=.015)
    S.add(_shear(cyl(.12, 1.0, .12, 18).move((0, .07, 0)), lambda y: y > 1.0, k), "ov_matroll", node="post", ink=.016)
    S.add(cyl(.03, .12, .03, 8).move((0, .0, 0)), "ov_beamwood", node="post")
    for y in (.22, .50, .78):
        S.add(ring(y), "ov_cordage", node="post")
    S.node("post_hi", AWAY)
    S.add(_shear(cyl(.12, .52, .12, 18), lambda y: y < .01, k), "ov_matroll", node="post_hi", ink=.016)
    for y in (.14, .38):
        S.add(ring(y), "ov_cordage", node="post_hi")


def hide(S):
    """a plank screen to look out from behind: node `hide`, its foot in the middle"""
    S.node("hide", AWAY)
    for j, x in enumerate(np.linspace(-.74, .74, 5)):
        S.add(box(.355, 2.3 + (.07 if j % 2 else 0), .05, .012), "wood_dark" if j % 2 else "ov_beamwood", (x, 0, 0), node="hide", ink=.014)
    for y in (.45, 1.78):
        S.add(box(1.86, .10, .05, .01), "ov_beamwood", (0, y, .05), node="hide", ink=.012)


def forge(S):
    """two open-air forges on the square, a straw post, a plank screen and the blades (their parts are at the top of this file)"""
    # two forges: left and right
    hearth(S, (-18.8, 0, -2.4), 8)
    anvil(S, (-17.2, 0, -.9))
    trough(S, (-15.5, 0, -.8))
    bucket(S, (-16.45, 0, -.3))
    rack(S, (-16.8, 0, -3.5))
    P.barrel(S, (-20.2, 0, -1.4), .95)
    hearth(S, (-9.2, 0, -2.6), -8)
    anvil(S, (-10.6, 0, -.9), 180)
    trough(S, (-12.3, 0, -2.6))
    bucket(S, (-8.0, 0, -1.0), "ov_quench")
    P.table(S, (-7.4, 0, -2.6), 1.6, .8, .82, -10, "wood_dark")
    P.crate(S, (-6.6, 0, -1.2), .6, 12)
    for x, z, y in ((-20.9, -3.2, 0), (-21.0, -2.6, 0), (-20.9, -2.9, .46)):
        bale(S, (x, y + .03, z), 6)
    straw_post(S)
    hide(S)
    blade(S, "kat", bend=2.1, handle=True)
    blade(S, "hot", "ov_hot_b", "ov_hot_e")
    blade(S, "hotc", "ov_claycoat", "ov_hot_e")
    blade(S, "clayb", "ov_claycoat", "ov_cold_e")
    blade(S, "mac_h", "ov_claycoat", "ov_hot_e", hs=2.5)                # thick ones for the close-up
    blade(S, "mac_c", "ov_claycoat", "ov_cold_e", hs=2.5)
    S.node("brk_a", AWAY)
    for m, mat in piece(1, 5, 2.1, tang=True):
        S.add(m, mat, node="brk_a", ink=.006)
    S.node("brk_b", AWAY)
    for m, mat in piece(6, NSEG + 1, 2.1):
        S.add(m.move((-.21, 0, 0)), mat, node="brk_b", ink=.006)
    S.node("stub", AWAY)
    for m, mat in piece(1, 1, 0, tang=True):
        S.add(m, mat, node="stub", ink=.006)
    S.add(extrude([(.07, -.033), (.12, .01), (.085, .033), (.07, .033)], BT), "ov_steel_e", node="stub", ink=.006)
    S.node("glowbar", AWAY)
    S.add(box(.80, .026, BT * 1.7, .002, False).move((.40, 0, 0)), "ov_glow_o", node="glowbar", shadow=False)
    for n_, sx in (("arw_r", 1), ("arw_l", -1)):                 # small arrows for the close-up
        S.node(n_, AWAY)
        q = [(-.10 * sx, -.020), (.02 * sx, -.020), (.02 * sx, -.052), (.11 * sx, 0), (.02 * sx, .052), (.02 * sx, .020), (-.10 * sx, .020)]
        S.add(extrude([(x * 1.12, y * 1.25) for x, y in q], .012), "ink", (0, 0, -.004), node=n_, shadow=False)
        S.add(extrude(q, .02), "ov_arrow", node=n_, shadow=False)


def village(S, things=()):
    """the village; things = what stands in it: "rock", "cart", "house_frame", "forges" """
    O._base(S, ("day", "morning", "sunset", "moonnight"), [-27, 24, -9, 40, -12, 17])
    mats(S)
    land_mesh(S)
    path = [(x, 0) for x in np.linspace(-60, -1.7, 40)]
    c = np.linspace(0, 1, 16)[1:]
    path += [(-1.7 + 3.6 * math.sin(a * math.pi / 2), 3.6 * (1 - math.cos(a * math.pi / 2))) for a in c]
    path += [(1.9, 3.6 + k) for k in np.linspace(.8, 34, 24)]
    L.ribbon(S, path, 6.2, "ov_flag", y=.03, tile=5.2)
    pp = np.array(path, float)                                    # low edge stones, each a little crooked
    ln = np.r_[0, np.cumsum(np.hypot(*np.diff(pp, axis=0).T))]
    rr = np.random.default_rng(61)
    for sd in (-1, 1):
        q = []
        for d in np.arange(32, ln[-1] - 1, .56):
            c_ = np.array([np.interp(d, ln, pp[:, k]) for k in (0, 1)])
            t_ = np.array([np.interp(d + .3, ln, pp[:, k]) - np.interp(d - .3, ln, pp[:, k]) for k in (0, 1)])
            t_ /= np.linalg.norm(t_)
            e_ = c_ + np.array([-t_[1], t_[0]]) * sd * 3.14
            q.append(((e_[0], 0, e_[1]), (rr.uniform(-2, 2), -math.degrees(math.atan2(t_[1], t_[0])) + rr.uniform(-7, 7), 0), rr.uniform(.82, 1.0)))
        S.add(many(box(.54, .085, .27, .03), q), "ov_stone_l", ink=.012)
    S.add(box(24, .03, 13.6, .0), "ov_flag", (-20.5, -.02, -1.1))                         # the village square
    bank(S)
    # village behind and to the left
    pagoda(S, (-12.5, 0, -25), 5, 5.6, 14)
    hall(S, (-22, 0, -15.5), 8, 11, 7, 3.2, bays=5, rh=3.2)
    hall(S, (-6.2, 0, -16.5), -6, 8.4, 6, 2.9, "ov_plaster", "ov_beamwood", "ov_tile", 5, 2.5)
    hall(S, (-29.5, 0, 5.2), 88, 8, 6, 2.6, "ov_plaster", "ov_beamwood", "ov_thatch", 4, 3.4)
    hall(S, (-29.0, 0, -5.5), 80, 7, 5.5, 2.6, "ov_plaster", "ov_verm", "ov_tile", 4, 2.6)
    hall(S, (-13, 0, 22.5), 180, 9, 6, 2.6, "ov_plaster", "ov_beamwood", "ov_thatch", 5, 3.4)
    hall(S, (-25, 0, 23.5), 160, 8, 6, 2.6, "ov_plaster", "ov_beamwood", "ov_tile", 4, 2.6)
    wall(S, (-27.5, -8.6), (-16.4, -8.6))
    wall(S, (-11.6, -8.6), (-4.6, -7.6))
    gate(S, (-14.0, 0, -8.6))
    for x, z, h, k in ((-18.6, -11.5, 7.0, "ov_mr"), (-9.2, -11.6, 6.4, "ov_mo"), (-15.8, -19.5, 8.0, "ov_my"), (-5.0, -22, 8.0, "ov_mr"), (-19, -27, 9.0, "ov_mo"), (-27, -24, 9.5, "ov_mr"), (-33, -13, 8, "ov_my"), (-1.5, -19, 7.0, "ov_mo"),
                       (-18.5, 20.5, 6.0, "ov_mr"), (-6.8, 20.5, 5.6, "ov_my"), (-33, 13, 8, "ov_mo"), (-20, 30, 8, "ov_mr"), (-3, 24, 7, "ov_mo")):
        maple(S, (x, 0, z), h, k, int(abs(x * 7 + z)) + 3, 330)
    for x, z, h, k in ((-42, -30, 11, "ov_mo"), (-36, -40, 12, "ov_mr"), (-24, -42, 12, "ov_my"), (-10, -42, 12, "ov_mr"), (2, -38, 11, "ov_mo"), (12, -34, 11, "ov_my"), (-46, 4, 11, "ov_mr"), (-46, 22, 11, "ov_mo")):
        maple(S, (x, 0, z), h, k, int(abs(x * 5 + z)) + 9, 160)
    grove(S, (-4.9, -5.2), 13, 1.5, 8.2, 3)
    grove(S, (-8.0, -5.6), 7, 1.0, 7.2, 4)
    grove(S, (-9.5, 20), 12, 1.7, 7.6, 6)
    grove(S, (-29, 12.5), 9, 1.6, 8.0, 7)
    for x, z in ((-3.1, -3.4), (-9.8, -3.6), (-15.6, -6.9), (-12.4, -6.9), (4.1, 9.5), (-1.9, 11.0)):
        stone_lantern(S, (x, 0, z), 1.0, 20)
    for a, b in (((-16.1, 3.9, -8.3), (-8.4, 4.2, -5.6)), ((-25.5, 3.9, -6.5), (-16.2, 4.1, -8.2)), ((-8.4, 4.2, -5.6), (-4.2, 4.6, -4.6))):
        lanterns(S, a, b, 8 if abs(a[0] - b[0]) > 5 else 4, .7)
    S.add(box(.18, 4.3, .18, .02), "ov_beamwood", (-8.4, 0, -5.4), ink=.02)
    # the edge of the slope: rails along the bend; the part in the rock's way is a moving part
    L.rail_fence(S, (4.7, 0, 2.2), (4.7, 0, 18), 1.0, "ov_beamwood", 2)
    L.rail_fence(S, (4.7, 0, -1.9), (4.5, 0, -3.4), 1.0, "ov_beamwood", 2)
    S.node("fence", (4.7, 0, 0))
    for z in (-1.8, 0, 1.8):
        S.add(box(.14, 1.15, .14, .02), "ov_beamwood", (0, 0, z), node="fence", ink=.016)
    for y in (.42, .86):
        S.add(box(.08, .12, 4.0, .01), "ov_beamwood", (0, y, 0), node="fence", ink=.014)
    # the valley
    O.hills(S, "near", "ov_terrace", 12, 70, 150, 26, (20, 170), y=-24, trees=90)
    O.hills(S, "near2", "ov_terrace", 15, 75, 150, 15, (-170, 10), y=-2.5, trees=80)
    O.hills(S, "mid", "ov_far_o", 17, 140, 230, 44, (-180, 180), y=-14, sharp=.7, trees=160)
    O.hills(S, "far", "ov_far_b", 23, 240, 350, 82, (-180, 180), y=-12, sharp=.5)
    r = np.random.default_rng(12)
    for k in range(16):                                           # trees and small roofs down the slope
        x, z = r.uniform(13, 34), r.uniform(-24, 26)
        y = -min(.55 * (x - EDGE) ** 1.12, 22)
        maple(S, (x, y - .2, z), r.uniform(4.5, 7), ("ov_mr", "ov_mo", "ov_my")[k % 3], 200 + k, 130)
    P.tufts(S, [(x, 0, z) for x, z in zip(r.uniform(-27, 4.6, 300), r.choice([-3.7, 3.7], 300) + r.normal(0, .45, 300)) if not (-3.4 < x and z > 0)], .28, seed=19)
    P.tufts(S, [(EDGE + q, -.55 * max(0, q) ** 1.12, z) for q, z in zip(r.uniform(-.5, 7, 260), r.uniform(-8, 18, 260))], .36, seed=20)
    leaf = Mesh([(-.07, 0, 0), (0, .012, .05), (.08, 0, 0), (0, .012, -.05)], [[0, 1, 2], [0, 2, 3]])       # fallen leaves
    for k, m in enumerate(("ov_mrm", "ov_mom", "ov_mym", "ov_mrl")):
        S.add(P.both(many(leaf, [((x, .045, z), (0, yw, 0), q) for x, z, yw, q in zip(r.uniform(-26, 4, 95), r.uniform(-3.2, 4.5, 95), r.uniform(0, 360, 95), r.uniform(.7, 1.35, 95))])), m, shadow=False)
    for x, z, q in ((-2.9, 1.5, .8), (-6.4, -1.3, .9), (-.3, 2.4, .6), (-10.2, 1.2, 1.0), (2.2, 5.6, .8)):
        P.puddle(S, (x, .035, z), q, int(abs(x * 10)))
    for x, z, q in ((-13.5, 8.6, .5), (-15.4, 7.8, .7)):
        P.bush(S, (x, 0, z), q, int(abs(x * 9)), "petal_white" if q < .55 else None)
    P.rocks(S, [((x, .02, z), q) for x, z, q in ((-2.4, 4.9, .28), (-4.6, 5.2, .22), (-6.9, 5.0, .34), (-9.4, 5.6, .26))], "ov_stone_l", 12)
    if "rock" in things:
        boulder(S)
        lever(S)
    if "cart" in things:
        cart(S, (-10.5, .03, .4), 0)
        for x, z, y in ((-12.6, -2.1, 0), (-12.5, -1.5, 0), (-12.6, -1.8, .46), (-11.4, -2.2, 0), (-13.8, -2.0, 0)):
            bale(S, (x, y + .03, z), 4)
    if "house_frame" in things:
        frame_house(S, (-20.5, 0, 3.2))
    if "forges" in things:
        forge(S)
    q_ = np.random.default_rng(77)                                # the lawn in front: grass, flowers, leaves
    lawn = [(x, 0, z) for x, z in zip(q_.uniform(-26, -1.6, 420), q_.uniform(3.8, 16, 420)) if z > 6.2 or x > -8.2]
    P.tufts(S, lawn[:260], .26, seed=78)
    L.flowers(S, lawn[260:330], .30, 5, ("petal_white", "petal_yellow"))
    S.add(P.both(many(leaf, [((x, .04, z), (0, 40 * k, 0), 1.2) for k, (x, _, z) in enumerate(lawn)])), "ov_mrm", shadow=False)
    S.node("hang", (0, 0, 0))                                     # carries a person who hangs on the pole
    S.node("slip", (0, 0, 0))                                     # carries people whose feet slide
    S.spot("square", (-14, .03, 1))
    S.spot("bend", (1.9, .03, 8))
    S.spot("barn", (-11.5, .03, -.6))
    S.spot("site", (-20.5, .03, 4.2))
    if "forges" in things:
        S.spot("forge1", (-17, .03, -.5))
        S.spot("forge2", (-10.5, .03, -.5))


def mountainvillage(S):
    want = S.opt.get("with", [])
    bad = [q for q in want if q not in ("rock", "cart", "house_frame", "forges")]
    if bad:
        raise SystemExit(f"mountainvillage: nothing called {', '.join(bad)}; \"with\" takes rock, cart, house_frame, forges")
    if "cart" in want and "forges" in want:
        raise SystemExit("mountainvillage: the cart and its bales stand where the second forge is; take one of the two")
    village(S, want)


def boulderbend(S):
    village(S, ("rock", "cart", "house_frame"))


def forgesquare(S):
    village(S, ("forges",))


# ---------------------------------------------------------------- keys for the plan (import oldvillage in mkplan.py)
POLE_END = 5.28                                                   # metres from the small stone to where a person hangs on the pole


def lever_keys(*keys, fx=FULC[0]):
    """keys = (at, seconds, degrees[, ease]): how steep the long pole stands, its far end up. Returns the keys of `pole` and of `hang`
    (a person with "ride": "hang" hangs on its end, see the notes at the top)"""
    a, h = [], []
    for at, dur, th, *e in keys:
        q = math.radians(th)
        x = dict(at=at, dur=dur, ease=(e or ["smooth"])[0])
        a.append(dict(x, pos=[fx, .295, 0], rot=[0, 0, -th]))
        h.append(dict(x, pos=[round(fx - POLE_END * math.cos(q), 3), round(.295 + POLE_END * math.sin(q), 3), 0]))
    return {"pole": a, "hang": h}


def rock_keys(*keys):
    """keys = (at, seconds, degrees[, ease]): how far the rock is lifted on its left side"""
    return {"boulder": [dict(at=a, dur=d, rot=[0, 0, -q], ease=(e or ["smooth"])[0]) for a, d, q, *e in keys]}


def roll_keys(at=0.0):
    """the rock tips over its edge at `at` seconds, breaks through the fence .9 s later and runs down the hill until 2.5 s"""
    c = lambda x: round(x + at, 3)
    return {"boulder": [dict(at=c(0), dur=.55, rot=[0, 0, -38], ease="in"), dict(at=c(.55), dur=.75, pos=[5.2, -.22, 0], rot=[0, 0, -38], ease="in"),
                        dict(at=c(1.30), dur=1.25, pos=[17.5, -9.0, .8], rot=[0, 0, -38], ease="linear")],
            "rock": [dict(at=c(.55), dur=.75, rot=[0, 0, -245], ease="in"), dict(at=c(1.30), dur=1.25, rot=[0, 14, -930], ease="linear")],
            "fence": [dict(at=c(1.12), dur=.5, pos=[6.6, .9, .5], rot=[40, 20, -120], ease="out"), dict(at=c(1.62), dur=.5, pos=[8.5, -4, .9], rot=[90, 40, -260], ease="in")]}


def beam_keys(*keys, at=(-20.5, 0, 3.2)):
    """keys = (at, seconds, how far 0..1[, ease]): the carpenters' pole goes down and their beam comes up"""
    return {"lever2": [dict(at=a, dur=d, rot=[0, 0, -18 + 30 * u], ease=(e or ["smooth"])[0]) for a, d, u, *e in keys],
            "beam": [dict(at=a, dur=d, pos=[at[0] + 2.2, round(.66 + .38 * u, 3), at[2] + .25], rot=[0, 0, -13 * u], ease=(e or ["smooth"])[0]) for a, d, u, *e in keys]}


def blade_keys(name, pos, rz=0, ry=0, *moves):
    """puts a blade somewhere: pos = where blade and handle meet, rz = degrees its point is up; moves = (at, seconds, pos, rz[, ease])"""
    k = [dict(at=-5, pos=list(pos), rot=[0, ry, rz])]
    for at, dur, p, r, *e in moves:
        k.append(dict(at=at, dur=dur, pos=list(p), rot=[0, ry, r], ease=(e or ["smooth"])[0]))
    return {name: k}


def bend_keys(name, *keys):
    """bends a whole blade: keys = (at, seconds, degrees for each link[, ease]), the first one is how it starts. 0 = straight, 2.1 = a finished curve"""
    out = {}
    for j in range(2, NSEG + 2):
        out[f"{name}_{j}"] = [dict(at=-5, rot=[0, 0, b]) if i == 0 else dict(at=at, dur=dur, rot=[0, 0, b], ease=(e or ["smooth"])[0]) for i, (at, dur, b, *e) in enumerate(keys)]
    return out


def half(pos, rz, curve=2.1):
    """where `brk_b` (the front half) belongs while `brk_a` lies at pos, rz and the blade still looks whole: (pos, rz)"""
    x = y = a = 0.0
    for _ in range(5):
        x, y, a = x + SEG * math.cos(math.radians(a)), y + SEG * math.sin(math.radians(a)), a + curve
    x, y = x + .21 * math.cos(math.radians(a)), y + .21 * math.sin(math.radians(a))
    c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    return [round(pos[0] + x * c - y * s, 3), round(pos[1] + x * s + y * c, 3), pos[2]], round(rz + a, 2)


PLACES = dict(mountainvillage=mountainvillage, boulderbend=boulderbend, forgesquare=forgesquare)
