"""An old kingdom's haul road across the desert, about 120 m long: quarry yard (x about -58), a long dry stretch, dunes and a temple front (gate at x = TX).

Lane 1 is z = 0, lane 2 is z = RZ. In each stands a stone giant on a sledge with tow ropes (stonegiant.py): the moving parts sledA and sledB, both at START.
Everything else moves only when the plan says so and is parked under the ground until then:
  sledA_heap, sledA_jug, sledA_pour  (and sledB_...)     the hill of dry sand in front of the runners, the jug a boy pours from, the water (see stonegiant.py)
  wr0.., wrb5 .. wrb40, wrcap     the wet road that grows in front of the sledge
  pr0 .. pr6, sink                 deep footprints that appear one by one; the two holes of somebody who sinks in
  mud, mg0 .. mg19                 a flooded patch and the wet ground that spreads to it
  vats, vats_v0..2, vats_p0..2     a sledge with three water vats that tip out (nilekit.vat_cart, pourwater.pour)
  cup0..5, cup0_w.., cs0.., wetd0a..d    drinking cups that are poured out, their water, their damp spots
  porter, porter_jug               a jug that is carried on foot;   chairR  a carrying chair
  grains, gr_b0_0 .. gr_b2_5       a close look at grains of damp sand far away at GRAINS, with the water that holds them together
Setting: "setup": {"haulroad": {"signs": ["172", "344"]}} = the numbers on the two stones beside the lanes.
How it was played: the haulers lean and step slowly (work haulstep), the sledge moves 0.2 to 0.6 m a second in jerks, sand climbs in front of the runners (sledA_heap, up when dry),
the poured water runs about 1.3 m ahead of the runners and the dark wet strip grows with it; the camera goes level with the sledge.
"""
import math

import numpy as np

import looks
import tex as T
import desert as D
import props as P
import land as L
import kit
from kit import box, cyl, sphere, lathe, tube, ground, many, sheet
import stonegiant as G
import pourwater as WA

import nilekit as DK
import sandtemple as TP

AWAY = (0, -60, 0)                                                # where hidden parts are parked
RZ = -11.0                                                       # lane 2
TX = 62.0                                                        # the temple gate
START = -58.0                                                    # where both giants wait in the quarry yard
PRINTS = (-35.2, 3.9)                                            # the deep footprints start here and run towards +x
DRIP = (-29.4, 3.9)                                              # the damp trail under his dripping jug
JARS = (-21.5, 6.2)                                              # the crew's water jars
MUD = (-.5, RZ)                                                  # where lane 2 is flooded
VATS = (1.6, RZ + 4.6)                                           # his cart of water tubs stands here, tipping into the lane
STELE_A, STELE_B = (-51.5, -4.3), (-49.5, RZ - 5.2)
NCUP = 6
CUP_TIP = -95
SINK_DX = .20                                                    # half the distance between his feet when he stands with the jug
NMG = 20                                                         # steps in which the wet ground spreads under the vats
MUDC = (-30.6, RZ)                                               # middle of the flooded patch
VAT_FEET = [(-33.2 - z, RZ - 4.3 + 2.55) for z in (-1.55, 0.0, 1.55)]   # where the water of the three vats lands
CUP_LIP_Y = .86                                                  # height of a tipped cup's lip
PORTER_JUG = (.40, .84, -.50)                                      # where the carried jug hangs in front of the walking boy


def lane_clear(x, z):
    """True where nothing may lie: the two lanes with their rope crews, a footpath, the standing places"""
    if abs(z) < 3.0 or abs(z - RZ) < 3.6:
        return True
    if -40 < x < -24 and 2.0 < z < 7.5:
        return True
    return False


def _mats(S):
    g = lambda n, f, *a, **k: T.get(S.texdir, "hr_" + n, f, *a, **k)
    S.mat("hr_far", "#ffffff", g("far", T.blotch, "#e0ad66", "#c48a4e", "#f3cf94", 2048, 4, 371, 0), 97.0, .95)
    S.mat("hr_mud", "#ffffff", g("mud4", T.blotch, "#80522a", "#66401f", "#966536", 1024, 6, 381, 0, "#4a2f1b"), 3.2, .80, bump=.35)
    S.mat("hr_mudrim", "#ffffff", g("mudrim", T.blotch, "#8a6440", "#6b4a30", "#a67c52", 512, 5, 383, 40, "#5a3c24"), 2.0, .6, bump=.6)
    S.mat("hr_pond", "#6e5138", rough=.34, alpha=.66)
    S.mat("hr_shine", "#d5dcd8", rough=.25, emit=.06, alpha=.34)
    S.mat("hr_sludge", "#744822", rough=.70)
    S.mat("hr_print", "#93622f", rough=.95)
    S.mat("hr_track", "#ffffff", g("track", T.blotch, "#cf9f60", "#b98748", "#dfb87a", 512, 7, 387, 70, "#a4763a"), 1.6, .95, bump=.6)
    S.mat("hr_bank", "#ffffff", g("bank", T.blotch, "#e0b272", "#cd9c5e", "#eecb90", 512, 7, 389, 0), 2.0, .95)
    S.mat("hr_trackdk", "#a87a42", rough=.95)
    S.mat("hr_printdk", "#6b4320", rough=.95)
    S.mat("hr_faint", "#8a5a30", rough=.6)
    S.mat("hr_rim", "#ffffff", g("rim", T.blotch, "#e3b777", "#c8975a", "#f1cf96", 512, 6, 385, 60, "#b9853f"), 2.0, .95, bump=.5)


def _prints(S):
    """deep footprints in loose sand, and a damp trail where the jug dripped, with only faint prints on it"""
    x0, z0 = PRINTS
    foot = lambda k=1.0: np.array([(x * k, z * k) for x, z in ((-.21, 0), (-.19, .055), (-.12, .075), (-.02, .062), (.07, .085), (.15, .098), (.205, .075), (.225, .02), (.21, -.045), (.15, -.085), (.06, -.075), (-.04, -.045), (-.13, -.065), (-.19, -.05))])
    toes = [(.262, .066, .030), (.275, .022, .026), (.268, -.018, .023), (.250, -.052, .020), (.225, -.080, .018)]

    def flat(p, y):
        q = G._smooth([(x, y, z) for x, z in np.vstack([p, p[:1]])], 3)
        c = q.mean(0)
        return sheet(np.array([[tuple(c)] * len(q), q]), True) + sheet(np.array([[tuple(c)] * len(q), q]), False)

    F_ = .55                                                      # a footprint is F_ * .43 m long
    toe = many(lathe([(1, 0), (.001, 0)], 12), [((x * F_ + .012, .012, z * F_ * 1.05), (0, 0, 0), (r * F_, 1, r * F_)) for x, z, r in toes])
    sole = flat(foot(F_), 0) + toe
    inner = flat(foot(F_ * .80), 0)                               # the lit bottom of the print; the darker edge that stays round it is the shaded wall
    o_ = G._smooth([(x, .0, z) for x, z in np.vstack([foot(F_), foot(F_)[:1]])], 4)
    tg = np.roll(o_[:-1], -1, 0) - np.roll(o_[:-1], 1, 0)
    nr = np.stack([-tg[:, 2], tg[:, 0] * 0, tg[:, 0]], 1) / np.maximum(1e-6, np.linalg.norm(tg, axis=1))[:, None]
    nr = np.vstack([nr, nr[:1]])
    nr *= np.sign((nr * (o_ - o_[:-1].mean(0))).sum())            # outwards
    bank = np.array([o_ + nr * d_ + np.array([0, y_, 0]) for d_, y_ in ((-.002, .015), (.008, .0185), (.020, .019), (.038, .012), (.060, -.004))])
    lip = sheet(bank, True) + sheet(bank, False)
    side = lambda k: 1 if k % 2 else -1
    spots = [((x0 + .56 * k, 0, z0 + .15 * side(k)), (0, 6 * side(k), 0), (1, 1, side(k))) for k in range(7)]
    for k, (p, r, q) in enumerate(spots):                          # each print is a part of its own, so it can appear when he has stepped there
        S.node(f"pr{k}", (0, 0, 0))
        S.add(many(sole, [((p[0], .013, p[2]), r, q)]), "hr_printdk", node=f"pr{k}", shadow=False)
        S.add(many(inner, [((p[0] + .012, .015, p[2] + .014), r, q)]), "hr_print", node=f"pr{k}", shadow=False)
        S.add(many(lip, [((p[0], 0, p[2]), r, q)]), "hr_bank", node=f"pr{k}", shadow=False)
    S.node("sink", AWAY)                                           # the two holes his feet make when he sinks: placed under him, turned to the camera
    ra = np.linspace(0, 2 * np.pi, 25)
    for sx in (-1, 1):
        wob = 1 + .07 * np.sin(3 * ra + sx) + .05 * np.sin(5 * ra + 2 * sx)
        rim_ = lambda r_, y_: np.stack([SINK_DX * sx + .02 + np.cos(ra) * r_ * wob, ra * 0 + y_, np.sin(ra) * r_ * .78 * wob], 1)
        S.add(sheet(np.array([rim_(.115, .012), rim_(.150, .036), rim_(.185, .044), rim_(.235, .030), rim_(.300, .010), rim_(.360, -.012)]), False), "hr_rim", node="sink", shadow=False)      # a low bank of pushed-up sand
        S.add(sheet(np.array([[(SINK_DX * sx + .02, .024, 0)] * 25, rim_(.125, .022)]), False), "hr_printdk", node="sink", shadow=False)       # the hole
    x1, z1 = DRIP                                                 # the damp trail: ragged, rounded at both ends, with only faint prints on it
    L_ = 6.0
    taper = lambda x: math.sqrt(max(0.0, 1 - max(0, 1 - x / .5) ** 2)) * math.sqrt(max(0.0, 1 - max(0, 1 - (L_ - x) / .5) ** 2))
    half = lambda x, s: (.36 + .05 * math.sin(2.3 * x + s) + .035 * math.sin(6.1 * x + 2 * s) + .02 * math.sin(13 * x + s)) * taper(x)
    S.add(G.strip(0, L_, half, 1.35).move((x1, 0, z1)), "gi_damp", (0, .013, 0), shadow=False)
    S.add(G.strip(0, L_, half).move((x1, 0, z1)), "gi_wet", (0, .017, 0), shadow=False)
    S.add(many(sole, [((x1 + .6 + .56 * k, .021, z1 + .13 * side(k)), (0, 5 * side(k), 0), (1, 1, side(k))) for k in range(9)]), "hr_faint", shadow=False)
    S.add(many(sphere(.022, 8, 5), [((x1 + .3 + .37 * k, .022, z1 + .20 * math.sin(k * 1.7)), (0, 0, 0), (1.5, .35, 1.4)) for k in range(15)]), "gi_water", shadow=False)


def _mud(S):
    """the flooded patch: mud with a soft raised edge, puddles standing on it"""
    S.node("mud", AWAY)
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rx, rz = 10.8, 3.15
    f = 1 + .10 * np.sin(a * 3 + 1) + .06 * np.sin(a * 7 + 2)
    ring = np.stack([np.cos(a) * f * rx, a * 0, np.sin(a) * f * rz], 1)
    V = np.array([[(0, .0, 0)] * 40, ring * .5, ring])
    V[1, :, 1], V[2, :, 1] = .0, .0
    S.add(sheet(np.concatenate([V, V[:, :1]], 1), True) + sheet(np.concatenate([V, V[:, :1]], 1), False), "hr_mud", node="mud", shadow=False)
    S.add(G.blob(rx + .55, rz + .42, 3, n=160, amp=.05), "gi_damp", (0, -.006, 0), node="mud", shadow=False)       # damp sand round it: the edge soaks away, no kerb
    S.add(G.blob(rx + .18, rz + .16, 8, n=200, amp=.06), "hr_mudrim", (0, -.003, 0), node="mud", shadow=False)
    ponds = ((-2.6, .9, 1.5), (1.4, -1.0, 1.9), (3.6, 1.1, 1.1), (-.4, -.3, 1.3), (-4.6, -.9, 1.0), (6.3, .6, 1.2), (4.9, -1.5, 1.0), (7.8, -.7, .9), (2.3, 1.9, .8), (5.2, 2.0, .7), (.4, 1.9, .9))
    for k, (x, z, s_) in enumerate(ponds):                        # standing water, each with two slivers of sky in it
        S.add(G.blob(s_, s_ * .50, k, amp=.09).move((x, .012 + .0006 * k, z)), "hr_pond", node="mud", shadow=False)
        for a0_, a1_, w_ in ((212, 296, .30), (312, 336, .20)):
            b_ = np.radians(np.linspace(a0_, a1_, 25))
            f_ = .96 + .09 * np.sin(3 * b_ + k)      # follows the edge of G.blob
            t_ = w_ * np.sqrt(np.maximum(0, 1 - np.linspace(-1, 1, 25) ** 2))
            rows_ = np.array([np.stack([x + np.cos(b_) * f_ * s_ * q_, b_ * 0 + .021 + .0006 * k, z + np.sin(b_) * f_ * s_ * .50 * q_], 1) for q_ in (.86 - .7 * t_, .86 + .3 * t_)])
            S.add(sheet(rows_, True) + sheet(rows_, False), "hr_shine", node="mud", shadow=False)
    q_ = np.random.default_rng(77)
    S.add(many(sphere(.17, 10, 6), [((rx * .86 * r_ * math.cos(a_), -.01, rz * .86 * r_ * math.sin(a_)), (0, float(q_.uniform(0, 180)), 0), (float(q_.uniform(.7, 1.9)), .17, float(q_.uniform(.6, 1.2)))) for a_, r_ in zip(q_.uniform(0, 6.28, 34), np.sqrt(q_.uniform(.05, 1, 34)))]), "hr_sludge", node="mud", shadow=False)
    ring_ = lathe([(.25, -.012), (.20, .018), (.15, .026), (.09, .016), (.001, .014)], 20)
    for j in range(10):                                           # where the haulers stand in it
        at_, _ = G.hauler(j // 3, (-.75, 0, .75)[j % 3], .12)
        S.add(many(ring_, [((-35.0 + at_[0] - MUDC[0] + dx, .0, at_[2] + .03), (0, 40 * j, 0), (1, 1, .8)) for dx in (-.13, .13)]), "hr_sludge", node="mud", shadow=False)


def _mudgrow(S):
    """the wet ground spreading from where the vats empty: mg0 (small) .. mg19, laid one on the other, damp sand running ahead of the mud"""
    c0 = np.mean(np.array(VAT_FEET), 0)
    for k in range(NMG):
        u = k / (NMG - 1)
        c = c0 + (np.array(MUDC) - c0) * .45 * u ** 1.4
        S.node(f"mg{k}", AWAY)
        for o_, m_, dy in ((.30, "gi_damp", 0), (.13, "hr_mudrim", .0005), (0, "hr_mud", .001)):
            S.add(G.blob(1.9 + 3.5 * u + o_, .42 + 2.0 * u + o_ * .8, 3 + .10 * k + o_, n=120, amp=.055).move((c[0], .018 + .0016 * k + dy, c[1])), m_, node=f"mg{k}", shadow=False)


def _pool(S, k):
    """the water still inside vat k while it lies tipped by 70 degrees: a level surface up to the lip. Parts of `vats`: vats_l{k}_0 (full) .. vats_l{k}_4 (nearly gone)"""
    a_ = math.radians(-70)
    ca, sa = math.cos(a_), math.sin(a_)
    px, py, pz = DK.VAT_PIVOT[k]
    rad = lambda y: DK.VAT_R + (DK.VAT_RT - DK.VAT_R) * y / DK.VAT_H - .060
    lip_y = DK.vat_lip(k, 70)[1]
    for q in range(5):
        lev = lip_y + .050 - (.0, .035, .075, .12, .165)[q]
        rows = []
        for y in np.linspace(.125, DK.VAT_H + .010, 26):          # along the vat's own axis: where the level plane cuts the round wall
            u = (lev - py - y * ca) / sa                           # height: py + x sin a + y cos a, x measured from the pivot
            c = u + DK.VAT_R                                       # from the vat's axis
            h = rad(y) ** 2 - c * c
            if h > 0:
                w_ = math.sqrt(h)
                rows.append([(px + u * ca - y * sa, lev, pz + w_ * v) for v in np.linspace(-1, 1, 9)])
        S.node(f"vats_l{k}_{q}", AWAY, parent="vats")
        if len(rows) > 1:
            S.add(sheet(np.array(rows), True) + sheet(np.array(rows), False), "dk_water", node=f"vats_l{k}_{q}", shadow=False)


def _coil(at, r=.30, n=3, seed=0):
    """a coil of rope lying on the sand"""
    q = np.linspace(0, 2 * math.pi * n, 26 * n)
    pts = [(at[0] + (r - .03 * v / 6.28 + .01 * math.sin(5 * v + seed)) * math.cos(v), .035 + .045 * v / 6.28, at[1] + (r - .03 * v / 6.28) * math.sin(v)) for v in q]
    s_ = 1 if seed % 2 else -1
    end = [(at[0] + r, .035, at[1]), (at[0] + r + .03, .035, at[1] - .16 * s_), (at[0] + r + .16, .035, at[1] - .30 * s_), (at[0] + r + .34, .035, at[1] - .27 * s_), (at[0] + r + .46, .035, at[1] - .36 * s_), (at[0] + r + .60, .035, at[1] - .52 * s_)]
    return tube(G._smooth(end, 6), .034, 6) + tube(pts, .034, 6)              # the loose end runs out in a soft bend


def _nearside(S):
    """low things on the near side of the road, so the ground in front of the haulers is a used work place and not empty sand: runner tracks, rope coils, rollers, baskets, stones, tools"""
    q = np.random.default_rng(91)
    # old sledge tracks: pairs of shallow grooves with a soft pushed-up edge, a little off the road
    for z0, x0, x1, w_ in ((3.15, -57, -41.5, .0), (-3.05, -45.5, -26, 1.3), (3.35, -22, -6, 2.1)):
        for dz in (-.0, .86):
            xs = np.linspace(x0, x1, int((x1 - x0) * 5))
            zc = z0 + dz * (1 if z0 > 0 else -1) + .10 * np.sin(xs * .35 + w_) + .015 * np.sin(xs * 3 + dz)
            end = np.clip(np.minimum(xs - x0, x1 - xs) / 1.2, .02, 1)
            e2 = np.clip(end * 1.6, 0, 1)
            wob = 1 + .16 * np.sin(xs * 4.3 + w_ + dz) + .10 * np.sin(xs * 9.7 + 3 * dz) + .06 * np.sin(xs * 21 + w_)
            row = lambda o_, y_: np.stack([xs, y_ * e2 - .012 * (1 - e2), zc + o_ * end * wob], 1)
            S.add(sheet(np.array([row(.17, .008), row(.115, .026), row(.08, .017), row(-.08, .017), row(-.115, .026), row(-.17, .008)]), False), "hr_rim", shadow=False)
            S.add(sheet(np.array([row(.070, .0195), row(-.070, .0195)]), False), "hr_track", shadow=False)
            S.add(sheet(np.array([row(-.040, .0205), row(-.074, .0215)]), False), "hr_trackdk", shadow=False)      # the shaded wall of the groove
    for k, (x, z) in enumerate(((-49.6, 3.9), (-43.9, 4.35), (-39.8, 2.75), (-33.9, 5.75), (-28.4, 5.9))):
        S.add(_coil((x, z), .27 + .04 * (k % 3), 3 - k % 2, k), "gi_rope")
    logs = [((-55.3, .11, 4.3), 14), ((-55.05, .11, 4.62), 18), ((-55.2, .30, 4.45), 15), ((-52.3, .11, 3.5), -20), ((-37.7, .11, 6.4), 8), ((-37.6, .11, 6.75), 4)]
    S.add(many(cyl(.10, 1.5, seg=10).move((0, -.75, 0)), [(p, (0, y_, 90), 1) for p, y_ in logs]), "gi_beam")
    S.add(many(cyl(.082, 1.512, seg=10).move((0, -.756, 0)), [(p, (0, y_, 90), 1) for p, y_ in logs]), "gi_wood", shadow=False)
    bas = lathe([(.17, 0), (.25, .10), (.27, .22), (.25, .27)], 16)
    for k, (x, z, m_) in enumerate(((-47.9, 4.6, "gi_heap"), (-41.8, 4.0, "gi_heap"), (-31.9, 6.1, "gi_heap"), (-24.7, 5.9, "gi_heap"))):
        S.add(bas.move((x, 0, z)), "gi_rope")
        S.add(many(tube([(.262 * math.cos(v), 0, .262 * math.sin(v)) for v in np.linspace(0, 6.284, 21)], .016, 5, False), [((x, y_, z), (0, 0, 0), (s_, 1, s_)) for y_, s_ in ((.08, .93), (.16, 1.01), (.26, .97))]), "gi_beam", shadow=False)
        S.add(lathe([(.245, .0), (.17, .07), (.001, .12)], 14).move((x, .23, z)), m_, shadow=False)
    st = []
    for x0, x1, z0, z1, n in ((-54, -38.5, 3.3, 5.6, 46), (-37.6, -25, 5.2, 7.2, 34), (-56, -20, -4.4, -3.1, 40)):
        for _ in range(n):
            s_ = float(q.uniform(.4, 1.5))
            st.append(((float(q.uniform(x0, x1)), .01, float(q.uniform(z0, z1))), (0, float(q.uniform(0, 360)), float(q.uniform(-20, 20))), (s_ * float(q.uniform(.8, 1.4)), s_ * .62, s_)))
    S.add(many(sphere(.075, 6, 4), st[::2]), "gi_heap")
    S.add(many(sphere(.075, 6, 4), st[1::2]), "gi_alabaster_d")
    for x, z, y_ in ((-45.1, 3.7, 30), (-50.9, 4.5, -35), (-35.0, 6.3, 70)):      # wooden mallets
        S.add(cyl(.095, .30, seg=12).move((0, -.15, 0)).move((x, .095, z), (90, y_, 0)), "gi_wood")
        S.add(cyl(.028, .55, seg=8).move((0, .05, 0)).move((x, .10, z), (0, y_, 88)), "gi_beam")


def _cups(S):
    """the haulers' drinking cups (cup0..), a damp patch for each (wetd0..), and the jug the boy carries on foot (he rides `porter`, the jug is `porter_jug`)"""
    for k in range(NCUP):
        S.node(f"cup{k}", AWAY)
        S.add(lathe([(.075, -.10), (.12, -.03), (.135, .10), (.146, .12)], 16), "gi_clay", node=f"cup{k}")
        S.add(cyl(.118, .008, seg=16).move((0, -.02, 0)), "gi_dark", node=f"cup{k}", shadow=False)
        S.node(f"cup{k}_w", (0, 0, 0), parent=f"cup{k}")
        S.add(cyl(.125, .008, seg=16).move((0, .085, 0)), "gi_water", node=f"cup{k}_w", shadow=False)
        S.node(f"cs{k}", AWAY)                                    # his stream: stands on the ground under the cup's lip
        WA.pour(S, kit, f"cs{k}", f"cs{k}", CUP_LIP_Y, .026, vx=.42, mat="wa_cup")
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        f = 1 + .12 * np.sin(a * 3 + k) + .07 * np.sin(a * 5 + 2 * k)
        for j, s_ in enumerate((.30, .52, .76, 1.0)):              # the patch spreads in four steps
            V = np.array([[(0, 0, 0)] * 29, [(math.cos(q) * w * .62 * s_, 0, math.sin(q) * w * .44 * s_) for q, w in zip(list(a) + [a[0]], list(f) + [f[0]])]])
            S.node(f"wetd{k}{'abcd'[j]}", AWAY)
            S.add(sheet(V, True) + sheet(V, False), "gi_wet", node=f"wetd{k}{'abcd'[j]}", shadow=False)
    S.node("porter", AWAY)
    S.node("porter_jug", PORTER_JUG, parent="porter")
    G.jug(S, "porter_jug")


GRAINS = (96.0, 0.0, 34.0)                                       # the close look at damp sand: a wall of grains, far from the road
GR, NECK = .42, 6


def _grain_at(i, j, back=0):
    return ((i - 2 + (.5 if j % 2 else 0) + .25 * back) * 2.04 * GR, GR + j * 1.77 * GR + .1 * back, -back * 1.7 * GR)


def _grains(S):
    """sand grains seen very close, as big as melons; the water that holds damp grains together is three groups of small bridges (gr_b0..2) the plan brings in"""
    S.mat("gr_grain", "#ffffff", T.get(S.texdir, "hr_grain", T.blotch, "#e6bd7c", "#c99a58", "#f6d9a2", 512, 6, 391, 30, "#b98a48"), .9, .55, bump=.35)
    S.mat("gr_water", "#79c6e8", rough=.05, emit=.20, alpha=.90)
    S.node("grains", GRAINS)
    q = np.random.default_rng(7)
    cells = [(i, j, b) for b in (0, 1) for j in range(5) for i in range(5 if j % 2 == 0 else 4)]
    S.add(many(sphere(GR, 48, 32).move((0, 0, 0), (0, 0, 90)), [(_grain_at(i, j, b), (float(q.uniform(-60, 60)), float(q.uniform(-22, 22)), float(q.uniform(-12, 12))), (float(q.uniform(.97, 1.02)),) * 3) for i, j, b in cells]), "gr_grain", node="grains")
    S.add(many(sphere(GR, 36, 24).move((0, 0, 0), (0, 0, 90)), [((x, .12, z), (0, 0, 0), (1.0, .5, 1.0)) for x in np.arange(-6, 6.1, .8) for z in (.9, 1.7, -2.2)]), "gr_grain", node="grains")
    front = [(i, j) for j in range(5) for i in range(5 if j % 2 == 0 else 4)]
    P0 = {c: np.array(_grain_at(*c)) for c in front}
    pairs = [(a, b) for a in front for b in front if a < b and np.linalg.norm(P0[a] - P0[b]) < 2.2 * GR]
    for g in range(3):
        mine = [pr for n, pr in enumerate(pairs) if n % 3 == g]
        for z_ in range(NECK):                                    # the water creeps in: a thin thread first, then a full round neck that hangs on to both grains
            S.node(f"gr_b{g}_{z_}", AWAY, parent="grains")
            r_ = .135 * ((z_ + 1) / NECK) ** .7
            R_ = GR * .97
            wide = r_ * 1.13 + .005
            d_ = R_ - math.sqrt(R_ ** 2 - wide ** 2) + .030        # how far from the middle the water ends on a grain
            t_ = np.linspace(-1, 1, 15)
            neck = lathe(np.stack([r_ + (wide - r_) * np.abs(t_) ** 1.6, t_ * d_], 1), 40)
            S.add(many(neck, [(tuple((P0[a] + P0[b]) / 2), (0, 0, math.degrees(math.atan2(P0[b][1] - P0[a][1], P0[b][0] - P0[a][0])) - 90), 1) for a, b in mine]), "gr_water", node=f"gr_b{g}_{z_}", shadow=False)


def _backdrop(S):
    D._dunes(S, 1, -118, -230, 13, "dune")
    D._dunes(S, 2, -210, -450, 22, "dune")
    D._dunes(S, 3, 62, 190, 9, "dune")
    for s in (-1, 1):
        D._land(S, [[(s * x, 11 * max(0, math.sin((z + 40) * .045 + x * .03)) * min(1, (x - 150) / 25) - .05, z) for z in np.linspace(-300, 140, 70)] for x in np.linspace(150, 290, 14)], "dune")
    L.mesa(S, (-150, -1, -250), 30, 34, "rock_red", 4)
    L.mesa(S, (150, -1, -270), 38, 26, "rock_red", 6)
    for (x, z, r, h, sq) in ((30, 20, 15, 4.6, .55), (36, -30, 17, 5.4, .6), (12, 30, 12, 3.2, .7), (-8, 34, 16, 4.0, .6)):   # the last dunes before the temple
        m = lathe([(r, 0), (r * .8, h * .22), (r * .52, h * .62), (r * .24, h * .9), (.001, h)], 26).move((0, 0, 0), (0, 0, 0), (1.0, 1, sq))
        S.add(m, "dune", (x, -.05, z))


def haulroad(S):
    S.room = [-115, 125, .05, 80, -125, 62]
    D._mats(S)
    _mats(S)
    G.mats(S)
    looks.dome(S, "sand")
    S.add(ground(620, 700, 1), "hr_far", (0, -.03, -80))
    D._disc(S, (4, 0, -5), 112, 27, "dsand", .04, 5, 0.0)
    _backdrop(S)
    G.giant(S, "sledA", (START, 0, 0), "alabaster", (-.75, .75), 6.4)
    G.giant(S, "sledB", (START, 0, RZ), "granite", (-.75, 0, .75), 5.1, fan=.12)
    _prints(S)
    _mud(S)
    _mudgrow(S)
    _cups(S)
    _grains(S)
    G.wet_road(S)
    if DK:
        DK.mats(S)
        signs = S.opt.get("signs", ("172", "344"))
        DK.stele(S, str(signs[0]), (STELE_A[0], 0, STELE_A[1]), 0)
        DK.stele(S, str(signs[1]), (STELE_B[0], 0, STELE_B[1]), 0)
        DK.quarry(S, (-66, 0, -36), 0, 64, 14, 3)
        DK.nile(S, -78, -230, 230)
        DK.pyramids(S, [(-95, -190, 30), (-48, -205, 21), (118, -185, 25)])
        DK.jar_stand(S, (JARS[0], 0, JARS[1]), 0, 4, 2)
        DK.jar_stand(S, (-44, 0, RZ - 6.5), 20, 5, 3)
        DK.shade(S, (-48.6, 0, RZ + 4.6), 0)
        DK.chair(S, "chairR", AWAY, 0, "#b8442e", True)
        DK.vat_cart(S, "vats", AWAY, -90)
        for k in range(3):                                        # what runs out of the tipped vats, in the water sledge's own metres
            x_, y_, z_ = DK.vat_lip(k, 70)
            WA.pour(S, kit, "vats", f"vats_p{k}", y_ + .06, .19, flat=.42, vx=1.35, mouth=(x_ - .10, z_))
            WA.landing(S, kit, "vats", f"vats_p{k}", x_ - .10 + 1.35 * WA.fall_time(y_ + .06), z_, 3.4)
            _pool(S, k)
        _nearside(S)
        for k, (x, z, yaw, w, d, h) in enumerate(((-40, -22.5, 8, 5.2, 4, 3.0), (-31, -25, -6, 4.2, 3.6, 2.7), (-22, -21.5, 14, 4.6, 3.8, 3.1), (8, -24, -8, 5.5, 4.2, 3.2), (17, -21.5, 6, 4.0, 3.4, 2.6), (-12, 13.5, 172, 4.6, 3.8, 2.8), (-58, 12, 160, 5.0, 4.0, 3.0))):
            DK.hut(S, (x, 0, z), yaw, w, d, h, 11 + k)
        for k, (x, z, n, r) in enumerate(((-35.5, -21, 4, 3.2), (-15, -23.5, 6, 4.5), (1, -20.5, 4, 3.0), (24, -24, 5, 4), (44, -19, 5, 4.5), (-18, 16, 4, 3.0), (30, 14, 5, 4), (-70, -16, 5, 4), (52, 13, 4, 3.5))):
            DK.palm_grove(S, (x, 0, z), n, r, 21 + k)
        for k, (x, z, n, r) in enumerate(((-62, -19, 8, 3.4), (-55, 8.5, 6, 2.8), (-69, 5, 5, 2.4), (-41, 14, 4, 2.0))):
            DK.blocks(S, (x, 0, z), n, r, 31 + k)
        for k, (x, z, yaw) in enumerate(((-60, -6.3, 15), (-54, 8.5, -20), (-38, -5.6, 40), (-64, -15.5, 0))):
            DK.work_gear(S, (x, 0, z), yaw, 41 + k)
        for k, x in enumerate(range(-40, 50, 22)):
            if k:
                DK.banner(S, (x, 0, -4.9), 4.2, "#2f7fb8")
            DK.banner(S, (x + 6, 0, RZ - 4.6), 4.2, "#b8442e")
        DK.scatter(S, -100, 58, -30, 16, lane_clear, 51)
    if TP:
        TP.mats(S)
        TP.build(S, TX, 0.0)
    S.spot("yard", (START + 6, 0, 3))
    S.spot("pass", (-8, 0, 0))
