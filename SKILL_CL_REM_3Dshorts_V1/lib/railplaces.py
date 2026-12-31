"""Railway places with real rolling stock. The engine always runs towards +x; every vehicle is a part of its own ("en", "td", "c1", "c2", goods cars b0..b4), so a train can roll, stop and come apart.

railcrossing  late summer: tunnel mouth at x = -46, main line along x at z = 0, a planked street crossing at x = 0, brick town behind, meadow in front; a horse wagon "wg". Look line
winterline    a goods train in a snowy pass, seen from the roofs (walkway ROOF high); the train stands, the land ("scn") runs past to -x. Look snowy
cuttrain      the hero train with its air brake cut open: pump, pipe, drops of air bd0..9, cylinders and shoes under both coaches. Look line
gorgeline     a goods train on a rock shelf over a river; hoses hz0b, hz0f .. between the cars can tear. Look warmday
moderntrain   a long goods train of today at sunrise, wind turbines tb0..3. Look sunset
inventorattic an attic workshop: test wheel "tw" with its brake, valve "tv", drawing "sheet", a model train that comes apart mt0, mt1. Look indoor
bossoffice    a rich railway office: desk, bell "bell", contract "deal", papers pp0..3, crates "boxes" that can be hidden. Look indoor
tunnelface    the end of a tunnel being drilled: drill "dr" with "bit", hose hs0..4, the break-through "hole" with stones rk0..15. Look indoor
bikestreet    a side street and a bicycle "bk" whose brake shoes pa, pb sit on the tyre. Look morning
How it was played: wheels turn by the metres they roll (rolling(...) below writes the keys); a train that brakes stops in one long curve and everybody on it leans; engine smoke is flames kind "engine"
(smoke3d.py), a cloud with depth, never solid puffs; horses are cast kind horse3; people stand on the height the model really has (rail top .34, coach floor, ROOF).
"""
import math

import numpy as np

import airbrake as AK
import groundwork as GW
import houses as HO
import land as L
import looks
import outdoors as O
import props as P
import rollingstock as RO
import skies as SK
import snowkit as KIT
import tex as T
import trains as TR
import woods as WD
import works as WK

HERO = dict(color="#4d5a66", lining="#d9cfb4", number="23", front="pilot", wheels="#4f6b52", beam="#35513f", cab="#7b4a2b")
COACH = dict(color="#6b4a3a", lining="#d8c79a", roof="#4e4a4a", seat="#5a6a4a")
TD, C1, C2, C3 = -8.89, -21.86, -40.64, -59.42                     # middles of tender and coaches behind the middle of the engine
PX = -46.0                                                        # face of the tunnel


def _s(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def crossing_h(x, z):
    """height of the ground"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = .5 * np.sin(x * .21 + z * .13) + .35 * np.sin(z * .31 - x * .09 + 1)
    hill = (15 + 2.2 * n) * _s((PX - 1.5 - x + .10 * np.abs(z)) / 15) + 8.6 * _s((PX + .3 - x) / .8) * _s((np.abs(z) - 2.9) / .4 + (x < PX - 40))
    wings = 7.5 * _s((np.abs(z) - 8.2) / 9) * _s((PX + 13 - x) / 14)
    near = -.10 - .35 * _s((z - 4.5) / 4) + .16 * n * _s((z - 6) / 6) + .9 * _s((z - 17) / 14)
    far = .0 * z
    flat = np.where(z > 2.6, near * _s((z - 2.6) / 1.6), far)
    road = _s((np.abs(x) - 3.2) / 1.5)
    return np.where(x < PX + 14, np.maximum(hill, wings), 0) + flat * road - .02


def train(S, x=0.0, coaches=2):
    """engine, tender and coaches, each its own part so that a train can come apart"""
    e = TR.steam_loco(S, (x, 0, 0), node="en", **HERO)
    t = TR.tender(S, (x + TD, 0, 0), node="td", color=HERO["color"], lining=HERO["lining"], text=HERO["number"])
    m = [e, t]
    for i in range(coaches):
        m.append(TR.coach(S, (x + (C1, C2, C3)[i], 0, 0), node=f"c{i + 1}", **COACH))
    q = [0.0]
    for a, b in zip(m, m[1:]):
        q.append(round(q[-1] + TR.couple(a, b), 3))
    AK.pump(S)
    S.extra_train = q
    want = [0.0, TD, C1, C2, C3][:len(q)]
    if max(abs(a - b) for a, b in zip(q, want)) > .02:
        raise SystemExit(f"set TD, C1, C2, C3 in railplaces.py to {q}")


def railcrossing(S):
    S.room = [-120, 120, .05, 60, -60, 40]
    looks.dome(S, "line"); looks.dome(S, "morning")
    H = crossing_h
    L.mats(S); WK.mats(S)
    GW.mats(S)
    GW.terrain(S, H, -110, 90, -46, 40, step=.5)
    S.mat("tr_far1", "#6f9a63", rough=1); S.mat("tr_far2", "#7fa58f", rough=1); S.mat("tr_far3", "#93b2c0", rough=1)
    O.hills(S, "f1", "tr_far1", 12, 95, 160, 20, (-180, 180), y=-2, trees=170)
    O.hills(S, "f2", "tr_far2", 23, 170, 250, 40, (-180, 180), sharp=.6, y=-2)
    O.hills(S, "f3", "tr_far3", 31, 260, 360, 64, (-180, 180), sharp=.6, y=-2)
    TR.track(S, [(-106, 0), (90, 0)], near=(-6, 0, 22), weeds=.5)
    RO.portal(S, (PX, 0, 0))
    GW.terrain(S, lambda x, z: 0 * x + 9.3 + .12 * np.sin(x), PX - 60, PX - .7, -3.4, 3.4, step=1.0)
    GW.cobbles(S, [(0, -44), (0, -2.0)], 6.2, H, seed=3)
    GW.cobbles(S, [(0, 2.0), (0, 38)], 6.2, H, seed=4)
    RO.planks(S, (0, 0, 0), 6.4)
    RO.warning(S, (4.1, 0, 3.3), 0); RO.warning(S, (-4.1, 0, -3.5), 0)
    train(S, -20.0, 2)
    # ---- the town on the far side
    for x, w, fl, c, tx, fr, aw, sd in ((-33, 7.5, 2, "#a3563f", "SADDLERY", "#5a4632", "cloth_red", 1), (-24.8, 8.0, 3, "#8f4a3c", "HARDWARE", "#3a5a52", "cloth_red", 2), (-15.6, 9.0, 3, "#b98a5e", "DRY GOODS", "#6a3f36", "cloth_red", 3),
                                        (-7.6, 6.0, 2, "#9c5a44", "TOBACCO", "#40563c", "cloth_red", 4), (8.4, 8.0, 3, "#a4614a", "PROVISIONS", "#5b4a36", "cloth_red", 5), (17.4, 9.0, 2, "#c0a077", "FEED & GRAIN", "#4b5a3c", "cloth_red", 6), (27, 8.6, 3, "#8d4d40", "PRINTER", "#33505a", "cloth_red", 7), (37, 9, 2, "#a86b4c", "HOTEL", "#5a3f34", "cloth_red", 8)):
        L.shop(S, (x, 0, -14.5), 0, w, 8.0, fl, c, front=fr, text=tx, awn=aw, seed=sd)
    r = np.random.default_rng(4)
    for i in range(26):
        WK.far_block(S, -40 + i * 4.6 + r.uniform(-1, 1), -38 - 12 * (i % 3) - r.uniform(0, 5), r.uniform(6, 10), 7, r.uniform(8, 17), ("yd_far_a", "yd_far_b", "yd_far_c")[i % 3], r)
    for i, (x, z, h) in enumerate(((-22, -44, 27), (12, -52, 34), (31, -47, 29), (52, -60, 36))):
        WK.chimney(S, (x, 0, z), h, None)
        SK.smoke_column(S, (x, h, z), 24, 2.0, "#77706f", (.55, 0), f"stack{i}", i + 2)
    GW.cobbles(S, [(-38, -9.2), (-3.3, -9.2)], 3.0, H, seed=6); GW.cobbles(S, [(3.3, -9.2), (46, -9.2)], 3.0, H, seed=7)
    L.telegraph(S, [(x, 0, -4.6) for x in range(-40, 75, 16)], 7.2, 0)
    for x in (-29, -12, 13, 24):
        HO.street_lamp_old(S, (x, 0, -7.2), 0, 3.6, lamp=False)
    GW.rail_fence(S, [(-31, -3.2), (-4.6, -3.2)], 1.05, 3, H, seed=2); GW.rail_fence(S, [(4.9, -3.2), (40, -3.2)], 1.05, 3, H, seed=3)
    TR.water_crane(S, (-15.5, 0, 2.9), 180, color="#3d4a44")
    for x, z, k in ((-10.2, 3.6, 1.0), (-10.9, 3.9, .7), (-10.5, 3.7, .6)):
        WK.crate(S, (x, .0 if k > .65 else .8, z), k, k * .8, k * .8, 12 * k)
    WK.timber_stack(S, (15.5, float(H(15.5, 5.6)), 5.6), 0, 7, 4, 5.0, 2)
    # ---- the green side, right up to the lens
    free = lambda x, z: (np.abs(x) > 3.6) & (z > 2.8) & (np.hypot(x - 15.5, (z - 5.6) * 1.8) > 3.4)
    GW.meadow(S, lambda x, z: free(x, z) & (z > 5.4), H, (-40, 40, 5.4, 26), 34000, .46, 2, focus=(0, 8), fall=16)
    GW.lawn(S, lambda x, z: free(x, z) & (z < 5.6), H, (-44, 44, 2.7, 5.7), 26000, .16, 5, focus=(0, 4), fall=16)
    GW.lawn(S, lambda x, z: (np.abs(x) > 3.6) & (z > -7.6) & (z < -2.7), H, (-44, 44, -7.6, -2.7), 16000, .15, 6, focus=(-4, -5), fall=16)
    P = [(x, z) for x, z in zip(r.uniform(-34, 34, 700), r.uniform(5.0, 21, 700)) if abs(x) > 3.9 and np.hypot(x - 15.5, (z - 5.6) * 1.8) > 3.4]
    GW.flowers(S, P, "mixed", H, 1.35, 3)
    WD.grove(S, lambda x, z: (x < PX - 1) & (np.abs(z) > 2) | (x < PX + 10) & (np.abs(z) > 14), (-84, -34, -44, 38), 74, ("round", "spreading", "birch", "spruce"), H, 3, 0, None, "summer", gap=.8)
    WD.grove(S, lambda x, z: (np.abs(x) > 7) & (z > 24), (-40, 70, 24, 40), 26, ("round", "birch", "spreading"), H, 5, 0, None, "summer")
    for x, z, h, k in ((-26, 12.5, 9, "round"), (24, 13.5, 10, "spreading"), (43, 9, 9, "birch"), (-5.4, -11.8, 6.5, "round"), (5.6, -12.2, 7, "round")):
        (WD.birch if k == "birch" else WD.broadleaf)(S, (x, float(H(x, z)), z), h, 3, **({} if k == "birch" else dict(kind=k)))
    RO.dray(S, (0, .33, 0), -90, "wg")
    S.spot("rails", (0, .34, 0))
    S.land = crossing_h


GOODS = [(-1, "#7a5040"), (-11.4, "#5f6b52"), (-21.8, "#6b5a6a"), (-32.2, "#7a5040"), (-42.6, "#55606a")]      # middles of the goods cars; the engine is in front
OLD = dict(color="#3c3a3f", lining="#a89a7a", number="8", front="pilot", wheels="#6a4a3a", beam="#4a3a36", cab="#5c4030")
RX = 14.16                                                        # middle of the engine of the winter train


def pass_h(x, z):
    """winter pass: a shelf for the line, forest slope on the far side, a drop to a frozen valley in front"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = .6 * np.sin(x * .13 + z * .2) + .4 * np.sin(z * .37 - x * .07 + 1)
    up = 26 * _s((-3.6 - z) / 38) * (1 + .10 * n) + .5 * n * _s((-3.6 - z) / 4)
    dn = -11 * _s((z - 3.4) / 22) * (1 + .12 * n) + .3 * n * _s((z - 3.4) / 4)
    return up + dn - .02


def winterline(S):
    """the train stands, the land ("scn") runs past to -x"""
    S.room = [-90, 90, .05, 80, -80, 60]
    looks.dome(S, "snowy")
    GW.mats(S); L.mats(S)
    S.mat("tr_snow", "#ffffff", T.get(S.texdir, "tr_snow", T.snow), 5.0, .6, bump=.3)
    S.mat("tr_p1", "#8fa6bf", rough=1); S.mat("tr_p2", "#aabcd4", rough=1); S.mat("tr_ice", "#b9d3e2", rough=.18)
    P.mats(S)
    O.hills(S, "f1", "tr_p1", 14, 120, 190, 26, (-180, 180), y=-14, sharp=.7)
    S.mat("tr_pks", "#e4ecf8", rough=.8); S.mat("tr_pkr", "#5f7291", rough=.95)
    KIT.peaks(S, 5, 190, 330, 92, "tr_pks", "tr_pkr", y=-14, bare=.40)
    S.node("scn", (0, 0, 0))
    S.into = "scn"
    H = pass_h
    GW.terrain(S, H, -110, 170, -44, 46, mat="tr_snow", step=1.0)
    TR.track(S, [(-110, 0), (170, 0)], near=(0, 0, 1), weeds=0, stones=.3)
    WD.forest_wall(S, [(-105, -13), (165, -13)], 12.0, "conifer", 3, 9.0, H, "winter", .7, leafnode="scn")
    WD.grove(S, lambda x, z: (z < -5.5) & (z > -13) | (z > 15), (-105, 165, -13, 34), 120, ("spruce", "spruce", "pine"), H, 4, 0, None, "winter", .7, .8, leafnode="scn")
    L.telegraph(S, [(x, float(H(x, -4.4)), -4.4) for x in range(-104, 168, 17)], 7.6, 0)
    GW.rail_fence(S, [(-106, 5.0), (166, 5.0)], .95, 2, H, seed=9, node="scn", gap=2.6)
    free = lambda x, z: (z > 5.8) & (z < 14.5)
    WD.grove(S, free, (-105, 165, 5.8, 14.5), 120, ("spruce",), H, 11, 0, 1.25, "winter", .75, 1.6, leafnode="scn")
    WD.grove(S, lambda x, z: (z < -3.6) & (z > -5.6), (-105, 165, -5.6, -3.6), 50, ("spruce",), H, 12, 0, 1.0, "winter", .75, 1.6, leafnode="scn")
    S.into = None
    TR.steam_loco(S, (RX, 0, 0), node="en", **OLD)
    TR.tender(S, (RX + TD, 0, 0), node="td", color=OLD["color"], lining=OLD["lining"], text=OLD["number"])
    for i, (x, c) in enumerate(GOODS):
        RO.goods(S, (x - 5.0 + .0, 0, 0), f"b{i}", c)
    S.spot("roof", (GOODS[0][0] - 5, ROOF, 0))


ROOF = 3.925                                                      # height of the walkway on the goods cars
MODX, MODG = [-12.88, -22.64, -32.4, -42.16, -51.92, -61.68], -17.51       # middles of the modern cars behind the diesel; the gap between the first two


def cuttrain(S):
    AK.cut(S, HERO, COACH, TD, C1, C2)


def gorgeline(S):
    AK.gorge(S, HERO, TD)


def bikestreet(S):
    AK.street(S)


def moderntrain(S):
    AK.modern(S)


def inventorattic(S):
    AK.attic(S)


def bossoffice(S):
    AK.office(S)


def tunnelface(S):
    AK.alp(S)


def rolling(parts, t0, t1, lock=1e9, fps=30):
    """plan keys for vehicles that roll. parts = {node: (X, r, wheels)}: X(t) = metres along x at second t, r = wheel radius, wheels = how many <node>_w parts (4 for coach and tender;
    "en" also moves its driving rods). lock = the second from which braked wheels stand still while the train still slides"""
    n = {}
    for k, (f, r, wh) in parts.items():
        for i in range(int(math.ceil((t1 - t0) * fps)) + 1):
            t = t0 + i / fps
            o = dict(at=round(t - (1 / fps if i else 0), 4), dur=round(1 / fps if i else 0, 4), ease="linear")
            w = f(min(t, lock))
            n.setdefault(k, []).append(dict(o, pos=[round(float(f(t)), 4), 0, 0]))
            if k == "en":
                for q, v in TR.rod_pose(-math.degrees(w / TR.DR), "en").items():
                    n.setdefault(q, []).append(dict(o, **v))
            for q in range(wh):
                n.setdefault(f"{k}_w{q}", []).append(dict(o, rot=[0, 0, round(-math.degrees(w / r), 2)]))
    return n
