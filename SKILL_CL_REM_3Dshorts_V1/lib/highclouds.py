"""the clouds of the sky places and where they stand. Owned apart from the land (skyplace.py); listed in USES of mkplan.py so that a change rebuilds the place"""
import math

import numpy as np

import highsky as HV
import looks

ALSO = dict(highday=("highday", "highmorn"))                             # other looks the same clouds are shown in: only their colours change


def build(S, seed, look, lay):
    """all cloud layers and the battle above them, in clear steps: a row close behind the planes, one leading tower for each main view, paler ones far off, small heaps low over the land.
    The clouds are always drawn behind planes and people. Overhead the sky stays open"""
    r = np.random.default_rng(lay)
    use = ALSO.get(look, (look,))
    HV.mats(S, look, tints=use)
    for k in ("cl_near", "cl_mid", "cl_far", "cl_low"):
        S.node(k, (0, 0, 0))
    for k in ("cl_wall", "cl_front", "cl_wisps"):                 # empty, kept because plans may name them: soft clouds cannot stand in front of a plane
        S.node(k, (0, -400, 0))
    make = lambda key, sd, step, rows: [HV.volume(S, look, f"{key}{k}", sd + k, *q[:3], step, *q[3:], tints=use) for k, q in enumerate(rows)]
    near = make("near", seed, .8, ((56, 26, 30, 4, .35), (66, 20, 30, 5, .60), (46, 28, 28, 3, .5)))
    mid = make("mid", seed + 20, 1.9, ((128, 72, 66, 4, .38), (104, 86, 66, 4, .58), (150, 54, 66, 6, .62)))
    tower = make("tower", seed + 60, 3.0, ((112, 176, 92, 3, .56), (150, 132, 100, 4, .36)))
    far = make("far", seed + 40, 3.6, ((250, 128, 110, 5, .4), (190, 168, 110, 4, .6), (230, 104, 100, 5, .3)))
    bank = make("bank", seed + 50, 3.8, ((330, 84, 110, 7, .5), (280, 116, 110, 5, .35)))
    small = make("low", seed + 80, .4, ((44, 9, 26, 6, .4), (34, 7.5, 22, 5, .6)))
    stand = []

    def spread(node, shapes, rows, free=True):
        """rows (x, y, z, yaw, scale); free: none may stand in another"""
        q = np.array(rows, float)
        at, stay = q[:, :3], np.ones(len(q), bool)
        if free:
            at, stay, stand[:] = HV.apart(shapes, at, q[:, 3], q[:, 4], stand, (60, 0))
            print(f"clouds {node}: {stay.sum()} of {len(q)} stand free", flush=True)
        for i, m in enumerate(shapes):
            k = (np.arange(len(q)) % len(shapes) == i) & stay
            if k.any():
                HV.put(S, [m], at[k], q[k, 3], q[k, 4], node)

    turn = lambda a=16: r.uniform(-a, a)
    way = -1 if look == "highgold" else 1                          # the evening is filmed from the other side of the planes
    polar = lambda az, d, y, yaw, k: (d * math.cos(math.radians(az)), y, d * math.sin(math.radians(az)), yaw, k)      # az from +x towards +z, as the cameras look
    # near: two rows that slide past behind the planes, one with its crowns about as high as the wings, one above it for the cameras that look up; on the lens' own side only deep below
    row = [(x + r.uniform(-9, 9), (-27, -17, -33, -22)[i % 4] + r.uniform(-2, 2), -way * r.uniform(52, 84), turn(), r.uniform(.34, .62)) for i, x in enumerate(np.arange(-240, 480, 46.0))]
    high = [(x + r.uniform(-8, 8), (12, 34, 20, 46)[i % 4] + r.uniform(-3, 3), -way * (66, 92, 78, 104)[i % 4], turn(), (.42, .60, .50, .66)[i % 4]) for i, x in enumerate(np.arange(-250, 330, 44.0))]
    roof = [(x + r.uniform(-8, 8), (66, 88, 74)[i % 3], -way * (62, 88, 74)[i % 3], turn(), (.40, .58, .48)[i % 3]) for i, x in enumerate(np.arange(-230, 0, 70.0))]      # only the steepest cameras see these
    deep = [(x + r.uniform(-10, 10), -52 + r.uniform(-3, 3), way * r.uniform(34, 56), turn(), r.uniform(.45, .7)) for x in np.arange(-150, 290, 110.0)]
    back = [(x, y, way * z, turn(), k) for x, y, z, k in ((-150, -16, 74, .55), (-215, 8, 88, .6), (-95, -30, 70, .45), (-280, -14, 80, .6))]      # behind the raider's shoulder
    spread("cl_near", near, row + high + roof + deep + back, False)
    # middle: the great towers first, where the dive cameras look up into them, then the leading ones for the level views, then the rest
    if way > 0:
        great = [polar(-125, 180, -54, 36, .82), polar(-174, 200, -56, -80, .80), polar(-86, 262, -54, -6, .74)]
        lead = [(86, -48, -215, 6, .92), (330, -42, -70, -14, 1.12), (-290, -44, 60, 12, 1.05), (90, -46, 215, -8, 1.0)]
    else:
        great = [polar(150, 182, -54, -58, .80), polar(176, 215, -56, 80, .9), polar(112, 235, -54, -14, .84)]
        lead = [(86, -48, 215, -6, .92), (330, -42, 70, 14, 1.12), (-290, -44, -60, -12, 1.05), (90, -46, -215, 8, 1.0)]
    spread("cl_mid", tower, great)
    rest = [(x + r.uniform(-30, 30), r.uniform(-50, -34), side * r.uniform(190, 290), turn(18), r.uniform(.6, .95)) for x in (-310, -190, -70, 190, 310, 440) for side in (-1, 1)]
    spread("cl_mid", [mid[1], mid[0], mid[2]], lead + rest)
    a = [(i + r.uniform(-.25, .25)) / 8 * 2 * math.pi for i in range(8)]
    spread("cl_far", far, [(60 + math.cos(q) * R * 1.1, r.uniform(-56, -44), math.sin(q) * R, turn(24), r.uniform(.72, 1.05)) for q in a for R in (r.uniform(400, 480),)])
    a = [(i + r.uniform(-.2, .2)) / 12 * 2 * math.pi for i in range(12)]
    spread("cl_far", bank, [(60 + math.cos(q) * R, r.uniform(-70, -56), math.sin(q) * R, turn(24), r.uniform(.9, 1.25)) for q in a for R in (r.uniform(590, 680),)])
    # low: flat fair-weather heaps over the land, all with their foot at one height; they show how high the planes are.
    spread("cl_low", small, [(-230 + i * 34 + r.uniform(-12, 12), -57 + r.uniform(-1.5, 1.5), (-1, 1, -.35, .5)[i % 4] * r.uniform(36, 120) - 6, turn(20), r.uniform(.6, 1.1)) for i in range(20)]
           + [(x, -57 + r.uniform(-1.5, 1.5), z, turn(20), k) for x, z, k in ((78, -13, .35), (99, 13, .45), (62, -34, .5), (128, 24, .9), (158, -18, .8), (212, 30, 1.0), (58, -66, .9), (128, -78, 1.0))], False)      # these lie below the cameras that look straight down
    HV.battle(S, looks.sun_dir(looks.LOOKS[look]), seed)
