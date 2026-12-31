"""Four places of an old one-rail railway, with its vehicles: hillstation, bog, cowline, seasidehalt.

Every place but cowline holds all vehicles; a plan parks what a shot does not need (y -60):
  en  the engine with two boilers (monorail.run("en", keys) turns wheels and rods with it)      co  the coach, seats back to back (monorail.passenger)
  wg  the flat wagon with a bay on each side      pn  the piano on the wagon      pz  the same piano on the ground
cowline has a long train of flat wagons wg0 .. wg10 instead. rot x of a vehicle is its lean: + lowers the +z side (monorail.lean_keys writes a lean that settles).
The load hangs left and right of the rail, so a heavy thing on one side wants the same weight on the other: that is what the piano and the cows are for.
bog also has "panniers", two wicker baskets of cabbages that hang on both sides of a pack animal.
Settings: "setup": {"hillstation": {"sign": "BROOKFIELD"}, "seasidehalt": {"sign": "SEAVIEW"}}
How it was played: the wagon leans first a little, then the straps creak, then the men run; side views level with the train; animals on the wagon take "ride": "wg".
"""
import numpy as np

import monorail as TR
import raildress as R
import seasideend as B
import stationbog as I
from kit import lathe, tube


def stock(S, wx=0.0, dirn=1):
    TR.mats(S), R.paint(S)
    TR.flat(S, "wg", wx)
    R.dress_flat(S, "wg")
    TR.piano(S, "pn", TR.bay("N"), 0, parent="wg")                 # the piano on the wagon
    TR.piano(S, "pz", (0, -60, 0), 0)                              # the same piano on the ground
    TR.engine(S, "en", wx + 9.57, dirn=dirn)
    TR.coach(S, "co", wx + 4.45)
    R.dress_coach(S, "co")


def hillstation(S):
    I.hillstation(S); R.hillstation(S); stock(S)


def basket(S, node, z):
    """a round wicker basket with woven rings and a load of cabbages"""
    from kit import sphere
    S.add(lathe([(.001, .02), (.27, .02), (.31, .10), (.35, .46), (.37, .50), (.33, .50), (.29, .12), (.001, .10)], 26).move((0, 0, z)), "rope", node=node, ink=.016)
    for y in (.12, .20, .28, .36, .44):
        a = np.linspace(0, 2 * np.pi, 41)
        r = .315 + .09 * (y - .1) + .012 * np.sin(a * 13 + y * 60)
        S.add(tube(np.stack([np.cos(a) * r, a * 0 + y, z + np.sin(a) * r], 1), .018, 5), "wood", node=node, ink=.004)
    for x, q in ((-.14, .02), (.13, .06), (0, -.13)):
        S.add(sphere(.15, 12, 8).move((x, .50, z + q)), "leaf_light", node=node, ink=.012)


def bog(S):
    I.bog(S); R.moor(S); stock(S)
    y = I.HB(0, 3.4)
    S.node("panniers", (0, float(y) + .62, 3.4))                   # hang on both sides of the camel
    for z in (-.42, .42):
        basket(S, "panniers", z)
    for x in (-.2, .2):
        S.add(tube([(x, .48, .42), (x, .92, .22), (x, 1.02, 0), (x, .92, -.22), (x, .48, -.42)], .024, 6), "wood_dark", node="panniers", ink=.006)


def cowline(S):
    I.bog(S); R.moor(S); TR.mats(S), R.paint(S)
    for k in range(11):
        TR.flat(S, f"wg{k}", -4.0 - 3.7 * k)
        R.dress_flat(S, f"wg{k}", full=False)


def seasidehalt(S):
    B.seasidehalt(S); R.seaside(S); stock(S, B.WX)
