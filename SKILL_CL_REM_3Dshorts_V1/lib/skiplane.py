"""A ribbed metal ski plane of the 1920s with an open cockpit, and its propellers, built part by part. Everything is original and made by code.
Own materials start with "sp_", the others are the snow kit's.

    skiplane(S, node="plane", at=(0, 0, 0), yaw=0, pitch=11, trim="blue", name="", reg="", prop="F")
        span 11.1 m, 8.4 m long, 3.3 high; nose to +x, the node lies on the snow between the skis
    propeller(kind)         kind "factory" (dark varnish, brass tips) or "handmade" (pale oak, glued boards): (mesh, material) pairs, 2.8 m across,
                            shaft along x, blades along y;  put(S, propeller("factory"), node, at, rot) hangs one on a part
    prop_broken()           (the hub with one whole blade and a stump, the blade that flew off)
    ski(S, node, side)      one wooden ski with its trestle and cords, its zero is the axle end
Moving parts (NAME = the node of the plane):
    NAME                    rot [roll, yaw, pitch]: 11 = parked with its tail down, 7 = running on the snow, -27 = standing on its nose
    NAME_hub                turns about x: rot or spin; on it NAME_propF, NAME_propM, NAME_propB (one is shown, the others wait 80 m down)
    NAME_disc               the haze of a fast propeller; its place is DISC, spin [420, 0, 0]
    NAME_skiL, NAME_skiR    turn on z at the axle: 27 when the plane stands on its nose, so the skis lie flat
The pilot: {"who": "bush_pilot", "at": SEAT, "ride": NAME, "sit": 1, "goggles": 1, "pose": "steer"}
Helpers for the plan: point(p, at, yaw, pitch) (for example point(HUB, ...) for a man who bolts the propeller on), show_keys(node, prop, turning).
How it was played: the engine starts: hub rot 0 to 80 in .3 s, spin 420, then 860, .3 s later the disc takes over. Flying: straight keys with "ease": "linear" and a
    small bob [.3, 1.0, 2.4]; pilot and camera ride with it. Tipping on its nose: pitch 11 to -27 in .42 s ("in"), on to -31 and back. A propeller that breaks:
    propF away and propB there in the same moment, chips and snow at the nose, the loose blade as its own part flying in two keys.
"""
import math
import os

import numpy as np

from kit import Mesh, box, cyl, extrude, lathe, many, sheet, sphere, tube
import snowkit as K
import tex as T
from snowkit import _join, foil_ring, loft, sring

FONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(T.__file__))), "assets", "caption.ttf")
PITCH = 11.0                                                      # degrees the parked plane sits nose up
HUB = (3.22, 1.62, 0.0)                                           # the propeller shaft's end in the plane's own metres
R_PROP = 1.40

SEAT = (1.27, 1.35, 0)                                            # where the pilot sits: "ride": the plane, "sit": 1, "goggles": 1
DISC = (HUB[0] + .03, HUB[1], 0)                                  # where the part NAME_disc belongs while the propeller turns fast


def mats(S):
    """the snow kit's materials and what only the plane needs; skiplane() calls it"""
    if "dural" not in S.mats:
        K.mats(S)
    S.mat("sp_grille", "#ffffff", T.get(S.texdir, "sp_grille", K.tex_grille), .22, .5, bump=.6)


# ---------------------------------------------------------------- propeller
def _blade(R=R_PROP, r0=.10, r1=None, fat=1.0, n=22, m=18, splinter=None, seed=0):
    """one blade along +y; r0..r1 = the part that is built (for broken pieces)"""
    r1 = R if r1 is None else r1
    rr = r0 + (r1 - r0) * (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    rings = []
    rng = np.random.default_rng(seed)
    for r in rr:
        u = r / R
        chord = (.15 + .30 * math.sin(math.pi * min(1, u * .98) ** .82) ** 1.1) * (1 - .55 * max(0, u - .86) / .14) * fat
        chord = max(chord * (1 if u < .985 else .55), .02)
        th = (.150 - .118 * u ** .7) * fat
        beta = math.radians(66 - 44 * u ** .75)
        cx, cz = math.sin(beta), math.cos(beta)
        nx, nz = math.cos(beta), -math.sin(beta)
        s = (1 - np.cos(np.linspace(0, 2 * np.pi, m, endpoint=False))) / 2          # 0 lead .. 1 trail .. 0
        side = np.where(np.arange(m) < m / 2, 1, -1)
        t = th * (1.25 * np.sqrt(np.clip(s, 0, 1)) * (1 - s) ** .8 + .04) * np.where(side > 0, 1.0, .42)
        c = (s - .42) * chord
        rings.append(np.stack([c * cx + side * t * nx, np.full(m, r), c * cz + side * t * nz], 1))
    if splinter == "end":                                         # torn fibres at the far end
        k = np.random.default_rng(seed + 1)
        last = rings[-1].copy()
        for j in range(3):
            q = last.copy()
            q[:, 1] += k.uniform(.02, .16, m) * (j + 1) / 3
            q[:, [0, 2]] = last[:, [0, 2]].mean(0) + (last[:, [0, 2]] - last[:, [0, 2]].mean(0)) * (1 - .30 * (j + 1))
            rings.append(q)
    if splinter == "start":
        k = np.random.default_rng(seed + 2)
        first = rings[0].copy()
        pre = []
        for j in range(3, 0, -1):
            q = first.copy()
            q[:, 1] -= k.uniform(.02, .15, m) * j / 3
            q[:, [0, 2]] = first[:, [0, 2]].mean(0) + (first[:, [0, 2]] - first[:, [0, 2]].mean(0)) * (1 - .30 * j)
            pre.append(q)
        rings = pre + rings
    b = loft(rings, close=True, caps=True)
    # the boards show as bands across the blade: u = along the blade, v = across it (6 bands in .30 m)
    b.uv = np.stack([b.uv[:, 1] * 1.0, b.uv[:, 0] * (1.0 / .62)], 1)
    return b


def _boss(fat=1.0):
    """the thick middle of the propeller with its steel plates, bolts and nut"""
    out = []
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    rings = [np.stack([np.full(20, x), np.cos(a) * r, np.sin(a) * r], 1) for x, r in ((-.11 * fat, .150), (-.085 * fat, .185), (.085 * fat, .185), (.11 * fat, .150))]
    m = loft(rings)
    m.uv = np.stack([m.uv[:, 1] * 2, m.uv[:, 0] * 1.4], 1)
    out.append((m.outward(), "wood"))
    for x in (-.118 * fat, .118 * fat):
        out.append((cyl(.135, .016, seg=20).move((x - .008, 0, 0), (0, 0, -90)), "steel_lt"))
    bolts = [((.132 * fat, math.cos(q) * .095, math.sin(q) * .095), (0, 0, -90), 1.0) for q in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    out.append((many(cyl(.020, .022, seg=6), bolts), "steel"))
    out.append((cyl(.048, .05, seg=6).move((.13 * fat, 0, 0), (0, 0, -90)), "steel"))
    out.append((sphere(.036, 8, 5).move((.185 * fat, 0, 0)), "steel_lt"))
    return out


def propeller(kind="factory"):
    """factory: dark varnished mahogany with brass tips. handmade: pale oak, the glued boards showing as bands"""
    wood = "mahog" if kind == "factory" else "oak_lam"
    fat = 1.0 if kind == "factory" else 1.06
    b = _blade(fat=fat)
    out = [(b, wood), (b.move(rot=(180, 0, 0)), wood)]
    out += [(m, wood if q == "wood" else q) for m, q in _boss(fat)]
    if kind == "factory":                                         # brass sheath on each tip
        tip = _blade(r0=R_PROP * .80, fat=1.03, n=8)
        out += [(tip, "brass_p"), (tip.move(rot=(180, 0, 0)), "brass_p")]
    return out


def prop_broken():
    """the factory propeller after the crash: (hub with one whole blade and a stump), (the blade that flew off)"""
    a = [(_blade(), "mahog"), (_blade(r1=.52, splinter="end", seed=3).move(rot=(180, 0, 0)), "mahog")]
    a += [(m, "mahog" if q == "wood" else q) for m, q in _boss()]
    a.append((_blade(r0=R_PROP * .80, fat=1.03, n=8), "brass_p"))
    piece = [(_blade(r0=.52, splinter="start", seed=4).move((0, -.95, 0)), "mahog"), (_blade(r0=R_PROP * .80, fat=1.03, n=8).move((0, -.95, 0)), "brass_p")]
    return a, piece


def put(S, parts, node, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    for m, mat in parts:
        S.add(m, mat, at, rot, scale, node=node)


# ---------------------------------------------------------------- ski
def ski(S, node, side=1):
    """a wooden ski hanging under the axle: plank with a turned-up tip, steel runner, trestle, check cables. Its own zero is the axle end"""
    L0, L1, w, th, drop = -1.25, 1.45, .38, .05, -.42
    xs = np.r_[np.linspace(L0, .85, 9), np.linspace(.95, L1, 7)]
    ys = .34 * np.clip((xs - .85) / (L1 - .85), 0, 1) ** 1.8
    rings = [np.array([[x, drop + y + th, -w / 2], [x, drop + y + th, w / 2], [x, drop + y, w / 2], [x, drop + y, -w / 2]]) for x, y in zip(xs, ys)]
    m = loft(rings)
    m.uv = m.uv[:, ::-1]
    S.add(m.outward(), "ski_wood", node=node)
    S.add(box(L1 - L0 - .5, .012, .07, .004).move(((L0 + .85) / 2 + .1, drop - .010, 0)), "steel", node=node)                  # runner
    for x in np.linspace(L0 + .2, .7, 6):                         # cross battens with bolts
        S.add(box(.06, .022, w + .02, .006).move((x, drop + th, 0)), "steel", node=node)
    S.add(many(sphere(.016, 6, 4), [((x, drop + th + .026, z), (0, 0, 0), 1.0) for x in np.linspace(L0 + .2, .7, 6) for z in (-.13, .13)]), "steel_lt", node=node)
    S.add(box(.16, .05, w * .7, .01).move((1.36, drop + .30, 0), (0, 0, 32)), "steel", node=node)                               # tip shoe
    for x in (-.42, .42):                                         # trestle legs up to the axle
        for z in (-.12, .12):
            S.add(tube([(x, drop + th, z), (0, -.03, z * .5)], .026, 7), "steel", node=node)
    S.add(tube([(-.42, drop + th + .01, 0), (.42, drop + th + .01, 0)], .022, 6), "steel", node=node)
    S.add(cyl(.075, .16, seg=12).move((0, 0, -.08), (90, 0, 0)), "steel_lt", node=node)                                         # axle box
    S.add(tube([(1.30, drop + .26, 0), (.55, -.02, 0), (.06, .10, 0)], .012, 5), "rope_p", node=node)                           # rubber cord that holds the tip up
    S.add(tube([(L0 + .08, drop + th, 0), (-.5, -.10, 0), (-.06, .08, 0)], .008, 4), "steel", node=node)                         # check cable at the heel
    S.add(many(sphere(.03, 6, 4), [((1.30, drop + .27, 0), (0, 0, 0), 1.0), ((L0 + .08, drop + th + .01, 0), (0, 0, 0), 1.0)]), "steel_lt", node=node)


# ---------------------------------------------------------------- the plane
def text_tex(text, w=1024, h=256, fg="#16161c", font=None, pad=.12):
    """dark letters on nothing, for names painted on metal"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    size = int(h * (1 - 2 * pad))
    font = font or FONT
    f = ImageFont.truetype(font, size)
    while d.textlength(text, font=f) > w * .94 and size > 10:
        size -= 4
        f = ImageFont.truetype(font, size)
    bb = d.textbbox((0, 0), text, font=f)
    d.text(((w - bb[2] - bb[0]) / 2, (h - bb[3] - bb[1]) / 2), text, font=f, fill=fg)
    return np.asarray(im).copy()


def disc_tex(n=512):
    """what a turning propeller looks like: a faint brown haze, stronger where the blades are widest, a thin ring at the tips"""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    a = np.arctan2(yy - n / 2, xx - n / 2)
    al = np.clip(1.6 * r, 0, 1) * np.clip((1 - r) / .10, 0, 1) * (.20 + .11 * np.cos(a * 2) ** 2 + .05 * np.cos(a * 6 + r * 9))
    al += .20 * np.exp(-((r - .93) / .025) ** 2) + .5 * (r < .10)
    im = np.zeros((n, n, 4), np.uint8)
    im[..., :3] = (150, 104, 62)
    im[..., 3] = np.clip(al * 255, 0, 255).astype(np.uint8)
    return im


def skiplane(S, node="plane", at=(0, 0, 0), yaw=0, pitch=PITCH, trim="blue", name="", reg="", prop="F"):
    """the whole plane, nose to +x of its node; the node lies on the snow between the skis. trim = blue or red; name = letters on the nose,
    reg = letters on the tail end of the body; prop = which propeller is on the shaft: F factory made, M made by hand, B broken, None"""
    mats(S)
    S.node(node, at, (0, yaw, pitch))
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), sc=1.0, **k: S.add(m, mat, p, r, sc, node=node, **k)
    dt, pt = "dural_" + trim, "plate_" + trim
    # body: tail, cabin, the step down to the open cockpit
    body = [(-4.95, .05, 1.60, 1.84), (-4.5, .14, 1.46, 1.94), (-4.0, .24, 1.34, 2.04), (-3.0, .42, 1.18, 2.18), (-1.7, .60, 1.05, 2.33), (0.0, .66, 1.0, 2.38), (.74, .66, 1.0, 2.36),
            (.82, .655, 1.0, 1.99), (1.75, .60, 1.03, 1.985), (1.9, .56, 1.06, 2.0)]
    m = loft([sring(*q) for q in body]).outward((0, 1.7, 0))
    A(m, "dural")
    cowl = [(1.9, .565, 1.055, 2.005), (2.5, .48, 1.12, 1.985), (2.95, .37, 1.22, 1.94), (3.08, .27, 1.33, 1.88), (3.12, .16, 1.46, 1.78)]
    m = loft([sring(*q, p=3.0) for q in cowl]).outward((2.5, 1.6, 0))
    m.uv = m.uv * .9
    A(m, pt)
    A(cyl(.065, .12, seg=10).move((3.10, HUB[1], 0), (0, 0, -90)), "steel")                                           # shaft
    # frames: a dark joint and a ring of rivets at every station
    riv, ln = [], []
    for x, w, y0, y1 in ((-3.9, .26, 1.32, 2.05), (-3.0, .42, 1.18, 2.18), (-2.2, .535, 1.10, 2.27), (-1.4, .615, 1.04, 2.34), (-.5, .65, 1.01, 2.37), (.4, .66, 1.0, 2.37), (1.3, .63, 1.02, 1.99)):
        r_ = sring(x, w + .006, y0 - .006, y1 + .006, n=40)
        ln.append(np.vstack([r_, r_[:1]]))
        riv += [(p + [.05, 0, 0], (0, 0, 0), 1.0) for p in sring(x, w + .004, y0 - .004, y1 + .004, n=34)]
    for x in (2.0, 2.52, 2.9):
        k = np.interp(x, [1.9, 2.5, 2.95], [0, 1, 2])
        q = [np.interp(x, [1.9, 2.5, 2.95], [c[j] for c in cowl[:3]]) for j in (1, 2, 3)]
        riv += [(p, (0, 0, 0), 1.0) for p in sring(x, q[0] + .004, q[1] - .004, q[2] + .004, p=3.0, n=26)]
    S.line(ln, .010, node=node)
    A(many(sphere(.013, 6, 4), riv), "steel_lt", shadow=False)
    # engine: six cylinder heads standing out of the cowl, rocker boxes, pushrods, an intake pipe, six exhaust stubs a side
    cx = np.linspace(2.02, 2.80, 6)
    A(many(box(.115, .17, .30, .02), [((x, 1.93, 0), (0, 0, 0), 1.0) for x in cx]), "iron")
    A(many(box(.095, .05, .34, .015), [((x, 2.10, 0), (0, 0, 0), 1.0) for x in cx]), "steel_lt")
    A(many(sphere(.018, 6, 4), [((x + dx, 2.155, z), (0, 0, 0), 1.0) for x in cx for dx in (-.03, .03) for z in (-.12, .12)]), "brass_p")
    A(many(cyl(.011, .2, seg=5), [((x, 1.95, z), (0, 0, 0), 1.0) for x in cx for z in (-.175, .175)]), "steel_lt")
    A(tube([(1.98, 2.06, -.21), (2.84, 2.06, -.21)], .028, 7), "copper")
    A(tube([(1.98, 2.06, .21), (2.84, 2.06, .21)], .020, 7), "brass_p")
    for sd in (-1, 1):
        w_ = np.interp(cx, [1.9, 2.5, 2.95], [.565, .48, .37])
        wx = lambda x: float(np.interp(x, [1.2, 1.9, 2.5, 2.95], [.635, .565, .48, .37]))
        A(_join([tube([(x, 1.74, sd * (wx(x) - .05)), (x - .03, 1.71, sd * (wx(x) + .085))], .034, 8) for x in cx]), "iron")
        A(tube([(2.86, 1.71, sd * (wx(2.86) + .085))] + [(x, 1.71, sd * (wx(x) + .085)) for x in (2.6, 2.3, 2.0)] + [(1.78, 1.66, sd * (wx(1.78) + .10)), (1.55, 1.50, sd * (wx(1.55) + .10)), (1.36, 1.30, sd * (wx(1.36) + .11))],
               [.040, .046, .050, .054, .056, .056, .052], 10), "iron")
        A(cyl(.040, .014, seg=10).move((1.352, 1.292, sd * (wx(1.36) + .111)), (0, 0, 40)), "soot")
        A(many(lathe([(.058, 0), (.066, .012), (.058, .024)], 10), [((x, 1.71, sd * (wx(x) + .085)), (0, 0, 90), 1.0) for x in (2.45, 2.15)]), "steel")
        for x in np.linspace(2.12, 2.72, 7):                      # cooling gills: slats standing open at the back edge
            w = wx(x) * .955
            A(box(.075, .19, .016, .004).move((x, 1.24, sd * (w + .022)), (sd * -10, sd * 24, 0)), pt)
            A(box(.02, .17, .012, .002).move((x - .045, 1.25, sd * (w + .004)), (sd * -10, 0, 0)), "pit")
        for x in (2.0, 2.82):                                     # cowl latches
            A(box(.07, .03, .02, .004).move((x, 1.62, sd * (float(np.interp(x, [1.9, 2.5, 2.95], [.565, .48, .37])) + .01))), "brass_p")
    # radiator across the nose, behind the propeller
    A(box(.09, .36, .56, .012).move((2.98, 1.93, 0)), "brass_p")
    A(box(.10, .29, .49, .004).move((2.98, 1.965, 0)), "sp_grille")
    A(cyl(.035, .05, seg=8).move((2.98, 2.29, .12)), "brass_p")
    A(tube([(2.98, 2.2, -.2), (2.9, 2.12, -.24), (2.82, 2.06, -.21)], .022, 6), "copper")
    # open cockpit: dark well, leather rim, two-pane windscreen, the control wheels
    A(box(.86, .03, 1.02, .01).move((1.27, 1.972, 0)), "pit")
    a = np.linspace(0, 2 * np.pi, 30)
    A(tube(np.stack([1.27 + np.cos(a) * .46, np.full(30, 2.012), np.sin(a) * .56], 1), .042, 7, caps=False), "leather_p")
    for sd in (-1, 1):
        A(box(.03, .30, .44, .006).move((1.76, 2.0, sd * .235), (0, 0, -24)), "glass_p")
        fr = [(1.775, 2.0, sd * .02), (1.65, 2.29, sd * .02), (1.65, 2.29, sd * .46), (1.775, 2.0, sd * .46), (1.775, 2.0, sd * .02)]
        A(tube(fr, .016, 5), "steel")
        A(tube([(1.42, 1.86, sd * .28), (1.36, 2.07, sd * .28)], .014, 5), "steel")
        A(lathe([(.09, 0), (.10, .012), (.09, .024)], 12).move((1.355, 2.07, sd * .28), (0, 0, 68)), "black_p")
    # cabin: three windows a side with frames, a door with hinges and a handle, a step
    for sd in (-1, 1):
        for x in (-1.32, -.52, .28):
            A(box(.50, .40, .05, .02).move((x, 1.74, sd * .655), (sd * -7, 0, 0)), "steel")
            A(box(.43, .33, .055, .02).move((x, 1.775, sd * .662), (sd * -7, 0, 0)), "glass_p")
        dr = [(-.16, 1.12, sd * .672), (-.16, 2.14, sd * .64), (-.92, 2.14, sd * .625), (-.92, 1.12, sd * .665), (-.16, 1.12, sd * .672)]
        S.line([dr], .010, node=node)
        A(box(.10, .03, .03, .006).move((-.28, 1.58, sd * .685)), "brass_p")
        A(many(box(.05, .09, .02, .004), [((-.93, y, sd * .668), (0, 0, 0), 1.0) for y in (1.3, 1.95)]), "steel")
        A(box(.26, .025, .12, .006).move((-.5, .98, sd * .70)), "steel")
        A(tube([(-.62, 1.0, sd * .70), (-.62, 1.12, sd * .66)], .012, 4), "steel")
        A(tube([(-.38, 1.0, sd * .70), (-.38, 1.12, sd * .66)], .012, 4), "steel")
    # wings: thick, low, ribs running front to back; painted tips
    for sd in (-1, 1):
        zs = [.40, 1.5, 2.8, 4.1, 5.05, 5.42, 5.56]
        ch = [2.50, 2.34, 2.10, 1.84, 1.60, 1.20, .50]
        tk = [.38, .34, .27, .20, .15, .10, .03]
        le = [1.02, .96, .86, .74, .62, .44, .08]
        sec = []
        for z, c, t, l in zip(zs, ch, tk, le):
            f = foil_ring(l, c, t)
            sec.append(np.stack([f[:, 0], 1.16 + (z - .4) * math.tan(math.radians(6.0)) + f[:, 1], np.full(len(f), sd * z)], 1))
        split = 4
        for part, mat in ((sec[:split + 1], "dural_w"), (sec[split:], "dural_w_" + trim)):
            w = loft(part).outward(np.mean([q.mean(0) for q in part], 0))
            w.uv = np.stack([w.v[:, 2], w.v[:, 0]], 1)
            A(w, mat)
        y_ = lambda z: 1.16 + (z - .4) * math.tan(math.radians(6.0))
        S.line([[(-.92 + .0, y_(2.8) + .07, sd * 2.8), (-.68, y_(5.0) + .045, sd * 5.0)], [(-.92, y_(2.8) + .07, sd * 2.8), (-1.22, y_(2.8) + .012, sd * 2.8)]], .009, node=node)       # aileron
        rv = [((l - c * u, y_(z) + t * (1.48 * math.sqrt(u) * (1 - u) ** .9 + .02) * 1.25 + .004, sd * z), (0, 0, 0), 1.0)
              for u in (.16, .52) for z, c, t, l in zip(*[np.interp(np.linspace(.7, 5.0, 30), zs, q) for q in (zs, ch, tk, le)])]
        A(many(sphere(.013, 6, 4), rv), "steel_lt", shadow=False)
        A(box(.5, .035, .30, .01).move((.3, 1.36, sd * .92)), "black_p")                                               # wing walk
        A(tube([(1.0, y_(3.4) - .02, sd * 3.4), (1.22, y_(3.4) - .03, sd * 3.4)], .012, 5), "steel")                   # speed tube on the wing
    # tail: stabiliser, fin and rudder in the trim colour
    for sd in (-1, 1):
        sec = []
        for z, c, l in ((.05, 1.20, -3.62), (1.2, 1.02, -3.74), (1.85, .80, -3.90), (2.02, .34, -4.16)):
            f = foil_ring(l, c, .085, 16, 0)
            sec.append(np.stack([f[:, 0], 1.98 + f[:, 1], np.full(len(f), sd * z)], 1))
        w = loft(sec).outward(np.mean([q.mean(0) for q in sec], 0))
        w.uv = np.stack([w.v[:, 2], w.v[:, 0]], 1)
        A(w, "dural_w")
        A(tube([(-3.9, 1.45, sd * .2), (-4.05, 1.94, sd * 1.25)], .018, 5), "steel")
    fin = [(-3.55, 2.02), (-3.95, 2.78), (-4.32, 3.18), (-4.72, 3.34), (-5.06, 3.22), (-5.22, 2.86), (-5.24, 1.86), (-4.96, 1.60), (-4.6, 1.9)]
    A(extrude(fin, .085), dt)
    S.line([[(-4.62, 1.92, .046), (-4.66, 3.33, .046)], [(-4.62, 1.92, -.046), (-4.66, 3.33, -.046)]], .010, node=node)
    A(many(box(.06, .10, .11, .01), [((-4.63, y, 0), (0, 0, 0), 1.0) for y in (2.2, 2.7, 3.1)]), "steel")
    # tail skid
    A(tube([(-4.25, 1.44, 0), (-4.52, .98, 0)], .03, 6), "steel")
    A(box(.46, .04, .14, .012).move((-4.55, .93, 0), (0, 0, pitch)), "ski_wood")
    # undercarriage: two V struts a side, a cross axle, the springs
    for sd in (-1, 1):
        for x in (.72, -.52):
            A(tube([(x, 1.10, sd * .50), (0, .44, sd * 1.10)], .034, 7), "steel")
        A(tube([(.1, 1.2, sd * 1.05), (0, .46, sd * 1.12)], .042, 8), "steel_lt")
        A(many(lathe([(.05, 0), (.058, .012), (.05, .024)], 8), [((.1 - .1 * k, 1.2 - .74 * k, sd * (1.05 + .07 * k)), (sd * -5, 0, 8), 1.0) for k in np.linspace(.25, .7, 7)]), "steel")
    A(tube([(0, .43, -1.16), (0, .43, 1.16)], .032, 8), "steel")
    A(tube([(.72, 1.10, -.5), (0, .44, 1.1)], .010, 4), "steel")
    A(tube([(.72, 1.10, .5), (0, .44, -1.1)], .010, 4), "steel")
    for sd, nm in ((1, "L"), (-1, "R")):
        S.node(f"{node}_ski{nm}", (0, .42, sd * 1.16), (0, 0, -pitch), parent=node)
        ski(S, f"{node}_ski{nm}", sd)
    # the propeller on its shaft
    S.node(node + "_hub", HUB, (0, 0, 0), parent=node)
    for k in ("F", "M", "B"):
        S.node(f"{node}_prop{k}", (0, 0, 0) if k == prop else (0, -80, 0), (0, 0, 0), parent=node + "_hub")
        put(S, prop_broken()[0] if k == "B" else propeller("factory" if k == "F" else "handmade"), f"{node}_prop{k}")
    S.mat("sp_disc", "#ffffff", T.get(S.texdir, "sp_disc", disc_tex), 1.0, .5, alpha=.995)
    S.node(node + "_disc", (HUB[0] + .03, HUB[1] - 80, 0), (0, 0, 0), parent=node)
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    V = np.vstack([[[0, 0, 0]], np.stack([a * 0, np.cos(a) * R_PROP * 1.02, np.sin(a) * R_PROP * 1.02], 1)])
    uv = np.vstack([[[.5, .5]], np.stack([.5 + np.cos(a) * .5, .5 + np.sin(a) * .5], 1)])
    tri = [[0, 1 + k, 1 + (k + 1) % 40] for k in range(40)]
    S.add(Mesh(V, tri, uv=uv) + Mesh(V, [t[::-1] for t in tri], uv=uv), "sp_disc", node=node + "_disc", shadow=False)
    # names painted on the metal, a finger's width off the skin so they never flicker
    if name or reg:
        bx, bw = [q[0] for q in body], [q[1] for q in body]
        W = lambda x: float(np.interp(x, bx, bw))
        col = {"blue": "#2b55a8", "red": "#b5341f"}[trim]
        for txt, key, x0, x1, y0, y1, fg in ((reg, "reg", -3.55, -1.75, 1.50, 1.92, "#17171d"), (name, "name", .80, 1.44, 1.64, 1.88, col)):
            if not txt:
                continue
            tname = T.get(S.texdir, f"sp_{key}_{node}", text_tex, txt, 1024, 240, fg)
            S.mat(f"sp_{key}_{node}", "#ffffff", tname, 1.0, .5, alpha=.995)
            for sd in (1, -1):
                l, r_ = (x0, x1) if sd > 0 else (x1, x0)
                V = [[l, y0, sd * (W(l) * .985 + .022)], [r_, y0, sd * (W(r_) * .985 + .022)], [r_, y1, sd * (W(r_) * .985 + .022)], [l, y1, sd * (W(l) * .985 + .022)]]
                A(Mesh(V, [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), f"sp_{key}_{node}", shadow=False)
    S.spot(node + "_nose", (at[0] + 3.6 * math.cos(math.radians(yaw)), 0, at[2] - 3.6 * math.sin(math.radians(yaw))))


# ---------------------------------------------------------------- keys for the plan (import skiplane in mkplan.py)
GONE = [0, -80, 0]


def point(p, at=(0, 0, 0), yaw=0, pitch=PITCH):
    """where a point of the plane (its own metres, such as HUB) lies in the world when the plane stands at `at`"""
    a, b = math.radians(pitch), math.radians(yaw)
    x, y = p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a)
    return [round(at[0] + x * math.cos(b) + p[2] * math.sin(b), 3), round(at[1] + y, 3), round(at[2] - x * math.sin(b) + p[2] * math.cos(b), 3)]


def show_keys(node="plane", prop="F", turning=False, spin=420):
    """which propeller is seen: F, M, B or None; turning = the haze of a fast propeller in its place (spin = degrees a second)"""
    N = {}
    if turning:
        prop = None
        N[node + "_disc"] = [dict(at=-5, pos=list(DISC), spin=[spin, 0, 0])]
    for k in "FMB":
        N[f"{node}_prop{k}"] = [dict(at=-5, pos=[0, 0, 0] if k == prop else GONE)]
    return N
