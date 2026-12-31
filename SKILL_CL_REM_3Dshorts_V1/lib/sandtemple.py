"""A temple front: avenue of lions, obelisks, two towers with flags, a gate and a court of columns. Made by code, in our cartoon look.

It is built INTO an outdoor desert place that another module owns: call mats(S) and build(S, x0, z0) from that place.
Everything below is given in the temple's own metres: u = x - x0 (along the haul road, +u is the way the sledge travels),
v = z - z0 (across the road), y up, ground y = 0. The gate plane is u = 0.

  u -32 .. -7   approach avenue: pedestals with small lion statues and stone jars at v = +-AVENUE_V, kerb stones, two stelae, palms and shrubs outside
  u -6          two obelisks at v = +-OBELISK_V
  u -2 .. +2    two battered pylon towers and the gate between them (opening GATE_W wide, GATE_H clear), four flag masts in niches
  u +2 .. +28   paved court (top at PAVE_Y) with papyrus columns along both sides and the back, plinth outline at PLINTH_U, steps and a door at the back
  u +28.8 ..    the closed inner temple behind the back wall

The lane |v| < LANE_HALF is free of everything higher than 5 cm from u = -40 to u = +17 (only the lintel crosses it, above GATE_H).
Moving parts: tm_flag0 .. tm_flag3 (the pennants; see FLAG_AT and FLAG_ROT).  Standing points: tm_gate_l, tm_gate_r, tm_court_l, tm_court_r, tm_steps.
"""
import math

import cv2
import numpy as np

import tex as T
from kit import Mesh, box, cyl, extrude, lathe, many, sphere, tube


# ---------------------------------------------------------------- sizes the plan may need (metres, in u / v / y)
X0, Z0 = 55.0, 0.0                                                # default place of the gate plane on the road
LANE_HALF = 2.4                                                   # the lane kept free for the sledge
GATE_W, GATE_H = 5.6, 7.6                                         # clear opening
JAMB_T, JAMB_D = .8, 4.4                                          # gate jambs: thickness across the road, depth along it
LINTEL_TOP, PORTAL_H = 9.05, 9.75                                 # top of the lintel block, top of the gate's cornice
TOWER_W, TOWER_D, TOWER_H = 9.0, 4.0, 10.9                        # one pylon tower at the ground; height of its wall
TOWER_TOP_D, TOWER_IN, TOWER_OUT = 2.9, .35, .65                  # depth at the top; how far the inner and outer ends lean in
TOWER_V0 = GATE_W / 2 + JAMB_T                                    # 3.6: where a tower starts
TOWER_V1 = TOWER_V0 + TOWER_W                                     # 12.6: its outer end at the ground
PYLON_H = TOWER_H + .75                                           # 11.65 with the cornice
NICHE_V, NICHE_W, NICHE_D = (7.9, 10.6), .84, .50                 # flag-mast niches in each tower front
MAST_H = 14.6
OBELISK_U, OBELISK_V, OBELISK_H = -6.0, 6.5, 9.0
AVENUE_U0, AVENUE_U1, AVENUE_V = -30.0, -7.0, 5.2
AVENUE_US = [-29.0 + 3.3 * k for k in range(7)]                   # the pedestals: lion, jar, lion, ... on both sides
COURT_U0, COURT_U1, COURT_W, PAVE_Y = 2.0, 28.0, 22.0, .03
PLINTH_U, PLINTH_L, PLINTH_W, PLINTH_Y = 12.0, 8.0, 4.0, .04       # where the giant stops: 8 m along the road, 4 m across, top 4 cm up
COL_V, COL_US = 8.6, [4.6 + 3.0 * k for k in range(8)]            # side colonnades; the back row stands at u = COL_US[-1]
COL_BACK_V = (3.6, 6.1)
STYLO_Y = .18                                                     # top of the low step the columns stand on
COL_H = 6.2                                                       # column with its abacus
ROOF_Y = STYLO_Y + COL_H + 1.0                                    # 7.38: top of the colonnade roof
WALL_H = 7.4                                                      # court walls
STEPS_U, STEPS_Y = 26.6, .54                                      # the landing before the back door
DOOR_W, DOOR_H = 2.6, 4.4
INNER_U1, INNER_HALF, INNER_H = 40.0, 8.6, 9.2                    # the closed inner temple
SIDEWALL_V = 22.6                                                 # the mud-brick wall beside each tower ends here
FOOT = (-33.0, INNER_U1 + .6, SIDEWALL_V + 1.2)                   # everything stands inside u FOOT[0] .. FOOT[1], |v| < FOOT[2]
FLAG_ROT = (0, 90, 0)                                             # the pennants stream towards -z; swing them about this
SPOTS = {"tm_gate_l": (-2.5, 0.0, -4.3), "tm_gate_r": (-2.5, 0.0, 4.3), "tm_court_l": (8.0, PAVE_Y, -4.5), "tm_court_r": (8.0, PAVE_Y, 4.5),
         "tm_steps": (STEPS_U, STEPS_Y, 0.0)}                     # in u, y, v; l / r as seen walking in from the road

_V = "c"                                                          # part of every painted surface's name; change it when a painter changes
STONE, JOINT = "#c99c66", "#86643f"
OCH, BLU, GRN, YEL, INKC, LINEN, WIG = "#a8452a", "#2a6a9a", "#4c8746", "#d6a238", "#4a2c1c", "#dcc59a", "#2e2226"


# ---------------------------------------------------------------- shapes
def _join(ms):
    n = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + k for m, k in zip(ms, n)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


def _quad(a, b, c, d, inside=None, toward=None, uv=None):
    """a flat four-sided face; it looks away from the point `inside`, or towards the point `toward`"""
    v = np.array([a, b, c, d], float)
    n = np.cross(v[1] - v[0], v[2] - v[0])
    g = (v.mean(0) - np.asarray(inside, float)) if toward is None else (np.asarray(toward, float) - v.mean(0))
    if n @ g < 0:
        v = v[::-1]
        uv = None if uv is None else np.asarray(uv, float)[::-1]
    return Mesh(v, [[0, 1, 2], [0, 2, 3]], uv=uv)


def _both(m):
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _uvs(m, su, sv=1.0):
    m.uv = m.uv * [su, sv]
    return m


def _wrap(m, reps, high, y0=0.0):
    """a lathe shape gets a picture wound round it: `reps` times round, once from y0 to y0 + high"""
    u = m.uv[:, 0]
    m.uv = np.stack([u / (u.max() + 1e-9) * reps, (m.v[:, 1] - y0) / high], 1)
    return m


def _cove(path, out, y0, h, flare, inside, tile=2.0, closed=True, n=6, back=None, toward=None):
    """hollow (cavetto) cornice along a line of (u, v) points; out = the way it leans out at each point (at a corner: the diagonal).
    closed: a ring with a flat top. back: an open run gets a flat top that reaches `back` metres behind the line, and a rear face.
    Returns (the painted hollow, its plain top or None)."""
    prof = [(0.0, 0.0)] + [(flare * (1 - math.cos(t)), h * .80 * math.sin(t)) for t in np.linspace(0, math.pi / 2, n + 1)[1:]] + [(flare, h)]
    V = [0.0] + list(np.linspace(0, .78, n + 1)[1:]) + [1.0]
    P = [np.asarray(p, float) for p in path]
    O = [np.asarray(o, float) for o in out]
    if closed:
        P, O = P + P[:1], O + O[:1]
    L = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(P, P[1:])])]
    pt = lambda k, o, y: np.array([P[k][0] + O[k][0] * o, y0 + y, P[k][1] + O[k][1] * o])
    ms, tops = [], []
    for k in range(len(P) - 1):
        t = (P[k + 1] - P[k]) / (L[k + 1] - L[k])
        ua, ub = float(O[k] @ t), float(O[k + 1] @ t)             # the picture follows the leaning ends, so its stripes stay upright
        for j in range(len(prof) - 1):
            (o0, h0), (o1, h1) = prof[j], prof[j + 1]
            uv = [((L[k] + o0 * ua) / tile, V[j]), ((L[k + 1] + o0 * ub) / tile, V[j]), ((L[k + 1] + o1 * ub) / tile, V[j + 1]), ((L[k] + o1 * ua) / tile, V[j + 1])]
            ms.append(_quad(pt(k, o0, h0), pt(k + 1, o0, h0), pt(k + 1, o1, h1), pt(k, o1, h1), inside=inside, toward=toward, uv=uv))
        if back is not None:
            a, b, c, d = pt(k, flare, h), pt(k + 1, flare, h), pt(k + 1, -back, h), pt(k, -back, h)
            tops.append(_quad(a, b, c, d, toward=(a + c) / 2 + [0, 9, 0]))
            e, f = pt(k + 1, -back, 0), pt(k, -back, 0)
            tops.append(_quad(d, c, e, f, toward=(c + f) / 2 + (d - a) * 9))
    if closed:
        tops.append(_quad(*[pt(k, flare, h) for k in range(4)], toward=(inside[0], 99, inside[2])))
    return _join(ms), (_join(tops) if tops else None)


def _putc(B, *a, top="tm_roof", **k):
    c, t = _cove(*a, **k)
    B.put(c, "tm_cav")
    if t is not None:
        B.put(t, top)


def _fz(m, h):
    """a box h metres high gets the band of signs once over its height (material tm_band)"""
    return _uvs(m, .25 / h, 1 / h)


def _roll(a, b, r=.12, seg=10):
    """round moulding between two points, with a ball at each end so corners close"""
    return tube([a, b], r, seg) + sphere(r * 1.04, 10, 6).move(a) + sphere(r * 1.04, 10, 6).move(b)


def _taper(cu, cv, w0, d0, w1, d1, y0, y1, tile=None, top=False):
    """four leaning faces of a block: w along u, d along v. tile: each face shows the picture once across and once every `tile` metres up"""
    c = (cu, (y0 + y1) / 2, cv)
    K = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    lo = [(cu + a * w0 / 2, y0, cv + b * d0 / 2) for a, b in K]
    hi = [(cu + a * w1 / 2, y1, cv + b * d1 / 2) for a, b in K]
    ms = []
    for k in range(4):
        j = (k + 1) % 4
        uv = None if tile is None else [(0, y0 / tile), (1, y0 / tile), (1, y1 / tile), (0, y1 / tile)]
        ms.append(_quad(lo[k], lo[j], hi[j], hi[k], inside=c, uv=uv))
    if top:
        ms.append(_quad(*hi, toward=(cu, y1 + 9, cv)))
    return _join(ms)


class _Bucket:
    """collects shapes by material and hands each material to the scene once"""

    def __init__(s, S, x0, z0):
        s.S, s.o, s.m, s.adds = S, (x0, 0.0, z0), {}, 0

    def put(s, mesh, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, shadow=True):
        if tuple(at) != (0, 0, 0) or tuple(rot) != (0, 0, 0) or not np.isscalar(scale) or scale != 1.0:
            mesh = mesh.move(at, rot, scale)
        s.m.setdefault((mat, shadow), []).append(mesh)

    def flush(s):
        for (mat, sh), ms in s.m.items():
            s.S.add(_join(ms), mat, s.o, shadow=sh)
            s.adds += 1
        s.m = {}


# ---------------------------------------------------------------- painted surfaces
def _c(h, k=1.0):
    return tuple(int(min(255, max(0, v * k))) for v in T.rgb(h))


def _pl(im, pts, col, line=INKC, w=3):
    p = np.int32(np.round(np.asarray(pts, float) * 8))
    if col is not None:
        cv2.fillPoly(im, [p], _c(col), cv2.LINE_AA, 3)
    if w:
        cv2.polylines(im, [p], True, _c(line), int(w), cv2.LINE_AA, 3)


def _ln(im, pts, col, w, closed=False):
    cv2.polylines(im, [np.int32(np.round(np.asarray(pts, float) * 8))], closed, _c(col), max(1, int(round(w))), cv2.LINE_AA, 3)


def _ci(im, c, r, col, line=INKC, w=3):
    q = (int(round(c[0] * 8)), int(round(c[1] * 8)))
    if col is not None:
        cv2.circle(im, q, int(r * 8), _c(col), -1, cv2.LINE_AA, 3)
    if w:
        cv2.circle(im, q, int(r * 8), _c(line), int(w), cv2.LINE_AA, 3)


def _band(im, y0, y1, col, w=3):
    cv2.rectangle(im, (0, int(y0)), (im.shape[1], int(y1)), _c(col), -1)
    for y in (y0, y1):
        cv2.line(im, (0, int(y)), (im.shape[1], int(y)), _c(INKC), w)


def _blocks(im, y0, y1, k, cols=(BLU, YEL, OCH, YEL, GRN, YEL), x0=0, x1=None):
    """a row of painted blocks"""
    x1 = im.shape[1] if x1 is None else x1
    w = (x1 - x0) / k
    for i in range(k):
        cv2.rectangle(im, (int(x0 + i * w), int(y0)), (int(x0 + (i + 1) * w), int(y1)), _c(cols[i % len(cols)]), -1)
        cv2.rectangle(im, (int(x0 + i * w), int(y0)), (int(x0 + (i + 1) * w), int(y1)), _c(INKC), 3)


_ARC = [(math.cos(a), -math.sin(a)) for a in np.linspace(0, math.pi, 11)]
_GLY = [
    [("c", 0, 0, .34), ("d", 0, 0, .10)],
    [("z", -.22), ("z", 0.0), ("z", .22)],
    [("p", [(-.14, .44), (.02, -.46), (.16, .44)])],
    [("p", [(-.38, .06), (-.2, -.2), (.12, -.16), (.42, .2), (.02, .2)]), ("c", -.26, -.26, .12), ("l", [(-.02, .2), (-.02, .44)]), ("l", [(.12, .2), (.12, .44)]), ("p", [(-.36, -.3), (-.5, -.24), (-.36, -.2)])],
    [("p", [(.4 * x, .2 + .5 * y) for x, y in _ARC])],
    [("p", [(-.36, -.3), (.36, -.3), (.36, .3), (.1, .3), (.1, .06), (-.1, .06), (-.1, .3), (-.36, .3)])],
    [("p", [(-.44, 0), (-.2, -.2), (.2, -.2), (.44, 0), (.2, .18), (-.2, .18)]), ("d", 0, -.01, .11)],
    [("l", [(-.42, .1), (-.25, -.12), (-.05, .1), (.15, -.12), (.32, .05), (.42, -.2)])],
    [("p", [(-.42, -.12), (.42, -.12), (.3, .3), (-.3, .3)]), ("l", [(-.3, .02), (.3, .02)])],
    [("p", [(-.12, -.45), (.1, -.45), (.1, .2), (.42, .2), (.42, .42), (-.12, .42)])],
    [("p", [(-.1, .45), (-.17, -.1), (0, -.46), (.17, -.1), (.1, .45)]), ("l", [(0, .45), (0, -.4)])],
    [("c", 0, -.2, .2), ("p", [(-.05, 0), (.05, 0), (.05, .45), (-.05, .45)]), ("p", [(-.3, .04), (.3, .04), (.3, .14), (-.3, .14)])],
    [("p", [(-.3, .42), (-.3, -.1), (0, -.44), (.3, -.1), (.3, .42)]), ("l", [(-.3, .1), (.3, .1)])],
    [("c", -.2, 0, .16), ("c", .2, 0, .16), ("l", [(-.2, .16), (-.2, .44)]), ("l", [(.2, .16), (.2, .44)])],
]


def _glyph(im, cx, cy, s, k, col):
    """one picture sign of our own, s pixels across"""
    w = max(2, int(s * .055))
    for q in _GLY[k % len(_GLY)]:
        if q[0] == "c":
            _ci(im, (cx + q[1] * s, cy + q[2] * s), q[3] * s, col, w=w)
        elif q[0] == "d":
            _ci(im, (cx + q[1] * s, cy + q[2] * s), q[3] * s, INKC, w=0)
        elif q[0] == "z":
            _ln(im, [(cx + (-.42 + i * .105) * s, cy + (q[1] + (.06 if i % 2 else -.06)) * s) for i in range(9)], INKC, w * 2.6)
            _ln(im, [(cx + (-.42 + i * .105) * s, cy + (q[1] + (.06 if i % 2 else -.06)) * s) for i in range(9)], col, w * 1.2)
        elif q[0] == "p":
            _pl(im, [(cx + a * s, cy + b * s) for a, b in q[1]], col, w=w)
        else:
            _ln(im, [(cx + a * s, cy + b * s) for a, b in q[1]], INKC, w * 1.5)


def _gcol(im, x0, x1, y0, y1, r, rules=True):
    """a column of signs between two drawn rules"""
    cell = x1 - x0
    rows = max(1, int((y1 - y0) / cell))
    step = (y1 - y0) / rows
    cols = (OCH, BLU, GRN, YEL, OCH, BLU)
    for i in range(rows):
        cy = y0 + (i + .5) * step
        if r.random() < .3:
            for d in (-.24, .24):
                _glyph(im, (x0 + x1) / 2 + d * cell, cy, cell * .40, int(r.integers(0, 99)), cols[int(r.integers(0, 6))])
        else:
            _glyph(im, (x0 + x1) / 2, cy, min(cell, step) * .74, int(r.integers(0, 99)), cols[int(r.integers(0, 6))])
    if rules:
        for x in (x0, x1):
            cv2.line(im, (int(x), int(y0)), (int(x), int(y1)), _c(INKC), max(3, int(cell * .035)))


def _fig(im, x, y, h, f=1, pose="walk", kilt=LINEN, crown=None, skin=OCH):
    """a person in the old flat style: head and legs from the side, shoulders from the front. (x, y) = between the feet, h pixels tall, f = +1 faces right"""
    w = max(2, int(h * .011))
    P = lambda a, b: (x + f * a * h, y - b * h)

    def arm(pts):
        q = [P(*p) for p in pts]
        _ln(im, q, INKC, h * .050 + 2 * w)
        _ln(im, q, skin, h * .050)
    if pose in ("walk", "raise"):
        _ln(im, [P(.30, 1.0), P(.30, 0)], INKC, w * 3.4)
        _ln(im, [P(.30, 1.0), P(.30, 0)], YEL, w * 1.6)
    if pose == "raise":
        arm([(-.14, .80), (-.26, .90), (-.22, 1.03)])
        _ln(im, [P(-.22, 1.0), P(-.36, 1.17)], INKC, w * 3)
        _ci(im, P(-.37, 1.18), h * .035, LINEN, w=w)
    else:
        arm([(-.14, .80), (-.16, .66), (-.13, .53)])
    _pl(im, [P(-.09, .49), P(.02, .49), P(-.06, .06), P(.03, .025), P(.03, 0), P(-.17, 0), P(-.165, .06)], skin, w=w)
    _pl(im, [P(-.01, .49), P(.10, .49), P(.19, .06), P(.31, .025), P(.31, 0), P(.115, 0), P(.10, .06)], skin, w=w)
    _pl(im, [P(-.10, .585), P(.10, .585), P(.20, .37), P(-.115, .39)], kilt, w=w)
    _ln(im, [P(.02, .585), P(.10, .40)], INKC, w)
    _ln(im, [P(-.03, .585), P(.0, .39)], INKC, w)
    _pl(im, [P(-.155, .83), P(.155, .83), P(.09, .585), P(-.09, .585)], skin, w=w)
    _pl(im, [P(-.10, .605), P(.10, .605), P(.10, .575), P(-.10, .575)], YEL, w=w)
    _pl(im, [P(-.115, .83), P(.115, .83), P(.06, .76), P(-.06, .76)], BLU, w=w)
    _pl(im, [P(-.03, .875), P(.035, .875), P(.035, .83), P(-.03, .83)], skin, w=w)
    _pl(im, [P(-.09, .965), P(.0, .99), P(.04, .96), P(-.02, .90), P(-.035, .825), P(-.10, .825)], WIG, w=w)
    _ci(im, P(.02, .915), h * .052, skin, w=w)
    _pl(im, [P(.066, .925), P(.092, .905), P(.066, .893)], skin, w=w)
    _pl(im, [P(-.045, .95), P(.02, .985), P(.075, .955), P(.03, .945), P(-.03, .925)], WIG, w=w)
    _ln(im, [P(.022, .922), P(.052, .922)], INKC, w * 1.4)
    if crown:
        _pl(im, [P(-.05, .975), P(.065, .975), P(.085, 1.085), P(-.02, 1.11)], crown, w=w)
        _ci(im, P(.085, 1.0), h * .016, YEL, w=w)
    if pose == "offer":
        arm([(-.14, .80), (.0, .67), (.30, .69)])
        arm([(.14, .80), (.22, .72), (.34, .745)])
        _pl(im, [P(.27 + .1 * a, .765 + .05 * b) for a, b in [(-1, 0), (1, 0), (.7, -1), (-.7, -1)]], YEL, w=w)
        for k, c in enumerate((GRN, OCH, GRN)):
            _ci(im, P(.33 + .045 * k, .79), h * .022, c, w=w)
    elif pose == "carry":
        arm([(.14, .80), (.22, .92), (.12, 1.02)])
        _pl(im, [P(a, b) for a, b in [(-.02, 1.0), (.10, 1.0), (.14, 1.09), (.10, 1.2), (.075, 1.2), (.075, 1.23), (.005, 1.23), (.005, 1.2), (-.02, 1.2), (-.06, 1.09)]], BLU, w=w)
    else:
        arm([(.14, .80), (.21, .69), (.30, .67)])


def _bud(im, cx, y0, y1, wd, col):
    """a pointed bud on a round foot, for the frieze under the cornice"""
    h = y1 - y0
    _pl(im, [(cx - .26 * wd, y1 - .12 * h), (cx - .40 * wd, y0 + .50 * h), (cx, y0), (cx + .40 * wd, y0 + .50 * h), (cx + .26 * wd, y1 - .12 * h)], col, w=4)
    _ci(im, (cx, y0 + .52 * h), wd * .15, YEL, w=3)
    _pl(im, [(cx - .42 * wd, y1), (cx - .42 * wd, y1 - .13 * h), (cx + .42 * wd, y1 - .13 * h), (cx + .42 * wd, y1)], YEL, w=3)


def _reed(im, cx, y0, y1, wd, open_):
    """a marsh plant for the foot of a wall: a stem with an open fan or a closed bud"""
    h = y1 - y0
    _ln(im, [(cx, y1), (cx, y0 + .3 * h)], INKC, 9)
    _ln(im, [(cx, y1), (cx, y0 + .3 * h)], GRN, 5)
    if open_:
        _pl(im, [(cx - .08 * wd, y0 + .36 * h)] + [(cx + .46 * wd * a, y0 + .12 * h + .12 * h * b) for a, b in _ARC[::-1]] + [(cx + .08 * wd, y0 + .36 * h)], GRN, w=4)
        _pl(im, [(cx + .46 * wd * a, y0 + .12 * h + .12 * h * b) for a, b in _ARC], BLU, w=4)
    else:
        _pl(im, [(cx - .14 * wd, y0 + .36 * h), (cx - .2 * wd, y0 + .2 * h), (cx, y0), (cx + .2 * wd, y0 + .2 * h), (cx + .14 * wd, y0 + .36 * h)], BLU, w=4)


def _dry(im):
    """desert stone: the green that the paving painter grows in the joints is turned to dust"""
    x = im.astype(np.float32)
    m = np.clip((x[..., 1] - (x[..., 0] + x[..., 2]) / 2 - 9) / 9, 0, 1)[..., None]
    return np.ascontiguousarray(T.done(x + (T.rgb(JOINT) * (.7 + x.mean(2, keepdims=True) / 400) - x) * m))


def _slabs(*a):
    return _dry(T.slabs(*a))


def _t_block(seed=31, base=STONE, k=4, n=1024):
    return _slabs(base, JOINT, n, k, seed, True, .09, 4, 8)


def _t_pylon(back=False, n=2048):
    """the painted face of a pylon tower; the left edge is the gate side, the top edge is the top. back = the court side (no niches)"""
    im = _slabs(STONE, JOINT, n, 8, 33 + back, True, .07, 4, 10)
    r = np.random.default_rng(7 + back)
    Y = lambda f: int(n * f)
    _blocks(im, 0, Y(.034), 40)
    k = 22
    for i in range(k):
        _bud(im, (i + .5) * n / k, Y(.045), Y(.150), n / k, (BLU, OCH, GRN)[i % 3])
    _band(im, Y(.156), Y(.172), BLU, 4)
    _band(im, Y(.172), Y(.180), YEL, 3)
    if not back:
        hf = .50 * n                                              # the giant figure, 5.4 m tall, looks at the gate
        _fig(im, .235 * n, Y(.815), hf, -1, "raise", crown=YEL)
        _ci(im, (.15 * n, Y(.26)), .028 * n, OCH, w=5)
        _ci(im, (.15 * n, Y(.26)), .040 * n, None, YEL, 6)
        _gcol(im, .022 * n, .072 * n, Y(.20), Y(.80), r)
        _gcol(im, .372 * n, .420 * n, Y(.52), Y(.80), r)
        for j, (ya, yb) in enumerate(((.20, .50), (.51, .81))):
            cv2.rectangle(im, (int(.53 * n), Y(yb) - 8), (int(.727 * n), Y(yb) + 2), _c(OCH), -1)
            _fig(im, .61 * n, Y(yb) - 10, .222 * n, -1, ("offer", "carry")[j])
            _gcol(im, .672 * n, .722 * n, Y(ya + .02), Y(yb - .02), r)
        _gcol(im, .832 * n, .905 * n, Y(.20), Y(.80), r)
        _gcol(im, .915 * n, .988 * n, Y(.20), Y(.80), r)
    else:
        for j, yb in enumerate((.39, .60, .81)):                  # three rows of bearers walk towards the gate
            _band(im, Y(yb) - 6, Y(yb) + 4, OCH, 2)
            for i in range(7):
                x = (.075 + i * .137) * n
                _fig(im, x, Y(yb) - 8, .152 * n, -1, ("carry", "offer", "walk")[(i + j) % 3], kilt=(LINEN, YEL)[(i + j) % 2])
                _gcol(im, x + .062 * n, x + .092 * n, Y(yb - .185), Y(yb - .02), r, rules=False)
    _band(im, Y(.826), Y(.842), OCH, 4)
    _band(im, Y(.842), Y(.850), YEL, 3)
    k = 26
    for i in range(k):
        _reed(im, (i + .5) * n / k, Y(.858), Y(.965), n / k, i % 2 == 0)
    _band(im, Y(.965), n, "#7a3a28", 4)
    return im if back else cv2.convertScaleAbs(im, alpha=1.14, beta=0)   # the road face rarely sees the sun: painted a little lighter


def _t_registers(n=1024):
    """court wall, one row of people 3.7 m high; repeats sideways and upwards"""
    im = np.ascontiguousarray(_t_block(35))
    r = np.random.default_rng(11)
    _blocks(im, 0, .045 * n, 16)
    _band(im, .045 * n, .065 * n, YEL)
    _band(im, .90 * n, .925 * n, BLU)
    _band(im, .925 * n, n, OCH)
    for i in range(3):
        x = (.15 + i / 3) * n
        _fig(im, x, .895 * n, .62 * n, 1, ("offer", "walk", "carry")[i], kilt=(LINEN, YEL, LINEN)[i])
        _gcol(im, x - .145 * n, x - .085 * n, .10 * n, (.44 if i != 1 else .86) * n, r, rules=False)
    return im


def _t_glyphs(n=1024):
    """two columns of signs between rules; repeats"""
    im = np.ascontiguousarray(_t_block(37, "#cda26c", 2))
    r = np.random.default_rng(13)
    for k in range(2):
        _gcol(im, (k * .5 + .11) * n, (k * .5 + .39) * n, 0, n, r, rules=False)
        for x, c, w in ((.025, BLU, 16), (.475, BLU, 16), (.07, INKC, 6), (.43, INKC, 6)):
            cv2.line(im, (int((k * .5 + x) * n), 0), (int((k * .5 + x) * n), n), _c(c), w)
    return im


def _t_frieze(h=512):
    """a long band of signs between coloured stripes, four times as wide as high; repeats sideways"""
    one = cv2.resize(_t_block(39, "#cfa268"), (h, h), interpolation=cv2.INTER_AREA)
    im = np.ascontiguousarray(np.tile(one, (1, 4, 1)))
    r = np.random.default_rng(17)
    _band(im, 0, .10 * h, BLU, 4)
    _band(im, .10 * h, .17 * h, YEL, 3)
    _band(im, .83 * h, .90 * h, YEL, 3)
    _band(im, .90 * h, h, OCH, 4)
    k = 7
    for i in range(k):
        _glyph(im, (i + .5) * 4 * h / k, .50 * h, .50 * h, int(r.integers(0, 99)), (OCH, BLU, GRN, OCH, BLU, YEL, GRN)[i])
    return im


def _t_cavetto(n=512):
    """the hollow cornice: upright painted leaves, a plain band along the top; repeats sideways"""
    im = np.zeros((n, n, 3), np.uint8)
    im[:] = _c("#c89c5c")
    k = 8
    w = n / k
    for i in range(k):
        col = (BLU, OCH, GRN, OCH)[i % 4]
        x0, x1 = i * w + w * .14, (i + 1) * w - w * .14
        _pl(im, [(x0, n), (x0, .34 * n)] + [((x0 + x1) / 2 + (x1 - x0) / 2 * a, .34 * n + (x1 - x0) / 2 * b) for a, b in _ARC[::-1]] + [(x1, .34 * n), (x1, n)], col, w=5)
        _ln(im, [((x0 + x1) / 2, n), ((x0 + x1) / 2, .32 * n)], col == BLU and "#8fc0dc" or YEL, 3)
    _band(im, 0, .20 * n, "#d2a444", 5)
    cv2.line(im, (0, int(.10 * n)), (n, int(.10 * n)), _c(OCH), 8)
    g = (T.noise(n, 6, 21, 4) - .5) * 26
    return T.done(im.astype(np.float32) + g[..., None])


def _t_roll(n=512):
    """the round moulding: bindings wound round a bundle; the picture runs along it"""
    im = np.zeros((n, n, 3), np.uint8)
    im[:] = _c("#c9a052")
    for k in range(2):
        x = k * n / 2
        for d in range(0, int(n / 2), int(n / 14)):
            if d > n * .14:
                _ln(im, [(x + d, 0), (x + d + n * .10, n)], "#8a6a34", 7)
        cv2.rectangle(im, (int(x), 0), (int(x + n * .10), n), _c((BLU, OCH)[k]), -1)
        for q in (0, .10):
            cv2.line(im, (int(x + q * n), 0), (int(x + q * n), n), _c(INKC), 6)
    return im


def _t_granite(seed=41, base="#a86c56", dark="#724438", light="#c8927a", n=1024):
    return T.blotch(base, dark, light, n, 7, seed, 260, "#4a3236")


def _t_obelisk(w=512):
    """one face of the obelisk shaft: rose granite with a cut column of signs; four times as high as wide, repeats upwards"""
    one = cv2.resize(_t_granite(), (w, w), interpolation=cv2.INTER_AREA)
    im = np.ascontiguousarray(np.tile(one, (4, 1, 1)))
    r = np.random.default_rng(19)
    for x in (.16, .84):
        cv2.line(im, (int(x * w), 0), (int(x * w), 4 * w), _c("#4a2c2c"), 10)
        cv2.line(im, (int(x * w) + 7, 0), (int(x * w) + 7, 4 * w), _c("#d0a08c"), 4)
    for i in range(7):
        cy = (i + .5) * 4 * w / 7
        k = int(r.integers(0, 99))
        _GLYC = "#d9ae84"
        _glyph(im, .5 * w, cy, .50 * w, k, _GLYC)
    return im


def _t_column(n=1024):
    """a papyrus column unrolled: the picture goes four times round; bottom = the foot, top = the top of the bud capital"""
    im = np.ascontiguousarray(_t_block(43, "#cfa468", 2))
    r = np.random.default_rng(23)
    Y = lambda v: int(n * (1 - v))                                # v = height / 5.9 m
    for k in range(2):                                            # stems of the bundle
        for d in (.0, .25):
            x = int((k * .5 + d) * n)
            cv2.line(im, (x, Y(.745)), (x, Y(.16)), _c("#9a7646"), 7)
            cv2.line(im, (x + 6, Y(.745)), (x + 6, Y(.16)), _c("#e0bd84"), 3)
    for k in range(4):                                            # leaves round the foot
        x0, x1 = k * n / 4, (k + 1) * n / 4
        _pl(im, [(x0 + 6, Y(.046)), ((x0 + x1) / 2, Y(.165)), (x1 - 6, Y(.046))], (OCH, YEL)[k % 2], w=5)
        _ln(im, [((x0 + x1) / 2, Y(.046)), ((x0 + x1) / 2, Y(.15))], INKC, 3)
    cv2.rectangle(im, (0, Y(.046)), (n, n), _c("#b98f62"), -1)
    cv2.line(im, (0, Y(.046)), (n, Y(.046)), _c(INKC), 5)
    _band(im, Y(.555), Y(.535), BLU, 4)                           # the picture band half way up
    _band(im, Y(.535), Y(.525), YEL, 3)
    _band(im, Y(.385), Y(.375), YEL, 3)
    _band(im, Y(.375), Y(.355), OCH, 4)
    cv2.rectangle(im, (0, Y(.525)), (n, Y(.385)), _c("#d6b074"), -1)
    for k in range(2):
        _fig(im, (k * .5 + .16) * n, Y(.388), (.525 - .392) * n * .86, 1, ("offer", "walk")[k])
        _gcol(im, (k * .5 + .33) * n, (k * .5 + .45) * n, Y(.522), Y(.39), r, rules=False)
    for k, c in enumerate((BLU, YEL, OCH, GRN, BLU)):             # five bindings under the capital
        _band(im, Y(.745 + (k + 1) * .0118), Y(.745 + k * .0118), c, 3)
    cv2.rectangle(im, (0, 0), (n, Y(.806)), _c(GRN), -1)          # the bud: sepals
    for k in range(4):
        x0, x1 = k * n / 4, (k + 1) * n / 4
        _pl(im, [(x0 + 8, Y(.806)), (x0 + 22, Y(.93)), ((x0 + x1) / 2, Y(.992)), (x1 - 22, Y(.93)), (x1 - 8, Y(.806))], (BLU, "#3f7a8a")[k % 2], YEL, 7)
        _ln(im, [((x0 + x1) / 2, Y(.806)), ((x0 + x1) / 2, Y(.97))], YEL, 4)
    cv2.line(im, (0, Y(.806)), (n, Y(.806)), _c(INKC), 5)
    return im


def _t_feather(n=256):
    im = np.zeros((n, n, 3), np.float32) + 226
    for k in range(4):
        x = int(k * n / 4)
        cv2.line(im, (x, 0), (x, n), (120, 112, 104), 7)
        cv2.line(im, (x + int(n / 8), 0), (x + int(n / 8), n), (190, 184, 176), 3)
    return T.done(im * (.92 + .16 * T.noise(n, 5, 27, 3))[..., None])


def _t_cloth(n=512):
    """a pennant: the hoist is the left edge"""
    im = np.zeros((n, n, 3), np.float32) + 232
    cv2.rectangle(im, (0, 0), (int(.07 * n), n), (150, 142, 128), -1)
    cv2.rectangle(im, (int(.10 * n), 0), (int(.125 * n), n), (176, 168, 150), -1)
    for y in (.22, .78):
        cv2.line(im, (0, int(y * n)), (n, int(y * n)), (170, 160, 142), 12)
    im *= (.88 + .2 * T.noise(n, 4, 29, 4) + .06 * T.strokes(n, 300, 80, 6, 0, .2, 3))[..., None]
    return T.done(im)


def _t_plinth(h=512):
    """the place where the giant will stand, seen from above: dark stone, a cut border, signs along both long sides; twice as long as wide"""
    one = cv2.resize(T.blotch("#7d6660", "#55443f", "#9c8478", 1024, 6, 47, 420, "#3c3032"), (h, h), interpolation=cv2.INTER_AREA)
    im = np.ascontiguousarray(np.tile(one, (1, 2, 1)))
    r = np.random.default_rng(29)
    W = 2 * h
    for d, c, t in ((.035, "#3a2a26", 12), (.050, "#b89a84", 5), (.20, "#3a2a26", 9), (.212, "#b89a84", 4)):
        cv2.rectangle(im, (int(d * h), int(d * h)), (int(W - d * h), int(h - d * h)), _c(c), t)
    for y in (.125, .875):
        for i in range(9):
            _glyph(im, (i + .5) * (W - .3 * h) / 9 + .15 * h, y * h, .11 * h, int(r.integers(0, 99)), "#c8a888")
    for x in (.25, .5, .75):
        cv2.line(im, (int(x * W), int(.21 * h)), (int(x * W), int(.79 * h)), _c("#3a2a26"), 7)
        cv2.line(im, (int(x * W) + 6, int(.21 * h)), (int(x * W) + 6, int(.79 * h)), _c("#a48a78"), 3)
    cv2.line(im, (int(.21 * h), h // 2), (int(W - .21 * h), h // 2), _c("#3a2a26"), 7)
    return im


def _t_jar(n=512):
    """a stone jar unrolled: painted bands and a row of signs round the belly"""
    im = cv2.resize(T.blotch("#c9a070", "#a37c52", "#e0bc8a", 1024, 6, 51, 200, "#8a6844"), (n, n), interpolation=cv2.INTER_AREA)
    im = np.ascontiguousarray(im)
    r = np.random.default_rng(31)
    Y = lambda v: int(n * (1 - v))
    _band(im, Y(.80), Y(.74), BLU, 4)
    _band(im, Y(.74), Y(.71), YEL, 3)
    _band(im, Y(.36), Y(.33), YEL, 3)
    _band(im, Y(.33), Y(.27), OCH, 4)
    for i in range(3):
        _glyph(im, (i + .5) * n / 3, Y(.535), .26 * n, int(r.integers(0, 99)), (OCH, BLU, GRN)[i])
    _band(im, Y(.06), n, "#8a5a3a", 3)
    return im


def _t_stripes(a, b, n=256, k=8):
    im = np.zeros((n, n, 3), np.uint8)
    for i in range(k):
        cv2.rectangle(im, (0, int(i * n / k)), (n, int((i + 1) * n / k)), _c((a, b)[i % 2]), -1)
        cv2.line(im, (0, int(i * n / k)), (n, int(i * n / k)), _c(INKC), 3)
    return im


def _t_door(n=1024):
    return np.ascontiguousarray(np.rot90(T.planks("#8a5632", n, 5, 53, "#3a2216", False)))


def mats(S):
    """the temple's materials and painted surfaces; safe to call twice"""
    if "tm_wall" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "tm_" + name + _V, fn, *a, **k)
    blk = g("block", _t_block)
    S.mat("tm_wall", "#ffffff", blk, 3.2, .92, bump=.75)
    S.mat("tm_niche", "#b98f6a", blk, 3.2, .95, bump=.75)
    S.mat("tm_pylon", "#ffffff", g("pylon", _t_pylon), 1.0, .9, bump=.85)
    S.mat("tm_pylonb", "#ffffff", g("pylonb", _t_pylon, True), 1.0, .9, bump=.85)
    S.mat("tm_reg", "#ffffff", g("reg", _t_registers), 3.7, .9, bump=.8)
    S.mat("tm_glyph", "#ffffff", g("glyph", _t_glyphs), 1.6, .9, bump=.85)
    S.mat("tm_band", "#ffffff", g("frieze", _t_frieze), 1.0, .9, bump=.8)
    S.mat("tm_cav", "#ffffff", g("cav", _t_cavetto), 1.0, .85, bump=.6)
    S.mat("tm_roll", "#ffffff", g("roll", _t_roll), 1.0, .85, bump=.6)
    S.mat("tm_granite", "#ffffff", g("granite", _t_granite), 2.2, .6, bump=.4)
    S.mat("tm_obel", "#ffffff", g("obel", _t_obelisk), 1.0, .5, bump=.9)
    S.mat("tm_tip", "#6b4526", rough=.32, metal=.75)
    S.mat("tm_col", "#ffffff", g("col", _t_column), 1.0, .85, bump=.7)
    S.mat("tm_pave", "#ffffff", g("pave", _slabs, "#b98e60", "#6c5436", 2048, 4, 57, True, .13, 6, 14), 3.0, .9, bump=.8)
    S.mat("tm_roof", "#ffffff", g("roof", _slabs, "#b08a5e", "#6c5436", 1024, 2, 59, False, .10, 6, 8), 3.4, .95, bump=.7)
    S.mat("tm_plinth", "#ffffff", g("plinth", _t_plinth), 1.0, .55, bump=.8)
    S.mat("tm_mud", "#ffffff", g("mud", T.bricks, "#a67648", "#8a6842", 1024, 10, 61), 2.4, .98, bump=.7)
    S.mat("tm_door", "#ffffff", g("door", _t_door), 1.3, .7, bump=.7)
    S.mat("tm_bronze", "#a6743a", rough=.42, metal=.7)
    S.mat("tm_gold", "#d6a23a", rough=.36, metal=.8)
    ft = g("feather", _t_feather)
    for k, c in (("b", "#2c7c8e"), ("r", "#b4472c"), ("g", "#d8a63a")):
        S.mat("tm_feath_" + k, c, ft, .5, .7, bump=.7)
    S.mat("tm_sun", "#c8482a", rough=.5)
    S.mat("tm_blue", "#ffffff", g("blue", T.blotch, "#2c5c86", "#1f4468", "#3f7aa6", 1024, 6, 63), 2.0, .85, bump=.3)
    ct = g("cloth", _t_cloth)
    for k, c in (("r", "#c23c2a"), ("b", "#2e78aa"), ("y", "#d9a83a")):
        S.mat("tm_cloth_" + k, c, ct, 1.0, .9)
    S.mat("tm_bark", "#ffffff", g("bark", T.planks, "#8d6a48", 1024, 9, 45, "#4a3122", False), .9, .95, bump=.8)
    for k, c in (("tm_leaf", "#4f9438"), ("tm_leaf_d", "#2f6f36"), ("tm_leaf_l", "#8cb848"), ("tm_date", "#b8672e"), ("tm_soil", "#5f4630"), ("tm_clay", "#b8623a"),
                 ("tm_food", "#c98a3c"), ("tm_coal", "#2c2426")):
        S.mat(k, c, rough=.85)
    S.mat("tm_rock", "#ffffff", g("rock", T.blotch, "#a98a66", "#7c6248", "#c4a47c", 1024, 6, 65, 160, "#6a543e"), 1.6, .95, bump=.6)
    S.mat("tm_jar", "#ffffff", g("jar", _t_jar), 1.0, .6, bump=.6)
    S.mat("tm_nemes", "#ffffff", g("nemes", _t_stripes, BLU, YEL), .42, .7, bump=.4)


# ---------------------------------------------------------------- the pylon
def _tp(a, b, y, s, inset=0.0):
    """a point of a pylon tower: a = -1 road face .. +1 court face, b = 0 at the gate .. 1 at the outer end, s = which tower (-1 / +1)"""
    t = y / TOWER_H
    hd = (TOWER_D + (TOWER_TOP_D - TOWER_D) * t) / 2
    va, vb = TOWER_V0 + TOWER_IN * t, TOWER_V1 - TOWER_OUT * t
    return np.array([a * hd + inset, y, s * (va + (vb - va) * b)])


def _niches():
    return [(v - TOWER_V0) / TOWER_W for v in NICHE_V], NICHE_W / 2 / TOWER_W


def mast_line(s, k):
    """foot and top of flag mast k (0 inner, 1 outer) of tower s, in u, y, v"""
    bs, _ = _niches()
    p0, p1 = _tp(-1, bs[k], 0, s, NICHE_D * .52), _tp(-1, bs[k], TOWER_H, s, NICHE_D * .52)
    return p0, p0 + (p1 - p0) * MAST_H / TOWER_H


FLAG_AT = [tuple(float(round(q, 3)) for q in mast_line(s, k)[1] - [0, .12, 0]) for s, k in ((-1, 1), (-1, 0), (1, 0), (1, 1))]   # tm_flag0..3 in u, y, v, from -v to +v


def _tower(B, s):
    H = TOWER_H
    c = _tp(0, .5, H / 2, s)
    bs, db = _niches()
    FR = [(0, 0)]
    for b in bs:
        FR += [(b - db, 0), (b - db, NICHE_D), (b + db, NICHE_D), (b + db, 0)]
    FR += [(1, 0)]
    for (ba, ia), (bb, ib) in zip(FR, FR[1:]):
        q = [_tp(-1, ba, 0, s, ia), _tp(-1, bb, 0, s, ib), _tp(-1, bb, H, s, ib), _tp(-1, ba, H, s, ia)]
        if ia == 0 and ib == 0:
            B.put(_quad(*q, inside=c, uv=[(ba, 0), (bb, 0), (bb, 1), (ba, 1)]), "tm_pylon")
            for y0, y1, mat, tile in ((8.92, 9.42, "tm_band", 2.0),):                # a raised band under the frieze: real stone standing 7 cm proud
                f = [_tp(-1, ba, y0, s, -.07), _tp(-1, bb, y0, s, -.07), _tp(-1, bb, y1, s, -.07), _tp(-1, ba, y1, s, -.07)]
                w = TOWER_W / tile
                B.put(_quad(*f, inside=c, uv=[(ba * w, 0), (bb * w, 0), (bb * w, 1), (ba * w, 1)]), mat)
                e = [_tp(-1, ba, y0, s), _tp(-1, bb, y0, s), _tp(-1, bb, y1, s), _tp(-1, ba, y1, s)]
                B.put(_quad(f[3], f[2], e[2], e[3], toward=f[3] + [0, 9, 0]) + _quad(f[0], f[1], e[1], e[0], toward=f[0] - [0, 9, 0])
                      + _quad(f[0], f[3], e[3], e[0], toward=f[0] + (f[0] - f[1]) * 9) + _quad(f[1], f[2], e[2], e[1], toward=f[1] + (f[1] - f[0]) * 9), "tm_wall")
        else:
            bc = min(bs, key=lambda b: abs(b - (ba + bb) / 2))
            B.put(_quad(*q, toward=_tp(-1, bc, H / 2, s, NICHE_D * .5 if ia != ib else -1.0)), "tm_niche")
    for b in bs:                                                  # the niches are closed at the top
        B.put(_quad(_tp(-1, b - db, H, s), _tp(-1, b + db, H, s), _tp(-1, b + db, H, s, NICHE_D), _tp(-1, b - db, H, s, NICHE_D), toward=_tp(-1, b, 0, s)), "tm_niche")
    B.put(_quad(_tp(1, 0, 0, s), _tp(1, 1, 0, s), _tp(1, 1, H, s), _tp(1, 0, H, s), inside=c, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), "tm_pylonb")
    feet = [(-1, FR[k][0], FR[k + 1][0]) for k in range(len(FR) - 1) if FR[k][1] == 0 and FR[k + 1][1] == 0] + [(1, 0, 1)]
    for a, ba, bb in feet:                                        # a course of dark stone stands 9 cm proud along the foot
        f = [_tp(a, ba, 0, s, a * .09), _tp(a, bb, 0, s, a * .09), _tp(a, bb, .42, s, a * .09), _tp(a, ba, .42, s, a * .09)]
        e = [_tp(a, ba, .42, s), _tp(a, bb, .42, s)]
        B.put(_quad(*f, inside=c) + _quad(f[3], f[2], e[1], e[0], toward=f[3] + [0, 9, 0]) + _quad(f[0], f[3], e[0], _tp(a, ba, 0, s), toward=f[0] + (f[0] - f[1]) * 9)
              + _quad(f[1], f[2], e[1], _tp(a, bb, 0, s), toward=f[1] + (f[1] - f[0]) * 9), "tm_granite")
    for b in (0, 1):
        B.put(_quad(_tp(-1, b, 0, s), _tp(1, b, 0, s), _tp(1, b, H, s), _tp(-1, b, H, s), inside=c), "tm_wall")
    K = [(-1, 0), (1, 0), (1, 1), (-1, 1)]
    for a, b in K:                                                # round mouldings up the four corners and round the top
        B.put(_roll(_tp(a, b, 0, s), _tp(a, b, H, s), .13), "tm_roll")
    top = [_tp(a, b, H + .02, s) for a, b in K]
    for p, q in zip(top, top[1:] + top[:1]):
        B.put(_roll(p, q, .13), "tm_roll")
    sg = [(-1, -s), (1, -s), (1, s), (-1, s)]
    _putc(B, [(p[0], p[2]) for p in top], sg, H + .05, PYLON_H - H - .05, .55, (c[0], H, c[2]), 2.0)
    for k in range(2):                                            # the flag masts lean with the wall
        p0, p1 = mast_line(s, k)
        B.put(tube([p0, p1], [.17, .085], 12), "tm_door")
        B.put(box(.64, .55, .64, .05), "tm_granite", (p0[0] - .02, 0, p0[2]))
        B.put(lathe([(.11, 0), (.13, .06), (.07, .30), (.001, .46)], 10), "tm_gold", tuple(p1))
        for y in (4.6, 9.3):
            q = p0 + (p1 - p0) * y / MAST_H
            B.put(box(NICHE_D + .16, .22, .50, .03), "tm_bronze", (q[0] + .05, y, q[2]))
            B.put(many(sphere(.035, 6, 4), [((q[0] - .27, y + .11, q[2] + d), (0, 0, 0), 1) for d in (-.17, .17)]), "tm_gold")


def _pennants(S, x0, z0):
    """four long pennants as moving parts tm_flag0..3; each streams along its own +x"""
    def cloth(L, h0, h1, y, ph):
        t = np.linspace(0, 1, 15)
        x = .10 + L * t
        top = y - .30 * t ** 1.6
        z = .16 * np.sin(t * 7.5 + ph) * t
        V = np.array([np.stack([x, top, z], 1), np.stack([x, top - (h0 + (h1 - h0) * t), z * .8 + .03 * t], 1)])
        m = Mesh(V.reshape(-1, 3), [[i, i + 1, 15 + i + 1] for i in range(14)] + [[i, 15 + i + 1, 15 + i] for i in range(14)], uv=np.r_[np.stack([t, np.ones(15)], 1), np.stack([t, np.zeros(15)], 1)])
        return _both(m)
    for k, at in enumerate(FLAG_AT):
        n = S.node(f"tm_flag{k}", (x0 + at[0], at[1], z0 + at[2]), FLAG_ROT)
        a, b = (("tm_cloth_r", "tm_cloth_y"), ("tm_cloth_b", "tm_cloth_r"))[k % 2]
        S.add(cloth(3.7, .62, .16, -.02, k * 1.7), a, node=n)
        S.add(cloth(2.3, .34, .10, -.82, k * 1.7 + 2), b, node=n)
        S.add(tube([(0, -1.25, 0), (0, .02, 0)], .028, 6) + many(cyl(.035, .03, seg=8), [((.05, y, 0), (0, 0, 90), 1) for y in (-.04, -.60, -.84, -1.14)]), "tm_bronze", node=n)


def _wingdisc():
    """our own winged sun for a lintel: [(shape, material)], flat against the plane z = 0, standing out towards +z; the disc's middle is the origin"""
    def wing(L, d0, d1, lobes):
        pts = [(0, 0), (L * .5, .05), (L, .02)]
        xs = np.linspace(L, 0, lobes + 1)
        for a, b in zip(xs, xs[1:]):
            for t in (0.0, .25, .5, .75):
                x = a + (b - a) * t
                pts.append((x, -(d0 + (d1 - d0) * x / L) - .16 * d0 * math.sin(math.pi * t)))
        pts.append((0, -d0))
        return pts
    out = []
    for L, d0, d1, lobes, th, mat in ((2.75, .62, .34, 9, .05, "tm_feath_g"), (2.0, .43, .20, 7, .09, "tm_feath_r"), (1.2, .25, .12, 5, .13, "tm_feath_b")):
        for sg in (-1, 1):
            out.append((extrude(wing(L, d0, d1, lobes), th).move((.30, .30, th / 2)).move(scale=(sg, 1, 1)), mat))
    out.append((sphere(.44, 22, 12).move(scale=(1, 1, .34)).move((0, 0, .10)), "tm_sun"))
    a = np.linspace(0, 2 * np.pi, 29)
    out.append((tube(np.stack([np.cos(a) * .47, np.sin(a) * .47, np.full(29, .09)], 1), .05, 8, caps=False), "tm_gold"))
    q = np.radians(np.linspace(200, 340, 12))
    cres = [(math.cos(t) * .62, math.sin(t) * .62) for t in q] + [(math.cos(t) * .62, math.sin(t) * .62 + .17) for t in q[::-1]]
    out.append((extrude(cres, .16).move((0, -.06, .08)), "tm_gold"))
    return out


def _put_ornament(B, parts, at, court, k=1.0):
    """court = False: on a face that looks down the road (-u); True: on a face that looks into the court (+u)"""
    for m, mat in parts:
        B.put(m.move(scale=k).move(rot=(0, 90 if court else -90, 0)), mat, at)


def _gate(B):
    for s in (-1, 1):
        v = s * (GATE_W / 2 + JAMB_T / 2)
        jm = box(JAMB_D, GATE_H, JAMB_T, .05)
        jm.uv = jm.uv + [.4, 0]                                   # one column of signs sits in the middle of the jamb's face
        B.put(jm, "tm_glyph", (0, 0, v))
        B.put(box(JAMB_D + .12, .55, JAMB_T + .10, .04), "tm_granite", (0, 0, v))
        for a in (-1, 1):                                         # a round moulding up the outer edge of each jamb face
            B.put(_roll((a * JAMB_D / 2, .55, s * (TOWER_V0 - .02)), (a * JAMB_D / 2, GATE_H, s * (TOWER_V0 - .02)), .09), "tm_roll")
    B.put(box(JAMB_D, LINTEL_TOP - GATE_H, 2 * TOWER_V0, .05), "tm_wall", (0, GATE_H, 0))
    disc = _wingdisc()
    for a in (-1, 1):
        u = a * JAMB_D / 2
        B.put(box(.06, 1.16, 6.5, .02), "tm_blue", (u + a * .01, GATE_H + .14, 0))
        for y in (GATE_H + .08, GATE_H + 1.30):
            B.put(box(.10, .07, 6.62, .02), "tm_gold", (u + a * .02, y, 0))
        _put_ornament(B, disc, (u + a * .045, GATE_H + .80, 0), a > 0)
        B.put(_roll((u, LINTEL_TOP, -TOWER_V0), (u, LINTEL_TOP, TOWER_V0), .10), "tm_roll")
    R = [(-JAMB_D / 2, -TOWER_V0), (JAMB_D / 2, -TOWER_V0), (JAMB_D / 2, TOWER_V0), (-JAMB_D / 2, TOWER_V0)]
    _putc(B, R, [(-1, -1), (1, -1), (1, 1), (-1, 1)], LINTEL_TOP + .04, PORTAL_H - LINTEL_TOP - .04, .45, (0, LINTEL_TOP, 0), 1.6)
    B.put(box(COURT_U0 + JAMB_D / 2 + .2, .33, GATE_W, 0), "tm_pave", ((COURT_U0 - JAMB_D / 2 - .2) / 2, PAVE_Y - .33, 0))          # the paved passage


# ---------------------------------------------------------------- obelisks, avenue
def _obelisk(B, u, v):
    B.put(box(2.0, .32, 2.0, .05), "tm_granite", (u, 0, v))
    B.put(box(1.62, .62, 1.62, .05), "tm_granite", (u, .32, v))
    for a, b, r in ((1, 0, 0), (-1, 0, 0), (0, 1, 90), (0, -1, 90)):   # a cut panel of signs on each side of the foot, in a raised frame
        B.put(_fz(box(.035, .40, 1.16, .01), .40), "tm_band", (u + a * .815, .43, v + b * .815), (0, r, 0))
        for y in (.40, .83):
            B.put(box(.06, .035, 1.26, .012), "tm_gold", (u + a * .82, y, v + b * .82), (0, r, 0))
    y0, y1 = .94, OBELISK_H - 1.0
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        B.put(sphere(.11, 10, 6), "tm_bronze", (u + a * .56, y0 + .05, v + b * .56))
    B.put(box(1.26, .10, 1.26, .03), "tm_bronze", (u, y0 - .02, v))
    B.put(_taper(u, v, 1.04, 1.04, .68, .68, y0 + .06, y1, 3.2), "tm_obel")
    tip = (u, OBELISK_H, v)
    K = [(u + a * .34, y1, v + b * .34) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ms = [Mesh([K[k], K[(k + 1) % 4], tip], [[0, 1, 2]]).outward((u, y1, v)) for k in range(4)]
    B.put(_join(ms), "tm_tip")
    B.put(box(.74, .05, .74, .01), "tm_gold", (u, y1 - .03, v))


def _lion():
    """a small lying lion with a striped headcloth and a water jar between its paws, facing +z, on y = 0: [(shape, material)]"""
    st = [sphere(1, 16, 10).move((0, .30, -.12), scale=(.30, .30, .72)),
          sphere(1, 12, 8).move((0, .42, .34), scale=(.28, .36, .28))]
    for sg in (-1, 1):
        st.append(sphere(1, 12, 8).move((sg * .24, .25, -.58), scale=(.17, .26, .30)))
        st.append(box(.17, .17, .80, .06).move((sg * .21, 0, .52)))
        st.append(box(.19, .12, .34, .05).move((sg * .27, 0, -.42)))
        st.append(many(sphere(.035, 6, 4), [((sg * (.15 + .06 * k), .15, .92), (0, 0, 0), 1) for k in range(3)]))      # toes
    hc = np.array([0, .90, .50])
    st.append(sphere(.20, 14, 10).move(tuple(hc)))
    st.append(box(.07, .09, .07, .02).move((0, .83, .68)))
    st.append(box(.13, .05, .05, .02).move((0, .775, .665)))
    st.append(tube([(.28, .12, -.74), (.44, .10, -.52), (.46, .10, -.2), (.40, .16, -.02)], [.05, .045, .04, .06], 7))
    a = np.radians(np.linspace(18, 162, 11))
    hood = [(-.31, -.40), (.31, -.40), (.38, -.12)] + [(.285 * math.cos(t), .02 + .285 * math.sin(t)) for t in a] + [(-.38, -.12)]
    nem = [extrude(hood, .22).move((hc[0], hc[1], hc[2] - .09))] + [box(.11, .30, .05, .02).move((sg * .17, .46, .615)) for sg in (-1, 1)]
    eyes = [sphere(.026, 6, 4).move((sg * .078, .945, .682)) for sg in (-1, 1)]
    jar = [_wrap(lathe([(.001, 0), (.07, 0), (.13, .12), (.12, .22), (.07, .30), (.085, .34), (.001, .34)], 12), 2, .34).move((0, 0, .80))]
    return [(_join(st), "tm_granite"), (_join(nem), "tm_nemes"), (_join(jar), "tm_jar"), (_join(eyes), "tm_coal")]


_JARP = [(.001, 0), (.20, 0), (.24, .04), (.40, .38), (.42, .52), (.36, .72), (.22, .86), (.20, .92), (.27, .97), (.27, 1.0), (.19, 1.0)]
_LIDP = [(.19, 1.0), (.21, 1.02), (.12, 1.12), (.05, 1.16), (.07, 1.20), (.001, 1.22)]


def _jar():
    """a big stone jar with a lid and two lugs, 1.22 m: [(shape, material)]"""
    lug = [tube([(sg * .36, .70, 0), (sg * .47, .66, 0), (sg * .47, .52, 0), (sg * .40, .46, 0)], .028, 6) for sg in (-1, 1)]
    return [(_wrap(lathe(_JARP, 20), 3, 1.0), "tm_jar"), (_join([lathe(_LIDP, 20)] + lug), "tm_clay")]


def _copies(B, parts, spots):
    for m, mat in parts:
        B.put(many(m, spots), mat)


def _avenue(B):
    r = np.random.default_rng(71)
    ped = [(box(1.06, .12, 2.30, .02), "tm_wall"), (box(.90, .62, 2.12, .03).move((0, .12, 0)), "tm_wall"), (box(1.04, .11, 2.26, .03).move((0, .74, 0)), "tm_granite"),
           (_join([_fz(box(.025, .36, 1.5, .008), .36).move((sg * .455, .26, 0)) for sg in (-1, 1)]), "tm_band")]
    sq = [(box(1.16, .12, 1.16, .02), "tm_wall"), (box(1.0, .5, 1.0, .03).move((0, .12, 0)), "tm_wall"), (box(1.12, .10, 1.12, .03).move((0, .62, 0)), "tm_granite"),
          (_join([_fz(box(.025, .28, .7, .008), .28).move((sg * .505, .24, 0)) for sg in (-1, 1)] + [_fz(box(.7, .28, .025, .008), .28).move((0, .24, sg * .505)) for sg in (-1, 1)]), "tm_band")]
    lion, jar = _lion(), _jar()
    L, J = [], []
    for s in (-1, 1):
        for k, u in enumerate(AVENUE_US):
            (L if k % 2 == 0 else J).append(((u, 0, s * AVENUE_V), (0, 180 if s > 0 else 0, 0), 1))
    _copies(B, ped, L)
    _copies(B, [(m.move((0, .85, 0)), mat) for m, mat in lion], L)
    _copies(B, sq, J)
    _copies(B, [(m.move((0, .72, 0)), mat) for m, mat in jar], J)
    K = []
    for s in (-1, 1):                                             # kerb stones beside the lane, uneven, some sunk in the sand
        u = AVENUE_U0 - 1.5
        while u < AVENUE_U1 - .2:
            L_ = r.uniform(.7, 1.25)
            K.append(((u + L_ / 2, -r.uniform(0, .07), s * (3.45 + r.uniform(-.05, .05))), (r.uniform(-2, 2), r.uniform(-4, 4), r.uniform(-2, 2)), (L_, r.uniform(.8, 1.2), r.uniform(.9, 1.15))))
            u += L_ + r.uniform(.03, .22)
    B.put(many(box(1.0, .20, .34, .035), K), "tm_wall")
    arch = [(-.45, 0), (.45, 0), (.45, 1.45)] + [(.45 * a, 1.45 - .45 * b) for a, b in _ARC[1:-1]] + [(-.45, 1.45)]
    for s in (-1, 1):                                             # two round-topped stones with signs mark the start of the avenue
        at = (AVENUE_U0 - 1.6, 0, s * 4.3)
        st = extrude(arch, .26)
        st.uv = st.uv + [.4, 0]
        B.put(st.move(rot=(0, 90, 0)), "tm_glyph", (at[0], .30, at[2]))
        B.put(box(.56, .30, 1.2, .04), "tm_granite", at)


# ---------------------------------------------------------------- the court
def _column():
    """papyrus-bundle column with a closed bud capital, foot on y = 0: [(shape, material)]"""
    p = [(.62, 0), (.64, .05), (.64, .20), (.55, .26), (.37, .27), (.40, .50), (.44, .95), (.445, 1.4), (.43, 2.4), (.40, 3.4), (.37, 4.40)]
    for j in range(5):
        y = 4.40 + j * .07
        p += [(.398, y + .006), (.398, y + .05), (.372, y + .056)]
    p += [(.37, 4.76), (.47, 4.95), (.52, 5.20), (.50, 5.45), (.42, 5.72), (.36, 5.90)]
    return [(_wrap(lathe(p, 24), 4, 5.9), "tm_col"), (box(.76, .30, .76, .03).move((0, 5.9, 0)), "tm_wall")]


def _statue():
    """a standing stone figure with a tall crown against a back slab, 4.3 m, facing +z: [(shape, material)]"""
    st = [box(1.15, .40, 1.4, .05), box(.72, 3.5, .26, .04).move((0, .40, -.46)),
          box(.27, 1.42, .36, .07).move((-.18, .40, .16)), box(.27, 1.42, .32, .07).move((.18, .40, -.06)),
          box(.36, .12, .56, .04).move((-.18, .40, .24)), box(.36, .12, .50, .04).move((.18, .40, .02)),
          box(.84, .88, .44, .14).move((0, 2.36, 0)), box(.21, 1.2, .27, .08).move((-.53, 1.98, .0)), box(.21, 1.2, .27, .08).move((.53, 1.98, .0)),
          box(.2, .16, .2, .05).move((0, 3.22, 0)), sphere(.25, 14, 10).move((0, 3.52, .03)),
          lathe([(.22, 0), (.25, .32), (.19, .66), (.001, .72)], 14).move((0, 3.70, 0)), box(.12, .26, .10, .03).move((0, 3.16, .22))]
    kilt = [box(.80, .64, .52, .10).move((0, 1.76, .03)), extrude([(-.20, 0), (.20, 0), (.30, -.42), (-.30, -.42)], .30).move((0, 3.62, 0))]
    return [(_join(st), "tm_granite"), (_join(kilt), "tm_nemes"), (box(.86, .10, .5, .03).move((0, 3.16, 0)), "tm_gold")]


def _table():
    """an offering table with food and jars, 1.2 m: [(shape, material)]"""
    R = [(-.75, -.45), (.75, -.45), (.75, .45), (-.75, .45)]
    food = [sphere(1, 10, 6).move((x, 1.28, z), scale=(.17, .08, .17)) for x, z in ((-.45, -.15), (-.2, .18), (.05, -.2))]
    green = [tube([(.3 + .05 * k, 1.24, -.3), (.42 + .05 * k, 1.30, .05), (.5 + .06 * k, 1.27, .32)], .028, 5) for k in range(4)]
    jars = [_wrap(lathe([(.001, 0), (.06, 0), (.11, .14), (.10, .26), (.06, .34), (.075, .38), (.001, .38)], 12), 2, .38).move((x, 1.22, z)) for x, z in ((-.5, .25), (.52, -.22))]
    cv, ct = _cove(R, [(-1, -1), (1, -1), (1, 1), (-1, 1)], .95, .27, .20, (0, .9, 0), .8)
    return [(box(1.5, .95, .9, .04), "tm_wall"), (cv, "tm_cav"), (ct, "tm_granite"),
            (_join([_fz(box(1.1, .5, .02, .008), .5).move((0, .25, sg * .46)) for sg in (-1, 1)]), "tm_band"),
            (_join(food), "tm_food"), (_join(green), "tm_leaf"), (_join(jars), "tm_jar")]


def _brazier():
    """a bronze stand with a bowl of coals, 1.4 m: [(shape, material)]"""
    legs = [tube([(math.cos(a) * .30, 0, math.sin(a) * .30), (math.cos(a) * .10, .7, math.sin(a) * .10), (math.cos(a) * .16, 1.16, math.sin(a) * .16)], .028, 6) for a in (0, 2.094, 4.189)]
    bowl = lathe([(.001, 1.12), (.16, 1.14), (.30, 1.28), (.33, 1.38), (.29, 1.38), (.15, 1.26), (.001, 1.24)], 16)
    ring = tube([(math.cos(a) * .2, .42, math.sin(a) * .2) for a in np.linspace(0, 2 * np.pi, 13)], .018, 5, caps=False)
    coal = [sphere(.07, 6, 4).move((math.cos(a) * .12, 1.31, math.sin(a) * .12)) for a in np.arange(5) * 1.26] + [sphere(.08, 6, 4).move((0, 1.34, 0))]
    return [(_join(legs + [bowl, ring]), "tm_bronze"), (_join(coal), "tm_coal")]


def _court(B):
    L = COURT_U1 - COURT_U0
    B.put(box(L, .33, COURT_W, 0), "tm_pave", (COURT_U0 + L / 2, PAVE_Y - .33, 0))
    # the place where the giant will stand: a flat stone outline, 1 cm above the paving
    a, b, y = PLINTH_L / 2, PLINTH_W / 2, PLINTH_Y
    P = [(PLINTH_U - a, y, -b), (PLINTH_U + a, y, -b), (PLINTH_U + a, y, b), (PLINTH_U - a, y, b)]
    B.put(_quad(*P, toward=(PLINTH_U, 9, 0), uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), "tm_plinth", shadow=False)
    for p, q in zip(P, P[1:] + P[:1]):
        B.put(_quad(p, q, (q[0], 0, q[2]), (p[0], 0, p[2]), inside=(PLINTH_U, 0, 0)), "tm_granite", shadow=False)
    # columns on a low step, along both sides and the back
    ub = COL_US[-1]
    cols = [((u, STYLO_Y, s * COL_V), (0, 37 * k, 0), 1) for s in (-1, 1) for k, u in enumerate(COL_US)] + [((ub, STYLO_Y, s * v), (0, 50 * v, 0), 1) for s in (-1, 1) for v in COL_BACK_V]
    _copies(B, _column(), cols)
    top = STYLO_Y + COL_H
    for s in (-1, 1):
        B.put(box(ub + .8 - COURT_U0, STYLO_Y - PAVE_Y + .3, 1.55, .03), "tm_wall", ((COURT_U0 + ub + .8) / 2, PAVE_Y - .3, s * COL_V))
        B.put(box(1.55, STYLO_Y - PAVE_Y + .3, COL_V - .775 - 2.85, .03), "tm_wall", (ub, PAVE_Y - .3, s * (COL_V - .775 + 2.85) / 2))
        B.put(_fz(box(ub + .43 - 1.4, .70, .86, .03), .70), "tm_band", ((ub + .43 + 1.4) / 2, top, s * COL_V))
        B.put(box(COURT_U1 + .2 - 1.4, .30, 3.4, .03), "tm_roof", ((COURT_U1 + .2 + 1.4) / 2, top + .70, s * (COL_V - .43 + 1.7)))
        # the court's side wall, painted with rows of people, a cornice along its outer top edge
        B.put(box(COURT_U1 + .8 - 1.2, WALL_H, .8, .04), "tm_reg", ((COURT_U1 + .8 + 1.2) / 2, 0, s * (COURT_W / 2 + .4)))
        vo = s * (COURT_W / 2 + .8)
        _putc(B, [(1.6, vo), (COURT_U1 + .8, vo)], [(0, s), (0, s)], WALL_H, .55, .38, (15, WALL_H, s * COURT_W / 2), 1.6, closed=False, back=.8)
        B.put(_roll((1.6, WALL_H, vo), (COURT_U1 + .8, WALL_H, vo), .09), "tm_roll")
    B.put(_fz(box(.86, .70, 2 * COL_V - .86, .03), .70), "tm_band", (ub, top, 0))
    B.put(box(COURT_U1 + .2 - (ub - .43), .30, 2 * (COL_V - .43), .03), "tm_roof", ((COURT_U1 + .2 + ub - .43) / 2, top + .70, 0))
    e, ue = COL_V - .43, ub - .43                                 # the cornice along the roof edge, on the court's three sides
    _putc(B, [(1.5, e), (ue, e), (ue, -e), (1.5, -e)], [(0, -1), (-1, -1), (-1, 1), (0, 1)], top + .70, .55, .40, None, 1.6, closed=False, back=.34, toward=(12, 0, 0))
    for p, q in (((1.5, e), (ue, e)), ((ue, e), (ue, -e)), ((ue, -e), (1.5, -e))):
        B.put(_roll((p[0], top + .70, p[1]), (q[0], top + .70, q[1]), .08), "tm_roll")
    # back wall with the door
    w = COURT_W / 2 + .8 - DOOR_W / 2
    for s in (-1, 1):
        B.put(box(.8, WALL_H, w, .04), "tm_reg", (COURT_U1 + .4, 0, s * (DOOR_W / 2 + w / 2)))
        dj = _uvs(box(.34, DOOR_H, .42, .04), 1.9, 1.0)
        dj.uv = dj.uv + [.4, 0]
        B.put(dj, "tm_glyph", (COURT_U1 - .13, 0, s * (DOOR_W / 2 + .19)))
        B.put(box(.10, DOOR_H, DOOR_W / 2 - .012, .015), "tm_door", (COURT_U1 + .40, 0, s * DOOR_W / 4))
        for y in (.5, 2.2, 3.9):
            B.put(box(.035, .17, DOOR_W / 2 - .06, .01), "tm_bronze", (COURT_U1 + .34, y, s * DOOR_W / 4))
            B.put(many(sphere(.035, 6, 4), [((COURT_U1 + .32, y + .085, s * (.14 + .25 * k)), (0, 0, 0), 1) for k in range(5)]), "tm_gold")
        B.put(tube([(COURT_U1 + .31, 2.0, s * .16), (COURT_U1 + .24, 2.1, s * .16), (COURT_U1 + .24, 2.5, s * .16), (COURT_U1 + .31, 2.6, s * .16)], .03, 6), "tm_bronze")
    B.put(box(.8, WALL_H - DOOR_H, DOOR_W, .04), "tm_wall", (COURT_U1 + .4, DOOR_H, 0))
    B.put(box(.44, .62, DOOR_W + 1.0, .04), "tm_blue", (COURT_U1 - .14, DOOR_H, 0))
    _put_ornament(B, _wingdisc(), (COURT_U1 - .37, DOOR_H + .40, 0), False, .52)
    dv = DOOR_W / 2 + .5
    _putc(B, [(COURT_U1, -dv), (COURT_U1 - .36, -dv), (COURT_U1 - .36, dv), (COURT_U1, dv)], [(0, -1), (-1, -1), (-1, 1), (0, 1)], DOOR_H + .62, .46, .30, (COURT_U1, DOOR_H, 0), 1.0,
          closed=False, back=.3)
    # steps up to the door
    for k, (u0, hv) in enumerate(((24.0, 2.7), (24.6, 2.4), (25.2, 2.1))):
        B.put(box(COURT_U1 - u0, STEPS_Y / 3 * (k + 1) + .3, 2 * hv, .025), "tm_pave", ((COURT_U1 + u0) / 2, -.3, 0))
    for s in (-1, 1):
        B.put(box(2.5, .82, .5, .04), "tm_wall", (COURT_U1 - 1.25, 0, s * 2.62))
        B.put(box(2.6, .10, .6, .03), "tm_granite", (COURT_U1 - 1.25, .82, s * 2.62))
    # the closed inner temple behind
    u0, u1, hv, H = COURT_U1 + .8, INNER_U1, INNER_HALF, INNER_H
    cu, wu = (u0 + u1) / 2, u1 - u0
    B.put(_taper(cu, 0, wu, 2 * hv, wu - .9, 2 * hv - .9, 0, H), "tm_wall")
    K = [(cu - (wu - .9) / 2, -(hv - .45)), (cu + (wu - .9) / 2, -(hv - .45)), (cu + (wu - .9) / 2, hv - .45), (cu - (wu - .9) / 2, hv - .45)]
    _putc(B, K, [(-1, -1), (1, -1), (1, 1), (-1, 1)], H + .04, .62, .48, (cu, H, 0), 1.8)
    for p, q in zip(K, K[1:] + K[:1]):
        B.put(_roll((p[0], H, p[1]), (q[0], H, q[1]), .11), "tm_roll")
    B.put(_fz(box(.08, .70, 2 * hv - 1.6, .02), .70), "tm_band", (u0 + .37, 8.05, 0))
    # things standing in the court (all outside the lane)
    _copies(B, _statue(), [((3.35, PAVE_Y, s * 5.5), (0, 90, 0), 1) for s in (-1, 1)])
    _copies(B, _table(), [((20.6, PAVE_Y, s * 5.3), (0, 90, 0), 1) for s in (-1, 1)])
    _copies(B, _brazier(), [((23.4, PAVE_Y, s * 3.5), (0, 40 * s, 0), 1) for s in (-1, 1)] + [((COURT_U1 - 1.25, .92, s * 2.62), (0, 0, 0), .62) for s in (-1, 1)])
    _copies(B, _jar(), [((u, STYLO_Y, s * (COL_V + .05)), (0, 77 * k, 0), sc) for s in (-1, 1) for k, (u, sc) in enumerate(((6.1, 1.0), (12.1, .85), (18.1, 1.0), (24.1, .8)))]
            + [((21.6, PAVE_Y, s * 6.1), (0, 30, 0), .7) for s in (-1, 1)])


# ---------------------------------------------------------------- green things, walls beside the pylon
def _palm(B, at, h, seed):
    r = np.random.default_rng(seed)
    b = r.uniform(-.8, .8, 2)
    t = np.linspace(0, 1, 23)
    p = np.stack([b[0] * t * t, h * t, b[1] * t * t], 1)
    B.put(tube(p, np.linspace(.23, .12, 23) * (1 + .16 * (np.arange(23) % 2)), 10), "tm_bark", at)
    top = np.array(at, float) + [p[-1, 0], h, p[-1, 2]]
    B.put(many(sphere(.10, 8, 5), [((math.cos(a) * (.16 + .05 * (k % 2)), -.20 - .09 * (k % 3), math.sin(a) * (.16 + .05 * (k % 2))), (0, 0, 0), 1) for k, a in enumerate(np.arange(9) * .7)]), "tm_date", top)
    for k in range(14):
        a, dr, L = k * 2 * math.pi / 14 + r.uniform(-.2, .2), r.uniform(.35, 1.15), (1.5 + h * .2) * r.uniform(.85, 1.1)
        t = np.linspace(0, 1, 15)
        cx = np.stack([np.cos(a) * L * t, .75 * t - (dr + .6) * 1.15 * t ** 2, np.sin(a) * L * t], 1)
        sd = np.array([-math.sin(a), 0, math.cos(a)])
        B.put(tube(cx, np.linspace(.035, .008, 15), 5), "tm_leaf_d", top)
        V, I = [], []
        for j in range(1, 14):
            w = math.sin(math.pi * min(1, t[j] * .86 + .12)) ** .6 * .55 * L / 2.4
            g = cx[min(14, j + 1)] - cx[j - 1]
            g /= np.linalg.norm(g)
            for s in (-1, 1):
                tip = cx[j] + sd * s * w + g * w * .55 - [0, w * .42, 0]
                o = len(V)
                V += [cx[j] - g * .075, cx[j] + g * .075, tip]
                I += [[o, o + 1, o + 2], [o + 2, o + 1, o]]
        B.put(Mesh(V, I, np.tile([0, .95, .31], (len(V), 1))), ("tm_leaf", "tm_leaf_l", "tm_leaf_d")[k % 3], top)


def _leafball(B, c, R, n, size, seed):
    """a cloud of separate leaves round a ball; the light ones sit on top"""
    r = np.random.default_rng(seed)
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 1] = np.abs(d[:, 1]) * .9 - .15
    p = d * [R, R * .8, R] * r.uniform(.86, 1.14, (n, 1))
    a = np.cross(d, r.normal(0, 1, (n, 3)))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    L, W = size * r.uniform(.7, 1.3, (n, 1)), size * .46 * r.uniform(.7, 1.2, (n, 1))
    V = np.stack([p - a * L, p + b * W + d * L * .3, p + a * L, p - b * W + d * L * .3], 1)
    lit = d[:, 1] + r.normal(0, .35, n)
    for k, m in enumerate(("tm_leaf_d", "tm_leaf", "tm_leaf_l")):
        q = np.digitize(lit, [.05, .6]) == k
        if q.any():
            v = V[q].reshape(-1, 3)
            i = np.arange(q.sum())[:, None] * 4
            nn = np.repeat(d[q] + [0, .35, 0], 4, 0)
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            B.put(Mesh(v, np.vstack([i + [0, 1, 2], i + [0, 2, 3], i + [2, 1, 0], i + [3, 2, 0]]), nn), m, tuple(c))


def _shrub(B, at, R, seed):
    r = np.random.default_rng(seed)
    for k in range(3):
        c = np.array(at, float) + [r.uniform(-.6, .6) * R, R * .5, r.uniform(-.5, .5) * R]
        B.put(sphere(R * .60, 10, 7), "tm_leaf_d", tuple(c))
        _leafball(B, c, R * .68, 120, R * .16, seed * 7 + k)
    B.put(many(tube([(0, 0, 0), (.03, .3, .02)], [.05, .03], 5), [((at[0] + r.uniform(-.3, .3) * R, at[1], at[2] + r.uniform(-.3, .3) * R), (r.uniform(-25, 25), r.uniform(0, 360), r.uniform(-25, 25)), R) for _ in range(3)]), "tm_bark")


def _tufts(B, pts, h, seed):
    """clumps of dry grass"""
    r = np.random.default_rng(seed)
    for k, mat in enumerate(("tm_leaf_l", "tm_leaf")):
        V, I = [], []
        for p in pts[k::2]:
            for _ in range(9):
                a, lean, L = r.uniform(0, 6.283), r.uniform(.1, .6), h * r.uniform(.6, 1.3)
                d = np.array([math.cos(a), 0, math.sin(a)])
                sd = np.array([-d[2], 0, d[0]]) * .022
                base = np.array(p, float) + d * r.uniform(0, .10)
                tip = base + d * L * lean + [0, L, 0]
                o = len(V)
                V += [base - sd, base + sd, tip]
                I += [[o, o + 1, o + 2], [o + 2, o + 1, o]]
        if V:
            B.put(Mesh(V, I, np.tile([0, 1.0, 0], (len(V), 1))), mat, shadow=False)


def _rocks(B, pts, seed):
    r = np.random.default_rng(seed)
    ms = []
    for (x, z), s in pts:
        m = sphere(1, 8, 6)
        v = m.v * (1 + .22 * np.sin(m.v[:, :1] * 5 + r.uniform(0, 6)) * np.cos(m.v[:, 2:3] * 4 + r.uniform(0, 6)))
        ms.append(Mesh(v, m.i).flat().move((x, s * .22, z), (0, r.uniform(0, 360), 0), (s, s * r.uniform(.5, .8), s * r.uniform(.7, 1.1))))
    B.put(_join(ms), "tm_rock")


PALMS = [(-28.0, 9.0, 8.6), (-21.0, 9.7, 9.6), (-14.5, 9.1, 8.2), (-25.0, 14.2, 7.4), (-17.5, 15.6, 9.2), (-31.2, 12.6, 7.8), (-5.0, 17.9, 8.6), (-10.5, 19.6, 7.0),
         (-22.0, 20.2, 8.2)]                                      # u, |v|, height; mirrored to both sides


def _green(B):
    r = np.random.default_rng(73)
    keep = []
    for k, (u, v, h) in enumerate(PALMS):
        for s in (-1, 1):
            uu, vv = u + (0 if s > 0 else r.uniform(-1.2, 1.2)), s * (v + (0 if s > 0 else r.uniform(-.6, .8)))
            _palm(B, (uu, 0, vv), h * (1 if s > 0 else r.uniform(.85, 1.1)), 300 + 2 * k + (s > 0))
            keep.append((uu, vv))
            if k < 3:                                             # the palms next to the avenue stand in a ring of mud brick with dark watered earth
                B.put(lathe([(.95, 0), (1.0, .26), (.86, .30), (.80, .16)], 18), "tm_mud", (uu, 0, vv))
                B.put(cyl(.82, .17, seg=18), "tm_soil", (uu, 0, vv), shadow=False)
    sh, tu, ro = [], [], []
    for u in np.arange(AVENUE_U0 - 1, AVENUE_U1, .9):             # grass and pebbles gather along the kerbs and round the pedestals
        for s in (-1, 1):
            if r.random() < .55:
                tu.append((u + r.uniform(-.3, .3), 0, s * (3.75 + r.uniform(0, .5))))
            if r.random() < .5:
                ro.append(((u + r.uniform(-.3, .3), s * (3.8 + r.uniform(0, 2.6))), r.uniform(.05, .14)))
    for _ in range(900):
        u, v = r.uniform(FOOT[0], -2.6), r.uniform(-SIDEWALL_V, SIDEWALL_V)
        if abs(v) < 7.9 or min(math.hypot(u - a, v - b) for a, b in keep) < 1.5 or (abs(abs(v) - OBELISK_V) < 2 and u > -8):
            continue
        if len(sh) < 26 and min([9] + [math.hypot(u - a, v - b) for a, b, _ in sh]) > 2.4:
            sh.append((u, v, r.uniform(.45, .95)))
        elif len(ro) < 120:
            ro.append(((u, v), r.uniform(.08, .34) * (2.0 if r.random() < .12 else 1)))
        tu.append((u, 0, v))
    for k, (u, v, R) in enumerate(sh):
        _shrub(B, (u, 0, v), R, 500 + k)
    _tufts(B, tu[:420], .34, 75)
    _rocks(B, ro, 77)


def _sidewalls(B):
    """a mud-brick wall runs out from each tower and ends in a thick pier"""
    for s in (-1, 1):
        v0, v1 = TOWER_V1 - .5, SIDEWALL_V - 1.9
        B.put(_taper(.2, s * (v0 + v1) / 2, 1.7, v1 - v0, 1.25, v1 - v0, 0, 5.6, top=True), "tm_mud")
        B.put(tube([(.2, 5.62, s * v0), (.2, 5.62, s * v1)], .60, 10).move(scale=(1, .42, 1)).move((0, 5.62 * .58, 0)), "tm_mud")
        B.put(_taper(.2, s * (SIDEWALL_V - 1.0), 2.5, 2.4, 2.0, 1.9, 0, 6.5, top=True), "tm_mud")
        B.put(box(2.2, .22, 2.1, .05), "tm_wall", (.2, 6.5, s * (SIDEWALL_V - 1.0)))
        for k in range(5):                                        # timber ends show in the brick, as in real mud walls
            B.put(many(cyl(.06, .16, seg=7), [((-.61 + .04 * y, y, s * (v0 + 1.2 + 1.6 * k)), (0, 0, 90), 1) for y in (1.5, 3.4)]), "tm_door")


def build(S, x0=X0, z0=Z0):
    """adds the whole temple front; the gate plane is x = x0, the road runs along +x at z = z0. Returns the number of S.add calls."""
    mats(S)
    B = _Bucket(S, x0, z0)
    for s in (-1, 1):
        _tower(B, s)
        _obelisk(B, OBELISK_U, s * OBELISK_V)
    _gate(B)
    _avenue(B)
    _court(B)
    _green(B)
    _sidewalls(B)
    B.flush()
    _pennants(S, x0, z0)
    for k, (u, y, v) in SPOTS.items():
        S.spot(k, (x0 + u, y, z0 + v))
    return B.adds + 12
