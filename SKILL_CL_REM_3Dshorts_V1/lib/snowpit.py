"""A dig site in deep polar snow with a buried snow car, and a frozen living room. Original, made by code.

Places (index_snowpit.py lists them; their settings come from the plan's "setup": {"<place>": {...}})

snowpit     a pit 14 m long, 10 m wide and 7 m deep, cut into a snow plain by a bulldozer, with a ramp of pushed snow. Layered snow walls,
            a giant snow car sticking out of the end wall, a marker pole over it, tools and stores, far mountains.
            The pit floor is y = 0 and the snow surface y = 7; the end wall and the car are at z = -7, the ramp climbs from z = 7 and is out at z = 35.
  look      polarclear (a clear polar day, the sun behind the camera); as an outdoor place it also takes polar, polargold, polargrey and the other outdoor looks
  ground    S.land = "snowpit.ground" (people given as "at": [x, z] stand on the floor, the ramp, the bench, the rim); without the car "snowpit.ground_open"
  parts     dozer             the bulldozer, at (-2.45, 0, 2.3) turned 97 (its blade towards the car). See bulldozer() for its own parts and for the driver.
                              Driving: linear pos keys at about 1 m/s, the wheels dozer_sprocket and dozer_idler turn by rot [0, 0, -degrees(d / 0.40)]
            heap              the wave of snow and blocks before the blade, at the blade's foot: give it the same pos keys (offset) as the bulldozer
            sc, sc_...        the snow car of snowcar.py at (0.4, 0, -10.4), its nose towards +z; its parts are described there. Its snow (sc_snow) is shown
            slab              the crust of old snow hanging over the car's cabin front, 3.2 m wide; let it slide off with pos keys
                              from its place (SLAB0) to SLAB_DOWN (pos and rot: lying on the snow before the nose)
            crust0..crust3    a shell of old snow on the car's left side over its lettering, in four pieces: 0 and 1 below, 2 and 3 above.
                              To break it: the lower ones slump (pos y -0.1, then rot z 9 to 15), the upper ones slide off, tumble (rot about [8, 6, 62])
                              and are sent away to [0, -80, 0]; then show crustmess
            crustmess         the broken pieces lying on the bench: waits at [0, -80, 0], shown at [0, 0, 0]
            frost_u0..8, frost_l0..8   nine strips of frost over the upper and nine over the lower line of the lettering, from the cabin end to the nose end:
                              send them to [0, -80, 0] one after the other as a hand wipes along
            flag              the torn flag on the marker pole (rot [0, a, 0] turns it round the pole)
  spots     pit0 (floor, before the car), pit1 (floor, right of the nose), rim0 (on the rim behind the car, by the pole), ramp_top,
            dozer_right, dozer_left, dozer_rear, dozer_seat
  stand     on the bench beside the car's left front (people at about [-2.8, -4.7], 1.16 m up) the crust and the lettering are at chest height
  colours   plain paints a shot's "paint" can change: lt_flag (trail flags), lt_flag_f (marker flag), lt_red, lt_olive, lt_orange (drums, cans, carrier),
            lt_block, lt_block_b (broken snow), lt_canvas, lt_bamboo, lt_iron, lt_steel, lt_rope; the bulldozer through the settings below
  settings  car (false = a plain dig site, see below; or a table of arguments for snowcar.snowcar, of which those it knows are passed on,
            for instance {"lettering": ["POLAR", "SNOW CAR"]}), dozer, dozer_color, dozer_number, dozer_fuel, stores, flags, marker, flag, trail_flag,
            carrier, far, clouds: see snowpit()
  no car    "car": false leaves out the car and everything that hangs on it: the parts sc and sc_..., slab, crust0..3, crustmess, frost_u0..8, frost_l0..8,
            the bench, the snow under the nose and the hollow in the end wall. The marker pole then stands in the rim. Nothing else changes.
  camera    (position, target, lens angle; all tried in pictures) the whole site: 14,20,44 > 0,3,0, 40 and 0,12,44 > 0,3,0, 40;
            down the ramp at car and bulldozer: 0,10.5,30 > 0.4,2,-6, 40; eye height in the pit: 1.8,1.6,6.5 > 0.4,2.6,-6, 50;
            the bulldozer: 3.2,1.7,6.8 > -2.45,1.4,2.3, 45; from the rim over the car's roof down into the pit: 2.5,8.7,-9.6 > 0,0,2, 60;
            the stores on the rim: -15,8.9,6 > -10.3,7.5,0.5, 40; the car's left side from the bench: -3.9,2.0,-1.8 > -2.0,2.2,-5.3, 50.
            The camera may go from x -70 to 70, y 0.3 to 45, z -60 to 75.

snowcabin   the living room inside a big old vehicle, frozen as it was left: a steel hull 5.6 m long (x), 4.2 m wide (z) and 2.36 m high whose side walls
            curve over into the roof. Bunks and round windows on the back wall (z = -2.1), an open door with daylight in the left end wall (x = -2.8),
            a table in the middle, stove, shelves and coats at the right end, a locker along the wall behind the camera. Frost and icicles on everything.
  looks     cabinlamp (a dark blue cold room, daylight falls in at the door), indoor
  light     its own lights in both looks: cold daylight at the door, a blue glow at each window. For warm lamp light give a shot "lights":
            [{"on": [0.82, 1.0, -0.7], "color": "#ffc27a", "k": 1.0, "range": 4, "flicker": 0.12}], or set "lantern": true
  parts     magazine          a closed magazine on the lower bunk at MAG_AT; MAG_HELD is the pos and rot that shows its cover to the camera in the hands
                              of somebody standing at 'bunk': key it there while the hand lifts
            stool_r, stool_l  the two stools at the table; send one to [0, -80, 0] when it stands in the way of a person or of the camera
  spots     in_door (just inside the door), bunk (before the bunks), table (at the table's long side, between it and the back wall)
  colours   lt_parka_a, lt_parka_b (coats), lt_enamel, lt_enamel_b (mugs, kettle), lt_book_r, lt_book_g, lt_book_b, lt_leather, lt_pillow, lt_brass;
            the wall paint through the setting "wall"
  settings  leave_out, print, wall, lantern: see snowcabin(). Every printed word is in PRINT and can be changed with "print".
  camera    the camera stays inside: x -2.55 to 2.55, y 0.25 to 1.9, z -1.7 to 1.72. The whole back wall: 0,1.5,1.7 > 0,1.1,-1.5, 70;
            from the door end: -2.2,1.6,1.4 > 1.5,1.0,-1.2, 70; from the stove end: 2.3,1.6,1.4 > -1.5,1.0,-1.0, 70; the bunks: -0.6,1.3,0.9 > -1.6,0.9,-1.6, 55;
            the table top: 0.85,1.25,0.6 > 0.85,0.78,-0.45, 50; the stove: 1.0,1.3,0.6 > 2.2,0.9,-1.45, 50; the door: 0.5,1.4,0.6 > -2.8,1.1,0.52, 55;
            the shelves: 1.2,1.45,-0.6 > 1.74,1.3,-2.0, 45

Building blocks for a places.py of your own (import snowpit). S = your place; where the first argument is called g it may be the place or a Grp
(a group standing at a point, turned by yaw). All sizes in metres, y up; `at` is the point on the ground under a thing unless said otherwise.
They bring their own materials (names start with "lt_").
  pit(S, depth=7, half=5, z0=-7, z1=7, ramp=28, heaps=None, bay=None, groove=None)
                        the whole ground of a dig site: pit, ramp, rim and the snow plain out to 440 m. Returns its wall points
  pit_height(x, z, depth=7, half=5, z0=-7, z1=7, ramp=28, heaps=None)
                        the height of that ground, numbers or numpy arrays; wrap it in a function of your places.py and give that to S.land
  slab(S, poly, w, at, rot, seed, node, mat)       one slab of old layered snow with chipped edges, to hang on a moving part and break off
  blocks(S, pts, seed, size, mat, node, flat)      broken slabs and blocks of hard snow on the given points
  icicles(g, a, b, n, seed, long, w, mat)          a row of icicles between two points;  rime(g, pts, seed, size, mat)  frost crystals on points
  sastrugi(x, z, ang, amp, seed, scale)            the height of wind-carved snow ridges at any points (for a ground of your own)
  bulldozer(S, name, at, yaw, snow, color, number, fuel)
                        an old crawler bulldozer 5.7 m long, 3.7 wide, 3.2 high with moving blade, wheels, levers and exhaust lid; returns its key points
  carrier(S, at, yaw, name, mat)                   a small tracked snow carrier 3.6 m long, 2.2 wide, 1.8 high
  sledge(g, L=3.2, w=.62, load=True, at, yaw)      a hand-hauled wooden sledge, loaded with drums and a crate, or empty
  drum(g, at, rot, mat, band)  0.88 m tall;  jerrycan(g, at, yaw, mat)  0.54 m;  shovel(g, at, rot)  1.3 m;  ladder(g, at, h, yaw, lean)
  bamboo(g, a, b, r, mat)      a bamboo pole between two points;  trail_flag(g, at, h, lean, seed, mat)  a small flag on a bamboo stick
  bunks(S, at, yaw, magazine)                      two frozen bunks 2.05 m long, 0.9 deep, 1.65 high; returns key points (lower, upper, stand, magazine)
  table(S, at, yaw, things, stools, lit, looks)    a table 1.10 x 0.68 x 0.75 m with what was left on it and two stools; returns key points (top, stand, lantern)
  stool(S, at, yaw, name)      0.49 m high;        stove(S, at, yaw, pipe)  a round iron stove 0.72 m high with kettle, pipe, coal bucket
  shelf(S, at, yaw, row)       a wall shelf 0.64 m wide with tins, a jar, books;   porthole(S, at, yaw, lean, seed, light, looks)  a round window 0.46 m
  lantern(S, at, yaw, lit, looks)   a storm lantern 0.36 m tall, cold or burning;   mug(S, at, yaw, mat, full);   tin(S, at, label, turn)
  magazine(S, at, yaw, cover, name)   a closed magazine 26 x 34 cm;   open_magazine(S, at, yaw, pages)   an open one 52 x 34 cm
  parka(S, at, yaw, mat, seed)   a hanging coat 1.1 m long;   boot(S, at, yaw, lie)
  wall_z(y), roof_y(z), wall_lean(y)               the curved hull of snowcabin, for hanging things of your own on its walls
  snow_mats(S), dz_mats(S, color, number, fuel), cab_mats(S, words, wall)     the materials alone
Painters (tex.get(S.texdir, name, painter, ...) makes a picture of them): tex_strata (a cut wall of layered snow), tex_churn (snow a crawler ran over),
tex_bluewall (the broken blue face of shelf ice), tex_shoal (ice going on under water), tex_dzpaint, tex_blade (worn machine paint), tex_stencil (letters),
tex_print (the sheet of printed things), tex_cabwall, tex_cabfloor, tex_blanket, tex_ticking, tex_frostwood.

Good to know: snow that was cut reads as snow only with many thin layers, flat broken faces and torn edges, so use slab() and blocks() rather than plain boxes.
A thing that rises out of the snow or drops into view must wait far below ([0, -80, 0]), not just under the surface. A machine that drives needs a driver
in view. Small things in the foreground fill the empty lower third of a snow picture: check that nobody's standing point is inside them.
"""
import inspect
import math
import os

import cv2
import numpy as np

import outdoors as O                                              # noqa: E402
import props as P                                                 # noqa: E402
import tex as T                                                   # noqa: E402
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, trs, tube   # noqa: E402
import snowkit as K                                             # noqa: E402
from snowkit import _join, loft, lump, sring                    # noqa: E402
import snowcar as C                                               # noqa: E402  the giant snow car that lies buried in the pit

CAPFONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(T.__file__))), "assets", "caption.ttf")


# ---------------------------------------------------------------- small helpers
def _ss(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


_TABS = {}


def _vn(x, z, seed=0):
    """smooth noise 0..1 at any points (it repeats every 256 cells)"""
    if seed not in _TABS:
        _TABS[seed] = np.random.default_rng(1000 + seed).random((256, 256))
    tab = _TABS[seed]
    x, z = np.asarray(x, float), np.asarray(z, float)
    x, z = np.broadcast_arrays(x, z)
    xi, zi = np.floor(x).astype(int), np.floor(z).astype(int)
    fx, fz = x - xi, z - zi
    fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    a, b = tab[zi & 255, xi & 255], tab[zi & 255, (xi + 1) & 255]
    c, d = tab[(zi + 1) & 255, xi & 255], tab[(zi + 1) & 255, (xi + 1) & 255]
    return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz


def _flip(m):
    return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv, m.e)


def _both(m):
    return m + _flip(m)


def _quad(a, b, c, d, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    """a picture on four corners: lower left, lower right, upper right, upper left"""
    return Mesh([a, b, c, d], [[0, 1, 2], [0, 2, 3]], uv=uv)


def _font(kind, size):
    from PIL import ImageFont
    for f in {"serif": ("georgiab.ttf", "timesbd.ttf"), "sans": ("arialbd.ttf",), "fat": ("impact.ttf",), "stencil": ("STENCIL.TTF",), "type": ("courbd.ttf",)}.get(kind, ()):
        p = os.path.join("C:/Windows/Fonts", f)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.truetype(CAPFONT, size)


def _text(im, xy, text, kind, size, fill, anchor="mm"):
    """letters painted into a numpy picture (RGB or RGBA), in place"""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(im)
    ImageDraw.Draw(pil).text(xy, text, font=_font(kind, size), fill=fill, anchor=anchor)
    im[...] = np.asarray(pil)


class Grp:
    """shapes built in their own metres, then stood somewhere and turned about y; or hung on a moving part"""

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


def _to_world(at, yaw, p):
    a = math.radians(yaw)
    return (at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), at[1] + p[1], at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))


def _grp(g, at=(0, 0, 0), yaw=0.0):
    """the first argument of a building block is a place (S) or a group (Grp). A place gets the materials and a group standing at `at`"""
    if isinstance(g, Grp):
        return g
    _need(g)
    return Grp(g, at, yaw)


def _tag(*a):
    """a short name ending for a material that depends on a setting"""
    import hashlib
    return hashlib.md5(repr(a).encode()).hexdigest()[:6]


def _tone(h, k):
    """a colour made darker (k < 1) or lighter"""
    return "#%02x%02x%02x" % tuple(int(min(255, max(0, q * k))) for q in T.rgb(h))


ICICLE = lathe([(.002, -1.0), (.020, -.5), (.034, -.12), (.040, 0)], 6)
SPIKE = lathe([(.001, 1.0), (.10, .25), (.14, 0)], 4)


def icicles(g, a, b, n, seed=1, long=(.10, .40), w=1.0, mat="icicle"):
    """a row of n icicles hanging between the points a and b; long = (shortest, longest) in metres, w = how thick. g = a place or a group"""
    g = _grp(g)
    r = np.random.default_rng(seed)
    a, b = np.array(a, float), np.array(b, float)
    sp = []
    for u in np.sort(r.uniform(0, 1, n)):
        L = r.uniform(*long) * (.55 + .45 * math.sin(u * math.pi))
        q = r.uniform(.6, 1.2) * w
        sp.append((a + (b - a) * u, (0, r.uniform(0, 360), 0), (q, L, q)))
    g.add(many(ICICLE, sp), mat, shadow=False)


def rime(g, pts, seed=1, size=(.012, .035), mat="lt_frost", up=(0, 1, 0)):
    """frost crystals: little white spikes standing on the given points; size = (smallest, biggest) in metres. g = a place or a group"""
    g = _grp(g)
    r = np.random.default_rng(seed)
    sp = []
    for p in pts:
        s_ = r.uniform(*size)
        sp.append((p, (r.uniform(-50, 50), r.uniform(0, 360), r.uniform(-50, 50)), (s_ * .6, s_ * 2.2, s_ * .6)))
    if sp:
        g.add(many(SPIKE, sp), mat, shadow=False)


def blocks(S, pts, seed=1, size=(.2, .7), mat="lt_block", node=None, flat=.6):
    """broken slabs and blocks of hard snow lying on the given points: sharp boxes, tilted every way. size = (smallest, biggest) edge in metres,
    flat = how thin they may be, mat = "lt_block" (white), "lt_block_b" (blue) or "snow_drift"; node = a moving part they belong to"""
    _need(S)
    r = np.random.default_rng(seed)
    ms = []
    for p in pts:
        q = r.uniform(*size)
        w, h, d = q * r.uniform(.8, 1.5), q * r.uniform(.3, flat), q * r.uniform(.6, 1.1)
        ms.append(box(w, h, d, .012, False).move((p[0], p[1] + h * .3, p[2]), (r.uniform(-28, 28), r.uniform(0, 360), r.uniform(-28, 28))))
    if ms:
        m = _join(ms)
        S.add(m, mat, node=node)


# ---------------------------------------------------------------- snow and ice, painted
def sastrugi(x, z, ang=24.0, amp=.30, seed=3, scale=1.0):
    """wind-carved snow: long tongues with a gentle back and a sharp, undercut front, in fields with calm snow between; metres"""
    a = math.radians(ang)
    u, v = (x * math.cos(a) + z * math.sin(a)) / scale, (-x * math.sin(a) + z * math.cos(a)) / scale
    patch = _ss((_vn(u / 34, v / 15, seed) - .30) / .30)
    ph = 2.6 * _vn(v / 2.6, u / 70, seed + 1) + 1.2 * _vn(v / .85, u / 26, seed + 2)
    t = (u / 6.8 + ph) % 1.0
    saw = np.where(t < .88, (t / .88) ** 1.7, (1 - t) / .12)
    wid = _ss((_vn(v / 1.45 + 5, u / 15, seed + 3) - .30) / .22)
    t2 = (u / 2.4 + 3.1 * _vn(v / .95, u / 24, seed + 4)) % 1.0
    saw2 = np.where(t2 < .82, (t2 / .82) ** 1.4, (1 - t2) / .18)
    wid2 = _ss((_vn(v / .6 + 9, u / 7, seed + 5) - .44) / .2)
    swell = _vn(x / 48, z / 48, seed + 6) - .5 + .5 * (_vn(x / 17, z / 17, seed + 7) - .5)
    return amp * scale * (saw * wid * patch + .34 * saw2 * wid2 * (.35 + .65 * patch) + .9 * swell)


def _layers(top=8.0, seed=58):
    """the years of snow in a cut wall, from the bottom up: [y0, y1, kind, step]. kind 0 white, 1 blue, 2 grey-white"""
    r = np.random.default_rng(seed)
    y, out = 0.0, []
    while y < top:
        th = r.uniform(.22, .36) + .05 * y * r.uniform(.5, 1.5)                # old years lie deep and are pressed thin
        out.append([y, min(y + th, top), int(r.choice([0, 0, 1, 2, 0, 1])), float(r.uniform(-.085, .085))])
        y += th
    return out


def _wob(s):
    """how the layers wander along a wall (s in metres, repeats every 16 m)"""
    q = s * (2 * np.pi / 16)
    return .075 * np.sin(q * 2 + .4) + .026 * np.sin(q * 5 + 1.9) + .012 * np.sin(q * 13 + .7)


def _broken(w, h, count, seed, stretch=2.6):
    """a face broken into flat pieces: tone of every piece 0..1, how near its border, repeats sideways"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    p = np.stack([r.uniform(0, w, count), r.uniform(0, h, count)], 1)
    tone = r.uniform(0, 1, count)
    q = np.vstack([p, p - [w, 0], p + [w, 0]]) / [1, stretch]
    X, Y = np.meshgrid(np.arange(0, w, 3.0), np.arange(0, h, 3.0))
    wx = 34 * (cv2.resize(T.noise(256, 6, seed + 1, 4), (X.shape[1], X.shape[0])) - .5)
    d, k = cKDTree(q).query(np.stack([(X + wx).ravel(), ((Y + wx * .6) / stretch).ravel()], 1), k=2)
    up = lambda a: cv2.resize(a.reshape(X.shape).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return up(tone[k[:, 0] % count]), np.clip(up(d[:, 1] - d[:, 0]) / 8, 0, 1)


def tex_strata(n=2560, seed=58, wide=16.0, tall=8.0):
    """a cut wall of old snow, wide x tall metres: many thin hard layers, white and blue in turn, a clear ice band with dust on it between two years, the face broken into flat
    pieces by the shovels and the blade, tooth marks, a grainy surface; the deep years turn to blue ice"""
    r = np.random.default_rng(seed)
    q = n / 2048
    s = (np.arange(n) + .5) / n * wide
    y = tall * (1 - (np.arange(n) + .5) / n)
    fine = cv2.resize(T.noise(512, 7, seed + 11, 4), (n, n)) - .5
    tone_, bd = _broken(n, n, 260, seed + 21, 1.5)
    t2, b2 = _broken(n, n, 1500, seed + 22, 1.2)
    Y = y[:, None] - _wob(s)[None, :] + .060 * fine + .050 * (tone_ - .5)
    Y = np.clip(Y, .002, tall - .002)                               # the layers jump a little from one broken piece to the next
    big = T.noise(n, 4, seed + 2, 4)
    grain = cv2.resize(np.random.default_rng(seed + 9).random((n // 2, n // 2)).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR) - .5
    tone = [T.rgb("#e6e9ec"), T.rgb("#bcd3ec"), T.rgb("#d3dbe4")]
    im = np.zeros((n, n, 3), np.float32)
    for a, b, k, _st in _layers(tall, seed):
        m = ((Y >= a) & (Y < b))
        f = (Y - a) / max(b - a, 1e-3)                              # 0 at the bottom of the year, 1 at its top
        im[m] = (tone[k] * (.92 + .11 * f[..., None]) * (.95 + .10 * big[..., None]))[m]
    # the thin layers inside a year: each a little lighter or bluer than the next, lost here and there
    lv = np.random.default_rng(seed + 3).uniform(0, 1, 260)
    u = Y / tall * 200
    k = np.clip(np.floor(u).astype(int), 0, 258)
    e = np.clip((u - np.floor(u)) / .25, 0, 1)
    th = (lv[k] * (1 - e) + lv[k + 1] * e - .5) * (.35 + 1.1 * np.clip(big * 1.6 - .4, 0, 1))
    im *= (1 + .15 * th)[..., None] * (1 - np.clip(-th, 0, 1)[..., None] * np.array([.10, .04, 0], np.float32))
    im *= (.90 + .20 * tone_ + .10 * (t2 - .5))[..., None]        # flat broken pieces, each caught by the light in its own way
    lit = np.clip(1 - bd / .16, 0, 1) ** 1.5
    im += (np.array([250, 252, 255], np.float32) - im) * (.55 * lit)[..., None]
    im *= (1 - .16 * np.clip(1 - np.roll(b2, int(5 * q), 0) / .16, 0, 1))[..., None]
    im += (np.array([248, 251, 255], np.float32) - im) * (.22 * np.clip(1 - b2 / .14, 0, 1))[..., None]
    deep = np.clip(1 - Y / 3.4, 0, 1)[..., None] ** 1.2
    im = im * (1 - .42 * deep) + T.rgb("#6fa6dc") * .42 * deep      # packed snow turning to blue ice with depth
    N1, N2 = cv2.resize(T.noise(512, 14, seed + 31, 3), (n, n)), cv2.resize(T.noise(512, 40, seed + 32, 2), (n, n))
    for a, b, k_, _st in _layers(tall, seed):                       # the crust between two years: now a band of clear blue ice of changing thickness with snow dust on its edge, now only a faint line
        hard = r.random() < .42
        r0, r1 = max(0, int((1 - (b + .42) / tall) * n)), min(n, int((1 - (b - .42) / tall) * n))
        R = slice(r0, r1)
        o = int(r.integers(0, n))
        n1, n2, d = np.roll(N1, o, 1)[R], np.roll(N2, o, 1)[R], Y[R] - b
        w = (.012 + .040 * n1) * (1 if hard else .45)
        sh = (np.clip(1 + d / .14, 0, 1) * (d < 0) * (.26 if hard else .12))[..., None]
        im[R] = im[R] * (1 - sh) + T.rgb("#86a9da") * sh
        ice = (np.clip(1.6 - np.abs(d) / w * 1.6, 0, 1) * (.78 if hard else .34 * np.clip(n1 * 2.4 - .7, 0, 1)))[..., None]
        im[R] = im[R] * (1 - ice) + (T.rgb("#4f94d6") * (.86 + .4 * tone_[R][..., None])).clip(0, 255) * ice
        dust = (np.exp(-((d - w - .010) / .016) ** 2) * np.clip(n2 * 2.6 - .8, 0, 1) * (1 if hard else .5))[..., None]
        im[R] = im[R] * (1 - dust) + np.array([252, 253, 255], np.float32) * dust
    for _ in range(26):                                           # tooth marks of the blade: a hand of parallel grooves, a dark side and a lit side
        x0, y0, L, a = r.uniform(0, n), r.uniform(.05, .8) * n, r.uniform(.05, .13) * n, r.normal(0, .16)
        for g in range(int(r.integers(4, 8))):
            x = x0 + g * 17 * q + r.normal(0, 1.5 * q)
            l = L * r.uniform(.6, 1.05)
            p0, p1 = (int(x), int(y0 + r.normal(0, 6 * q))), (int(x + math.sin(a) * l), int(y0 + l))
            m = np.zeros((n, n), np.uint8) if g == 0 else m
            cv2.line(m, p0, p1, int(r.integers(120, 230)), int(4 * q), cv2.LINE_AA)
        k0, k1 = max(0, int(y0 - 40 * q)), min(n, int(y0 + L + 40 * q))
        mm = cv2.GaussianBlur(m[k0:k1], (0, 0), 1.4 * q).astype(np.float32)[..., None] / 255
        im[k0:k1] = im[k0:k1] * (1 - .34 * mm) + T.rgb("#7f9ed0") * .34 * mm
        hi = np.roll(mm, int(4 * q), 1)
        im[k0:k1] += (np.array([252, 253, 255], np.float32) - im[k0:k1]) * .34 * np.clip(hi - mm, 0, 1)
    im *= (1 + .055 * grain)[..., None]
    pit = np.clip((cv2.resize(T.noise(1024, 90, seed + 7, 2), (n, n)) - .70) * 5, 0, 1)[..., None]     # small crumbled holes
    im = im * (1 - .30 * pit) + T.rgb("#8fabd6") * .30 * pit
    for _ in range(3600):                                         # sparkles
        c = (int(r.integers(1, n - 1)), int(r.integers(1, n - 1)))
        cv2.circle(im, c, 1, (255, 255, 255), -1)
    return T.done(im.clip(0, 255))


def tex_churn(n=2048, seed=61, size=10.0):
    """snow a crawler has run over, size x size metres: pairs of track bands with a bar pressed in every 20 cm, crumbled edges, clods, blade spill"""
    r = np.random.default_rng(seed)
    px = n / size
    f = T.noise(n, 5, seed, 4) * .6 + T.noise(n, 22, seed + 1, 3) * .4
    im = T.paint("#d2d4d8", "#b9c2d4", "#e6e8ec", f).astype(np.float32)
    sp = np.clip(T.strokes(n, 260, 520, 3, np.pi / 2, .05, seed + 2), 0, 1)[..., None]      # the blade scraped it smooth in long strokes
    im = im * (1 - .16 * sp) + T.rgb("#aebad2") * .16 * sp
    yy = np.arange(n)
    for k in range(5):                                            # five passes, the last one lies on top
        x0 = r.uniform(.12, .88) * n
        wob = (np.sin(yy / n * 2 * np.pi * int(r.integers(1, 3)) + r.uniform(0, 6)) * .10 * px).astype(int)
        ph = int(r.integers(0, 40))
        for sd in (-1, 1):
            cx = (x0 + sd * 1.05 * px + wob).astype(int)
            hw = int(.30 * px)
            pitch = .205 * px
            for row in range(n):
                xs = np.arange(cx[row] - hw, cx[row] + hw) % n
                t = ((row + ph) % pitch) / pitch
                c = (206, 210, 220) if t > .34 else (160, 174, 204) if t > .12 else (236, 238, 244)
                im[row, xs] = im[row, xs] * .35 + np.array(c, np.float32) * .65
                for e in (cx[row] - hw, cx[row] + hw):            # crumbled rim
                    q = np.arange(e - 5, e + 6) % n
                    im[row, q] = im[row, q] * .5 + (np.array([240, 242, 248], np.float32) if (row // 7 + e) % 3 else np.array([168, 180, 208], np.float32)) * .5
    for _ in range(900):                                          # clods
        c = (int(r.integers(8, n - 8)), int(r.integers(8, n - 8)))
        q = int(r.integers(3, 12))
        cv2.circle(im, (c[0] + 2, c[1] + 3), q, (158, 172, 206), -1, cv2.LINE_AA)
        cv2.circle(im, c, q, (240, 242, 248), -1, cv2.LINE_AA)
    im = cv2.GaussianBlur(im, (0, 0), 1.1)
    for _ in range(3000):
        c = (int(r.integers(1, n - 1)), int(r.integers(1, n - 1)))
        cv2.circle(im, c, 1, (255, 255, 255), -1)
    return T.done(im)


def tex_bluewall(n=2048, seed=64, tall=14.0):
    """the broken face of shelf ice, as high as the picture (tall metres), tiling sideways: white snow and firn layers on top, turning to deep clear blue,
    fluted fracture planes, white cracks, a dark wet band at the water"""
    r = np.random.default_rng(seed)
    y = tall * (1 - (np.arange(n) + .5) / n)                       # height above the water
    f = np.clip((y - (tall - 12.0)) / 12.0, 0, 1)                    # 0 at the water, 1 at the top edge
    col = np.zeros((n, 3), np.float32)
    stops = [(0, "#2f6fae"), (.25, "#4a8dcc"), (.55, "#7fb4e4"), (.78, "#b3d2ee"), (.90, "#d6dfe8"), (1, "#dedcd8")]
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        m = (f >= a) & (f <= b)
        u = ((f[m] - a) / (b - a))[:, None]
        col[m] = T.rgb(ca) * (1 - u) + T.rgb(cb) * u
    im = np.repeat(col[:, None, :], n, 1)
    fl = K._streak(n, seed, 10, 60).T * .55 + K._streak(n, seed + 1, 26, 150).T * .45        # flutes run down the face
    big = T.noise(n, 5, seed + 2, 4)
    im *= (.74 + .40 * fl[..., None]) * (.90 + .2 * big[..., None])
    lam = K._streak(n, seed + 3, 12, 120)
    top = np.clip((f - .72) / .2, 0, 1)[:, None, None]
    im *= 1 - .22 * top * (lam[..., None] - .5) * 2                # layers of snow in the upper part
    for k in range(9):                                            # dust lines between the years, close under the top
        yy = int(n * (1 - (tall - .5 - k * .42 - r.uniform(0, .1)) / tall))
        wob = (np.sin(np.arange(n) / n * 2 * np.pi * 3 + k) * 5).astype(int)
        for x in range(n):
            im[(yy + wob[x]) % n:(yy + wob[x]) % n + 3, x] *= .80
    for _ in range(120):                                          # white fracture lines
        p = np.array([r.uniform(0, n), r.uniform(.12 * n, n)])
        a = r.uniform(1.2, 1.9)
        pts = [p.copy()]
        for _j in range(int(r.integers(4, 12))):
            a += r.normal(0, .30)
            p = p + [math.cos(a) * 46, math.sin(a) * 46]
            pts.append(p.copy())
        cv2.polylines(im, [np.array(pts, np.int32)], False, (214, 236, 255), int(r.integers(1, 4)), cv2.LINE_AA)
    wet = np.clip(1 - y / 1.4, 0, 1)[:, None, None]
    im = im * (1 - .45 * wet) + T.rgb("#1c4f86") * .45 * wet
    return T.done(cv2.GaussianBlur(im, (0, 0), .8))


def tex_shoal(n=512):
    """ice going on under water, seen from above: bright turquoise at the wall, fading to nothing (RGBA; v = 0 at the wall)"""
    im = np.zeros((n, n, 4), np.float32)
    v = (np.arange(n) + .5) / n                                   # row 0 is v = 1 (far from the wall)
    k = np.clip(v, 0, 1)[:, None]                                  # 1 at the top row = far
    g = T.noise(n, 9, 4, 3)
    al = np.clip((1 - k) ** 1.6 * (.75 + .5 * g), 0, 1)
    im[..., 0], im[..., 1], im[..., 2] = 96, 214, 226
    im[..., 3] = al * 235
    return T.done(im)


def snow_mats(S):
    """the snow and ice surfaces of this module (K.mats(S) must have run)"""
    g = lambda name, fn, *a, **k: T.get(S.texdir, "lt_" + name, fn, *a, **k)
    S.mat("lt_strata", "#f2f2f0", g("strata29", tex_strata), 8.0, .66, bump=1.0)
    S.mat("lt_churn", "#d8d8d6", g("churn", tex_churn), 10.0, .66, bump=1.0)
    S.mat("lt_block", "#d6d8dc", rough=.6)                         # broken hard snow: a little bluer and glossier than the drift
    S.mat("lt_block_b", "#b9cbe6", rough=.42)
    S.mat("lt_lens", "#7fb2e6", rough=.10, emit=.20, alpha=.9)      # clear ice in a layer
    S.mat("lt_frost", "#eef3fb", rough=.5, emit=.12)
    S.mat("lt_hill_w", "#dde4f0", rough=1)
    S.mat("lt_hill_b", "#b9c9e6", rough=1)
    S.mat("lt_bamboo", "#c9a24e", rough=.55)
    S.mat("lt_bamboo_dk", "#8a6a2c", rough=.6)
    S.mat("lt_flag", "#d8552c", rough=.85)
    S.mat("lt_flag_f", "#c98a5c", rough=.9)                        # the faded one
    S.mat("lt_iron", "#2e3038", rough=.5, metal=.4)
    S.mat("lt_steel", "#6a7280", rough=.30, metal=.6)
    S.mat("lt_steel_lt", "#b4bcc8", rough=.22, metal=.7)
    S.mat("lt_rub", "#1e1c22", rough=.8)
    S.mat("lt_rope", "#c9a36a", rough=.9)
    S.mat("lt_wood", "#ffffff", T.get(S.texdir, "lt_wood", K.tex_board, 1024, 15, "#c9a46c", "#8a6238"), 1.6, .7, bump=.5)
    S.mat("lt_olive", "#5d6a3c", rough=.5, metal=.1)
    S.mat("lt_red", "#b8372a", rough=.45, metal=.1)
    S.mat("lt_orange", "#e0762a", rough=.45, metal=.1)
    S.mat("lt_canvas", "#b9a67c", rough=.95)
    S.mat("lt_glass", "#a6cfe8", rough=.06, metal=.1, alpha=.34)
    S.mat("lt_lamp", "#fff2cc", kind="flat", emit=1.1)
    S.mat("lt_soot", "#17161c", rough=.95)


def _need(S):
    if "snow_soft" not in S.mats:
        K.mats(S)
    if "lt_iron" not in S.mats:
        snow_mats(S)


# ---------------------------------------------------------------- the bulldozer
def tex_dzpaint(n=1024, seed=7, base="#e3a11f"):
    """worn machine paint (yellow-orange unless another base is given): riveted sheets, rust runs, chips down to the steel, grime"""
    im = T.plates(base, n, 3, 3, seed, .30).astype(np.float32)
    r = np.random.default_rng(seed)
    for _ in range(170):                                          # chips: rust rim, bare steel in the middle
        c = r.integers(0, n, 2)
        q = int(r.integers(3, 13))
        pts = np.array([[c[0] + math.cos(a) * q * r.uniform(.5, 1.3), c[1] + math.sin(a) * q * r.uniform(.4, 1.0)] for a in np.linspace(0, 6.28, 9)[:-1]], np.int32)
        cv2.fillPoly(im, [pts + [1, 2]], (120, 62, 30), cv2.LINE_AA)
        cv2.fillPoly(im, [(c + (pts - c) * .62).astype(np.int32)], (132, 138, 150), cv2.LINE_AA)
    g = np.clip(T.noise(n, 6, seed + 3, 4) * 2.2 - 1.2, 0, 1)[..., None]      # oily grime in patches
    im = im * (1 - .30 * g) + np.array([70, 52, 34], np.float32) * .30 * g
    return T.done(im)


def tex_blade(n=1024, seed=9, base="#dc9a1e"):
    """the pushing face of the blade (v = 0 at the cutting edge): scoured bright steel below, scratched paint above, snow smeared on"""
    r = np.random.default_rng(seed)
    v = 1 - (np.arange(n) + .5) / n
    worn = _ss((.74 - v[:, None] + .22 * (T.noise(n, 7, seed, 3) - .5)) / .22)[..., None]
    st = (K._streak(n, seed + 1, 9, 70).T * .6 + K._streak(n, seed + 2, 30, 200).T * .4)[..., None]      # scratches run up the face
    steel = np.array([148, 154, 166], np.float32) * (.72 + .5 * st)
    paint = T.rgb(base) * (.86 + .22 * st)
    im = paint * (1 - worn) + steel * worn
    rust = np.clip(T.noise(n, 12, seed + 4, 4) * 3 - 2.1, 0, 1)[..., None] * (1 - worn * .5)
    im = im * (1 - .6 * rust) + np.array([138, 72, 34], np.float32) * .6 * rust
    sn = _ss((T.noise(n, 5, seed + 5, 4) - .58 + .30 * (.25 - v[:, None]).clip(-1, .25) * 4) / .10)[..., None]      # packed snow low down
    im = im * (1 - sn) + np.array([226, 230, 238], np.float32) * sn
    for y in (int(n * .055), int(n * .945)):
        cv2.line(im, (0, y), (n, y), (70, 60, 50), 4)
    return T.done(cv2.GaussianBlur(im, (0, 0), .7))


def tex_stencil(text, w=512, h=160, fg=(244, 240, 226, 255), kind="stencil"):
    """stencilled letters on nothing (a see-through picture), as wide as they fit"""
    im = np.zeros((h, w, 4), np.uint8)
    size = int(h * .78)
    from PIL import Image, ImageDraw
    pil = Image.fromarray(im)
    d = ImageDraw.Draw(pil)
    f = _font(kind, size)
    while d.textlength(text, font=f) > w * .94 and size > 10:
        size -= 4
        f = _font(kind, size)
    d.text((w / 2, h / 2), text, font=f, fill=fg, anchor="mm")
    return np.asarray(pil).copy()


def dz_mats(S, color=None, number="No 4", fuel="DIESEL"):
    """the bulldozer's materials; returns the names to use for this colour and lettering (the usual paint keeps the plain names)"""
    _need(S)
    g = lambda name, fn, *a, **k: T.get(S.texdir, "lt_" + name, fn, *a, **k)
    M = {}
    if color and color.lower() != "#e3a11f":                      # another paint: its own four materials
        q = "_" + color.lstrip("#").lower()
        M = {k: k + q for k in ("lt_dz", "lt_dzp", "lt_dzd", "lt_blade")}
        if M["lt_dz"] not in S.mats:
            S.mat(M["lt_dz"], "#ffffff", g("dzpaint" + q, tex_dzpaint, 1024, 7, color), 1.5, .36, metal=.12, bump=.6)
            S.mat(M["lt_dzp"], _tone(color, .975), rough=.40, metal=.10)
            S.mat(M["lt_dzd"], _tone(color, .74), rough=.55, metal=.1)
            S.mat(M["lt_blade"], "#ffffff", g("blade" + q, tex_blade, 1024, 9, _tone(color, .97)), 1.0, .30, metal=.45, bump=.5)
    for key, text, a in (("lt_dzno", number, ()), ("lt_dzfuel", fuel, (512, 128, (40, 36, 34, 255)))):      # painted lettering: "" leaves it out
        if text and text != {"lt_dzno": "No 4", "lt_dzfuel": "DIESEL"}[key]:
            M[key] = key + "_" + _tag(text)
            if M[key] not in S.mats:
                S.mat(M[key], "#ffffff", g(M[key][3:], tex_stencil, text, *a), 1.0, .5, alpha=.995)
    if "lt_dz" in S.mats:
        return M
    S.mat("lt_dz", "#ffffff", g("dzpaint", tex_dzpaint), 1.5, .36, metal=.12, bump=.6)
    S.mat("lt_dzp", "#dd9c1e", rough=.40, metal=.10)               # the same paint without joints, for bars and castings
    S.mat("lt_dzd", "#a86c14", rough=.55, metal=.1)               # the undercarriage: dirty, in the shade
    S.mat("lt_blade", "#ffffff", g("blade", tex_blade), 1.0, .30, metal=.45, bump=.5)
    S.mat("lt_track", "#4c4c54", rough=.42, metal=.6)
    S.mat("lt_trackw", "#9a9da8", rough=.24, metal=.7)             # where steel is rubbed bright
    S.mat("lt_grille", "#ffffff", g("grille", K.tex_grille), .22, .5, bump=.6)
    S.mat("lt_seat", "#3c2618", rough=.6)
    S.mat("lt_dzglass", "#a9d2ea", rough=.06, metal=.1, alpha=.30)
    S.mat("lt_chrome", "#dfe6f0", rough=.10, metal=.9)
    S.mat("lt_dial", "#f4efe2", rough=.5)
    S.mat("lt_dzno", "#ffffff", g("dzno", tex_stencil, "No 4"), 1.0, .5, alpha=.995)
    S.mat("lt_dzfuel", "#ffffff", g("dzfuel", tex_stencil, "DIESEL", 512, 128, (40, 36, 34, 255)), 1.0, .5, alpha=.995)
    return M


def _zc(r, h, seg=14, r2=None):
    """a drum lying across (axis z), centred"""
    return cyl(r, h, r2, seg).move((0, -h / 2, 0)).move(rot=(90, 0, 0))


def _xc(r, h, seg=14, r2=None):
    """a drum pointing forward (axis x), centred"""
    return cyl(r, h, r2, seg).move((0, -h / 2, 0)).move(rot=(0, 0, -90))


RIVET = sphere(.013, 5, 3)


def _rivets(pts):
    return many(RIVET, [(p, (0, 0, 0), 1.0) for p in pts])


def _rect_pts(a, b, step=.09):
    """points along the edge of a rectangle between two opposite corners that lie in one plane"""
    a, b = np.array(a, float), np.array(b, float)
    ax = [k for k in range(3) if abs(a[k] - b[k]) > 1e-6]
    out = []
    c = [a.copy(), a.copy(), b.copy(), b.copy()]
    c[1][ax[0]] = b[ax[0]]
    c[3][ax[0]] = a[ax[0]]
    for p, q in zip(c, c[1:] + c[:1]):
        n = max(2, int(np.linalg.norm(q - p) / step))
        out += [p + (q - p) * u for u in np.linspace(0, 1, n, endpoint=False)]
    return out


def _track_loop(xs=-1.55, xi=1.45, rs=.44, ri=.40, yb=.09, pitch=.205):
    """the middle line of a crawler track: [(x, y, degrees)] for every shoe, starting under the sprocket and running forward on the ground"""
    pts = [(x, yb) for x in np.linspace(xs, xi, 60)]
    pts += [(xi + ri * math.cos(a), yb + ri + ri * math.sin(a)) for a in np.linspace(-np.pi / 2, np.pi / 2, 24)[1:]]
    top0, top1 = yb + 2 * ri, yb + 2 * rs
    pts += [(xi + (xs - xi) * u, top0 + (top1 - top0) * u - .030 * math.sin(u * math.pi * 3) ** 2) for u in np.linspace(0, 1, 60)[1:]]
    pts += [(xs + rs * math.cos(a), yb + rs + rs * math.sin(a)) for a in np.linspace(np.pi / 2, 1.5 * np.pi, 26)[1:-1]]
    p = np.array(pts + [pts[0]])
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = int(round(cum[-1] / pitch))
    out = []
    for k in range(n):
        s = (k + .5) / n * cum[-1]
        x, y = np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])
        x2, y2 = np.interp((s + .02) % cum[-1], cum, p[:, 0]), np.interp((s + .02) % cum[-1], cum, p[:, 1])
        x1, y1 = np.interp((s - .02) % cum[-1], cum, p[:, 0]), np.interp((s - .02) % cum[-1], cum, p[:, 1])
        out.append((float(x), float(y), math.degrees(math.atan2(y2 - y1, x2 - x1))))
    return out, cum[-1] / n


class _Painted:
    """a place seen through a table of material names: parts added through it take the colour and lettering chosen for one machine"""

    def __init__(s, S, M):
        s.S, s.M = S, M

    def add(s, m, mat, *a, **k):
        s.S.add(m, s.M.get(mat, mat), *a, **k)

    def __getattr__(s, k):
        return getattr(s.S, k)


def bulldozer(S, name="dozer", at=(0, 0, 0), yaw=0, snow=True, color=None, number="No 4", fuel="DIESEL"):
    """an old crawler bulldozer with a glazed cab, 5.7 m long with the blade, 3.7 m wide at the blade, 3.0 m to the cab roof (stack and roof lamps end at 3.2 m);
    it faces +x of its own metres and stands with its tracks on y = 0.
    snow = snow and icicles lying on it. color = its paint (yellow-orange when None). number and fuel = the lettering stencilled on the cab doors
    and on the tank; "" leaves one out.
    Moving parts: name (the whole machine: pos in world metres, rot [0, yaw, 0]) and its children
      name_blade      the blade with its push arms, hinged at (-0.25, 0.55, 0): rot [0, 0, a], a = 0..9 lifts the cutting edge 0..0.55 m
      name_sprocket   the two driving wheels at the back (radius 0.44) and name_idler, the two front wheels (radius 0.40): they roll with rot [0, 0, a];
                      when it drives d metres forward, a = -degrees(d / 0.40) for both (the track shoes themselves stand still)
      name_flap       the lid on the exhaust stack: rot [0, 0, 24] as built, up to about [0, 0, 70] when the engine blows
      name_lv1, name_lv2   the two levers the driver works: rot [0, 0, a], a about 4..17
    A driver rides with "ride": name and "at": [-0.78, 1.25, 0] (the seat, in the machine's metres).
    Standing points: name_right, name_left (beside the cab), name_rear, name_seat.
    Returns key points in its own metres: seat, exhaust, edge (the cutting edge), right, left, rear, roof, blade_pivot, door."""
    M = dz_mats(S, color, number, fuel)
    S_, S = S, _Painted(S, M)
    S.node(name, at, (0, yaw, 0))
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), sc=1.0, **k: S.add(m, mat, p, r, sc, node=name, **k)
    XS, XI, RS, RI, YB, ZT, SW = -1.55, 1.45, .44, .40, .09, 1.06, .58
    loop, pitch = _track_loop(XS, XI, RS, RI, YB)
    plate = box(pitch * .93, .030, SW, .004, False)
    bar = box(.032, .055, SW, .004, False).move((-pitch * .28, -.042, 0))
    rail = box(pitch * 1.02, .06, .045, 0, False)
    rails = rail.move((0, .045, -.11)) + rail.move((0, .045, .11))
    riv = []
    for s in (-1, 1):
        z = s * ZT
        sp = [((x, y, z), (0, 0, a), 1.0) for x, y, a in loop]
        A(many(plate, sp), "lt_track")
        A(many(bar, sp), "lt_trackw")
        A(many(rails, sp), "lt_track")
        if snow:                                                  # snow packed between the bars, on the upper run and round the wheels
            r = np.random.default_rng(5 + s)
            pk = [((x + r.normal(0, .02), y, z + r.uniform(-.2, .2)), (0, r.uniform(0, 360), a), (r.uniform(.06, .10), r.uniform(.03, .05), r.uniform(.07, .16))) for x, y, a in loop if y > .5 and r.random() < .75]
            A(many(lump(1, .7, 7, 4), pk), "snow_soft")
        # the roller frame inside the loop: beam, five rollers, two carrier rollers, the spring that keeps the track tight
        A(box(2.55, .26, .36, .03), "lt_dzd", (-.05, .30, z))
        A(many(_zc(.135, .30, 14), [((x, .30, z), (0, 0, 0), 1.0) for x in (-1.0, -.5, 0, .5, 1.0)]), "lt_track")
        A(many(_zc(.062, .03, 10), [((x, .30, z + s * .185), (0, 0, 0), 1.0) for x in (-1.0, -.5, 0, .5, 1.0)]), "lt_iron")
        A(box(2.5, .07, .03, .01), "lt_dzp", (-.05, .20, z + s * .20))
        riv += [(x, .235, z + s * .217) for x in np.linspace(-1.2, 1.1, 12)]
        A(many(_zc(.085, .24, 10), [((x, .775, z), (0, 0, 0), 1.0) for x in (-.62, .52)]), "lt_track")
        A(many(box(.07, .24, .07, .01), [((x, .56, z + s * .16), (0, 0, 0), 1.0) for x in (-.62, .52)]), "lt_dzd")
        A(_xc(.085, .95, 12), "lt_dzd", (.68, .64, z))
        A(box(.46, .16, .36, .03), "lt_dzd", (1.22, .41, z))
        A(_zc(.37, .30, 20), "lt_dz", (XS, YB + RS, s * (ZT - .44)))                              # final drive case
        riv += [(XS + math.cos(q) * .31, YB + RS + math.sin(q) * .31, s * (ZT - .285)) for q in np.linspace(0, 6.28, 13)[:-1]]
        A(box(.22, .16, .36, .02), "lt_dzd", (-.25, .47, s * (ZT + .34)))                        # the trunnion the blade arm turns on
        A(sphere(.095, 12, 8), "lt_steel", (-.25, .55, s * (ZT + .46)))
        # mud guard over the track, with a lip and brackets
        A(box(2.95, .035, .74, .012), "lt_dz", (-.30, 1.0, s * (ZT - .02)))
        A(box(2.95, .10, .03, .01), "lt_dz", (-.30, .93, s * (ZT + .345)))
        A(box(.03, .16, .74, .01), "lt_dz", (1.16, .88, s * (ZT - .02)), (0, 0, 18))
        A(many(box(.05, .09, .5, .01), [((x, .92, s * (ZT - .10)), (0, 0, 0), 1.0) for x in (-1.5, -.6, .3, 1.0)]), "lt_dzd")
        riv += [(x, 1.04, s * (ZT + .32)) for x in np.linspace(-1.7, 1.1, 22)]
    # the turning wheels are their own parts, so the plan can spin them
    S.node(name + "_sprocket", (XS, YB + RS, 0), (0, 0, 0), parent=name)
    S.node(name + "_idler", (XI, YB + RI, 0), (0, 0, 0), parent=name)
    nt = 13
    star = []
    for k in range(nt):
        a = k / nt * 2 * np.pi
        for da, rr in ((-.150, RS - .075), (-.075, RS + .035), (.075, RS + .035), (.150, RS - .075)):
            star.append((math.cos(a + da) * rr, math.sin(a + da) * rr))
    hub = lathe([(.001, .13), (.07, .13), (.085, .10), (.16, .09), (.18, .06), (.30, .05), (.30, -.05), (.001, -.05)], 20).move(rot=(90, 0, 0))
    for s in (-1, 1):
        z = s * ZT
        S.add(extrude(star, .07), "lt_trackw", (0, 0, z), node=name + "_sprocket")
        S.add(hub if s > 0 else hub.move(rot=(180, 0, 0)), "lt_dz", (0, 0, z), node=name + "_sprocket")
        S.add(many(_zc(.022, .03, 6), [((math.cos(q) * .125, math.sin(q) * .125, z + s * .10), (0, 0, 0), 1.0) for q in np.linspace(0, 6.28, 9)[:-1]]), "lt_iron", node=name + "_sprocket")
        S.add(many(_zc(.045, .012, 10), [((math.cos(q) * .235, math.sin(q) * .235, z + s * .052), (0, 0, 0), 1.0) for q in np.linspace(.3, 6.58, 6)[:-1]]), "lt_soot", node=name + "_sprocket")
        S.add(box(.05, .012, .09, .003, False), "lt_frost", (.20, .14, z + s * .056), node=name + "_sprocket")           # a splash of white paint shows the turning
        idl = lathe([(.001, .07), (.10, .07), (.12, .035), (.29, .035), (.32, .09), (RI - .02, .09), (RI - .02, -.09), (.32, -.09), (.29, -.035), (.12, -.035), (.10, -.07), (.001, -.07)], 22).move(rot=(90, 0, 0))
        S.add(idl, "lt_dz", (0, 0, z), node=name + "_idler")
        S.add(many(_zc(.055, .012, 10), [((math.cos(q) * .205, math.sin(q) * .205, z + s * .036), (0, 0, 0), 1.0) for q in np.linspace(0, 6.28, 6)[:-1]]), "lt_soot", node=name + "_idler")
        S.add(_zc(.05, .03, 8), "lt_iron", (0, 0, z + s * .075), node=name + "_idler")
    # main frame, engine hood, radiator
    A(box(3.70, .50, 1.36, .04), "lt_dzd", (.10, .42, 0))
    A(box(.34, .36, 1.52, .04), "lt_dzp", (2.08, .44, 0))                                            # the hard nose under the radiator
    hood = loft([sring(x, .50, .92, 1.96, p=7, n=32) for x in (.22, 1.96)]).outward((1.1, 1.4, 0))
    A(hood, "lt_dz")
    A(loft([sring(x, .56, .88, 2.04, p=8, n=32) for x in (1.96, 2.14)]).outward((2.05, 1.4, 0)), "lt_dz")
    A(box(.02, .88, .86, .004), "lt_grille", (2.145, 1.02, 0))
    A(many(box(.03, .92, .028, .006), [((2.165, 1.0, z), (0, 0, 0), 1.0) for z in np.linspace(-.40, .40, 9)]), "lt_dzp")
    A(many(box(.035, .05, .92, .008), [((2.165, y, 0), (0, 0, 0), 1.0) for y in (.99, 1.44, 1.90)]), "lt_dzp")
    A(cyl(.05, .06, seg=10), "lt_chrome", (2.05, 2.04, 0))
    A(box(.012, .09, .30, .003), "lt_steel_lt", (2.182, 1.93, 0))
    riv += [tuple(q) for q in sring(2.03, .565, .875, 2.045, p=8, n=44)] + [tuple(q) for x in (.30, 1.08, 1.90) for q in sring(x, .506, 1.0, 1.966, p=7, n=40) if q[1] > 1.02]
    for s in (-1, 1):                                             # louvres in the hood sides, a dark opening behind each set
        for x0 in (.66, 1.46):
            A(box(.56, .52, .012, .003), "lt_soot", (x0, 1.22, s * .500))
            A(many(box(.52, .012, .075, .003, False), [((x0, y, s * .522), (38 * s, 0, 0), 1.0) for y in np.linspace(1.27, 1.70, 6)]), "lt_dz")
            riv += _rect_pts((x0 - .30, 1.19, s * .508), (x0 + .30, 1.77, s * .508), .10)
        A(many(box(.07, .03, .02, .004), [((x, 1.83, s * .497), (0, 0, 0), 1.0) for x in (.42, 1.06, 1.72)]), "lt_steel_lt")                 # latches
        A(tube([(.30, 1.975, s * .16), (1.90, 1.975, s * .16)], .012, 5), "lt_iron")                                                          # hinge rods
    A(lathe([(.034, 0), (.034, .20), (.088, .22), (.10, .32), (.084, .385), (.112, .395), (.112, .42), (.001, .46)], 14), "lt_dzp", (1.40, 1.955, -.24))    # air cleaner
    A(cyl(.095, .44, seg=14), "lt_soot", (.78, 1.955, .24))                                          # silencer and stack
    A(cyl(.105, .03, seg=14), "lt_iron", (.78, 2.02, .24))
    A(cyl(.105, .03, seg=14), "lt_iron", (.78, 2.34, .24))
    A(tube([(.78, 2.38, .24), (.78, 3.10, .24)], .05, 10), "lt_soot")
    S.node(name + "_flap", (.73, 3.105, .24), (0, 0, 24), parent=name)
    S.add(cyl(.060, .012, seg=12), "lt_iron", (.05, 0, 0), node=name + "_flap")
    S.add(box(.07, .02, .03, .004, False), "lt_iron", (-.035, .005, 0), node=name + "_flap")
    # the front frame that carries the lifting rams, lamps on its top bar
    for s in (-1, 1):
        A(box(.12, 1.50, .14, .02), "lt_dzp", (2.37, .52, s * .74))
        A(box(.30, .09, .10, .015), "lt_dzp", (2.24, 1.66, s * .74))
        A(tube([(2.60, 1.02, s * .74), (2.60, 1.82, s * .74)], .075, 12), "lt_dzp")                   # ram barrel
        A(cyl(.092, .06, seg=12), "lt_steel", (2.60, 1.0, s * .74))
        A(box(.30, .15, .22, .02), "lt_dzd", (2.50, 1.78, s * .74))
        A(_zc(.03, .30, 8), "lt_steel_lt", (2.60, 1.86, s * .74))
        A(tube([(2.60, 1.74, s * .82), (2.44, 1.90, s * .86), (2.16, 1.80, s * .66), (2.0, 1.60, s * .60)], .022, 6), "lt_rub")               # oil hoses
        A(tube([(2.60, 1.10, s * .82), (2.46, 1.30, s * .88), (2.20, 1.50, s * .68), (2.0, 1.50, s * .60)], .022, 6), "lt_rub")
        A(lathe([(.001, -.11), (.06, -.10), (.10, -.03), (.108, .04)], 14).move(rot=(0, 0, -90)), "lt_dzp", (2.42, 2.20, s * .60))            # head lamps
        A(lathe([(.108, .035), (.115, .05), (.10, .062)], 14).move(rot=(0, 0, -90)), "lt_chrome", (2.42, 2.20, s * .60))
        A(sphere(.098, 12, 7).move(scale=(.30, 1, 1)), "lt_lamp", (2.468, 2.20, s * .60), shadow=False)
        A(box(.04, .12, .04, .008), "lt_iron", (2.40, 2.06, s * .60))
    A(box(.14, .12, 1.74, .02), "lt_dzp", (2.37, 1.98, 0))
    # driver's cab: riveted lower panels, glass all round, a roof with a peak
    CX0, CX1, CW, FY, SY, HY, RY = -1.46, .22, .80, 1.02, 1.80, 2.76, 2.94
    A(box(CX1 - CX0 + .10, .05, 2 * CW + .04, .012), "lt_iron", ((CX0 + CX1) / 2, FY - .03, 0))
    for x in (CX0, CX1):
        A(box(.035, SY - FY, 2 * CW, .008), "lt_dz", (x, FY, 0))
        A(box(.045, RY - HY, 2 * CW, .008), "lt_dz", (x, HY, 0))
        riv += _rect_pts((x + (.02 if x > 0 else -.02), FY + .05, -CW + .06), (x + (.02 if x > 0 else -.02), SY - .05, CW - .06))
    for s in (-1, 1):
        A(box(CX1 - CX0, SY - FY, .035, .008), "lt_dz", ((CX0 + CX1) / 2, FY, s * CW))
        A(box(CX1 - CX0, RY - HY, .045, .008), "lt_dz", ((CX0 + CX1) / 2, HY, s * CW))
        A(many(box(.065, RY - FY, .065, .012), [((x, FY, s * CW), (0, 0, 0), 1.0) for x in (CX0, -.56, CX1)]), "lt_dz")
        zz = s * (CW + .02)
        riv += _rect_pts((CX0 + .06, FY + .05, zz), (-.60, SY - .05, zz)) + _rect_pts((-.50, FY + .05, zz), (CX1 - .06, SY - .05, zz))
        riv += [(x, HY + .09, zz + s * .006) for x in np.linspace(CX0 + .05, CX1 - .05, 19)]
        S.line([[(-.52, FY + .02, zz), (-.52, HY, zz), (.16, HY, zz), (.16, FY + .02, zz)]], .010, node=name)                                 # the door
        A(box(.12, .028, .03, .006), "lt_chrome", (-.42, 1.62, zz + s * .012))
        A(many(cyl(.018, .10, seg=6), [((.165, y, zz + s * .008), (0, 0, 0), 1.0) for y in (1.2, 1.62, 2.3)]), "lt_iron")
        xa, xb = (-.42, .06) if s > 0 else (.06, -.42)
        if number:
            A(_quad((xa, 1.22, zz + s * .004), (xb, 1.22, zz + s * .004), (xb, 1.40, zz + s * .004), (xa, 1.40, zz + s * .004)), "lt_dzno", shadow=False)
        A(many(box(.80, .96, .012, .002), [((x, SY, s * CW), (0, 0, 0), 1.0) for x in (-1.01,)]), "lt_dzglass", shadow=False)                  # side glass
        A(box(.66, .96, .012, .002), "lt_dzglass", (-.19, SY, s * CW), shadow=False)
        A(box(.03, .08, .44, .01), "lt_iron", (-.20, .78, s * (ZT + .42)))                                                                   # a step on the track frame
        A(box(.26, .03, .30, .008), "lt_iron", (-.20, .86, s * (ZT + .50)))
        A(tube([(.16, 1.9, s * (CW + .06)), (.20, 2.2, s * (CW + .10)), (.16, 2.5, s * (CW + .06))], .014, 6), "lt_iron")                      # grab handle
        # frost creeping in from the corners of the glass
        fr = [[(-1.40, SY + .01), (-1.12, SY + .01), (-1.40, SY + .30)], [(-.60, HY - .01), (-.86, HY - .01), (-.60, HY - .26)], [(.12, SY + .01), (-.10, SY + .01), (.12, SY + .24)]]
        for tri in fr:
            V = [(x, y, s * (CW + .010)) for x, y in tri]
            A(_both(Mesh(V, [[0, 1, 2]])), "lt_frost", shadow=False)
    A(box(.012, .96, .76, .002), "lt_dzglass", (CX1, SY, .39), shadow=False)                                                              # two front panes, one rear
    A(box(.012, .96, .76, .002), "lt_dzglass", (CX1, SY, -.39), shadow=False)
    A(box(.045, .96, .05, .008), "lt_dz", (CX1, SY, 0))
    A(box(.012, .96, 1.52, .002), "lt_dzglass", (CX0, SY, 0), shadow=False)
    for z in (-.39, .39):                                         # wipers
        A(tube([(CX1 + .02, HY - .04, z), (CX1 + .025, HY - .40, z + .22)], .007, 4), "lt_rub")
        A(box(.012, .30, .02, .002), "lt_rub", (CX1 + .022, HY - .56, z + .22), (20, 0, 0))
    A(box(CX1 - CX0 + .34, .05, 2 * CW + .22, .02), "lt_dz", ((CX0 + CX1) / 2 + .05, RY, 0))                                                 # roof
    A(box(.26, .03, 2 * CW + .22, .01), "lt_dz", (CX1 + .28, RY - .045, 0), (0, 0, -14))
    A(many(box(.03, .025, 2 * CW + .16, .006), [((x, RY + .05, 0), (0, 0, 0), 1.0) for x in (-1.2, -.62, -.04)]), "lt_dzp")
    riv += _rect_pts((CX0 - .08, RY + .052, -CW - .08), (CX1 + .18, RY + .052, CW + .08), .11)
    for z in (-.62, .62):                                         # work lamps on the roof, one looking back
        A(lathe([(.001, -.09), (.05, -.08), (.085, -.02), (.09, .03)], 12).move(rot=(0, 0, -90)), "lt_iron", (CX1 + .10, RY + .13, z))
        A(sphere(.082, 10, 6).move(scale=(.30, 1, 1)), "lt_lamp", (CX1 + .135, RY + .13, z), shadow=False)
        A(box(.03, .09, .03, .006), "lt_iron", (CX1 + .08, RY + .04, z))
    A(lathe([(.001, -.09), (.05, -.08), (.085, -.02), (.09, .03)], 12).move(rot=(0, 0, 90)), "lt_iron", (CX0 - .06, RY + .13, 0))
    A(sphere(.082, 10, 6).move(scale=(.30, 1, 1)), "lt_lamp", (CX0 - .095, RY + .13, 0), shadow=False)
    # inside the cab: seat, levers, a dash with dials
    A(box(.50, .36, .58, .03), "lt_iron", (-1.02, FY, 0))
    A(box(.50, .12, .58, .05), "lt_seat", (-1.02, FY + .36, 0))
    A(box(.14, .56, .58, .05), "lt_seat", (-1.30, FY + .44, 0), (0, 0, 8))
    for z in (-.16, .08):
        A(tube([(-.36, FY, z), (-.46, FY + .66, z)], .014, 6), "lt_steel")
        A(sphere(.032, 8, 5), "lt_rub" if z < 0 else "lt_red", (-.46, FY + .68, z))
    for i_, z in ((1, -.05), (2, .20)):                           # the two he works are parts of their own (name_lv1, name_lv2): they turn on the floor, rot [0, 0, a]
        S.node(name + "_lv%d" % i_, (-.36, FY, z), (0, 0, 0), parent=name)
        S.add(tube([(0, 0, 0), (-.10, .66, 0)], .019, 6), "lt_steel", node=name + "_lv%d" % i_)
        S.add(sphere(.045, 9, 6).move((-.10, .68, 0)), "lt_red", node=name + "_lv%d" % i_)
    A(box(.07, .30, 1.0, .02), "lt_iron", (CX1 - .07, 1.42, 0))
    A(many(_xc(.055, .012, 12), [((CX1 - .112, 1.58, z), (0, 0, 0), 1.0) for z in (-.3, -.1, .1, .3)]), "lt_dial", shadow=False)
    # fuel tank behind the cab, winch and drawbar at the very back
    A(box(.46, .84, 1.46, .06), "lt_dz", (-1.72, 1.0, 0))
    A(many(box(.49, .86, .05, .012), [((-1.72, .995, z), (0, 0, 0), 1.0) for z in (-.45, .45)]), "lt_iron")
    A(cyl(.055, .05, seg=10), "lt_chrome", (-1.72, 1.84, .55))
    if fuel:
        A(_quad((-1.955, 1.48, -.34), (-1.955, 1.48, .34), (-1.955, 1.65, .34), (-1.955, 1.65, -.34)), "lt_dzfuel", shadow=False)
    riv += _rect_pts((-1.952, 1.06, -.68), (-1.952, 1.80, .68), .10)
    A(_zc(.17, .50, 16), "lt_iron", (-2.12, .80, 0))
    A(many(_zc(.24, .03, 16), [((-2.12, .80, z), (0, 0, 0), 1.0) for z in (-.26, .26)]), "lt_dzp")
    A(many(_zc(.178, .028, 16), [((-2.12, .80, z), (0, 0, 0), 1.0) for z in np.linspace(-.2, .2, 9)]), "lt_steel")                             # wire rope on the drum
    A(box(.50, .40, .70, .03), "lt_dzd", (-1.92, .50, 0))
    A(box(.34, .07, .20, .02), "lt_iron", (-2.24, .40, 0))
    A(cyl(.03, .12, seg=8), "lt_steel", (-2.34, .38, 0))
    # things a driver keeps on the mud guards
    A(box(.56, .24, .36, .02), "lt_dzp", (.72, 1.035, 1.10))                                           # tool box
    A(box(.58, .03, .38, .01), "lt_dzp", (.72, 1.275, 1.10))
    A(box(.08, .05, .02, .004), "lt_steel_lt", (.72, 1.20, 1.285))
    A(box(.34, .46, .16, .04), "lt_olive", (.60, 1.035, -1.12), (0, 8, 0))                              # petrol can, strapped on
    A(cyl(.03, .05, seg=8), "lt_iron", (.50, 1.495, -1.12))
    A(tube([(.60, 1.50, -1.16), (.66, 1.56, -1.16), (.72, 1.50, -1.16)], .012, 5), "lt_iron")
    ch = [(.05 + .10 * math.cos(q) * (1 + .012 * k), 1.04 + .004 * k, -1.12 + .10 * math.sin(q) * (1 + .012 * k)) for k, q in enumerate(np.linspace(0, 6.28 * 3, 40))]
    A(tube(ch, .018, 5), "lt_iron")                                                                    # a coiled tow chain
    A(_rivets(riv), "lt_dzp", shadow=False)
    if snow:
        A(box(1.5, .07, .9, .035), "snow_soft", (1.0, 1.955, 0))
        A(many(lump(1, .5, 10, 5), [((.5, 1.98, -.2), (0, 20, 0), (.34, .12, .22)), ((1.5, 1.98, .15), (0, 70, 0), (.30, .10, .24)), ((-.6, RY + .05, .1), (0, 10, 0), (.7, .09, .6)), ((-.2, RY + .05, -.4), (0, 40, 0), (.4, .07, .3)),
                                     ((-1.72, 1.84, -.2), (0, 0, 0), (.2, .08, .5)), ((-1.0, 1.02, 1.12), (0, 0, 0), (.5, .07, .22)), ((-.9, 1.02, -1.10), (0, 0, 0), (.6, .08, .24)), ((.2, 1.02, 1.12), (0, 0, 0), (.3, .05, .2))]), "snow_soft")
        g = Grp(S_, node=None)
        g.node = name
        icicles(g, (-1.7, .93, ZT + .36), (1.1, .93, ZT + .36), 16, 3, (.05, .22))
        icicles(g, (-1.7, .93, -ZT - .36), (1.1, .93, -ZT - .36), 16, 4, (.05, .22))
        icicles(g, (CX0 - .1, RY, CW + .1), (CX1 + .2, RY, CW + .1), 9, 5, (.04, .16))
    # ---- the blade and its frame: one part, hinged on the trunnions
    PV = (-.25, .55, 0.0)
    bn = name + "_blade"
    S.node(bn, PV, (0, 0, 0), parent=name)
    Bl = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, (p[0] - PV[0], p[1] - PV[1], p[2]), r, node=bn, **k)
    BW = 1.85
    ks = np.linspace(0, 1, 11)
    prof = [(2.98 + .24 * (2 * k - 1) ** 2, .02 + 1.20 * k) for k in ks]
    zs = np.linspace(-BW, BW, 9)
    face = sheet(np.array([[(x, y, z) for z in zs] for x, y in prof]), flip=True)
    face.uv = np.array([[(z + BW) / 1.25, k] for k in ks for z in zs])
    Bl(face, "lt_blade")
    back = sheet(np.array([[(x - .05, y, z) for z in zs] for x, y in prof]))
    Bl(back, "lt_dz")
    for s in (-1, 1):                                             # end plates, push arms, braces, the rod of each ram
        Bl(extrude([(x, y) for x, y in prof] + [(2.98, 1.22), (2.80, 1.10), (2.80, .14)], .035), "lt_dz", (0, 0, s * BW))
        Bl(extrude([(-.43, .43), (-.43, .67), (-.10, .71), (2.84, .58), (2.84, .30), (-.10, .40)], .13), "lt_dzp", (0, 0, s * 1.56))
        Bl(_zc(.125, .10, 14), "lt_dzd", (-.25, .55, s * 1.545))
        Bl(tube([(1.25, .62, s * 1.56), (2.84, 1.08, s * 1.30)], .042, 8), "lt_dzp")
        Bl(tube([(1.90, .80, s * 1.455), (2.20, .89, s * 1.40)], .060, 8), "lt_dzd")
        Bl(tube([(2.62, .55, s * .74), (2.612, 1.10, s * .74)], .033, 8), "lt_chrome")
        Bl(box(.10, .14, .16, .02), "lt_dzd", (2.62, .47, s * .74))
        Bl(_zc(.028, .22, 8), "lt_steel_lt", (2.62, .56, s * .74))
        Bl(many(box(.20, 1.02, .03, .008), [((2.87, .12, z), (0, 0, 0), 1.0) for z in (s * .55, s * 1.30)]), "lt_dz")                         # ribs on the back
    Bl(tube([(2.62, .45, -1.56), (2.62, .45, 1.56)], .07, 10), "lt_dzp")
    Bl(box(.16, .13, 2 * BW, .02), "lt_dz", (3.13, 1.12, 0))
    Bl(box(.14, .10, 2 * BW - .1, .02), "lt_dz", (2.86, .62, 0))
    Bl(box(.035, .17, 2 * BW + .02, .006), "lt_trackw", (3.236, -.01, 0), (0, 0, 24))                                                         # cutting edge and its bolts
    Bl(_rivets([(3.208, .115, z) for z in np.linspace(-BW + .15, BW - .15, 11)]), "lt_iron", shadow=False)
    Bl(_rivets([(2.925, y, z) for z in np.linspace(-BW + .1, BW - .1, 21) for y in (.20, 1.02)]), "lt_dzp", shadow=False)
    if snow:
        r = np.random.default_rng(12)
        Bl(many(lump(1, .6, 8, 4), [((3.05 + r.uniform(-.03, .05), r.uniform(.03, .30), z), (0, r.uniform(0, 360), 0), (r.uniform(.10, .22), r.uniform(.05, .12), r.uniform(.14, .34))) for z in np.linspace(-BW + .2, BW - .2, 12)]), "snow_soft")
        Bl(box(.20, .06, 2 * BW - .3, .03), "snow_soft", (3.12, 1.24, 0))
    kp = dict(seat=(-.78, FY, 0.0), exhaust=(.78, 3.16, .24), edge=(3.24, 0.0, 0.0), right=(-.3, 0.0, 2.35), left=(-.3, 0.0, -2.35), rear=(-3.2, 0.0, 0.0), roof=(-.62, RY + .05, 0.0), blade_pivot=PV, door=(-.19, 0.0, 1.9))
    for k in ("right", "left", "rear", "seat"):
        S.spot(f"{name}_{k}", _to_world(at, yaw, kp[k]))
    return kp


# ---------------------------------------------------------------- the buried car
def _car(S, name, at, yaw, **more):
    """the giant snow car of snowcar.py; returns its key points in the car's own metres. more = further arguments, passed on if snowcar() knows them"""
    C.mats(S)
    known = inspect.signature(C.snowcar).parameters
    return dict(C.snowcar(S, name, at, yaw, **{k: v for k, v in more.items() if k in known and k not in ("S", "name", "at", "yaw")}) or {})


# ---------------------------------------------------------------- camp things
def drum(g, at=(0, 0, 0), rot=(0, 0, 0), mat="lt_red", band="lt_frost"):
    """a 200 litre fuel drum, 0.88 m tall and 0.6 m across, with two rolling hoops and a painted band; rot = (90, yaw, 0) lays it down (then lift it by 0.3).
    mat = its paint ("lt_red", "lt_olive", "lt_orange" or any material), band = the band's. g = a place or a group"""
    g = _grp(g)
    prof = [(.001, 0), (.285, 0), (.29, .012), (.29, .27), (.303, .285), (.303, .305), (.29, .32), (.29, .56), (.303, .575), (.303, .595), (.29, .61), (.29, .868), (.285, .88), (.262, .88), (.262, .862), (.001, .862)]
    g.add(lathe(prof, 18).move(rot=rot), mat, at)
    g.add(lathe([(.293, .385), (.293, .50)], 18).move(rot=rot), band, at, shadow=False)
    g.add(cyl(.03, .02, seg=8).move((.17, .862, 0)).move(rot=rot), "lt_iron", at)


def shovel(g, at=(0, 0, 0), rot=(0, 0, 0)):
    """a shovel 1.3 m long standing with its blade in the snow; its own zero is the blade's lower edge, rot leans and turns it. g = a place or a group"""
    g = _grp(g)
    bl = sheet(np.array([[(x, y, .04 * (x / .12) ** 2 - .02 * y) for x in np.linspace(-.12, .12, 5)] for y in (0, .15, .30)]))
    for m, mat in ((tube([(0, .26, -.008), (0, 1.18, 0)], .018, 7), "lt_wood"), (tube([(-.07, 1.30, 0), (-.07, 1.21, 0), (0, 1.16, 0), (.07, 1.21, 0), (.07, 1.30, 0), (-.07, 1.30, 0)], .014, 6), "lt_wood"),
                   (_both(bl), "lt_steel"), (cyl(.024, .14, seg=7).move((0, .24, -.008)), "lt_steel")):
        g.add(m.move(rot=rot), mat, at)


def jerrycan(g, at=(0, 0, 0), yaw=0, mat="lt_olive"):
    """a fuel can 0.34 m wide and 0.16 m deep, 0.54 m tall with its spout and handle. g = a place or a group"""
    g = _grp(g)
    for m, mat_ in ((box(.34, .46, .16, .04), mat), (cyl(.03, .05, seg=8).move((-.10, .46, 0)), "lt_iron"), (tube([(-.02, .47, 0), (.04, .53, 0), (.10, .47, 0)], .012, 5), "lt_iron")):
        g.add(m.move(rot=(0, yaw, 0)), mat_, at)


def bamboo(g, a, b, r=.028, mat="lt_bamboo"):
    """a bamboo pole from the point a to the point b with its knots, r thick at the foot. g = a place or a group"""
    g = _grp(g)
    a, b = np.array(a, float), np.array(b, float)
    L = float(np.linalg.norm(b - a))
    g.add(tube([a, (a + b) / 2, b], [r, r * .92, r * .8], 8), mat)
    g.add(many(sphere(1, 7, 4), [(a + (b - a) * u, (0, 0, 0), r * 1.28 * (1 - .2 * u)) for u in np.arange(.2, L - .1, .42) / L]), "lt_bamboo_dk")


def trail_flag(g, at, h=2.5, lean=(4, 0, -5), seed=1, mat="lt_flag"):
    """a small flag on a bamboo stick h metres tall, as they mark a trail over snow; lean = how it is tilted (degrees), mat = the cloth
    ("lt_flag" bright, "lt_flag_f" faded). g = a place or a group"""
    g = _grp(g)
    r = np.random.default_rng(seed)
    R = trs((0, 0, 0), lean)[:3, :3]
    top = np.array(at, float) + R @ [0, h, 0]
    bamboo(g, at, top, .018)
    w = .50
    P_ = [np.array(at, float) + R @ p for p in ([0, h - .04, 0], [0, h - .36, 0], [w, h - .22 + r.uniform(-.05, .05), .08])]
    g.add(_both(Mesh(P_, [[0, 1, 2]])), mat, shadow=False)


def ladder(g, at=(0, 0, 0), h=7.7, yaw=0.0, lean=-11.5):
    """a wooden ladder h metres long, 0.5 m wide, its foot at `at`; lean = how far it tips from upright (degrees), yaw turns it.
    As built it leans towards +x: yaw 90 with lean -11.5 against a wall on the +x side. g = a place or a group"""
    g = _grp(g)
    lad = _join([box(.045, h, .07, .006).move((sx * .22, 0, 0)) for sx in (-1, 1)] + [tube([(-.22, y, 0), (.22, y, 0)], .017, 5) for y in np.arange(.3, h - .1, .32)])
    g.add(lad.move(rot=(0, yaw, 0)).move(rot=(0, 0, lean)), "lt_wood", at)


def sledge(g, L=3.2, w=.62, load=True, at=(0, 0, 0), yaw=0.0):
    """a hand-hauled sledge L metres long and w wide, its front towards +x: wooden runners turned up in front, uprights, cross bars;
    load = three drums and a crate under lashings, with snow on top (1.0 m high in all). g = a place (then it stands at `at`, turned by yaw) or a group"""
    g = _grp(g, at, yaw)
    ms = []
    for sz in (-1, 1):
        z = sz * w / 2
        run = [(x, .025, z) for x in np.linspace(-L / 2, L / 2 - .5, 5)] + [(L / 2 - .5 + .44 * math.sin(a), .025 + .44 * (1 - math.cos(a)), z) for a in np.radians(np.linspace(14, 80, 6))]
        ms.append(tube(run, .026, 6))
        ms.append(tube([(-L / 2, .27, z), (L / 2 - .55, .27, z), run[-1]], .020, 6))
        ms += [tube([(x, .03, z), (x, .27, z)], .017, 5) for x in np.linspace(-L / 2 + .12, L / 2 - .62, 5)]
    ms += [tube([(x, .27, -w / 2), (x, .27, w / 2)], .018, 5) for x in np.linspace(-L / 2 + .12, L / 2 - .62, 5)]
    ms += [box(L - .7, .018, .09, .004).move((-.33, .285, z)) for z in np.linspace(-w / 2 + .07, w / 2 - .07, 4)]
    g.add(_join(ms), "lt_wood")
    if load:
        for k, x in enumerate((-1.05, -.42, .22)):
            drum(g, (x, .60, -.44), (90, 0, 0), "lt_red" if k != 1 else "lt_olive")
        g.add(box(.62, .40, .52, .02), "lt_wood", (.92, .30, 0))
        g.add(box(.66, .05, .56, .02), "lt_canvas", (.92, .70, 0))
        g.add(_join([tube([(x, .27, -w / 2), (x, .75, -.36), (x + .03, .91, 0), (x, .75, .36), (x, .27, w / 2)], .012, 4) for x in (-1.25, -.72, -.14, .50)]), "lt_rope")
        g.add(box(2.1, .05, .66, .025), "snow_soft", (-.42, .90, 0))


def carrier(S, at=(0, 0, 0), yaw=0, name=None, mat="lt_orange"):
    """a small tracked snow carrier, 3.6 m long, 2.2 m wide and 1.8 m high (its aerial ends at 3.2 m), its front towards +x: an open tub with a canvas top over the back,
    a windscreen, bogie wheels inside rubber tracks, an aerial, two fuel cans at the back, snow on the top and the bonnet.
    mat = the tub's paint (any material). name = make it a moving part with that name (pos in world metres, rot [0, yaw, 0]); its wheels do not turn.
    It is a simple machine with no cab to sit in: keep it at a distance, or park it."""
    _need(S)
    S.mat("lt_tread", "#2a282e", rough=.85)
    g = Grp(S, at, yaw, node=name)
    g.add(extrude([(-1.55, .46), (-1.62, 1.04), (-.2, 1.10), (.52, 1.12), (1.5, .96), (1.64, .62), (1.32, .42)], 1.26), mat)
    g.add(loft([sring(x, .61, 1.04, 1.76, p=3.2, n=18) for x in (-1.56, .30)]).outward((-.6, 1.4, 0)), "lt_canvas")
    g.add(box(.03, .44, 1.20, .006), "lt_glass", (.44, 1.12, 0), (0, 0, -10), shadow=False)
    g.add(_join([tube([(.44, 1.12, z), (.36, 1.57, z)], .018, 5) for z in (-.61, 0, .61)] + [tube([(.36, 1.57, -.61), (.36, 1.57, .61)], .018, 5)]), "lt_iron")
    oval = [(x, .02) for x in np.linspace(-1.45, 1.45, 8)] + [(1.45 + .26 * math.sin(a), .28 - .26 * math.cos(a)) for a in np.linspace(.3, np.pi - .3, 7)] + [(x, .54) for x in np.linspace(1.45, -1.45, 8)] + \
           [(-1.45 - .26 * math.sin(a), .28 + .26 * math.cos(a)) for a in np.linspace(.3, np.pi - .3, 7)]
    for s in (-1, 1):
        g.add(extrude(oval, .44), "lt_rub", (0, 0, s * .86))
        g.add(many(_zc(.13, .46, 10), [((x, .17, s * .86), (0, 0, 0), 1.0) for x in np.linspace(-1.2, 1.2, 8)]), "lt_iron")
        g.add(many(_zc(.24, .47, 12), [((x, .28, s * .86), (0, 0, 0), 1.0) for x in (-1.46, 1.46)]), mat)
        g.add(box(3.0, .03, .50, .01), mat, (0, .58, s * .86))
        g.add(sphere(.09, 10, 6).move(scale=(.4, 1, 1)), "lt_lamp", (1.60, .86, s * .40), shadow=False)
    # cleats all round the rubber tracks, hub caps, lamp housings, a bumper, a grille on the nose, doors with handles, wipers, a tow hook
    op = np.array(oval + oval[:1])
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(op, axis=0), axis=1))]
    cl = []
    for q in np.arange(.05, cum[-1], .165):
        x, y = np.interp(q, cum, op[:, 0]), np.interp(q, cum, op[:, 1])
        x2, y2 = np.interp((q + .03) % cum[-1], cum, op[:, 0]), np.interp((q + .03) % cum[-1], cum, op[:, 1])
        a = math.atan2(y2 - y, x2 - x)
        cl.append(((x - .012 * math.sin(a), y + .012 * math.cos(a)), math.degrees(a) + 180))
    for s in (-1, 1):
        g.add(many(box(.055, .034, .47, .006, False), [((x, y, s * .86), (0, 0, a), 1.0) for (x, y), a in cl]), "lt_tread")
        g.add(many(_zc(.10, .49, 10), [((x, .28, s * .86), (0, 0, 0), 1.0) for x in (-1.46, 1.46)]), "lt_iron")
        g.add(many(_zc(.045, .48, 8), [((x, .17, s * .86), (0, 0, 0), 1.0) for x in np.linspace(-1.2, 1.2, 8)]), "lt_steel")
        g.add(lathe([(.001, -.13), (.05, -.12), (.088, -.05), (.096, .0)], 12).move(rot=(0, 0, -90)), mat, (1.585, .86, s * .40))
        g.add(lathe([(.096, 0), (.104, .012), (.09, .022)], 12).move(rot=(0, 0, -90)), "lt_steel_lt", (1.585, .86, s * .40))
        g.add(box(.10, .05, .05, .01), "lt_iron", (1.66, .47, s * .46))
        g.line([[(.14, .64, s * .634), (.14, 1.07, s * .634), (-.62, 1.06, s * .634), (-.62, .64, s * .634), (.14, .64, s * .634)]], .012)
        g.add(box(.11, .024, .028, .006), "lt_steel_lt", (.02, .93, s * .645))
        g.add(tube([(.455, 1.50, s * .30), (.47, 1.20, s * .12)], .006, 4), "lt_rub")
        g.add(tube([(.44, 1.30, s * .62), (.50, 1.36, s * .78)], .008, 4), "lt_iron")
        g.add(box(.012, .13, .09, .004), "lt_steel_lt", (.505, 1.31, s * .80))
    g.add(box(.07, .09, 2.06, .02), "lt_iron", (1.72, .43, 0))
    g.add(many(box(.02, .022, .50, .005, False), [((1.648 - .412 * (y - .62), y, 0), (0, 0, 22.4), 1.0) for y in np.linspace(.67, .90, 6)]), "lt_iron")
    g.add(box(.012, .31, .54, .003), "lt_soot", (1.640, .635, 0), (0, 0, 22.4))
    g.add(box(.16, .06, .10, .015), "lt_iron", (-1.70, .50, 0))
    g.add(tube([(-1.78, .53, 0), (-1.84, .53, 0), (-1.86, .47, 0), (-1.80, .44, 0)], .014, 5), "lt_iron")
    g.add(tube([(-.2, .60, .66), (-1.3, .60, .66), (-1.5, .70, .66), (-1.56, 1.30, .66)], .028, 6), "lt_soot")
    g.add(tube([(-1.4, 1.1, .5), (-1.5, 3.2, .52)], .008, 4), "lt_iron")
    jerrycan(g, (-1.72, .62, .30), 90)
    jerrycan(g, (-1.72, .62, -.30), 90, "lt_red")
    g.add(box(1.7, .08, 1.1, .04), "snow_soft", (-.64, 1.74, 0))
    g.add(box(.9, .05, .9, .02), "snow_soft", (1.0, 1.06, 0), (0, 0, -9))


# ---------------------------------------------------------------- the pit
RIM = 7.0                                                         # the snow surface above the pit floor, metres
PIT_HW, PIT_Z0, PIT_Z1, PIT_RAMP, PIT_BAT = 5.0, -7.0, 7.0, 28.0, .09      # half width, the end wall, where the ramp starts, the ramp's length, how far the walls lean back per metre of height
DIG_CAR, DIG_CAR_YAW = (0.4, 0.0, -10.4), -90.0                   # the buried car: its nose points down the pit (+z)
DIG_DOZER, DIG_DOZER_YAW = (-2.45, 0.0, 2.3), 97.0
POLE_X = DIG_CAR[0] + .55
SPOIL = [(-12.5, 40, 2.2, 4.6), (11.5, 43, 2.6, 5.0), (-9.5, 51, 1.5, 4.0), (14.5, 33, 1.4, 3.6), (-15, 29, 1.1, 3.4), (10, 53, 1.2, 3.5)]      # x, z, height, radius of the heaps the bulldozer left at the head of the ramp
SLAB0 = (DIG_CAR[0], 3.6, DIG_CAR[2] + 6.2)                       # where the part 'slab' hangs on the car's nose
SLAB_DOWN = dict(pos=[DIG_CAR[0] + .10, .45, DIG_CAR[2] + 7.9], rot=[-30, 4, 3])      # slid off and lying on the snow in front of the nose


def _floor_y(z, depth=RIM, z1=PIT_Z1, ramp=PIT_RAMP):
    """the pit floor: level, then the ramp of pushed snow up to the surface"""
    return depth * _ss((np.asarray(z, float) - z1) / ramp)


def _floor(X, Z, depth=RIM, hw=PIT_HW, z1=PIT_Z1, ramp=PIT_RAMP):
    """the floor and the ramp as they are built: level where people and machines stand, a low bank of broken snow along the walls"""
    return _floor_y(Z, depth, z1, ramp) + _ss((np.abs(X) - (hw - 1.1)) / 1.0) * (.10 + .24 * _vn(X / .7, Z / .7, 31)) + .024 * (_vn(X / .33, Z / .33, 32) - .5) + .012 * _ss((Z - (z1 + ramp - 1.0)) / 1.0)


def _pit_path(hw=PIT_HW, z0=PIT_Z0, z1=PIT_Z1, ramp=PIT_RAMP):
    """the foot of the pit walls seen from above: down the left side, round the end, back up the right side. Returns length along it, points (x, z), the normal into the pit"""
    zt, rc = z1 + ramp + .6, 1.3
    pts = [(-hw, zt), (-hw, z0 + rc)]
    pts += [(-hw + rc + rc * math.cos(a), z0 + rc + rc * math.sin(a)) for a in np.radians(np.linspace(180, 270, 9))[1:]]
    pts += [(hw - rc + rc * math.cos(a), z0 + rc + rc * math.sin(a)) for a in np.radians(np.linspace(270, 360, 9))]
    pts.append((hw, zt))
    p = np.array(pts)
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s, out = 0.0, []
    while s < cum[-1]:
        out.append(s)
        s += .14 if np.interp(s, cum, p[:, 1]) < z1 + 3 else .30
    s = np.array(out + [cum[-1]])
    xy = np.stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])], 1)
    e = .05
    t = np.stack([np.interp(s + e, cum, p[:, 0]) - np.interp(s - e, cum, p[:, 0]), np.interp(s + e, cum, p[:, 1]) - np.interp(s - e, cum, p[:, 1])], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return s, xy, np.stack([-t[:, 1], t[:, 0]], 1)


def _niches(L, smax, seed=5):
    """where blocks have broken out of the wall (or are about to): each follows one or two years of snow"""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(56):
        k, nl = int(r.integers(1, len(L) - 4)), int(r.integers(1, 3))
        s0 = r.uniform(2, smax - 4)
        out.append((s0, s0 + r.uniform(.5, 2.4), L[k][0], L[k + nl - 1][1], r.uniform(.10, .34) * (1 if r.random() < .72 else -.55)))
    return out


def _wall_disp(s, y, x, nz, L, niches, bay=None, groove=None, lift=0.0):
    """how far each point of the wall stands into the pit: a step per year of snow with its hard crust as a thin shelf, humps, broken-out blocks,
    the bay dug round something in the end wall (bay = its x) and the groove a pole lies in (groove = its x). lift = how far the painted layers are moved up"""
    yl = y + lift - _wob(s)
    d = np.zeros(np.broadcast(s, y).shape)
    for a, b, _k, st in L:
        d = d + st * _ss((yl - a) / .035) * (1 - _ss((yl - b) / .035)) + .075 * np.exp(-((yl - b) / .024) ** 2)
    d = d + .34 * (_vn(s / 3.3, y / 2.4, 11) - .5) + .14 * (_vn(s / 1.05, y / .8, 12) - .5) + .05 * (_vn(s / .31, y / .22, 13) - .5)
    for s0, s1, ya, yb, dep in niches:
        d = d - dep * _ss((s - s0) / .05) * (1 - _ss((s - s1) / .05)) * _ss((yl - ya) / .04) * (1 - _ss((yl - yb) / .04))
    if bay is not None:
        d = d - (1 - _ss((np.abs(x - bay) - 2.75) / .9)) * (1.05 - .70 * _ss((y - 4.2) / 2.0)) * nz ** 2
    if groove is not None:
        d = d - .15 * np.exp(-((x - groove) / .15) ** 2) * _ss((y - 4.6) / .5) * nz ** 2
    return d


def _heaps(heaps, hw, z1, ramp):
    """the heaps of pushed-out snow: the usual six stay at the head of the ramp whatever the size of the pit"""
    if heaps is None:
        return [(cx + math.copysign(hw - PIT_HW, cx), cz + z1 + ramp - (PIT_Z1 + PIT_RAMP), h, rr) for cx, cz, h, rr in SPOIL]
    return list(heaps)


def _dig_top(x, z, depth=RIM, hw=PIT_HW, z0=PIT_Z0, z1=PIT_Z1, ramp=PIT_RAMP, heaps=None):
    """the snow surface round the pit: wind-carved snow, the heaps of spoil at the ramp head, level where the bulldozer drove and close to the cut"""
    ze = z1 + ramp
    d = np.hypot(np.maximum(np.abs(x) - (hw + .7), 0), np.maximum(np.maximum(z0 - .7 - z, z - (ze + .6)), 0))
    y = sastrugi(x, z, 24, .30, 3) * _ss((d - 3.2) / 6)
    for cx, cz, h, rr in _heaps(heaps, hw, z1, ramp):
        q = np.hypot(x - cx, z - cz) / rr
        y = y + h * np.exp(-q ** 2 * 1.6) * (.72 + .56 * _vn(x / 1.2, z / 1.2, 21)) * _ss((d - 2.9) / 2.0)
    road = (1 - _ss((np.abs(x) - (hw - .4)) / 2.2)) * _ss((z - (ze - 2.5)) / 3)
    return depth + y * (1 - road)


def pit_height(x, z, depth=RIM, half=PIT_HW, z0=PIT_Z0, z1=PIT_Z1, ramp=PIT_RAMP, heaps=None):
    """the ground of pit() at any point, for standing people and things on it: the floor and the ramp inside, the snow surface outside.
    Takes numbers or numpy arrays; give it the same sizes as pit(). For S.land wrap it in a function of your own places.py:
    def land(x, z): return snowpit.pit_height(x, z, depth=4)"""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    inside = (np.abs(x) < half + .3) & (z > z0 - .3) & (z < z1 + ramp + .6)
    y = np.where(inside, _floor(x, z, depth, half, z1, ramp), _dig_top(x, z, depth, half, z0, z1, ramp, heaps))
    return y if y.ndim else float(y)


def pit(S, depth=RIM, half=PIT_HW, z0=PIT_Z0, z1=PIT_Z1, ramp=PIT_RAMP, heaps=None, bay=None, groove=None):
    """the whole ground of a dig site: a pit cut into deep snow with a bulldozer, and the snow plain round it out to 440 m.
    The pit lies along z: its end wall stands at z0, its level floor (y = 0, 2 x half wide) runs to z1, from there a ramp of pushed snow climbs
    over `ramp` metres to the surface (y = depth). depth = 2.5 to 7 m (deeper than that, the painted layers start again at the foot).
    Walls: cut snow in yearly layers, white and blue in turn, with crusts standing out as thin shelves and broken-out blocks (material lt_strata);
    they lean back 9 cm per metre. Floor: snow a crawler has run over (lt_churn). Rim: thrown-up snow along the long sides.
    heaps = [(x, z, height, radius), ...] heaps of spoil on the surface (None = six of them round the head of the ramp, [] = none).
    bay = x of a hollow 5.5 m wide dug into the end wall (for something that sticks out of it), groove = x of an upright groove in the end wall.
    Returns dict(wall = the wall's points [row from foot to top][along the foot], foot = (x, z) along the foot, end = 1 where that is the end wall)."""
    _need(S)
    L = _layers(8.0, 58)
    s, xy, nr = _pit_path(half, z0, z1, ramp)
    y0 = _floor_y(xy[:, 1], depth, z1, ramp)
    nt = 100
    t = np.linspace(0, 1, nt)[:, None]
    Y = y0[None, :] + t * (depth - y0[None, :])
    nz = np.clip(nr[:, 1], 0, 1)
    D = _wall_disp(s[None, :], Y, xy[None, :, 0], nz[None, :], L, _niches(L, s[-1]), bay, groove, RIM - depth)
    off = D + .55 * np.clip(1 - (Y - y0[None, :]) / .6, 0, 1) ** 2 - PIT_BAT * Y
    V = np.stack([xy[None, :, 0] + nr[None, :, 0] * off, Y, xy[None, :, 1] + nr[None, :, 1] * off], 2)
    m = sheet(V)
    m.uv = np.stack([np.broadcast_to(s[None, :] / 2, Y.shape), Y + (RIM - depth)], 2).reshape(-1, 2)
    S.add(m, "lt_strata")
    # the rim: snow thrown up along the two long sides, a clean edge over the end wall
    amp = ((1 - nz) * (.55 + 1.25 * _vn(s / 2.3, s * 0 + .5, 41)) + nz * .12) * (.25 + .75 * _ss((z1 + ramp - 1.0 - xy[:, 1]) / 5))
    rows = []
    for k, (o, h) in enumerate(((0, 0), (.12, .05), (.35, .13), (.8, .20), (1.4, .12), (2.1, .02), (2.9, -.18))):
        lum = .30 * (_vn(s / .55, s * 0 + k * 3.1, 42) - .5) * amp * (1 if 1 < k < 5 else 0)
        rows.append(np.stack([V[-1, :, 0] - nr[:, 0] * o, depth + h * amp + lum, V[-1, :, 2] - nr[:, 1] * o], 1))
    c = sheet(np.array(rows))
    c.uv = c.v[:, [0, 2]].copy()
    S.add(c, "snow")
    # the floor and the ramp: level where people and the bulldozer stand, a low bank of broken snow along the walls
    xs, zs = np.arange(-(half + .8), half + .801, .125), np.arange(z0 - 2.0, z1 + ramp + .41, .125)
    X, Z = np.meshgrid(xs, zs)
    f = sheet(np.stack([X, _floor(X, Z, depth, half, z1, ramp), Z], 2), flip=True)
    f.uv = f.v[:, [0, 2]].copy()
    S.add(f, "lt_churn")
    # the plain: fine near the pit, coarse far away
    top = lambda X, Z: _dig_top(X, Z, depth, half, z0, z1, ramp, heaps)
    xs, zs = np.arange(-(half + 37.0), half + 37.01, .3), np.arange(z0 - 41.0, z1 + ramp + 27.01, .3)
    X, Z = np.meshgrid(xs, zs)
    Yt = top(X, Z)
    Yt[0, :] -= .9
    Yt[-1, :] -= .9
    Yt[:, 0] -= .9
    Yt[:, -1] -= .9
    g = sheet(np.stack([X, Yt, Z], 2), flip=True)
    g.uv = g.v[:, [0, 2]].copy()
    cc = g.v[g.i].mean(1)
    keep = ~((np.abs(cc[:, 0]) < half + 2.3) & (cc[:, 2] > z0 - 2.3) & (cc[:, 2] < z1 + ramp))
    S.add(Mesh(g.v, g.i[keep], g.n, g.uv), "snow")
    xs = np.arange(-438, 438.1, 6.0)
    X, Z = np.meshgrid(xs, xs)
    g = sheet(np.stack([X, top(X, Z), Z], 2), flip=True)
    g.uv = g.v[:, [0, 2]].copy()
    cc = g.v[g.i].mean(1)
    keep = ~((np.abs(cc[:, 0]) < half + 33.0) & (cc[:, 2] > z0 - 37.0) & (cc[:, 2] < z1 + ramp + 23.0))
    S.add(Mesh(g.v, g.i[keep], g.n, g.uv), "snow", shadow=False)
    return dict(wall=V, foot=xy, end=nz)


def _rough(poly, w, seed=1, amp=.05, step=.09, v0=0.0):
    """a slab of old hard snow as it breaks: the outline poly (x, y) drawn out w along z, its faces pitted, its edges chipped; mapped so that the
    yearly layers of the pit wall run through it"""
    q = np.asarray(poly, float)
    if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]
    pts, cor = [], []
    for a, b in zip(q, np.roll(q, -1, 0)):
        n = max(1, int(round(np.linalg.norm(b - a) / step)))
        for i in range(n):
            pts.append(a + (b - a) * i / n)
            cor.append(min(i, n - i) * step)                      # how far from the next corner
    pts, cor = np.array(pts + pts[:1]), np.array(cor + cor[:1])
    d = np.roll(pts[:-1], -1, 0) - np.roll(pts[:-1], 1, 0)
    nr = np.stack([d[:, 1], -d[:, 0]], 1)
    nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-9
    nr = np.vstack([nr, nr[:1]])
    c = pts[:-1].mean(0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    m = max(3, int(w / step) + 1)
    zz = np.linspace(-w / 2, w / 2, m)
    N = lambda a, b, k: _vn(a, b, seed * 7 + k)
    ms = []
    S_, Z_ = np.meshgrid(s, zz)
    S_[:, -1] = 0                                                 # the seam closes
    edge = np.minimum(np.minimum(Z_ + w / 2, w / 2 - Z_), cor[None, :])
    disp = amp * (np.floor(N(S_ / .42, Z_ / .30, 1) * 4) / 4 * 1.5 + .7 * N(S_ / .13, Z_ / .13, 2) - 1.1)
    chip = np.clip(N(S_ / .22, Z_ / .22, 3) - .45, 0, 1) * np.clip(1 - edge / .13, 0, 1) * .16
    off = disp - chip
    body = np.stack([pts[None, :, 0] + nr[None, :, 0] * off, pts[None, :, 1] + nr[None, :, 1] * off, Z_], 2)
    b = sheet(body)
    b.uv = np.stack([(body[..., 2] + body[..., 0]) / 2, body[..., 1] + v0], 2).reshape(-1, 2)
    ms.append(b.outward((c[0], c[1], 0)))
    for sg, row in ((-1, 0), (1, -1)):                            # the two broken ends
        ring = body[row]
        kk = np.linspace(1, 0, 9)
        E = np.array([[c[0] + (p[0] - c[0]) * k_, c[1] + (p[1] - c[1]) * k_, p[2]] for k_ in kk for p in ring]).reshape(9, len(ring), 3)
        E[1:, :, 2] += sg * amp * (np.floor(N(E[1:, :, 0] / .35, E[1:, :, 1] / .28, 5) * 4) / 4 * 1.6 + .6 * N(E[1:, :, 0] / .12, E[1:, :, 1] / .12, 6) - 1.0)
        E[-1] = E[-1].mean(0)
        e = sheet(E)
        e.uv = np.stack([E[..., 0] / 2 + .3, E[..., 1] + v0], 2).reshape(-1, 2)
        ms.append(e.outward((c[0], c[1], 0)))
    return _join(ms)


def slab(S, poly, w, at=(0, 0, 0), rot=(0, 0, 0), seed=1, node=None, mat="lt_strata"):
    """a slab of old hard snow as it breaks off: the outline poly [(x, y), ...] in metres drawn out w metres along z, its faces pitted and its edges chipped,
    the yearly layers of the pit wall running through it. node = the moving part it belongs to, so that keys can let it slide, tip and fall"""
    _need(S)
    S.add(_rough(poly, w, seed).move(at, rot), mat, node=node)


BENCH = dict(top=1.15, x0=-4.7, x1=-1.95, z0=-7.6, z1=-3.75)       # the step of snow left standing beside the car's front, on its left side
NF = 9
NAME_X = np.linspace(4.60, 5.98, NF + 1)                          # nine ragged strips of frost over the lettering on the car's side, in the car's own metres along it


def _bench_top(X, Z):
    """the trodden top of the bench"""
    return BENCH["top"] + .012 + .035 * (_vn(X / .30, Z / .30, 71) - .5) + .05 * (_vn(X / .8, Z / .8, 72) - .5)


def _nose_snow(X, Z, cx=DIG_CAR[0]):
    """what is left of the snow under the car's nose and against its tyres"""
    hz = 1 - _ss((Z + 7.2) / 4.4)
    gx = .30 + .70 * np.exp(-((X - cx) / 1.30) ** 4)
    return 2.10 * hz * gx * (1 - _ss((np.abs(X - cx) - 3.2) / 1.0)) * (.82 + .36 * _vn(X / .9, Z / .9, 51)) + .10 * (_vn(X / .28, Z / .28, 52) - .5) - .05


def ground(x, z):
    """where people stand in the place snowpit (its S.land): the pit floor and the ramp, the snow plain round the pit,
    the bench of cut snow beside the car (1.16 m) and the snow left under its nose. Takes numbers or numpy arrays."""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    y = np.asarray(pit_height(x, z), float)
    nose = (np.abs(x - DIG_CAR[0]) < 4.3) & (z < -1.5) & (z > PIT_Z0 - .3)
    y = np.where(nose, np.maximum(y, _nose_snow(x, z)), y)
    B = BENCH
    y = np.where((x > B["x0"]) & (x < B["x1"] + .2) & (z > B["z0"]) & (z < B["z1"] - .08), _bench_top(x, z), y)
    return y if y.ndim else float(y)


def ground_open(x, z):
    """the same for the pit without the buried car (setting "car": false): floor, ramp and plain"""
    return pit_height(x, z)


def _letter_side(S):
    """beside the car's left front: a bench of cut snow to stand on, the crust that hangs over the lettering on the car's side (parts crust0..3), what is left of
    it when it has broken (part 'crustmess', hidden), and frost on the letters in strips: frost_u0..8 (upper line), frost_l0..8 (lower line)"""
    r = np.random.default_rng(7)
    B = BENCH
    # the bench: upright faces with the marks of the shovels, a trodden top
    w = B["x1"] - B["x0"]
    ln = B["z1"] - B["z0"]
    pl = [(B["x0"], -.1), (B["x1"], -.1), (B["x1"] + .02, B["top"]), (B["x0"], B["top"])]
    S.add(_rough(pl, ln, 21, .045, .08, 1.0).move((0, 0, (B["z0"] + B["z1"]) / 2)), "lt_strata")
    xs, zs = np.arange(B["x0"], B["x1"] + .30, .08), np.arange(B["z0"], B["z1"] - .02, .08)
    X, Z = np.meshgrid(xs, zs)
    e = np.minimum(np.minimum(X - xs[0], 9), zs[-1] - Z)
    Y = _bench_top(X, Z) - .10 * np.clip(1 - e / .12, 0, 1) ** 2
    t = sheet(np.stack([X, Y, Z], 2), flip=True)
    t.uv = t.v[:, [0, 2]].copy()
    S.add(t, "lt_churn")
    blocks(S, [(x, B["top"] - .9 + r.uniform(-.2, .0), B["z1"] + r.uniform(.05, .6)) for x in r.uniform(B["x0"] + .2, B["x1"], 9)], 31, (.12, .34), "lt_block")
    # the crust: a shell that follows the hull, broken by old cracks into two lower pieces (crust0, crust1) and two upper ones (crust2, crust3)
    toW = lambda V: np.stack(_to_world(DIG_CAR, DIG_CAR_YAW, (V[..., 0], V[..., 1], V[..., 2])), -1)
    k = 0
    for v0, v1 in ((1.30, 2.27), (2.25, 3.36)):
        for u0, u1 in ((4.25, 5.20), (5.17, 6.12)):
            us, vs = np.linspace(u0, u1, 52), np.linspace(v0, v1, 56)
            aa = (us - u0) / (u1 - u0)
            edge = lambda ub, v: .24 * (_vn(np.array([v / .17]), np.array([round(ub * 1.5) * 3.3]), 76)[0] - .5) + .07 * (_vn(np.array([v / .05]), np.array([round(ub * 1.5) * 5.1]), 77)[0] - .5)
            at = np.array(_to_world(DIG_CAR, DIG_CAR_YAW, tuple(C.side((u0 + u1) / 2, (v0 + v1) / 2, 1, .10)[0][0])))
            inn = np.array(_to_world(DIG_CAR, DIG_CAR_YAW, tuple(C.side((u0 + u1) / 2, (v0 + v1) / 2, 1, -.6)[0][0]))) - at
            S.node("crust%d" % k, tuple(at), (0, 0, 0))
            for lay in (0, 1):
                R_ = []
                for v in vs:
                    p, n = C.side(us + (1 - aa) ** 3 * edge(u0, v) + aa ** 3 * edge(u1, v), v, 1, 0.0)       # torn edges, no ruler line
                    rag = np.minimum(np.minimum(us - u0, u1 - us), np.minimum(v - v0, v1 - v)) - .10 * _vn(us / .16 + 3 * k, us * 0 + v / .16, 73)
                    th = np.clip(rag / .07, 0, 1) ** .45 * (.19 + .15 * np.floor(_vn(us / .42, us * 0 + v / .36, 74) * 4) / 4 + .05 * _vn(us / .11, us * 0 + v / .11, 75))
                    R_.append(p + n * ((.05 + th)[:, None] if lay else .045))
                V = toW(np.array(R_)) - at
                m = sheet(V)
                m.uv = np.stack([V[..., 2] * .95 + .2 * k, V[..., 1] * 1.8 + 2.3 + .5 * k], 2).reshape(-1, 2)      # finer than on the far wall: this one stands close to the lens
                S.add(m.outward(tuple(inn)), "lt_strata", node="crust%d" % k)
            k += 1
    # what it breaks into, lying between the bench and the hull
    S.node("crustmess", (0, -80, 0), (0, 0, 0))
    for k in range(9):
        z = -6.4 + k * .34 + r.uniform(-.1, .1)
        x = -2.02 + r.uniform(-.10, .28) - .10 * (z > -5.0)
        a, b = r.uniform(.22, .46), r.uniform(.14, .26)
        q = _rough([(-a / 2, 0), (a / 2, -.02), (a / 2 - .04, b), (-a / 2 + .06, b + .03)], r.uniform(.22, .42), 40 + k, .022, .05, r.uniform(0, 5))
        S.add(q.move(rot=(r.uniform(-25, 25), r.uniform(0, 360), r.uniform(-20, 20))).move((x, B["top"] + .02, z)), "lt_strata", node="crustmess")
    blocks(S, [(-2.05 + r.uniform(-.25, .3), B["top"] + .02, z) for z in r.uniform(-6.5, -3.9, 26)], 33, (.05, .16), "snow_drift", node="crustmess")
    # frost on the letters
    for j, (y0, y1) in enumerate(((2.655, 2.93), (2.33, 2.665))):
        for k in range(NF):
            a, b = NAME_X[k] - .09, NAME_X[k + 1] + .09
            uu, vv = np.linspace(a, b, 30), np.linspace(y0, y1, 34)
            R_ = []
            for v in vv:
                p, n = C.side(uu, v, 1, 0.0)
                R_.append(p + n * (.016 + .020 * _vn(uu / .05, uu * 0 + v / .05, 77))[:, None])
            V = toW(np.array(R_))
            at = V.reshape(-1, 3).mean(0)
            nm = "frost_%s%d" % ("ul"[j], k)
            S.node(nm, tuple(at), (0, 0, 0))
            m = sheet(V - at)
            m.uv = m.v[:, [2, 1]].copy()
            U_, V_ = np.meshgrid(uu, vv)                          # old rime: thick in patches, worn through in between, thin towards its upper and lower rim
            q_ = .62 * _vn(U_ / .11, V_ / .075, 91) + .38 * _vn(U_ / .035, V_ / .03, 92) + .30 * np.clip(1 - np.minimum(V_ - vv[0], vv[-1] - V_) / .05, 0, 1) * (1 if j == 0 else .8)
            q_ = q_.reshape(-1)[m.i].mean(1)
            e_ = (U_ + .15 * (_vn(U_ * 0 + V_ / .045, V_ / .11, 95) - .5) + .05 * (_vn(U_ / .03, V_ / .02, 96) - .5)).reshape(-1)[m.i].mean(1)      # each strip ends in a torn line that fits the next one
            m = Mesh(m.v, m.i[(q_ < .60) & (e_ >= NAME_X[k]) & (e_ < NAME_X[k + 1])], m.n, m.uv)
            S.add(m.outward(tuple(np.array([1.0, 0, 0]))), "sc_snow", node=nm, shadow=False)


def _slab_mesh(seed=3):
    """the crust of old snow that still hangs over the cabin front and the nose, in the car's own metres: three broken pieces side by side"""
    r = np.random.default_rng(seed)
    base = np.array([(4.70, 5.02), (5.85, 5.14), (6.48, 4.52), (6.74, 3.98), (7.14, 3.82), (7.22, 2.62), (6.76, 2.52), (6.72, 3.50), (6.02, 3.55), (5.50, 4.58), (4.76, 4.62)])
    ms, z = [], -1.62
    for w in (1.05, 1.30, .85):
        p = base + r.normal(0, .035, base.shape)
        p[:, 1] += r.uniform(-.06, .06)
        ms.append(_rough(p, w - .03, 11 + len(ms), .055, .08, 1.2).move((0, 0, z + w / 2), (r.uniform(-1.5, 1.5), 0, 0)))
        z += w
    lum = many(lump(1, .55, 10, 6), [((r.uniform(4.9, 5.8), 5.1, r.uniform(-1.4, 1.4)), (0, r.uniform(0, 360), 0), (r.uniform(.25, .5), r.uniform(.10, .18), r.uniform(.2, .4))) for _ in range(7)] +
               [((r.uniform(6.8, 7.1), 3.85, r.uniform(-1.4, 1.4)), (0, r.uniform(0, 360), 0), (r.uniform(.2, .34), r.uniform(.08, .14), r.uniform(.2, .34))) for _ in range(5)])
    return _join(ms), lum


def snowpit(S):
    """A dig site on a polar snow plain: a pit 10 m wide and 7 m deep cut into the snow by a bulldozer, with a ramp of pushed snow leading down into it.
    A giant snow car that was snowed under years ago sticks out of the end wall, a marker pole on the rim shows where it lies.
    The pit floor is y = 0, the snow surface y = 7; the pit lies along z (end wall and car at z = -7, the ramp climbs towards +z and is out at z = 35).
    Settings (the plan's "setup": {"snowpit": {...}}), all optional:
      car           false = no buried car: a plain dig site (see the module's notes for the parts that go with it).
                    A table instead = arguments for snowcar.snowcar(), such as its paint or lettering; those it does not know are left out
      dozer         false = no bulldozer and no heap before its blade
      dozer_color   its paint, "#e3a11f" yellow-orange as built;  dozer_number ("No 4") and dozer_fuel ("DIESEL") = its lettering, "" for none
      stores        false = no tools and stores (shovels, drums, fuel can, ladder, rope, the loaded sledge and the crates on the rim)
      flags         false = no trail flags round the pit;  marker  false = no marker pole with its flag
      flag          colour of the marker flag (faded "#c98a5c" as built);  trail_flag  colour of the trail flags ("#d8552c")
      carrier       false = no tracked carrier with its sledge far off on the rim
      far           false = no hills and mountains on the horizon;  clouds  false = a bare sky
    Returns the car's key points in its own metres (an empty dict without the car)."""
    o = S.opt if isinstance(getattr(S, "opt", None), dict) else {}
    car, marker, stores = o.get("car", True), o.get("marker", True), o.get("stores", True)
    car_args, car = (car, True) if isinstance(car, dict) else ({}, bool(car))
    S.land = "snowpit.ground" if car else "snowpit.ground_open"
    O._base(S, ("polarclear",), [-70, 70, .3, 45, -60, 75])
    if o.get("clouds", True):
        K.clouds(S, 3, ((380, 14, 7, 62), (420, 26, 5, 80)))
    _need(S)
    for k, m in (("flag", "lt_flag_f"), ("trail_flag", "lt_flag")):
        if o.get(k):
            S.mats[m]["color"] = o[k]
    r = np.random.default_rng(58)
    G = pit(S, bay=DIG_CAR[0] if car else None, groove=POLE_X if car and marker else None)
    V, xy, nz = G["wall"], G["foot"], G["end"]
    cx, cz = DIG_CAR[0], DIG_CAR[2]
    kp = {}
    xs, zs = np.arange(cx - 4.3, cx + 4.31, .14), np.arange(-9.0, -1.5, .14)
    X, Z = np.meshgrid(xs, zs)
    Yp = _nose_snow(X, Z, cx)
    if car:
        kp = _car(S, "sc", DIG_CAR, DIG_CAR_YAW, **car_args)
        if "sc_snow" in S.nodes:                                  # the car's own frost and snow belongs to this place
            S.nodes["sc_snow"]["at"] = [0, 0, 0]
        # what is left of the snow under the nose and against the tyres
        m = sheet(np.stack([X, Yp, Z], 2), flip=True)
        m.uv = m.v[:, [0, 2]].copy()
        S.add(m, "snow")
    # broken slabs and blocks: along the foot of both walls, on the heap under the nose, fallen from the end wall
    pts = [(sx * r.uniform(3.9, 4.75), float(_floor_y(z)) + .08, z) for sx in (-1, 1) for z in r.uniform(-6.2, 30, 70)]
    nose = [(cx + r.uniform(-3.6, 3.6), 0, r.uniform(-6.6, -2.4)) for _ in range(46)]
    if car:
        pts += nose
        pts = [(x, max(y, float(np.interp(z, zs, Yp[:, int(np.clip((x - xs[0]) / .14, 0, len(xs) - 1))])) + .03), z) for x, y, z in pts]
    blocks(S, pts[::3], 1, (.22, .75))
    blocks(S, pts[1::3], 2, (.16, .5), "lt_block_b")
    blocks(S, pts[2::3], 3, (.12, .40), "snow_drift")
    K.drift_lumps(S, [(sx * r.uniform(3.6, 4.8), float(_floor_y(z)) + .02, z) for sx in (-1, 1) for z in r.uniform(-6.5, 33, 60)], 4, (.08, .26), mat="snow_drift")
    big = [box(1.5, .34, 1.0, .015, False).move((-4.25, .42, -4.6), (14, 30, -38)), box(1.2, .30, .9, .015, False).move((4.35, .36, -1.2), (-10, 70, 34)), box(1.9, .40, 1.1, .015, False).move((4.2, .50, -5.3), (8, 100, 44)),
           box(1.0, .26, .8, .015, False).move((-4.3, .30, 9.0), (6, 12, -30)), box(1.3, .30, 1.0, .015, False).move((4.3, 1.3, 12.5), (0, 95, 32))]
    S.add(_join(big), "lt_block")
    # clear blue ice where a melt layer was cut: thin plates standing out of the wall
    lens = []
    for _ in range(26):
        j = int(r.integers(20, V.shape[1] - 20))
        i = int(r.integers(8, 80))
        if xy[j, 1] > 12 or (car and nz[j] > .5 and abs(xy[j, 0] - cx) < 3.6):
            continue
        p, q = V[i, j], V[i, min(j + int(r.integers(5, 16)), V.shape[1] - 1)]
        yaw = math.degrees(math.atan2(-(q[2] - p[2]), q[0] - p[0]))
        lens.append(box(float(np.linalg.norm(q - p)), .035, .26, .006, False).move(((p + q) / 2), (r.uniform(-4, 4), yaw, 0)))
    if lens:
        S.add(_join(lens), "lt_lens", shadow=False)
    if car:
        # the crust still hanging on the cabin front: part 'slab'
        S.node("slab", SLAB0, (0, 0, 0))
        sm, sl = _slab_mesh()
        _letter_side(S)
        for q, mat in ((sm, "lt_strata"), (sl, "snow_soft")):
            S.add(q.move(rot=(0, DIG_CAR_YAW, 0)).move((0, -SLAB0[1], -6.2)), mat, node="slab")
    # the marker: a tall bamboo pole from the car's roof up through the snow, a faded flag on it (part 'flag'). Without the car it stands in the rim
    j = int(np.argmin(np.abs(xy[:, 0] - POLE_X) + (nz < .9) * 99))
    za, zb = float(V[int(.70 * 99), j, 2]), float(V[99, j, 2])
    zy = lambda y: za + (zb - za) * (y - 4.9) / 2.1 + .035
    g0 = Grp(S)
    if marker:
        pole = [(POLE_X, 3.62, zy(3.62)), (POLE_X, 10.0, zy(10.0))] if car else [(POLE_X, RIM - .8, zy(RIM) - .9), (POLE_X, 10.0, zy(RIM) - .9)]
        bamboo(g0, pole[0], pole[1], .032)
        S.node("flag", (POLE_X, 9.86, zy(9.86) if car else pole[1][2]), (0, 0, 0))
        us, vs = np.linspace(0, 1.15, 12), np.linspace(0, -.72, 7)
        fl = sheet(np.array([[(u, v - .16 * u ** 1.5 + .03 * math.sin(u * 9 + v * 3), .09 * math.sin(u * 6.5 + v * 2.0) * u) for u in us] for v in vs]))
        cut = fl.v[fl.i].mean(1)
        fl = Mesh(fl.v, fl.i[~((cut[:, 0] > .86) & (np.sin(cut[:, 1] * 31) > .1))], fl.n, fl.uv)     # the wind has torn its end to ribbons
        S.add(_both(fl), "lt_flag_f", node="flag", shadow=False)
        S.add(tube([(0, 0, 0), (0, -.72, 0)], .008, 4), "lt_rope", node="flag")
    S.spot("rim0", (POLE_X + 1.55, RIM, zy(RIM) - 1.75))
    # the bulldozer and the snow it pushes (part 'heap' can be moved along with it)
    hp = _to_world(DIG_DOZER, DIG_DOZER_YAW, (3.34, 0, 0))
    hb = [(lambda q: (q[0] - hp[0], q[1], q[2] - hp[2]))(_to_world(DIG_DOZER, DIG_DOZER_YAW, (3.34 + r.uniform(.1, 1.7), r.uniform(.3, 1.75), r.uniform(-2.1, 2.1)))) for _ in range(46)]
    if o.get("dozer", True):
        bulldozer(S, "dozer", DIG_DOZER, DIG_DOZER_YAW, color=o.get("dozer_color"), number=o.get("dozer_number", "No 4"), fuel=o.get("dozer_fuel", "DIESEL"))
        S.node("heap", hp, (0, 0, 0))
        a = np.linspace(0, 2 * np.pi, 30)
        rr = np.linspace(0, 1, 9)
        Hm = np.array([[(.80 + q * 1.30 * math.cos(u), (1 - q ** 1.8) * 1.95 * (.8 + .4 * float(_vn(q * 3 + 7, math.cos(u) * 2 + 3, 61))) - .02, q * 2.45 * math.sin(u)) for u in a] for q in rr])   # a wave of snow, higher than the blade and wider
        hm = sheet(Hm).outward((0.5, -5, 0)).move(rot=(0, DIG_DOZER_YAW, 0))
        hm.uv = hm.v[:, [0, 2]].copy()
        S.add(hm, "snow", node="heap")
        hb = [(x, y * max(.25, 1 - (abs(i % 7 - 3) / 4)), z) for i, (x, y, z) in enumerate(hb)]
        blocks(S, hb[::2], 6, (.26, .66), "lt_block", node="heap")
        blocks(S, hb[1::2], 7, (.20, .50), "lt_block_b", node="heap")
    ty = lambda x, z: float(_dig_top(np.array([float(x)]), np.array([float(z)]))[0])
    if stores:
        # tools and stores in the pit
        shovel(g0, (3.95, .10, 1.4), (-8, 40, 9))
        shovel(g0, (cx + 2.9, .55 if car else .08, -4.3), (6, -30, -12))
        shovel(g0, (-4.1, .16, 6.6), (-10, 200, 6))
        drum(g0, (4.05, .06, 5.3), (0, 30, 0))
        drum(g0, (3.75, .36, 6.25), (90, 62, 0), "lt_olive")
        jerrycan(g0, (3.45, .02, 4.55), 25)
        ladder(g0, (4.22, .04, 2.4), 7.7, 90, -11.5)
        g0.add(tube([(4.3, .5, 2.4), (4.6, .2, 2.9), (4.2, .08, 3.4), (3.6, .06, 3.2), (3.5, .06, 2.7)], .014, 5), "lt_rope")
        # on the rim: the sledge with fuel, drums, a crate
        sledge(Grp(S, (-10.6, ty(-10.6, -2.0), -2.0), 68))
        drum(g0, (-9.0, ty(-9.0, 1.6) - .03, 1.6))
        drum(g0, (-8.5, ty(-8.5, 2.3) - .03, 2.3), (0, 50, 0), "lt_olive")
        drum(g0, (-9.4, ty(-9.4, 3.1) + .27, 3.1), (90, 20, 0))
        P.crate(S, (-11.9, ty(-11.9, 1.4) - .04, 1.4), .8, 20, "wood")
        P.crate(S, (-12.4, ty(-12.4, 2.5) - .04, 2.5), .6, -15, "wood")
        shovel(g0, (-8.3, ty(-8.3, -.6) + .08, -.6), (-6, 80, 8))
        shovel(g0, (8.9, ty(8.9, 6.0) + .08, 6.0), (5, -60, -10))
    for k, (x, z) in enumerate(((-8.6, -12.5), (-11, -27), (-14, -42), (9.2, -4.0), (9.5, 16), (-8.8, 20), (12, 62))):      # trail flags
        lean = (r.uniform(-6, 6), 0, r.uniform(-7, 7))
        if o.get("flags", True):
            trail_flag(g0, (x, ty(x, z) - .05, z), 2.5, lean, k)
    if o.get("carrier", True):                                    # far off: the tracked carrier with its own sledge
        wz = (-18.0, -25.0)
        carrier(S, (wz[0], ty(*wz) - .06, wz[1]), -35)
        sledge(Grp(S, (wz[0] - 3.6, ty(wz[0] - 3.6, wz[1] - 2.6) - .02, wz[1] - 2.6), -35), 2.8)
        g0.add(tube(sag((wz[0] - 1.5, ty(*wz) + .5, wz[1] - 1.05), (wz[0] - 2.5, ty(*wz) + .35, wz[1] - 1.75), .12, 6), .012, 4), "lt_rope")
    if o.get("far", True):                                        # far away: the plain runs off to low white hills and a range of blue mountains
        O.hills(S, "h1", "lt_hill_w", 31, 190, 300, 15, arc=(-180, 180), y=RIM - 1.5)
        O.hills(S, "h2", "lt_hill_b", 32, 280, 380, 34, arc=(-180, 180), y=RIM - 2)
        S.mat("lt_far", "#c3cfe8", rough=.95)
        S.mat("lt_far_rock", "#6c7ba6", rough=.95)
        K.peaks(S, 7, 330, 412, 100, "lt_far", "lt_far_rock", y=RIM - 2, cell=130, bare=.50)
    S.spot("pit0", (1.6, 0, 0.8))
    S.spot("pit1", (3.55, 0, -3.1))
    S.spot("ramp_top", (0, RIM + .012, 38.5))
    return kp


# ---------------------------------------------------------------- cabin: printed things (one sheet of pictures for all of them)
PRINT_N = 2048
CELLS = dict(cov0=(0, 0, 400, 520), cov1=(400, 0, 400, 520), cov2=(800, 0, 400, 520), back=(1200, 0, 400, 520), pack=(1600, 0, 224, 340), packside=(1600, 340, 224, 60),
             match=(1824, 0, 224, 150), photo=(1824, 150, 224, 170), spread0=(0, 520, 800, 520), spread1=(800, 520, 800, 520), cal=(1600, 520, 448, 620),
             cback=(1280, 1040, 160, 230), clock=(0, 1280, 420, 420), note=(1400, 1600, 300, 400), map=(1700, 1600, 348, 400), dial=(0, 1710, 60, 330),
             **{"c%d" % i: (i * 160, 1040, 160, 230) for i in range(8)},
             **{"t%d" % i: (440 + (i % 3) * 480, 1280 + (i // 3) * 160, 480, 160) for i in range(8)})
PRINT = dict(                                                     # every word printed in the room; a place changes them with its setting "print": {"mag0": "...", "year": "..."}
    mag0="NEWS WEEKLY", mag1="AIR MONTHLY", mag2="FILM MONTHLY",                                  # the three magazine titles
    line0="WINTER NUMBER  -  10 CENTS", line1="AUTUMN NUMBER  -  15 CENTS", line2="SUMMER NUMBER  -  10 CENTS",      # the line under each cover picture
    ad_head="HEAR THE WORLD", ad_name="WIRELESS", ad_line="RADIO SETS  -  $29.95",                # the advertisement on the back covers
    head0="THE GREAT LINERS", head1="A WINTER IN THE ICE", head2="RECORD FLIGHT SOUTH", head3="NEW CARS THIS YEAR", burst="NEW!",      # headlines of the open pages
    year="", month="DECEMBER", first=0, days=31, crossed=19,      # the wall calendar: no year unless one is given; first = the column of day 1 (0 = Sunday); days crossed off
    clock="8 DAYS", pack="FINE BLEND", pack_line="CIGARETTES", pack_side="20 CIGARETTES", match="SAFETY MATCHES", notice="NOTICE", chart="COAST")
CARDS = (("A", "s"), ("K", "h"), ("7", "d"), ("10", "c"), ("Q", "s"), ("3", "h"), ("J", "d"), ("9", "c"))
TINS = (("BEANS", "#a8322a", "#f3e2b4"), ("COFFEE", "#5a3420", "#e8c878"), ("PEACHES", "#d8882a", "#fff0c8"), ("TOMATOES", "#b02a22", "#e6f0c0"),
        ("MILK", "#2f5fa8", "#f4f4ee"), ("COCOA", "#3c2218", "#e0b050"), ("CORNED BEEF", "#1f2f5c", "#f0d8c0"), ("PEAS", "#3f7a3a", "#f2efc8"))


def _uv(cell, inset=3):
    """the corners of one picture of the print sheet: lower left, lower right, upper right, upper left"""
    x, y, w, h = CELLS[cell]
    u0, u1, v1, v0 = (x + inset) / PRINT_N, (x + w - inset) / PRINT_N, 1 - (y + inset) / PRINT_N, 1 - (y + h - inset) / PRINT_N
    return ((u0, v0), (u1, v0), (u1, v1), (u0, v1))


def tex_print(n=PRINT_N, seed=40, words=None):
    """everything printed in the room on one sheet: three magazine covers and a back cover, two open spreads, a wall calendar, a clock face, eight playing cards
    and their back, eight tin labels, a cigarette pack, a matchbox, a photograph, a typed notice, a chart. All drawn here.
    words = the lettering that differs from PRINT (also "tin0".."tin7" for the tin labels)"""
    from PIL import Image, ImageDraw
    W = {**PRINT, **(words or {})}
    r = np.random.default_rng(seed)
    im = Image.new("RGB", (n, n), (226, 220, 204))
    d = ImageDraw.Draw(im)
    mix = lambda a, b, f: tuple(int(a[k] + (b[k] - a[k]) * f) for k in range(3))
    hexc = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

    def fit(text, kind, maxw, size):
        f = _font(kind, size)
        while d.textlength(text, font=f) > maxw and size > 8:
            size -= 2
            f = _font(kind, size)
        return f

    def grad(x0, y0, x1, y1, a, b):
        for k in range(y0, y1):
            d.line([x0, k, x1 - 1, k], fill=mix(a, b, (k - y0) / max(y1 - y0 - 1, 1)))

    def lines(x0, y0, x1, y1, step=9, col=(92, 88, 84)):
        k = y0
        while k < y1 - 3:
            e = x1 if r.random() > .16 else x0 + (x1 - x0) * r.uniform(.3, .8)
            d.line([x0, k, e, k], fill=col, width=3)
            k += step

    def photo_box(x0, y0, x1, y1, kind):
        grad(x0, y0, x1, y1, (176, 172, 164), (70, 68, 66))
        w, h = x1 - x0, y1 - y0
        if kind == 0:                                             # a city: towers against the sky
            for k in range(7):
                bx = x0 + int(w * (k + .1) / 7)
                bh = int(h * r.uniform(.3, .8))
                d.rectangle([bx, y1 - bh, bx + int(w / 8), y1], fill=mix((40, 40, 44), (110, 108, 104), r.random()))
        elif kind == 1:                                           # a car on a road
            d.polygon([(x0, y1), (x0 + w * .4, y0 + h * .55), (x0 + w * .6, y0 + h * .55), (x1, y1)], fill=(96, 94, 90))
            d.rounded_rectangle([x0 + w * .25, y0 + h * .5, x0 + w * .75, y0 + h * .78], 8, fill=(30, 30, 34))
            d.rounded_rectangle([x0 + w * .36, y0 + h * .36, x0 + w * .66, y0 + h * .56], 8, fill=(44, 44, 50))
            for q in (.34, .66):
                d.ellipse([x0 + w * q - h * .1, y0 + h * .68, x0 + w * q + h * .1, y0 + h * .88], fill=(16, 16, 18))
        else:                                                     # two people
            for q in (.36, .64):
                d.ellipse([x0 + w * q - h * .12, y0 + h * .2, x0 + w * q + h * .12, y0 + h * .46], fill=(206, 200, 190))
                d.polygon([(x0 + w * q - h * .24, y1), (x0 + w * q - h * .16, y0 + h * .5), (x0 + w * q + h * .16, y0 + h * .5), (x0 + w * q + h * .24, y1)], fill=(36, 36, 40))
        d.rectangle([x0, y0, x1, y1], outline=(40, 38, 36), width=2)

    def cover(cell, title, band, bg, kind, date):
        x, y, w, h = CELLS[cell]
        d.rectangle([x, y, x + w, y + h], fill=bg)
        px0, py0, px1, py1 = x + 14, y + 116, x + w - 14, y + h - 46
        hy = py0 + int(.56 * (py1 - py0))
        if kind == "liner":                                       # an ocean liner at sunset
            grad(px0, py0, px1, hy, (252, 214, 110), (236, 110, 58))
            grad(px0, hy, px1, py1, (40, 92, 150), (18, 48, 100))
            d.ellipse([px1 - 120, hy - 96, px1 - 40, hy - 16], fill=(255, 238, 170))
            for k in range(3):
                fx = px0 + 120 + k * 52
                d.ellipse([fx - 30 - k * 8, hy - 150 - k * 6, fx + 44, hy - 104], fill=(120, 96, 96))
                d.rectangle([fx, hy - 106, fx + 30, hy - 44], fill=(214, 74, 40))
                d.rectangle([fx, hy - 106, fx + 30, hy - 90], fill=(20, 20, 24))
            d.rectangle([px0 + 80, hy - 48, px1 - 90, hy - 14], fill=(244, 240, 228))
            for k in range(11):
                d.rectangle([px0 + 92 + k * 17, hy - 38, px0 + 100 + k * 17, hy - 28], fill=(40, 60, 90))
            d.polygon([(px0 + 30, hy - 16), (px1 - 36, hy - 16), (px1 - 70, hy + 40), (px0 + 64, hy + 40)], fill=(22, 22, 28))
            d.polygon([(px0 + 56, hy + 26), (px1 - 62, hy + 26), (px1 - 70, hy + 40), (px0 + 64, hy + 40)], fill=(170, 40, 30))
            for k in range(26):
                wx, wy = r.uniform(px0 + 6, px1 - 50), r.uniform(hy + 44, py1 - 6)
                d.arc([wx, wy, wx + 40, wy + 12], 200, 340, fill=(214, 232, 246), width=2)
        elif kind == "peak":                                      # a red aeroplane over white mountains
            grad(px0, py0, px1, py1, (28, 70, 150), (150, 200, 236))
            d.ellipse([px0 + 36, py0 + 30, px0 + 110, py0 + 104], fill=(255, 232, 150))
            for (a, b, c_, col, sh) in (((px0, py1), (px0 + 150, hy - 70), (px0 + 300, py1), (236, 240, 248), (150, 170, 208)), ((px0 + 130, py1), (px0 + 290, hy - 10), (px1, py1), (224, 230, 242), (130, 152, 196))):
                d.polygon([a, b, c_], fill=col)
                d.polygon([b, c_, ((b[0] + c_[0]) / 2 - 30, c_[1])], fill=sh)
            d.rectangle([px0, py1 - 34, px1, py1], fill=(40, 70, 60))
            ax, ay = px0 + 210, py0 + 96
            d.polygon([(ax - 70, ay), (ax + 50, ay - 12), (ax + 74, ay), (ax + 50, ay + 12)], fill=(200, 44, 34))
            d.polygon([(ax - 10, ay - 44), (ax + 30, ay - 44), (ax + 36, ay + 44), (ax - 4, ay + 44)], fill=(226, 70, 44))
            d.polygon([(ax - 70, ay), (ax - 86, ay - 30), (ax - 56, ay - 4)], fill=(200, 44, 34))
            d.ellipse([ax + 68, ay - 26, ax + 80, ay + 26], fill=(60, 60, 70))
        else:                                                     # a film star with a blue hat
            grad(px0, py0, px1, py1, (246, 226, 190), (226, 170, 130))
            cx, cy = (px0 + px1) // 2, py0 + 150
            d.ellipse([cx - 110, cy - 96, cx + 110, cy + 130], fill=(70, 40, 28))
            d.polygon([(cx - 150, py1), (cx - 80, cy + 120), (cx + 80, cy + 120), (cx + 150, py1)], fill=(40, 110, 96))
            d.rectangle([cx - 26, cy + 70, cx + 26, cy + 130], fill=(236, 190, 160))
            d.ellipse([cx - 72, cy - 84, cx + 72, cy + 96], fill=(244, 206, 176))
            d.ellipse([cx - 130, cy - 120, cx + 130, cy - 46], fill=(36, 70, 150))
            d.ellipse([cx - 76, cy - 170, cx + 76, cy - 60], fill=(44, 84, 170))
            d.rectangle([cx - 76, cy - 96, cx + 76, cy - 84], fill=(240, 220, 120))
            for sx in (-1, 1):
                d.ellipse([cx + sx * 32 - 14, cy - 12, cx + sx * 32 + 14, cy + 4], fill=(250, 250, 250))
                d.ellipse([cx + sx * 32 - 6, cy - 12, cx + sx * 32 + 8, cy + 4], fill=(40, 60, 90))
                d.arc([cx + sx * 32 - 20, cy - 34, cx + sx * 32 + 20, cy - 8], 200, 340, fill=(70, 40, 28), width=4)
            d.ellipse([cx - 24, cy + 42, cx + 24, cy + 62], fill=(196, 40, 44))
            d.line([cx - 4, cy + 8, cx - 8, cy + 30, cx + 6, cy + 32], fill=(200, 150, 120), width=3)
        d.rectangle([px0, py0, px1, py1], outline=(30, 28, 26), width=3)
        d.rectangle([x, y, x + w, y + 104], fill=band)
        d.text((x + w / 2, y + 54), title, font=fit(title, "fat", w - 36, 82), fill=(255, 252, 240), anchor="mm")
        d.text((x + w / 2, y + h - 23), date, font=fit(date, "sans", w - 60, 22), fill=(40, 36, 32), anchor="mm")

    cover("cov0", W["mag0"], (190, 36, 30), (240, 232, 212), "liner", W["line0"])
    cover("cov1", W["mag1"], (26, 52, 120), (236, 226, 200), "peak", W["line1"])
    cover("cov2", W["mag2"], (30, 110, 96), (244, 232, 206), "star", W["line2"])
    x, y, w, h = CELLS["back"]                                    # the back cover: an advertisement for a wireless set
    d.rectangle([x, y, x + w, y + h], fill=(232, 208, 150))
    d.text((x + w / 2, y + 60), W["ad_head"], font=fit(W["ad_head"], "fat", w - 50, 60), fill=(120, 30, 24), anchor="mm")
    d.rounded_rectangle([x + 60, y + 130, x + w - 60, y + 360], 30, fill=(96, 56, 30), outline=(40, 24, 14), width=5)
    d.ellipse([x + 230, y + 170, x + 320, y + 260], fill=(240, 226, 170), outline=(40, 24, 14), width=4)
    for k in range(9):
        d.line([x + 84, y + 166 + k * 20, x + 206, y + 166 + k * 20], fill=(200, 160, 90), width=6)
    for k in range(3):
        d.ellipse([x + 110 + k * 70, y + 300, x + 150 + k * 70, y + 340], fill=(30, 20, 14))
    d.text((x + w / 2, y + 410), W["ad_name"], font=fit(W["ad_name"], "serif", w - 80, 64), fill=(30, 40, 90), anchor="mm")
    d.text((x + w / 2, y + 470), W["ad_line"], font=fit(W["ad_line"], "sans", w - 80, 30), fill=(40, 36, 32), anchor="mm")
    for k, cell in enumerate(("spread0", "spread1")):             # open pages: headlines, columns, photographs
        x, y, w, h = CELLS[cell]
        d.rectangle([x, y, x + w, y + h], fill=(234, 228, 208))
        for pg in (0, 1):
            ox = x + pg * w // 2 + 22
            pw = w // 2 - 44
            hd = W["head%d" % (2 * k + pg)]
            d.text((ox, y + 40), hd, font=fit(hd, "serif", pw, 40), fill=(26, 24, 22), anchor="lm")
            d.line([ox, y + 70, ox + pw, y + 70], fill=(26, 24, 22), width=3)
            if (pg + k) % 2 == 0:
                photo_box(ox, y + 86, ox + pw, y + 270, (k + pg) % 3)
                for c_ in range(3):
                    lines(ox + c_ * (pw // 3) + 3, y + 290, ox + (c_ + 1) * (pw // 3) - 8, y + h - 24)
            else:
                for c_ in range(2):
                    lines(ox + c_ * (pw // 2) + 3, y + 88, ox + (c_ + 1) * (pw // 2) - 8, y + 300)
                photo_box(ox, y + 316, ox + pw // 2 - 8, y + h - 26, (k + pg + 1) % 3)
                d.ellipse([ox + pw // 2 + 20, y + 330, ox + pw - 10, y + h - 40], fill=(206, 60, 44))
                d.text((ox + pw * .75 + 5, y + 400), W["burst"], font=fit(W["burst"], "fat", pw // 2 - 60, 54), fill=(255, 244, 210), anchor="mm")
        for q in range(26):                                       # the shade in the fold
            d.line([x + w // 2 - 13 + q, y, x + w // 2 - 13 + q, y + h], fill=mix((234, 228, 208), (150, 144, 130), 1 - abs(q - 13) / 13))
    x, y, w, h = CELLS["cal"]                                     # the wall calendar, left at one month
    d.rectangle([x, y, x + w, y + h], fill=(240, 234, 214))
    grad(x + 16, y + 30, x + w - 16, y + 150, (90, 150, 220), (214, 230, 240))
    d.polygon([(x + 16, y + 214), (x + 130, y + 80), (x + 230, y + 214)], fill=(236, 240, 246))
    d.polygon([(x + 130, y + 80), (x + 230, y + 214), (x + 170, y + 214)], fill=(150, 170, 206))
    d.polygon([(x + 180, y + 214), (x + 320, y + 60), (x + w - 16, y + 214)], fill=(226, 232, 242))
    d.polygon([(x + 320, y + 60), (x + w - 16, y + 214), (x + 360, y + 214)], fill=(134, 156, 198))
    d.rectangle([x + 16, y + 190, x + w - 16, y + 226], fill=(52, 104, 150))
    for k in range(9):
        tx = x + 30 + k * 46
        d.polygon([(tx, y + 204), (tx + 14, y + 150), (tx + 28, y + 204)], fill=(30, 70, 50))
    d.rectangle([x + 16, y + 30, x + w - 16, y + 226], outline=(40, 36, 30), width=3)
    d.rectangle([x, y, x + w, y + 18], fill=(60, 60, 66))
    if W["year"]:
        d.text((x + w / 2, y + 276), str(W["year"]), font=_font("serif", 84), fill=(184, 34, 30), anchor="mm")
        d.text((x + w / 2, y + 338), W["month"], font=_font("sans", 38), fill=(30, 28, 26), anchor="mm")
    else:                                                         # no year: the month alone, in the red letters
        d.text((x + w / 2, y + 300), W["month"], font=fit(W["month"], "serif", w - 70, 72), fill=(184, 34, 30), anchor="mm")
    for c_, s_ in enumerate("SMTWTFS"):
        d.text((x + 44 + c_ * 60, y + 384), s_, font=_font("sans", 24), fill=(184, 34, 30) if c_ == 0 else (30, 28, 26), anchor="mm")
    d.line([x + 16, y + 402, x + w - 16, y + 402], fill=(30, 28, 26), width=2)
    f0, nd = int(W["first"]) % 7, int(W["days"])
    step = 40 if f0 + nd <= 35 else 33                            # a month that needs six rows is set closer
    for day in range(1, nd + 1):
        c_, rw = (day - 1 + f0) % 7, (day - 1 + f0) // 7
        cx, cy = x + 44 + c_ * 60, y + 430 + rw * step
        d.text((cx, cy), str(day), font=_font("sans", 26), fill=(184, 34, 30) if c_ == 0 else (30, 28, 26), anchor="mm")
        if day <= int(W["crossed"]):                              # crossed off in blue pencil
            d.line([cx - 15, cy + 13, cx + 15, cy - 13], fill=(40, 70, 170), width=3)
    x, y, w, h = CELLS["clock"]                                   # the face of the wall clock
    d.rectangle([x, y, x + w, y + h], fill=(60, 50, 34))
    cx, cy = x + w / 2, y + h / 2
    d.ellipse([cx - 204, cy - 204, cx + 204, cy + 204], fill=(240, 234, 212), outline=(40, 36, 30), width=5)
    for k in range(60):
        a = k * math.pi / 30
        q0 = 188 if k % 5 else 172
        d.line([cx + math.sin(a) * q0, cy - math.cos(a) * q0, cx + math.sin(a) * 198, cy - math.cos(a) * 198], fill=(30, 28, 26), width=3 if k % 5 else 7)
    for k in range(1, 13):
        a = k * math.pi / 6
        d.text((cx + math.sin(a) * 140, cy - math.cos(a) * 140), str(k), font=_font("serif", 46), fill=(30, 28, 26), anchor="mm")
    d.text((cx, cy + 66), W["clock"], font=_font("sans", 22), fill=(110, 40, 30), anchor="mm")

    def suit(cx, cy, s_, kind, col):
        if kind == "d":
            d.polygon([(cx, cy - s_), (cx + .72 * s_, cy), (cx, cy + s_), (cx - .72 * s_, cy)], fill=col)
        elif kind == "h":
            for sx in (-1, 1):
                d.ellipse([cx + sx * .46 * s_ - .52 * s_, cy - .84 * s_, cx + sx * .46 * s_ + .52 * s_, cy + .2 * s_], fill=col)
            d.polygon([(cx - .93 * s_, cy - .12 * s_), (cx + .93 * s_, cy - .12 * s_), (cx, cy + s_)], fill=col)
        elif kind == "s":
            for sx in (-1, 1):
                d.ellipse([cx + sx * .46 * s_ - .52 * s_, cy - .3 * s_, cx + sx * .46 * s_ + .52 * s_, cy + .74 * s_], fill=col)
            d.polygon([(cx - .93 * s_, cy + .1 * s_), (cx + .93 * s_, cy + .1 * s_), (cx, cy - s_)], fill=col)
            d.polygon([(cx - .34 * s_, cy + 1.1 * s_), (cx + .34 * s_, cy + 1.1 * s_), (cx, cy + .2 * s_)], fill=col)
        else:
            for ox, oy in ((0, -.5), (-.52, .16), (.52, .16)):
                d.ellipse([cx + ox * s_ - .44 * s_, cy + oy * s_ - .44 * s_, cx + ox * s_ + .44 * s_, cy + oy * s_ + .44 * s_], fill=col)
            d.polygon([(cx - .34 * s_, cy + 1.1 * s_), (cx + .34 * s_, cy + 1.1 * s_), (cx, cy)], fill=col)

    for k, (rank, st) in enumerate(CARDS):
        x, y, w, h = CELLS["c%d" % k]
        col = (190, 30, 34) if st in "hd" else (24, 24, 28)
        d.rectangle([x, y, x + w, y + h], fill=(150, 150, 150))
        d.rounded_rectangle([x + 3, y + 3, x + w - 3, y + h - 3], 12, fill=(248, 246, 238), outline=(120, 120, 120), width=2)
        if rank in "KQJ":
            d.rectangle([x + 40, y + 46, x + w - 40, y + h - 46], fill=mix(col, (240, 210, 90), .55), outline=col, width=3)
            d.text((x + w / 2, y + h / 2), rank, font=_font("serif", 78), fill=col, anchor="mm")
        else:
            suit(x + w / 2, y + h / 2, 40 if rank == "A" else 28, st, col)
        for cx, cy, an in ((x + 24, y + 30, "mm"), (x + w - 24, y + h - 30, "mm")):
            d.text((cx, cy), rank, font=_font("sans", 30), fill=col, anchor=an)
        suit(x + 24, y + 60, 9, st, col)
        suit(x + w - 24, y + h - 62, 9, st, col)
    x, y, w, h = CELLS["cback"]
    d.rectangle([x, y, x + w, y + h], fill=(150, 150, 150))
    d.rounded_rectangle([x + 3, y + 3, x + w - 3, y + h - 3], 12, fill=(246, 244, 236))
    d.rounded_rectangle([x + 12, y + 12, x + w - 12, y + h - 12], 6, fill=(30, 62, 140))
    for k in range(-16, 16):
        d.line([x + 12 + k * 16, y + 12, x + 12 + k * 16 + 206, y + h - 12], fill=(210, 220, 244), width=2)
        d.line([x + w - 12 - k * 16, y + 12, x + w - 12 - k * 16 - 206, y + h - 12], fill=(210, 220, 244), width=2)
    d.rounded_rectangle([x + 3, y + 3, x + w - 3, y + h - 3], 12, outline=(246, 244, 236), width=10)
    d.ellipse([x + w / 2 - 26, y + h / 2 - 26, x + w / 2 + 26, y + h / 2 + 26], fill=(246, 244, 236), outline=(30, 62, 140), width=4)
    for k, (name, bg, fg) in enumerate(TINS):                     # tin labels run right round, the name is on both sides
        x, y, w, h = CELLS["t%d" % k]
        name = W.get("tin%d" % k, name)
        bgc, fgc = hexc(bg), hexc(fg)
        d.rectangle([x, y, x + w, y + h], fill=bgc)
        d.rectangle([x, y + 8, x + w, y + 14], fill=(226, 190, 90))
        d.rectangle([x, y + h - 14, x + w, y + h - 8], fill=(226, 190, 90))
        for q in (.25, .75):
            cx = x + w * q
            d.ellipse([cx - 104, y + 26, cx + 104, y + h - 26], fill=fgc, outline=(226, 190, 90), width=4)
            d.text((cx, y + h / 2), name, font=fit(name, "fat", 168, 50), fill=bgc, anchor="mm")
        for q in (0, .5, 1):
            cx = x + w * q
            d.ellipse([cx - 22, y + h / 2 - 22, cx + 22, y + h / 2 + 22], fill=mix(bgc, (255, 240, 200), .6))
    x, y, w, h = CELLS["pack"]                                    # the cigarette pack
    d.rectangle([x, y, x + w, y + h], fill=(28, 44, 92))
    d.rectangle([x + 8, y + 8, x + w - 8, y + h - 8], outline=(222, 184, 84), width=3)
    cx, cy = x + w / 2, y + 138
    d.polygon([(cx + math.sin(a) * q, cy - math.cos(a) * q) for a, q in ((k * math.pi / 5, 66 if k % 2 == 0 else 27) for k in range(10))], fill=(232, 196, 92))
    d.text((cx, y + 240), W["pack"], font=fit(W["pack"], "serif", w - 36, 40), fill=(232, 196, 92), anchor="mm")
    d.text((cx, y + 286), W["pack_line"], font=fit(W["pack_line"], "sans", w - 70, 24), fill=(244, 240, 226), anchor="mm")
    d.rectangle([x, y, x + w, y + 30], fill=(196, 200, 206))
    d.polygon([(x + 30, y + 30), (x + 90, y + 30), (x + 70, y + 52), (x + 44, y + 46)], fill=(196, 200, 206))
    x, y, w, h = CELLS["packside"]
    d.rectangle([x, y, x + w, y + h], fill=(28, 44, 92))
    d.text((x + w / 2, y + h / 2), W["pack_side"], font=fit(W["pack_side"], "sans", w - 24, 20), fill=(244, 240, 226), anchor="mm")
    x, y, w, h = CELLS["match"]
    d.rectangle([x, y, x + w, y + h], fill=(196, 40, 32))
    for k in range(24):
        a = k * math.pi / 12
        d.line([x + w / 2, y + h / 2, x + w / 2 + math.cos(a) * 160, y + h / 2 + math.sin(a) * 160], fill=(244, 200, 60), width=5)
    d.rectangle([x, y, x + w, y + h], outline=(120, 20, 16), width=8)
    d.ellipse([x + 26, y + 34, x + w - 26, y + h - 34], fill=(24, 24, 28))
    d.text((x + w / 2, y + h / 2), W["match"], font=fit(W["match"], "sans", w - 76, 22), fill=(244, 200, 60), anchor="mm")
    x, y, w, h = CELLS["photo"]                                   # a photograph from home
    d.rectangle([x, y, x + w, y + h], fill=(240, 234, 220))
    grad(x + 12, y + 12, x + w - 12, y + h - 12, (190, 164, 124), (96, 76, 54))
    d.polygon([(x + 30, y + h - 12), (x + 30, y + 70), (x + 80, y + 40), (x + 130, y + 70), (x + 130, y + h - 12)], fill=(130, 106, 78))
    for q, hh in ((.62, 0), (.78, 14)):
        cx = x + w * q
        d.ellipse([cx - 13, y + 60 + hh, cx + 13, y + 88 + hh], fill=(232, 212, 180))
        d.polygon([(cx - 22, y + h - 12), (cx - 14, y + 90 + hh), (cx + 14, y + 90 + hh), (cx + 22, y + h - 12)], fill=(50, 40, 34))
    x, y, w, h = CELLS["note"]                                    # a typed sheet
    d.rectangle([x, y, x + w, y + h], fill=(238, 232, 214))
    d.text((x + w / 2, y + 40), W["notice"], font=fit(W["notice"], "type", w - 40, 34), fill=(40, 38, 40), anchor="mm")
    d.line([x + 60, y + 62, x + w - 60, y + 62], fill=(40, 38, 40), width=2)
    lines(x + 26, y + 90, x + w - 26, y + h - 70, 17, (70, 68, 74))
    d.line([(x + 170 + q * 9, y + h - 40 + math.sin(q * 1.7) * 9) for q in range(11)], fill=(30, 40, 110), width=3)
    x, y, w, h = CELLS["map"]                                     # a chart of the coast
    d.rectangle([x, y, x + w, y + h], fill=(190, 214, 230))
    d.polygon([(x, y + 250), (x + 60, y + 220), (x + 120, y + 250), (x + 180, y + 200), (x + 250, y + 230), (x + w, y + 180), (x + w, y + h), (x, y + h)], fill=(240, 236, 220), outline=(60, 70, 90))
    for k in range(1, 6):
        d.line([x, y + k * 66, x + w, y + k * 66], fill=(150, 176, 196))
        d.line([x + k * 58, y, x + k * 58, y + h], fill=(150, 176, 196))
    pts = [(x + 40, y + 60), (x + 110, y + 120), (x + 150, y + 190), (x + 200, y + 260), (x + 260, y + 300)]
    for a, b in zip(pts[:-1], pts[1:]):
        d.line([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)], fill=(190, 40, 34), width=4)
    d.ellipse([x + 250, y + 290, x + 270, y + 310], fill=(190, 40, 34))
    d.text((x + 110, y + 40), W["chart"], font=fit(W["chart"], "serif", 200, 26), fill=(50, 80, 120), anchor="mm")
    x, y, w, h = CELLS["dial"]                                    # the scale of the thermometer
    d.rectangle([x, y, x + w, y + h], fill=(244, 242, 232))
    for k in range(22):
        d.line([x + 8, y + 20 + k * 14, x + (26 if k % 5 == 0 else 18), y + 20 + k * 14], fill=(30, 28, 26), width=2)
    d.rectangle([x + 36, y + 14, x + 44, y + h - 30], fill=(210, 214, 220))
    d.rectangle([x + 36, y + h - 80, x + 44, y + h - 30], fill=(196, 36, 34))
    d.ellipse([x + 30, y + h - 36, x + 50, y + h - 14], fill=(196, 36, 34))
    a = np.asarray(im).astype(np.float32)
    a *= (.90 + .14 * T.noise(n, 9, seed, 3))[..., None]           # paper that has lain for years
    a = a * .94 + np.array([236, 222, 190], np.float32) * .06
    return T.done(a)


def _frost_on(im, seed, amount=.35, cells=6, k=.8):
    """hoar frost grown over a painted surface, in feathery patches (float picture in, float picture out)"""
    n = im.shape[0]
    f = T.noise(n, cells, seed, 4) * .7 + T.noise(n, cells * 6, seed + 1, 3) * .3
    m = _ss((f - np.quantile(f, 1 - amount)) / .05)[..., None]
    cr = T.noise(n, 70, seed + 2, 2)[..., None]
    col = np.array([222, 232, 246], np.float32) * (.84 + .24 * cr)
    return im * (1 - k * m) + col * k * m


def tex_cabwall(n=2048, seed=41, base="#8ea097"):
    """the painted steel inside the room, 2.8 x 2.8 m: sheets lapped every 0.7 m with rows of rivets, rust runs under them, scuffs, and frost that has grown from the joints"""
    r = np.random.default_rng(seed)
    f = T.noise(n, 5, seed, 4)
    dark, light = ("#73877f", "#a4b3a6") if base == "#8ea097" else (_tone(base, .83), _tone(base, 1.12))
    im = T.paint(base, dark, light, f).astype(np.float32)
    im *= (.93 + .14 * K._streak(n, seed + 1, 12, 80).T)[..., None]
    st = n // 4
    for k in range(4):
        y = k * st + st // 2
        im[y - 2:y + 2] *= .62                                    # the lap: a dark line with a lit edge above
        im[y - 6:y - 2] = im[y - 6:y - 2] * .6 + 255 * .4 * .8
        x = k * st
        im[:, x - 2:x + 2] *= .66
    for k in range(4):
        for j in range(n // 64):
            for (cx, cy) in ((j * 64 + 32, k * st + st // 2 - 22), (j * 64 + 32, k * st + st // 2 + 20), (k * st - 20, j * 64 + 32), (k * st + 20, j * 64 + 32)):
                cx, cy = int(cx) % n, int(cy) % n
                if r.random() < .30:                              # a rust run under the rivet
                    L = int(r.uniform(30, 150))
                    for q in range(L):
                        yy = (cy + q) % n
                        a = .5 * (1 - q / L)
                        im[yy, max(cx - 3, 0):cx + 3] = im[yy, max(cx - 3, 0):cx + 3] * (1 - a) + np.array([126, 78, 44], np.float32) * a
                cv2.circle(im, (cx + 2, cy + 3), 7, (70, 84, 80), -1, cv2.LINE_AA)
                cv2.circle(im, (cx, cy), 6, (150, 166, 158), -1, cv2.LINE_AA)
                cv2.circle(im, (cx - 2, cy - 2), 2, (224, 232, 226), -1, cv2.LINE_AA)
    sc = np.clip(T.strokes(n, 260, 200, 2, 0, .6, seed + 5), 0, 1)[..., None]
    im = im * (1 - .25 * sc) + np.array([190, 200, 196], np.float32) * .25 * sc
    yy = (np.arange(n) % st - st / 2) / (st / 2)
    near = np.exp(-(yy / .22) ** 2)[:, None] * .10                 # frost starts at the joints
    f2 = T.noise(n, 6, seed + 7, 4) * .7 + T.noise(n, 36, seed + 8, 3) * .3 + near
    m = _ss((f2 - np.quantile(f2, .60)) / .05)[..., None]
    cr = T.noise(n, 90, seed + 9, 2)[..., None]
    im = im * (1 - .78 * m) + np.array([220, 231, 246], np.float32) * (.84 + .24 * cr) * .78 * m
    return T.done(cv2.GaussianBlur(im, (0, 0), .6))


def tex_cabfloor(n=1024, seed=44):
    """the deck, 2.8 x 2.8 m: boards 20 cm wide running along the room, worn grey-brown, nail heads, frost in the grain and snow dust in the joints"""
    r = np.random.default_rng(seed)
    rows = 14
    v = np.arange(n) * rows / n
    k, u = np.floor(v).astype(int), v % 1
    tone = r.uniform(.82, 1.12, rows)[k][:, None]
    g = K._streak(n, seed, 9, 120) * .6 + K._streak(n, seed + 1, 40, 300) * .4
    im = T.rgb("#7c6a58")[None, None, :] * (tone * (.80 + .36 * g))[..., None]
    joint = (np.minimum(u, 1 - u) < .035)[:, None]
    im = np.where(joint[..., None], im * .50, im)
    for kk in range(rows):
        for x in (int(r.uniform(0, n)),):
            cv2.line(im, (x, int(kk * n / rows)), (x, int((kk + 1) * n / rows)), (52, 44, 38), 3)
            for dy in (.25, .75):
                cv2.circle(im, (x + 12, int((kk + dy) * n / rows)), 4, (40, 36, 34), -1, cv2.LINE_AA)
                cv2.circle(im, (x - 12, int((kk + dy) * n / rows)), 4, (40, 36, 34), -1, cv2.LINE_AA)
    im = _frost_on(im, seed + 3, .40, 5, .62)
    dust = (np.minimum(u, 1 - u) < .06)[:, None] * (T.noise(n, 30, seed + 5, 2) > .5)
    im = np.where(dust[..., None], im * .4 + np.array([226, 232, 244], np.float32) * .6, im)
    return T.done(cv2.GaussianBlur(im, (0, 0), .6))


def tex_blanket(n=512, seed=46, base="#c9bfa4", stripes=("#a23a2a", "#39563f", "#c79a34", "#2b3a5e")):
    """a wool blanket (u along its length): broad coloured stripes near both ends, a woven surface, frost on the folds"""
    u = (np.arange(n) + .5) / n
    im = np.tile(T.rgb(base)[None, None, :], (n, n, 1))
    for e in (0, 1):
        for k, c in enumerate(stripes):
            a = .07 + k * .045
            m = (np.abs((u if e == 0 else 1 - u) - a) < .016)[None, :, None]
            im = np.where(m, T.rgb(c)[None, None, :], im)
    wv = (np.sin(np.arange(n) * 2 * np.pi / 6)[:, None] * np.sin(np.arange(n) * 2 * np.pi / 6)[None, :])[..., None]
    im = im * (.92 + .07 * wv) * (.88 + .22 * T.noise(n, 8, seed, 3))[..., None]
    return T.done(_frost_on(im, seed + 2, .22, 5, .55))


def tex_ticking(n=512, seed=47):
    """mattress ticking, 0.5 m: cream cotton with blue stripes"""
    x = np.arange(n) / n * 8
    s_ = ((x % 1) < .16) | (((x % 1) > .26) & ((x % 1) < .30))
    im = np.where(s_[None, :, None], T.rgb("#5a6f9c")[None, None, :], T.rgb("#d2c9b2")[None, None, :]) * (.86 + .24 * T.noise(n, 7, seed, 3))[..., None]
    return T.done(_frost_on(im, seed + 1, .18, 4, .5))


def tex_port(n=256, seed=48):
    """a round window with snow packed against it from outside: the daylight comes through blue"""
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1.0)
    rr = np.hypot(xx - .5, yy - .5) * 2
    f = T.noise(n, 5, seed, 3)
    deep = np.clip(yy * 1.2 - .1 + .25 * (f - .5), 0, 1)[..., None]            # brighter at the top, where the snow is thin
    im = T.rgb("#bfe6ff") * (1 - deep) + T.rgb("#2f78d6") * deep
    im = im * (1 - .45 * np.clip(rr - .45, 0, 1)[..., None])
    cr = (T.noise(n, 26, seed + 1, 2) > .62)[..., None]
    im = np.where(cr, im * .6 + 255 * .4, im)
    return T.done(im)


def tex_daylight(n=256, seed=49):
    """what the open door shows: the white wall of the pit in full daylight and a strip of sky"""
    yy = (np.arange(n) / (n - 1.0))[:, None]
    f = T.noise(n, 4, seed, 3)
    sky = T.rgb("#8fbdf0") * (1 - yy / .3).clip(0, 1) + T.rgb("#e4eefa") * (yy / .3).clip(0, 1)
    snow = T.rgb("#f2f6fc") * (.86 + .16 * f)[..., None] - (np.sin(yy * 60 + f * 5) > .86)[..., None] * np.array([40, 26, 8], np.float32)
    im = np.where((yy + .05 * (f - .5) < .30)[..., None], np.broadcast_to(sky, (n, n, 3)), snow)
    return T.done(im)


def tex_beam(n=128):
    """light lying on the floor inside the door: bright at the door (u = 0), gone at the far end"""
    u = (np.arange(n) / (n - 1.0))[None, :]
    v = (np.arange(n) / (n - 1.0))[:, None]
    a = (1 - u) ** 1.5 * np.clip(1 - np.abs(v - .5) * 2, 0, 1) ** .6
    return T.done(np.stack([a * 170, a * 205, a * 255], 2))


def tex_frostwood(n=1024, seed=50):
    """the table top: a scrubbed board with rings left by mugs and frost grown over it"""
    im = K.tex_board(n, seed, "#b08a5c", "#7a5630").astype(np.float32)
    r = np.random.default_rng(seed)
    for _ in range(7):
        c = (int(r.uniform(60, n - 60)), int(r.uniform(60, n - 60)))
        cv2.circle(im, c, int(r.uniform(28, 40)), (96, 70, 46), 3, cv2.LINE_AA)
    return T.done(_frost_on(im, seed + 1, .30, 7, .7))


def cab_mats(S, words=None, wall=None):
    """the materials of the frozen room and of the things in it. words = lettering that differs from PRINT, wall = the colour of the painted steel
    ("#8ea097" grey-green as built). The first call in a place decides both."""
    _need(S)
    dz_mats(S)
    if "lt_cabwall" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "lt_" + name, fn, *a, **k)
    if wall and wall.lower() != "#8ea097":                         # another paint or other words: pictures of their own, so that two places of one Short do not share them
        S.mat("lt_cabwall", "#ffffff", g("cabwall_" + wall.lstrip("#").lower(), tex_cabwall, 2048, 41, wall.lower()), 2.8, .55, metal=.1, bump=.9)
    else:
        wall = None
        S.mat("lt_cabwall", "#ffffff", g("cabwall", tex_cabwall), 2.8, .55, metal=.1, bump=.9)
    S.mat("lt_cabfloor", "#ffffff", g("cabfloor", tex_cabfloor), 2.8, .8, bump=.7)
    S.mat("lt_rib", _tone(wall, .86) if wall else "#788b84", rough=.5, metal=.2)
    S.mat("lt_flame", "#ffd98a", kind="flat", emit=1.5)             # the flame of a lit lantern
    S.mat("lt_blanket_a", "#ffffff", g("blanket_a", tex_blanket), 1.0, .95)
    S.mat("lt_blanket_b", "#ffffff", g("blanket_b", tex_blanket, 512, 52, "#70747e", ("#2a2c34", "#2a2c34", "#b9b4a4")), 1.0, .95)
    S.mat("lt_ticking", "#ffffff", g("ticking", tex_ticking), .5, .9)
    S.mat("lt_pillow", "#cfc8b6", rough=.95)
    words = {k: v for k, v in (words or {}).items() if PRINT.get(k, None) != v}
    S.mat("lt_print", "#ffffff", T.get(S.texdir, "sign_lt_print" + ("_" + _tag(sorted(words.items())) if words else ""), tex_print, **({"words": words} if words else {})), 1.0, .75)
    S.mat("lt_paper", "#ddd6c2", rough=.9)
    S.mat("lt_port", "#ffffff", T.get(S.texdir, "sign_lt_port", tex_port), 1.0, kind="flat", emit=1.0)
    S.mat("lt_daylight", "#ffffff", T.get(S.texdir, "sign_lt_daylight", tex_daylight), 1.0, kind="flat", emit=1.0)
    S.mat("lt_beam", "#ffffff", T.get(S.texdir, "sign_lt_beam", tex_beam), 1.0, kind="glow", alpha=.30)
    S.mat("lt_tabletop", "#ffffff", g("frostwood", tex_frostwood), 1.2, .7, bump=.5)
    S.mat("lt_enamel", "#e6e3d8", rough=.25)
    S.mat("lt_enamel_b", "#2a3f73", rough=.25)
    S.mat("lt_coffee", "#3a2418", rough=.08)
    S.mat("lt_castiron", "#2c2c33", rough=.5, metal=.5)
    S.mat("lt_brass", "#b48c3c", rough=.3, metal=.8)
    S.mat("lt_leather", "#6e482c", rough=.6)
    S.mat("lt_leather_dk", "#3a2a22", rough=.6)
    S.mat("lt_parka_a", "#80794e", rough=.95)
    S.mat("lt_parka_b", "#35496f", rough=.95)
    S.mat("lt_fur", "#ffffff", g("fur", K.tex_fur, 512, 31, "#b0946a"), .3, .98)
    S.mat("lt_navy", "#1c2c5c", rough=.6)
    S.mat("lt_cig", "#ece8dc", rough=.9)
    S.mat("lt_ash", "#8c8c90", rough=1)
    S.mat("lt_coal", "#18181c", rough=.6)
    S.mat("lt_book_r", "#7a2a26", rough=.8)
    S.mat("lt_book_g", "#2f5040", rough=.8)
    S.mat("lt_book_b", "#2c3c66", rough=.8)
    S.mat("lt_white", "#e4e2da", rough=.6)


# ---------------------------------------------------------------- cabin: the room and what was left in it
CAB_L, CAB_HW, CAB_H, CAB_P = 2.8, 2.1, 2.36, 4.6                 # half length (x), half width (z), height, how square the hull section is
CAB_RIBS = (-2.1, -1.4, -.7, 0.0, .7, 1.4, 2.1)
DOOR_Z, DOOR_W, DOOR_TOP, DOOR_SILL = .52, .78, 2.02, .14
BUNK_AT = (-1.6, 0.0, -1.63)
TABLE_AT = (0.85, 0.0, -0.45)
MAG_AT, MAG_YAW = (-1.86, .575, -1.50), 18.0                      # the part 'magazine' lies on the lower bunk
MAG_HELD = dict(pos=[-1.25, 1.22, -.60], rot=[76, 0, 0])          # in the hands of somebody standing at 'bunk', cover towards the camera


def _hull(t):
    """the room's cross-section: t = 0 the foot of the front wall (+z), pi/2 the crown, pi the foot of the back wall (-z)"""
    c, s_ = np.cos(t), np.sin(t)
    return CAB_HW * np.sign(c) * np.abs(c) ** (2 / CAB_P), CAB_H * np.abs(s_) ** (2 / CAB_P)


def _hull_z(y):
    """how far the side wall stands from the middle at height y"""
    return CAB_HW * (1 - min(max(y, 0) / CAB_H, 1) ** CAB_P) ** (1 / CAB_P)


def _hull_y(z):
    return CAB_H * (1 - min(abs(z) / CAB_HW, 1) ** CAB_P) ** (1 / CAB_P)


def _lean(y):
    """the angle (degrees) by which the back wall leans into the room at height y"""
    return math.degrees(math.atan((_hull_z(y - .05) - _hull_z(y + .05)) / .1))


def _disc(r, seg=24, cell=None, part=.97):
    """a round picture facing +z; cell = which picture of the print sheet it shows"""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    v = [(0, 0, 0)] + [(r * math.cos(q), r * math.sin(q), 0) for q in a]
    uv = np.array([(.5, .5)] + [(.5 + .5 * part * math.cos(q), .5 + .5 * part * math.sin(q)) for q in a])
    if cell:
        (u0, v0), (u1, _), (_, v1), _ = _uv(cell)
        uv = np.stack([u0 + (u1 - u0) * uv[:, 0], v0 + (v1 - v0) * uv[:, 1]], 1)
    return Mesh(v, [[0, 1 + k, 1 + (k + 1) % seg] for k in range(seg)], uv=uv)


def _lay(g, cell, at, w, dp, yaw=0.0, tilt=(0, 0)):
    """a printed sheet lying face up; its lower edge is towards +z before it is turned"""
    g.add(_quad((-w / 2, 0, dp / 2), (w / 2, 0, dp / 2), (w / 2, 0, -dp / 2), (-w / 2, 0, -dp / 2), _uv(cell)), "lt_print", at, (tilt[0], yaw, tilt[1]), shadow=False)


def _hang(g, cell, at, w, h, rot=(0, 0, 0)):
    """a printed sheet standing up, facing +z before it is turned; `at` is the middle of its lower edge"""
    g.add(_quad((-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, h, 0), (-w / 2, h, 0), _uv(cell)), "lt_print", at, rot, shadow=False)


def _tin(g, at, cell, r=.05, h=.105, turn=0.0, cap=True):
    """a tin with its paper label"""
    (u0, v0), (u1, _), (_, v1), _ = _uv(cell)
    n = 20
    a = np.linspace(0, 2 * np.pi, n + 1) + math.radians(turn)
    V = np.array([[(r * math.sin(q), yy, r * math.cos(q)) for q in a] for yy in (.006, h - .006)])
    m = sheet(V)
    m.uv = np.array([[(u0 + (u1 - u0) * k / n, vv) for k in range(n + 1)] for vv in (v0, v1)]).reshape(-1, 2)
    g.add(m, "lt_print", at)
    g.add(cyl(r - .001, h, seg=n), "lt_steel_lt", at)
    g.add(cyl(r + .002, .006, seg=n), "lt_steel_lt", at)
    g.add(cyl(r + .002, .006, seg=n), "lt_steel_lt", (at[0], at[1] + h - .006, at[2]))
    if cap:
        g.add(sphere(1, 8, 4).move(scale=(r * .8, .008, r * .8)), "lt_frost", (at[0], at[1] + h, at[2]), shadow=False)


def _mug(g, at, yaw=0.0, mat="lt_enamel", full=True):
    q = Grp(g.S, g.world(at), g.yaw + yaw)
    q.add(lathe([(.001, 0), (.038, 0), (.043, .005), (.045, .086), (.047, .089), (.041, .089), (.039, .012), (.001, .012)], 16), mat)
    q.add(lathe([(.0455, .083), (.0485, .089), (.045, .093), (.040, .089)], 16), "lt_enamel_b")
    q.add(tube([(.044, .072, 0), (.070, .068, 0), (.077, .044, 0), (.064, .022, 0), (.044, .018, 0)], .006, 6), mat)
    if full:
        q.add(cyl(.0395, .052, seg=14), "lt_coffee", (0, .012, 0))                    # the coffee froze where it stood
        q.add(sphere(1, 7, 4).move(scale=(.022, .006, .016)), "lt_frost", (.008, .064, -.006), shadow=False)
    rime(q, [(.046 * math.cos(a), .091, .046 * math.sin(a)) for a in np.linspace(0, 6.28, 14)[:-1]], 3, (.004, .010))


def _open_mag(g, cell, at, yaw=0.0, w=.52, dp=.34, lift=.012):
    """an open magazine: the two pages rise from the fold and from the outer edges"""
    us = np.linspace(-1, 1, 15)
    (u0, v0), (u1, _), (_, v1), _ = _uv(cell)
    V = np.array([[(u * w / 2, .007 + lift * math.sin(math.pi * abs(u)) ** .7 * (1 - .3 * abs(u)), zz) for u in us] for zz in (dp / 2, -dp / 2)])
    m = sheet(V)
    m.uv = np.array([[(u0 + (u1 - u0) * (u + 1) / 2, vv) for u in us] for vv in (v0, v1)]).reshape(-1, 2)
    g.add(m, "lt_print", at, (0, yaw, 0), shadow=False)
    g.add(box(w - .01, .007, dp - .008, .002), "lt_paper", at, (0, yaw, 0))


def _closed_mag(g, cover="cov0", back="back", w=.26, dp=.34, th=.011):
    """a magazine lying on its back, cover up, its middle at the group's zero"""
    g.add(box(w, th, dp, .002), "lt_paper")
    g.add(_quad((-w / 2, th + .0012, dp / 2), (w / 2, th + .0012, dp / 2), (w / 2, th + .0012, -dp / 2), (-w / 2, th + .0012, -dp / 2), _uv(cover)), "lt_print", shadow=False)
    g.add(_quad((w / 2, -.0012, dp / 2), (-w / 2, -.0012, dp / 2), (-w / 2, -.0012, -dp / 2), (w / 2, -.0012, -dp / 2), _uv(back)), "lt_print", shadow=False)


def _blanket(g, x0, x1, top, zb, zf, drop, mat, seed=1, wr=.014, roll=0.0):
    """a wool blanket on a mattress (the bunk's own metres): from x0 to x1, from the wall side zb over the front edge zf and `drop` down the side; roll = a turned-back edge at x0"""
    span = zf - zb
    ss = np.r_[np.linspace(0, span, 14), span + np.linspace(.035, drop, 7)]
    xs = np.linspace(x0, x1, 34)
    V, uv = np.zeros((len(xs), len(ss), 3)), np.zeros((len(xs), len(ss), 2))
    for i, x in enumerate(xs):
        for j, s_ in enumerate(ss):
            w = wr * (math.sin(x * 9 + s_ * 6 + seed) + .6 * math.sin(x * 23 - s_ * 11 + 2 * seed)) + .014 * (float(_vn(x * 6, s_ * 6, seed)) - .5)
            if s_ <= span:
                p = (x, top + .012 + abs(w) + roll * math.exp(-((x - x0) / .07) ** 2), zb + s_)
            else:
                dd = s_ - span
                p = (x, top - dd + .012, zf + .03 + .6 * w + .022 * math.sin(x * 14 + seed) * min(dd / .1, 1))
            V[i, j], uv[i, j] = p, ((x - x0) / (x1 - x0), s_ / ss[-1])
    m = sheet(V)
    m.uv = uv.reshape(-1, 2)
    g.add(_both(m), mat)


def _cab_shell(S, drift=True):
    """floor, the hull wall that curves over into the roof, ribs, the two end walls with the open door, the daylight outside it; drift = snow blown in over the sill"""
    g = Grp(S)
    t = np.linspace(0, np.pi, 81)
    z, y = _hull(t)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(z), np.diff(y)))]
    xs = np.linspace(-CAB_L, CAB_L, 17)
    m = sheet(np.array([[(x, y[j], z[j]) for j in range(len(t))] for x in xs]))
    m.uv = np.array([[(x, arc[j]) for j in range(len(t))] for x in xs]).reshape(-1, 2)
    S.add(m, "lt_cabwall", shadow=False)
    fl = sheet(np.array([[(x, 0, zz) for x in np.linspace(-CAB_L, CAB_L, 9)] for zz in np.linspace(-CAB_HW, CAB_HW, 7)]), flip=True)
    fl.uv = fl.v[:, [0, 2]].copy()
    S.add(fl, "lt_cabfloor")
    tz, ty = np.gradient(z), np.gradient(y)
    ln = np.hypot(tz, ty)
    nz, ny = -ty / ln, tz / ln                                      # into the room
    for x0 in CAB_RIBS:                                           # ribs: a channel 6 cm wide standing 7 cm into the room
        sec = [(x0 - .03, 0), (x0 - .03, .07), (x0 + .03, .07), (x0 + .03, 0)]
        S.add(sheet(np.array([[(sx, y[j] + ny[j] * dd, z[j] + nz[j] * dd) for sx, dd in sec] for j in range(len(t))]), flip=True), "lt_rib", shadow=False)
    for yy in (.52, 1.16):                                        # stringers along both walls
        for sg in (-1, 1):
            S.add(box(2 * CAB_L, .045, .03, .004), "lt_rib", (0, yy, sg * (_hull_z(yy) - .015)), shadow=False)
    rv = [(x0 + sx * .045, y[j], z[j] + .004 * nz[j]) for x0 in CAB_RIBS for sx in (-1, 1) for j in range(2, len(t) - 2, 2)]
    S.add(many(sphere(1, 6, 3), [((p[0], p[1] + .003 * 0, p[2]), (0, 0, 0), .011) for p in rv]), "lt_rib", shadow=False)
    for side in (-1, 1):                                          # the end walls
        zs = sorted(set(np.round(np.r_[np.linspace(-CAB_HW, CAB_HW, 31), [DOOR_Z - DOOR_W / 2, DOOR_Z + DOOR_W / 2]], 4)))
        ys = [0, DOOR_SILL, .7, 1.3, DOOR_TOP, 2.4]
        V = np.array([[(side * CAB_L, min(yy, _hull_y(zz)), zz) for yy in ys] for zz in zs])
        w = sheet(V, flip=side > 0)
        w.uv = w.v[:, [2, 1]].copy()
        if side < 0:
            c = w.v[w.i].mean(1)
            w = Mesh(w.v, w.i[~((np.abs(c[:, 2] - DOOR_Z) < DOOR_W / 2) & (c[:, 1] > DOOR_SILL) & (c[:, 1] < DOOR_TOP))], w.n, w.uv)
        S.add(w, "lt_cabwall", shadow=False)
    for zz in (-1.2, .45):                                        # stiffeners on the right end wall
        S.add(box(.06, _hull_y(zz) - .02, .05, .004), "lt_rib", (CAB_L - .03, 0, zz), shadow=False)
    # the door in the left end wall: frame, sill, the bright pit outside
    xa = -CAB_L
    z0, z1 = DOOR_Z - DOOR_W / 2, DOOR_Z + DOOR_W / 2
    fr = [((xa + .012, DOOR_SILL, z0 - .08), (xa + .012, DOOR_SILL, z0), (xa + .012, DOOR_TOP, z0), (xa + .012, DOOR_TOP, z0 - .08)),
          ((xa + .012, DOOR_SILL, z1), (xa + .012, DOOR_SILL, z1 + .08), (xa + .012, DOOR_TOP, z1 + .08), (xa + .012, DOOR_TOP, z1)),
          ((xa + .012, DOOR_TOP, z0 - .08), (xa + .012, DOOR_TOP, z1 + .08), (xa + .012, DOOR_TOP + .08, z1 + .08), (xa + .012, DOOR_TOP + .08, z0 - .08))]
    for a, b, c, d_ in fr:
        S.add(_quad(a, b, c, d_).outward((xa - 1, 1, DOOR_Z)), "lt_steel", shadow=False)
    for (a, b, c, d_), away in ((((xa - .14, DOOR_SILL, z0), (xa, DOOR_SILL, z0), (xa, DOOR_TOP, z0), (xa - .14, DOOR_TOP, z0)), (xa, 1, z0 - 1)),
                                (((xa - .14, DOOR_SILL, z1), (xa, DOOR_SILL, z1), (xa, DOOR_TOP, z1), (xa - .14, DOOR_TOP, z1)), (xa, 1, z1 + 1)),
                                (((xa - .14, DOOR_TOP, z0), (xa, DOOR_TOP, z0), (xa, DOOR_TOP, z1), (xa - .14, DOOR_TOP, z1)), (xa, DOOR_TOP + 1, DOOR_Z))):     # the thickness of the wall in the opening
        S.add(_quad(a, b, c, d_).outward(away), "lt_steel", shadow=False)
    S.add(box(.14, DOOR_SILL, DOOR_W + .16, .01), "lt_steel", (xa + .02, 0, DOOR_Z))
    bolts = [(xa + .016, yy, zz) for zz in (z0 - .04, z1 + .04) for yy in np.arange(DOOR_SILL + .1, DOOR_TOP, .16)] + [(xa + .016, DOOR_TOP + .04, zz) for zz in np.arange(z0, z1 + .01, .13)]
    S.add(many(sphere(1, 6, 3), [(p, (0, 0, 0), .012) for p in bolts]), "lt_steel_lt", shadow=False)
    S.add(_quad((xa - .45, -.3, z1 + .5), (xa - .45, -.3, z0 - .5), (xa - .45, 2.5, z0 - .5), (xa - .45, 2.5, z1 + .5)).outward((xa - 2, 1, DOOR_Z)), "lt_daylight", shadow=False)
    S.add(_quad((xa + .05, .012, z0 + .02), (xa + .05, .012, z1 - .02), (xa + 2.5, .012, z1 + .55), (xa + 2.5, .012, z0 - .35), ((0, 0), (0, 1), (1, 1), (1, 0))).outward((0, -3, 0)), "lt_beam", shadow=False)
    icicles(g, (xa + .03, DOOR_TOP, z0), (xa + .03, DOOR_TOP, z1), 13, 4, (.06, .30))
    # snow has blown in through the door: over the sill, along the wall, a drift in the corner by the front wall
    xs, zs = np.arange(xa - .3, -.9, .07), np.arange(-.5, CAB_HW + .001, .07)
    X, Z = np.meshgrid(xs, zs)
    lane = np.exp(-((Z - DOOR_Z) / .42) ** 2)                      # where boots have trodden it away
    hs = .22 * np.exp(-((X - xa) / .20) ** 2) * (1 - .55 * lane * _ss((X - xa - .25) / .5))
    hs = hs * (1 - _ss((Z - DOOR_Z - .30) / .35))                  # nothing in the corner nearest the camera: it stood as a blank white shape in front of people
    hs = hs * (.8 + .4 * _vn(X / .3, Z / .3, 71)) * _ss((Z + .45) / .4) - .012
    hs = np.where((X < xa) & (np.abs(Z - DOOR_Z) > DOOR_W / 2), -.02, hs)
    hs = np.minimum(hs, np.vectorize(_hull_y)(Z) - .05)
    dm = sheet(np.stack([X, hs, Z], 2), flip=True)
    dm.uv = dm.v[:, [0, 2]].copy()
    if drift:
        S.add(dm, "snow_soft")
    S.lamp((xa + .5, 1.25, DOOR_Z), "#cfe2ff", 4.5, 5.5, ("indoor", "cabinlamp"))
    return z, y, nz, ny


def porthole(S, at=(0, 0, 0), yaw=0.0, lean=0.0, seed=1, light=True, looks=("indoor", "cabinlamp")):
    """a round brass window 0.46 m across with snow packed against the glass from outside, so that the daylight comes through it blue. `at` = its middle
    on the wall; it looks towards +z before yaw turns it, lean (degrees) tips it to lie on a wall that curves in. Icicles and a little snow on its lower rim,
    frost round it. light = it throws a cold blue glow 2.4 m into the room in the given looks."""
    cab_mats(S)
    si, sr = seed if isinstance(seed, (tuple, list)) else (seed, seed + 20)
    g = Grp(S, at, yaw)
    tl = (lean, 0, 0)
    g.add(lathe([(.165, 0), (.172, .026), (.215, .034), (.232, .018), (.232, 0)], 26).move(rot=(90, 0, 0)).move(rot=tl), "lt_brass")
    g.add(_disc(.168).move((0, 0, .008)).move(rot=tl), "lt_port", shadow=False)
    g.add(many(sphere(1, 6, 4), [((.203 * math.cos(a), .203 * math.sin(a), .032), (0, 0, 0), .012) for a in np.linspace(0, 6.28, 13)[:-1]]).move(rot=tl), "lt_brass", shadow=False)
    g.add(tube([(-.17, 0, .026), (.17, 0, .026)], .006, 5).move(rot=tl), "lt_brass", shadow=False)
    g.add(tube([(0, -.17, .026), (0, .17, .026)], .006, 5).move(rot=tl), "lt_brass", shadow=False)
    icicles(g, (-.17, -.15, .03), (.17, -.15, .03), 6, si, (.05, .18))
    g.add(sphere(1, 9, 5).move(scale=(.13, .035, .03)), "snow_soft", (0, -.155, .03), shadow=False)
    rime(g, [(.225 * math.cos(a), .225 * math.sin(a), .03) for a in np.linspace(0, 6.28, 22)[:-1]], sr, (.008, .02))
    if light:
        S.lamp(g.world((0, 0, .3)), "#5fa8ff", 1.2, 2.4, tuple(looks))


def _porthole(S, x, y, side=-1):
    """a round window in the hull wall (side -1 back wall, +1 front wall)"""
    porthole(S, (x, y, side * (_hull_z(y) - .012)), 0 if side < 0 else 180, _lean(y), (int(x * 10 + 30), int(x * 7 + 50)))


def bunks(S, at=(0, 0, 0), yaw=0.0, magazine=None):
    """two bunks one above the other, 2.05 m long, 0.9 m deep and 1.65 m high, the long side along x, their back (-z) against a wall: iron frame,
    striped mattresses, pillows at the -x end, a blanket thrown back on the lower bunk and one spread on the upper, a board to keep the upper sleeper in,
    a ladder at the +x end, a trunk underneath, a towel, a wool cap, icicles and frost. The lower mattress top is 0.56 m above the floor, the upper 1.36 m.
    magazine = the name of a moving part: a closed magazine lying on the lower bunk, for a hand to lift.
    Returns key points in world metres: lower and upper (middle of each mattress top), stand (in front of the bunks), magazine."""
    cab_mats(S)
    g = Grp(S, at, yaw)
    hx, hz = .98, .40
    g.add(_join([tube([(sx * hx, 0, sz * hz), (sx * hx, 1.54, sz * hz)], .022, 8) for sx in (-1, 1) for sz in (-1, 1)]), "lt_iron")
    g.add(many(sphere(1, 8, 5), [((sx * hx, 1.55, sz * hz), (0, 0, 0), .03) for sx in (-1, 1) for sz in (-1, 1)]), "lt_brass")
    for k, y0 in enumerate((.36, 1.16)):
        g.add(_join([box(2 * hx, .09, .03, .005).move((0, y0, sz * hz)) for sz in (-1, 1)] + [box(.03, .09, 2 * hz, .005).move((sx * hx, y0, 0)) for sx in (-1, 1)]), "lt_iron")
        g.add(box(2 * hx - .04, .02, 2 * hz - .04), "lt_wood", (0, y0 + .05, 0))
        g.add(box(2 * hx - .08, .13, 2 * hz - .06, .045), "lt_ticking", (0, y0 + .07, 0))
        g.add(sphere(1, 14, 8).move(scale=(.25, .075, .17)), "lt_pillow", (-.66, y0 + .245, -.08 + .05 * k), (0, 8 - 14 * k, 4))
        g.add(tube([(-hx, y0 + .32, -hz), (-hx, y0 + .32, hz)], .014, 6), "lt_iron")
        g.add(tube([(hx, y0 + .32, -hz), (hx, y0 + .32, hz)], .014, 6), "lt_iron")
    top0, top1 = .56, 1.36
    _blanket(g, .02, .93, top0, -.36, .37, .26, "lt_blanket_a", 3, .016, .035)          # thrown back on the lower bunk
    _blanket(g, -.30, .93, top1, -.36, .37, .30, "lt_blanket_b", 5, .009)
    for k in range(3):                                            # a second blanket folded at the foot of the upper bunk
        g.add(box(.42, .035, .52, .016), "lt_blanket_a", (.62, top1 + .03 + k * .036, -.04), (0, 3 - 2 * k, 0))
    g.add(box(1.25, .15, .02, .006), "lt_wood", (-.2, top1 - .06, hz + .02))
    g.add(_join([box(.035, 1.5, .03, .005).move((x, 0, hz + .035)) for x in (.60, .90)] + [tube([(.60, yy, hz + .035), (.90, yy, hz + .035)], .013, 6) for yy in (.28, .56, .84, 1.12)]), "lt_wood")
    # under the lower bunk: a trunk with straps
    g.add(box(.78, .25, .42, .012), "lt_leather", (-.35, .02, .08), (0, 4, 0))
    g.add(_join([box(.045, .262, .43, .004).move((-.35 + q, .017, .08), (0, 4, 0)) for q in (-.22, .22)]), "lt_leather_dk")
    g.add(box(.09, .05, .012, .003), "lt_brass", (-.35, .16, .298), (0, 4, 0))
    g.add(many(sphere(1, 6, 4), [((-.35 + sx * .37, .02 + yy, .08 + sz * .205), (0, 0, 0), .018) for sx in (-1, 1) for yy in (.01, .24) for sz in (-1, 1)]), "lt_brass")
    # a towel over the foot rail, a wool cap on the post
    us = np.linspace(-.24, .24, 9)
    g.add(_both(sheet(np.array([[(hx + .024 * math.tanh(u / .02) + .004 * math.sin(k * 3 + j), .70 - abs(u) - .01 * math.sin(j * 2.1), -.25 + j * .045 + .01 * math.sin(u * 30)) for j in range(8)] for k, u in enumerate(us)]))), "lt_white")
    g.add(sphere(1, 10, 6).move(scale=(.07, .06, .07)), "lt_book_r", (-hx, 1.59, hz))
    icicles(g, (-hx + .1, 1.16, hz + .015), (hx - .1, 1.16, hz + .015), 22, 8, (.04, .20), .8)
    icicles(g, (-hx + .1, .36, hz + .015), (hx - .6, .36, hz + .015), 9, 9, (.03, .12), .7)
    rime(g, [(x, 1.255, hz + .02 * float(np.sin(x * 40))) for x in np.linspace(-hx, hx, 60)], 11, (.008, .022))
    rime(g, [(x, top0 + .03, z_) for x, z_ in np.random.default_rng(12).uniform((-.95, -.36), (0.0, .36), (60, 2))], 12, (.006, .016))
    kp = dict(lower=g.world((0, .56, 0)), upper=g.world((0, 1.36, 0)), stand=g.world((.35, 0, .93)), magazine=g.world((-.26, .575, .13)))
    if magazine:                                                  # the magazine somebody was reading: its own part
        _closed_mag(Grp(S, kp["magazine"], yaw + MAG_YAW, node=magazine), "cov0", "back")
    return kp


def _stool(g, at, yaw=0.0):
    q = Grp(g.S, g.world(at), g.yaw + yaw) if not g.node else g
    q.add(lathe([(.001, .44), (.155, .44), (.17, .452), (.17, .472), (.15, .482), (.001, .482)], 20), "lt_wood")
    q.add(_join([tube([(sx * .10, .44, sz * .10), (sx * .17, 0, sz * .17)], .015, 6) for sx in (-1, 1) for sz in (-1, 1)]), "lt_iron")
    q.add(tube([(.135, .19, .135), (-.135, .19, .135), (-.135, .19, -.135), (.135, .19, -.135), (.135, .19, .135)], .010, 5), "lt_iron")
    q.add(sphere(1, 9, 5).move(scale=(.11, .012, .09)), "lt_frost", (.02, .482, .01), shadow=False)


def _lantern(g, at, yaw=0.0, lit=False, looks=()):
    """a storm lantern, long gone out; lit = a flame burns in it and it throws warm light round itself in the given looks"""
    q = Grp(g.S, g.world(at), g.yaw + yaw)
    if lit:
        q.add(lathe([(.001, .078), (.011, .088), (.015, .112), (.008, .150), (.001, .178)], 8), "lt_flame", shadow=False)
        g.S.lamp(q.world((0, .13, 0)), "#ffb866", 5.0, 4.5, tuple(looks))
    q.add(lathe([(.001, 0), (.062, 0), (.068, .012), (.066, .05), (.045, .062), (.001, .062)], 16), "lt_enamel_b")
    q.add(cyl(.03, .028, seg=12), "lt_brass", (0, .062, 0))
    q.add(lathe([(.032, .09), (.05, .12), (.054, .16), (.04, .21), (.03, .225)], 14), "lt_glass", shadow=False)
    q.add(lathe([(.032, .225), (.046, .235), (.04, .26), (.02, .276), (.001, .28)], 14), "lt_enamel_b")
    for sx in (-1, 1):
        q.add(tube([(sx * .062, .03, 0), (sx * .066, .13, 0), (sx * .062, .21, 0), (sx * .036, .245, 0)], .005, 5), "lt_steel")
    q.add(tube([(-.064, .20, 0), (-.066, .30, 0), (0, .355, 0), (.066, .30, 0), (.064, .20, 0)], .004, 5), "lt_steel")
    q.add(tube([(.03, .075, 0), (.085, .075, 0)], .004, 4), "lt_brass")
    q.add(sphere(1, 8, 4).move(scale=(.03, .008, .03)), "lt_frost", (0, .28, 0), shadow=False)


LAMP_LOOKS = ("indoor", "cabinlamp", "night", "dusk", "firenight", "tent", "shop", "stormy")      # the looks a lit lantern shines in


def table(S, at=(0, 0, 0), yaw=0.0, things=True, stools=("stool_r", "stool_l"), lit=False, looks=LAMP_LOOKS):
    """a table 1.10 x 0.68 m and 0.75 m high, its long side along x: a scrubbed board with a steel edge on iron legs, a drawer, frost on the top and
    small icicles under its edge. things = what was left on it: two open magazines and two closed ones, two mugs of frozen coffee, a storm lantern,
    an ashtray with stubs, a pack of cigarettes, matches, a hand of cards with the pack, a pencil, a typed sheet. lit = the lantern burns (see lantern()).
    stools = the names of the two stools beside it; each is a moving part, so it can be pushed aside or hidden. () = no stools.
    Returns key points in world metres: top (middle of the table top), stand (where a person stands at its long side), lantern."""
    cab_mats(S)
    g = Grp(S, at, yaw)
    w, dp, h = 1.10, .68, .75
    g.add(box(w, .03, dp, .006), "lt_tabletop", (0, h - .03, 0))
    g.add(_join([box(w + .012, .036, .008).move((0, h - .034, sz * (dp / 2 + .004))) for sz in (-1, 1)] + [box(.008, .036, dp + .012).move((sx * (w / 2 + .004), h - .034, 0)) for sx in (-1, 1)]), "lt_steel_lt")
    g.add(_join([tube([(sx * .49, 0, sz * .28), (sx * .49, h - .03, sz * .28)], .019, 8) for sx in (-1, 1) for sz in (-1, 1)] +
                [tube([(sx * .49, .16, -.28), (sx * .49, .16, .28)], .012, 6) for sx in (-1, 1)] + [tube([(-.49, .16, 0), (.49, .16, 0)], .012, 6)] +
                [tube([(sx * .49, h - .06, sz * .28), (sx * .30, h - .04, sz * .28), (sx * .49, h - .26, sz * .28)], .008, 5) for sx in (-1, 1) for sz in (-1, 1)]), "lt_iron")
    g.add(box(.42, .09, .02, .004), "lt_wood", (-.1, h - .13, dp / 2 - .03))
    g.add(sphere(.014, 8, 5), "lt_brass", (-.1, h - .085, dp / 2 - .012))
    if things:
        _table_things(S, g, h, lit, looks)
    # frost: crumbs of it on the top, a fringe of small icicles under the edge
    g.add(many(sphere(1, 6, 3), [((x, h + .002, z_), (0, 0, 0), (q, q * .35, q)) for x, z_, q in np.random.default_rng(9).uniform((-.54, -.33, .006), (.54, .33, .016), (70, 3))]), "lt_frost", shadow=False)
    icicles(g, (-.54, h - .034, dp / 2 + .006), (.54, h - .034, dp / 2 + .006), 20, 5, (.02, .09), .5)
    icicles(g, (w / 2 + .006, h - .034, -.3), (w / 2 + .006, h - .034, .3), 9, 6, (.02, .08), .5)
    for nm, p, a in zip(tuple(stools), ((.78, 0, .04), (-.52, 0, .52)), (20, 0)):
        _stool(Grp(S, g.world(p), g.yaw, node=nm), (0, 0, 0), a)
    return dict(top=g.world((0, h, 0)), stand=g.world((0, 0, -.82)), lantern=g.world((-.03, h, -.245)))


def _table_things(S, g, h, lit=False, looks=()):
    """what was left on the table (g = the table's group, h = the height of its top)"""
    _open_mag(g, "spread0", (-.27, h, .11), 7)
    _open_mag(g, "spread1", (.31, h, -.14), -13)
    c = Grp(S, g.world((.42, h + .016, -.20)), g.yaw + 24)
    _closed_mag(c, "cov1", "back")
    c2 = Grp(S, g.world((-.33, h + .0005, -.215)), g.yaw - 4)
    _closed_mag(c2, "cov2", "back", .2, .26)
    _mug(g, (-.455, h, .01 - .25 + .03), 200)
    _mug(g, (.49, h, .14), 40)
    _lantern(g, (-.03, h, -.245), 20, lit, looks)
    # the ashtray, with what they smoked
    g.add(lathe([(.001, .005), (.055, .005), (.07, .022), (.078, .022), (.062, 0), (.001, 0)], 18), "lt_steel_lt", (.03, h, .03))
    r = np.random.default_rng(7)
    for k in range(5):
        a = r.uniform(0, 6.28)
        g.add(cyl(.004, r.uniform(.018, .034), seg=6).move(rot=(90, math.degrees(a), 0)), "lt_cig", (.03 + .022 * math.cos(a * 2), h + .011, .03 + .022 * math.sin(a * 3)))
    g.add(sphere(1, 7, 4).move(scale=(.03, .006, .026)), "lt_ash", (.032, h + .008, .03), shadow=False)
    g.add(cyl(.004, .068, seg=6).move(rot=(90, 62, 0)), "lt_cig", (.105, h + .024, .0))          # one left lying on the rim
    # the pack, loose cigarettes, matches
    pk = Grp(S, g.world((.02, h, .245)), g.yaw + 28)
    pk.add(box(.056, .022, .086, .003), "lt_navy")
    _lay(pk, "pack", (0, .0232, 0), .056, .086)
    for k, (dx, dz, a) in enumerate(((.07, .02, 70), (.085, -.03, 52))):
        pk.add(cyl(.004, .07, seg=6).move(rot=(90, a, 0)), "lt_cig", (dx, .004, dz))
    mb = Grp(S, g.world((-.03, h, .155)), g.yaw - 35)
    mb.add(box(.052, .016, .036, .002), "lt_wood")
    _lay(mb, "match", (0, .0166, 0), .052, .036)
    g.add(cyl(.0012, .042, seg=4).move(rot=(90, 20, 0)), "lt_wood", (-.07, h + .002, .19))
    # cards: a hand laid down in a fan, the pack, a few played
    for k in range(5):
        a = -34 + k * 17
        _lay(g, "c%d" % k, (.20 + .035 * math.sin(math.radians(a)) + k * .004, h + .0012 + k * .0009, .235 - .03 * math.cos(math.radians(a))), .063, .089, -a)
    dk = Grp(S, g.world((.375, h, .25)), g.yaw - 12)
    dk.add(box(.064, .017, .09, .002), "lt_paper")
    _lay(dk, "cback", (0, .0178, 0), .063, .089)
    _lay(g, "cback", (.46, h + .0012, .285), .063, .089, 33)
    _lay(g, "c5", (.30, h + .0012, .09), .063, .089, 71)
    _lay(g, "c6", (.245, h + .0021, .075), .063, .089, 12)
    _lay(g, "c7", (-.50, h + .0012, .29), .063, .089, -20)
    g.add(cyl(.0042, .15, seg=6).move(rot=(90, 80, 0)), "lt_bamboo", (-.12, h + .0044, .30))      # a pencil
    _lay(g, "note", (.07, h + .001, -.27), .15, .2, -8)


STOVE_AT, STOVE_YAW = (2.26, 0, -1.46), 35.0


def stove(S, at=(0, 0, 0), yaw=0.0, pipe=2.3):
    """a round cast-iron stove 0.72 m high and 0.45 m across on a steel floor plate, its door towards +z: a blue kettle on top, a stove pipe going straight
    up to the height `pipe` (give the height of the ceiling there) with an icicle collar, a bucket of coal beside it and a poker leaning on it; all frosted, cold"""
    cab_mats(S)
    g = Grp(S, at, yaw)
    g.add(box(.62, .016, .62, .004), "lt_steel")
    g.add(_join([tube([(.14 * math.cos(a), .12, .14 * math.sin(a)), (.21 * math.cos(a), .016, .21 * math.sin(a))], .018, 6) for a in (.5, 2.6, 4.7)]), "lt_castiron")
    g.add(lathe([(.001, .10), (.19, .10), (.215, .14), (.226, .30), (.226, .52), (.21, .60), (.172, .66), (.172, .69), (.202, .70), (.202, .722), (.001, .722)], 24), "lt_castiron")
    g.add(_join([lathe([(.228, yy), (.236, yy + .012), (.228, yy + .024)], 24) for yy in (.16, .50)]), "lt_castiron")
    g.add(box(.17, .17, .022, .006), "lt_castiron", (0, .30, .222))
    g.add(_join([box(.11, .016, .006).move((0, .33 + k * .036, .236)) for k in range(3)]), "lt_coal")
    g.add(box(.035, .012, .03, .003), "lt_steel_lt", (.105, .385, .236))
    g.add(_join([cyl(.009, .05, seg=6).move((-.09, .30 + k * .11, .228)) for k in range(2)]), "lt_steel")
    g.add(box(.13, .06, .02, .005), "lt_castiron", (0, .16, .224))
    g.add(_zc(.022, .012, 10), "lt_steel_lt", (0, .19, .24))
    # the kettle
    k = Grp(S, g.world((.03, .722, .02)), g.yaw + 25)
    k.add(lathe([(.001, 0), (.086, 0), (.102, .02), (.106, .07), (.082, .118), (.04, .134), (.001, .134)], 18), "lt_enamel_b")
    k.add(sphere(.016, 8, 5), "lt_castiron", (0, .142, 0))
    k.add(tube([(.09, .06, 0), (.15, .10, 0), (.175, .135, 0)], [.018, .013, .010], 7), "lt_enamel_b")
    k.add(tube([(-.07, .12, 0), (-.06, .20, 0), (0, .225, 0), (.06, .20, 0), (.07, .12, 0)], .006, 5), "lt_castiron")
    k.add(sphere(1, 8, 4).move(scale=(.07, .012, .07)), "lt_frost", (0, .134, 0), shadow=False)
    # the pipe goes straight up through the roof
    px, pz = -.02, -.13
    top = float(pipe)
    g.add(cyl(.056, top - .70, seg=14), "lt_castiron", (px, .70, pz))
    g.add(_join([lathe([(.057, yy), (.064, yy + .012), (.057, yy + .024)], 14).move((px, 0, pz)) for yy in np.arange(1.0, top - .1, .42)]), "lt_castiron")
    g.add(lathe([(.058, 0), (.13, .006), (.13, .02), (.058, .03)], 16), "lt_steel", (px, top - .03, pz))
    g.add(tube([(px + .056, 1.28, pz), (px + .13, 1.28, pz)], .006, 5), "lt_steel_lt")
    g.add(sphere(.014, 6, 4), "lt_brass", (px + .135, 1.28, pz))
    icicles(g, (px - .1, top - .03, pz + .08), (px + .1, top - .03, pz + .08), 7, 14, (.08, .30))
    rime(g, [(.2 * math.cos(a), .724, .2 * math.sin(a)) for a in np.linspace(0, 6.28, 26)[:-1]], 15, (.008, .02))
    # the bucket of coal and the poker
    b = Grp(S, g.world((-.50, 0, .16)), g.yaw - 35)
    b.add(lathe([(.001, .012), (.105, .012), (.14, .26), (.146, .26), (.11, 0), (.001, 0)], 16), "lt_steel")
    b.add(tube([(-.14, .25, 0), (-.12, .36, 0), (0, .40, 0), (.12, .36, 0), (.14, .25, 0)], .005, 5), "lt_iron")
    rr = np.random.default_rng(3)
    b.add(_join([box(q, q * .7, q * .9, .004, False).move((rr.uniform(-.07, .07), .2 + rr.uniform(0, .05), rr.uniform(-.07, .07)), tuple(rr.uniform(0, 90, 3))) for q in rr.uniform(.03, .06, 22)]), "lt_coal")
    b.add(sphere(1, 8, 4).move(scale=(.09, .015, .08)), "lt_frost", (.01, .262, 0), shadow=False)
    g.add(tube([(.36, .01, .26), (.30, .62, .08)], .007, 5), "lt_iron")
    g.add(tube([(.30, .62, .08), (.27, .66, .06), (.30, .70, .08)], .007, 5), "lt_iron")


def shelf(S, at=(0, 0, 0), yaw=0.0, row=0):
    """a wall shelf 0.64 m wide and 0.20 m deep on two iron brackets with a brass rail along its front; `at` = the middle of the board, the wall is behind it (-z).
    row 0 carries five tins with their labels and a wooden box, row 1 three tins, a jar and three books. Icicles under its front edge, frost on the rail."""
    cab_mats(S)
    g = Grp(S, at, yaw)
    k = int(row) % 2
    g.add(box(.64, .022, .20, .004), "lt_wood")
    g.add(_join([box(.02, .15, .02, .003).move((sx * .28, -.15, -.08)) for sx in (-1, 1)] + [tube([(sx * .28, -.14, -.08), (sx * .28, -.005, .08)], .007, 4) for sx in (-1, 1)]), "lt_iron")
    g.add(tube([(-.32, .055, .095), (.32, .055, .095)], .006, 5), "lt_brass")
    g.add(_join([tube([(x, .022, .095), (x, .055, .095)], .005, 4) for x in (-.31, 0, .31)]), "lt_brass")
    if k == 0:
        for j, (x, c, tn) in enumerate(((-.24, "t0", 10), (-.125, "t1", -50), (-.01, "t3", 200), (.105, "t6", 30))):
            _tin(g, (x, .022, -.01 + .012 * (j % 2)), c, .05, .105, tn)
        _tin(g, (-.19, .127, -.01), "t7", .05, .105, 150)
        g.add(box(.15, .11, .10, .004), "lt_wood", (.235, .022, -.01), (0, -6, 0))
        _hang(g, "match", (.235, .05, .0415), .13, .07, (0, -6, 0))
    else:
        for j, (x, c, tn) in enumerate(((-.25, "t4", 80), (-.13, "t5", -20), (-.01, "t2", 250))):
            _tin(g, (x, .022, -.0), c, .052, .12 if j == 0 else .105, tn)
        g.add(lathe([(.001, 0), (.04, 0), (.044, .01), (.044, .11), (.034, .125), (.034, .14)], 14), "lt_glass", (.10, .022, -.01), shadow=False)
        g.add(cyl(.036, .016, seg=12), "lt_brass", (.10, .162, -.01))
        g.add(cyl(.038, .07, seg=12), "lt_wood", (.10, .026, -.01))
        for j, (m, hh, th) in enumerate((("lt_book_r", .19, .035), ("lt_book_g", .17, .028), ("lt_book_b", .2, .04))):
            g.add(box(th, hh, .13, .003), m, (.185 + j * .042, .022, -.02), (0, 0, -4 - 5 * j if j == 2 else 0))
    icicles(g, (-.31, -.002, .10), (.31, -.002, .10), 12, 20 + k, (.03, .14), .6)
    rime(g, [(x, .06, .095) for x in np.linspace(-.3, .3, 30)], 30 + k, (.006, .016))


def _cab_shelves(S):
    """two shelves of stores on the back wall beside the stove"""
    for k, yy in enumerate((1.10, 1.52)):
        shelf(S, (1.74, yy, -_hull_z(yy + .1) + .0 + .10), 0, k)


def _parka(g, at, mat, seed=1):
    """a fur-edged parka hanging on its hook (it faces +z before turning)"""
    q = Grp(g.S, g.world(at), g.yaw)
    r = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    ph = r.uniform(0, 6, 3)
    rings = []
    for yy, w, dd, fold in ((-.03, .05, .035, 0), (-.09, .19, .06, .1), (-.16, .25, .085, .3), (-.42, .245, .095, .7), (-.74, .26, .105, 1.0), (-.98, .285, .115, 1.3), (-1.0, .27, .10, 1.3)):
        f = 1 + .05 * fold * np.sin(5 * th + ph[0]) + .03 * fold * np.sin(9 * th + ph[1])
        rings.append(np.stack([w * np.cos(th) * f, np.full_like(th, yy), dd * np.sin(th) * f + .11], 1))
    q.add(loft(rings).outward((0, -.5, .11)), mat)
    q.add(loft([np.stack([(w + .012) * np.cos(th), np.full_like(th, yy), (dd + .012) * np.sin(th) + .11], 1) for yy, w, dd in ((-.95, .28, .112), (-1.02, .285, .115))]).outward((0, -.98, .11)), "lt_fur")
    for sx in (-1, 1):
        q.add(tube([(sx * .23, -.13, .11), (sx * .29, -.42, .12), (sx * .315, -.74, .13)], [.065, .06, .058], 9), mat)
        q.add(cyl(.066, .06, seg=10), "lt_fur", (sx * .318, -.79, .13))
    q.add(sphere(1, 12, 8).move(scale=(.13, .15, .10)), mat, (0, -.06, .15))
    q.add(lathe([(.10, 0), (.125, .02), (.10, .045)], 14).move(rot=(100, 0, 0)), "lt_fur", (0, -.10, .215))
    q.add(_join([sphere(.013, 6, 4).move((.0, yy, .11 + .1 + .004 * k)) for k, yy in enumerate((-.3, -.46, -.62, -.78))]), "lt_leather_dk")
    q.add(box(.11, .012, .1, .004), mat, (.12, -.66, .214), (80, 0, 0))
    q.add(sphere(1, 9, 5).move(scale=(.2, .02, .07)), "lt_frost", (0, -.085, .12), shadow=False)
    q.add(tube([(0, 0, .0), (0, .03, .03), (0, 0, .06)], .006, 5), "lt_iron")


def _boot(g, at, yaw=0.0, lie=False):
    q = Grp(g.S, g.world(at), g.yaw + yaw)
    ms = [(lathe([(.001, .03), (.05, .03), (.054, .10), (.057, .22), (.064, .35), (.068, .37), (.056, .37), (.052, .24), (.001, .24)], 12), "lt_leather"),
          (sphere(1, 12, 7).move(scale=(.055, .05, .135)).move((0, .055, .085)), "lt_leather"), (box(.105, .022, .29, .008).move((0, 0, .075)), "lt_leather_dk"),
          (lathe([(.058, .33), (.075, .345), (.075, .375), (.058, .385)], 12), "lt_fur"),
          (_join([tube([(-.03, .13 + k * .05, .052), (.03, .15 + k * .05, .052)], .004, 4) for k in range(4)]), "lt_rope")]
    for m, mat in ms:
        q.add(m.move((0, .07, 0), (0, 0, 84)) if lie else m, mat)


def _cab_right(S, coats=True):
    """the right end wall: a closed door to the next room, and (coats) a board with hooks, two parkas, a fur cap, boots under them"""
    g = Grp(S, (CAB_L - .012, 0, 0), -90)                           # its own +x runs along the wall towards +z, its +z into the room
    if coats:
        g.add(box(1.5, .11, .025, .005), "lt_wood", (-.42, 1.70, .012))
        g.add(_join([tube([(x, 1.75, .02), (x, 1.75, .07), (x, 1.79, .085)], .007, 5) for x in (-1.05, -.80, -.25, .15)]), "lt_iron")
        _parka(g, (-.80, 1.75, .03), "lt_parka_a", 1)
        _parka(g, (-.25, 1.75, .03), "lt_parka_b", 2)
        g.add(sphere(1, 12, 7).move(scale=(.11, .085, .10)), "lt_fur", (.15, 1.70, .10))
        g.add(_join([sphere(1, 8, 5).move(scale=(.045, .11, .03)).move((.15 + sx * .1, 1.62, .09)) for sx in (-1, 1)]), "lt_fur")
        _boot(g, (-.86, 0, .16), 10)
        _boot(g, (-.70, 0, .14), -6)
        _boot(g, (-.30, 0, .15), 14)
        _boot(g, (-.12, 0, .30), 60, True)
    # the door to the next room: shut for good
    g.add(box(.80, 1.86, .03, .012), "lt_rib", (1.22, .10, .0))
    g.add(_join([box(.07, 1.98, .02, .004).move((1.22 + sx * .43, .06, .012)) for sx in (-1, 1)] + [box(.93, .07, .02, .004).move((1.22, 1.97, .012))]), "lt_steel")
    g.add(lathe([(.10, 0), (.105, .02), (.135, .026), (.14, .01), (.14, 0)], 20).move(rot=(90, 0, 0)), "lt_brass", (1.22, 1.50, .03))
    g.add(_disc(.10), "lt_port", (1.22, 1.50, .036), shadow=False)
    g.add(tube([(.90, 1.02, .03), (.90, 1.02, .08), (1.04, 1.0, .08)], .012, 6), "lt_steel_lt")
    g.add(many(sphere(1, 6, 3), [((1.22 + sx * .43, yy, .024), (0, 0, 0), .012) for sx in (-1, 1) for yy in np.arange(.2, 2.0, .2)]), "lt_steel_lt", shadow=False)
    icicles(g, (.84, 1.96, .03), (1.6, 1.96, .03), 9, 41, (.04, .16), .7)
    if coats:
        rime(g, [(x, 1.76, .03) for x in np.linspace(-1.15, .3, 50)], 42, (.008, .02))


def _cab_wallthings(S, things=True):
    """the dead lamps and the pipes under the roof, and (things) on the back wall: the calendar, the stopped clock, a photograph, a chart, a thermometer,
    a first-aid box, an extinguisher"""
    g = Grp(S)
    if things:
        y0 = 1.30
        _hang(g, "cal", (.35, y0, -_hull_z(y0) + .014), .30, .415, (_lean(y0 + .2), 0, 0))
        g.add(sphere(.008, 6, 4), "lt_iron", (.35, y0 + .405, -_hull_z(y0 + .4) + .02))
        y0 = 1.02
        _hang(g, "photo", (.22, y0, -_hull_z(y0) + .012), .15, .114, (_lean(y0), 0, -4))
        _hang(g, "map", (.50, .88, -_hull_z(.9) + .012), .20, .23, (_lean(.95), 0, 3))
        yc = 1.60                                                     # the clock stopped long ago
        c = Grp(S, (1.05, yc, -_hull_z(yc) + .012))
        tl = (_lean(yc), 0, 0)
        c.add(lathe([(.001, 0), (.15, 0), (.15, .02), (.125, .05), (.112, .056), (.108, .04), (.001, .04)], 26).move(rot=(90, 0, 0)).move(rot=tl), "lt_brass")
        c.add(_disc(.106, 28, "clock").move((0, 0, .043)).move(rot=tl), "lt_print", shadow=False)
        for ang, L, wd in ((-128, .062, .012), (64, .088, .008)):      # twenty-two minutes to four, for ever
            c.add(box(wd, L, .004, .001).move(rot=(0, 0, ang)).move((0, 0, .047)).move(rot=tl), "lt_iron", shadow=False)
        c.add(sphere(.009, 6, 4).move((0, 0, .048)).move(rot=tl), "lt_brass", shadow=False)
        c.add(sphere(1, 9, 5).move(scale=(.10, .016, .04)), "lt_frost", (0, .15, .03), shadow=False)
        icicles(c, (-.11, -.12, .03), (.11, -.12, .03), 5, 60, (.03, .10), .6)
        _hang(g, "dial", (.86, 1.05, -_hull_z(1.1) + .016), .04, .22, (_lean(1.15), 0, 0))
        g.add(box(.06, .26, .012, .003), "lt_wood", (.86, 1.03, -_hull_z(1.1) + .006), (_lean(1.15), 0, 0))
        # first-aid box under the middle window, the extinguisher beside it
        y0 = .92
        g.add(box(.24, .17, .09, .008), "lt_white", (-.35, y0, -_hull_z(y0) + .05))
        g.add(_join([box(.09, .028, .004).move((-.35, y0 + .071, -_hull_z(y0) + .097)), box(.028, .09, .004).move((-.35, y0 + .04, -_hull_z(y0) + .097))]), "lt_red")
        e = Grp(S, (-.60, .78, -_hull_z(.9) + .075))
        e.add(lathe([(.001, 0), (.05, 0), (.056, .02), (.056, .30), (.034, .36), (.014, .40), (.014, .43), (.001, .43)], 14), "lt_red")
        e.add(_join([lathe([(.057, yy), (.061, yy + .012), (.057, yy + .024)], 14) for yy in (.06, .25)]), "lt_brass")
        e.add(tube([(0, .43, 0), (.04, .46, 0), (.08, .42, 0)], .007, 5), "lt_brass")
    for x in (-1.25, .0):                                         # the dead lamps in the roof
        L = Grp(S, (x, CAB_H - .004, -.25))
        L.add(cyl(.10, .03, seg=18), "lt_rib", (0, -.03, 0))
        L.add(sphere(1, 14, 8).move(scale=(.085, .075, .085)), "lt_glass", (0, -.04, 0), shadow=False)
        L.add(_join([tube([(.092 * math.cos(a), -.03, .092 * math.sin(a)), (.07 * math.cos(a), -.10, .07 * math.sin(a)), (0, -.125, 0)], .004, 4) for a in np.linspace(0, 6.28, 7)[:-1]]), "lt_steel")
    g.add(tube([(-CAB_L, CAB_H - .03, -.52), (CAB_L, CAB_H - .03, -.52)], .014, 6), "lt_rib", shadow=False)
    g.add(tube([(-CAB_L, _hull_y(.9) - .09, .9), (CAB_L, _hull_y(.9) - .09, .9)], .016, 6), "lt_steel_lt", shadow=False)


def _cab_front(S, locker=True, windows=True):
    """the wall behind the camera: a long locker with a cushion, skis and ski sticks, a crate (locker), two round windows (windows)"""
    g = Grp(S, (0, 0, CAB_HW - .02), 180)                           # its own +z looks into the room
    if locker:
        g.add(box(2.3, .46, .44, .01), "lt_rib", (-.6, 0, .24))
        g.add(box(2.3, .07, .46, .03), "lt_leather", (-.6, .46, .24))
        g.add(_join([box(.5, .34, .012, .004).move((-.6 + k * .56 - .84, .06, .464)) for k in range(4)]), "lt_cabwall")
        g.add(many(sphere(1, 6, 4), [((-.6 + k * .56 - .84 + .2, .23, .474), (0, 0, 0), .014) for k in range(4)]), "lt_brass")
        for k, (x, ln) in enumerate(((-2.2, 1.95), (-2.32, 1.9))):     # a pair of skis leaning in the corner by the stove end
            g.add(box(.085, ln, .012, .004), "lt_wood", (x, 0, .30 - k * .05), (-9 - k, 0, 2 * k - 1))
        g.add(_join([tube([(-2.0 + k * .05, 0, .34), (-2.02 + k * .05, 1.45, .12)], .008, 5) for k in range(2)]), "lt_bamboo")
        P.crate(S, g.world((.95, 0, .40)), .55, 14, "wood")
    if windows:
        for k, x in enumerate((-1.4, .6)):
            _porthole(S, -x, 1.50, 1)


def stool(S, at=(0, 0, 0), yaw=0.0, name=None):
    """a round wooden stool on four iron legs, 0.49 m high and 0.37 m across, frost on its seat. name = make it a moving part (to push it aside or hide it)"""
    cab_mats(S)
    _stool(Grp(S, at, yaw, node=name), (0, 0, 0), 0)


def lantern(S, at=(0, 0, 0), yaw=0.0, lit=False, looks=LAMP_LOOKS):
    """a storm lantern 0.36 m tall with its wire handle up: blue tank, glass chimney, frost on its cap. lit = a flame burns in it and it throws
    warm light 4.5 m round itself in the given looks (as built it has long gone out)"""
    cab_mats(S)
    _lantern(Grp(S, at, yaw), (0, 0, 0), 0, lit, looks)


def mug(S, at=(0, 0, 0), yaw=0.0, mat="lt_enamel", full=True):
    """an enamel mug 11 cm tall with a blue rim and frost on it; full = coffee frozen in it. mat = "lt_enamel" (white) or "lt_enamel_b" (blue)"""
    cab_mats(S)
    _mug(Grp(S, at, yaw), (0, 0, 0), 0, mat, full)


def tin(S, at=(0, 0, 0), label=0, turn=0.0, r=.05, h=.105):
    """a food tin with a paper label, 10 cm across and 10.5 cm tall, a cap of frost on its lid; label = 0..7 (the eight labels of the print sheet),
    turn = which side of the label shows (degrees)"""
    cab_mats(S)
    _tin(Grp(S), at, "t%d" % (int(label) % 8), r, h, turn)


def magazine(S, at=(0, 0, 0), yaw=0.0, cover=0, name=None, w=.26, dp=.34):
    """a closed magazine lying cover up, 26 x 34 cm, its middle at `at`; cover = 0, 1 or 2 (the three covers of the print sheet), an advertisement
    on its back. name = make it a moving part, for a hand to lift (stood up with rot [76, 0, 0] its cover faces the camera)"""
    cab_mats(S)
    _closed_mag(Grp(S, at, yaw, node=name), "cov%d" % (int(cover) % 3), "back", w, dp)


def open_magazine(S, at=(0, 0, 0), yaw=0.0, pages=0, w=.52, dp=.34):
    """a magazine lying open, 52 x 34 cm, its pages rising from the fold; pages = 0 or 1 (the two printed spreads). `at` = on the surface it lies on"""
    cab_mats(S)
    _open_mag(Grp(S), "spread%d" % (int(pages) % 2), at, yaw, w, dp)


def parka(S, at=(0, 0, 0), yaw=0.0, mat="lt_parka_a", seed=1):
    """a fur-edged parka hanging from a hook at `at` (1.1 m long, 0.77 m wide with its sleeves), its front towards +z; mat = "lt_parka_a" (olive), "lt_parka_b" (blue)
    or any material, seed = another fall of the folds"""
    cab_mats(S)
    _parka(Grp(S, at, yaw), (0, 0, 0), mat, seed)


def boot(S, at=(0, 0, 0), yaw=0.0, lie=False):
    """one fur-topped leather boot, 0.38 m high, its toe towards +z; lie = fallen on its side"""
    cab_mats(S)
    _boot(Grp(S, at, yaw), (0, 0, 0), 0, lie)


def wall_z(y):
    """snowcabin: how far the curved side walls stand from the middle of the room at height y (2.1 m at the floor)"""
    return _hull_z(y)


def roof_y(z):
    """snowcabin: the height of the curved roof over the line z (2.36 m in the middle)"""
    return _hull_y(z)


def wall_lean(y):
    """snowcabin: the angle (degrees) by which the side wall leans into the room at height y, for hanging things on it"""
    return _lean(y)


def snowcabin(S):
    """The living room inside a big old vehicle, frozen as it was left years ago: a steel hull 5.6 m long, 4.2 m wide and 2.36 m high whose walls curve over
    into the roof. The long side of the room lies along x: the back wall (z = -2.1) is the hull side with the bunks, the open door with daylight is in the left
    end wall (x = -2.8), the stove and the coats are at the right end; the wall at z = +2.1 is behind the camera. The camera stays inside (S.room).
    Settings (the plan's "setup": {"snowcabin": {...}}), all optional:
      leave_out   a list of things to leave out: "bunks", "table", "stove", "shelves", "coats", "wall" (calendar, clock, pictures, first-aid box),
                  "locker" (locker, skis, crate), "windows", "drift" (snow blown in at the door), "frost" (frost and icicles on the ribs)
      print       {"mag0": "...", "year": "...", ...}: the words printed on magazines, calendar, tins and packets (see PRINT)
      wall        the colour of the painted steel ("#8ea097" grey-green as built)
      lantern     true = the storm lantern on the table burns and lights the room warmly
    Returns dict(magazine = where the part 'magazine' lies, held = pos and rot that show its cover to the camera in a hand of somebody standing at 'bunk')."""
    o = S.opt if isinstance(getattr(S, "opt", None), dict) else {}
    out = set(o.get("leave_out", ()))
    O._base(S, ("cabinlamp", "indoor"), [-2.55, 2.55, .25, 1.9, -1.7, 1.72])
    cab_mats(S, o.get("print"), o.get("wall"))
    z, y, nz, ny = _cab_shell(S, "drift" not in out)
    if "windows" not in out:
        for x, yy in ((-1.75, 1.80), (-.35, 1.50), (2.45, 1.55)):
            _porthole(S, x, yy, -1)
    if "bunks" not in out:
        bunks(S, BUNK_AT)
        _closed_mag(Grp(S, MAG_AT, MAG_YAW, node="magazine"), "cov0", "back")      # the magazine somebody was reading: its own part
    S.spot("bunk", (-1.25, 0, -.70))
    if "table" not in out:
        table(S, TABLE_AT, lit=bool(o.get("lantern")))
    S.spot("table", (TABLE_AT[0], 0, TABLE_AT[2] - .82))
    if "stove" not in out:
        stove(S, STOVE_AT, STOVE_YAW, _hull_y(Grp(S, STOVE_AT, STOVE_YAW).world((-.02, 0, -.13))[2]) - .01)
    if "shelves" not in out:
        _cab_shelves(S)
    _cab_right(S, "coats" not in out)
    _cab_wallthings(S, "wall" not in out)
    _cab_front(S, "locker" not in out, "windows" not in out)
    g = Grp(S)
    if "frost" not in out:
        for k, x0 in enumerate(CAB_RIBS):                         # frost on the ribs, icicles under the roof
            j = np.arange(22, 60)
            rime(g, [(x0 + .02 * math.sin(q * 3.1), y[q] + ny[q] * .075, z[q] + nz[q] * .075) for q in j], 80 + k, (.010, .028))
            icicles(g, (x0, _hull_y(-1.0) - .07, -1.0), (x0, _hull_y(.9) - .07, .9), 9 + (k * 5) % 7, 90 + k, (.05, .26 if x0 < -.5 else .16))
    if "drift" not in out:
        K.drift_lumps(S, [(x, 0, zz) for x, zz in np.random.default_rng(5).uniform((-2.7, .9), (-1.2, 2.0), (16, 2))], 6, (.05, .16), mat="snow_soft")
    S.spot("in_door", (-1.95, 0, DOOR_Z))
    return dict(magazine=MAG_AT, held=MAG_HELD)


PLACES = {"snowpit": snowpit, "snowcabin": snowcabin}
PROPS = {}
