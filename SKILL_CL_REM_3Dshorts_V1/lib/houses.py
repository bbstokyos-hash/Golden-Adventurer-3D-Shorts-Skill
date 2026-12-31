"""Houses, gardens, street furniture, a far town, a record room and a ready street of houses.

Every house front faces +z at yaw 0, origin = middle of the main ground plan, ground y = 0. Everything is real geometry: single wall boards
with a lip, single roof shingles, windows with sashes and a small room with curtains behind the glass, turned rails, brick piers.
Windows, lanterns and lamp glass carry a second picture that glows in the looks with lamps (evening, night, sunset); porch and street lamps
also throw a warm pool of light in dusk and night. No lettering anywhere except the road sign, whose word is a setting.
Materials start with ho_. Wall, roof, door and shutter materials are neutral pictures times the material colour, so a plan may recolour them
("paint": {"ho_yellow_wall": ...}); ho_trim is all white woodwork, ho_shrub, ho_ivy and ho_fern the garden green.

houses  fn(S, at=(0, 0, 0), yaw=0, name=<style>, wall=None, lamp=True, garden=True, roof=None, door=None, shut=None, seats=True, chimney=True)
  wall, roof, door, shut = colours (None = the style's own); lamp = porch lamp for dusk and night; garden = shrubs, pots, flower boxes, climbers;
  seats = rocking chair, swing or bench on the porch; chimney. name starts every part, point and material of that house, so the same style can stand twice.
  house(S, at, yaw, style="yellow", name=None, ...)   any style by its key in STYLES; returns (width, depth, height of the ridge)
  house_yellow   9.6 x 7.0 m, ridge 7.1 m   one storey, tall grey hipped roof, white front gable with a vent, porch with square columns, rocking chair
  house_cape     10.4 x 6.6 m, ridge 6.6 m  storey and a half, steep dark roof with two dormers, red shutters, doorway with a small gable
  house_white    10.6 x 6.6 m, ridge 5.2 m  low cottage, hipped dark roof, tall chimney on the end wall, porch on brick piers, bench, red door
  house_blue     6.9 x 8.6 m, ridge 10.1 m  two storeys, trimmed gable with scale shingles, porch with turned posts and a swing
  house_old(S, at, yaw, kind=0..3, name=None, ...)   small worn wooden houses, 4.8 to 8.4 m wide, ridge 5.3 to 6.1 m (styles old0..old3)
  moving parts   <name>_door (hinge on the left, +80..100 on its rot y opens it inwards), <name>_garden (all its plants: scale or sink it),
                 <name>_rocker (yellow, old2: rot x -9..9 rocks it), <name>_swing (blue: rot x -12..12)
  standing points <name>_step (on the ground before the porch steps: STEP[style] from the middle), <name>_porch (on the porch floor, .42 to .62 m up; not cape, old)
  recolourable   ho_<name>_wall, ho_<name>_roof, ho_<name>_door, ho_<name>_shut

garden and yard (sizes in metres)
  shed(S, at, yaw, w=2.2, d=2.0, h=2.0, lean=4.0)                 old leaning plank shed with a tin roof; lean in degrees
  woodpile(S, at, yaw, w=2.2, h=1.0, L=.55, node=None)            split logs between two stakes, cut ends to +z
  picket_fence(S, a, b, h=1.0, gate=None, node="picket_gate", mat="ho_trim", gw=1.05)   from a to b; gate = 0..1 puts a gate at that share: node, +90 on rot y opens it
  garden_gate(S, at, yaw, node="gate", w=1.3, h=1.35, arbour=True, wings=1.2, roses=True)   gate under a rose arch 2.25 m high; node: +95 on rot y opens it; <node>_roses
  stone_steps(S, at, yaw, n=4, w=1.7, rise=.17, run=.36)          worn steps that climb towards -z
  stepping_path(S, points, w=.95, seed=3)                         flat stones along ground points
  washing_line(S, a, b, node="washing", h=2.0, posts=True, sheet_w=1.7)   clothes on a line; node and <node>_sheet: rot x -25..25 swings them
  vegetable_bed(S, at, yaw, w=2.6, d=1.2, node=None)              raised bed with cabbages, carrots, lettuces, tomatoes
  bird_bath(S, at, yaw, birds=2)   bird(S, at, yaw, color, s=1.0, node=None)      stone bowl .85 m high; a bird 12 cm high
  watering_can(S, at, yaw, node=None, color=None)                 spout to +x; node: rot z -40 pours
  pump(S, at, yaw, node="pump_handle", color="#2f7a5a")           hand pump with a trough; node = handle, rot x -30..25
  well(S, at, yaw, node="well_bucket")                            round stone well with a roof; node = bucket and rope
  bench(S, at, yaw, w=1.7, color="#2f8f84")                       garden bench, seat .45 m high, a person sits facing +z
  porch_view(S, at, yaw, fh=.55, depth=4.8, name="porch", lamp=True)   a porch seen from inside (3.4 x 2.6 m opening); nodes porchlamp, rocker, <name>_garden;
                                                                  points <name>, <name>_rail, <name>_cam
street
  pole_line(S, points, h=8.5, transformer=1, wires=5, drop=.75, seed=4)   leaning wooden poles with sagging wires along ground points
  stop_sign(S, at, yaw, h=2.35, size=.40, text="STOP", color="#cf2020")   eight-sided road sign, faces +z; text "" = blank
  street_lamp_old(S, at, yaw, h=3.6, lamp=True)                   cast-iron lamp post, lit in dusk and night
  mailbox(S, at, yaw, color="#5f86b8", name=None)                 letter box on a post, 1.2 m high, door to +z
  bins(S, at, yaw, n=2, kind="old")                               zinc cans ("old") or wheeled bins ("new")
far away and indoors
  far_town(S, z=-60, spread=120, x=0.0, seed=5, hills=True, halls=True, steeples=True)   a whole town as a backdrop, 45 m deep, with three hazy ridges
  record_room(S)                                                  a room 7.5 x 13 m: see its own text for parts, points and settings
ready place
  sidestreet(S)                                                   a street of four houses with gardens: see its own text; ground = sidestreet_height(x, z)
"""
import functools
import math
import numpy as np
import tex as T
import looks
from kit import box, lathe, sphere, sheet, ground, extrude, tube, sag, Mesh, trs

cv2 = T.cv2
rad, deg = math.radians, math.degrees


# ================================================================ painters (neutral ones are multiplied by the material colour)
def _hstreak(n, cells, seed, k=12, oct=4):
    """noise drawn out along the picture's width: wood grain, brushed paint"""
    return np.clip(cv2.resize(T.noise(n, cells, seed, oct, w=max(16, n // k)), (n, n), interpolation=cv2.INTER_CUBIC), 0, 1)


def _t_boards(worn=0.0, n=1024, seed=1):
    """eight painted wall boards, each its own tone; worn: old paint flaking off grey wood"""
    r = np.random.default_rng(seed)
    v = np.linspace(0, 8, n, endpoint=False)
    k, u = v.astype(int), v % 1
    x = np.array([244, 243, 240], np.float32) * (r.uniform(.90, 1.0, 8)[k] * (1.03 - .07 * u))[:, None, None] * np.ones((1, n, 1), np.float32)
    x *= (1 + .05 * (_hstreak(n, 46, seed + 2) - .5) * 2 + .05 * (T.noise(n, 6, seed + 3) - .5))[..., None]
    if worn:
        g = np.array([184, 170, 152], np.float32) * (.70 + .45 * _hstreak(n, 60, seed + 5))[..., None]
        m = np.clip((_hstreak(n, 26, seed + 6, 5, 5) + .30 * (u[:, None] - .5) - (1 - worn)) * 14, 0, 1)[..., None]
        rim = np.clip(np.roll(m, 3, 0) - m, 0, 1)
        x = (x + (g - x) * m) * (1 - .5 * rim)
    x = np.where((u > .93)[:, None, None], x * .62, x)
    for q in range(8):
        for a in r.integers(0, n, 2):
            for d in (-8, 8):
                cv2.circle(x, (int(a + d) % n, int((q + .80) * n / 8)), 2, (150, 146, 140), -1, cv2.LINE_AA)
    return T.done(x)


def _t_grain(n=1024, seed=11, dark=.34, k=.13):
    """pale wood: long grain with a few knots; multiplied by the material colour"""
    r = np.random.default_rng(seed)
    w = _hstreak(n, 9, seed, 8, 4)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    f = w * 9 + yy / n * 14
    for _ in range(7):
        kx, ky, s = r.uniform(.05, .95) * n, r.uniform(.05, .95) * n, r.uniform(10, 24)
        d = np.hypot((xx - kx) / 3.2, yy - ky) / s
        f = f + 1.6 * np.exp(-d * .8) * np.sign(yy - ky + .01)
        f = np.where(d < 1.1, d * 2, f)
    ln = np.clip(1 - np.abs((f % 1) - .5) / .13, 0, 1)
    t = .90 + (.13 - k) * .5 + k * (_hstreak(n, 90, seed + 1, 16) - .5) + k * .92 * (w - .5) - dark * .5 * ln * (.3 + .7 * T.noise(n, 7, seed + 2))
    return T.done(np.array([246, 243, 238], np.float32) * t[..., None])


def _t_shingle(n=512, seed=21):
    """one wooden or slate shingle: split grain, light worn lower edge, dark upper part"""
    r = np.random.default_rng(seed)
    g = _hstreak(n, 40, seed, 10).T
    v = np.linspace(0, 1, n)[:, None]
    t = (.60 + .34 * np.clip(v * 1.5, 0, 1)) * (.80 + .36 * g) + .10 * (T.noise(n, 9, seed + 1) - .5)
    x = np.ascontiguousarray(np.array([240, 240, 243], np.float32) * t[..., None])
    for _ in range(9):
        a, b, L = r.integers(20, n - 20), r.integers(n // 3, n), r.integers(40, 200)
        cv2.line(x, (int(a), int(b)), (int(a + r.integers(-8, 8)), int(min(n, b + L))), (92, 90, 96), 4, cv2.LINE_AA)
    x[int(n * .955):] *= 1.18
    x[:, :8] *= .55
    x[:, -8:] *= .55
    return T.done(x)


def _t_tin(rust=.35, n=1024, seed=31):
    """old roof metal: pale streaks down the slope and rust that runs from the seams"""
    s = _hstreak(n, 40, seed, 9).T
    b = T.noise(n, 7, seed + 1, 5)
    x = np.array([232, 236, 238], np.float32) * (.80 + .22 * s + .12 * (b - .5))[..., None]
    m = np.clip((b * .6 + s * .5 - (1.02 - rust)) * 5, 0, 1)[..., None]
    q = np.array([186, 104, 62], np.float32) * (.65 + .6 * T.noise(n, 34, seed + 2))[..., None]
    return T.done(x + (q - x) * m)


def _t_inside(n=512, seed=41):
    """the room behind a window: dim by day, warm in the evening (second picture)"""
    def make(wall, low, rail, k):
        x = np.zeros((n, n, 3), np.float32) + T.rgb(wall)
        v = np.linspace(0, 1, n)[:, None, None]
        u = np.linspace(0, 1, n)[None, :, None]
        x *= 1 + .10 * (((u * 14) % 1) > .5)
        x[int(n * .66):] = T.rgb(low)
        x[int(n * .64):int(n * .67)] = T.rgb(rail)
        for a, b, c, d in ((.14, .20, .36, .46), (.62, .16, .88, .50)):
            cv2.rectangle(x, (int(a * n), int(b * n)), (int(c * n), int(d * n)), [float(q) for q in T.rgb(rail)], -1)
            cv2.rectangle(x, (int(a * n) + 9, int(b * n) + 9), (int(c * n) - 9, int(d * n) - 9), [float(q) for q in T.rgb(wall) * k], -1)
        return x * (1.12 - .5 * np.abs(u - .5)) * (1.05 - .25 * v)
    T._lit["last"] = T.done(make("#f6b45c", "#a8622e", "#7a4320", 1.15))
    return T.done(make("#3c4a5e", "#2a2c3a", "#54586a", 1.35))


def _t_glass(n=512, seed=42):
    """window glass, partly clear: sky on top, soft treetops below, two slanting streaks"""
    v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
    a = .50 - .26 * v
    c = T.rgb("#a9d3f0")[None, None] * (1.05 - .35 * v[..., None])
    top = .60 + .10 * np.sin(u * 9 + 1) + .05 * np.sin(u * 23) + .10 * (T.noise(n, 9, seed) - .5)
    m = np.clip((v - top) * 14, 0, 1)
    c = c + (T.rgb("#254a43") - c) * m[..., None]
    a = a + (.46 - a) * m
    t = np.clip(1 - np.abs((u + v * .6) % .95 - .34) / .060, 0, 1) ** .5 * .40 + np.clip(1 - np.abs((u + v * .6) % .95 - .47) / .016, 0, 1) ** .5 * .40
    c = c + (255 - c) * np.clip(t * 1.8, 0, 1)[..., None]
    return np.dstack([T.done(c), T.done(np.clip(a + t, 0, .9) * 255)])


def _t_cloth(n=512, seed=51, dots=True):
    x = np.full((n, n, 3), 246, np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    x *= (1 - .05 * ((xx // 4 + yy // 4) % 2) + .06 * (T.noise(n, 5, seed) - .5))[..., None]
    if dots:
        for i in range(8):
            for j in range(8):
                p = (int((i + .5 + (j % 2) * .5) * n / 8) % n, int((j + .5) * n / 8))
                for a in range(5):
                    cv2.circle(x, (int(p[0] + 9 * math.cos(a * 1.257)), int(p[1] + 9 * math.sin(a * 1.257))), 6, (214, 176, 170), -1, cv2.LINE_AA)
                cv2.circle(x, p, 5, (238, 214, 140), -1, cv2.LINE_AA)
    return T.done(x)


def _t_stripes(n=512, seed=53):
    x = _t_cloth(n, seed, False).astype(np.float32)
    u = np.arange(n) % (n // 4)
    for a, b, c in ((8, 44, .80), (56, 62, .86), (90, 96, .86)):
        x[:, (u > a) & (u < b)] *= np.array([c, c * 1.02, c * 1.04], np.float32)
    return T.done(x)


def _t_curtain(n=256, seed=52):
    x = _t_cloth(n, seed, False).astype(np.float32)
    x[int(n * .93):] = (226, 178, 160)
    T._lit["last"] = T.done(x * np.array([1.0, .78, .46]))
    return T.done(x)


def _t_lampglass(n=128):
    x = np.full((n, n, 3), 250, np.float32) * np.array([1.0, .97, .88])
    T._lit["last"] = T.done(np.full((n, n, 3), 255.) * np.array([1.0, .82, .48]))
    return T.done(x)


def _t_rough(a="#e9e6e0", n=1024, seed=61, cells=14, k=.35, pits=400):
    """plain stone, soil, plaster, iron: soft mottling with pits"""
    r = np.random.default_rng(seed)
    x = T.rgb(a) * (1 - k * .5 + k * (.6 * T.noise(n, cells, seed, 5) + .4 * T.noise(n, cells * 5, seed + 1, 3)))[..., None]
    for _ in range(pits):
        c, w = r.integers(0, n, 2), int(r.integers(1, 5))
        cv2.circle(x, (int(c[0]), int(c[1])), w, [float(q) for q in T.rgb(a) * .62], -1, cv2.LINE_AA)
    return T.done(x)


def _t_page(n=1024, seed=71):
    """a written page: grey pen strokes that are not letters"""
    r = np.random.default_rng(seed)
    x = T.rgb("#f6ead0") * (.93 + .10 * T.noise(n, 5, seed))[..., None]
    for q in range(26):
        y, a = int(n * (.09 + q * .032)), .10
        end = r.uniform(.70, .92) if q % 7 != 6 else .4
        while a < end:
            L = r.uniform(.02, .075)
            t = np.linspace(0, 1, 9)
            p = np.stack([(a + L * t) * n, y + np.sin(t * L * 420 + q) * 4.5 + r.normal(0, 1, 9)], 1)
            cv2.polylines(x, [np.int32(p)], False, (92, 74, 70), 3, cv2.LINE_AA)
            a += L + .014
    cv2.line(x, (int(n * .075), 0), (int(n * .075), n), (214, 120, 104), 3)
    return T.done(x)


def _t_edges(n=512, seed=72):
    """the cut edge of a thick stack of pages"""
    r = np.random.default_rng(seed)
    t = np.repeat(r.uniform(.72, 1.02, n // 3 + 1), 3)[:n, None] * np.ones((1, n))
    return T.done(T.rgb("#f0dfb8") * (t * (.94 + .1 * T.noise(n, 6, seed)))[..., None])


def _t_leather(n=512, seed=73):
    g = T.noise(n, 60, seed, 2) * .5 + T.noise(n, 9, seed + 1, 4) * .5
    return T.done(np.array([242, 238, 232], np.float32) * (.70 + .42 * g)[..., None])


def _t_lattice_wall(n=512, seed=74, k=7):
    """small house front for the far town: neutral wall, dark windows, a door"""
    r = np.random.default_rng(seed)
    x = np.full((n, n, 3), 244, np.float32) * (.93 + .09 * _hstreak(n, 30, seed))[..., None]
    for c in range(3):
        a, b = int(n * (.12 + c * .30)), int(n * .30)
        if c == 1:
            cv2.rectangle(x, (a, b), (a + int(n * .15), n), (112, 66, 54), -1)
            continue
        cv2.rectangle(x, (a - 10, b - 10), (a + int(n * .17) + 10, b + int(n * .38) + 10), (255, 253, 246), -1)
        cv2.rectangle(x, (a, b), (a + int(n * .17), b + int(n * .38)), (74, 98, 128), -1)
        cv2.line(x, (a, b + int(n * .19)), (a + int(n * .17), b + int(n * .19)), (250, 250, 246), 8)
        cv2.line(x, (a + int(n * .085), b), (a + int(n * .085), b + int(n * .38)), (250, 250, 246), 8)
    return T.done(x)


# ================================================================ materials
WALLS = dict(yellow="#f7c64e", cape="#f7e6bd", white="#fbfaf5", blue="#86bbe0", old0="#c3bcab", old1="#c0a3aa", old2="#d6a552", old3="#93a87c")
ROOFS = dict(yellow="#8a93a3", cape="#4b4756", white="#4f5866", blue="#6a5f6c", old0="#b3bcc0", old1="#b0a49c", old2="#a9b4b6", old3="#6f6a68")
DOORS = dict(yellow="#1f7a6c", cape="#7e1f2c", white="#f2261a", blue="#f2b430", old0="#4f6f7c", old1="#5f7f5a", old2="#7a3f2c", old3="#b0553a")
SHUTS = dict(yellow="#2f6f68", cape="#8a1f2e", white="#24463f", blue="#33558a", old0="#5f7480", old1="#6d7f62", old2="#5d6b3f", old3="#8a5a3c")


def _t_brickfront(n=1536, rows=3, cols=7):
    """brick front of a big old hall: rows of tall white sash windows with stone sills and flat arches, small red bricks"""
    k = cv2.resize(T.bricks("#b9563c", "#d2a88a", 1024, 12, 86), (n // 6, n // 4), interpolation=cv2.INTER_AREA)
    x = np.tile(k, (4, 6, 1)).astype(np.float32) * (.90 + .22 * T.noise(n, 5, 87, 4))[..., None]
    x = np.ascontiguousarray(np.clip(x, 0, 255))
    r = np.random.default_rng(88)
    fh, fw = n / rows, n / cols
    R = lambda x0, y0, x1, y1, c: cv2.rectangle(x, (int(x0), int(y0)), (int(x1), int(y1)), c, -1)
    for a in range(1, rows):
        R(0, a * fh - 12, n, a * fh + 10, (240, 228, 206))
        R(0, a * fh + 10, n, a * fh + 18, (112, 58, 44))
    for a in range(rows):
        for b in range(cols):
            w, h = fw * .40, fh * .60
            x0, y0 = (b + .5) * fw - w / 2, a * fh + fh * .20
            cv2.fillConvexPoly(x, np.array([(x0 - 10, y0 - 10), (x0 - 24, y0 - 40), (x0 + w + 24, y0 - 40), (x0 + w + 10, y0 - 10)], np.int32), (226, 206, 178))
            R(x0 - 4, y0, x0 + w + 20, y0 + h + 14, (110, 56, 42))                               # shade beside the frame
            R(x0 - 12, y0 - 12, x0 + w + 12, y0 + h + 10, (250, 246, 236))
            g = np.linspace(0, 1, int(h))[:, None, None]
            x[int(y0):int(y0) + int(h), int(x0):int(x0) + int(w)] = np.array([112, 158, 200]) * (1 - g) + np.array([44, 66, 104]) * g
            q = h * r.choice([0, .22, .34, .45])
            R(x0, y0, x0 + w, y0 + q, (238, 226, 198)) if q else None
            for u in (1 / 3, 2 / 3):
                R(x0 + w * u - 3, y0, x0 + w * u + 3, y0 + h, (250, 246, 236))
            for v in (.25, .5, .75):
                e = 7 if v == .5 else 3
                R(x0, y0 + h * v - e, x0 + w, y0 + h * v + e, (250, 246, 236))
            R(x0 - 26, y0 + h + 8, x0 + w + 26, y0 + h + 24, (232, 218, 194))
            R(x0 - 20, y0 + h + 24, x0 + w + 26, y0 + h + 32, (104, 52, 40))
            for s in (-1, 1):                                        # dark green shutters
                c = x0 + w / 2 + s * (w / 2 + 12 + fw * .085)
                R(c - fw * .078, y0 - 8, c + fw * .078, y0 + h + 6, (44, 78, 66))
                for v in np.arange(y0 + 4, y0 + h - 4, 11):
                    R(c - fw * .058, v, c + fw * .058, v + 4, (74, 114, 98))
    return T.done(x)


def mats(S):
    """materials used here; safe to call more than once"""
    if "ho_trim" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, name, fn, *a, **k)
    bd, wn, gr, sh = g("ho_boards", _t_boards), g("ho_boards_worn2", _t_boards, .19, 1024, 5), g("ho_grain", _t_grain), g("ho_shingle", _t_shingle)
    tin, rg = g("ho_tin", _t_tin), g("ho_rough", _t_rough)
    pt = g("ho_paintwork", _t_grain, 1024, 14, .07, .05)
    W = dict(uv=1.0, rough=.75, bump=.30)
    for n in WALLS:
        old = n.startswith("old")
        S.mat(f"ho_{n}_wall", WALLS[n], wn if old else bd, **W)
        S.mat(f"ho_{n}_roof", ROOFS[n], tin if old and n != "old3" else sh, uv=1.0, rough=.55 if old and n != "old3" else .92, bump=.3)
        S.mat(f"ho_{n}_door", DOORS[n], pt, uv=1.4, rough=.45, bump=.12)
        S.mat(f"ho_{n}_shut", SHUTS[n], pt, uv=1.4, rough=.6, bump=.12)
    S.mats["ho_white_door"].update(color="#f2261a", emit=.10)
    S.mat("ho_trim", "#fffdf6", pt, 2.2, .6, bump=.10)
    S.mat("ho_trim_old", "#e2dccb", wn, 1.4, .8, bump=.25)
    S.mat("ho_gable", "#fdfaf2", bd, 1.0, .75, bump=.30)                     # the white boards of the yellow house's gable
    S.mat("ho_scale", "#a9d2ec", sh, 1.0, .85, bump=.2)                      # fish-scale boards of the blue gable
    S.mat("ho_deck", "#39333e", rough=.95)                                   # under the shingles
    S.mat("ho_haint", "#bfe3e0", bd, 1.0, .8, bump=.25)                      # pale blue-green porch ceiling
    S.mat("ho_floor", "#8f9aa6", gr, 1.6, .7, bump=.35)                      # painted porch boards
    S.mat("ho_timber", "#c98a4c", gr, 1.3, .65, bump=.4)
    S.mat("ho_wood_old", "#9b8d7b", gr, 1.2, .9, bump=.6)
    S.mat("ho_wood_dark", "#6b4227", gr, 1.4, .5, bump=.35)
    S.mat("ho_bark_log", "#7b5a40", gr, .8, .95, bump=.9)
    S.mat("ho_cut", "#e6bd80", gr, .5, .85, bump=.3)
    S.mat("ho_brick", "#ffffff", g("ho_brick", T.bricks, "#b9553a", "#d8c6a6", 1024, 12, 83), 1.5, .9, bump=.7)
    S.mat("ho_brick_old", "#ffffff", g("ho_brick_old", T.bricks, "#a5604a", "#b9ab94", 1024, 12, 84), 1.5, .95, bump=.8)
    S.mat("ho_cement", "#d6cfc2", rg, 1.8, .9, bump=.4)
    S.mat("ho_stone", "#b9b1a4", rg, 1.3, .92, bump=.7)
    S.mat("ho_bedsoil", "#5b3a26", rg, .9, 1, bump=.9)
    S.mat("ho_clay", "#cf6a3a", rg, .7, .85, bump=.25)
    S.mat("ho_iron", "#2b2a33", rg, .6, .5, .3, bump=.2)
    S.mat("ho_zinc", "#b9c4cb", rg, 1.0, .42, .5, bump=.15)
    S.mat("ho_steel", "#8e9aa6", rg, 1.0, .45, .4, bump=.1)
    S.mat("ho_brass", "#e0a83e", rough=.30, metal=.7)
    S.mat("ho_cord", "#cdb083", rough=.95)
    S.mat("ho_paint", "#ffffff", pt, 1.0, .45, bump=.08)                     # plain gloss paint, coloured copy by copy
    S.mat("ho_wire", "#1d1b24", rough=.8)
    S.mat("ho_inside", "#ffffff", g("ho_inside", _t_inside), 1.0, .9)
    S.mats["ho_inside"]["lit"] = "ho_inside_g.png"
    S.mat("ho_curtain", "#fff6e6", g("ho_curtain", _t_curtain), 1.0, .9)
    S.mats["ho_curtain"]["lit"] = "ho_curtain_g.png"
    S.mat("ho_lampglass", "#ffffff", g("ho_lampglass", _t_lampglass), 1.0, .3)
    S.mats["ho_lampglass"]["lit"] = "ho_lampglass_g.png"
    S.mat("ho_glass", "#ffffff", g("ho_glass", _t_glass), 1.0, .06, alpha=.99)
    S.mat("ho_bulb", "#ffdf9c", kind="flat", emit=2.2)
    S.mat("ho_linen_plain", "#ffffff", g("ho_cloth_plain", _t_cloth, 512, 51, False), 1.0, .9, wind=.10, root=True, leafy=True)
    S.mat("ho_linen_stripe", "#ffffff", g("ho_cloth_stripe", _t_stripes), 1.0, .9, wind=.10, root=True, leafy=True)
    S.mat("ho_linen", "#ffffff", g("ho_linen", _t_cloth), 1.0, .9, wind=.10, root=True, leafy=True)      # washing: still at the line (v = 0), moves at the hem
    S.mat("ho_shrub", "#4f9c38", rough=.8, wind=.012, leafy=True)
    S.mat("ho_shrub_in", "#1d5230", rough=.95)
    S.mat("ho_ivy", "#3f9440", rough=.75, wind=.012, leafy=True)
    S.mat("ho_fern", "#74bb46", rough=.8, wind=.02, leafy=True)
    S.mat("ho_bloom", "#ffffff", rough=.7, wind=.012, leafy=True)
    S.mat("ho_pollen", "#f7c22e", rough=.8)
    S.mat("ho_water", "#6fb6cf", rough=.06, metal=.1, alpha=.80)


def _tint(S, base, color):
    """a copy of a material in another colour (its own name, so it can be recoloured alone)"""
    n = f"{base}_{color[1:].lower()}"
    if n not in S.mats:
        S.mats[n] = {**S.mats[base], "color": color}
    return n


def _lin(h):
    return (T.rgb(h) / 255.) ** 2.2


# ================================================================ small shapes
@functools.lru_cache(None)
def _bx(w, h, d, b=0.0, base=True):
    return box(w, h, d, b, base)


@functools.lru_cache(None)
def _bv(w, h, d, b=0.0):
    """upright piece: the grain runs along its height"""
    m = box(w, h, d, b)
    return Mesh(m.v, m.i, m.n, m.uv[:, ::-1])


def _flat(V, I, uv=None):
    V, I = np.asarray(V, float), np.asarray(I)
    m = Mesh(V, I, uv=np.zeros((len(V), 2)) if uv is None else uv)
    v = m.v[m.i.ravel()]
    return Mesh(v, np.arange(len(v)), uv=m.uv[m.i.ravel()])


@functools.lru_cache(None)
def _m_shingle(round_=False):
    """unit shingle: x across, z down the slope, y up; the lower edge is thick"""
    if round_:
        a = np.linspace(0, math.pi, 6)
        P = [(-.48, -.7), *[(-math.cos(q) * .48, .06 + math.sin(q) * .44) for q in a], (.48, -.7)]
        n = len(P)
        top = [(x, min(1, (z + .7) / 1.0), z) for x, z in P]
        low = [(x, -.3, z) for x, z in P]
        I = [[0, k, k + 1] for k in range(1, n - 1)] + [t for k in range(1, n - 2) for t in ([k, n + k, n + k + 1], [k, n + k + 1, k + 1])]
        return _flat(top + low, I, [(x + .5, (.5 - z) / 1.2) for x, z in P] * 2)
    V = [(-.485, 0, -.7), (.485, 0, -.7), (.485, 1, .5), (-.485, 1, .5), (.475, -.25, .5), (-.475, -.25, .5)]
    return _flat(V, [[0, 3, 2], [0, 2, 1], [3, 5, 4], [3, 4, 2], [0, 5, 3], [1, 2, 4]], [(0, 1), (1, 1), (1, .04), (0, .04), (1, 0), (0, 0)])


@functools.lru_cache(None)
def _m_cap():
    return lathe([(.001, 0), (.105, 0), (.085, .32)], 7, False)


@functools.lru_cache(None)
def _m_leaves(n=5, W=.40, tilt=58, fine=True, seed=3):
    """a spray of leaves round +y, one unit long"""
    r = np.random.default_rng(seed)
    V, I = [], []
    for k in range(n):
        a, t = 2 * math.pi * (k + r.uniform(-.2, .2)) / n, rad(tilt + r.uniform(-14, 14))
        d = np.array([math.cos(a) * math.sin(t), math.cos(t), math.sin(a) * math.sin(t)])
        s, L, o = np.array([-math.sin(a), 0, math.cos(a)]), r.uniform(.8, 1.15), len(V)
        up = np.cross(s, d)
        up *= np.sign(up[1]) or 1
        if fine:
            V += [d * .04, d * L * .32 + s * W * .42 + up * .05, d * L * .32 - s * W * .42 + up * .05, d * L * .66 + s * W * .36 + up * .03, d * L * .66 - s * W * .36 + up * .03, d * L - up * .10]
            I += [[o, o + 1, o + 2], [o + 1, o + 3, o + 2], [o + 2, o + 3, o + 4], [o + 3, o + 5, o + 4]]
        else:
            V += [d * .04, d * L * .36 + s * W * .46 + up * .05, d * L - up * .10, d * L * .36 - s * W * .46 + up * .05]
            I += [[o, o + 1, o + 2], [o, o + 2, o + 3]]
    V = np.array(V)
    N = V * [.55, .2, .55] + [0, .75, 0]
    return Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True), np.zeros((len(V), 2)))


@functools.lru_cache(None)
def _m_flower(n=5):
    V, I = [(0, .02, 0)], []
    for k in range(n):
        a, h = 2 * math.pi * k / n, math.pi / n * 1.02
        o = len(V)
        for q, R, y in ((a - h * .72, .72, .22), (a, 1.05, .32), (a + h * .72, .72, .22)):
            V.append((math.cos(q) * R, y, math.sin(q) * R))
        I += [[0, o, o + 1], [0, o + 1, o + 2]]
    V = np.array(V)
    N = V * [.4, 0, .4] + [0, 1, 0]
    return Mesh(V, I, N / np.linalg.norm(N, axis=1, keepdims=True), np.zeros((len(V), 2)))


@functools.lru_cache(None)
def _m_eye():
    a = np.arange(5) * 1.2566
    return Mesh(np.vstack([[(0, .16, 0)], np.stack([np.cos(a) * .24, 0 * a, -np.sin(a) * .24], 1)]), [[0, 1 + k, 1 + (k + 1) % 5] for k in range(5)])


@functools.lru_cache(None)
def _m_blob(seg=8, rings=5, sq=1.0, bump=.12, seed=1):
    r = np.random.default_rng(seed)
    m = sphere(1.0, seg, rings, sq)
    p = r.uniform(0, 6, 3)
    v = m.v * (1 + bump * np.sin(m.v[:, :1] * 4 + p[0]) * np.cos(m.v[:, 1:2] * 4 + p[1]) + bump * .6 * np.sin(m.v[:, 2:] * 5 + p[2]))
    return Mesh(v, m.i, uv=m.uv)


@functools.lru_cache(None)
def _m_frond(seg=8):
    """one fern frond that arches out along +x and hangs; its edge is cut into leaflets"""
    t = np.linspace(0, 1, seg + 1)
    c = np.stack([.95 * np.sin(t * 1.7), .40 * np.sin(t * 2.9) - .66 * t ** 2.1, 0 * t], 1)
    V, I = [], []
    for k in range(seg):
        w = .15 * math.sin(math.pi * (.12 + .84 * (k + .5) / seg)) + .012
        d = c[k + 1] - c[k]
        for s in (-1, 1):
            o = len(V)
            V += [c[k], c[k + 1], (c[k] + c[k + 1]) / 2 + d * .75 + [0, -.05, s * w]]
            I += [[o, o + 1, o + 2]]
    return Mesh(V, I, np.tile([.25, .95, 0], (len(V), 1)) / .982, np.zeros((len(V), 2)))


def _tones(r, n, a=.84, b=1.12, h=.05):
    """natural variation, copy by copy"""
    return r.uniform(a, b, n)[:, None] * (1 + r.uniform(-h, h, (n, 3)))


def _world(S, p, node=None):
    """a point in the space of `node` (or of the parent node that is being filled, S.into) -> the world, and the turn about y"""
    node, p, turn = node or S.into, np.array(p, float), 0.0
    while node:
        q = S.nodes[node]
        p, turn, node = (trs(q["at"], q["rot"], q["scale"]) @ [*p, 1])[:3], turn + q["rot"][1], q["parent"]
    return p, turn


def _spot(S, name, p, yaw):
    p, turn = _world(S, p)
    S.spot(name, p, yaw + turn)


class _B:
    """builds in an object's own space: x right, y up, z out of the front. sub() turns to another side of it, on() moves to a node."""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0, node=None, rng=None):
        s.S, s.at, s.yaw, s.node = S, np.array(at, float), float(yaw), node
        s.R, s.r = trs(at, (0, yaw, 0)), rng or np.random.default_rng(7)

    def pt(s, p):
        return (s.R @ [*p, 1])[:3]

    def sub(s, p=(0, 0, 0), yaw=0):
        return _B(s.S, s.pt(p), s.yaw + yaw, s.node, s.r)

    def on(s, name, p=(0, 0, 0), yaw=0, rot=None):
        """a moving part whose pivot is at p; builds in its own space from there"""
        s.S.node(name, s.pt(p), rot or (0, s.yaw + yaw, 0), parent=s.node or s.S.into)
        return _B(s.S, (0, 0, 0), 0, name, s.r)

    def add(s, m, mat, p=(0, 0, 0), r=(0, 0, 0), scale=1.0, **k):
        m = m.move(p, r, scale)
        if "wood" in mat or "timber" in mat or "trim" in mat or "floor" in mat or "door" in mat or "bark" in mat:
            m.uv = m.uv + s.r.uniform(0, 1, 2) * 3
        s.S.add(m, mat, s.at, (0, s.yaw, 0), node=s.node, **k)

    def scat(s, m, mat, p, rot=None, scale=1.0, color=None, up=None, spin=None, shadow=True):
        p = np.asarray(p, float).reshape(-1, 3)
        if not len(p):
            return
        R = s.R[:3, :3]
        if up is not None:
            up = np.asarray(up, float).reshape(-1, 3) @ R.T
        else:
            rot = np.broadcast_to(np.zeros(3) if rot is None else np.asarray(rot, float), (len(p), 3)) + [0, s.yaw, 0]
        s.S.scatter(m, mat, p @ R.T + s.at, rot, scale, color, s.node, shadow, up, spin)

    def lamp(s, p, k=5.0, rng=8.0, color="#ffc27a", looks_=("dusk", "night")):
        s.S.lamp(_world(s.S, s.pt(p), s.node)[0], color, k, rng, looks_)


# ================================================================ walls and roofs
def _clap(F, x0, x1, y0, y1, mat, holes=(), ex=.15, lip=.026, clip=None):
    """a wall of real overlapping boards on the plane z = 0. holes: (x0, x1, y0, y1). clip(y) -> (xl, xr) for gables"""
    r = F.r
    V, U = [], []
    cl = clip or (lambda y: (x0, x1))
    nrow = max(1, int(round((y1 - y0) / ex)))
    ex = (y1 - y0) / nrow

    def quad(p, uv):
        V.extend(p)
        U.extend(uv)
    for k in range(nrow):
        ya, yb = y0 + k * ex, y0 + (k + 1) * ex
        cuts = sorted({ya, yb, *[q for h in holes for q in h[2:4] if ya + .004 < q < yb - .004]})
        for a, b in zip(cuts, cuts[1:]):
            (la, ra), (lb, rb) = cl(a), cl(b)
            iv = [(la, ra, lb, rb)]
            for hx0, hx1, hy0, hy1 in holes:
                if hy1 <= a + 1e-6 or hy0 >= b - 1e-6:
                    continue
                nx = []
                for q in iv:
                    if hx1 <= min(q[0], q[2]) or hx0 >= max(q[1], q[3]):
                        nx.append(q)
                        continue
                    if hx0 > max(q[0], q[2]):
                        nx.append((q[0], hx0, q[2], hx0))
                    if hx1 < min(q[1], q[3]):
                        nx.append((hx1, q[1], hx1, q[3]))
                iv = nx
            for q in iv:
                if q[1] - q[0] < .01:
                    continue
                parts = [q]
                if q[1] - q[0] > 2.6 and q[3] - q[2] > 2.4:        # long boards have a joint somewhere
                    c = r.uniform(max(q[0], q[2]) + .7, min(q[1], q[3]) - .7)
                    parts = [(q[0], c - .003, q[2], c - .003), (c + .003, q[1], c + .003, q[3])]
                for la_, ra_, lb_, rb_ in parts:
                    z = lambda y: .004 + lip * (1 - (y - ya) / ex)
                    o, st = r.uniform(0, 1), int(r.integers(8))
                    vv = lambda y: (st + .02 + .96 * (y - ya) / ex) / 8
                    f = lambda x: x / 2.4 + o
                    quad([(la_, a, z(a)), (ra_, a, z(a)), (rb_, b, z(b)), (lb_, b, z(b))], [(f(la_), vv(a)), (f(ra_), vv(a)), (f(rb_), vv(b)), (f(lb_), vv(b))])
                    if a == ya:
                        quad([(la_, a, 0), (ra_, a, 0), (ra_, a, z(a)), (la_, a, z(a))], [(f(la_), vv(a))] * 4)
    n = len(V) // 4
    if n:
        i = np.arange(n)[:, None] * 4
        F.add(Mesh(V, np.vstack([i + [0, 1, 2], i + [0, 2, 3]]), uv=U), mat)


def _shingles(F, ye, ze, p, rng, vmax, mat, ex=.25, wd=.36, th=.040, round_=False, jit=1.0, tone=(.80, 1.16)):
    """single shingles on a slope that rises from the eave (y = ye, z = ze) backwards at p degrees; rng(v) -> (x from, x to) at the distance v up the slope"""
    r, t = F.r, rad(p)
    _roofsnow(F, ye, ze, p, lambda a, b: rng(b)[0] + (rng(b)[1] - rng(b)[0]) * a, vmax)
    P, W = [], []
    for k in range(int(math.ceil(vmax / ex - .15))):
        v = k * ex
        a, b = rng(min(v + ex * .35, vmax))
        if b - a < .10:
            continue
        n = max(1, int(round((b - a) / wd)))
        w = np.ones(n) if round_ else r.uniform(.72, 1.28, n)
        if round_ and k % 2 and n > 2:
            w[0] = .5
            w = np.r_[w, .5]
        w *= (b - a) / w.sum()
        x = a + np.cumsum(w) - w / 2
        P.append(np.stack([x, np.full(len(x), v + ex * .5), np.full(len(x), 1.0)], 1))
        W.append(w)
    if not P:
        return
    P, W = np.vstack(P), np.concatenate(W)
    n = len(P)
    v = np.minimum(P[:, 1] + r.normal(0, .010 * jit, n), vmax - ex * .66)
    q = np.stack([P[:, 0], ye + v * math.sin(t) + .035 * math.cos(t), ze - v * math.cos(t) + .035 * math.sin(t)], 1)
    rot = np.stack([p + r.normal(0, .9 * jit, n), r.normal(0, .5 * jit, n), r.normal(0, .9 * jit, n)], 1)
    c = _tones(r, n, *tone, .035)
    c[r.random(n) < .07] *= .78
    F.scat(_m_shingle(round_), mat, q, rot, scale=np.stack([W, np.full(n, th), np.full(n, ex)], 1), color=c)


def _caps(F, a, b, mat, step=.34, s=1.0):
    """ridge or hip tiles from a up to b"""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    d, n = (b - a) / L, max(1, int(L / step))
    t = (np.arange(n) / n)[:, None]
    F.scat(_m_cap(), mat, a + (b - a) * t, up=np.tile(d, (n, 1)), scale=np.stack([np.full(n, s), np.full(n, L / n / .27), np.full(n, s)], 1), color=_tones(F.r, n, .82, 1.1, .03))


def _roofsnow(F, ye, ze, p, span, vmax):
    """a white blanket for this slope, kept for the moving part "snow". span(u, v) -> x; places.py asks for it with S.roofsnow = []"""
    keep = getattr(F.S, "roofsnow", None)
    if keep is None or vmax < .5:
        return
    from groundwork import vn
    t = rad(p)
    v = np.linspace(.03, vmax - .03, max(4, int(vmax / .30)))
    u = np.linspace(.02, .98, 22)
    X = np.array([[span(a, b) for a in u] for b in v])
    V = np.repeat(v[:, None], len(u), 1)
    e = .055 + .060 * vn(X + ze * 3, V + ye, .8, 77) * np.minimum(1, np.minimum(V, vmax - V) * 5 + .2)
    P = np.stack([X, ye + V * math.sin(t) + e * math.cos(t), ze - V * math.cos(t) + e * math.sin(t)], 2) @ F.R[:3, :3].T + F.R[:3, 3] + np.asarray(getattr(F.S, "roofoff", (0, 0, 0)), float)
    m = sheet(P)
    keep.append(m if m.n[:, 1].mean() > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv))


def _tin(F, ye, ze, p, x0, x1, top, mat, w=.44):
    """metal roof: long sheets with standing seams; top(x) -> length up the slope there"""
    t, r = rad(p), F.r
    ts = [float(top(q)) for q in np.linspace(x0 + .01, x1 - .01, 41)]
    if min(ts) > .8 * max(ts):
        _roofsnow(F, ye, ze, p, lambda a, b: x0 + (x1 - x0) * a, min(ts))
    else:                                                         # a hip or a valley: the slope gets narrower towards the ridge
        qs = np.linspace(x0 + .01, x1 - .01, 41)
        ok = lambda b: [q for q, h in zip(qs, ts) if h >= b] or [qs[int(np.argmax(ts))]] * 2
        _roofsnow(F, ye, ze, p, lambda a, b: ok(b)[0] + (ok(b)[-1] - ok(b)[0]) * a, max(ts))
    n = max(1, int(round((x1 - x0) / w)))
    xs = np.linspace(x0, x1, n + 1)
    at = lambda x, v, o: (x, ye + v * math.sin(t) + o * math.cos(t), ze - v * math.cos(t) + o * math.sin(t))
    V, U = [], []
    for a, b in zip(xs, xs[1:]):
        va, vb = top(a + .001), top(b - .001)
        o = r.uniform(0, 4, 2)
        lap = va * r.uniform(.35, .6)
        for q0, q1, e in ((0., min(lap, va), 0.034), (min(lap, va) - .05, None, .046)):
            pa, pb = (va, vb) if q1 is None else (q1, min(q1, vb))
            if pa - q0 < .02 and pb - q0 < .02:
                continue
            V += [at(a, q0, e), at(b, min(q0, vb), e), at(b, pb, e - .01), at(a, pa, e - .01)]
            U += [((c - a) / 1.6 + o[0], z / 2.2 + o[1] + e * 9) for c, z in ((a, q0), (b, q0), (b, pb), (a, pa))]
    i = np.arange(len(V) // 4)[:, None] * 4
    F.add(Mesh(V, np.vstack([i + [0, 1, 2], i + [0, 2, 3]]), uv=U), mat)
    F.add(_bx(x1 - x0, .035, .02), mat, at((x0 + x1) / 2, 0, -.005))
    for x in xs:
        L = max(.05, top(min(max(x, x0 + .001), x1 - .001)))
        F.add(_bx(.035, .045, round(L, 3), 0, False), mat, at(x, L / 2, .046), (p, 0, 0))


def _gutter(F, x0, x1, y, z, mat="ho_trim", r=.075):
    a = np.linspace(-.1, math.pi + .1, 8)
    o = np.stack([np.stack([np.full(8, x), y - np.sin(a) * r, z + np.cos(a) * r], 1) for x in (x0, x1)])
    i = np.stack([np.stack([np.full(8, x), y - np.sin(a) * (r - .014), z + np.cos(a) * (r - .014)], 1) for x in (x0, x1)])
    F.add(sheet(o).outward(((x0 + x1) / 2, y, z)), mat)
    q = sheet(i).outward(((x0 + x1) / 2, y, z))
    F.add(Mesh(q.v, q.i[:, ::-1], -q.n, q.uv), mat)
    for x in (x0, x1):
        F.add(_bx(.012, r * .9, r * 1.9), mat, (x, y - r, z))


def _spout(F, x, y, z, zw, mat="ho_trim", y0=.12):
    """rain pipe: from the gutter back to the wall and down"""
    F.add(tube([(x, y - .05, z), (x, y - .18, z - .02), (x, y - .42, zw + .09), (x, y - .6, zw + .08), (x, y0 + .15, zw + .08), (x, y0, zw + .20)], .038, 7), mat)
    for h in (.35, .75):
        F.add(_bx(.11, .03, .10), mat, (x, y0 + (y - y0) * h, zw + .06))


def _gable_roof(F, u0, u1, D, y, p, over, mat, trim="ho_trim", tin=False, back=None, gut=True, rakes=(True, True), tails=True, spout=(), ex=.25, wd=.36, far=False):
    """roof with its ridge along local x from u0 to u1; walls at z = +-D reach up to y. back(height) -> the ridge-side limit where it runs into another roof (replaces u0)"""
    t = rad(p)
    e, L = D + over, (D + over) / math.cos(t)
    ye, yr = y - over * math.tan(t), y + D * math.tan(t)
    for s, yw in ((1, 0), (-1, 180)):
        G = F.sub((0, 0, 0), yw)
        lo = (lambda v: u0) if back is None else (lambda v: max(u0, back(ye + v * math.sin(t))))
        rng = (lambda v: (lo(v), u1)) if s > 0 else (lambda v: (-u1, -lo(v)))
        a, b = (u0, u1) if s > 0 else (-u1, -u0)
        n = np.array([0, math.cos(t), math.sin(t)])
        ud = u0 if back is None else max(u0, back(yr) - .05)        # the boards under the covering stop inside the other roof, so nothing comes out behind its ridge
        ad, bd = (ud, u1) if s > 0 else (-u1, -ud)
        c = np.array([(ad + bd) / 2, (ye + yr) / 2, e / 2]) - n * .045
        G.add(_bx(round(bd - ad - .03, 3), .07, round(L, 3), 0, False), "ho_deck", c + n * .010, (p, 0, 0))
        G.add(_bx(round(bd - ad - .03, 3), .02, round(L, 3), 0, False), "ho_deck" if back is not None else trim, c - n * .040, (p, 0, 0))
        if tin:
            G_top = (lambda x: L)
            _tin(G, ye, e, p, a, b, G_top, mat)
        else:
            q = 1.5 if s < 0 and far else 1
            _shingles(G, ye, e, p, rng, L, mat, ex * q, wd * q)
        a2 = a if back is None else (lo(0) if s > 0 else a)
        b2 = b if back is None else (b if s > 0 else -lo(0))
        G.add(_bx(round(b2 - a2, 3), .19, .045), trim, ((a2 + b2) / 2, ye - .16, e - .01))
        if gut:
            _gutter(G, a2 + .02, b2 - .02, ye + .02, e + .085, trim)
        if tails:
            for x in np.arange(a2 + .35, b2 - .2, .62):
                G.add(_bx(.07, .13, over + .12), trim, (x, ye - .10 + .10 * math.tan(t) * .5, e - over / 2 - .06), (p, 0, 0))
        for x in spout:
            _spout(G, x, ye, e + .085, D, trim)
        for k, u in enumerate((u0, u1)):
            if rakes[k]:
                x = (u + (.0 if k else 0)) * s
                G.add(_bx(.05, .22, round(L, 3), 0, False), trim, np.array([x, (ye + yr) / 2, e / 2]) - n * .075, (p, 0, 0))
                G.add(_bx(.085, .06, round(L, 3), 0, False), trim, np.array([x, (ye + yr) / 2, e / 2]) + n * .005, (p, 0, 0))
    r0 = u0 if back is None else max(u0, back(yr))
    if tin:
        F.add(tube([(r0, yr + .06, 0), (u1, yr + .06, 0)], .07, 8), mat)
    else:
        _caps(F, (r0 + (.04 if rakes[0] else 0), yr + .035, 0), (u1 - (.04 if rakes[1] else -.02), yr + .035, 0), mat)
    for k, u in enumerate((u0, u1)):
        if rakes[k] and (k or back is None):
            F.add(extrude([(-.17, -.02), (0, -.20), (.17, -.02), (0, .145)], .07), trim, (u + (.0 if k else -.0), yr, 0), (0, 90, 0))
    return dict(eave=ye, ridge=yr, front=e)


def _hip_roof(B, W, D, y, p, over, mat, trim="ho_trim", tin=False, gut=True, tails=True, ex=.25, wd=.36, bare=()):
    """hipped roof over a plan 2W x 2D (W >= D); ridge along x"""
    t = rad(p)
    We, De, ye = W + over, D + over, y - over * math.tan(t)
    yr = ye + De * math.tan(t)
    R = We - De
    L = De / math.cos(t)
    for k, (yaw, w, d) in enumerate(((0, We, De), (180, We, De), (90, De, We), (-90, De, We))):
        G = B.sub((0, 0, 0), yaw)
        flat = k < 2
        top = R if flat else 0.0
        V = [(-w, ye, d), (w, ye, d), (top, yr, d - De), (-top, yr, d - De)]
        q = np.array(V) - np.array([0, math.cos(t), math.sin(t)]) * .012
        G.add(Mesh(q, [[0, 1, 2], [0, 2, 3]] if flat else [[0, 1, 2]]), "ho_deck")
        if tin:
            _tin(G, ye, d, p, -w, w, (lambda x, w=w: min(L, (w - abs(x)) / math.cos(t))), mat)
        else:
            q = 1 if k == 0 else 1.5 if k == 1 else 1.2                # back and ends are seen less
            _shingles(G, ye, d, p, (lambda v, w=w: (-w + v * math.cos(t), w - v * math.cos(t))), L, mat, ex * q, wd * q)
        if k in bare:                                              # a porch roof runs in under this eave
            continue
        G.add(_bx(round(2 * w, 3), .20, .045), trim, (0, ye - .17, d - .01))
        if gut:
            _gutter(G, -w + .02, w - .02, ye + .02, d + .085, trim)
        if tails:
            for x in np.arange(-w + .5, w - .4, .62):
                G.add(_bx(.07, .11, over + .05), trim, (x, ye - .13, d - over / 2 - .05))
    B.add(Mesh([(-We, ye - .02, -De), (We, ye - .02, -De), (We, ye - .02, De), (-We, ye - .02, De)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (4, 0), (4, 4), (0, 4)]), trim)
    for sx in (-1, 1):
        for sz in (-1, 1):
            _caps(B, (sx * (We + .02), ye + .05, sz * (De + .02)), (sx * R, yr + .04, 0), mat)
    _caps(B, (-R - .12, yr + .05, 0), (R + .12, yr + .05, 0), mat, s=1.1)
    return dict(eave=ye, ridge=yr, R=R)


# ================================================================ windows, doors, vents
def _room_box(F, x0, x1, y0, y1, dep=.85, z=-.06):
    """the little room seen through an opening"""
    V = lambda a, b, c, d, u: Mesh([a, b, c, d], [[0, 1, 2], [0, 2, 3]], uv=u)
    q = [(0, 0), (1, 0), (1, 1), (0, 1)]
    b = z - dep
    F.add(V((x0, y0, b), (x1, y0, b), (x1, y1, b), (x0, y1, b), q), "ho_inside", shadow=False)
    F.add(V((x0, y0, z), (x0, y0, b), (x0, y1, b), (x0, y1, z), [(.02, 0), (.12, 0), (.12, .6), (.02, .6)]), "ho_inside", shadow=False)
    F.add(V((x1, y0, b), (x1, y0, z), (x1, y1, z), (x1, y1, b), [(.02, 0), (.12, 0), (.12, .6), (.02, .6)]), "ho_inside", shadow=False)
    F.add(V((x0, y1, b), (x1, y1, b), (x1, y1, z), (x0, y1, z), [(.4, .6), (.5, .6), (.5, .7), (.4, .7)]), "ho_inside", shadow=False)
    F.add(V((x0, y0, z), (x1, y0, z), (x1, y0, b), (x0, y0, b), [(.4, .0), (.5, .0), (.5, .1), (.4, .1)]), "ho_inside", shadow=False)


@functools.lru_cache(None)
def _m_curtain(w, h):
    """half a pair, for the left side: gathered at the top, tied back, folds all the way"""
    V, U = [], []
    n = 8
    for t, k in ((0, .47), (.30, .40), (.58, .20), (.66, .19), (1.0, .29)):
        s = np.linspace(0, 1, n)
        V.append(np.stack([-w / 2 + s * w * k, np.full(n, h * (1 - t)), .020 * np.sin(s * 14 + t) * (1.2 - .5 * (k < .25))], 1))
        U.append(np.stack([s * w * 1.6, np.full(n, 1 - t)], 1))
    m = sheet(np.array(V), flip=True)
    m.uv = np.array(U).reshape(-1, 2)
    if m.n[:, 2].mean() < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    return m


def _win(F, x, y, w=.95, h=1.5, trim="ho_trim", shut=None, inside="curtain", bars=2, box_=None, cap=True, lit=True):
    """sash window on the wall plane z = 0; x = its middle, y = the sill. inside: curtain, blind, lamp"""
    c, r = .115, F.r
    e = 0.0 if getattr(F, "lite", False) else .008
    for s in (-1, 1):
        F.add(_bv(c, h + .02, .075, e), trim, (x + s * (w / 2 + c / 2 - .01), y, .038))
        F.add(_bv(.052, h, .085), trim, (x + s * (w / 2 - .026), y, -.022))
    F.add(_bx(round(w + 2 * c + .04, 3), .135, .09, e), trim, (x, y + h, .045))
    if cap:
        F.add(_bx(round(w + 2 * c + .16, 3), .045, .15, e), trim, (x, y + h + .135, .07))
    F.add(_bx(round(w + 2 * c + .10, 3), .055, .19, e * 1.5), trim, (x, y - .055, .065))
    F.add(_bx(round(w + 2 * c - .04, 3), .10, .05), trim, (x, y - .155, .025))
    F.add(_bx(w - .06, .055, .07), trim, (x, y, -.03))
    F.add(_bx(w - .06, .050, .07), trim, (x, y + h - .05, -.02))
    F.add(_bx(w - .06, .050, .085), trim, (x, y + h * .5 - .02, -.022))
    for k in range(1, bars):
        F.add(_bv(.024, h - .08, .035), trim, (x - w / 2 + w * k / bars, y + .04, -.028))
    F.add(_bx(w - .1, .024, .035), trim, (x, y + h * .75 - .01, -.026))
    F.add(_bx(w - .1, .024, .035), trim, (x, y + h * .25, -.030))
    a = w / 2 - .03
    for y0, y1, z in ((y + .04, y + h * .5, -.046), (y + h * .5, y + h - .04, -.034)):
        o = r.uniform(-.06, .06)
        F.add(Mesh([(x - a, y0, z), (x + a, y0, z), (x + a, y1, z), (x - a, y1, z)], [[0, 1, 2], [0, 2, 3]], uv=[(.02 + o, .02), (.98 + o, .02), (.98 + o, .98), (.02 + o, .98)]), "ho_glass", shadow=False)
    _room_box(F, x - w / 2 - .22, x + w / 2 + .22, y - .15, y + h + .10)
    if inside in ("curtain", "lamp"):
        m = _m_curtain(round(w, 3), round(h, 3))
        F.add(m, "ho_curtain", (x, y, -.115), shadow=False)
        F.add(m, "ho_curtain", (x, y, -.115), scale=(-1, 1, 1), shadow=False)
        F.add(_bx(w, .13, .03), "ho_curtain", (x, y + h - .15, -.085), shadow=False)
    if inside == "blind":
        k = r.uniform(.28, .5)
        F.add(_bx(w - .08, round(h * k, 3), .012), "ho_curtain", (x, y + h * (1 - k), -.09), shadow=False)
        F.add(_bx(w - .08, .03, .025), "ho_timber", (x, y + h * (1 - k) - .02, -.09), shadow=False)
    if inside == "lamp":
        F.add(lathe([(.001, 0), (.06, 0), (.07, .03), (.03, .07), (.055, .14), (.015, .22), (.015, .30)], 8), "ho_paint", (x + .05, y + .10, -.36), shadow=False)
        F.add(lathe([(.17, 0), (.10, .20), (.001, .20)], 12), "ho_lampglass", (x + .05, y + .36, -.36), shadow=False)
        F.add(_bx(w, .04, .34), "ho_wood_dark", (x, y + .06, -.36), shadow=False)
    if shut:
        sw = w * .47
        for s in (-1, 1):
            _shutter(F, x + s * (w / 2 + c + sw / 2 + .005), y - .03, sw, h + .08, shut)
    if box_:
        F.add(_bx(w + .22, .20, .24, .014), box_, (x, y - .30, .15))
        F.add(_bx(w + .28, .04, .29, .01), box_, (x, y - .12, .15))
        for s in (-1, 1):
            F.add(_bx(.05, .14, .16), box_, (x + s * w * .36, y - .42, .08))
    return (x - w / 2, x + w / 2, y, y + h)


def _shutter(F, x, y, w, h, mat):
    for s in (-1, 1):
        F.add(_bv(.065, round(h, 3), .045, .006), mat, (x + s * (w / 2 - .032), y, .048))
    for yy, hh in ((0, .09), (h * .46, .07), (h - .08, .08)):
        F.add(_bx(round(w - .12, 3), hh, .04), mat, (x, y + yy, .046))
    F.add(_bx(round(w - .10, 3), round(h - .04, 3), .010), mat, (x, y + .02, .030))
    ys = np.arange(y + .125, y + h - .10, .075)
    ys = ys[np.abs(ys - (y + h * .48)) > .055]
    F.scat(_bx(round(w - .13, 3), .062, .012, 0, False), mat, np.stack([np.full(len(ys), x), ys, np.full(len(ys), .045)], 1), (-32, 0, 0), color=_tones(F.r, len(ys), .92, 1.08, .01))


def _door(F, x, y, name, mat, w=1.0, h=2.15, trim="ho_trim", glass=3, side=False, pilaster=False):
    """panelled door: node <name>_door, hinge on the left (-x); add +80..100 to its rot y to open it inwards"""
    c = .13
    for s in (-1, 1):
        F.add(_bv(c, h + .02, .10, .01), trim, (x + s * (w / 2 + c / 2), y, .05))
        F.add(_bv(.035, h, .16), trim, (x + s * (w / 2 - .016), y, -.05))
        if pilaster:
            F.add(_bv(.20, h + .16, .12, .012), trim, (x + s * (w / 2 + .24), y, .06))
            F.add(_bx(.26, .14, .16, .012), trim, (x + s * (w / 2 + .24), y, .07))
            F.add(_bx(.27, .07, .17, .01), trim, (x + s * (w / 2 + .24), y + h + .10, .08))
    wd = w + 2 * c + (.42 if pilaster else 0)
    F.add(_bx(round(wd + .04, 3), .20, .11, .01), trim, (x, y + h + (.16 if pilaster else 0), .055))
    F.add(_bx(round(wd + .20, 3), .055, .19, .01), trim, (x, y + h + .20 + (.16 if pilaster else 0), .09))
    F.add(_bx(w + .24, .05, .26, .01), "ho_wood_old", (x, y - .01, .06))
    _room_box(F, x - w / 2 - .3, x + w / 2 + .3, y, y + h + .02, 1.3, -.10)
    D = F.on(name + "_door", (x - w / 2 + .034, y + .045, -.055))
    W, H = w - .07, h - .06
    D.add(_bx(round(W, 3), H, .035), mat, (W / 2, 0, 0))
    for u in (0, 1):
        D.add(_bv(.13, H, .056, .006), mat, (.065 + u * (W - .13), 0, 0))
    for yy, hh in ((0, .24), (H * .36, .14), (H - .13, .13)):
        D.add(_bx(round(W - .24, 3), round(hh, 3), .054, .006), mat, (W / 2, yy, 0))
    D.add(_bv(.10, round(H * .36 - .24, 3), .054, .006), mat, (W / 2, .24, 0))
    for u in (-1, 1):
        D.add(_bv(round((W - .36) / 2 - .08, 3), round(H * .36 - .24 - .10, 3), .05, .012), mat, (W / 2 + u * (W - .26) / 4 * 1.02, .29, 0))
    y0, y1 = H * .36 + .14, H - .13
    if glass:
        for z in (.022, -.022):
            q = Mesh([(.13, y0, z), (W - .13, y0, z), (W - .13, y1, z), (.13, y1, z)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
            D.add(Mesh([(.13, y0, .021), (W - .13, y0, .021), (W - .13, y1, .021), (.13, y1, .021)], [[0, 1, 2], [0, 2, 3]], uv=[(.3, .3), (.6, .3), (.6, .9), (.3, .9)]), "ho_curtain", shadow=False) if z > 0 else None
            D.add(q if z > 0 else Mesh(q.v, q.i[:, ::-1], -q.n, q.uv), "ho_glass", (0, 0, .004 if z > 0 else 0), shadow=False)
        for k in range(1, glass):
            D.add(_bv(.024, round(y1 - y0, 3), .05), mat, (.13 + (W - .26) * k / glass, y0, 0))
        D.add(_bx(round(W - .24, 3), .024, .05), mat, (W / 2, (y0 + y1) / 2, 0))
    else:
        for u in (-1, 1):
            D.add(_bv(round((W - .36) / 2 - .06, 3), round(y1 - y0 - .06, 3), .05, .012), mat, (W / 2 + u * (W - .26) / 4, y0 + .03, 0))
    D.add(_m_blob(8, 5), "ho_brass", (W - .075, H * .44, .065), scale=.034)
    D.add(_bx(.05, .16, .012), "ho_brass", (W - .075, H * .44 - .08, .030))
    return (x - w / 2, x + w / 2, y, y + h)


def _louvre(F, x, y, w, h, trim="ho_trim", kind="arch"):
    """gable vent with real slats: arch, diamond or round"""
    n = 14
    if kind == "arch":
        a = np.linspace(0, math.pi, n)
        P = [(-w / 2, 0), (w / 2, 0)] + [(math.cos(q) * w / 2, h - w / 2 + math.sin(q) * w / 2) for q in a]
        half = lambda q: w / 2 if q < h - w / 2 else math.sqrt(max(0, (w / 2) ** 2 - (q - h + w / 2) ** 2))
    elif kind == "diamond":
        P = [(0, 0), (w / 2, h / 2), (0, h), (-w / 2, h / 2)]
        half = lambda q: w / 2 * (1 - abs(q - h / 2) / (h / 2))
    else:
        P = [(math.sin(q) * w / 2, h / 2 - math.cos(q) * h / 2) for q in np.linspace(0, 2 * math.pi, 17)[:-1]]
        half = lambda q: w / 2 * math.sqrt(max(0, 1 - ((q - h / 2) / (h / 2)) ** 2))
    P = np.array(P)
    c = P.mean(0)
    F.add(extrude(P * 1.0, .02), "ho_deck", (x, y, .035))
    Q = np.vstack([P, P[:1]])
    F.add(tube(np.c_[(Q - c) * 1.04 + c, np.zeros(len(Q))], .052, 5, False), trim, (x, y, .055))
    for q in np.arange(.09, h - .04, .085):
        k = 2 * half(q)
        if k > .1:
            F.add(_bx(round(k, 3), .075, .014, 0, False), trim, (x, y + q, .062), (-34, 0, 0))
    if kind == "arch":
        F.add(_bx(w + .16, .06, .14, .01), trim, (x, y - .06, .06))


# ================================================================ house shell and porch
def _shell(B, w, d, y0, h, wall, spec, trim="ho_trim", brick="ho_brick", parts=("f", "b", "l", "r"), frieze=True, corner=True):
    """four board walls on a brick base. spec: dict side -> function(F) that puts the windows in and returns their holes"""
    B.add(_bx(w + .05, y0 + .12, d + .05, .01), brick, (0, -.15, 0))
    B.add(_bx(w + .10, .10, d + .10, .012), trim, (0, y0 - .07, 0))
    for k, yaw, W, D in (("f", 0, w, d), ("b", 180, w, d), ("r", 90, d, w), ("l", -90, d, w)):
        F = B.sub((0, 0, 0), yaw).sub((0, 0, D / 2))
        F.lite = k != "f"
        if k in parts:
            hs = spec[k](F) if k in spec else []
            _clap(F, -W / 2, W / 2, y0 + .03, y0 + h, wall, hs, ex=.30 if k == "b" else .15)
            if frieze:
                F.add(_bx(W + .04, .22, .05, .006), trim, (0, y0 + h - .20, .028))
    if corner:
        for x in (-1, 1):
            for z in (-1, 1):
                B.add(_bv(.15, h, .15, .01), trim, (x * (w / 2 - .035), y0, z * (d / 2 - .035)))


def _vents(B, w, d, y0):
    for x in (-w * .3, w * .3):
        B.add(_bx(.42, .20, .03), "ho_iron", (x, max(.06, y0 - .34), d / 2 + .02))


def _gable_wall(F, D, y, p, mat, x=0.0, ex=.15):
    t = math.tan(rad(p))
    _clap(F, x - D, x + D, y, y + D * t - .02, mat, clip=lambda q: (x - max(.001, D - (q - y) / t), x + max(.001, D - (q - y) / t)), ex=ex)


@functools.lru_cache(None)
def _m_baluster(h=.62):
    p = [(.031, 0), (.031, .10), (.016, .14), (.037, .27), (.016, .54), (.031, .84)] if h > .3 else [(.022, 0), (.010, .2), (.024, .5), (.010, .8), (.022, 1)]
    return lathe([(a, b * h) for a, b in p + ([(.031, 1)] if h > .3 else [])], 5 if h > .3 else 4)


@functools.lru_cache(None)
def _m_turned(H, r=.085):
    """turned porch post between its square ends"""
    a, b = .85, H - .42
    q = lambda t: a + (b - a) * t
    return lathe([(r * .7, a), (r * 1.15, q(.02)), (r * 1.15, q(.05)), (r * .62, q(.08)), (r * .95, q(.14)), (r * 1.12, q(.30)), (r * 1.0, q(.45)), (r * .72, q(.80)), (r * .60, q(.88)), (r * 1.1, q(.91)), (r * 1.1, q(.95)), (r * .7, b)], 10)


def _post(F, x, y, z, H, kind, trim, brick="ho_brick"):
    if kind == "square":
        F.add(_bv(.21, H, .21, .014), trim, (x, y, z))
        F.add(_bx(.29, .20, .29, .016), trim, (x, y, z))
        F.add(_bx(.25, .05, .25, .01), trim, (x, y + .20, z))
        F.add(_bx(.27, .06, .27, .01), trim, (x, y + H - .20, z))
        F.add(_bx(.33, .07, .33, .012), trim, (x, y + H - .07, z))
    elif kind == "turned":
        F.add(_bv(.18, .85, .18, .012), trim, (x, y, z))
        F.add(_bv(.18, .42, .18, .012), trim, (x, y + H - .42, z))
        F.add(_m_turned(round(H, 3)), trim, (x, y, z))
        F.add(_bx(.24, .06, .24, .01), trim, (x, y + H - .06, z))
    elif kind == "pier":                                            # brick pier with a tapered column on it
        F.add(_bx(.46, 1.0, .46, .012), brick, (x, y, z))
        F.add(_bx(.56, .07, .56, .014), "ho_cement", (x, y + 1.0, z))
        a, b, h = .16, .115, H - 1.07
        V = [(sx * k, yy, sz * k) for yy, k in ((0, a), (h, b)) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        F.add(_flat(V, [q for k in range(4) for q in ([k, (k + 1) % 4, 4 + (k + 1) % 4], [k, 4 + (k + 1) % 4, 4 + k])], [(v[1], v[0] + v[2]) for v in V]), trim, (x, y + 1.07, z))
        F.add(_bx(.38, .07, .38, .012), trim, (x, y + 1.07, z))
        F.add(_bx(.33, .08, .33, .012), trim, (x, y + H - .08, z))
    else:                                                           # slim chamfered post with a pair of sawn brackets
        F.add(_bv(.125, H, .125, .022), trim, (x, y, z))
        F.add(_bx(.18, .12, .18, .012), trim, (x, y, z))
        F.add(_bx(.18, .05, .18, .01), trim, (x, y + H - .46, z))


@functools.lru_cache(None)
def _m_bracket(s=.38):
    a = np.linspace(0, math.pi / 2, 8)
    P = [(0, 0), (0, -s * 1.1), (.05, -s * 1.1)] + [(s - math.cos(q) * (s - .06) + .0, -s * .98 + math.sin(q) * (s * .90)) for q in a] + [(s, -.03), (s, 0)]
    m = extrude(P, .05)
    return m


def _rail(F, x0, x1, y, z, trim, turned=True, h=.86, yaw=0):
    """railing between two posts, on the line z, from x0 to x1"""
    L = x1 - x0
    if L < .2:
        return
    c = (x0 + x1) / 2
    F.add(_bx(round(L, 3), .055, .11, .012), trim, (c, y + h - .055, z))
    F.add(_bx(round(L, 3), .05, .06), trim, (c, y + h - .105, z))
    F.add(_bx(round(L, 3), .06, .07, .008), trim, (c, y + .10, z))
    n = max(1, int(L / (.14 if turned else .12)))
    x = x0 + (np.arange(n) + .5) * L / n
    P = np.stack([x, np.full(n, y + .16), np.full(n, z)], 1)
    F.scat(_m_baluster(round(h - .265, 3)) if turned else _bv(.042, round(h - .265, 3), .042), trim, P)


def _lattice(F, x0, x1, y0, y1, trim, step=.18):
    """crossed laths between the porch piers"""
    L, H = x1 - x0, y1 - y0
    if H < .1 or L < .2:
        return
    F.add(Mesh([(x0, y0, -.10), (x1, y0, -.10), (x1, y1, -.10), (x0, y1, -.10)], [[0, 1, 2], [0, 2, 3]]), "ho_deck")
    for s in (-1, 1):
        for q in np.arange(-H, L, step):
            a, b = max(0, q), min(L, q + H)
            if b - a < .05:
                continue
            ya, yb = (a - q), (b - q)
            pa, pb = ((x0 + a, y0 + ya), (x0 + b, y0 + yb)) if s > 0 else ((x0 + L - a, y0 + ya), (x0 + L - b, y0 + yb))
            m = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
            F.add(_bx(round(math.hypot(pb[0] - pa[0], pb[1] - pa[1]), 2), .032, .012, 0, False), trim, (m[0], m[1], -.02 - .014 * (s > 0)), (0, 0, deg(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))))
    F.add(_bx(L, .05, .04), trim, ((x0 + x1) / 2, y1 - .05, 0))


def _steps(F, x, y, z, w=1.5, mat="ho_floor", side="ho_trim", brick=None):
    """steps from the porch floor (height y, front edge z) down to the ground"""
    n = max(1, int(round(y / .17)) - 1)
    for k in range(n):
        yy = y * (n - k) / (n + 1)
        zz = z + .15 + k * .30
        if brick:
            F.add(_bx(w, round(yy - .05 + .12, 3), .31, .01), brick, (x, -.12, zz))
            F.add(_bx(w + .06, .055, .35, .014), "ho_cement", (x, yy - .055, zz + .01))
        else:
            for q in (-.075, .085):
                F.add(_bx(w, .045, .150, .008), mat, (x, yy - .045, zz + q))
            F.add(_bx(w - .06, round(y / (n + 1) - .04, 3), .02), side, (x, yy - y / (n + 1), zz - .12))
    L = n * .30 + .12
    for s in (-1, 1):
        if brick:
            F.add(_bx(.26, round(y * .75, 3), round(L, 3), .012), brick, (x + s * (w / 2 + .14), -.12, z + L / 2))
            F.add(_bx(.32, .06, round(L + .06, 3), .014), "ho_cement", (x + s * (w / 2 + .14), y * .75 - .12, z + L / 2))
        else:
            P = [(0, -.1), (L, -.1), (L, y / (n + 1) * .75), (0, y - .03)]
            F.add(extrude(P, .05).move(rot=(0, -90, 0)), side, (x + s * (w / 2 + .02), 0, z))


def _porch(B, x0, x1, zw, dep, y, H, posts, kind="square", roofm="ho_yellow_roof", trim="ho_trim", roof="hip", p=13, door=0.0, stepw=1.5, turned=True, over=.38,
           brick="ho_brick", tin=False, rails=True, sides=(True, True), roofends=(True, True), brack=False, spindles=False, bricksteps=False, wall=None, floor="ho_floor"):
    """porch in front of the wall z = zw: floor boards, piers, lattice, posts, rails, steps, beam, blue ceiling and roof. y = floor height, H = free height under the beam"""
    r = B.r
    ze = zw + dep
    n = int((x1 - x0) / .135)
    xs = x0 + (np.arange(n) + .5) * (x1 - x0) / n
    B.scat(_bx(1, .04, round(dep + .06, 3), 0), floor, np.stack([xs, np.full(n, y - .04), np.full(n, zw + dep / 2 + .03)], 1), scale=np.stack([np.full(n, (x1 - x0) / n - .010), np.ones(n), np.ones(n)], 1), color=_tones(r, n, .82, 1.10, .03))
    B.add(_bx(x1 - x0 - .02, .05, dep - .02), "ho_deck", ((x0 + x1) / 2, y - .10, zw + dep / 2))
    F = B.sub((0, 0, ze - .10))
    F.add(_bx(round(x1 - x0 + .02, 3), .17, .05), trim, ((x0 + x1) / 2, y - .215, .03))
    for s, x in ((-1, x0), (1, x1)):
        B.add(_bx(.05, .17, dep), trim, (x - s * .015, y - .215, zw + dep / 2))
    px = [q + (.14 if k == 0 else -.14 if k == len(posts) - 1 else 0) for k, q in enumerate(posts)]
    for x in px:                                                   # brick piers under the posts
        F.add(_bx(.42, round(y - .20 + .12, 3), .40, .012), brick, (x, -.12, -.12))
    for a, b in zip(px, px[1:]):
        if not (a < door < b):
            _lattice(F, a + .21, b - .21, .03, y - .20, trim)
    for s, x, yaw in ((-1, x0 + .06, -90), (1, x1 - .06, 90)):
        G = B.sub((x, 0, zw + dep / 2), yaw)
        _lattice(G, -dep / 2 + (.3 if s < 0 else .1), dep / 2 - (.1 if s < 0 else .3), .03, y - .20, trim)
    zp = ze - .20
    yb = y + H
    for x in px:
        _post(B, x, y, zp, H, kind, trim, brick)
    F = B.sub((0, 0, zp))
    pw = dict(square=.105, turned=.09, pier=.23).get(kind, .065)
    if rails:
        for a, b in zip(px, px[1:]):
            if not (a - .01 < door < b + .01):
                _rail(F, a + pw, b - pw, y, 0, trim, turned)
            elif b - a > stepw + .5:                               # short pieces beside the steps
                for u, v in ((a + pw, door - stepw / 2 - .05), (door + stepw / 2 + .05, b - pw)):
                    if v - u > .3:
                        _rail(F, u, v, y, 0, trim, turned)
                        F.add(_bv(.10, .95, .10, .01), trim, (v if v < door else u, y, 0))
                        F.add(_bx(.14, .05, .14, .01), trim, (v if v < door else u, y + .95, 0))
        for k, (s, x, yaw) in enumerate(((-1, px[0], -90), (1, px[-1], 90))):
            if sides[k]:
                G = B.sub((x, 0, (zw + zp) / 2), yaw)
                L = zp - zw
                _rail(G, -L / 2 + (.02 if s < 0 else pw), L / 2 - (pw if s < 0 else .02), y, 0, trim, turned)
                B.add(_bv(.10, H, .06), trim, (x, y, zw + .05))
    # beam, ceiling
    bh = .24
    B.add(_bx(round(x1 - x0 + .02, 3), bh, .20, .012), trim, ((x0 + x1) / 2, yb, zp))
    B.add(_bx(round(x1 - x0 + .10, 3), .05, .28, .01), trim, ((x0 + x1) / 2, yb + bh - .05, zp))
    for k, x in enumerate((x0 + .10, x1 - .10)):
        B.add(_bx(.20, bh, round(zp - zw, 3), .012), trim, (x, yb, (zp + zw) / 2))
    cy = yb + .10
    G = B.sub(((x0 + x1) / 2, 0, zw + dep / 2))
    L, w = x1 - x0, .16
    m = max(1, int(dep / w))
    V, U = [], []
    for k in range(m):
        a, b = -dep / 2 + k * dep / m, -dep / 2 + (k + 1) * dep / m
        o, st = r.uniform(0, 1), int(r.integers(8))
        V += [(-L / 2, cy, a), (L / 2, cy, a), (L / 2, cy + .006, b), (-L / 2, cy + .006, b)]
        U += [(o, st / 8 + .014), (o + L / 2.4, st / 8 + .014), (o + L / 2.4, st / 8 + .12), (o, st / 8 + .12)]
    i = np.arange(m)[:, None] * 4
    G.add(Mesh(V, np.vstack([i + [0, 1, 2], i + [0, 2, 3]]), uv=U), "ho_haint")
    G.add(_bx(round(L + .1, 3), .03, round(dep + .1, 3)), "ho_deck", (0, cy + .03, 0))
    if brack:
        for k, x in enumerate(px):
            for s in (-1, 1):
                if (k == 0 and s < 0) or (k == len(px) - 1 and s > 0):
                    continue
                B.add(_m_bracket(), trim, (x + s * pw, yb, zp), scale=(s, 1, 1))
    if spindles:                                                    # a row of small turned spindles under the beam
        for a, b in zip(px, px[1:]):
            B.add(_bx(round(b - a - 2 * pw, 3), .05, .06), trim, ((a + b) / 2, yb - .27, zp))
            q = int((b - a) / .15)
            xx = a + pw + (np.arange(q) + .5) * (b - a - 2 * pw) / q
            B.scat(_m_baluster(.22), trim, np.stack([xx, np.full(q, yb - .22), np.full(q, zp)], 1))
    if stepw:
        _steps(B, door, y, ze, stepw, floor, trim, brick if bricksteps else None)
    # roof
    t = rad(p)
    top = yb + bh
    if roof == "gable":
        c, D = (x0 + x1) / 2, (x1 - x0) / 2
        return dict(top=top, ze=ze, zp=zp, px=px, c=c, D=D)
    o = over
    e = zp + .10 + o
    ye = top + .05 - o * math.tan(t)
    vm = (e - zw) / math.cos(t)
    oL, oR = (o if roofends[0] else 0), (o if roofends[1] else 0)
    kL, kR = (1 if roof == "hip" and roofends[0] else 0), (1 if roof == "hip" and roofends[1] else 0)
    a, b = x0 - oL, x1 + oR
    yt = ye + (e - zw) * math.tan(t)
    q = np.array([(a, ye, e), (b, ye, e), (b - kR * (e - zw), yt, zw), (a + kL * (e - zw), yt, zw)]) - np.array([0, math.cos(t), math.sin(t)]) * .012
    B.add(Mesh(q, [[0, 1, 2], [0, 2, 3]]), "ho_deck")
    fr = lambda v: (a + kL * v * math.cos(t), b - kR * v * math.cos(t))
    if tin:
        _tin(B, ye, e, p, a, b, lambda x: min(vm, *( [(x - a) / math.cos(t)] if kL else []), *([(b - x) / math.cos(t)] if kR else []), 99), roofm)
    else:
        _shingles(B, ye, e, p, fr, vm, roofm, .27, .40)
    B.add(_bx(round(b - a, 3), .15, .04), trim, ((a + b) / 2, ye - .13, e - .01))
    _gutter(B, a + .02, b - .02, ye + .02, e + .07, trim, .062)
    for s, k, x in ((-1, kL, a), (1, kR, b)):
        if (s < 0 and not roofends[0]) or (s > 0 and not roofends[1]):
            continue
        L = e - zw
        if k:                                                       # hipped end: a slope towards the side
            G = B.sub((x, 0, zw), 90 * s)                            # local x runs along the side; s > 0: x = -(z - zw)
            sg = -1 if s > 0 else 1
            f = lambda v, sg=sg: tuple(sorted((sg * -.02, sg * (L - v * math.cos(t)))))
            Q = np.array([(0, ye, 0), (sg * L, ye, 0), (0, yt, -L)]) - np.array([0, math.cos(t), math.sin(t)]) * .012
            G.add(Mesh(Q, [[0, 1, 2]] if sg > 0 else [[1, 0, 2]]), "ho_deck")
            if tin:
                _tin(G, ye, 0, p, min(0, sg * L), max(0, sg * L), lambda u, sg=sg: max(.02, (L - abs(u)) / math.cos(t)), roofm)
            else:
                _shingles(G, ye, 0, p, f, vm, roofm, .27, .40)
            G.add(_bx(round(L, 3), .15, .04), trim, (sg * L / 2, ye - .13, -.01))
            _caps(B, (x, ye + .05, e), (x - s * L, yt + .03, zw), roofm, s=.85)
        else:                                                       # shed end: closed with boards
            G = B.sub((x - s * (o - .02), 0, zw), 90 * s)
            sg = -1 if s > 0 else 1
            Z = zp + .1 - zw
            yy = top + .05
            tri = Mesh([(0, yy - .06, .0), (sg * Z, yy - .06, .0), (sg * Z, yy, 0), (0, yy + Z * math.tan(t), .0)], [[0, 1, 2], [0, 2, 3]] if sg > 0 else [[1, 0, 2], [2, 0, 3]], uv=[(0, 0), (1, 0), (1, .1), (0, .5)])
            G.add(tri, wall or trim)
            B.add(_bx(.045, .16, round(vm, 3), 0, False), trim, (x, (ye + yt) / 2 - .05, (e + zw) / 2), (p, 0, 0))
    # ceiling edge under the overhang
    B.add(Mesh([(a, ye - .03, zp), (b, ye - .03, zp), (b, ye - .03, e), (a, ye - .03, e)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (3, 0), (3, .3), (0, .3)]), trim)
    return dict(top=top, ze=ze, zp=zp, px=px, eave=ye, wall=yt, ceil=cy)


def _chimney(B, x, z, y0, y1, w=.72, d=.62, brick="ho_brick", pots=2):
    B.add(_bx(w, round(y1 - y0, 3), d, .012), brick, (x, y0, z))
    for k, (yy, g) in enumerate(((.42, .05), (.32, .10), (.20, .15))):
        B.add(_bx(round(w + g, 3), .10 if k < 2 else .12, round(d + g, 3), .012), brick, (x, y1 - yy, z))
    B.add(_bx(w + .24, .09, d + .24, .02), "ho_cement", (x, y1 - .06, z))
    for k in range(pots):
        B.add(lathe([(.11, 0), (.10, .20), (.125, .24), (.125, .30), (.085, .30), (.08, .12), (.001, .12)], 10), "ho_clay", (x + (k - (pots - 1) / 2) * .30, y1 + .03, z))
    B.add(_bx(w + .10, .05, d + .10), "ho_zinc", (x, y0 + (.0), z))


# ================================================================ plants
SPRING = ("#fbe7f0", "#f27da8", "#e2437a", "#fff8ef")
REDS = ("#e8352b", "#f4584a", "#ff8a6e")
MIXED = ("#f05a8c", "#ffd24a", "#fff6ec", "#a06be0", "#f0503a")


def _bloom(G, p, up, size, cols, eye=True):
    p, up = np.asarray(p, float).reshape(-1, 3), np.asarray(up, float).reshape(-1, 3)
    n, r = len(p), G.r
    if not n:
        return
    c = np.array([_lin(cols[int(k)]) for k in r.integers(0, len(cols), n)]) * r.uniform(.8, 1.1, n)[:, None]
    s, sp = size * r.uniform(.75, 1.25, n), r.uniform(0, 360, n)
    G.scat(_m_flower(), "ho_bloom", p, up=up, spin=sp, scale=s, color=c, shadow=False)
    if eye:
        u = up / (np.linalg.norm(up, axis=1, keepdims=True) + 1e-9)
        G.scat(_m_eye(), "ho_pollen", p + u * (s * .12)[:, None], up=up, scale=s, shadow=False)


def _shrub(G, p, r0=.55, seed=1, mat="ho_shrub", blooms=(), n=92, sq=.82, size=.365, leaf=.54, nb=20, bs=.068, fine=False):
    """round bush: dark heart, sprays of leaves, dark below and light on top, flowers"""
    r = np.random.default_rng(seed)
    p = np.array(p, float)
    c = p + [0, r0 * sq * .72, 0]
    G.add(_m_blob(8, 5, sq, .10, seed % 5), "ho_shrub_in", c, scale=r0 * .84)
    d = r.normal(0, 1, (n, 3))
    d[:, 1] = np.abs(d[:, 1]) * 1.0 - .42 * (r.random(n) < .5)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lump = 1 + .12 * np.sin(d[:, 0] * 5 + seed) * np.cos(d[:, 2] * 4 + seed)
    q = c + d * [r0, r0 * sq, r0] * (lump * r.uniform(.80, .98, n))[:, None]
    q[:, 1] = np.maximum(q[:, 1], p[1] + .02)
    t = np.clip(.62 + .42 * d[:, 1] + r.normal(0, .12, n), .42, 1.30)
    col = t[:, None] * np.stack([1 + .35 * (t - .7) + r.uniform(-.08, .08, n), np.ones(n), 1 - .15 * (t - .7)], 1)
    G.scat(_m_leaves(5, leaf, 58, fine), mat, q, up=d + [0, .35, 0] + r.normal(0, .25, (n, 3)), spin=r.uniform(0, 360, n), scale=r0 ** .5 * size * r.uniform(.7, 1.25, n), color=col)
    if blooms:
        d = r.normal(0, 1, (nb, 3))
        d[:, 1] = np.abs(d[:, 1]) + .1
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        lump = 1 + .12 * np.sin(d[:, 0] * 5 + seed) * np.cos(d[:, 2] * 4 + seed)
        _bloom(G, c + d * [r0, r0 * sq, r0] * lump[:, None] * 1.05, d + [0, .3, 0], bs, blooms)


def _hydrangea(G, p, r0=.55, seed=1, cols=("#7fa4f0", "#a98be8", "#5f86e0"), n=9):
    """bush with big round flower heads"""
    _shrub(G, p, r0, seed, size=.43, leaf=.62, n=76)
    r = np.random.default_rng(seed + 9)
    a = np.arange(n) * 2.4
    h = np.linspace(.95, .15, n)
    d = np.stack([np.cos(a) * np.sqrt(1 - h ** 2), h, np.sin(a) * np.sqrt(1 - h ** 2)], 1)
    c = np.array(p) + [0, r0 * .60, 0] + d * [r0 * 1.02, r0 * .86, r0 * 1.02]
    for k, q in enumerate(c):
        R = r.uniform(.12, .165)
        e = r.normal(0, 1, (15, 3)) + d[k] * 1.3
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        G.add(_m_blob(6, 4), "ho_shrub_in", q, scale=R * .8)
        _bloom(G, q + e * R, e, R * .53, [cols[k % len(cols)], cols[k % len(cols)], "#dfe4ff"], False)


def _fern(G, p, s=.45, seed=1, n=30, mat="ho_fern"):
    r = np.random.default_rng(seed)
    a = np.arange(n) * 137.5
    k = np.linspace(.62, 1.05, n)
    G.scat(_m_frond(), mat, np.tile(np.array(p, float), (n, 1)), np.stack([r.uniform(-8, 8, n), a, 26 - 30 * np.linspace(0, 1, n) + r.uniform(-6, 6, n)], 1), scale=s * k, color=_tones(r, n, .75, 1.2, .08))


def _hanging_fern(G, x, y, z, s=.42, seed=1, drop=.55):
    """basket of fern on three chains; y = the hook"""
    for k in range(3):
        a = k * 2.094 + .4
        G.add(tube([(x, y, z), (x + math.cos(a) * .15, y - drop, z + math.sin(a) * .15)], .006, 4, False), "ho_iron")
    G.add(lathe([(.001, -.17), (.10, -.155), (.155, -.05), (.17, .02), (.15, .02), (.001, .0)], 12), "ho_wood_dark", (x, y - drop - .03, z))
    _fern(G, (x, y - drop, z), s, seed, 38)


def _pot(G, x, y, z, r0=.17, seed=1, cols=REDS, mat="ho_clay", kind="flower"):
    G.add(lathe([(.001, 0), (r0 * .66, 0), (r0 * .92, r0 * 1.35), (r0 * 1.12, r0 * 1.38), (r0 * 1.14, r0 * 1.72), (r0 * .96, r0 * 1.72), (r0 * .9, r0 * 1.5), (.001, r0 * 1.5)], 14), mat, (x, y, z))
    if kind == "fern":
        _fern(G, (x, y + r0 * 1.5, z), r0 * 2.6, seed)
    elif kind == "ball":
        G.add(tube([(x, y + r0 * 1.4, z), (x, y + r0 * 3.2, z)], .02, 5), "ho_wood_dark")
        _shrub(G, (x, y + r0 * 2.9, z), r0 * 1.35, seed, n=110, sq=1.0, size=.24)
    else:
        _shrub(G, (x, y + r0 * 1.25, z), r0 * 1.45, seed, blooms=cols, n=54, size=.41, nb=15, bs=.052)


def _vine(G, path, seed=1, w=.10, n=130, blooms=(), size=.13, mat="ho_ivy", nb=0, face=None, fine=False):
    """climber along a list of points: stem, leaves facing outwards, flowers"""
    r = np.random.default_rng(seed)
    p = np.asarray(path, float)
    G.add(tube(p, np.linspace(.022, .008, len(p)), 5), "ho_wood_dark")
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    f = lambda m: np.stack([np.interp(r.uniform(0, L[-1], m), L, p[:, k]) if False else np.interp(q, L, p[:, k]) for k in range(3)], 1)
    q = np.sort(r.uniform(0, L[-1], n))
    c = f(n) + r.normal(0, w, (n, 3)) * [1, .8, 1]
    out = np.tile(np.array([0, .25, 1.0]) if face is None else np.array(face, float), (n, 1)) + r.normal(0, .55, (n, 3))
    if face is None or True:
        c += out / np.linalg.norm(out, axis=1, keepdims=True) * .05
    G.scat(_m_leaves(4, .62, 66, fine), mat, c, up=out, spin=r.uniform(0, 360, n), scale=size * r.uniform(.7, 1.3, n), color=_tones(r, n, .62, 1.25, .08))
    if nb:
        q = r.uniform(0, L[-1], nb)
        o = np.tile(np.array([0, .3, 1.0]) if face is None else np.array(face, float), (nb, 1)) + r.normal(0, .4, (nb, 3))
        _bloom(G, f(nb) + r.normal(0, w, (nb, 3)) + o * .09, o, .052, blooms or SPRING)


def _box_plants(G, x, y, z, w, seed, cols):
    """flowers that spill out of a window box"""
    r = np.random.default_rng(seed)
    n = int(50 * w)
    q = np.stack([x + r.uniform(-w / 2, w / 2, n), y + r.uniform(-.02, .13, n), z + r.uniform(-.09, .14, n)], 1)
    q[:, 1] -= np.maximum(q[:, 2] - z - .08, 0) * 2.2
    G.scat(_m_leaves(5, .54, 58, False), "ho_shrub", q, up=np.stack([r.normal(0, .4, n), np.ones(n), r.normal(.5, .4, n)], 1), spin=r.uniform(0, 360, n), scale=r.uniform(.10, .17, n), color=_tones(r, n, .6, 1.25, .08))
    m = int(24 * w)
    q = np.stack([x + r.uniform(-w / 2, w / 2, m), y + r.uniform(.08, .20, m), z + r.uniform(-.06, .15, m)], 1)
    _bloom(G, q, np.stack([r.normal(0, .4, m), np.full(m, .8), np.full(m, .9)], 1), .055, cols)


# ================================================================ porch furniture, lanterns
def _lantern(F, x, y, z, s=1.0):
    """lantern on the wall (z = the wall)"""
    F.add(_bx(.10 * s, .16 * s, .02), "ho_iron", (x, y, z + .01))
    F.add(tube([(x, y + .12 * s, z), (x, y + .20 * s, z + .08 * s), (x, y + .16 * s, z + .14 * s)], .010, 5), "ho_iron")
    F.add(lathe([(.045 * s, -.12 * s), (.065 * s, .06 * s)], 6, False), "ho_lampglass", (x, y + .06 * s, z + .14 * s), shadow=False)
    F.add(lathe([(.001, .13 * s), (.02 * s, .11 * s), (.095 * s, .055 * s), (.001, .05 * s)], 6, False), "ho_iron", (x, y + .06 * s, z + .14 * s))
    F.add(lathe([(.001, -.17 * s), (.055 * s, -.13 * s), (.055 * s, -.115 * s), (.001, -.115 * s)], 6, False), "ho_iron", (x, y + .06 * s, z + .14 * s))


def _rocker(B, name, p, yaw=0, mat="ho_paint", col="#ffffff"):
    """rocking chair; node <name>: pivot at the middle of the curve of its runners (1.15 m over the floor), so rot x = -9..9 rocks it on the floor"""
    m = mat if mat != "ho_paint" else _tint(B.S, "ho_paint", col)
    R = 1.15
    A = B.on(name, (p[0], p[1] + R + .03, p[2]), yaw)
    q = lambda x, y, z: (x, y - R - .03, z)
    for s in (-1, 1):
        a = np.linspace(-.50, .56, 9)
        A.add(tube(np.stack([np.full(9, s * .25), -np.cos(a) * R, -np.sin(a) * R], 1), .024, 6), m)
        for z, h in ((.20, .62), (-.20, .42)):
            A.add(tube([q(s * .25, .05, z), q(s * .25, h, z * 1.05)], .020, 6), m)
        A.add(_bx(.075, .028, .52, .008), m, q(s * .27, .62, .02))
        A.add(tube([q(s * .23, .40, -.20), q(s * .235, .80, -.31), q(s * .23, 1.22, -.44)], [.022, .021, .018], 6), m)
        A.add(tube([q(s * .25, .24, .20), q(s * .25, .24, -.20)], .014, 5), m)
    for k in range(6):
        A.add(_bx(.48, .022, .066, .006), m, q(0, .40 + .012 * abs(k - 2.5) * .5, .20 - k * .078))
    for z in (.20, -.20):
        A.add(tube([q(-.25, .22, z), q(.25, .22, z)], .014, 5), m)
    for k in range(5):
        x = (k - 2) * .088
        A.add(_bv(.058, .74, .016, .004), m, q(x, .46, -.235), (-15.5, 0, 0))
    A.add(_bx(.50, .11, .03, .012), m, q(0, 1.16, -.43), (-15, 0, 0))
    A.add(_bx(.44, .06, .44, .025), _tint(B.S, "ho_paint", "#d8553f"), q(0, .425, .01))
    return name


def _swing(B, name, p, w=1.35, drop=1.7, col="#ffffff"):
    """swing bench on chains; node <name>: pivot at the hooks, rot x = -12..12 swings it"""
    m = _tint(B.S, "ho_paint", col)
    A = B.on(name, p)
    y = -drop
    for k in range(5):
        A.add(_bx(w, .026, .085, .008), m, (0, y, .20 - k * .096))
    for k in range(4):
        A.add(_bx(w, .075, .024, .008), m, (0, y + .12 + k * .105, -.23 - k * .028), (-14, 0, 0))
    for s in (-1, 1):
        x = s * (w / 2 - .07)
        A.add(_bx(.05, .05, .52), m, (x, y - .05, 0))
        A.add(_bv(.05, .58, .035), m, (x, y, -.26), (-14, 0, 0))
        A.add(_bv(.05, .26, .05), m, (x, y, .19))
        A.add(_bx(.075, .026, .50, .008), m, (x, y + .26, -.01))
        n = 12
        for z in (.20, -.30):
            t = np.linspace(0, 1, n)
            A.scat(_m_link(), "ho_iron", np.stack([np.full(n, x), y + .27 + t * (drop - .27), z * (1 - t)], 1), np.stack([np.full(n, deg(math.atan2(-z, drop))), (np.arange(n) % 2) * 90., np.zeros(n)], 1), scale=(drop - .2) / n * 1.18)
    A.add(_bx(w * .34, .22, .10, .045), _tint(B.S, "ho_paint", "#5fa3c9"), (-w * .22, y + .06, -.13), (-16, 8, 5))
    A.add(_bx(w * .34, .22, .10, .045), _tint(B.S, "ho_paint", "#f0c04a"), (w * .20, y + .06, -.13), (-16, -6, -4))


@functools.lru_cache(None)
def _m_link():
    a = np.linspace(0, 2 * math.pi, 6)
    return tube(np.stack([np.cos(a) * .24, np.sin(a) * .5, 0 * a], 1), .075, 3, False)


# ================================================================ the houses
def _start(S, at, yaw, name, kind, wall, roof=None, door=None, shut=None):
    mats(S)
    B = _B(S, at, yaw, rng=np.random.default_rng(sum(map(ord, name)) * 7))
    m = {k: f"ho_{kind}_{k}" for k in ("wall", "roof", "door", "shut")}
    if name != kind:                                                # a second house of the same kind gets its own materials
        for k in m:
            n = f"ho_{name}_{k}"
            S.mats.setdefault(n, dict(S.mats[m[k]]))
            m[k] = n
    for k, c in (("wall", wall), ("roof", roof), ("door", door), ("shut", shut)):
        if c:
            S.mats[m[k]]["color"] = c
    G = B.on(name + "_garden")
    return B, G, m


def house_yellow(S, at=(0, 0, 0), yaw=0, name="yellow", wall=None, lamp=True, garden=True, roof=None, door=None, shut=None, seats=True, chimney=True):
    """warm yellow one-storey house: tall grey hipped roof, white front gable with a louvred vent, porch with square columns, brick base"""
    B, G, m = _start(S, at, yaw, name, "yellow", wall, roof, door, shut)
    w, d, y0, h, p = 9.6, 7.0, .50, 3.35, 43
    top = y0 + h
    bx, bw, bd = -2.65, 3.9, 1.3                                     # the front bay
    f_ = d / 2
    t = math.tan(rad(p))
    y = y0 + .62

    def front(F):
        hs = [_win(F, 2.55, y, 1.0, 1.75, inside="lamp"), _win(F, 3.95, y, 1.0, 1.75), _door(F, .55, y0 + .02, name, m["door"], 1.05, 2.25)]
        _lantern(F, 1.42, y0 + 1.55, .02)
        return hs + [(bx - bw / 2 + .02, bx + bw / 2 - .02, 0, 99)]
    side = lambda xs: (lambda F: [_win(F, x, y, 1.0, 1.7, inside=k, shut=None) for x, k in xs])
    _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side(((-2.0, "curtain"), (1.6, "blind"))), r=side(((-2.0, "blind"), (.0, "curtain"), (2.0, "curtain"))), b=side(((-3.4, "blind"), (-1.4, "curtain"), (3.2, "curtain")))))
    _hip_roof(B, w / 2, d / 2, top, p, .5, m["roof"], bare=(0,))
    # front bay with the white gable
    C = B.sub((bx, 0, f_ + bd / 2 - .2))
    C.add(_bx(bw + .05, y0 + .12, bd + .45, .01), "ho_brick", (0, -.15, 0))
    C.add(_bx(bw + .10, .10, bd + .50, .012), "ho_trim", (0, y0 - .07, 0))
    F = B.sub((bx, 0, f_ + bd))
    hs = [_win(F, -.58, y, 1.0, 1.75, inside="curtain"), _win(F, .58, y, 1.0, 1.75, inside="curtain")]
    F.add(_bx(2.75, .22, .26, .014), "ho_trim", (0, y - .33, .16))
    F.add(_bx(2.85, .045, .32, .01), "ho_trim", (0, y - .125, .16))
    for s in (-1, 0, 1):
        F.add(_bx(.06, .16, .20), "ho_trim", (s * 1.15, y - .47, .10))
    _clap(F, -bw / 2, bw / 2, y0 + .03, top, m["wall"], hs)
    for s in (-1, 1):
        F.add(_bv(.16, h, .16, .01), "ho_trim", (s * (bw / 2 - .04), y0, -.04))
        E = B.sub((bx + s * bw / 2, 0, f_ + bd / 2), 90 * s)
        _clap(E, -bd / 2, bd / 2, y0 + .03, top, m["wall"])
        E.add(_bx(bd, .22, .05), "ho_trim", (0, top - .20, .028))
    _gable_wall(F.sub((0, 0, .02)), bw / 2 + .02, top, p, "ho_gable", ex=.17)
    F.add(_bx(bw + .06, .16, .14, .012), "ho_trim", (0, top - .08, .06))
    F.add(_bx(bw + .12, .05, .22, .01), "ho_trim", (0, top + .08, .09))
    _louvre(F.sub((0, 0, .03)), 0, top + .42, .62, .86)
    R = B.sub((bx, 0, 0), -90)
    back = lambda yy: f_ - (yy - top) / t - .30
    _gable_roof(R, -1, f_ + bd + .30, bw / 2, top, p, .46, m["roof"], back=back, rakes=(False, True), gut=False)
    # porch
    q = _porch(B, bx + bw / 2 + .02, w / 2 + .05, f_, 2.35, y0, 2.34, [bx + bw / 2 + .22, 1.40, 3.1, w / 2], "square", m["roof"], p=11, door=.55, stepw=1.45, turned=False, roofends=(False, True), sides=(False, True), bricksteps=True, over=.36)
    if chimney:
        _chimney(B, 2.3, -1.2, top + 1.1, top + 4.1, .80, .66)
    _vents(B, 0.001, d, y0)
    if seats:
        _rocker(B, name + "_rocker", (2.45, y0, f_ + .95), 12, col="#ffffff")
    if lamp:
        B.lamp((1.42, y0 + 1.6, f_ + .6), 5, 7)
    if garden:
        _box_plants(G, bx, y - .10, f_ + bd + .17, 2.6, 5, REDS + ("#ffffff",))
        for k, x in enumerate((-4.35, -3.45, -2.6, -1.75)):
            (_hydrangea if k % 2 else _shrub)(G, (x, 0, f_ + bd + .62 + .1 * (k % 2)), .48 + .06 * (k % 2), 11 + k)
        for k, x in enumerate((2.0, 2.95, 3.95, 4.7)):
            _shrub(G, (x, 0, f_ + 2.35 + .50), .42 + .05 * (k % 2), 21 + k, blooms=SPRING if k % 2 else ())
        _pot(G, 1.62, y0, f_ + .42, .17, 3)
        _pot(G, -.34, y0, f_ + .46, .15, 4)
        _hanging_fern(G, 2.24, y0 + 2.34, f_ + 2.10, .40, 6, .42)
        _hanging_fern(G, 3.95, y0 + 2.34, f_ + 2.10, .40, 7, .42)
        for k, z in enumerate((-2.4, -.6, 1.2)):
            _shrub(G, (w / 2 + .62, 0, z), .55, 31 + k, n=46, size=.50)
    _spot(S, name + "_porch", B.pt((1.35, y0, f_ + 1.2)), yaw)
    _spot(S, name + "_step", B.pt((.55, 0, f_ + 3.7)), yaw)


def house_cape(S, at=(0, 0, 0), yaw=0, name="cape", wall=None, lamp=True, garden=True, roof=None, door=None, shut=None, seats=True, chimney=True):
    """cream storey-and-a-half cottage: steep dark roof, two white dormers, dark red shutters, white doorway with a small gable"""
    B, G, m = _start(S, at, yaw, name, "cape", wall, roof, door, shut)
    w, d, y0, h, p = 10.4, 6.6, .42, 2.62, 47
    top, f_, t = y0 + h, d / 2, math.tan(rad(p))
    y = y0 + .68

    def front(F):
        return [_win(F, x, y, .92, 1.40, shut=m["shut"], inside=k, cap=False) for x, k in ((-4.02, "curtain"), (-2.02, "lamp"), (2.02, "curtain"), (4.02, "blind"))] + [_door(F, 0, y0 + .02, name, m["door"], 1.0, 2.05, glass=0, pilaster=True)]
    end = lambda F: [_win(F, x, y, .92, 1.40, inside=k) for x, k in ((-1.7, "curtain"), (1.7, "blind"))]
    _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=end, r=end, b=lambda F: [_win(F, x, y, .92, 1.40) for x in (-3.6, -1.2, 1.2, 3.6)]), frieze=False)
    for s in (-1, 1):
        F = B.sub((s * w / 2, 0, 0), 90 * s)
        a = [_win(F, 0, top + .55, .80, 1.2, inside="curtain")]
        _clap(F, -f_, f_, top, top + f_ * t - .02, m["wall"], a, clip=lambda q: (-max(.001, f_ - (q - top) / t), max(.001, f_ - (q - top) / t)))
        _louvre(F.sub((0, 0, .02)), 0, top + 2.35, .36, .36, kind="round")
    _gable_roof(B, -w / 2 - .22, w / 2 + .22, f_, top, p, .30, m["roof"], tails=False, far=True, spout=(-w / 2 - .02, w / 2 + .02))
    # dormers
    for k, x in enumerate((-2.55, 2.55)):
        zf, dw = 2.05, 1.5
        yb = top + (f_ - zf) * t
        yt = yb + 1.28
        F = B.sub((x, 0, zf))
        hs = [_win(F, 0, yb + .20, .84, .98, inside=("curtain", "blind")[k], cap=False)]
        _clap(F, -dw / 2, dw / 2, yb - .1, yt, "ho_gable", hs)
        _gable_wall(F, dw / 2, yt, 42, "ho_gable")
        for s in (-1, 1):
            F.add(_bv(.12, 1.40, .12, .01), "ho_trim", (s * (dw / 2 - .03), yb - .12, -.03))
            E = B.sub((x + s * dw / 2, 0, zf - .75), 90 * s)
            _clap(E, -.75, .75, yb - .1, yt, "ho_gable")
        F.add(_bx(dw + .20, .10, .10, .01), "ho_trim", (0, yt - .06, .05))
        F.add(_bx(dw + .1, .05, .30), "ho_zinc", (0, yb - .04, .12), (p, 0, 0))
        _gable_roof(B.sub((x, 0, 0), -90), -2, zf + .22, dw / 2, yt, 42, .20, m["roof"], back=lambda q: f_ - (q - top) / t - .22, rakes=(False, True), gut=False, tails=False, ex=.21, wd=.28)
    if chimney:
        _chimney(B, 1.0, -.55, top + f_ * t - 1.0, top + f_ * t + 1.15, 1.0, .72)
    # doorway: little gable on brackets, brick stoop, iron rails
    F = B.sub((0, 0, f_))
    _gable_roof(F.sub((0, 0, 0), -90), -.02, .76, .92, y0 + 2.62, 34, .10, m["roof"], rakes=(False, True), gut=False, tails=False, ex=.2, wd=.26)
    _gable_wall(F.sub((0, 0, .62)), .90, y0 + 2.62, 34, "ho_gable")
    F.add(_bx(1.90, .13, .76, .012), "ho_trim", (0, y0 + 2.51, .38))
    for s in (-1, 1):
        F.add(_m_bracket(.42), "ho_trim", (s * .80, y0 + 2.52, .06), (0, -90, 0))
    F.add(_bx(2.3, y0 + .10, 1.35, .012), "ho_brick", (0, -.12, .68))
    F.add(_bx(2.38, .06, 1.43, .014), "ho_cement", (0, y0 - .05, .68))
    F.add(_bx(1.9, .24 + .1, .36, .012), "ho_brick", (0, -.12, 1.52))
    F.add(_bx(1.98, .05, .42, .014), "ho_cement", (0, .21, 1.52))
    for s in (-1, 1):
        X = s * 1.06
        F.add(tube([(X, y0, 1.28), (X, y0 + .86, 1.28), (X, y0 + .86, .10)], .018, 6), "ho_iron")
        F.add(tube([(X, y0 + .86, 1.26), (X, .74, 1.86), (X, .70, 1.93)], .018, 6), "ho_iron")
        F.add(tube([(X, .0, 1.86), (X, .76, 1.86)], .018, 6), "ho_iron")
        for z in np.arange(.2, 1.25, .13):
            F.add(_bv(.014, .84, .014), "ho_iron", (X, y0, z))
        F.add(_m_blob(7, 4), "ho_brass", (X, y0 + .90, 1.28), scale=.035)
    _lantern(F, -1.12, y0 + 1.50, .02)
    _lantern(F, 1.12, y0 + 1.50, .02)
    F.add(_bx(.85, .02, .5), "ho_cord", (0, y0 + .012, .48))
    if lamp:
        B.lamp((0, y0 + 1.7, f_ + .9), 5, 7)
    if garden:
        for s in (-1, 1):
            _pot(G, s * .84, y0 + .01, f_ + .98, .17, 5 + s, kind="ball")
            for k, x in enumerate((1.75, 2.75, 3.75, 4.75)):
                _shrub(G, (s * x, 0, f_ + .72 - .06 * (k % 2)), .47 - .05 * (k % 2), 40 + k * 3 + s, blooms=(("#ffffff", "#ffe3ec") if k % 2 else ()), n=135, nb=22)
        for k, z in enumerate((-2, 0, 2)):
            _shrub(G, (w / 2 + .6, 0, z), .52, 61 + k, n=46, size=.50)
    _spot(S, name + "_step", B.pt((0, 0, f_ + 2.6)), yaw)


def house_white(S, at=(0, 0, 0), yaw=0, name="white", wall=None, lamp=True, garden=True, roof=None, door=None, shut=None, seats=True, chimney=True):
    """low white cottage: hipped dark roof, tall brick chimney on the end wall, porch on brick piers, bright red door"""
    B, G, m = _start(S, at, yaw, name, "white", wall, roof, door, shut)
    w, d, y0, h, p = 10.6, 6.6, .48, 2.72, 31
    top, f_, t = y0 + h, d / 2, math.tan(rad(p))
    y, pc = y0 + .72, 1.5

    def front(F):
        hs = [_win(F, x, y, .92, 1.45, inside=k, shut=s) for x, k, s in ((-3.15, "lamp", None), (4.35, "curtain", m["shut"]))]
        hs += [_win(F, x, y, .62, 1.45, inside="curtain", bars=1) for x in (-4.05, -2.25)]
        for s, x in ((-1, -4.05), (1, -2.25)):
            _shutter(F, x + s * (.31 + .115 + .235), y - .03, .44, 1.53, m["shut"])
        _lantern(F, pc + .95, y0 + 1.5, .02)
        return hs + [_door(F, pc, y0 + .02, name, m["door"], 1.05, 2.1), _win(F, pc - 1.35, y + .1, .62, 1.3, inside="curtain", bars=1, cap=False)]
    side = lambda xs: (lambda F: [_win(F, x, y, .92, 1.45, inside=k) for x, k in xs])
    _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side(((2.2, "blind"),)), r=side(((-1.7, "curtain"), (1.7, "blind"))), b=side(((-3.6, "blind"), (-1.0, "curtain"), (2.6, "curtain")))))
    _hip_roof(B, w / 2, d / 2, top, p, .44, m["roof"])
    _porch(B, pc - 2.15, pc + 2.15, f_, 2.15, y0, 2.20, [pc - 2.15, pc + 2.15], "pier", m["roof"], roof="gable", door=pc, stepw=1.7, bricksteps=True, turned=False)
    yy = y0 + 2.20 + .24
    _gable_roof(B.sub((pc, 0, 0), -90), 0, f_ + 2.0 + .26, 2.15, yy, p, .42, m["roof"], back=lambda q: f_ - (q - top) / t - .25, rakes=(False, True))
    F = B.sub((pc, 0, f_ + 2.0))
    _gable_wall(F, 2.15, yy, p, m["wall"])
    F.add(_bx(4.4, .14, .14, .012), "ho_trim", (0, yy - .07, .05))
    _louvre(F.sub((0, 0, .02)), 0, yy + .28, .60, .60, kind="round")
    for s in (-1, 1):                                               # knee braces under the porch gable
        F.add(_bx(.09, .09, .40, .01), "ho_trim", (s * 1.7, yy - .02, .16), (-38, 0, 0))
    # chimney on the left end
    x = -w / 2 - .32
    B.add(_bx(.72, 2.1, 1.7, .014), "ho_brick", (x, -.12, -.5))
    V = [(sx * a, yv, sz * b - .5) for yv, a, b in ((1.98, .36, .85), (2.55, .33, .42)) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    q = _flat(V, [q for k in range(4) for q in ([k, (k + 1) % 4, 4 + (k + 1) % 4], [k, 4 + (k + 1) % 4, 4 + k])])
    q.uv = np.stack([q.v[:, 2] + q.v[:, 0], q.v[:, 1]], 1)
    B.add(q, "ho_brick", (x, 0, 0))
    if chimney:
        _chimney(B, x, -.5, 2.5, 5.7, .66, .84)
    if lamp:
        B.lamp((pc + .6, y0 + 1.75, f_ + .9), 5, 7)
    if seats:
        _bench_small(B, (pc - 1.25, y0, f_ + .55), 0)
    if garden:
        _vine(G, [(x + .1, .0, .42), (x + .15, .8, .40), (x + .05, 1.6, .38), (x + .12, 2.3, .10), (x + .02, 3.1, -.05), (x + .1, 3.9, -.06)], 3, .20, 230, size=.17)
        for k, xx in enumerate((-4.7, -3.75, -2.8, -1.85, -1.0)):
            (_shrub if k % 2 else _hydrangea)(G, (xx, 0, f_ + .70), .46, 70 + k)
        for k, xx in enumerate((4.05, 4.95)):
            _shrub(G, (xx, 0, f_ + .66), .46, 80 + k, blooms=SPRING)
        for s in (-1, 1):
            _pot(G, pc + s * 1.55, y0, f_ + 1.35, .18, 8 + s, REDS)
            if s > 0:                                             # the other one would hang in front of the big street tree
                _hanging_fern(G, pc + s * 1.15, y0 + 2.24, f_ + 1.9, .38, 9 + s, .40)
        for k, z in enumerate((-2, 0, 2)):
            _shrub(G, (w / 2 + .6, 0, z), .52, 91 + k, n=46, size=.50)
    _spot(S, name + "_porch", B.pt((pc - .2, y0, f_ + 1.2)), yaw)
    _spot(S, name + "_step", B.pt((pc, 0, f_ + 3.6)), yaw)


def _bench_small(B, p, yaw):
    A = B.sub(p, yaw)
    m = _tint(B.S, "ho_paint", "#4f8f86")
    for k in range(4):
        A.add(_bx(1.05, .03, .09, .008), m, (0, .42, .16 - k * .105))
    for k in range(3):
        A.add(_bx(1.05, .09, .025, .008), m, (0, .54 + k * .125, -.22 - k * .025), (-10, 0, 0))
    for s in (-1, 1):
        A.add(_bv(.05, .42, .05), m, (s * .46, 0, .16))
        A.add(_bv(.05, .92, .05), m, (s * .46, 0, -.21), (-5, 0, 0))
        A.add(_bx(.06, .03, .42, .008), m, (s * .46, .62, -.02))
        A.add(_bv(.04, .2, .04), m, (s * .46, .42, .16))


def house_blue(S, at=(0, 0, 0), yaw=0, name="blue", wall=None, lamp=True, garden=True, roof=None, door=None, shut=None, seats=True, chimney=True):
    """tall light-blue house: white trimmed gable with fish-scale shingles and a round-topped window, porch with turned posts, spindles and a swing"""
    B, G, m = _start(S, at, yaw, name, "blue", wall, roof, door, shut)
    w, d, y0, h, p = 6.9, 8.6, .62, 5.75, 47
    top, f_, t = y0 + h, d / 2, math.tan(rad(p))
    y1, y2 = y0 + .66, y0 + 3.55

    def front(F):
        hs = [_win(F, x, y2, .98, 1.55, inside=k) for x, k in ((-2.05, "curtain"), (0, "lamp"), (2.05, "curtain"))]
        hs += [_win(F, x, y1, .98, 1.65, inside=k) for x, k in ((.55, "curtain"), (2.05, "lamp"))] + [_door(F, -1.75, y0 + .02, name, m["door"], 1.05, 2.25)]
        _lantern(F, -.72, y0 + 1.6, .02)
        F.add(_bx(w + .04, .20, .06, .008), "ho_trim", (0, y0 + 3.12, .03))
        return hs
    side = lambda xs: (lambda F: [_win(F, x, yy, .92, 1.5, inside=k) for x, k in xs for yy in (y1, y2)])
    _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side(((-2.2, "blind"), (1.6, "blind"))), r=side(((1.9, "curtain"),)), b=side(((.4, "blind"),))))
    D = w / 2
    for z, yw in ((f_, 0), (-f_, 180)):
        F = B.sub((0, 0, z), yw)
        if yw:
            _gable_wall(F, D, top, p, m["wall"])
            continue
        F.add(Mesh([(-D, top, .01), (D, top, .01), (0, top + D * t, .01)], [[0, 1, 2]]), "ho_scale")
        _shingles(F, top + .16, .02, 90, lambda v: (-(D - (v + .16) / t) + .02, D - (v + .16) / t - .02), D * t - .45, "ho_scale", .28, .31, .022, True, .3, (.88, 1.10))
        F.add(_bx(w + .10, .20, .13, .012), "ho_trim", (0, top - .10, .06))
        F.add(_bx(w + .16, .06, .22, .012), "ho_trim", (0, top + .10, .09))
        # attic window with a round head
        E = F.sub((0, 0, .055))
        _win(E, 0, top + .72, .90, 1.05, cap=False, inside="curtain")
        a = np.linspace(0, math.pi, 13)
        E.add(extrude([(math.cos(q) * .56, math.sin(q) * .50) for q in a], .08), "ho_trim", (0, top + 1.86, .045))
        E.add(extrude([(math.cos(q) * .40, .05 + math.sin(q) * .35) for q in a], .02), "ho_inside", (0, top + 1.86, .085))
        for q in (45, 90, 135):
            E.add(_bv(.03, .38, .03), "ho_trim", (0, top + 1.89, .10), (0, 0, q - 90))
        # sawn work in the peak
        yr = top + D * t
        H = B.sub((0, 0, f_ + .40))
        H.add(_bx(2.3, .10, .08, .01), "ho_trim", (0, yr - 1.32, 0))
        H.add(_bv(.10, 1.25, .08, .01), "ho_trim", (0, yr - 1.42, 0))
        for s in (-1, 1):
            a = np.linspace(.05, math.pi * .5, 9)
            H.add(tube(np.stack([s * (.10 + .75 * np.sin(a)), yr - 1.25 + .85 * np.cos(a) * .9, 0 * a], 1), .035, 6), "ho_trim")
        H.add(_m_blob(8, 5), "ho_trim", (0, yr - 1.48, 0), scale=.09)
    _gable_roof(B.sub((0, 0, 0), -90), -f_ - .42, f_ + .46, D, top, p, .42, m["roof"], spout=(-f_ + .1,), ex=.37, wd=.54)
    q = _porch(B, -w / 2 - .05, w / 2 + .05, f_, 2.2, y0, 2.42, [-w / 2, -2.55 + .05, -.98, .95, w / 2], "turned", m["roof"], p=12, door=-1.75, stepw=1.35, spindles=True, brack=True, over=.36)
    if chimney:
        _chimney(B, -1.5, -1.6, top + 1.2, top + D * t + .9, .72, .62)
    if seats:
        _swing(B, name + "_swing", (2.15, y0 + 2.50, f_ + 1.0), 1.4, 2.02)
    if lamp:
        B.lamp((-.72, y0 + 1.7, f_ + .7), 5, 7)
    if garden:
        for k, x in enumerate((-.35, .5, 1.4, 2.3, 3.2)):
            (_hydrangea if k % 2 else _shrub)(G, (x, 0, f_ + 2.2 + .55), .44, 110 + k)
        _shrub(G, (-3.25, 0, f_ + 2.2 + .55), .42, 120, blooms=SPRING)
        _pot(G, -.80, y0, f_ + 1.72, .17, 12, ("#ffd24a", "#ff9a3a"))
        _vine(G, [(w / 2 - .02, .0, f_ + 2.12), (w / 2 - .10, .9, f_ + 2.16), (w / 2 - .02, 1.7, f_ + 2.12), (w / 2 - .1, 2.5, f_ + 2.16), (w / 2 - .5, 3.0, f_ + 2.24), (w / 2 - 1.2, 3.12, f_ + 2.26)], 5, .13, 112, ("#a06be0", "#c79bf0", "#8a4fd0"), .175, nb=36)
        _hanging_fern(G, 0, y0 + 2.18, f_ + 2.0, .38, 14, .30)
        for s in (-1, 1):
            for k, z in enumerate((-1.2, 2.6)):
                _shrub(G, (s * (w / 2 + .55), 0, z), .54, 130 + k + 9 * s, n=32, size=.60)
    _spot(S, name + "_porch", B.pt((-1.0, y0, f_ + 1.2)), yaw)
    _spot(S, name + "_step", B.pt((-1.75, 0, f_ + 3.9)), yaw)


def house_old(S, at=(0, 0, 0), yaw=0, kind=0, name=None, wall=None, lamp=True, garden=True, roof=None, door=None, shut=None, seats=True, chimney=True):
    """small worn wooden houses of an earlier time. kind: 0 faded grey, narrow, front gable; 1 mauve with a side wing and a leaning shed; 2 ochre, four-sided tin roof, chimney in the middle; 3 dull green, broad, shingle roof, woodpile"""
    kd = f"old{kind}"
    name = name or kd
    B, G, m = _start(S, at, yaw, name, kd, wall, roof, door, shut)
    tr, bk = "ho_trim_old", "ho_brick_old"
    y0 = .50
    if kind == 0:
        w, d, h, p = 4.8, 7.6, 2.85, 40
        top, f_, t = y0 + h, d / 2, math.tan(rad(p))
        y = y0 + .72

        def front(F):
            return [_win(F, 1.15, y, .85, 1.45, tr, m["shut"], "curtain"), _door(F, -1.05, y0 + .02, name, m["door"], .95, 2.05, tr, glass=2)]
        side = lambda F: [_win(F, x, y, .85, 1.45, tr, inside=k) for x, k in ((-2.3, "curtain"), (0, "blind"), (2.3, "curtain"))]
        _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side, r=side, b=lambda F: [_win(F, 0, y, .85, 1.4, tr)]), tr, bk, frieze=False)
        for z, yw in ((f_, 0), (-f_, 180)):
            _gable_wall(B.sub((0, 0, z), yw), w / 2, top, p, m["wall"])
        F = B.sub((0, 0, f_ + .02))
        F.add(_bx(w + .2, .14, .10, .01), tr, (0, top - .05, .05))
        _louvre(F, 0, top + .52, .62, .80, tr, "diamond")
        _gable_roof(B.sub((0, 0, 0), -90), -f_ - .35, f_ + .40, w / 2, top, p, .38, m["roof"], tr, tin=True, gut=False)
        _porch(B, -w / 2, w / 2, f_, 1.75, y0, 2.18, [-w / 2, -.25, w / 2], "slim", m["roof"], tr, "shed", 12, -1.05, 1.15, False, .32, bk, True, brack=True, rails=True, wall=m["wall"])
        if chimney:
            _chimney(B, .9, -1.4, top + .6, top + w / 2 * t + .9, .56, .56, bk, 1)
        if garden:
            woodpile(S, B.pt((w / 2 + .75, 0, -.6)), yaw + 90, 2.4, 1.05)
            for k, x in enumerate((.35, 1.2, 2.05)):
                _shrub(G, (x, 0, f_ + 1.75 + .45), .38, 210 + k, blooms=MIXED if k % 2 else (), n=110)
            _pot(G, .0, y0, f_ + 1.40, .15, 3, REDS)
        deep = f_ + 1.75
    elif kind == 1:
        w, d, h, p = 7.6, 5.4, 2.8, 38
        top, f_, t = y0 + h, d / 2, math.tan(rad(p))
        y, bw, bd, bx = y0 + .72, 3.2, 1.5, -2.2

        def front(F):
            return [_win(F, 2.75, y, .85, 1.45, tr, m["shut"], "lamp"), _door(F, .55, y0 + .02, name, m["door"], .95, 2.05, tr, glass=2), (-9, bx + bw / 2 - .02, 0, 99)]
        side = lambda F: [_win(F, x, y, .85, 1.45, tr, inside="curtain") for x in (-1.3, 1.3)]
        _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side, r=side, b=side), tr, bk, frieze=False)
        for s in (-1, 1):
            E = B.sub((s * w / 2, 0, 0), 90 * s)
            _gable_wall(E, f_, top, p, m["wall"])
            _louvre(E, 0, top + .6, .5, .66, tr, "diamond")
        _gable_roof(B, -w / 2 - .32, w / 2 + .32, f_, top, p, .36, m["roof"], tr, tin=True, gut=False)
        F = B.sub((bx, 0, f_ + bd))
        C = B.sub((bx, 0, f_ + bd / 2 - .1))
        C.add(_bx(bw + .05, y0 + .12, bd + .25, .01), bk, (0, -.15, 0))
        C.add(_bx(bw + .10, .10, bd + .30, .012), tr, (0, y0 - .07, 0))
        hs = [_win(F, -.52, y, .82, 1.45, tr, None, "curtain"), _win(F, .52, y, .82, 1.45, tr, None, "curtain")]
        _clap(F, -bw / 2, bw / 2, y0 + .03, top, m["wall"], hs)
        _gable_wall(F, bw / 2, top, p, m["wall"])
        F.add(_bx(bw + .2, .14, .10, .01), tr, (0, top - .05, .05))
        _louvre(F.sub((0, 0, .02)), 0, top + .30, .48, .62, tr, "diamond")
        for s in (-1, 1):
            F.add(_bv(.14, h, .14, .01), tr, (s * (bw / 2 - .03), y0, -.03))
            _clap(B.sub((bx + s * bw / 2, 0, f_ + bd / 2), 90 * s), -bd / 2, bd / 2, y0 + .03, top, m["wall"])
        R = B.sub((bx, 0, 0), -90)
        _gable_roof(R, f_ - bw / 2 - .1, f_ + bd + .36, bw / 2, top, p, .36, m["roof"], tr, tin=True, gut=False, rakes=(False, True))
        _porch(B, bx + bw / 2 + .02, w / 2, f_, 1.9, y0, 2.14, [bx + bw / 2, 1.45, w / 2], "slim", m["roof"], tr, "shed", 11, .45, 1.1, False, .30, bk, True, brack=True, sides=(False, True), roofends=(False, True), wall=m["wall"])
        if chimney:
            _chimney(B, 1.4, -.5, top + 1.2, top + f_ * t + 1.0, .60, .60, bk, 1)
        shed(S, B.pt((w / 2 + 1.7, -.10, -4.6)), yaw + 4, lean=1.2)
        if garden:
            for k, x in enumerate((-3.4, -2.5, -1.6)):
                _shrub(G, (x, 0, f_ + bd + .5), .42, 230 + k, blooms=SPRING if k % 2 else (), n=120)
            for k, x in enumerate((2.0, 3.0)):
                _shrub(G, (x, 0, f_ + 1.9 + .45), .38, 236 + k, blooms=MIXED, n=110)
        deep = f_ + 1.9
    elif kind == 2:
        w, d, h, p = 7.2, 6.6, 2.8, 40
        top, f_, t = y0 + h, d / 2, math.tan(rad(p))
        y = y0 + .72

        def front(F):
            return [_win(F, -2.2, y, .88, 1.5, tr, m["shut"], "curtain"), _win(F, 2.2, y, .88, 1.5, tr, m["shut"], "lamp"), _door(F, 0, y0 + .02, name, m["door"], .98, 2.1, tr, glass=2)]
        side = lambda F: [_win(F, x, y, .85, 1.45, tr, inside="curtain") for x in (-1.7, 1.7)]
        _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side, r=side, b=side), tr, bk, frieze=False)
        _hip_roof(B, w / 2, d / 2, top, p, .42, m["roof"], tr, tin=True, gut=False)
        _porch(B, -w / 2, w / 2, f_, 1.9, y0, 2.16, [-w / 2, -1.05, 1.05, w / 2], "slim", m["roof"], tr, "hip", 11, 0, 1.3, False, .32, bk, True, brack=True)
        if chimney:
            _chimney(B, .0, .15, top + f_ * t - .9, top + f_ * t + 1.25, .80, .70, bk, 2)
        if seats:
            _rocker(B, name + "_rocker", (-2.1, y0, f_ + .85), -10, col="#8a5a3c")
        if garden:
            for k, x in enumerate((-3.2, -2.4, -1.6, 1.6, 2.4, 3.2)):
                _shrub(G, (x, 0, f_ + 1.9 + .45), .38, 250 + k, blooms=MIXED if k % 2 else (), n=110)
            for x in (-.85, .85):
                _pot(G, x, y0, f_ + 1.5, .15, 5, REDS, "ho_zinc")
        deep = f_ + 1.9
    else:
        w, d, h, p = 8.4, 5.6, 2.75, 36
        top, f_, t = y0 + h, d / 2, math.tan(rad(p))
        y = y0 + .72

        def front(F):
            return [_win(F, x, y, .85, 1.42, tr, m["shut"], k) for x, k in ((-2.75, "blind"), (2.75, "curtain"))] + [_door(F, -.1, y0 + .02, name, m["door"], .95, 2.05, tr, glass=2)]
        side = lambda F: [_win(F, x, y, .85, 1.42, tr, inside="curtain") for x in (-1.3, 1.3)]
        _shell(B, w, d, y0, h, m["wall"], dict(f=front, l=side, r=side, b=side), tr, bk, frieze=False)
        for s in (-1, 1):
            E = B.sub((s * w / 2, 0, 0), 90 * s)
            _gable_wall(E, f_, top, p, m["wall"])
            _louvre(E, 0, top + .5, .5, .66, tr, "diamond")
        _gable_roof(B, -w / 2 - .32, w / 2 + .32, f_, top, p, .40, m["roof"], tr, gut=False, far=True)
        _porch(B, -2.3, 2.1, f_, 1.8, y0, 2.10, [-2.3, -.95, .75, 2.1], "slim", m["roof"], tr, "shed", 11, -.1, 1.2, False, .30, bk, False, brack=True, wall=m["wall"])
        if chimney:
            _chimney(B, -2.6, .3, top + 1.0, top + f_ * t + 1.0, .62, .60, bk, 1)
        if garden:
            woodpile(S, B.pt((-w / 2 + 1.0, 0, f_ + .55)), yaw, 1.5, .8)
            for k, x in enumerate((2.6, 3.4, 4.1)):
                _shrub(G, (x, 0, f_ + .55), .42, 270 + k, blooms=MIXED if k % 2 else (), n=110)
            _vine(G, [(2.05, 0, f_ + 1.68), (2.0, .9, f_ + 1.70), (2.08, 1.8, f_ + 1.68), (1.9, 2.5, f_ + 1.75), (1.2, 2.62, f_ + 1.80)], 9, .12, 150, SPRING, .14, nb=22)
        deep = f_ + 1.8
    if lamp:
        B.lamp((0, y0 + 1.8, f_ + .8), 4, 6)
    _spot(S, name + "_step", B.pt((0, 0, deep + 1.4)), yaw)


def shed(S, at=(0, 0, 0), yaw=0, w=2.2, d=2.0, h=2.0, lean=4.0):
    """old leaning shed: upright planks with gaps, a plank door, rusty tin roof"""
    mats(S)
    r = np.random.default_rng(5)
    B = _B(S, at, yaw, rng=r)
    lz = math.tan(rad(lean))
    for yw, W, D in ((0, w, d), (180, w, d), (90, d, w), (-90, d, w)):
        F = B.sub((0, 0, 0), yw)
        n = int(W / .17)
        for k in range(n):
            x = -W / 2 + (k + .5) * W / n
            H = h + .42 * (yw == 0) + (.21 - .42 * ((x if yw == -90 else -x) / W + 0) if abs(yw) == 90 else 0) + r.uniform(-.03, .02)
            F.add(_bv(round(W / n - .012, 3), round(H, 2), .03), "ho_wood_old", (x + (H / 2 * lz if yw == 0 else -H / 2 * lz if yw == 180 else 0), -.05, D / 2 + r.uniform(-.006, .006) + (H / 2 * lz if yw == 90 else -H / 2 * lz if yw == -90 else 0)), (deg(math.atan(lz)) * (1 if yw == 90 else -1 if yw == -90 else 0), 0, -lean * (1 if yw == 0 else -1 if yw == 180 else 0) + r.normal(0, .5)))
    F = B.sub((.12, 0, d / 2 + .03))
    for y in (.4, 1.35):
        F.add(_bx(.86, .10, .035), "ho_wood_old", (0, y, .01), (0, 0, -lean))
    F.add(_bx(1.0, .10, .03), "ho_wood_old", (0, .88, .014), (0, 0, 42))
    F.add(_bx(.05, .14, .05), "ho_iron", (.36, .95, .04))
    m = (h + .42 + h) / 2 + .06
    R = B.sub((lz * h, 0, 0))
    p = deg(math.atan(.42 / d))
    G = R.sub((0, 0, 0), 180)
    _tin(G, h - .02 - .05, d / 2 + .28, p, -w / 2 - .25, w / 2 + .25, lambda x: (d + .56) / math.cos(rad(p)), "ho_old1_roof", .4)
    G.add(_bx(w + .48, .05, round((d + .54) / math.cos(rad(p)), 3), 0, False), "ho_wood_old", (0, m - .075, 0), (p, 0, 0))


def woodpile(S, at=(0, 0, 0), yaw=0, w=2.2, h=1.0, L=.55, node=None):
    """split logs stacked between two stakes; the cut ends face +z"""
    mats(S)
    r = np.random.default_rng(int(w * 100))
    B = _B(S, at, yaw, node, r)
    a = np.linspace(0, 2 * math.pi, 9)[:-1]
    P, c = [], []
    y, k = .085, 0
    while y < h:
        n = int(w / .175)
        for q in range(n):
            P.append((-w / 2 + (q + .5 + .5 * (k % 2)) * w / n - .04, y + r.uniform(-.012, .012), r.uniform(-.04, .04)))
        y += .145
        k += 1
    P = np.array(P)
    P = P[P[:, 0] < w / 2 - .02]
    n = len(P)
    ring = np.stack([np.cos(a), np.sin(a)], 1) * np.array([1, .92, 1.04, .88, 1, .95, 1.06, .9])[:, None]
    side = sheet(np.stack([np.c_[np.vstack([ring, ring[:1]]), np.full(9, z)] for z in (-.5, .5)])).outward((0, 0, 0))
    cap = Mesh(np.vstack([[(0, 0, .5)], np.c_[ring, np.full(8, .5)]]), [[0, 1 + q, 1 + (q + 1) % 8] for q in range(8)])
    cap = cap + Mesh(cap.v * [1, 1, -1], cap.i[:, ::-1])
    sc = np.stack([r.uniform(.066, .092, n), r.uniform(.062, .085, n), L * r.uniform(.9, 1.1, n)], 1)
    rot = np.stack([r.normal(0, 1.5, n), r.normal(0, 2, n), r.uniform(0, 360, n)], 1)
    B.scat(side, "ho_bark_log", P, rot, scale=sc, color=_tones(r, n, .7, 1.2, .06))
    B.scat(cap, "ho_cut", P, rot, scale=sc * [.97, .97, 1.005], color=_tones(r, n, .75, 1.1, .05))
    for s in (-1, 1):
        for z in (-.16, .16):
            B.add(_bv(.07, h + .28, .07, .01), "ho_wood_old", (s * (w / 2 + .06), -.08, z), (0, 0, -s * 3))


# ================================================================ a porch seen from inside
def porch_view(S, at=(0, 0, 0), yaw=0, fh=.55, depth=4.8, name="porch", lamp=True):
    """the front of a porch from INSIDE. `at` = ground point under the middle of the opening, the street is towards local +z. Opening 3.4 m wide, 2.6 m high.
    Nodes: porchlamp (pivot at the hook), rocker. The camera stands inside, local z -1.5 to -4.4"""
    mats(S)
    r = np.random.default_rng(3)
    B = _B(S, at, yaw, rng=r)
    H, X, z1, z0 = 2.6, 2.35, .30, -depth
    n = int(2 * X / .15)
    xs = -X + (np.arange(n) + .5) * 2 * X / n
    B.scat(_bx(2 * X / n - .012, .045, round(z1 - z0, 3), 0), "ho_floor", np.stack([xs, np.full(n, fh - .045), np.full(n, (z0 + z1) / 2)], 1), color=_tones(r, n, .74, 1.14, .05))
    B.add(_bx(2 * X, .06, z1 - z0 - .02), "ho_deck", (0, fh - .115, (z0 + z1) / 2))
    B.add(_bx(2 * X + .06, .20, .05), "ho_trim", (0, fh - .25, z1 - .01))
    for x in (-1.82, 0, 1.82):
        B.add(_bx(.46, fh - .10, .44, .012), "ho_brick", (x, -.12, .02))
    for a, b in ((-1.59, -.23), (.23, 1.59)):
        _lattice(B.sub((0, 0, .1)), a, b, .03, fh - .22, "ho_trim")
    nails = np.stack([np.repeat(xs, 2) + np.tile([-.04, .04], n), np.full(2 * n, fh + .001), np.full(2 * n, .12)], 1)
    B.scat(_m_blob(5, 3, .3, 0), "ho_iron", np.vstack([nails, nails - [0, 0, 1.2], nails - [0, 0, 2.4]]), scale=.007, shadow=False)
    # posts, brackets, rail, beam
    for s in (-1, 1):
        x = s * 1.80
        B.add(_bv(.20, .88, .20, .014), "ho_trim", (x, fh, 0))
        B.add(_bv(.20, .46, .20, .014), "ho_trim", (x, fh + H - .46, 0))
        B.add(lathe([(q, v) for q, v in (_m_turned_profile(H))], 18), "ho_trim", (x, fh, 0))
        B.add(_bx(.26, .16, .26, .014), "ho_trim", (x, fh, 0))
        B.add(_bx(.27, .06, .27, .012), "ho_trim", (x, fh + H - .47, 0))
        B.add(_m_bracket(.46), "ho_trim", (x - s * .10, fh + H, 0), scale=(-s, 1, 1))
    B.add(_bx(2 * X, .30, .24, .014), "ho_trim", (0, fh + H, 0))
    B.add(_bx(2 * X, .05, .30, .01), "ho_trim", (0, fh + H + .04, 0))
    L = 3.40
    B.add(_bx(L, .06, .13, .016), "ho_trim", (0, fh + .86, 0))
    B.add(_bx(L, .05, .075), "ho_trim", (0, fh + .81, 0))
    B.add(_bx(L, .07, .085, .01), "ho_trim", (0, fh + .10, 0))
    k = 22
    bal = lathe([(a * 1.18, b * .64) for a, b in ((.030, 0), (.030, .10), (.016, .13), (.034, .22), (.030, .33), (.015, .50), (.023, .56), (.014, .60), (.026, .78), (.030, .87), (.030, 1))], 10)
    B.scat(bal, "ho_trim", np.stack([-L / 2 + (np.arange(k) + .5) * L / k, np.full(k, fh + .17), np.zeros(k)], 1))
    # ceiling
    m, cy, V, U = int((z1 - z0) / .16), fh + H + .17, [], []
    for q in range(m):
        a, b = z0 + q * (z1 - z0) / m, z0 + (q + 1) * (z1 - z0) / m
        o, st = r.uniform(0, 1), int(r.integers(8))
        V += [(-X, cy, a), (X, cy, a), (X, cy + .006, b), (-X, cy + .006, b)]
        U += [(o, st / 8 + .014), (o + 2, st / 8 + .014), (o + 2, st / 8 + .12), (o, st / 8 + .12)]
    i = np.arange(m)[:, None] * 4
    B.add(Mesh(V, np.vstack([i + [0, 1, 2], i + [0, 2, 3]]), uv=U), "ho_haint")
    B.add(_bx(2 * X + .4, .06, z1 - z0 + .4), "ho_deck", (0, cy + .03, (z0 + z1) / 2))
    for z in (-1.35, -2.9):
        B.add(_bx(2 * X, .12, .10, .01), "ho_trim", (0, cy - .11, z))
    # house wall on the left with a lit window, railing on the right
    F = B.sub((-X + .02, 0, (z0 - .1) / 2), 90)
    W = depth - .1
    hs = [_win(F, -.75, fh + .62, 1.0, 1.5, inside="lamp", shut="ho_blue_shut")]
    _clap(F, -W / 2, W / 2, fh, cy, "ho_blue_wall", hs)
    F.add(_bx(W, .16, .04), "ho_trim", (0, fh, .02))
    B.add(_bv(.14, H + .1, .14, .01), "ho_trim", (-X + .05, fh, -.12))
    G = B.sub((X - .10, 0, z0 / 2), 90)
    _rail(G, -depth / 2 + .1, depth / 2 - .1, fh, 0, "ho_trim", True, .92)
    B.add(_bv(.17, H, .17, .012), "ho_trim", (X - .10, fh, -2.4))
    B.add(_bx(.22, .28, depth), "ho_trim", (X - .10, fh + H, z0 / 2))
    # lamp on a chain
    hook = (-.62, cy - .02, -1.05)
    B.add(_bx(.12, .02, .12), "ho_iron", (hook[0], cy - .02, hook[2]))
    A = B.on("porchlamp", hook)
    q = 7
    A.scat(_m_link(), "ho_iron", np.stack([np.zeros(q), -.03 - np.arange(q) * .052, np.zeros(q)], 1), np.stack([np.zeros(q), (np.arange(q) % 2) * 90., np.zeros(q)], 1), scale=.062)
    A.add(lathe([(.001, -.385), (.03, -.39), (.05, -.43), (.15, -.50), (.155, -.515), (.001, -.505)], 8, False), "ho_iron")
    A.add(lathe([(.085, -.76), (.125, -.515)], 8, False), "ho_lampglass", shadow=False)
    A.add(lathe([(.001, -.80), (.06, -.79), (.095, -.765), (.095, -.75), (.001, -.75)], 8, False), "ho_iron")
    for q in range(8):
        a = 2 * math.pi * q / 8
        A.add(tube([(math.cos(a) * .088, -.76, -math.sin(a) * .088), (math.cos(a) * .128, -.51, -math.sin(a) * .128)], .007, 4), "ho_iron")
    A.add(_m_blob(7, 5, 1.5), "ho_bulb", (0, -.64, 0), scale=.035, shadow=False)
    if lamp:
        B.lamp((hook[0], cy - .72, hook[2]), 6.0, 7.5, "#ffbf70")
        B.lamp((-1.6, fh + 1.4, -2.2), 2.2, 4.5, "#ffb060")
    _rocker(B, "rocker", (1.12, fh, -1.55), 14, col="#f7f3e6")
    P = B.on(name + "_garden")
    _pot(P, -1.42, fh, -.32, .19, 3, REDS)
    _pot(P, 1.45, fh, -.36, .17, 4, kind="fern")
    _pot(P, -1.05, fh, -.26, .12, 6, ("#ffd24a", "#fff6ec"), "ho_zinc")
    for k, x in enumerate((-1.9, -1.0, -.1, .8, 1.7)):                # bushes outside, seen through the rail
        _shrub(P, (x, 0, .95), .46, 300 + k, blooms=SPRING if k % 2 else (), n=130)
    B.add(_bx(.9, .016, .55), "ho_cord", (.0, fh + .002, -2.9), (0, 4, 0))
    _spot(S, name, B.pt((.35, fh, -.75)), yaw)
    _spot(S, name + "_rail", B.pt((.55, fh, -.42)), yaw)
    _spot(S, name + "_cam", B.pt((.2, fh + 1.45, -4.2)), yaw)


def _m_turned_profile(H, r=.095):
    a, b = .88, H - .46
    q = lambda t: a + (b - a) * t
    return [(r * .7, a), (r * 1.15, q(.02)), (r * 1.15, q(.05)), (r * .62, q(.08)), (r * .95, q(.14)), (r * 1.12, q(.30)), (r * 1.0, q(.45)), (r * .72, q(.80)), (r * .60, q(.88)), (r * 1.1, q(.91)), (r * 1.1, q(.95)), (r * .7, b)]


# ================================================================ street and garden things
def pole_line(S, points, h=8.5, transformer=1, wires=5, drop=.75, seed=4):
    """leaning wooden poles with cross-arms, glass insulators, one can-shaped transformer (on pole number `transformer`, None = none) and sagging wires"""
    mats(S)
    r = np.random.default_rng(seed)
    pts = [np.array([p[0], p[1] if len(p) > 2 else 0, p[-1]], float) for p in points]
    ends = []
    for k, p in enumerate(pts):
        d = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
        a = math.atan2(-d[2], d[0]) if len(pts) > 1 else 0
        B = _B(S, p, deg(a), rng=r)                                  # local x along the line, z across it
        lx, lz = r.uniform(-.022, .022) * h, r.uniform(-.030, .030) * h
        ax = lambda y: np.array([lx * y / h, y, lz * y / h])
        m = tube([ax(-.3), ax(h * .3), ax(h * .65), ax(h)], [.165, .150, .130, .105], 11)
        m.uv = m.uv * [1, .6]
        B.add(m, "ho_wood_old")
        B.add(lathe([(.108, 0), (.09, .05), (.001, .07)], 11), "ho_wood_old", ax(h))
        e = []
        for y, w in ((h - .55, 2.3), (h - 1.45, 1.9)):
            c = ax(y)
            B.add(_bx(.11, .13, w, .012), "ho_wood_old", c + [.13, -.065, 0], (0, 0, 0))
            for s in (-1, 1):
                q0, q1 = c + [.16, .0, s * w * .33], ax(y - .55) + [.10, 0, 0]
                B.add(tube([q0, q1], .014, 5), "ho_iron")
                for u in (.46, .22):
                    o = c + [.13, .065, s * w * u]
                    B.add(tube([o, o + [0, .10, 0]], .012, 5), "ho_iron")
                    B.add(lathe([(.045, 0), (.052, .035), (.030, .055), (.045, .09), (.030, .13), (.001, .145)], 9), _tint(S, "ho_paint", "#7fd0c4"), o + [0, .07, 0])
                    e.append(B.pt(o + [0, .15, 0]))
        ends.append([e[j] for j in (0, 1, 3, 2, 4, 6)][:max(1, wires)])
        for y in np.arange(2.4, h - 1.8, .42):                       # climbing irons
            s = 1 if int(y / .42) % 2 else -1
            B.add(tube([ax(y), ax(y) + [0, 0, s * .27]], .011, 5), "ho_iron")
        B.add(_bx(.16, .22, .02), "ho_zinc", ax(1.9) + [0, 0, .15])
        if k == transformer:
            c = ax(h - 2.7) + [.0, 0, .46]
            B.add(lathe([(.001, 0), (.22, 0), (.25, .03), (.25, .86), (.275, .87), (.275, .93), (.20, 1.0), (.001, 1.03)], 18), "ho_steel", c)
            for q in np.linspace(0, 2 * math.pi, 9)[:-1]:
                B.add(_bv(.02, .66, .07), "ho_steel", c + [math.sin(q) * .27, .1, math.cos(q) * .27], (0, deg(q), 0))
            for s in (-1, 1):
                B.add(lathe([(.03, 0), (.055, .05), (.03, .08), (.05, .13), (.03, .16), (.045, .2), (.001, .24)], 9), _tint(S, "ho_paint", "#a4553a"), c + [s * .11, .98, 0])
                B.add(tube([c + [s * .11, 1.2, 0], c + [s * .3, 1.55, -.15], ax(h - 1.42) + [.13, .06, s * .42]], .010, 4), "ho_wire")
            for y in (.2, .7):
                B.add(_bx(.08, .06, .30), "ho_iron", c + [0, y, -.36])
    W = [sag(p, q, drop * r.uniform(.8, 1.2), 14) for a, b in zip(ends, ends[1:]) for p, q in zip(a, b)]
    if W:
        o = tube(W[0], .013, 4, False)
        for p in W[1:]:
            o = o + tube(p, .013, 4, False)
        S.add(o, "ho_wire", shadow=False)


def stop_sign(S, at=(0, 0, 0), yaw=0, h=2.35, size=.40, text="STOP", color="#cf2020"):
    """eight-sided road sign on a steel post, .8 m across; h = middle of the sign. text = its word ("" = a blank sign), color = its face"""
    mats(S)
    k = "ho_stop" if (text, color) == ("STOP", "#cf2020") else "ho_stop_" + "".join(q for q in (text + color).lower() if q.isalnum())[:24]
    if k not in S.mats:
        S.mat(k, "#ffffff", T.get(S.texdir, k, T.sign, text or " ", 512, 512, color, "#fffdf6", None, .66, None, .12), 1.0, .4)
    B = _B(S, at, yaw)
    B.add(_bv(.075, h + .30, .025, .005), "ho_steel", (0, -.1, -.045))
    for s in (-1, 1):
        B.add(_bv(.016, h + .30, .035), "ho_steel", (s * .037, -.1, -.03))
    for y in np.arange(.4, h - .5, .22):
        B.add(_bx(.022, .022, .004), "ho_deck", (0, y, -.031))
    a = math.pi / 8 + np.arange(8) * math.pi / 4
    o = np.stack([np.cos(a), np.sin(a)], 1)
    B.add(extrude(o * size, .016), "ho_trim", (0, h, .0))
    B.add(extrude(o * size, .010), "ho_steel", (0, h, -.014))
    e = Mesh(np.vstack([[(0, 0, 0)], np.c_[o * size * .93, np.zeros(8)]]), [[0, 1 + k, 1 + (k + 1) % 8] for k in range(8)])
    e.uv = e.v[:, :2] / (2 * size * .95) + .5
    B.add(e, k, (0, h, .0095), shadow=False)
    for y in (-.28, .28):
        B.add(_m_blob(6, 4, 1, 0), "ho_zinc", (0, h + y * size / .4, .012), scale=(.016, .016, .010))


def street_lamp_old(S, at=(0, 0, 0), yaw=0, h=3.6, lamp=True):
    """cast-iron lamp post with a four-sided glass lantern that glows in the looks dusk and night"""
    mats(S)
    B = _B(S, at, yaw)
    m = _tint(S, "ho_iron", "#23463f")
    B.add(lathe([(.001, -.05), (.24, -.05), (.24, .10), (.20, .13), (.17, .30), (.19, .36), (.12, .46), (.085, .62), (.10, .68), (.065, .74), (.052, h * .55), (.075, h * .56), (.075, h * .58), (.048, h * .60), (.040, h - .62), (.075, h - .60), (.09, h - .55), (.03, h - .50), (.001, h - .50)], 16), m)
    for q in range(8):
        a = q * math.pi / 4
        B.add(_bv(.02, .40, .03), m, (math.sin(a) * .066, .78, math.cos(a) * .066), (0, deg(a), 0))
    B.add(tube([(-.32, h - .82, 0), (.32, h - .82, 0)], .018, 6), m)
    for s in (-1, 1):
        B.add(_m_blob(6, 4), m, (s * .33, h - .82, 0), scale=.03)
    F = B.sub((0, h - .50, 0), 45)
    F.add(lathe([(.11 * 1.414, 0), (.17 * 1.414, .42)], 4, False), "ho_lampglass", shadow=False)
    F.add(lathe([(.001, -.02), (.13 * 1.414, -.02), (.13 * 1.414, .015), (.001, .02)], 4, False), m)
    F.add(lathe([(.001, .41), (.21 * 1.414, .41), (.21 * 1.414, .445), (.09 * 1.414, .60), (.06 * 1.414, .61), (.07 * 1.414, .66), (.001, .70)], 4, False), m)
    F.add(lathe([(.001, .68), (.03, .69), (.035, .73), (.012, .78), (.001, .86)], 8), m)
    for q in range(4):
        a = q * math.pi / 2
        F.add(tube([(math.cos(a) * .158, 0, math.sin(a) * .158), (math.cos(a) * .243, .42, math.sin(a) * .243)], .011, 5), m)
    if lamp:
        B.lamp((0, h - .3, 0), 6.5, 11)


def mailbox(S, at=(0, 0, 0), yaw=0, color="#5f86b8", name=None):
    """round-topped letter box on a wooden post, red flag up; its door faces +z"""
    mats(S)
    B = _B(S, at, yaw)
    m = _tint(S, "ho_paint", color)
    B.add(_bv(.10, 1.12, .10, .012), "ho_timber", (0, -.1, 0))
    B.add(_bx(.09, .08, .62, .01), "ho_timber", (0, .94, .02))
    B.add(tube([(0, .62, 0), (0, .94, .24)], .028, 5), "ho_timber")
    a = np.linspace(0, math.pi, 11)
    P = [(-.11, 0), (.11, 0)] + [(math.cos(q) * .11, .13 + math.sin(q) * .11) for q in a]
    B.add(extrude(P, .50), m, (0, 1.02, .02))
    B.add(extrude(np.array(P) * 1.07, .03), m, (0, 1.013, .275))
    B.add(_bx(.05, .025, .03, .005), "ho_brass", (0, 1.20, .30))
    F = B.on(name + "_flag", (.118, 1.10, -.05)) if name else B.sub((.118, 1.10, -.05))
    red = _tint(S, "ho_paint", "#e0342a")
    F.add(_bv(.012, .28, .022), red, (0, 0, 0))
    F.add(_bx(.012, .085, .13, .004), red, (0, .20, .055))


def bins(S, at=(0, 0, 0), yaw=0, n=2, kind="old"):
    """n rubbish bins in a row. kind: old = ribbed zinc cans with lids, new = green wheeled bins"""
    mats(S)
    r = np.random.default_rng(n * 3 + len(kind))
    B = _B(S, at, yaw)
    for k in range(n):
        x = (k - (n - 1) / 2) * (.66 if kind == "old" else .74)
        A = B.sub((x, 0, r.uniform(-.08, .08)), r.uniform(-14, 14))
        if kind == "old":
            a = np.linspace(0, 2 * math.pi, 49)
            V = [np.stack([np.cos(a) * R * (1 + .025 * np.cos(a * 16)), np.full(49, y), -np.sin(a) * R * (1 + .025 * np.cos(a * 16))], 1) for y, R in ((0, .225), (.08, .23), (.60, .265), (.66, .268))]
            A.add(sheet(V), "ho_zinc")
            for y, R in ((.02, .238), (.36, .258), (.66, .276)):
                A.add(tube(np.stack([np.cos(a[::3]) * R, np.full(17, y), np.sin(a[::3]) * R], 1), .012, 5, False), "ho_zinc")
            A.add(lathe([(.292, .655), (.295, .69), (.26, .72), (.12, .775), (.001, .785)], 20), "ho_zinc", (0, 0, 0), (0, 0, 4 * (k % 2)))
            A.add(tube([(-.07, .77, 0), (-.05, .83, 0), (.05, .83, 0), (.07, .77, 0)], .011, 5), "ho_zinc")
            for s in (-1, 1):
                A.add(tube([(s * .262, .54, -.06), (s * .315, .50, -.05), (s * .315, .50, .05), (s * .262, .54, .06)], .010, 5), "ho_zinc")
        else:
            m = _tint(S, "ho_paint", ("#2f7a4a", "#2d5f9a", "#5b6470")[k % 3])
            V = [(sx * a, y, sz * b + o) for y, a, b, o in ((.08, .20, .22, 0), (.98, .27, .30, .03)) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
            A.add(_flat(V, [q for j in range(4) for q in ([j, (j + 1) % 4, 4 + (j + 1) % 4], [j, 4 + (j + 1) % 4, 4 + j])], [(v[0] + v[2], v[1]) for v in V]), m)
            A.add(_bx(.58, .06, .66, .02), m, (0, .97, .03))
            A.add(_bx(.60, .05, .70, .022), m, (0, 1.03, .05), (3, 0, 0))
            A.add(_bx(.42, .05, .05, .012), m, (0, .98, -.33))
            for s in (-1, 1):
                A.add(lathe([(.001, -.03), (.10, -.03), (.11, 0), (.10, .03), (.001, .03)], 14).move(rot=(0, 0, 90)), "ho_wire", (s * .22, .11, -.20))
                A.add(_bv(.03, .7, .03), m, (s * .12, .18, .245), (5, 0, 0))


def bench(S, at=(0, 0, 0), yaw=0, w=1.7, color="#2f8f84"):
    """garden bench: round-edged slats on two curled cast-iron ends; seat .45 m high, person sits facing +z"""
    mats(S)
    B = _B(S, at, yaw)
    m = "ho_timber" if color == "#c98a4c" else _tint(S, "ho_timber", color)
    for k in range(6):
        z = .21 - k * .082
        B.add(_bx(w, .034, .066, .010), m, (0, .435 - .012 * math.sin(k / 5 * math.pi), z))
    for k in range(5):
        B.add(_bx(w, .066, .030, .010), m, (0, .53 + k * .088, -.245 - k * .030), (-17, 0, 0))
    for s in (-1, 1):
        x = s * (w / 2 - .14)
        for P in ([(0, .24), (.18, .235), (.36, .20), (.43, .16), (.43, -.20), (.47, -.26), (.95, -.41), (.99, -.45)], [(0, -.36), (.12, -.33), (.30, -.24), (.42, -.18)],
                  [(.43, .19), (.56, .25), (.65, .24), (.67, .16), (.66, -.05), (.64, -.31)]):
            B.add(tube([(x, y, z) for y, z in P], .021, 6), "ho_iron")
        a = np.linspace(0, 4.6, 12)
        B.add(tube(np.stack([np.full(12, x), .55 + np.sin(a) * .055 * (1 - a / 9), .16 + np.cos(a) * .055 * (1 - a / 9)], 1), .010, 5), "ho_iron")
        for z in (.24, -.36):
            B.add(lathe([(.05, 0), (.045, .02), (.001, .03)], 8), "ho_iron", (x, 0, z))


@functools.lru_cache(None)
def _m_picket(h=1.0):
    P = [(-.044, 0), (.044, 0), (.044, h - .10), (.022, h - .055), (0, h), (-.022, h - .055), (-.044, h - .10)]
    m = extrude(P, .022)
    return Mesh(m.v, m.i, m.n, m.uv[:, ::-1]).flat()


def picket_fence(S, a, b, h=1.0, gate=None, node="picket_gate", mat="ho_trim", gw=1.05):
    """white picket fence from a to b. gate = 0..1: a gate gw wide at that share of the length, hinged at its a-side: node; seen with a on the left, +90 on its rot y opens it away from the viewer, -90 towards"""
    mats(S)
    r = np.random.default_rng(int(abs(a[0] * 7 + b[-1] * 13)) + 5)
    a, b = np.array([a[0], a[1] if len(a) > 2 else 0, a[-1]], float), np.array([b[0], b[1] if len(b) > 2 else 0, b[-1]], float)
    L = float(np.hypot(*(b - a)[[0, 2]]))
    B = _B(S, a, -deg(math.atan2(b[2] - a[2], b[0] - a[0])), rng=r)
    spans = [(0, L)]
    if gate is not None:
        c = gate * L
        spans = [(0, c - gw / 2 - .06), (c + gw / 2 + .06, L)]

    def run(F, x0, x1):
        n = max(1, int((x1 - x0) / .145))
        x = x0 + (np.arange(n) + .5) * (x1 - x0) / n
        F.scat(_m_picket(h), mat, np.stack([x, np.full(n, .05) + r.uniform(-.012, .012, n), np.full(n, .032)], 1), np.stack([r.normal(0, .6, n), r.normal(0, 1.2, n), r.normal(0, .7, n)], 1), color=_tones(r, n, .88, 1.03, .015))
        for y in (.24, h - .28):
            F.add(_bx(round(x1 - x0, 3), .085, .036, .006), mat, ((x0 + x1) / 2, y, 0))
    for x0, x1 in spans:
        if x1 - x0 < .2:
            continue
        run(B, x0, x1)
        for x in np.linspace(x0, x1, max(2, int((x1 - x0) / 2.1) + 1)):
            B.add(_bv(.115, h + .20, .115, .012), mat, (x, -.1, -.05))
            B.add(_bx(.16, .035, .16, .008), mat, (x, h + .10, -.05))
            B.add(_m_blob(8, 5, 1, 0), mat, (x, h + .175, -.05), scale=.05)
    if gate is not None:
        G = B.on(node, (c - gw / 2, 0, 0))
        run(G, .02, gw - .02)
        q = math.hypot(gw - .1, h - .52)
        G.add(_bx(round(q, 3), .075, .03, .005, False), mat, (gw / 2, (h - .04) / 2 + .02, .0), (0, 0, deg(math.atan2(h - .52, gw - .1))))
        for y in (.28, h - .24):
            G.add(_bx(.22, .04, .012), "ho_iron", (.09, y, -.026))
        G.add(_bx(.10, .03, .05), "ho_iron", (gw - .05, h - .24, -.03))


def garden_gate(S, at=(0, 0, 0), yaw=0, node="gate", w=1.3, h=1.35, arbour=True, wings=1.2, roses=True):
    """wooden garden gate between two posts, hinge on the left (-x): node, rot y = yaw shut, +95 more opens it away from the viewer (-z), -95 towards. arbour: arched top with climbing roses (free height 2.25 m). wings = metres of plank fence at each side"""
    mats(S)
    B = _B(S, at, yaw, rng=np.random.default_rng(8))
    m, g = "ho_timber", _tint(S, "ho_timber", "#5f9a86")
    X = w / 2 + .09
    for s in (-1, 1):
        for z in ((-.36, .36) if arbour else (0,)):
            H = 2.12 if arbour else h + .3
            B.add(_bv(.12, H + .1, .12, .014), m, (s * X, -.1, z))
            if not arbour:
                B.add(_bx(.17, .05, .17, .012), m, (s * X, H, z))
        if arbour:
            for y in (.35, .75, 1.15, 1.55, 1.95):
                B.add(_bx(.045, .045, .72), m, (s * X, y, 0))
            for z in (-.12, .12):
                B.add(_bv(.03, 1.95, .03), m, (s * X, .1, z))
        if wings:
            n = int(wings / .15)
            x = s * (X + .06 + (np.arange(n) + .5) * wings / n)
            B.scat(_bv(.135, round(h - .05, 3), .026, .006), m, np.stack([x, np.full(n, .02) + B.r.uniform(-.03, .03, n), np.full(n, .03)], 1), np.stack([np.zeros(n), np.zeros(n), B.r.normal(0, .8, n)], 1), color=_tones(B.r, n, .78, 1.12, .05))
            for y in (.3, h - .3):
                B.add(_bx(wings, .08, .04, .006), m, (s * (X + .06 + wings / 2), y, 0))
            B.add(_bv(.12, h + .2, .12, .014), m, (s * (X + .1 + wings), -.1, 0))
    if arbour:
        a = np.linspace(0, math.pi, 11)
        for z in (-.36, .36):
            B.add(tube(np.stack([np.cos(a) * X, 2.10 + np.sin(a) * .42, np.full(11, z)], 1), .048, 6), m)
        for q in a[1:-1]:
            B.add(_bx(.05, .04, .88), m, (math.cos(q) * (X + .03), 2.10 + math.sin(q) * .45, 0), (0, 0, deg(q) - 90))
    G = B.on(node, (-w / 2 + .01, 0, 0))
    W = w - .03
    n = 8
    x = (np.arange(n) + .5) * W / n
    top = h - .08 + .16 * np.sin(x / W * math.pi)
    for k in range(n):
        G.add(_bv(round(W / n - .014, 3), round(top[k] - .08, 3), .026, .006), g, (x[k], .08, .026))
    for y in (.25, h - .32):
        G.add(_bx(W, .095, .036, .006), g, (W / 2, y, -.006))
        G.add(_bx(.38, .035, .012), "ho_iron", (.20, y + .03, .046))
    q = math.hypot(W - .1, h - .57)
    G.add(_bx(round(q, 3), .085, .030, .005, False), g, (W / 2, h / 2 - .035 + .045, -.008), (0, 0, deg(math.atan2(h - .57, W - .1))))
    G.add(tube([(W - .07, h * .60, .045), (W - .07, h * .60, .09), (W - .07, h * .72, .09), (W - .07, h * .72, .045)], .010, 5), "ho_iron")
    if roses:
        P = B.on(node + "_roses")
        for s, sd in ((-1, 1), (1, 2)):
            pts = [(s * X, .0, .30), (s * (X + .05), .7, .36), (s * (X - .02), 1.4, .32), (s * X, 2.05, .34)]
            if arbour:
                pts += [(s * X * math.cos(q), 2.12 + .44 * math.sin(q), .30 - .2 * q) for q in (.35, .75, 1.15, 1.6)]
            _vine(P, pts, 60 + sd, .13, 290 if arbour else 130, ("#f0476e", "#f7849c", "#ffd3da"), .15, nb=54 if arbour else 20, face=(s * .5, .45, .9), fine=True)
            _shrub(P, (s * (X + .55), 0, .42), .40, 66 + sd, blooms=("#a06be0", "#ffffff"), n=120, size=.33, fine=True)


def stone_steps(S, at=(0, 0, 0), yaw=0, n=4, w=1.7, rise=.17, run=.36):
    """worn stone steps that climb away from the viewer (towards -z) between two low side stones; at = front foot"""
    mats(S)
    r = np.random.default_rng(n * 5 + 1)
    B = _B(S, at, yaw, rng=r)
    for k in range(n):
        x, a = -w / 2, r.uniform(.38, .62)
        for q in (a, 1 - a):
            L = w * q
            m = _chunk(L - .02, rise * (k + 1) + .10, run + .05, r)
            B.add(m, _tint(S, "ho_stone", ("#b9b1a4", "#a9a49a", "#c4b8a4")[int(r.integers(3))]), (x + L / 2, -.10, -(k + .5) * run), (0, r.uniform(-1, 1), 0))
            x += L
    for s in (-1, 1):
        for k in range(n):
            B.add(_chunk(.30, rise * (k + 1) + .30, run + .02, r), "ho_stone", (s * (w / 2 + .17), -.10, -(k + .5) * run))
    G = B
    q = np.stack([r.choice([-1, 1], 60) * w * .5 + r.normal(0, .05, 60), np.zeros(60), -r.uniform(0, n * run, 60)], 1)
    q[:, 1] = (np.floor(-q[:, 2] / run) + 1) * rise
    G.scat(_m_leaves(5, .5), "ho_shrub", q, up=np.tile([0, 1., .3], (60, 1)), spin=r.uniform(0, 360, 60), scale=r.uniform(.04, .09, 60), color=_tones(r, 60, .6, 1.2, .1))


def _chunk(w, h, d, r, b=.035):
    """block of stone with uneven edges"""
    m = box(w, h, d, min(b, h * .3))
    key = np.round(m.v, 3)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    o = r.uniform(-.012, .012, (inv.max() + 1, 3))[inv.ravel()]
    return Mesh(m.v + o * [1, .8, 1], m.i, uv=m.uv + r.uniform(0, 1, 2)).flat()


# ---------------------------------------------------------------- washing
def _loft(rows, n=14):
    """closed soft tube through rows of (centre x, centre y, centre z, half width, half depth, folds)"""
    a = np.linspace(0, 2 * math.pi, n + 1)
    V = []
    for k, (cx, cy, cz, w, d, f) in enumerate(rows):
        q = 1 + f * np.sin(a * 5 + k * .4)
        V.append(np.stack([cx + np.cos(a) * w * (1 + .3 * (q - 1)), np.full(n + 1, cy), cz - np.sin(a) * d * q], 1))
    m = sheet(np.array(V)[::-1])
    y = m.v[:, 1]
    m.uv = np.stack([np.tile(a / 6.28 * 1.5, len(rows)), -y / 1.0], 1)
    c = m.v.mean(0)
    f = np.sum(m.n * (m.v - c) * [1, 0, 1])
    return m if f > 0 else Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _garment(kind):
    """soft clothes that hang from y = 0 (the line)"""
    L = _loft
    if kind == "shirt":
        m = L([(0, .02, 0, .17, .015, 0), (0, -.05, 0, .24, .045, .1), (0, -.22, 0, .235, .07, .15), (0, -.45, 0, .24, .08, .25), (0, -.68, 0, .265, .085, .4)])
        for s in (-1, 1):
            m = m + L([(s * .215, -.02, 0, .055, .035, 0), (s * .29, -.14, .01, .075, .045, .1), (s * .335, -.30, .02, .07, .045, .15), (s * .345, -.43, .02, .078, .05, .2)], 8)
        return m
    if kind == "trousers":
        m = L([(0, .01, 0, .20, .02, 0), (0, -.08, 0, .205, .06, .1), (0, -.28, 0, .215, .085, .15)])
        for s in (-1, 1):
            m = m + L([(s * .105, -.24, 0, .105, .075, .1), (s * .115, -.55, .01, .095, .065, .2), (s * .125, -.82, .0, .095, .06, .25), (s * .13, -.98, .015, .10, .065, .3)], 10)
        return m
    if kind == "dress":
        m = L([(0, .02, 0, .15, .015, 0), (0, -.10, 0, .19, .05, .05), (0, -.32, 0, .155, .07, .05), (0, -.38, 0, .155, .075, .05), (0, -.62, 0, .27, .12, .35), (0, -.92, 0, .37, .15, .6)], 20)
        for s in (-1, 1):
            m = m + L([(s * .16, -.02, 0, .05, .03, 0), (s * .23, -.10, 0, .075, .05, .3), (s * .26, -.19, 0, .06, .045, .3)], 8)
        return m
    if kind == "sock":
        return L([(0, .01, 0, .048, .012, 0), (0, -.10, 0, .05, .028, 0), (0, -.24, 0, .047, .03, .1), (.035, -.32, 0, .085, .03, 0), (.05, -.37, 0, .075, .02, 0)], 8)
    if kind == "apron":
        return L([(0, .0, 0, .11, .012, 0), (0, -.24, 0, .125, .03, .1), (0, -.27, 0, .22, .04, .2), (0, -.55, 0, .26, .05, .5), (0, -.74, 0, .27, .055, .6)])
    # towel
    return L([(0, .012, 0, .21, .014, 0), (0, -.20, 0, .21, .022, .5), (0, -.45, 0, .215, .026, .7), (0, -.62, 0, .215, .028, .8)])


@functools.lru_cache(None)
def _m_garment(kind):
    return _garment(kind)


def washing_line(S, a, b, node="washing", h=2.0, posts=True, sheet_w=1.7):
    """clothes line from a to b (ground points). node = all the clothes, node + '_sheet' = the big bed sheet; both hinge on the line: rot x = -25..25 swings them"""
    mats(S)
    r = np.random.default_rng(12)
    a, b = np.array([a[0], a[1] if len(a) > 2 else 0, a[-1]], float), np.array([b[0], b[1] if len(b) > 2 else 0, b[-1]], float)
    L = float(np.hypot(*(b - a)[[0, 2]]))
    B = _B(S, a, -deg(math.atan2(b[2] - a[2], b[0] - a[0])), rng=r)
    dip = .16
    ly = lambda x: h - dip * 4 * (x / L) * (1 - x / L)
    if posts:
        for x, s in ((0, -1), (L, 1)):
            B.add(_bv(.10, h + .25, .10, .012), "ho_wood_old", (x + s * .05, -.1, 0), (0, 0, -s * 2.0))
            B.add(_bx(.09, .09, 1.0, .012), "ho_wood_old", (x + s * .02, h - .03, 0))
            for z in (-.38, .38):
                B.add(tube([(x + s * .02, h - .03, z), (x + s * .05, h - .42, 0)], .022, 5), "ho_wood_old")
    xs = np.linspace(0, L, 20)
    B.add(tube([(x, ly(x), 0) for x in xs], .008, 5, False), "ho_cord")
    B.add(tube([(x, ly(x) + .03, -.38) for x in xs], .008, 5, False), "ho_cord")
    W, C = B.on(node, (0, h, 0)), ["shirt", "trousers", "sock", "sock", "dress", "towel", "apron", "shirt"]
    cols = ["#4f8fd6", "#c9a06a", "#f2603f", "#f2603f", "#f4b83a", "#6cc0a4", "#ef8fb0", "#f4f1e8"]
    wd = dict(shirt=.80, trousers=.55, sock=.20, dress=.85, towel=.56, apron=.66)
    free = L - sheet_w - .55
    tot = sum(wd[k] for k in C)
    while tot > free and len(C) > 4:
        tot -= wd[C.pop()]
        cols.pop()
    gap = max(.0, (free - tot) / (len(C) + 1))
    x, half = .25 + gap, len(C) // 2
    sheet_x = None
    pegs = []
    for k, (g, c) in enumerate(zip(C, cols)):
        if k == half:
            sheet_x = x + sheet_w / 2
            x += sheet_w + .10 + gap
        cx = x + wd[g] / 2
        y = ly(cx) - h
        m = _m_garment(g)
        s = r.uniform(.94, 1.06)
        W.add(m, _tint(S, {"dress": "ho_linen", "towel": "ho_linen_stripe", "apron": "ho_linen"}.get(g, "ho_linen_plain"), c), (cx, y - .005, 0), (0, r.uniform(-5, 5), r.uniform(-1.5, 1.5)), s)
        o = dict(shirt=.17, trousers=.17, sock=.0, dress=.13, towel=.18, apron=.09)[g]
        pegs += [(cx + q, y + .012, 0) for q in ((-o, o) if o else (0,))]
        x += wd[g] + gap
    H = B.on(node + "_sheet", (0, h, 0))
    n, q = 27, np.linspace(-.5, .5, 27)
    t = np.array([0, .02, .10, .3, .55, .8, 1.0])
    D = 1.45
    V, U = [], []
    for side in (0,):                                               # one long sheet folded over the line: short back, long front
        for v, zz in [(-.55, -.05), (-.3, -.042), (-.08, -.022), (0, 0)] + [(k, .022 + .03 * min(1, k * 3)) for k in t[1:]]:
            yy = -abs(v) * D
            f = .045 * min(1, abs(v) * 2.2) * np.sin(q * 34 + v * 1.2) + .03 * abs(v) * np.sin(q * 9 + 1)
            V.append(np.stack([sheet_x + q * sheet_w * (1 - .02 * abs(v)), np.array([ly(sheet_x + k * sheet_w) - h for k in q]) + .010 + yy, zz + f], 1))
            U.append(np.stack([q * 2.2, np.full(n, abs(v) * 1.1)], 1))
    m = sheet(np.array(V), flip=True)
    m.uv = np.array(U).reshape(-1, 2)
    m.n = np.where(m.n[:, 2:] < 0, -m.n, m.n) if False else m.n
    H.add(m, _tint(S, "ho_linen_stripe", "#f4f8ff"))
    for q_ in (-.46, -.15, .15, .46):
        xx = sheet_x + q_ * sheet_w
        H.add(_bv(.022, .085, .028, .003), "ho_timber", (xx, ly(xx) - h - .035, 0))
    W.scat(_bv(.022, .085, .028, .003), "ho_timber", np.array(pegs) - [0, .045, 0], color=_tones(r, len(pegs), .8, 1.2, .05))
    return dict(sheet=B.pt((sheet_x, 0, 0)))


def vegetable_bed(S, at=(0, 0, 0), yaw=0, w=2.6, d=1.2, node=None):
    """raised bed of planks: cabbages, carrots, lettuces and staked tomatoes with fruit"""
    mats(S)
    r = np.random.default_rng(9)
    B = _B(S, at, yaw, node, r)
    for s in (-1, 1):
        for k in range(2):
            B.add(_bx(w, .135, .04, .008), "ho_timber", (0, -.03 + k * .145, s * d / 2))
            B.add(_bx(.04, .135, d - .04, .008), "ho_timber", (s * (w / 2 - .02), -.03 + k * .145, 0))
        for z in (-1, 1):
            B.add(_bv(.07, .34, .07, .01), "ho_timber", (s * (w / 2 - .06), -.03, z * (d / 2 - .06)))
    g = ground(w - .08, d - .08, 16, lambda x, z: .20 + .035 * np.cos(z / d * 2 * math.pi * 3) + .012 * np.sin(x * 13 + z * 21))
    B.add(g, "ho_bedsoil")
    n = 70
    B.scat(_m_blob(5, 4, .7, .2), "ho_bedsoil", np.stack([r.uniform(-w * .47, w * .47, n), np.full(n, .235), r.uniform(-d * .45, d * .45, n)], 1), r.uniform(0, 360, (n, 3)), r.uniform(.012, .035, n), _tones(r, n, .7, 1.4, .05))
    G = B
    lf = _m_leaves(9, .85, 52)
    for k in range(5):                                               # cabbages, front row
        c = np.array([-w * .40 + k * w * .20, .24, d * .28])
        for q, (s, t) in enumerate(((.21, 1.0), (.17, 1.12), (.12, 1.28))):
            G.scat(_m_leaves(8, .95, 66 - q * 20), "ho_fern", [c + [0, .02 * q, 0]], up=[[r.normal(0, .06), 1, r.normal(0, .06)]], spin=[r.uniform(0, 360)], scale=[s * r.uniform(.9, 1.1)], color=[[.62 * t, .90 * t, .95 * t]])
        G.add(_m_blob(9, 6, .9, .05), "ho_fern", c + [0, .055, 0], scale=.062)
    n = 11
    c = np.stack([np.linspace(-w * .43, w * .43, n), np.full(n, .225), np.full(n, -.01) + r.uniform(-.02, .02, n)], 1)
    G.scat(_m_leaves(9, .22, 34), "ho_shrub", c, up=np.tile([0., 1, 0], (n, 1)), spin=r.uniform(0, 360, n), scale=r.uniform(.20, .28, n), color=_tones(r, n, .9, 1.4, .1))
    G.scat(_m_blob(7, 4, 1.0, 0), _tint(S, "ho_paint", "#f07a22"), c + [0, .005, 0], scale=.028)
    for k in range(4):                                               # tomatoes on stakes at the back
        x = -w * .36 + k * w * .24
        z = -d * .28
        G.add(_bv(.028, 1.12, .028, .004), "ho_timber", (x, .15, z - .03), (0, 0, r.uniform(-2, 2)))
        m = 34
        t = r.uniform(0, 1, m)
        q = np.stack([x + r.normal(0, .085, m), .28 + t * .85, z + r.normal(0, .08, m)], 1)
        o = q - [x, 0, z]
        o[:, 1] = .2
        G.scat(_m_leaves(5, .38, 66), "ho_shrub", q, up=o + r.normal(0, .03, (m, 3)), spin=r.uniform(0, 360, m), scale=r.uniform(.10, .17, m), color=_tones(r, m, .6, 1.2, .08))
        m = 7
        t = r.uniform(.1, .85, m)
        q = np.stack([x + r.normal(0, .085, m), .25 + t * .75, z + .07 + r.uniform(0, .06, m)], 1)
        G.scat(_m_blob(8, 5, .88, 0), _tint(S, "ho_paint", "#ea3423"), q, scale=r.uniform(.028, .043, m), color=np.where(r.random(m)[:, None] < .25, [[1.0, 2.6, .8]], [[1., 1., 1.]]))


def bird_bath(S, at=(0, 0, 0), yaw=0, birds=2):
    """stone bowl on a turned foot with water and small birds"""
    mats(S)
    B = _B(S, at, yaw)
    B.add(lathe([(.001, -.05), (.25, -.05), (.25, .06), (.20, .10), (.12, .15), (.085, .22), (.105, .38), (.08, .56), (.10, .62), (.14, .66), (.30, .70), (.42, .79), (.43, .84), (.39, .84), (.30, .765), (.001, .74)], 22), "ho_stone")
    B.add(lathe([(.001, .805), (.365, .805)], 22).outward((0, -9, 0)), "ho_water", shadow=False)
    for k in range(birds):
        a = 2.2 + k * 2.4
        bird(S, B.pt((math.cos(a) * .40, .838, math.sin(a) * .40)), B.yaw + (200 if k % 2 else 40), ("#c8452f", "#5b86c9", "#a9845a")[k % 3])


def bird(S, at=(0, 0, 0), yaw=0, color="#c8452f", s=1.0, node=None):
    """small round garden bird, looks towards +z, 12 cm high"""
    mats(S)
    B = _B(S, at, yaw, node)
    m = _tint(S, "ho_paint", color)
    B.add(_m_blob(10, 7, 1, 0), m, (0, .062 * s, 0), (-28, 0, 0), (.040 * s, .040 * s, .060 * s))
    B.add(_m_blob(8, 5, 1, 0), "ho_trim", (0, .050 * s, .018 * s), (-28, 0, 0), (.030 * s, .032 * s, .042 * s))
    B.add(_m_blob(9, 6, 1, 0), m, (0, .108 * s, .036 * s), scale=.030 * s)
    B.add(lathe([(.010 * s, 0), (.001, .024 * s)], 6), "ho_pollen", (0, .106 * s, .062 * s), (90, 0, 0))
    for x in (-1, 1):
        B.add(_m_blob(5, 4, 1, 0), "ho_wire", (x * .018 * s, .116 * s, .058 * s), scale=.0055 * s)
        B.add(_m_blob(7, 4, 1, 0), _tint(S, "ho_paint", "#3f3a44"), (x * .036 * s, .066 * s, -.012 * s), (-30, 0, 0), (.010 * s, .026 * s, .046 * s))
        B.add(tube([(x * .012 * s, .03 * s, 0), (x * .012 * s, 0, .004 * s)], .003 * s, 4), "ho_pollen")
    B.add(_bx(.030 * s, .008 * s, .075 * s), _tint(S, "ho_paint", "#3f3a44"), (0, .040 * s, -.080 * s), (24, 0, 0))


def watering_can(S, at=(0, 0, 0), yaw=0, node=None, color=None):
    """zinc can, spout towards +x; node: pivot at the middle of the bottom, tilt with rot z = -40 to pour"""
    mats(S)
    B = _B(S, at, yaw)
    A = B.on(node) if node else B
    m = _tint(S, "ho_zinc", color) if color else "ho_zinc"
    A.add(lathe([(.001, 0), (.125, 0), (.13, .015), (.12, .20), (.125, .21), (.115, .225), (.11, .20), (.001, .19)], 18), m)
    for y in (.05, .15):
        A.add(tube([(math.cos(q) * .127, y, math.sin(q) * .127) for q in np.linspace(0, 2 * math.pi, 17)], .006, 4, False), m)
    A.add(tube([(.11, .05, 0), (.20, .12, 0), (.31, .27, 0)], [.028, .020, .015], 8), m)
    A.add(lathe([(.016, 0), (.045, .045), (.001, .058)], 12), "ho_brass", (.31, .27, 0), (0, 0, -42))
    a = np.linspace(-.25, math.pi * .72, 10)
    A.add(tube(np.stack([-.085 - np.sin(a) * .115, .13 + np.cos(a) * .12, 0 * a], 1), .010, 6), m)
    A.add(tube([(-.06, .22, 0), (-.03, .30, 0), (.05, .30, 0), (.09, .22, 0)], .010, 6), m)


def pump(S, at=(0, 0, 0), yaw=0, node="pump_handle", color="#2f7a5a"):
    """cast-iron hand pump on a stone slab with a wooden trough; node = the handle, pivot at its bolt, rot x = -30..25 pumps. The spout points to +z"""
    mats(S)
    B = _B(S, at, yaw, rng=np.random.default_rng(4))
    m = _tint(S, "ho_paint", color)
    B.add(_chunk(1.1, .18, 1.0, B.r), "ho_stone", (0, -.06, 0))
    B.add(lathe([(.001, .1), (.15, .1), (.15, .15), (.075, .18), (.065, .75), (.10, .78), (.10, .84), (.095, 1.12), (.115, 1.14), (.115, 1.19), (.06, 1.24), (.02, 1.27), (.001, 1.30)], 14), m)
    B.add(tube([(0, .98, .06), (0, .99, .24), (0, .94, .33), (0, .84, .36)], [.045, .042, .042, .046], 9), m)
    B.add(_bx(.05, .16, .10, .01), m, (0, 1.18, -.10))
    A = B.on(node, (0, 1.30, -.12))
    A.add(tube([(0, .02, .14), (0, .03, 0), (0, -.05, -.25), (0, -.36, -.48), (0, -.62, -.56)], [.016, .022, .02, .018, .024], 7), m)
    A.add(tube([(0, .02, .12), (0, -.18, .12)], .011, 5), "ho_steel")
    T_ = B.sub((0, .06, .62))
    for s in (-1, 1):
        T_.add(_bx(.92, .26, .04, .008), "ho_wood_old", (0, 0, s * .19), (s * 9, 0, 0))
        T_.add(_bx(.04, .26, .38, .008), "ho_wood_old", (s * .44, 0, 0))
    T_.add(_bx(.90, .03, .36), "ho_wood_old", (0, .01, 0))
    T_.add(Mesh([(-.42, .19, -.18), (.42, .19, -.18), (.42, .19, .18), (-.42, .19, .18)], [[0, 2, 1], [0, 3, 2]]), "ho_water", shadow=False)


def well(S, at=(0, 0, 0), yaw=0, node="well_bucket"):
    """round stone well with a little shingled roof, windlass and a bucket on a rope; node = bucket and rope, pivot at the windlass"""
    mats(S)
    r = np.random.default_rng(6)
    B = _B(S, at, yaw, rng=r)
    for k in range(5):
        n = 12
        for q in range(n):
            a = 2 * math.pi * (q + .5 * (k % 2)) / n
            B.add(_chunk(.33, .165, .22, r), _tint(S, "ho_stone", ("#b9b1a4", "#a39a94", "#c9bba4")[int(r.integers(3))]), (math.sin(a) * .66, -.05 + k * .16, math.cos(a) * .66), (0, deg(a), 0))
    for q in range(11):
        a = 2 * math.pi * q / 11
        B.add(_chunk(.42, .09, .32, r), "ho_stone", (math.sin(a) * .67, .75, math.cos(a) * .67), (0, deg(a), 0))
    B.add(lathe([(.001, .45), (.56, .45)], 18).outward((0, -9, 0)), "ho_water", shadow=False)
    B.add(lathe([(.565, .3), (.565, .8)], 18).outward((0, .5, 0)).move(scale=(1, 1, 1)), "ho_deck")
    for s in (-1, 1):
        B.add(_bv(.12, 2.15, .12, .014), "ho_timber", (s * .80, -.05, 0))
    B.add(tube([(-.95, 1.45, 0), (.95, 1.45, 0)], .055, 9), "ho_timber")
    B.add(tube([(.95, 1.45, 0), (1.05, 1.45, 0), (1.05, 1.18, 0), (1.18, 1.18, 0)], .016, 6), "ho_iron")
    _gable_roof(B, -1.05, 1.05, .62, 2.05, 42, .14, "ho_white_roof", "ho_timber", gut=False, tails=False, ex=.2, wd=.26)
    A = B.on(node, (0, 1.45, 0))
    A.add(tube([(0, 0, .05), (0, -.42, .05)], .012, 5), "ho_cord")
    A.add(tube([(math.cos(q) * .11, -.62 + math.sin(q) * .2, .05) for q in np.linspace(0, math.pi, 9)], .007, 5), "ho_iron")
    A.add(lathe([(.001, -.86), (.10, -.86), (.13, -.62), (.115, -.62), (.095, -.80), (.001, -.80)], 14), "ho_timber", (0, 0, .05))


def stepping_path(S, points, w=.95, seed=3):
    """garden path of flat uneven stones along ground points"""
    mats(S)
    r = np.random.default_rng(seed)
    p = np.array([(q[0], q[1] if len(q) > 2 else 0, q[-1]) for q in points], float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    B, s = _B(S, rng=r), .3
    while s < L[-1]:
        c = np.array([np.interp(s, L, p[:, k]) for k in range(3)])
        a = np.linspace(0, 2 * math.pi, 9)[:-1] + r.uniform(-.2, .2, 8)
        P = np.stack([np.cos(a) * w * .5, np.sin(a) * .30], 1) * r.uniform(.82, 1.08, (8, 1))
        B.add(extrude(P, .06).move(rot=(-90, 0, 0)), _tint(S, "ho_stone", ("#c6bdae", "#b2aca2", "#d2c4aa")[int(r.integers(3))]), c + [r.uniform(-.06, .06), .008, 0], (r.normal(0, .8), r.uniform(-9, 9) + deg(math.atan2(*(p[-1] - p[0])[[0, 2]])), r.normal(0, .8)))
        s += r.uniform(.62, .74)


# ================================================================ the far town
def far_town(S, z=-60, spread=120, x=0.0, seed=5, hills=True, halls=True, steeples=True):
    """a town in the distance: three red-brick halls with white columns and a cupola, two steeples, many small roofs between trees, three hazy ridges behind.
    z = the front of the town, it reaches 45 m back; spread = its width. halls, steeples, hills = False leaves those out"""
    mats(S)
    if "ho_town_leaf" not in S.mats:
        g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
        S.mat("ho_town_leaf", "#4c9436", rough=.85, leafy=True, wind=.02)
        S.mat("ho_town_core", "#25592f", rough=.95)
        S.mat("ho_town_grass", "#ffffff", T.get(S.texdir, "grass", T.grass), 6.0, .95)
        S.mat("ho_town_house", "#ffffff", g("ho_townwall", _t_lattice_wall), 1.0, .85)
        S.mat("ho_town_roof", "#ffffff", g("ho_shingle", _t_shingle), 1.0, .9)
        S.mat("ho_town_brick", "#ffffff", g("ho_brickfront3", _t_brickfront), 1.0, .85)
        S.mat("ho_ridge1", "#ffffff", g("ho_fields", T.fields), 90.0, .95)
        S.mat("ho_ridge2", "#74ab7c", rough=1)
        S.mat("ho_ridge3", "#7fa9c6", rough=1)
        S.mat("ho_ridge_tree", "#3f7f44", rough=.95)
    r = np.random.default_rng(seed)
    B = _B(S, (x, 0, z), 0, rng=r)
    W = spread
    hy = lambda px, pz: (7.0 * np.clip(-pz / 45, 0, 1) ** 1.15 + 1.5 * np.sin(px * .061 + 1) * np.clip(-pz / 18, 0, 1) + 1.0 * np.sin(px * .15 + pz * .09) * np.clip(-pz / 14, 0, 1)) * np.clip((W * .72 - np.abs(px)) / (W * .16), 0, 1) - .35 * np.clip(1 + pz / 8, 0, 1)
    gx, gz = np.meshgrid(np.linspace(-W * .74, W * .74, 60), np.linspace(8, -62, 26))
    B.add(sheet(np.stack([gx, np.where(gz > 0, -.35, hy(gx, gz)), gz], 2)).outward((0, -999, 0)), "ho_town_grass", shadow=False)
    H = lambda px, pz: float(hy(np.array(px, float), np.array(pz, float)))
    taken = []

    def hall(px, pz, w=17., h=8.4, d=9., yaw=0, cup=True):
        y = H(px, pz) - .6
        F = B.sub((px, y, pz), yaw)
        m = _bx(w, h + .6, d)
        q = Mesh(m.v, m.i, m.n, np.where(np.abs(m.n[:, 2:]) > .5, m.v[:, :2] / [w, h + .6] + [.5, 0], np.stack([m.v[:, 2] / w + .5, m.v[:, 1] / (h + .6)], 1)))
        F.add(q, "ho_town_brick")
        F.add(_bx(w + .7, .55, d + .7, .05), "ho_trim", (0, h + .5, 0))
        G = F.sub((0, 0, d / 2))
        for k in range(6):
            G.add(lathe([(.55, 0), (.55, .4), (.40, .6), (.33, h - .7), (.55, h - .35), (.55, h)], 9), "ho_trim", ((k - 2.5) * 1.55, .5, 2.2))
        G.add(_bx(9.2, .6, 3.2, .04), "ho_cement", (0, 0, 1.6))
        for k in range(3):
            G.add(_bx(8.2, .2 * (3 - k), .5), "ho_cement", (0, 0, 3.4 + k * .5))
        G.add(_bx(9.4, .8, 3.2, .04), "ho_trim", (0, h + .45, 1.5))
        G.add(extrude([(-5.0, 0), (5.0, 0), (0, 2.3)], 3.3), "ho_trim", (0, h + 1.25, 1.5))
        G.add(extrude([(-3.6, .28), (3.6, .28), (0, 1.75)], .1), "ho_cement", (0, h + 1.25, 3.18))
        t, D = 24, d / 2 + .3
        for yw in (0, 180):
            E = F.sub((0, 0, 0), yw)
            E.add(Mesh([(-w / 2 - .3, h + 1.0, D), (w / 2 + .3, h + 1.0, D), (w / 2 - 2.5, h + 1.0 + D * .62, 0), (-w / 2 + 2.5, h + 1.0 + D * .62, 0)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (9, 0), (9, 3), (0, 3)]), _tint(S, "ho_town_roof", "#6b7280"))
        for yw in (90, -90):
            E = F.sub((0, 0, 0), yw)
            E.add(Mesh([(-D, h + 1.0, w / 2 + .3), (D, h + 1.0, w / 2 + .3), (0, h + 1.0 + D * .62, w / 2 - 2.5)], [[0, 1, 2]], uv=[(0, 0), (5, 0), (2.5, 3)]), _tint(S, "ho_town_roof", "#6b7280"))
        if cup:
            C = F.sub((0, h + 1.0 + D * .50, 0))
            C.add(_bx(2.6, 1.3, 2.6, .05), "ho_trim")
            C.add(lathe([(1.05, 1.3), (1.05, 3.4)], 8, False), "ho_trim")
            for k in range(8):
                a = (k + .5) * math.pi / 4
                C.add(_bv(.42, 1.4, .10), "ho_deck", (math.sin(a) * .98, 1.6, math.cos(a) * .98), (0, deg(a), 0))
            C.add(lathe([(1.35, 3.4), (1.35, 3.6), (1.15, 3.7), (1.0, 4.3), (.6, 4.8), (.2, 5.05), (.12, 5.5), (.001, 6.3)], 10), _tint(S, "ho_paint", "#e8bf4a"))
        for sx in (-1, 1):
            F.add(_bx(1.0, 2.4, .8), "ho_brick", (sx * w * .36, h + 2.0, -.8))
        taken.append((px, pz, w * .62, d + 5))

    def church(px, pz, yaw=0, white=True, h=5.2):
        y = H(px, pz) - .4
        F = B.sub((px, y, pz), yaw)
        wl = "ho_trim" if white else "ho_brick"
        F.add(extrude([(-3.2, 0), (3.2, 0), (3.2, h), (0, h + 3.4), (-3.2, h)], 10), wl, (0, 0, -3))
        for s in (-1, 1):
            E = F.sub((0, 0, -3), 90 * s)
            E.add(_bx(10.6, .16, 4.95, 0, False), _tint(S, "ho_town_roof", "#5b5f70"), (0, h + 1.72, 1.66), (46.7, 0, 0))
            for k in range(4):
                E.add(_bv(.75, 2.3, .06), "ho_deck", (-3.6 + k * 2.4, 1.5, 3.2))
        F.add(_bx(2.7, h + 4.2, 2.7, .05), wl, (0, 0, 2.6))
        F.add(_bx(3.1, .35, 3.1, .05), "ho_trim", (0, h + 4.1, 2.6))
        F.add(lathe([(1.25, 0), (1.25, 1.9)], 8, False), "ho_trim", (0, h + 4.4, 2.6))
        for k in range(8):
            a = (k + .5) * math.pi / 4
            F.add(_bv(.5, 1.3, .1), "ho_deck", (math.sin(a) * 1.14, h + 4.7, 2.6 + math.cos(a) * 1.14), (0, deg(a), 0))
        F.add(lathe([(1.5, 0), (1.45, .2), (.62, 3.4), (.06, 8.2), (.001, 8.3)], 8, False), _tint(S, "ho_paint", "#5f7f8c" if white else "#7a8a94"), (0, h + 6.3, 2.6))
        F.add(_bv(.10, 1.1, .10), "ho_brass", (0, h + 14.4, 2.6))
        F.add(_bx(.62, .10, .10), "ho_brass", (0, h + 15.0, 2.6))
        F.add(_bx(1.4, 2.6, .12, .03), _tint(S, "ho_paint", "#8a2f2a"), (0, .5, 4.0))
        taken.append((px, pz, 5, 9))
    if halls:
        hall(-3, -36, 20, 8.6, 9)
        hall(25, -30, 14, 7.2, 8, -16, False)
        hall(-29, -41, 15, 7.6, 8, 14, True)
    if steeples:
        church(-17, -20, 10)
        church(41, -24, -14, False, 5.6)
    # small houses in loose rows
    P = []
    for _ in range(900):
        px, pz = r.uniform(-W * .56, W * .56), -r.uniform(4, 47)
        if any(abs(px - q[0]) < q[2] + 4 and abs(pz - q[1]) < q[3] for q in taken) or any(math.hypot(px - q[0], pz - q[1]) < 8.4 for q in P):
            continue
        P.append((px, pz))
        if len(P) >= 58:
            break
    n = len(P)
    P = np.array([(a, H(a, b) - .5, b) for a, b in P])
    yw = r.choice([0, 0, 90, -90, 20, -25], n) + r.uniform(-12, 12, n)
    sc = np.stack([r.uniform(6.0, 8.5, n), r.uniform(3.4, 5.4, n), r.uniform(5, 7, n)], 1)
    wall = np.array([_lin(c) for c in ("#f6ecd2", "#f3d890", "#e8b9a0", "#cfe0ea", "#ffffff", "#d9dcc0", "#e9c6a8", "#c9634a")])[r.integers(0, 8, n)]
    m = _bx(1, 1, 1)
    body = Mesh(m.v, m.i, m.n, np.where(np.abs(m.n[:, 1:2]) > .5, .02, np.where(np.abs(m.n[:, 2:]) > .5, m.v[:, :2] + [.5, 0], np.stack([m.v[:, 2] + .5, m.v[:, 1]], 1))))
    B.scat(body, "ho_town_house", P, np.stack([np.zeros(n), yw, np.zeros(n)], 1), sc, wall)
    tri = Mesh([(-.5, 0, .5), (-.5, 0, -.5), (-.5, .5, 0), (.5, 0, .5), (.5, 0, -.5), (.5, .5, 0)], [[0, 2, 1], [3, 4, 5]], uv=np.full((6, 2), .02)).flat()
    B.scat(tri, "ho_town_house", P + [0, 1, 0] * sc, np.stack([np.zeros(n), yw, np.zeros(n)], 1), sc * [1, 0, 1] + [0, 1, 0] * sc[:, 2:] * .95, wall)
    V, U = [], []
    for s in (1, -1):
        V += [(-.56, -.08, .60 * s), (.56, -.08, .60 * s), (.56, .53, 0), (-.56, .53, 0), (-.56, -.14, .60 * s), (.56, -.14, .60 * s)]
        U += [(0, 0), (4, 0), (4, 2), (0, 2), (0, 0), (4, 0)]
    roof = Mesh(V, [[0, 1, 2], [0, 2, 3], [4, 5, 1], [4, 1, 0], [7, 6, 9], [7, 9, 8], [11, 10, 6], [11, 6, 7]], uv=U)
    roof = Mesh(roof.v[roof.i.ravel()], np.arange(24), uv=roof.uv[roof.i.ravel()])
    cr = np.array([_lin(c) for c in ("#a8503c", "#7a4a40", "#5f6672", "#8d6a58", "#4f5560", "#b8674a")])[r.integers(0, 6, n)]
    B.scat(roof, "ho_town_roof", P + [0, 1, 0] * sc, np.stack([np.zeros(n), yw, np.zeros(n)], 1), sc * [1, 0, 1] + [0, 1, 0] * sc[:, 2:] * .95, cr)
    V, I = [], []
    for x in (-1, 1):
        for z in (-1, 1):
            o = len(V)
            V += [(x * .562, -.085, .605 * z), (x * .562, .535, 0), (x * .562, .425, 0), (x * .562, -.195, .605 * z), (x * .49, .425, 0), (x * .49, -.195, .605 * z)]
            f = [[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]]
            I += [[o + q for q in (t if x * z < 0 else t[::-1])] for t in f]
    barge = Mesh(np.array(V)[np.array(I).ravel()], np.arange(3 * len(I)))
    B.scat(barge, "ho_trim", P + [0, 1, 0] * sc, np.stack([np.zeros(n), yw, np.zeros(n)], 1), sc * [1, 0, 1] + [0, 1, 0] * sc[:, 2:] * .95)
    B.scat(_bx(.7, 2.0, .7), "ho_brick", P + [0, 1, 0] * (sc + sc[:, 2:] * .28) + np.stack([np.cos(np.radians(yw)) * sc[:, 0] * .26, 0 * yw, -np.sin(np.radians(yw)) * sc[:, 0] * .26], 1))
    # trees: near ones have separate leaves, far ones are lumps
    Q, R = [], []
    for _ in range(4000):
        px, pz = r.uniform(-W * .66, W * .66), 2 - 54 * r.random() ** 1.1
        if any(abs(px - q[0]) < q[2] and -3.5 < pz - q[1] < q[3] for q in taken) or any(math.hypot(px - q[0], (pz - q[2]) * 1.0) < 5.2 for q in P) or any(math.hypot(px - q[0], pz - q[1]) < 3.6 for q in Q):
            continue
        Q.append((px, pz))
        R.append(r.uniform(3.4, 6.2) * (1.0 if pz < -6 else .8))
        if len(Q) >= 175:
            break
    Q = np.array([(a, H(a, b), b) for a, b in Q])
    R = np.array(R)
    n = len(Q)
    B.scat(lathe([(.26, -.4), (.15, 1.0)], 5, False), "ho_bark_log", Q, scale=np.stack([R * .28, R * .62, R * .28], 1))
    c0, c1, u1, s1, k1 = [], [], [], [], []
    for q, s in zip(Q, R):
        hue = np.array([r.uniform(.8, 1.35), 1, r.uniform(.8, 1.1)])
        for j in range(3):
            o = r.normal(0, 1, 3) * [.26, .12, .26] * s
            b = s * r.uniform(.42, .56)
            c = q + [0, s * .92, 0] + o + [0, s * .12 * j, 0]
            c0.append((c, b * .86))
            m = 15
            d = r.normal(0, 1, (m, 3))
            d[:, 1] = d[:, 1] * .8 + .25
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            c1.append(c + d * b * .92)
            u1.append(d + [0, .3, 0])
            s1.append(np.full(m, b * .62) * r.uniform(.8, 1.2, m))
            k1.append((.66 + .45 * d[:, 1:2] + .12 * d[:, :1] + r.normal(0, .08, (m, 1))) * hue)
    C, b0 = np.array([q[0] for q in c0]), np.array([q[1] for q in c0])
    B.scat(_m_blob(6, 3, .85, .12), "ho_town_core", C, r.uniform(0, 360, (len(C), 3)) * [0, 1, 0], b0)
    c1 = np.vstack(c1)
    B.scat(_m_leaves(3, .74, 62, False), "ho_town_leaf", c1, up=np.vstack(u1), spin=r.uniform(0, 360, len(c1)), scale=np.concatenate(s1), color=np.clip(np.vstack(k1), .35, 1.5))
    if hills:
        for k, (mat, r0, r1, h, tr) in enumerate((("ho_ridge1", 62, 120, 17, 420), ("ho_ridge2", 120, 190, 30, 0), ("ho_ridge3", 200, 290, 52, 0))):
            a = np.linspace(-72, 72, 90) * math.pi / 180
            ph = r.uniform(0, 6, 5)
            f = .5 + .5 * sum(np.sin(a * q * (2.3 + k * .4) + p) / q ** .8 for q, p in zip((1, 2, 4, 7, 11), ph)) / 2.0
            rows = [np.stack([np.sin(a) * (r0 + (r1 - r0) * t), -2 + h * math.sin(math.pi / 2 * min(1, t * 1.2)) * (.35 + .65 * np.clip(f, 0, 1.2)), -np.cos(a) * (r0 + (r1 - r0) * t)], 1) for t in np.linspace(0, 1, 12)]
            V = np.array(rows)
            g = sheet(V).outward((0, -9999, 0))
            g.uv = g.v[:, [0, 2]]
            B.add(g, mat, (0, 0, 14), shadow=False)
            if tr:
                i, j = r.integers(1, 11, tr), r.integers(2, 87, tr)
                j = np.where(r.random(tr) < .6, (np.round(j / 9) * 9).astype(int).clip(2, 87), j)      # hedgerows
                q = V[i, j] + (V[np.minimum(i + 1, 11), j] - V[i, j]) * r.random((tr, 1)) + [0, .8, 14]
                B.scat(_m_blob(5, 3, .8, .15), "ho_ridge_tree", q, np.stack([np.zeros(tr), r.uniform(0, 360, tr), np.zeros(tr)], 1), r.uniform(1.1, 2.6, tr), _tones(r, tr, .7, 1.25, .1), shadow=False)


# ================================================================ the record room
def record_room(S):
    """record room of a public office, 7.5 m wide, 13 m deep, 4.5 m high: a wall of 143 drawers at the back, a desk with a green lamp and a huge open book,
    shelves of ledgers, a ladder on a brass rail, maps, a tall window on the left with a sunbeam. The camera looks from +z. Looks: indoor, day, dusk, night.
    settings (the plan's "setup" of the place that calls this): wall = colour of the plaster, wood = colour of the drawer fronts; ladder, book, sunbeam = false leaves that out
    moving parts: drawer (one drawer, pivot at its middle: pos z +.45 pulls it out), dust (hidden: give it a scale), ladder (slides: pos x), lawbook (the whole book),
      bookcover (its upper half, hinge along the spine: rot z 0 = open, -180 = shut)
    standing points: drawers (before the wall of drawers), drawer_place (the moving drawer), clerk (behind the desk), desk_front, book (on the desk)
    recolourable: ho_rr_wall, ho_rr_panel, ho_rr_floor, ho_drawer, ho_case, ho_rug, ho_leather, ho_green_glass"""
    mats(S)
    o = getattr(S, "opt", None) or {}
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    if "ho_rr_wall" not in S.mats:
        wc = o.get("wall")
        S.mat("ho_rr_wall", "#ffffff", g("ho_rr_wall" + ("_" + wc[1:].lower() if wc else ""), _t_rough, wc or "#8fae8c", 1024, 62, 5, .16, 60), 3.0, .95, bump=.15)
        S.mat("ho_rr_panel", "#ffffff", g("ho_rr_panel", T.panels, "#7a4a2a", 1024, 4, 1, 74), 2.2, .6, bump=.6)
        S.mat("ho_rr_floor", "#b9783f", g("ho_grain", _t_grain), 1.8, .5, bump=.4)
        S.mat("ho_drawer", o.get("wood") or "#c07a3c", g("ho_grain", _t_grain), .9, .5, bump=.3)
        S.mat("ho_case", "#7a4524", g("ho_grain", _t_grain), 1.3, .55, bump=.35)
        S.mat("ho_page", "#ffffff", g("ho_page", _t_page), 1.0, .9)
        S.mat("ho_edges", "#ffffff", g("ho_edges", _t_edges), .5, .9, bump=.3)
        S.mat("ho_leather", "#8a3422", g("ho_leather", _t_leather), .5, .5, bump=.35)
        S.mat("ho_book", "#ffffff", g("ho_leather", _t_leather), .5, .55, bump=.3)
        S.mat("ho_paper", "#f4e8cc", g("ho_cloth_plain", _t_cloth, 512, 51, False), .6, .95)
        S.mat("ho_green_glass", "#1f9a62", rough=.15, emit=.35)
        S.mat("ho_rug", "#ffffff", g("ho_rug", T.weave, "#8a2f38", "#e0ad50", "#23406a", 1024, 77), 1.0, .95, bump=.3)
        S.mat("ho_dust", "#cdbb9c", rough=1)
        S.mat("ho_beam", "#fff0c4", g("shaft", T.shaft), 1.0, kind="glow", alpha=.20)
        S.mat("ho_mote", "#fff2cf", kind="glow", alpha=.55)
        S.mat("ho_sky", "#cfe8fb", kind="flat", emit=1.05)
    for k in ("indoor", "day", "night", "dusk"):
        looks.dome(S, k)
    S.room = [-3.3, 3.3, .25, 4.2, -2.0, 8.5]
    r = np.random.default_rng(17)
    B = _B(S, rng=r)
    X, Z, H = 3.75, -3.35, 4.5
    # floor of single boards, walls, ceiling
    n = 34
    xs = -X - .6 + (np.arange(n) + .5) * (2 * X + 1.2) / n
    for z0, z1 in ((Z - .1, .4), (.4, 4.2), (4.2, 9.5)):
        off = r.uniform(-.5, .5, n)
        L = z1 - z0
        B.scat(_bx((2 * X + 1.2) / n - .008, .03, 1), "ho_rr_floor", np.stack([xs, np.full(n, -.03), np.full(n, (z0 + z1) / 2)], 1), scale=np.stack([np.ones(n), np.ones(n), np.full(n, L - .01)], 1), color=_tones(r, n, .68, 1.16, .05))
    B.add(_bx(2 * X + 1.4, .02, 13), "ho_deck", (0, -.055, 3))

    def wall(F, W, hole=None):
        q = lambda a, b, c, d: [[a, c, 0], [b, c, 0], [b, d, 0], [a, d, 0]]
        spans = [(-W / 2, W / 2, 0, H)] if not hole else [(-W / 2, hole[0], 0, H), (hole[1], W / 2, 0, H), (hole[0], hole[1], 0, hole[2]), (hole[0], hole[1], hole[3], H)]
        for a, b, c, d in spans:
            for m, u, v in (("ho_rr_panel", c, min(d, 1.1)), ("ho_rr_wall", max(c, 1.1), d)):
                if v - u > .01:
                    F.add(Mesh(q(a, b, u, v), [[0, 1, 2], [0, 2, 3]], uv=[[p[0], p[1]] for p in q(a, b, u, v)]), m)
        for y, hh, dd in ((0, .20, .05), (1.06, .09, .07), (H - .24, .24, .16), (H - .34, .06, .09)):
            for a, b in ([(-W / 2, W / 2)] if not hole or not (hole[2] < y + hh and y < hole[3]) else [(-W / 2, hole[0] - .1), (hole[1] + .1, W / 2)]):
                F.add(_bx(round(b - a, 3), hh, dd, .012), "ho_case", ((a + b) / 2, y, dd / 2))
    wall(B.sub((0, 0, Z)), 2 * X)
    wall(B.sub((-X, 0, 2.6), 90), 12)
    F = B.sub((X, 0, 2.6), -90)                                       # right wall: local x runs towards +z
    wx, ww, wy, wh = -2.55, 1.7, 1.15, 2.55
    wall(F, 12, (wx - ww / 2, wx + ww / 2, wy, wy + wh))
    B.add(Mesh([(-X, H, Z), (X, H, Z), (X, H, 9), (-X, H, 9)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (3, 0), (3, 5), (0, 5)]), "ho_trim", shadow=False)
    for z in (-1.6, 1.0, 3.6):
        B.add(_bx(2 * X, .26, .24, .02), "ho_case", (0, H - .26, z))
    # the window: frame, sashes, view of leaves, beam
    for s in (-1, 1):
        F.add(_bv(.14, wh + .1, .14, .012), "ho_trim", (wx + s * (ww / 2 + .05), wy - .05, .05))
        F.add(_bv(.03, wh, .34), "ho_trim", (wx + s * (ww / 2 - .01), wy, -.15))
    F.add(_bx(ww + .50, .20, .16, .014), "ho_trim", (wx, wy + wh, .06))
    F.add(_bx(ww + .44, .07, .52, .014), "ho_trim", (wx, wy - .07, .04))
    for y in (0, wh / 2 - .04, wh - .08):
        F.add(_bx(ww, .08, .08), "ho_trim", (wx, wy + y, -.18))
    for k in (1, 2):
        F.add(_bv(.035, wh, .05), "ho_trim", (wx - ww / 2 + ww * k / 3, wy, -.18))
    for y in (.25, .75):
        F.add(_bx(ww, .035, .05), "ho_trim", (wx, wy + wh * y, -.18))
    F.add(Mesh([(wx - 3, -.5, -2.4), (wx + 3, -.5, -2.4), (wx + 3, 5.5, -2.4), (wx - 3, 5.5, -2.4)], [[0, 1, 2], [0, 2, 3]]), "ho_sky", shadow=False)
    n = 190
    q = np.stack([wx + r.uniform(-2.2, 2.2, n), r.uniform(.6, 4.6, n), -1.7 + r.uniform(-.4, .4, n)], 1)
    keep = np.sin(q[:, 0] * 2.1 + 1) * .7 + np.sin(q[:, 1] * 1.7) * .6 + r.normal(0, .4, n) > -.05
    q = q[keep]
    F.scat(_m_leaves(5, .5), "ho_shrub", q, up=r.normal(0, .5, (len(q), 3)) + [0, .3, 1], spin=r.uniform(0, 360, len(q)), scale=r.uniform(.28, .5, len(q)), color=_tones(r, len(q), .9, 1.9, .12), shadow=False)
    F.add(tube([(wx - .9, -.5, -1.9), (wx - .7, 2.0, -1.8), (wx + .3, 4.6, -1.7)], [.16, .13, .08], 8), "ho_bark_log", shadow=False)
    if (getattr(S, "opt", None) or {}).get("sunbeam", True) is not False:
        for k, (a, b) in enumerate(((-.48, -.18), (-.15, .15), (.18, .48))):
            p0, p1 = wx + a * ww, wx + b * ww
            F.add(Mesh([(p0, wy + wh, -.02), (p1, wy + wh, -.02), (p1 + .75, .02, 3.1), (p0 + .75, .02, 3.1)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 1), (1, 1), (1, 0), (0, 0)]), "ho_beam", shadow=False)
            F.add(Mesh([(p0, wy + .1, -.02), (p1, wy + .1, -.02), (p1 + .5, .02, 1.3), (p0 + .5, .02, 1.3)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 1), (1, 1), (1, 0), (0, 0)]), "ho_beam", shadow=False)
        n = 150
        t = r.random(n)
        q = np.stack([wx + r.uniform(-.8, 1.4, n) , .15 + (1 - t) * 3.0 * r.uniform(.5, 1, n), .1 + t * 2.8], 1)
        F.scat(_m_blob(3, 2, 1, 0), "ho_mote", q, scale=r.uniform(.002, .0052, n), shadow=False)
    # ---- the wall of drawers
    x0, cw, ch, nc, nr, zf, yb = -3.62, .425, .255, 11, 13, Z + .62, .34
    cwid = nc * cw
    C = B.sub((x0 + cwid / 2, 0, zf))
    top = yb + nr * ch
    C.add(_bx(cwid + .14, .30, .66, .014), "ho_case", (0, 0, -.31))
    C.add(_bx(cwid + .20, .06, .72, .014), "ho_case", (0, .285, -.31))
    C.add(_bx(cwid + .16, .16, .70, .016), "ho_case", (0, top + .02, -.30))
    C.add(_bx(cwid + .30, .07, .80, .02), "ho_case", (0, top + .18, -.30))
    for s in (-1, 1):
        C.add(_bv(.09, round(top, 3), .66, .012), "ho_case", (s * (cwid / 2 + .03), 0, -.31))
    dc, dr_ = 7, 4                                                    # the drawer that moves: column, row
    for k in range(nr + 1):
        C.add(_bx(cwid, .022, .10), "ho_case", (0, yb + k * ch - .011, -.055))
    for k in range(nc + 1):
        C.add(_bv(.024, nr * ch, .10), "ho_case", (-cwid / 2 + k * cw, yb, -.058))
    C.add(Mesh([(-cwid / 2, yb, -.50), (cwid / 2, yb, -.50), (cwid / 2, top, -.50), (-cwid / 2, top, -.50)], [[0, 1, 2], [0, 2, 3]]), "ho_deck")
    fw, fh_ = cw - .034, ch - .032
    P = np.array([(-cwid / 2 + (c + .5) * cw, yb + (q + .5) * ch, 0) for q in range(nr) for c in range(nc) if (c, q) != (dc, dr_)])
    n = len(P)
    jut = np.where(r.random(n) < .10, r.uniform(.02, .07, n), r.uniform(0, .006, n))
    P[:, 2] = jut
    tone = _tones(r, n, .72, 1.22, .05)

    def front(put):
        put(_bx(fw, fh_, .03, .008, False), "ho_drawer", (0, 0, 0))
        put(_bx(fw - .06, fh_ - .055, .012, .005, False), "ho_drawer", (0, 0, .018))
        put(_bx(.135, .062, .008, .002, False), "ho_brass", (0, .045, .026))
        put(_bx(.112, .042, .006, 0, False), "ho_paper", (0, .045, .0295))
        a = np.linspace(0, math.pi, 7)
        cup = sheet([np.stack([np.cos(a) * .058 * q, -np.sin(a) * .036 * q + .0, np.full(7, z)], 1) for q, z in ((1, .0), (.98, .018), (.72, .030), (.02, .034))])
        cup = cup.outward((0, 0, -.05))
        put(cup.move((0, -.022, .024), (0, 0, 180)), "ho_brass", (0, 0, 0))
    front(lambda m, mat, p: C.scat(m, mat, P + np.array(p), color=tone if mat == "ho_drawer" else None))
    C.scat(_bx(.05, .006, .003, 0, False), "ho_wire", np.vstack([P + [r.uniform(-.01, .01), .05, .033], P + [0, .038, .033]]), scale=np.stack([r.uniform(.6, 1.6, 2 * n), np.ones(2 * n), np.ones(2 * n)], 1), shadow=False)
    dx, dy = -cwid / 2 + (dc + .5) * cw, yb + (dr_ + .5) * ch
    dl = .46
    D = C.on("drawer", (dx, dy, -dl / 2))                             # pivot = the middle of the drawer
    front(lambda m, mat, p: D.add(m, mat, np.array(p) + [0, 0, dl / 2]))
    w2, h2 = fw - .02, fh_ - .03
    for s in (-1, 1):
        D.add(_bx(.014, h2, dl - .02), "ho_timber", (s * (w2 / 2 - .007), -h2 / 2, -.01))
    D.add(_bx(w2, h2, .014), "ho_timber", (0, -h2 / 2, -dl / 2 + .01))
    D.add(_bx(w2, .012, dl - .02), "ho_timber", (0, -h2 / 2, -.01))
    n = 60
    D.scat(_m_blob(5, 3, .5, .2), "ho_dust", np.stack([r.uniform(-.45, .45, n) * w2, np.full(n, -h2 / 2 + .014), r.uniform(-.45, .45, n) * dl], 1), scale=r.uniform(.004, .014, n), color=_tones(r, n, .8, 1.2, .05))
    U = C.on("dust", (dx, dy, .28))                                   # hidden until the plan gives it a size
    S.nodes["dust"]["scale"] = [.001, .001, .001]
    n = 260
    t = r.random(n)
    q = np.stack([r.normal(0, .10, n) * (.6 + t), -t * .62, r.normal(0, .11, n) * (.6 + t)], 1)
    U.scat(_m_blob(5, 3, .6, .25), "ho_dust", q, r.uniform(0, 360, (n, 3)), r.uniform(.003, .013, n), _tones(r, n, .75, 1.25, .05))
    for k in range(5):
        U.add(_m_blob(7, 5, .7, .25, k), "ho_dust", (r.uniform(-.1, .1), -.1 - k * .12, r.uniform(-.1, .1)), scale=.022 + .006 * k)
    # on top of the case: rolled maps, boxes, a globe
    T1 = C.sub((0, top + .25, -.28))
    for k in range(9):
        L = r.uniform(.7, 1.15)
        q = k if k < 5 else k - 4.5
        _scroll(T1, (-1.5 + q * .125, .055 + (.10 if k >= 5 else 0), r.uniform(-.05, .05)), L, .052, (0, 90 + r.uniform(-4, 4), 0), k)
    for k, (bx_, w_, h_) in enumerate(((-.35, .55, .34), (.32, .50, .28), (.34, .44, .24))):
        T1.add(_bx(w_, h_, .42, .015), _tint(S, "ho_paint", ("#a98a5c", "#7f8f6a", "#b3705a")[k]), (bx_, .285 if k == 2 else 0, 0), (0, r.uniform(-8, 8), 0))
        T1.add(_bx(w_ + .03, .05, .45, .01), _tint(S, "ho_paint", ("#a98a5c", "#7f8f6a", "#b3705a")[k]), (bx_, (.285 if k == 2 else 0) + h_, 0), (0, r.uniform(-4, 4), 0))
    E = T1.sub((1.45, 0, .05), 24)
    E.add(lathe([(.001, 0), (.15, 0), (.14, .03), (.03, .06), (.025, .13)], 14), "ho_wood_dark")
    E.add(sphere(.21, 20, 12), _tint(S, "ho_paint", "#5c9cb8"), (0, .37, 0))
    for k, d0 in enumerate(((.2, .5, .8), (-.7, .1, .7), (.8, -.3, .45), (-.1, -.5, .8), (.5, .7, -.5), (-.8, .4, -.3))):
        for j in range(4):                                           # land: a few round patches that run into each other
            d = np.array(d0) + r.normal(0, .20, 3)
            d /= np.linalg.norm(d)
            E.scat(_m_blob(11, 4, .20, .10, j), _tint(S, "ho_paint", ("#a9bb62", "#d2b866")[k % 2]), [np.array([0, .37, 0]) + d * .194], up=[d], scale=[r.uniform(.045, .085)])
    a = np.linspace(-1.4, 1.75, 14)
    E.add(tube(np.stack([np.cos(a) * .235, .37 + np.sin(a) * .235, 0 * a], 1), .010, 5), "ho_brass")
    # ---- shelves with ledgers on the right of the back wall
    sx0, sx1 = x0 + cwid + .16, X - .06
    sw = sx1 - sx0
    K = B.sub(((sx0 + sx1) / 2, 0, Z + .24))
    for s in (-1, 1):
        K.add(_bv(.07, top + .24, .46, .012), "ho_case", (s * (sw / 2 - .035), 0, 0))
    K.add(_bx(sw + .08, .10, .54, .016), "ho_case", (0, top + .16, .02))
    K.add(Mesh([(-sw / 2, 0, -.2), (sw / 2, 0, -.2), (sw / 2, top + .2, -.2), (-sw / 2, top + .2, -.2)], [[0, 1, 2], [0, 2, 3]]), "ho_deck")
    ns = 7
    sh = (top - .05) / ns
    book, pages, band = _m_ledger()
    cols = [_lin(c) for c in ("#8a2a24", "#2f5a44", "#b4854a", "#2c4a74", "#5a2f4a", "#7a4a2a", "#c9a86a", "#3f3a44")]
    bp, bs, bc, br = [], [], [], []
    for k in range(ns):
        y = .10 + k * sh
        K.add(_bx(sw - .1, .045, .44, .008), "ho_case", (0, y - .045, 0))
        u = -sw / 2 + .09
        gap = r.integers(0, 3)
        while u < sw / 2 - .15:
            if r.random() < .10:
                lie = min(3, int((sh - .1) / .085))
                for j in range(lie):
                    bp.append((u + .20, y + .04 + j * .085, .0))
                    bs.append((.08, .30, .36))
                    br.append((0, r.uniform(-6, 6), 90))
                    bc.append(cols[int(r.integers(8))] * r.uniform(.8, 1.2))
                u += .42
                continue
            tk, hh = r.uniform(.055, .115), sh * r.uniform(.70, .88)
            lean = 0 if r.random() < .9 else -8
            bp.append((u + tk / 2 + (.03 if lean else 0), y + hh / 2 + .004, .02 + r.uniform(-.02, .02)))
            bs.append((tk, hh, .33))
            br.append((0, 0, lean))
            bc.append(cols[int(r.integers(8))] * r.uniform(.8, 1.2))
            u += tk + .006 + (.05 if lean else 0)
    bp, bs, br, bc = map(np.array, (bp, bs, br, bc))
    K.scat(book, "ho_book", bp, br, bs, bc)
    K.scat(pages, "ho_edges", bp, br, bs)
    K.scat(band, "ho_brass", bp, br, bs, shadow=False)
    # ---- ladder on a brass rail
    C.add(tube([(-cwid / 2, top - .10, .10), (cwid / 2, top - .10, .10)], .016, 7), "ho_brass")
    for u in np.linspace(-cwid / 2 + .1, cwid / 2 - .1, 5):
        C.add(tube([(u, top - .10, .02), (u, top - .10, .10)], .012, 5), "ho_brass")
    if o.get("ladder", True) is not False:
        lad = C.on("ladder", (-1.55, 0, .82))
        an = math.atan2(.70, top - .08)
        for s in (-1, 1):
            lad.add(_bv(.045, round(math.hypot(.70, top - .08) + .1, 3), .085, .010), "ho_timber", (s * .23, .03, 0), (-deg(an), 0, 0))
            lad.add(tube([(s * .23, top - .04, -.66), (s * .23, top + .0, -.72), (s * .23, top - .06, -.76)], .010, 5), "ho_brass")
            lad.add(lathe([(.001, -.02), (.05, -.02), (.05, .02), (.001, .02)], 12).move(rot=(0, 0, 90)), "ho_iron", (s * .265, .05, .02))
        for k in range(11):
            y = .28 + k * .28
            lad.add(_bx(.44, .028, .095, .006), "ho_timber", (0, y, -y * math.tan(an) + .002))
    # ---- desk
    dk = B.sub((1.15, 0, -.35))
    W, Dp, Hh = 2.15, 1.05, .82
    dk.add(_bx(W, .065, Dp, .016), "ho_wood_dark", (0, Hh - .065, 0))
    dk.add(_bx(W - .22, .006, Dp - .22), _tint(S, "ho_leather", "#2f6b4c"), (0, Hh, 0))
    for y in (Hh + .003,):
        for a, b, c, d in ((W - .20, .012, 0, Dp / 2 - .105), (W - .20, .012, 0, -Dp / 2 + .105), (.012, Dp - .20, W / 2 - .105, 0), (.012, Dp - .20, -W / 2 + .105, 0)):
            dk.add(_bx(a, .006, b), "ho_brass", (c, y - .002, d))
    dk.add(_bx(W - .10, .05, Dp - .10, .01), "ho_wood_dark", (0, Hh - .115, 0))
    for s in (-1, 1):
        dk.add(_bx(.62, Hh - .20, Dp - .16, .012), "ho_wood_dark", (s * (W / 2 - .40), .09, 0))
        dk.add(_bx(.68, .10, Dp - .10, .014), "ho_wood_dark", (s * (W / 2 - .40), 0, 0))
        dk.add(_bx(.46, Hh - .38, .03, .014), "ho_wood_dark", (s * (W / 2 - .40), .18, Dp / 2 - .075))
        dk.add(_bx(.36, Hh - .48, .02, .012), "ho_wood_dark", (s * (W / 2 - .40), .23, Dp / 2 - .055))
        dk.add(_bx(.03, Hh - .38, Dp - .4, .014), "ho_wood_dark", (s * (W / 2 - .085), .18, 0))
        for z in (-1, 1):
            for q in ((.05, .03, .05),):
                dk.add(_bx(.07, .07, .07, .012), "ho_brass", (s * (W / 2 - .03), Hh - .066, z * (Dp / 2 - .03)))
    dk.add(_bx(.86, Hh - .30, .03, .01), "ho_wood_dark", (0, .16, .18))
    top_ = dk.sub((0, Hh + .008, 0))
    # the huge book: node lawbook holds all, bookcover = the upper half, hinge along the spine
    if o.get("book", True) is not False:
        BK = top_.on("lawbook", (.10, 0, -.02), -7)
        th, bw_, bl = .115, .37, .56
        _halfbook(BK, th, bw_, bl, 1, lying=True)
        CV = BK.on("bookcover", (0, th + .012, 0))
        _halfbook(CV, th, bw_, bl, -1, lying=False)
        BK.add(_bx(.05, .014, bl + .03, .004), "ho_leather", (0, 0, 0))
    # lamp with a green shade
    LP = top_.sub((-.72, 0, -.20), 8)
    LP.add(lathe([(.001, 0), (.125, 0), (.125, .018), (.10, .035), (.03, .05), (.018, .08), (.024, .12), (.014, .16), (.014, .34), (.022, .36), (.001, .37)], 18), "ho_brass")
    LP.add(tube([(0, .34, 0), (0, .40, .02), (0, .415, .07)], .010, 6), "ho_brass")
    a = np.linspace(-1.35, 1.35, 13)
    V = [np.stack([np.full(13, x_), .335 + np.cos(a) * .095, .07 + np.sin(a) * .115], 1) for x_ in np.linspace(-.20, .20, 7)]
    m = sheet(V).outward((0, .30, .07))
    LP.add(m, "ho_green_glass", shadow=False)
    LP.add(Mesh(m.v - m.n * .006, m.i[:, ::-1], -m.n, m.uv), "ho_lampglass", shadow=False)
    for s in (-1, 1):
        E = Mesh(np.vstack([[(s * .20, .335, .07)], V[0 if s < 0 else -1]]), [[0, k, k + 1] if s < 0 else [0, k + 1, k] for k in range(1, 13)])
        LP.add(E.outward((0, .36, .07)), "ho_green_glass", shadow=False)
    LP.add(tube([(-.13, .355, .07), (.13, .355, .07)], .020, 7), "ho_bulb", shadow=False)
    LP.add(tube([(.12, .33, .10), (.12, .22, .10)], .003, 4), "ho_brass")
    LP.add(_m_blob(6, 4), "ho_brass", (.12, .215, .10), scale=.010)
    # ink pot with a pen, papers, seal, bell, scrolls
    IK = top_.sub((-.30, 0, -.30))
    IK.add(_bx(.26, .022, .15, .006), "ho_wood_dark")
    IK.add(lathe([(.001, .02), (.042, .02), (.046, .035), (.040, .070), (.020, .080), (.022, .10), (.014, .10), (.001, .085)], 12), _tint(S, "ho_paint", "#23304f"), (-.06, 0, 0))
    IK.add(lathe([(.001, .02), (.034, .02), (.034, .06), (.028, .07), (.001, .072)], 12), "ho_brass", (.065, 0, 0))
    IK.add(tube([(-.06, .07, 0), (-.03, .20, -.02), (.03, .33, -.05)], [.004, .005, .003], 5), "ho_trim")
    V = [(-.052, .13, -.008), (-.012, .22, -.03), (.035, .34, -.055), (.028, .22, -.026), (-.02, .13, -.01)]
    IK.add(Mesh(V, [[0, 1, 4], [1, 3, 4], [1, 2, 3], [4, 1, 0], [4, 3, 1], [3, 2, 1]], np.tile([0, .3, .95], (5, 1))), "ho_trim")
    for k in range(9):
        a_ = r.uniform(-28, 28)
        top_.add(_paper(r), "ho_page", ((-.36, -.40, -.32)[k % 3] + r.uniform(-.03, .03) if k < 6 else .76 + r.uniform(-.04, .04), .001 + k * .0035, .22 + r.uniform(-.03, .03) if k < 6 else -.08 + r.uniform(-.05, .05)), (0, a_, 0))
    _scroll(top_, (.80, .035, .33), .46, .034, (0, 68, 0), 3)
    _scroll(top_, (.70, .030, .36), .40, .029, (0, 80, 0), 4)
    top_.add(lathe([(.001, 0), (.055, 0), (.055, .012), (.045, .02), (.05, .035), (.03, .06), (.001, .068)], 14), "ho_brass", (-.86, 0, .30))
    top_.add(_m_blob(6, 4), "ho_brass", (-.86, .073, .30), scale=.009)
    top_.add(lathe([(.022, 0), (.022, .02), (.012, .04), (.016, .08), (.022, .10), (.001, .115)], 10), "ho_timber", (-.12, .0, .36))
    ST_ = top_.sub((.78, 0, -.32), 12)
    for k, c in enumerate(("#2c4a74", "#8a2a24", "#b4854a")):
        ST_.scat(book, "ho_book", [(0, .030 + k * .062, 0)], [(0, r.uniform(-9, 9), 90)], [(.058, .26, .34)], [_lin(c)])
        ST_.scat(pages, "ho_edges", [(0, .030 + k * .062, 0)], [(0, 0, 90)], [(.058, .26, .34)])
    # chair pushed aside, rug, basket of maps, hat stand, wall map
    _desk_chair(B.sub((2.35, 0, -1.30), 205))
    RG = B.sub((.55, 0, 1.55), -3)
    RG.add(_bx(3.5, .014, 2.1), "ho_deck", (0, 0, 0))
    q = Mesh([(-1.75, .0165, 1.05), (1.75, .0165, 1.05), (1.75, .0165, -1.05), (-1.75, .0165, -1.05)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1.6, 0), (1.6, 1), (0, 1)])
    RG.add(q, "ho_rug")
    n = 60
    for s in (-1, 1):
        RG.scat(_bx(.11, .006, .012), "ho_cord", np.stack([np.full(n, s * 1.80), np.full(n, .004), np.linspace(-1.03, 1.03, n)], 1), np.stack([np.zeros(n), r.uniform(-16, 16, n), np.zeros(n)], 1))
    BA = B.sub((-.20, 0, .02))
    BA.add(lathe([(.001, .0), (.17, .0), (.20, .30), (.215, .44), (.20, .44), (.18, .28), (.155, .02), (.001, .02)], 16), "ho_cord")
    for y in (.06, .14, .22, .30, .38):
        BA.add(tube([(math.cos(a) * (.176 + .09 * y), y, math.sin(a) * (.176 + .09 * y)) for a in np.linspace(0, 2 * math.pi, 17)], .013, 5, False), "ho_cord")
    for k in range(7):
        a = k * .9
        L = r.uniform(.72, 1.05)
        o = np.array([math.cos(a) * .085, .04, math.sin(a) * .085])
        t_ = np.array([math.cos(a) * .20, .04 + L, math.sin(a) * .20])
        BA.add(tube([o, t_], .036, 9), "ho_paper")
        BA.add(tube([t_ - (t_ - o) * .52, t_ - (t_ - o) * .48], .040, 9), _tint(S, "ho_paint", ("#b0302a", "#2f5f9a", "#3f7f4a")[k % 3]))
        BA.add(tube([t_ - (t_ - o) * .003, t_ + (t_ - o) * .002], .024, 9), "ho_deck")
    M = B.sub((-X + .03, 0, 1.1), 90)
    if "ho_oldmap" not in S.mats:
        import rooms
        S.mat("ho_oldmap", "#ffffff", g("map_old", rooms._map), 1.0, .85)
    M.add(_bx(1.72, 1.28, .05, .012), "ho_wood_dark", (0, 1.55, .03))
    M.add(Mesh([(-.78, 1.63, .062), (.78, 1.63, .062), (.78, 2.75, .062), (-.78, 2.75, .062)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (1, 0), (1, 1), (0, 1)]), "ho_oldmap")
    # hanging lamps
    for k, (lx, lz) in enumerate(((-1.4, .3), (1.6, 1.4))):
        B.add(tube([(lx, H, lz), (lx, H - .95, lz)], .012, 6), "ho_brass")
        B.add(lathe([(.001, 0), (.07, -.005), (.08, -.05), (.06, -.10), (.001, -.10)], 14), "ho_brass", (lx, H - .92, lz))
        B.add(lathe([(.055, -.0), (.12, -.05), (.165, -.14), (.15, -.23), (.08, -.29), (.001, -.30)], 18).outward((0, -.15, 0)), "ho_lampglass", (lx, H - 1.0, lz), shadow=False)
    S.lamp((-1.4, H - 1.3, .3), "#ffdca0", 3.2, 8, ("indoor", "night", "dusk"))
    S.lamp((.45, 1.12, -.42), "#ffd08a", 1.7, 2.6, ("indoor", "night", "dusk"))
    S.spot("drawers", (x0 + cwid / 2 + dx - .62, 0, zf + .50), 20)
    S.spot("drawer_place", tuple(C.pt((dx, dy, -dl / 2))), 0)
    S.spot("clerk", (1.22, 0, -1.22), 0)
    S.spot("desk_front", (1.0, 0, 1.0), 180)
    S.spot("book", tuple(top_.pt((.10, .12, -.02))), 0)


def _scroll(B, p, L, rr, rot, seed=1):
    """rolled map lying along local x (before turning), with a coloured ribbon"""
    r = np.random.default_rng(seed)
    B.add(tube([(-L / 2, 0, 0), (L / 2, 0, 0)], rr, 10, False), "ho_paper", p, rot)
    for s in (-1, 1):
        a = np.linspace(0, 11, 26)
        q = np.linspace(rr * .96, rr * .22, 26)
        B.add(tube(np.stack([np.full(26, s * L * .497), np.cos(a) * q, np.sin(a) * q], 1), .0035, 4, False), "ho_paper", p, rot)
        B.add(Mesh(np.vstack([[(s * L * .47, 0, 0)], np.stack([np.full(10, s * L * .47), np.cos(np.arange(10) * .6283) * rr * .97, np.sin(np.arange(10) * .6283) * rr * .97], 1)]), [[0, 1 + k, 1 + (k + 1) % 10] if s > 0 else [0, 1 + (k + 1) % 10, 1 + k] for k in range(10)]), "ho_timber", p, rot)
    B.add(tube([(-.018, 0, 0), (.018, 0, 0)], rr * 1.07, 10, False), _tint(B.S, "ho_paint", ("#b0302a", "#2f5f9a", "#3f7f4a")[int(r.integers(3))]), p, rot)


def _paper(r, w=.21, h=.29):
    """a sheet with slightly curled corners, writing side up"""
    x, z = np.meshgrid(np.linspace(-w / 2, w / 2, 5), np.linspace(h / 2, -h / 2, 6))
    k = r.uniform(.3, 1.0, 4)
    y = .010 * (k[0] * np.clip(x / w * 2 - .3, 0, 1) ** 2 * np.clip(z / h * 2, 0, 1) + k[1] * np.clip(-x / w * 2 - .3, 0, 1) ** 2 * np.clip(-z / h * 2, 0, 1)) * 2
    m = sheet(np.stack([x, y, z], 2)).outward((0, -9, 0))
    m.uv = np.stack([m.v[:, 0] / w + .5, .5 - m.v[:, 2] / h], 1)
    return m


@functools.lru_cache(None)
def _m_ledger():
    """unit ledger standing: x thickness, y height, spine towards +z. returns cover, pages, gold bands"""
    a = np.linspace(-math.pi / 2, math.pi / 2, 7)
    prof = [(-.5, -.5)] + [(math.sin(q) * .5, .42 + math.cos(q) * .08) for q in a] + [(.5, -.5)]
    V = np.array([[(x, y, z) for x, z in prof] for y in (-.5, .5)])
    m = sheet(V)
    m = m.outward((0, 0, -.2))
    m = Mesh(m.v, m.i, uv=np.stack([m.v[:, 2] + m.v[:, 0], m.v[:, 1]], 1))
    ends = []
    for s in (-1, 1):
        P = [(x, .5 * s, z) for x, z in prof[1:-1]]
        ends.append(Mesh(P, [[0, k, k + 1] if s < 0 else [0, k + 1, k] for k in range(1, len(P) - 1)]))
        ends[-1] = ends[-1].outward((0, 0, .45))
    m = m + ends[0] + ends[1]
    pg = _bx(.80, .95, .90, 0, False).move((0, 0, -.04))
    b = None
    for y in (-.32, -.12, .22, .34):
        q = sheet(np.array([[(math.sin(k) * .53, y + d, .42 + math.cos(k) * .092) for k in a] for d in (-.013, .013)])).outward((0, y, .1))
        b = q if b is None else b + q
    return m, pg, b


def _halfbook(B, th, w, L, s, lying):
    """half of the huge open book. lying: rests on its cover, pages up. Otherwise built downwards from the hinge, so that turning it by z = -180 lays it on the other half"""
    y0 = .012 if lying else -th
    # page block: bulges towards the spine
    u = np.linspace(0, 1, 10)
    top = y0 + th * (1 - .55 * np.exp(-u * 11)) - .0
    prof = np.stack([s * (.012 + u * (w - .03)), top], 1)
    Z = L / 2 - .02
    V = np.array([[(x, y, z) for x, y in prof] for z in (Z, -Z)])
    m = sheet(V).outward((s * w / 2, -9, 0))
    m.uv = np.stack([(m.v[:, 0] * s) / w if s > 0 else 1 - (m.v[:, 0] * s) / w, .5 - m.v[:, 2] / (2 * Z)], 1)
    B.add(m, "ho_page")
    for z in (Z, -Z):
        P = np.vstack([[(prof[0, 0], y0, z)], [(x, y, z) for x, y in prof], [(prof[-1, 0], y0, z)]])
        e = Mesh(P, [[0, k, k + 1] for k in range(1, len(P) - 1)], uv=P[:, :2]).outward((s * w / 2, y0 + th / 2, 0))
        B.add(e, "ho_edges")
    x = prof[-1, 0]
    B.add(Mesh([(x, y0, Z), (x, y0, -Z), (x, y0 + th, -Z), (x, y0 + th, Z)], [[0, 1, 2], [0, 2, 3]], uv=[(0, 0), (L, 0), (L, th), (0, th)]).outward((0, y0 + th / 2, 0)), "ho_edges")
    # cover board with brass corners
    yc = y0 - .012
    B.add(_bx(w + .012, .012, L + .02, .004), "ho_leather", (s * (w / 2 + .004), yc, 0))
    for z in (-1, 1):
        B.add(_bx(.06, .016, .06, .003), "ho_brass", (s * (w - .022), yc - .002, z * (L / 2 - .022)))
    B.add(_bx(w * .55, .004, L * .6), "ho_brass", (s * w * .52, yc - .003, 0))
    B.add(_bx(w * .53, .005, L * .58), "ho_leather", (s * w * .52, yc - .0042, 0))
    if lying:                                                       # silk marker
        B.add(tube([(s * .03, y0 + th * .82, -Z * .5), (s * .06, y0 + th + .004, 0), (s * .10, y0 + th + .003, Z), (s * .11, y0 + th * .55, Z + .02), (s * .12, y0 + .02, Z + .05)], .006, 5), _tint(B.S, "ho_paint", "#c22f2a"))


def _desk_chair(B):
    m = "ho_wood_dark"
    for s in (-1, 1):
        B.add(lathe([(.022, 0), (.030, .06), (.018, .10), (.028, .26), (.020, .42), (.026, .45)], 9), m, (s * .20, 0, .19))
        B.add(tube([(s * .19, 0, -.22), (s * .19, .45, -.20), (s * .20, .95, -.28)], [.020, .022, .018], 7), m)
        B.add(tube([(s * .20, .70, -.22), (s * .27, .68, .0), (s * .25, .66, .17), (s * .23, .47, .17)], .017, 6), m)
        B.add(tube([(s * .20, .18, .19), (s * .19, .18, -.21)], .012, 5), m)
    B.add(_bx(.50, .05, .47, .016), m, (0, .44, 0))
    B.add(_bx(.42, .045, .40, .02), "ho_leather", (0, .485, .01))
    B.add(_bx(.46, .16, .03, .012), m, (0, .82, -.265), (-7, 0, 0))
    for k in range(5):
        B.add(_bv(.03, .38, .014), m, ((k - 2) * .075, .47, -.215), (-7, 0, 0))


# ================================================================ any house by its style, and a ready street
STYLES = dict(                                                    # style -> (width, depth of the ground plan, height of the ridge) in metres; porch and steps reach 2 to 4 m further out in front
    yellow=(9.6, 7.0, 7.1), cape=(10.4, 6.6, 6.6), white=(10.6, 6.6, 5.2), blue=(6.9, 8.6, 10.1),
    old0=(4.8, 7.6, 5.4), old1=(7.6, 5.4, 5.4), old2=(7.2, 6.6, 6.1), old3=(8.4, 5.6, 5.3))
STEP = dict(yellow=(.55, 7.2), cape=(0, 5.9), white=(1.5, 6.9), blue=(-1.75, 8.2), old0=(0, 6.95), old1=(0, 6.0), old2=(0, 6.6), old3=(0, 6.0))    # the standing point <name>_step: x, z from the middle of the house


def house(S, at=(0, 0, 0), yaw=0, style="yellow", name=None, **o):
    """any house by its style (a key of STYLES). name = the start of its part, point and material names (default = the style).
    Other settings as for the single houses: wall, roof, door, shut (colours), lamp, garden, seats, chimney. Returns (width, depth, ridge height)"""
    if style not in STYLES:
        raise SystemExit(f"no house style called {style}; there are: {', '.join(STYLES)}")
    if style.startswith("old"):
        house_old(S, at, yaw, int(style[3:]), name, **o)
    else:
        dict(yellow=house_yellow, cape=house_cape, white=house_white, blue=house_blue)[style](S, at, yaw, name or style, **o)
    return STYLES[style]


def sidestreet_height(x, z):
    """ground of the place sidestreet: the road at .02, both pavements at .16, gardens at 0"""
    a = np.abs(z)
    return np.where(a < 3.5, .02, np.where(a < 5.78, .16, 0.0))


def sidestreet(S):
    """a short quiet street of houses, seen along it or from across it: four different houses with porches and front gardens behind a white picket fence,
    garden paths and gates, letter boxes, a parked car, a bicycle, street lamps, a road sign, and two older houses behind a rose gate on the near side.
    The street runs along x; the four houses stand on the far side (-z) and face the viewer (+z). Looks: day, morning, sunset, evening, dusk, night
    (windows glow in sunset, evening and night; porch and street lamps shine in evening, dusk and night).

    settings ("setup": {"sidestreet": {...}} in the plan):
      houses     four styles from left to right, default ["blue", "yellow", "cape", "white"] (any key of STYLES)
      walls      four wall colours, default null = each style's own; roofs and doors in the same way
      car        kind of the parked car, default "coupe50" (see wheels.SPEC), "" = no car;  car_color, car_second = its colours
      sign       word on the road sign, default "STOP"; "" = no sign
      fence      colour of the picket fences, default white
      lamps      false = no street lamps
      gardens    false = plain lawns: no shrubs, flowers, pots, bird bath or bench
      season     "autumn" or "winter" also turn the shrubs, climbers and (winter) roofs; the built-in seasons do the trees and the grass

    moving parts: car (+ car_w0..w3 wheels, car_fl, car_fr steering; radius and seat: wheels.SPEC[kind]), bike (+ bike_w0, bike_w1, bike_steer, bike_crank),
      gate_0..gate_3 (picket gates, hinge on the left: +90 on rot y opens into the garden), gate (rose gate on the near side: rot y 180 = shut, 85 = open into its garden),
      <style>_door (front doors: +85 on rot y opens inwards), <style>_garden, yellow_rocker, blue_swing, h_near0_door, h_near1_door, h_near0_rocker
    standing points: road (middle of the street), pavement (far side), across (near side), lamp, by_car, gate_0..gate_3 (on the pavement before each gate),
      <style>_step (foot of the porch steps), <style>_porch (on the porch), h_near0_step, h_near1_step
    recolourable: ho_<style>_wall, _roof, _door, _shut, ho_trim (all white woodwork), ho_shrub, ho_ivy, ho_fern, ho_cement (pavements), grass, road_town, the car's wh_paint_<hex>
    ground: houses.sidestreet_height(x, z); a person is 1.75 m, the fences 1.0 m, the street lamps 3.6 m, the road 7 m wide, each pavement 1.9 m
    cameras that work (x, y, z, look-at x, y, z, lens): along the street -34,1.7,1.2, 10,2.4,-6, 34; from across 0,1.6,8.6, 0,3.0,-12, 46;
      one house -8.5,1.6,2.5, -8.5,2.6,-12, 40; at a gate -5.6,1.5,-3.2, -8.4,1.4,-8.5, 34; from above 0,16,26, 0,1,-8, 34"""
    import land as L
    import outdoors as O
    import props as P
    import wheels as WH
    o = getattr(S, "opt", None) or {}
    O._base(S, [k for k in ("day", "morning", "sunset", "evening", "dusk", "night") if k in looks.LOOKS], [-44, 44, .3, 40, -9.5, 30])
    mats(S)
    S.land = "houses.sidestreet_height"
    r = np.random.default_rng(31)
    B = _B(S, rng=r)
    S.mat("fields", "#ffffff", T.get(S.texdir, "fields", T.fields), 120.0, .95)
    S.mat("far_blue", "#7ba3b4", rough=1)
    S.mat("far_green", "#5f9f76", rough=1)
    S.add(ground(420, 420, 1), "grass")
    # ---- road with kerbs (it bends away at both ends, so no end is seen), two pavements of single slabs
    bend = lambda x: 26.0 * max(0.0, (abs(x) - 44) / 60) ** 2
    L.ribbon(S, [(x, bend(x)) for x in np.linspace(-104, 104, 105)], 7.0, L.road_mat(S, "town"), y=.02, kerb="ho_cement")
    xs = np.arange(-45.75, 46, 1.5)
    n = len(xs)
    for z0 in (3.86, -5.76):
        for k in range(2):
            B.scat(_bx(1.47, .16, .925, .012), "ho_cement", np.stack([xs + (.75 if k else 0), np.zeros(n), np.full(n, z0 + .475 + k * .95)], 1), color=_tones(r, n, .90, 1.05, .012), shadow=False)
    for x, z in ((-13.0, 1.2), (9.5, -1.4)):                       # manhole covers
        B.add(lathe([(.41, 0), (.41, .012), (.001, .014)], 20), "ho_iron", (x, .022, z), shadow=False)
    # ---- the four houses on the far side, each on its own plot
    styles = list(o.get("houses") or ("blue", "yellow", "cape", "white"))
    if len(styles) != 4 or any(q not in STYLES for q in styles):
        raise SystemExit(f"sidestreet: \"houses\" needs four of: {', '.join(STYLES)}")

    def pick(key, k):
        v = o.get(key) or ()
        return v[k] if k < len(v) else None
    garden = o.get("gardens", True) is not False
    fence = _tint(S, "ho_trim", o["fence"]) if o.get("fence") else "ho_trim"
    PLOT = (-31.0, -15.5, -1.0, 14.0, 30.0)                        # the plots' edges along the street
    HX = (-23.0, -8.5, 6.5, 22.0)
    FZ = -6.2                                                      # the fence line
    gates = []
    for k, st in enumerate(styles):
        name = st if styles.count(st) == 1 else f"{st}_{k}"
        house(S, (HX[k], 0, -8.0 - STEP[st][1]), 0, st, name, wall=pick("walls", k), roof=pick("roofs", k), door=pick("doors", k), garden=garden)     # every porch path ends on the same line
        gx, _, gz = S.spots[name + "_step"]["at"]
        gates.append(gx)
        picket_fence(S, (PLOT[k], 0, FZ), (PLOT[k + 1], 0, FZ), 1.0, gate=(gx - PLOT[k]) / (PLOT[k + 1] - PLOT[k]), node=f"gate_{k}", mat=fence)
        stepping_path(S, [(gx, 0, FZ - .15), (gx + .12, 0, (FZ + gz) / 2), (gx, 0, gz + .1)], .95, seed=3 + k)
        B.add(_bx(1.25, .05, .50, .01), "ho_cement", (gx, 0, FZ + .22))            # slab under the gate
        mailbox(S, (gx + 1.05, 0, FZ + .30), 0, ("#5f86b8", "#c8452f", "#2f7a5a", "#e0a83e")[k])
        S.spot(f"gate_{k}", (gx, .16, FZ + 1.0), 180)
    for x in PLOT:
        picket_fence(S, (x, 0, FZ - .35), (x, 0, FZ - 5.6), .9, mat=fence)
    if garden:
        bird_bath(S, (HX[1] + 3.2, 0, -8.6), 20)
        bench(S, (HX[2] - 3.4, 0, -8.9), 12)
        watering_can(S, (HX[2] - 2.2, 0, -8.5), 200)
        bins(S, (HX[3] - 6.6, 0, -13.2), 90, 2, "new")
        clear = lambda x: min(abs(x - g) for g in gates) > .9
        L.flowers(S, [(x, 0, z) for x, z in zip(r.uniform(PLOT[0] + .5, PLOT[-1] - .5, 150), FZ - r.uniform(.25, .7, 150)) if clear(x)], .30, seed=5)
        L.flowers(S, [(x, 0, z) for x, z in zip(r.uniform(PLOT[0] + .5, PLOT[-1] - .5, 90), FZ - r.uniform(1.0, 2.2, 90)) if clear(x)], .26, seed=6, kinds=("petal_white", "petal_yellow"))
    # ---- grass strips with tufts along both fences and in the gardens, trees behind and beside the houses
    P.tufts(S, [(x, 0, s * (5.98 + r.uniform(-.12, .12))) for s in (-1, 1) for x in r.uniform(-44, 44, 170)], .16, seed=8)
    q = [(x, 0, z) for x, z in zip(r.uniform(-40, 40, 260), r.uniform(-12.5, -6.6, 260)) if clear(x)] if garden else []
    P.tufts(S, q + [(x, 0, z) for x, z in zip(r.uniform(-40, 40, 220), r.uniform(6.6, 12, 220)) if abs(x) > 1], .12, seed=9, blades=7)
    for x, z, h, sd in ((-15.4, -20.5, 9.5, 2), (14.2, -21.5, 10, 5), (-35.5, -10, 8.5, 3), (35, -11.5, 9, 4), (-1.2, -22.5, 9, 6)):
        L.oak(S, (x, 0, z), h, sd, 300)
    # ---- the near side: fence, a rose gate, two older houses, trees
    picket_fence(S, (31, 0, 6.2), (.85, 0, 6.2), 1.0, mat=fence)
    picket_fence(S, (-.85, 0, 6.2), (-31, 0, 6.2), 1.0, mat=fence)
    garden_gate(S, (0, 0, 6.2), 180, "gate", wings=0)
    stepping_path(S, [(0, 0, 6.5), (.2, 0, 9.0), (-.3, 0, 12.0)], .95, seed=12)
    house(S, (-13.0, 0, 18.6), 180, "old2", "h_near0", garden=garden)
    house(S, (12.5, 0, 18.2), 180, "old3", "h_near1", garden=garden)
    for x, z, h, sd in ((-27, 12.5, 9, 7), (26.5, 11.5, 8, 8), (1.5, 17.5, 7, 9)):
        L.oak(S, (x, 0, z), h, sd, 300)
    if garden:
        for k, x in enumerate((-21.5, -6.0, 6.5, 19.0)):
            _shrub(B, (x, 0, 7.2), .46 + .08 * (k % 2), 40 + k, blooms=SPRING if k % 2 else ())
    # ---- street furniture and vehicles
    if o.get("lamps", True) is not False:
        for x, z in ((PLOT[1], -5.2), (PLOT[3], -5.2), (3.6, 5.2), (-27.5, 5.2)):
            street_lamp_old(S, (x, .16, z), 0)
    pole_line(S, [(-44, -25.5), (-20, -25.5), (4, -25.5), (28, -25.5), (52, -25.5)], h=8.2)
    if o.get("sign", "STOP"):
        stop_sign(S, (31.5, .16, -4.6), -90, text=o.get("sign", "STOP"))
    kind = o.get("car", "coupe50")
    if kind:
        WH.car(S, (4.6, .02, -2.5), 0, kind, o.get("car_color"), o.get("car_second"), node="car")
        S.spot("by_car", (4.4, .16, -4.3), 0)
    WH.bicycle(S, (-6.2, .16, 5.5), 4, "bike")
    for q in getattr(S, "lamps", []):                             # porch and street lamps also burn in the evening look
        if "night" in q["looks"] and "evening" not in q["looks"]:
            q["looks"].append("evening")
    # ---- what lies behind: belts of trees, three layers of hills
    O.far_trees(S, -80, 80, -38, 16, 10, 5)
    O.far_trees(S, -80, 80, 36, 14, 10, 6)
    O.far_trees(S, 62, 92, -9, 5, 10, 8)
    O.far_trees(S, -92, -62, -9, 5, 10, 7)
    O.hills(S, "near", "fields", 12, 70, 150, 12, (-180, 180), trees=70)
    O.hills(S, "mid", "far_green", 17, 150, 240, 30, (-180, 180), sharp=.7)
    O.hills(S, "far", "far_blue", 23, 250, 350, 60, (-180, 180), sharp=.5)
    sn = o.get("season")
    if sn in ("autumn", "winter"):
        for k, c in (dict(ho_shrub="#c9862e", ho_ivy="#b5482a", ho_fern="#b9a23c") if sn == "autumn" else dict(ho_shrub="#b9c9c4", ho_ivy="#93a8a4", ho_fern="#c9d3cf", ho_shrub_in="#4c5f5c")).items():
            S.mats[k]["color"] = c
        if sn == "winter":
            for k in S.mats:
                if k.startswith("ho_") and k.endswith("_roof"):
                    S.mats[k]["color"] = "#eef2f8"
    S.spot("road", (0, .02, 0), 0)
    S.spot("pavement", (0, .16, -4.8), 0)
    S.spot("across", (0, .16, 4.8), 180)
    S.spot("lamp", (PLOT[1] + .8, .16, -4.9), 0)
