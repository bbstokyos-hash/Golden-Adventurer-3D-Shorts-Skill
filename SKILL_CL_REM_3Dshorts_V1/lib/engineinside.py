"""The inside of an old aircraft engine's carburettor, enlarged so that one stands in it like in a room: a cutaway model that works.

x to the right, y up, z towards the viewer. The front is cut away (tank at z = 1.5, throat and tap at z = 0); every cut face is red enamel.
Fuel comes in from the left (glass pipe, union, tap), fills the little tank with the brass float, leaves through the hole in the floor and a glass tube
and is drawn out of the nozzle in the big throat on the right. The fuel is a flip-book: one node per picture, made by a particle fluid and kept in enginefuel.npz (lib folder)."""
import math
import os

import numpy as np

import forge as FG
import looks
import tex as T
import wheels as W
from kit import Mesh, box, cyl, earclip, lathe, many, sheet, sphere, tube

FLUID = "9a5caeea"                                                    # name of the baked fuel; change it with every new bake, so that kept places are built again
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- sizes that the machine and the fuel share
X0, X1, Z0, Z1 = -2.3, 2.3, -1.5, 1.5                             # inside of the tank
RIM, DOME, CORNER, WALL = 3.8, .58, .38, .27                      # height of the side walls, how much the lid is arched above them, floor corners, metal thickness
LEVEL = 2.08                                                      # the right level of the fuel
PIPE_Y = 3.0
HINGE = (-1.35, 2.44)                                             # the pin on which float and crank turn (along z)
ARM, FR, FH = 1.95, .75, .46                                      # hinge to the middle of the float, radius of the float, half its height
SHUT, OPEN, CEILING = -8.0, -52.0, 33.0                           # float angles: tap shut, float on the floor and tap wide open, float under the lid
CRANK = .58
SEAT = -1.90                                                      # x of the tap's mouth
MOUTH_R = .22
OUT = (1.5, 0.0, .27)                                             # hole in the floor: x, z, radius
PORT = (.70, 3.0, 1.0)                                            # the hatch window in the back wall: x, y, half its clear width (a square with round corners, see sq())
TX = 4.4                                                          # axis of the throat
NOZ = 2.22                                                        # height of the nozzle's tip
THROAT = [(0, -1.50), (.55, -1.50), (.80, -1.42), (.93, -1.22), (.95, -1.0), (.95, .55), (.90, .95), (.74, 1.50), (.60, 1.95), (.56, 2.20), (.59, 2.55), (.72, 3.10), (.84, 3.65), (.88, 4.0), (.88, 5.40)]
HORN = (-.12, .50)                                                # the air's way in: height of its middle, radius (runs to the right from the throat)
HORN_X = 6.75
TUBE_R = .165
TUBE = [(1.5, -.05), (1.5, -.72), (1.58, -.96), (1.85, -1.08), (2.6, -1.08), (3.4, -1.08), (4.02, -1.08), (4.30, -.98), (4.4, -.70), (4.4, .4), (4.4, 1.4), (4.4, 2.18)]


def roof(x):
    """height of the inside of the lid"""
    return RIM + DOME * (1 - np.clip(np.abs(np.asarray(x, float)) / 2.3, 0, 1) ** 2.6)


def crank_of(a):
    """the crank follows the float only downwards; above SHUT a little spring holds it still"""
    return min(a, SHUT)


def needle_x(a):
    """how far the needle is drawn out of its seat (0 = shut, .43 = wide open) when the float stands at a degrees"""
    return CRANK * (math.sin(math.radians(SHUT + 30)) - math.sin(math.radians(crank_of(a) + 30)))


def pose(a):
    """{node: pos and rot} of float, crank and needle for one float angle; put it into a shot's nodes with "at", "dur" and "ease": see tap_keys"""
    return {"float": dict(rot=[0, 0, a]), "crank": dict(rot=[0, 0, crank_of(a)]), "needle": dict(pos=[round(HINGE[0] - CRANK * math.sin(math.radians(SHUT + 30)) + needle_x(a), 4), PIPE_Y, 0])}


def tap_keys(path, step=1 / 15):
    """keys for float, crank and needle that always fit each other. path = [(seconds in the shot, float angle), ...]; smooth between the points"""
    t = np.array([p[0] for p in path], float)
    a = np.array([p[1] for p in path], float)
    out = {k: [dict(at=-5, **v)] for k, v in pose(float(a[0])).items()}
    n = max(1, int(math.ceil((t[-1] - t[0]) / step)))
    for q in np.linspace(t[0], t[-1], n + 1)[1:]:
        k = int(np.clip(np.searchsorted(t, q) - 1, 0, len(t) - 2))
        u = np.clip((q - t[k]) / max(t[k + 1] - t[k], 1e-6), 0, 1)
        ang = a[k] + (a[k + 1] - a[k]) * u * u * (3 - 2 * u)
        for name, v in pose(float(ang)).items():
            out[name].append(dict(at=round(float(q - (t[-1] - t[0]) / n), 3), dur=round(float((t[-1] - t[0]) / n), 4), ease="linear", **v))
    return out


def flip(state, n, t0, t1, fps, loop=True, start=0, hold=False, home=None):
    """keys that show the pictures state_00 ... one after the other from second t0 to t1 of a shot. loop = again and again; hold = the last one stays.
    home: the picture that stands there by itself when nobody asks (hidden first)"""
    OFF, ON = .001, 1
    out, k, t = {}, start, t0
    if home:
        out[home] = [dict(at=-5, scale=OFF)]
    while t < t1 - 1e-6 and (loop or k < n):
        name = f"{state}_{k % n:02d}"
        e = min(t1, t + 1 / fps)
        if not loop and hold and k == n - 1:
            e = t1
        L = out.setdefault(name, [dict(at=-5, scale=OFF)])
        L.append(dict(at=round(t, 4), scale=ON))
        L.append(dict(at=round(e, 4), scale=OFF))
        k, t = k + 1, e
    return out


# what is seen in each state: (book, pictures, pictures a second, first second, last second counted from the state's start, runs once?, loop start, first picture)
# every book runs at 30 or 15 a second, so that the film (30) never shows an uneven step. A book that goes on in the next state goes on with its next picture there
LIFT_PATH = [(0, SHUT), (3 / 30, -4), (7 / 30, 5), (12 / 30, 3), (18 / 30, -12), (24 / 30, -22), (29 / 30, -28), (33 / 30, -30)]      # float angle during `lift` played at 30 a second
LAST_N = 52
_ONE = (("pipe_full",), ("tap_full",))
STATES = {
    "calm": [("fuel_calm", 16, 15), *_ONE, ("out_full",), ("spray_good", 6, 15)],
    "lift": [("fuel_lift", 34, 30, 0, 99, "once"), *_ONE, ("out_full", 1, 1, 0, .5), ("out_break", 10, 30, .5, 25 / 30, "once"), ("out_gaps", 10, 30, 25 / 30, 99), ("spray_good", 6, 15, 0, .6), ("spray_fade", 11, 30, .6, .6 + 11 / 30, "once"), ("spray_weak", 15, 30, .6, 99)],
    "top": [("fuel_top", 30, 15), *_ONE, ("out_gaps", 10, 30, 0, .7, "", None, 9), ("out_end", 27, 30, .7, 1.6, "once"), ("out_empty", 1, 1, 1.6, 99), ("bead_a", 1, 1, 1.6, 99), ("bead_b", 1, 1, 1.6, 99),
            ("spray_weak", 15, 30, 0, 29 / 30, "", None, 1), ("spray_end", 32, 30, 29 / 30, 61 / 30, "once"), ("last_drop", LAST_N, 30, 34 / 30, 99, "once")],
    "jet": [("fuel_jet", 75, 30, 0, 99, "once", 51), ("fuel_top", 30, 15), *_ONE, ("out_empty",), ("bead_a",), ("bead_b",)],      # the old fuel still hangs under the lid
    "flood": [("fuel_flood", 87, 30, 0, 99, "once", 57), ("fuel_top", 30, 15, 0, .8), *_ONE, ("out_fill", 18, 30, 0, .6, "once"), ("out_full", 1, 1, .6, 99),      # from .8 s on the flood's own pictures hold the hanging layer too
              ("throat_fill", 36, 30, .6, 1.8, "once"), ("spray_flood", 36, 30, 1.8, 99)],
    "open": [("fuel_calm", 16, 15), ("pipe_thin",), ("out_full",)],      # engine off, fuel shut off: the union can be opened for the thimble
    "good": [("fuel_good", 10, 15), ("fuel_drip", 8, 30), *_ONE, ("out_full",), ("spray_good", 6, 15)],
}
ANGLE = {"calm": SHUT, "top": -30.0, "jet": OPEN, "flood": OPEN, "open": SHUT, "good": -11.0}
CREEP = {"bead_a": .10, "bead_b": .17}                             # metres a second that the last beads in the empty glass creep up


def story(steps, fall=.40):
    """all node keys of a shot for the fuel, the tap and the net of light. steps = [(state, from second, to second), ...], one after the other; states: see STATES.
    The float falls to the floor in the last `fall` seconds of `top` when `jet` or `flood` comes next. Put the answer among the nodes of the shot"""
    see = {k: [] for k in ("fuel_calm_00", "pipe_full", "tap_full", "out_full", "spray_good_00", "light_net")}
    path, creep = [], {}
    for j, (state, t0, t1) in enumerate(steps):
        for q in STATES[state]:
            name, n, fps, a, b, once, back, k0 = (tuple(q) + (None, 1, 1, 0, 99, "", None, 0)[len(q):])
            if name in CREEP:                                     # they start where they cling and go on creeping; in `jet` they have already crept
                creep[name] = [t0 + a, 3.0] if state == "top" else [t0 - 3.0, 3.0]
            if name == "fuel_calm" and j + 1 < len(steps) and steps[j + 1][0] == "lift":
                k0 = -int(round((t1 - t0) * fps)) % n             # the waves end where the lift begins
            if name == "fuel_top" and state == "jet" and j + 1 < len(steps) and steps[j + 1][0] == "flood":
                k0 = -int(round((t1 - t0) * fps)) % n             # and the old layer goes on without a jump into the flood
            a, b = t0 + a, min(t1, t0 + b)
            if n == 1:
                if b > a:
                    see.setdefault(name, []).append((a, b))
                continue
            k, t = k0, a
            while t < b - 1e-6:
                e = min(b, t + 1 / fps)
                see.setdefault(f"{name}_{k:02d}", []).append((t, e))
                k, t = k + 1, e
                if k == n:
                    if once and back is None:                     # the last picture stays
                        see[f"{name}_{n - 1:02d}"].append((t, b))
                        break
                    k = back or 0
        if state in ("calm", "good", "open"):
            see["light_net"].append((t0, t1))
        if state == "lift":
            path += [(t0 + t, a) for t, a in LIFT_PATH if t0 + t <= t1]
        else:
            nxt = steps[j + 1][0] if j + 1 < len(steps) else ""
            path += [(t0, ANGLE[state])] + ([(t1 - fall, ANGLE[state]), (t1 - .02, OPEN)] if state == "top" and nxt in ("jet", "flood") else [(t1 - .02, ANGLE[state])])
    out = {}
    for name, L in see.items():
        L = sorted(L)
        M = []
        for a, b in L:                                            # neighbours become one
            if M and a - M[-1][1] < 1e-4:
                M[-1][1] = b
            else:
                M.append([a, b])
        keys = [dict(at=-5, scale=.001)]
        for a, b in M:                                            # a little early, so that no film picture falls on the change itself
            keys.append(dict(at=round(a - .004, 4) if a > steps[0][1] + 1e-6 else -4, scale=1))
            if b < steps[-1][2] - 1e-6:
                keys.append(dict(at=round(b - .004, 4), scale=.001))
        if name in creep:
            a, d = creep[name]
            keys.insert(1, dict(at=min(-4.5, round(a - .01, 3)), pos=[0, 0, 0]))
            keys.append(dict(at=round(a, 3), pos=[0, round(CREEP[name] * d, 3), 0], dur=d, ease="linear"))
        out[name] = sorted(keys, key=lambda q: q["at"])
    out.update(tap_keys(path, 1 / 30))
    return out


# ---------------------------------------------------------------- painted surfaces
def tex_cast(base="#b7b2a8", n=1024, seed=3, pits=60, warm=.05):
    """sand-cast metal: fine grain, soft clouds, small pits, a few filed places"""
    g = T.noise(n, 230, seed, 2)
    f = T.noise(n, 5, seed + 1, 4)
    h = T.noise(n, 60, seed + 5, 3)
    im = T.rgb(base) * (.88 + .13 * f + .09 * (g - .5) + .07 * (h - .5) + .06 * T.strokes(n, 420, 150, 14, .5, .5, seed + 2))[..., None]
    im = im * np.stack([1 + warm * (f - .5), np.ones_like(f), 1 - warm * (f - .5)], 2)
    im = T.done(im)
    r = np.random.default_rng(seed)
    import cv2
    for _ in range(pits):
        c = tuple(int(v) for v in r.integers(0, n, 2))
        s = float(r.uniform(1.2, 3.6))
        cv2.circle(im, (c[0] + 1, c[1] + 1), int(s), T.hx(base, 1.14), -1, cv2.LINE_AA)
        cv2.circle(im, c, int(s), T.hx(base, .74), -1, cv2.LINE_AA)
    return im


def tex_mill(base="#c4c8cc", n=1024, seed=5, k=.16, across=False):
    """machined metal: fine parallel tool marks, some of them deeper"""
    r = np.random.default_rng(seed)
    import cv2
    a = r.random(n).astype(np.float32)
    a = .55 * a + .45 * cv2.GaussianBlur(np.tile(a, 3)[None], (0, 0), 5)[0][n:2 * n] * 1.0
    a = (a - a.mean()) / (a.std() + 1e-6)
    deep = (r.random(n) < .035).astype(np.float32)
    x = 1 + k * (.42 * a - 1.1 * deep)
    x = np.repeat(x[:, None], n, 1) * (.90 + .16 * T.noise(n, 4, seed + 1, 3))
    if across:
        x = x.T
    sc = np.clip(T.strokes(n, 46, 160, 1, .5, 1.2, seed + 2), 0, 1)
    return T.done(T.rgb(base) * x[..., None] + 38 * sc[..., None])


def tex_brass(base="#d39a3e", n=1024, seed=9, old=.25):
    """polished brass: very fine brushing, warm clouds, a few brown finger marks and scratches"""
    x = tex_mill(base, n, seed, .055).astype(np.float32)
    f = T.noise(n, 4, seed + 3, 4)
    x = x * (np.array([1, .97, .86]) + np.array([.04, .06, .12]) * f[..., None])
    d = np.clip((T.noise(n, 7, seed + 4, 5) - (1 - .42 * old)) * 5, 0, 1)[..., None]
    return T.done(x * (1 - .34 * d) + T.rgb("#7a4a1e") * .22 * d)


def tex_enamel(base="#c23a2b", n=512, seed=12):
    """thick red enamel on the cut faces: almost even, faint brush lines, tiny chips"""
    x = T.rgb(base) * (.93 + .09 * T.noise(n, 5, seed, 4) + .035 * T.strokes(n, 500, 150, 5, 0, .12, seed + 1))[..., None]
    k = np.clip((T.noise(n, 26, seed + 2, 4) - .955) * 16, 0, 1)[..., None]
    return T.done(x * (1 - .5 * k) + T.rgb("#d9cfc0") * .5 * k)


def tex_hatch(iron="#7d776b", worn=.02, n=1024, seed=57, big=22):
    """dark bottle green paint on cast iron: faint casting grain, soot in the hollows, chips down to the iron. worn: how much of it is bare; big: how many patches across"""
    g = T.rgb("#24563f") * (.90 + .16 * T.noise(n, 7, seed, 4) + .05 * T.noise(n, 90, seed + 3, 2))[..., None]
    k = T.noise(n, big, seed + 1, 4)
    e = np.clip((k - np.quantile(k, 1 - worn)) * (14 if worn < .1 else 5), 0, 1)[..., None]
    i = T.rgb(iron) * (.86 + .26 * T.noise(n, 40, seed + 2, 3))[..., None]
    return T.done(g * (1 - e) + i * e)


def tex_fuel(base="#ffb23c", n=256):
    """colours of the fuel by picture place: from left to right clear to foam, from top to bottom surface to deep. RGBA"""
    v, u = np.mgrid[0:n, 0:n] / (n - 1.0)
    st = np.array([0, .035, .085, .20, .45, .75, 1.0])
    c = np.array([(255, 240, 176), (255, 226, 112), (250, 198, 50), (244, 190, 24), (236, 172, 10), (218, 150, 5), (196, 126, 3)], float)
    a = np.array([.97, .93, .79, .70, .70, .73, .77])
    rgb = np.stack([np.interp(v, st, c[:, k]) for k in range(3)], 2)
    al = np.interp(v, st, a)
    w = np.clip(u, 0, 1) ** 1.1
    foam = np.array([255, 243, 206], float) * (1 - .10 * v[..., None])
    rgb = rgb + (foam - rgb) * w[..., None]
    al = al + (.98 - al) * np.clip(w * 1.6, 0, 1)
    return np.dstack([rgb, al * 255]).clip(0, 255).astype(np.uint8)


def tex_drop(n=256):
    """a painted drop as seen from the front (picture place = direction of the skin): deep amber, light that gathers below, a small highlight"""
    v, u = np.mgrid[0:n, 0:n] / (n - 1.0) * 2 - 1                 # v runs down
    u, v = u / .96, v / .96
    r = np.sqrt(u * u + v * v)
    k = np.clip(.5 + .62 * (v * .85 + u * .35) * np.clip(1.25 - r * .45, 0, 1), 0, 1)[..., None]
    c = np.array([214, 116, 10.]) * (1 - k) + np.array([255, 206, 74.]) * k
    e = np.clip((r - .78) / .22, 0, 1)[..., None]                 # darker edge
    c = c * (1 - .36 * e ** 1.5)
    h = np.exp(-(((u + .34) / .20) ** 2 + ((v + .42) / .15) ** 2) ** 2)[..., None]
    c = c + (np.array([255, 251, 232.]) - c) * h
    h = .55 * np.exp(-(((u - .36) / .20) ** 2 + ((v - .50) / .10) ** 2))[..., None]
    return (c + (np.array([255, 240, 170.]) - c) * h).clip(0, 255).astype(np.uint8)


def tex_bubble(n=256):
    """a round bubble of air in the fuel as seen from the front: almost clear, a bright thin rim, a highlight. RGBA"""
    v, u = np.mgrid[0:n, 0:n] / (n - 1.0) * 2 - 1
    u, v = u / .96, v / .96
    r = np.sqrt(u * u + v * v)
    rim = np.exp(-((r - .86) / .11) ** 2)
    h = np.exp(-(((u + .34) / .19) ** 2 + ((v + .40) / .15) ** 2) ** 2)
    w = .45 * np.exp(-(((u - .32) / .30) ** 2 + ((v - .46) / .14) ** 2))
    a = np.clip(.10 + .78 * rim + h + w, 0, 1)
    c = np.array([255, 214, 112.]) + (np.array([255, 250, 226.]) - np.array([255, 214, 112.])) * np.clip(h + .5 * rim, 0, 1)[..., None]
    return np.dstack([c, a * 255]).clip(0, 255).astype(np.uint8)


def ball(seg=24):
    """a smooth ball whose picture place is the direction of its skin, for tex_drop and tex_bubble"""
    return by_side(sphere(1, seg, max(6, seg // 2 + 1)))


def cap(seg=14, rings=4):
    """the front of a smooth ball, as far round as any camera before the machine can see; half the triangles of a whole one"""
    p = np.radians({2: [52, 95], 3: [45, 90, 112]}.get(rings) or [*np.linspace(0, 90, rings)[1:], 112])      # one ring lies on the outline
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    V = np.vstack([[[0, 0, 1.0]], np.stack([np.sin(p)[:, None] * np.cos(a), np.sin(p)[:, None] * np.sin(a), np.cos(p)[:, None] * np.ones(seg)], 2).reshape(-1, 3)])
    i, j = np.arange(seg), (np.arange(seg) + 1) % seg
    T = [np.c_[0 * i, 1 + i, 1 + j]]
    for r in range(rings - 1):
        u, w = 1 + r * seg, 1 + (r + 1) * seg
        T += [np.c_[u + i, w + i, w + j], np.c_[u + i, w + j, u + j]]
    m = Mesh(V, np.vstack(T), V.copy())
    return by_side(m)


def put(m, at, scale):
    """moved and stretched, but every point keeps its place in the picture (move() alone would shrink that too)"""
    o = m.move(at, scale=scale)
    o.uv = m.uv.copy()
    return o


def by_side(m):
    """picture place = where the skin looks, seen from the front"""
    n = m.n / (np.linalg.norm(m.n, axis=1, keepdims=True) + 1e-9)
    m.uv = .5 + .48 * n[:, :2]
    return m


def tex_net(n=1024):
    """dancing net of light, warm"""
    x = T.caustic(n, 44)
    x[..., :3] = (255, 206, 120)
    return x


def tex_mist(n=128):
    """white that fades out from bottom to top"""
    v = np.linspace(0, 1, n)[:, None] * np.ones((1, n))
    return np.dstack([np.full((n, n), 255.0)] * 3 + [255 * np.sin(np.clip(v, 0, 1) * math.pi) ** .8 * v]).clip(0, 255).astype(np.uint8)


def fuv(foam, depth):
    """place in the fuel picture for foam 0..1 and metres under the surface"""
    d = np.maximum(np.asarray(depth, float), 0)
    return np.stack([.03 + .94 * np.clip(np.broadcast_to(foam, d.shape), 0, 1), 1 - (.02 + .95 * d / (d + .9))], -1)


def mats(S):
    """every material of this module; safe to call more than once"""
    if "cb_brass" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, "cb_" + name, fn, *a, **k)
    S.mat("cb_cast", "#ffffff", g("cast", tex_cast, "#bcbcb8", 1024, 3), 1.7, .36, .60, bump=.28)
    S.mat("cb_inner", "#ffffff", g("inner", tex_cast, "#93a4b2", 1024, 7, 40, -.05), 1.9, .38, .55, bump=.26)
    S.mat("cb_floor", "#ffffff", g("floor", tex_mill, "#a9b2b8", 1024, 5, .13), 1.5, .36, .45, bump=.30)
    S.mat("cb_bore", "#ffffff", g("floor", tex_mill, "#a9b2b8", 1024, 5, .13), 1.5, .60, .30, bump=.30)      # inside of the throat: duller, so that no lamp stands on it as a white spot
    S.mat("cb_cut", "#ffffff", g("cut", tex_enamel), 1.2, .30, bump=.10)
    S.mat("cb_mach", "#ffffff", g("mach", tex_mill, "#ccd0d3", 1024, 6, .14), .8, .27, .65, bump=.25)
    S.mat("cb_steel", "#ffffff", g("steel", tex_mill, "#8f979e", 1024, 8, .12), .7, .32, .65, bump=.25)
    S.mat("cb_brass", "#ffffff", g("brass", tex_brass), 1.1, .16, .85, emit=0, bump=.10)
    S.mat("cb_brass_old", "#ffffff", g("brass_old", tex_brass, "#b5803a", 1024, 14, .7), .9, .28, .70, bump=.18)
    S.mat("cb_copper", "#ffffff", g("copper", tex_brass, "#c47446", 1024, 19, .4), .9, .24, .75, bump=.12)
    S.mat("cb_block", "#ffffff", g("block", tex_cast, "#466878", 1024, 21, 120, -.04), 2.4, .42, .30, bump=.34)
    S.mat("cb_block2", "#ffffff", g("block2", tex_cast, "#36505f", 1024, 23, 120, -.04), 2.4, .46, .30, bump=.34)
    S.mat("cb_hatch", "#ffffff", g("hatch", tex_hatch), 1.6, .40, .15, bump=.22)      # the window's cast frame: bottle green paint
    S.mat("cb_worn", "#ffffff", g("worn", tex_hatch, "#6f6d62", .80, 1024, 61, 7), 1.6, .42, .40, bump=.14)      # its edges, rubbed down to the iron
    S.mat("cb_iron", "#8a8c8a", g("steel", tex_mill, "#8f979e", 1024, 8, .12), .7, .50, .30, bump=.25)      # darker, duller than cb_steel: the hatch's bolts
    S.mat("cb_black", "#2b2a30", rough=.55)
    S.mat("cb_gasket", "#4a3a30", rough=.9)
    S.mat("cb_glass", "#e3f6f2", rough=.04, metal=.2, alpha=.15)
    S.mat("cb_glass_edge", "#8fc0c6", rough=.12, metal=.1, alpha=.62)
    S.mat("cb_shine", "#fff4dc", kind="glow", alpha=.42)
    S.mat("cb_float", "#ffffff", g("float", tex_brass, "#8c4122", 1024, 31, .35), 1.0, .22, .80, bump=.14)
    S.mat("cb_float_dark", "#ffffff", g("float_dark", tex_brass, "#642c1a", 1024, 33, .5), .9, .30, .70, bump=.16)
    S.mat("cb_glow", "#ff8a2c", rough=.6, emit=1.5)
    S.mat("cb_bulb", "#ffe3a6", rough=.5, emit=1.7)
    S.mat("cb_fuel", "#fbd97a", g("fuel", tex_fuel), 1.0, .06, .10, emit=.03, alpha=.995)      # seen from outside only: one skin, no faces behind it
    S.mat("cb_drop", "#ffffff", g("drop", tex_drop), 1.0, .10, 0, emit=.03)
    S.mat("cb_drop_in", "#ffa417", rough=.10, metal=0, emit=.34)      # drops behind glass: a little brighter
    S.mat("cb_bub", "#ffffff", g("bubble", tex_bubble), 1.0, .20, 0, emit=.05, alpha=.99)
    S.mat("cb_net", "#ffb84a", g("net", tex_net), 1.1, kind="glow", alpha=.10, flow=(.030, .022))
    S.mat("cb_beam", "#f4f0e2", g("beam", T.shaft), 1.0, kind="glow", alpha=.085)      # pale daylight, no golden ring round the window
    S.mat("cb_mist", "#ffcf80", g("mist", tex_mist), kind="glow", alpha=.16)
    S.mat("cb_plank", "#ffffff", g("plank", T.planks, "#a8743f", 1024, 6, 33), 5.0, .85, bump=.4)
    S.mat("cb_shade", "#2f7a5c", rough=.35, metal=.1)
    for k, c in enumerate(("#c8452f", "#e2b04a", "#3f7f8f", "#7c9a55", "#efe3c6")):
        S.mat(f"cb_tin{k}", c, rough=.45, metal=.15)


# ---------------------------------------------------------------- shapes
def hexa(r, h, dome=.25):
    """six-sided nut or bolt head with chamfered top; stands on y = 0"""
    b = h * dome
    a = lathe([(r, 0), (r, h - b), (r * .84, h), (0, h)], 6, smooth=False)
    return a


def bolt(r=.09):
    """washer, hexagon head and the round end of the stud"""
    return cyl(r * 1.45, r * .28, r * 1.38, 14).flat() + hexa(r * 1.15, r * .95).move((0, r * .28, 0)) + lathe([(r * .55, 0), (r * .55, r * .4), (r * .36, r * .55), (0, r * .58)], 10).move((0, r * 1.2, 0))


def yoke(pts, th, at=(0, 0, 0), b=.02):
    """a plate from an outline (x, y) with chamfered edges, thickness th along z"""
    p = np.asarray(pts, float)
    if FG._area(p) < 0:
        p = p[::-1]
    e = np.roll(p, -1, 0) - p
    n = np.c_[e[:, 1], -e[:, 0]] / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    m = n + np.roll(n, 1, 0)
    m /= np.maximum(np.sum(m * n, 1, keepdims=True), .35)
    q = p - m * b
    I = np.array(earclip(q))
    f = Mesh(np.c_[q, np.full(len(q), th / 2)], I)
    k = Mesh(np.c_[q, np.full(len(q), -th / 2)], I[:, ::-1])
    c = lambda P: np.vstack([P, P[:1]])
    zz = [(q, th / 2), (p, th / 2 - b), (p, -th / 2 + b), (q, -th / 2)]
    s = sheet(np.array([np.c_[c(P), np.full(len(P) + 1, z)] for P, z in zz])).flat()
    s = s.outward((*p.mean(0), 0))
    return (f + k + s).move(at)


def ring_pts(x, y, r, n, a0=0.0):
    a = np.radians(a0 + np.arange(n) * 360 / n)
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


def capface(poly):
    """flat face of a closed outline (x, y) at z = 0, seen from +z"""
    p = np.asarray(poly, float)
    if FG._area(p) < 0:
        p = p[::-1]
    return Mesh(np.c_[p, np.zeros(len(p))], earclip(p), np.tile([0, 0, 1.0], (len(p), 1)))


def half(prof, seg=30):
    """the back half of a turned part (axis y): prof = (radius, height) up the outside and down the inside"""
    return lathe(prof, seg, arc=180)


def cutface(prof, both=True):
    """the cut through that part at z = 0, a hair in front of it: right side, and its mirror"""
    m = capface(prof)
    q = Mesh(m.v * [-1, 1, 1], m.i[:, ::-1], m.n, m.uv)
    return m + q if both else m


def along_x(m):
    """turns a part made round the y axis so that it lies along x (its top looks to +x, its cut still looks to the viewer)"""
    return m.move(rot=(0, 0, -90))


def tank_line(off=0.0, n=30, lid=None):
    """outline of the tank's inside (counter-clockwise, from the left rim down, round and up to the right rim), moved out by off.  lid = True: the arch only, right to left"""
    if lid:
        x = 2.3 * np.sin(np.linspace(math.pi / 2, -math.pi / 2, 2 * n + 1))
        p = np.c_[x, roof(x)]
        d = np.gradient(p, axis=0)
        nn = np.c_[d[:, 1], -d[:, 0]]
        nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        q = p + nn * off
        q[0], q[-1] = (2.3 + off, RIM), (-2.3 - off, RIM)
        return q
    r = CORNER
    a = np.linspace(math.pi, 1.5 * math.pi, 10)
    L = np.c_[X0 + r + (r + off) * np.cos(a), r + (r + off) * np.sin(a)]
    b = np.linspace(1.5 * math.pi, 2 * math.pi, 10)
    R = np.c_[X1 - r + (r + off) * np.cos(b), r + (r + off) * np.sin(b)]
    fl = np.c_[np.linspace(X0 + r, X1 - r, 34)[1:-1], np.full(32, -off)]
    up = np.linspace(r, RIM, 9)
    return np.vstack([np.c_[np.full(8, X0 - off), up[::-1][:8]], L, fl, R, np.c_[np.full(8, X1 + off), up[1:]]])


def wall_in(p, zs, flip=False):
    """surface through an outline (x, y) carried along z"""
    V = np.stack([np.c_[p, np.full(len(p), z)] for z in zs])
    m = sheet(V)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    m.uv = np.stack([np.repeat(L[None], len(zs), 0), np.repeat(np.asarray(zs)[:, None], len(p), 1)], 2).reshape(-1, 2)
    return m


class Bolts:
    """collects bolts and nuts of one shape and sets them all down at once"""
    def __init__(s):
        s.q = {}

    def add(s, at, up, r=.09, mat="cb_steel", node=None):
        s.q.setdefault((mat, node), []).append((at, up, r))

    def put(s, S):
        b = bolt(1.0)
        for (mat, node), L in s.q.items():
            r = np.random.default_rng(len(L))
            sp = r.uniform(0, 60, len(L))
            quiet = np.array([node is None and 2.4 < q[0][0] < 3.1 and q[0][1] > 3.2 and q[0][2] > .4 for q in L])      # their shadows would lie on the stream of fuel and stand still there
            for k, sh in ((~quiet, True), (quiet, False)):
                k = np.nonzero(k)[0]
                if len(k):
                    S.scatter(b, mat, [L[i][0] for i in k], up=[L[i][1] for i in k], spin=sp[k], scale=np.array([L[i][2] for i in k]), node=node, shadow=sh)


# ---------------------------------------------------------------- the thimble
def _thimble_mesh(nd=18, rows=7):
    """height 1 with its open side on y = 0, rolled rim, dimpled side, a round hole (radius .15) through the top"""
    cols, per = nd * 9, 6

    def R(Y, A):
        v = np.clip((Y - .125) / .70, 0, 1) * rows
        k = np.minimum(np.floor(v), rows - 1)
        u = A / (2 * math.pi) * nd + .5 * (k % 2)
        d2 = ((u - np.floor(u) - .5) / .44) ** 2 + ((v - k - .5) / .44) ** 2
        return np.interp(Y, [0, .10, .83], [.475, .465, .385]) - .024 * np.clip(1 - d2, 0, 1) ** 1.6
    Y, A = np.meshgrid(np.linspace(.12, .83, rows * per + 1), np.linspace(0, 2 * math.pi, cols + 1), indexing="ij")
    r, e = R(Y, A), 1e-4
    side = sheet(np.stack([r * np.cos(A), Y, -r * np.sin(A)], 2)).outward((0, .5, 0))
    ry, ra = (R(Y + e, A) - R(Y - e, A)) / (2 * e), (R(Y, A + e) - R(Y, A - e)) / (2 * e) / r      # true slopes: round, soft dimples
    n = np.stack([np.cos(A) + ra * np.sin(A), -ry, -np.sin(A) + ra * np.cos(A)], 2)
    side.n = (n / np.linalg.norm(n, axis=2, keepdims=True)).reshape(-1, 3)
    side.uv = np.stack([A * .45, Y], 2).reshape(-1, 2)
    hole, seg = .150, 66
    t = np.linspace(0, math.pi / 2, 8)
    top = [(.385, .83), (.383, .855)] + [(.258 + .125 * math.cos(q), .855 + .125 * math.sin(q)) for q in t[1:]] + [(.22, .986), (hole + .035, .990), (hole + .010, .985), (hole, .972), (hole, .945), (.19, .940), (.24, .930), (.325, .85), (.36, .72), (.43, .10), (.44, .03)]
    rim = [(.44, .03)] + [(.468 + .044 * math.cos(q), .044 + .044 * math.sin(q)) for q in np.linspace(math.radians(200), math.radians(500), 14)] + [(.4655, .105), (.4625, .12)]
    return side + lathe(top, seg) + lathe(rim, seg) + lathe([(.4625, .112), (.478, .120), (.4625, .130)], seg)


def thimble(S, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, node=None):
    """the hero: a polished brass thimble with a rolled rim, dimples and a clean round hole through its end. It stands on its open side at `at`, 1 unit high (scale it), .51 in radius at the rim.
    node = name of a new moving part with that place, turn and size (its parts are then in its own space); None = part of the place"""
    mats(S)
    if "cb_thimble" not in S.mats:
        S.mat("cb_thimble", "#ffffff", T.get(S.texdir, "cb_thimble", tex_brass, "#dba048", 1024, 31, .10), .8, .15, .85, emit=0, bump=.06)
        S.mat("cb_thimble_in", "#b87a30", rough=.35, metal=.6)
    m = _thimble_mesh()
    if node:
        S.node(node, at, rot, scale=scale)
        S.add(m, "cb_thimble", node=node)
    else:
        S.add(m, "cb_thimble", at, rot, scale)
    return m


# ---------------------------------------------------------------- the machine, part by part
def _tank(S, B):
    """the little tank: walls with thickness and rounded corners, arched lid, flange with bolts, window ring, hole in the floor"""
    fz = .30                                                      # round corner between the side walls and the back wall
    line = np.vstack([tank_line(), tank_line(lid=True)[1:-1]])
    line = np.vstack([line, line[:1]])

    def shrink(p, d):
        e = np.gradient(p, axis=0)
        e[0] = e[-1] = p[1] - p[-2]
        n = np.c_[e[:, 1], -e[:, 0]] / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        return p - n * d
    rows = [np.c_[line, np.full(len(line), z)] for z in np.linspace(Z1 - .02, Z0 + fz, 20)]
    rows += [np.c_[shrink(line, fz * (1 - math.cos(a))), np.full(len(line), Z0 + fz - fz * math.sin(a))] for a in np.linspace(0, math.pi / 2, 7)[1:]]
    m = sheet(np.array(rows))
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    Lz = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(rows)[:, 0], axis=0), axis=1))]
    m.uv = np.stack([np.repeat(L[None], len(rows), 0), np.repeat(Lz[:, None], len(line), 1)], 2).reshape(-1, 2)
    m = W.facing(m, (0, 1.9, 0))
    m = W.clip(m, lambda p: np.where(p[:, 1] < .1, np.hypot(p[:, 0] - OUT[0], p[:, 2] - OUT[1]) - OUT[2], 9.0))[0]
    low = m.v[m.i].mean(1)
    fl = (low[:, 1] < .012) & (np.abs(low[:, 0]) < X1 - CORNER)
    S.add(Mesh(m.v, m.i[~fl], m.n), "cb_inner", shadow=False)
    f = Mesh(m.v, m.i[fl], m.n)
    f.uv = f.v[:, [0, 2]]
    S.add(f, "cb_floor", shadow=False)
    # back wall with the hatch window
    flat = shrink(line, fz)[:-1]
    a, b = line[:-1], line[1:]                                    # without the little loops that the offset line makes at its shoulders
    t = np.clip(np.einsum("ijk,jk->ij", flat[:, None] - a[None], b - a) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
    flat = flat[np.linalg.norm(flat[:, None] - a[None] - t[..., None] * (b - a)[None], axis=2).min(1) > fz - .012]
    _hatch(S, B, flat)
    # ribs and bosses cast on the back wall
    for x in (-1.72, -.78):
        S.add(box(.13, 3.1, .10, .035).move((x, .42, Z0 + .045)), "cb_inner", shadow=False)
    for y in (1.18, 3.46):
        S.add(box(1.0, .13, .09, .035).move((-1.25, y, Z0 + .04)), "cb_inner", shadow=False)
    for x, y in ((-1.25, 3.80), (-1.25, .75), (1.95, 1.55), (1.95, .62), (-.35, .62), (-.35, 1.62)):
        S.add(W.zlathe([(.19, 0), (.17, .05), (.0, .05)], 20).move((x, y, Z0)), "cb_inner", shadow=False)
        B.add((x, y, Z0 + .05), (0, 0, 1), .085)
    # cut faces with a small bevel: body and lid
    for lid in (False, True):
        a, b = tank_line(0, lid=lid), tank_line(WALL, lid=lid)
        a[[0, -1], 1] = b[[0, -1], 1] = RIM + (.022 if lid else -.022)
        g = lambda t, z: np.c_[a + (b - a) * t, np.full(len(a), z)]
        for t0, t1 in ((0, .08), (1, .92)):
            S.add(W.facing(sheet(np.array([g(t0, Z1 - .03), g(t1, Z1)])).flat(), (0, 1.9, 9)), "cb_mach", shadow=False)
        s = W.facing(sheet(np.array([g(t, Z1) for t in (.08, .5, .92)])), (0, 1.9, 50))
        s.n[:] = (0, 0, 1)
        s.uv = s.v[:, :2]
        S.add(s, "cb_cut", shadow=False)
        S.add(wall_in(b, np.linspace(Z1 - .03, Z0 - .30, 6)).outward((0, 1.9, 0)), "cb_cast", shadow=False)
    # flange where the lid sits on the body
    for s in (-1, 1):
        x = s * (X1 + WALL + .16)
        for y in (RIM - .175, RIM + .025):
            S.add(box(.34, .15, 3.27, .025).move((x, y, -.15)), "cb_cast", shadow=False)
            S.add(yoke([(x - .15, y + .015), (x + .15, y + .015), (x + .15, y + .135), (x - .15, y + .135)], .012, (0, 0, Z1 - .008), .003), "cb_cut", shadow=False)
        S.add(box(.56, .05, 3.26, .005).move((s * (X1 + .29), RIM - .025, -.145)), "cb_gasket", shadow=False)
        for z in (1.12, .36, -.40, -1.16):
            B.add((x, RIM + .175, z), (0, 1, 0), .085)
            B.add((x, RIM - .175, z), (0, -1, 0), .085)
    # on top of the lid: ribs, a brass filler cap, a breather pipe
    k = slice(6, -6)
    p, p2 = tank_line(WALL, lid=True)[k], tank_line(WALL + .10, lid=True)[k]
    for z in (-1.3, -.5, .3, 1.1):
        V = np.array([np.c_[q, np.full(len(p), z + dz)] for q, dz in ((p, .06), (p2, .045), (p2, -.045), (p, -.06))])
        S.add(sheet(V).flat().outward((0, 1.9, z)), "cb_cast", shadow=False)
    y = RIM + DOME + WALL
    S.add(lathe([(.46, -.08), (.46, .10), (.42, .14), (.34, .14), (.34, .24)], 28).move((-.75, y - .02, -.1)), "cb_cast", shadow=False)
    S.add(lathe([(.38, .20), (.40, .24), (.40, .44), (.36, .50), (.16, .52), (.14, .60), (0, .61)], 40).move((-.75, y - .02, -.1)), "cb_brass", shadow=False)
    S.add(many(box(.05, .20, .05, .012), [((-.75 + .40 * math.cos(a), y + .22, -.1 + .40 * math.sin(a)), (0, -math.degrees(a), 0), 1) for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)]), "cb_brass", shadow=False)
    S.add(lathe([(.20, -.05), (.20, .10), (.15, .12), (.15, .20)], 6, smooth=False).move((.95, y - .08, -.2)), "cb_brass_old", shadow=False)
    S.add(tube(W.crv([(.95, y, -.2), (.95, y + .55, -.2), (1.15, y + .95, -.3), (1.7, y + 1.05, -.6), (2.5, y + 1.02, -1.4), (3.2, y + .9, -2.4)], 8), .10, 14), "cb_copper", shadow=False)
    S.add(lathe([(.14, 0), (.14, .12), (.10, .12)], 14).move((.95, y + .28, -.2)), "cb_brass", shadow=False)
    # feet
    for x in (-1.75, .35):
        S.add(yoke([(x - .42, -1.86), (x + .42, -1.86), (x + .42, -1.72), (x + .17, -1.60), (x + .14, -.60), (x + .34, -.25), (x - .34, -.25), (x - .14, -.60), (x - .17, -1.60), (x - .42, -1.72)], 1.5, (0, 0, .1), .04), "cb_cast", shadow=False)
        for dx in (-.31, .31):
            for z in (.55, -.35):
                B.add((x + dx, -1.72, z), (0, 1, 0), .085)
    # hole in the floor: a brass seat
    ox, oz, r = OUT
    S.add(lathe([(r + .20, -.01), (r + .20, .03), (r + .17, .055), (r + .05, .055), (r - .005, .03), (r - .005, -.30)], 40).move((ox, 0, oz)), "cb_brass", shadow=False)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        S.add(lathe([(.034, 0), (.03, .016), (0, .018)], 10).move((ox + math.cos(a) * (r + .11), .053, oz + math.sin(a) * (r + .11))), "cb_steel", shadow=False)


def sq(half, n=3.2, m=72):
    """a square with round corners as a closed line round 0, 0: half = half its width; n = 2 would be a circle, the higher the squarer"""
    a = (np.arange(m) + .5) * 2 * math.pi / m
    r = half / (np.abs(np.cos(a)) ** n + np.abs(np.sin(a)) ** n) ** (1 / n)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def _sq_rings(rows, at, m=72):
    """skin through such lines one after the other: rows = (half width, n, z)"""
    V = np.array([np.c_[sq(h, n, m), np.full(m, z)] for h, n, z in rows])
    V = np.concatenate([V, V[:, :1]], 1) + np.asarray(at, float)
    q = sheet(V)
    q.uv = q.v[:, :2].copy()
    return q


def _hatch(S, B, outline):
    """the window in the back wall, a small machine hatch: cast iron painted bottle green, a flat flange with four big bolts, a hinge on the left, a swing bolt with a wing nut on the right"""
    px, py, pr = PORT
    o, eye = pr * .985, (px, py, 40)
    S.add(FG.holed(outline, [sq(o + .035, 3.2, 72) + [px, py]], .02).move((0, 0, Z0 - .01)), "cb_inner", shadow=False)
    at = (px, py, Z0)
    t = _sq_rings([(o, 3.2, -.33), (o, 3.2, .10)], at)            # the tunnel through the wall
    a = np.tile(np.linspace(0, 6.4, 73), 2)
    t.uv = np.c_[a, t.v[:, 2]]
    c = np.array([px, py])
    if np.einsum("ij,ij->i", np.cross(t.v[t.i[:, 1]] - t.v[t.i[:, 0]], t.v[t.i[:, 2]] - t.v[t.i[:, 0]])[:, :2], c - t.v[t.i].mean(1)[:, :2]).sum() < 0:
        t = Mesh(t.v, t.i[:, ::-1], t.n, t.uv)
    t.n = np.c_[c - t.v[:, :2], np.zeros(len(t.v))]
    t.n /= np.linalg.norm(t.n, axis=1, keepdims=True)
    S.add(t, "cb_hatch", shadow=False)
    F, R, r3 = 1.17 * pr, 1.05 * pr, 3.2                          # flange, raised rim
    for rows, mat in (([(F, 4.2, -.01), (F, 4.2, .068)], "cb_hatch"), ([(F, 4.2, .068), (F - .020, 4.2, .086)], "cb_worn"), ([(F - .020, 4.2, .086), (R + .012, r3, .086)], "cb_hatch"),
                      ([(R + .012, r3, .086), (R, r3, .100), (R, r3, .128)], "cb_hatch"), ([(R, r3, .128), (R - .016, r3, .146)], "cb_worn"), ([(R - .016, r3, .146), (o + .016, 3.2, .146)], "cb_hatch"),
                      ([(o + .016, 3.2, .146), (o, 3.2, .128)], "cb_worn"), ):
        m = _sq_rings(rows, at)
        if len({q[2] for q in rows}) > 1 and len({q[0] for q in rows}) == 1:
            m = m.outward((px, py, Z0))
        else:
            m = W.facing(m, eye)
        S.add(m.flat() if mat == "cb_worn" else m, mat, shadow=False)
    q = _sq_rings([(o, 3.2, .128), (o, 3.2, .09)], at)            # inner side of the rim
    S.add(Mesh(q.v, q.i if np.einsum("ij,ij->i", np.cross(q.v[q.i[:, 1]] - q.v[q.i[:, 0]], q.v[q.i[:, 2]] - q.v[q.i[:, 0]])[:, :2], c - q.v[q.i].mean(1)[:, :2]).sum() > 0 else q.i[:, ::-1], np.c_[c - q.v[:, :2], 0 * q.v[:, 0]], q.uv), "cb_hatch", shadow=False)
    k = 1.302 * pr * math.sqrt(.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            S.add(W.zlathe([(.118, 0), (.118, .012), (.108, .020), (0, .020)], 24).move((px + sx * k, py + sy * k, Z0 + .086)), "cb_iron", shadow=False)
            B.add((px + sx * k, py + sy * k, Z0 + .104), (0, 0, 1), .098, "cb_iron")
    G = _sq_rings([(o, 3.2, 0), (.86 * pr, 3.0, .035), (.5 * pr, 2.6, .07), (1e-4, 2.0, .085)], (px, py, Z0 - .24))
    G = W.facing(G, eye)
    S.add(G, "cb_glass", shadow=False)
    # hinge on the left: a pin in two knuckles, each with its strap over the flange and its foot on the wall
    hx = px - F - .105
    S.add(cyl(.032, 1.22, seg=14).move((hx, py - .61, Z0 + .115)), "cb_steel", shadow=False)
    for sy in (-1, 1):
        y = py + sy * .42
        S.add(lathe([(.035, -.150), (.066, -.150), (.078, -.136), (.078, .136), (.066, .150), (.035, .150)], 22).move((hx, y, Z0 + .115)), "cb_hatch", shadow=False)
        for d in (-1, 1):
            S.add(lathe([(.079, -.012), (.0835, -.004), (.0835, .004), (.079, .012)], 22).move((hx, y + d * .062, Z0 + .115)), "cb_worn", shadow=False)
        S.add(yoke([(hx, -.105), (hx + .16, -.092), (px - R - .012, -.060), (px - R + .010, -.030), (px - R + .010, .030), (px - R - .012, .060), (hx + .16, .092), (hx, .105)], .044, (0, y, Z0 + .108), .010), "cb_hatch", shadow=False)
        S.add(box(.13, .23, .11, .02).move((hx - .012, y - .115, Z0 + .04)), "cb_hatch", shadow=False)
        S.add(lathe([(.050, 0), (.050, .018), (.030, .034), (0, .036)], 14).move((hx, py + sy * .61, Z0 + .115), (0 if sy > 0 else 180, 0, 0)), "cb_steel", shadow=False)
    # swing bolt on the right: it lies in the fork of the rim, the wing nut presses the fork to the wall
    lx = px + F + .115
    for sy in (-1, 1):
        S.add(yoke([(px + R - .035, .046), (lx + .055, .046), (lx + .085, .070), (lx + .075, .115), (lx + .02, .142), (px + R + .02, .165), (px + R - .035, .165)] if sy > 0 else [(px + R - .035, -.165), (px + R + .02, -.165), (lx + .02, -.142), (lx + .075, -.115), (lx + .085, -.070), (lx + .055, -.046), (px + R - .035, -.046)],
                   .064, (0, py, Z0 + .135), .012), "cb_hatch", shadow=False)
    S.add(box(.20, .34, .075, .02).move((lx, py - .17, Z0 + .03)), "cb_hatch", shadow=False)      # its foot on the wall
    S.add(cyl(.036, .36, seg=16).move((lx, py, Z0 + .02), (90, 0, 0)), "cb_steel", shadow=False)
    S.add(W.zlathe([(.094, 0), (.094, .012), (.084, .020), (0, .020)], 24).move((lx, py, Z0 + .167)), "cb_steel", shadow=False)
    S.add(W.zlathe([(.074, 0), (.074, .020), (.058, .085), (.050, .105), (.036, .108)], 22).move((lx, py, Z0 + .187)), "cb_brass_old", shadow=False)
    w = np.radians(np.linspace(-90, 200, 16))
    ear = [(.030, .0)] + [(.150 + .062 * math.cos(q), .092 + .062 * math.sin(q)) for q in w] + [(.036, .085)]
    for a in (28, 208):                                           # two round ears, set at a slant like the blades of a propeller
        e = yoke(ear, .030, (0, 0, 0), .010).move((0, -.05, 0)).move(rot=(48, 0, 0)).move((0, 0, .050)).move(rot=(0, 0, a))
        S.add(e.move((lx, py, Z0 + .187)), "cb_brass_old", shadow=False)


def _tap(S, B):
    """the tap's body (cut open), its hinge arms, the needle and the crank"""
    p = [(.70, -2.335), (.70, -2.24), (.52, -2.20), (.50, -2.16), (.50, -2.02), (.46, SEAT), (.30, SEAT), (MOUTH_R + .015, SEAT), (MOUTH_R, SEAT - .015), (MOUTH_R, SEAT - .07), (.36, SEAT - .24), (.36, -2.335)]
    S.add(along_x(half(p, 30)).move((0, PIPE_Y, 0)), "cb_mach", shadow=False)
    S.add(along_x(cutface(p)).move((0, PIPE_Y, .004)), "cb_cut", shadow=False)
    S.add(along_x(lathe([(.315, 0), (.315, .035), (.285, .05), (MOUTH_R + .02, .05), (MOUTH_R - .004, .03), (MOUTH_R - .004, -.05)], 40)).move((SEAT - .006, PIPE_Y, 0)), "cb_brass", shadow=False)
    for a in (20, 55, 90, 125, 160):                              # bolts of its flange
        u = math.radians(a)
        B.add((-2.24, PIPE_Y + .60 * math.cos(u), -.60 * math.sin(u)), (1, 0, 0), .05)
    hx, hy = HINGE
    for z in (-.50, .50):
        s = 1 if z > 0 else -1
        S.add(yoke([(-2.31, 2.02), (-2.31, 2.52), (-2.05, 2.56), (hx, hy + .15), (hx + .11, hy + .10), (hx + .15, hy), (hx + .11, hy - .10), (hx, hy - .15), (-2.05, 2.18)], .07, (0, 0, z), .014), "cb_brass_old")
        S.add(box(.07, .72, .26, .02).move((-2.275, 1.92, z + .10 * s)), "cb_brass_old", shadow=False)
        for y in (2.04, 2.52):
            B.add((-2.24, y, z + .15 * s), (1, 0, 0), .05)
        S.add(hexa(.10, .06).move((hx, hy, z + .035 * s), (90 * s, 0, 0)), "cb_steel")
    S.add(cyl(.045, 1.06, seg=16).move((hx, hy, -.53), (90, 0, 0)), "cb_steel")
    S.node("needle", pose(SHUT)["needle"]["pos"])
    cone = [(0, -1.0), (.045, -.98), (.045, -.64), (.055, -.615), (.300, -.235), (.31, -.215), (.31, -.19), (.29, -.17), (.075, -.17), (.075, -.13), (0, -.13)]
    S.add(along_x(lathe(cone, 40)), "cb_brass", node="needle")
    S.add(many(box(.10, .26, .018, .004, False), [((-.86, 0, 0), (a, 0, 0), 1) for a in (0, 60, 120)]), "cb_brass_old", node="needle")
    for z in (-.075, .075):
        S.add(yoke([(-.19, -.10), (-.19, .10), (-.02, .12), (.07, .07), (.085, 0), (.07, -.07), (-.02, -.12)], .04, (0, 0, z), .008), "cb_brass", node="needle")
    # the crank: two plates that reach up on both sides of the stream, a pin through the needle's fork, two tails under the float's arm
    S.node("crank", (hx, hy, 0), (0, 0, SHUT))
    a = math.radians(120)
    u = np.array([math.cos(a), math.sin(a)])
    n = np.array([-u[1], u[0]])
    px, py = CRANK * u
    out = [n * .085 - u * .02, u * CRANK * .5 + n * .055, u * CRANK + n * .075, u * (CRANK + .07) + n * .035, u * (CRANK + .07) - n * .035, u * CRANK - n * .075, u * CRANK * .5 - n * .055, (.12, .02), (.47, -.045), (.50, -.075), (.47, -.115), (.02, -.10), (-.07, -.05)]
    for z in (-.36, .36):
        S.add(yoke(out, .05, (0, 0, z), .010), "cb_steel", node="crank")
        S.add(cyl(.095, .11, seg=20).move((0, 0, z - .055), (90, 0, 0)), "cb_brass_old", node="crank")
        S.add(sphere(.062, 12, 8).move((px, py, z + (.04 if z > 0 else -.04))), "cb_brass", node="crank")
    S.add(cyl(.032, .78, seg=12).move((px, py, -.39), (90, 0, 0)), "cb_steel", node="crank")
    t = np.linspace(0, 10 * math.pi, 90)                          # little coil spring on the hinge pin that holds the crank up
    S.add(tube(np.c_[hx + .075 * np.cos(t), hy + .075 * np.sin(t), .16 + .13 * t / t[-1]], .012, 6), "cb_mach")


def _float(S, B):
    """the big brass drum on its arm; its own space has the hinge in the middle and the arm along +x"""
    S.node("float", (*HINGE, 0), (0, 0, SHUT))
    r, h = FR, FH
    e = [(0, h + .045), (.10, h + .045), (.30, h + .038), (.50, h + .015), (r - .10, h - .035), (r - .06, h - .03), (r - .045, h - .005), (r - .02, h + .012), (r + .012, h + .010), (r + .024, h - .012), (r + .024, h - .055), (r + .010, h - .075), (r, h - .082), (r, 0)]
    prof = [(a, -b) for a, b in e] + e[::-1][1:]
    tilt = lambda g: g.move((ARM, 0, 0), (0, 0, -SHUT))
    S.add(tilt(lathe(prof, 72)), "cb_float", node="float")
    S.add(tilt(box(.075, 2 * (h - .09), .02, .009, False).move((0, 0, r + .004)).move(rot=(0, 24, 0))), "cb_float_dark", node="float")      # soldered seam
    S.add(tilt(lathe([(.085, 0), (.075, .022), (.03, .034), (0, .035)], 18).move((.0, h + .043, 0))), "cb_float_dark", node="float")       # drop of solder that closes it
    S.add(tilt(lathe([(r + .001, -.05), (r + .022, -.04), (r + .022, .04), (r + .001, .05)], 72).move((0, -.06, 0))), "cb_float_dark", node="float")      # band that holds the arm
    S.add(tilt(box(.12, .30, .34, .02, False).move((-r - .045, -.06, 0))), "cb_float_dark", node="float")
    x1 = ARM - r - .06
    S.add(yoke([(.0, .10), (.09, .085), (.40, .062), (x1, .085), (x1 + .04, .06), (x1 + .04, -.07), (x1, -.095), (.40, -.052), (.09, -.085), (0, -.10), (-.08, -.06), (-.10, 0), (-.08, .06)], .13, (0, 0, 0), .02), "cb_float", node="float")
    S.add(cyl(.12, .30, seg=22).move((0, 0, -.15), (90, 0, 0)), "cb_float", node="float")
    S.add(cyl(.034, .84, seg=14).move((.40, .0, -.42), (90, 0, 0)), "cb_steel", node="float")
    for z in (-.42, .42):
        S.add(sphere(.055, 12, 8).move((.40, 0, z)), "cb_float", node="float")
    for x in (x1 - .06, x1 - .22):
        S.add(cyl(.03, .16, seg=8).move((x, 0, -.08), (90, 0, 0)), "cb_steel", node="float")


def _feed(S, B):
    """from the left: pump, pipe, glass piece between brass flanges, the union with its cap, the pipe into the tank"""
    y, R = PIPE_Y, .50
    ax = lambda m, mat, **k: S.add(along_x(m).move((0, y, 0)), mat, shadow=False, **k)
    ax(lathe([(R, -3.0), (R, -2.55)], 32), "cb_brass")
    ax(lathe([(.66, -3.0), (.68, -2.97), (.68, -2.74), (.64, -2.70), (R, -2.70)], 6, smooth=False), "cb_brass_old")
    for x, s in ((-6.62, 1), (-4.22, -1)):                        # glass between two flanges, held by four rods
        f = [(.44, 0), (.86, 0), (.89, .03), (.89, .17), (.86, .20), (.62, .20), (.60, .30), (.57, .33), (.525, .33)]
        m = lathe(f, 44)
        m = m if s > 0 else Mesh(m.v * [1, -1, 1], m.i[:, ::-1], m.n * [1, -1, 1], m.uv)
        ax(m.move((0, x, 0)), "cb_brass")
        for a in range(8):
            u = math.radians(22.5 + 45 * a)
            B.add((x + s * .20, y + .755 * math.sin(u), .755 * math.cos(u)), (s, 0, 0), .058)
    for a in range(4):
        u = math.radians(45 + 90 * a)
        S.add(cyl(.045, 2.2, seg=12).move((-6.5, y + .70 * math.sin(u), .70 * math.cos(u)), (0, 0, -90)), "cb_mach", shadow=False)
    # union: lower half fixed, upper half a cap
    x0, x1, r0, r1 = -4.20, -2.98, .47, .74
    prof = [(.60, 0), (r1, .03), (r1, .30), (.68, .36), (.68, .86), (r1, .92), (r1, 1.19), (.60, 1.22)]
    seat = [(r0, 1.22), (r0 - .06, 1.21), (r0 - .06, 1.14), (r0 + .015, 1.13), (r0 + .015, .18), (r0 + .06, .17), (r0 + .06, .06), (r0, .05), (r0, 0)]
    S.node("union_cap", CAP_ON)
    face = capface([(r0, 0)] + prof + [(r0, 1.22)])
    for low in (True, False):
        node = None if low else "union_cap"
        off = np.array((x0, y, 0) if low else (x0 - (x0 + x1) / 2, 0, 0))
        turn = lambda m: along_x(m).move(rot=(-90 if low else 90, 0, 0)).move(off)      # the half shell looks down (or up)
        for q, mat in ((prof, "cb_brass"), (seat, "cb_mach"), ([(r0, 0), (.60, 0)], "cb_brass"), ([(.60, 1.22), (r0, 1.22)], "cb_brass")):
            S.add(turn(half(q, 26)), mat, node=node, shadow=not low)
        sg = -1 if low else 1
        for z in (-1, 1):
            S.add(box(1.06, .15, .42, .03, False).move((.61, sg * .081, z * .92)).move(off), "cb_brass", node=node, shadow=not low)      # ears with bolts
            for dx in (.27, .95):
                B.add(np.array([dx, sg * .156, z * .98]) + off, (0, sg, 0), .075, "cb_steel", node)
            q = Mesh(np.c_[face.v[:, 1], np.full(len(face.v), sg * .006), z * face.v[:, 0]] + off, face.i).flat()      # flat joint faces, machined
            S.add(W.facing(q, (off[0] + .6, off[1] - sg * 50, 0)), "cb_mach", node=node, shadow=False)
    S.add(lathe([(.17, -.05), (.17, .10), (.12, .13), (.05, .13)], 6, smooth=False).move((0, .70, 0)), "cb_brass_old", node="union_cap")      # boss with an eye to lift the cap
    S.add(W.torus(.13, .035, 26, 10).move((0, .96, 0)), "cb_steel", node="union_cap")
    # further left: the pipe, a clip, an elbow, the pump
    ax(lathe([(R, -8.6), (R, -6.62)], 32), "cb_brass")
    ax(lathe([(R, -7.5), (.62, -7.5), (.66, -7.47), (.66, -7.23), (.62, -7.2), (R, -7.2)], 32), "cb_steel")
    S.add(tube(W.crv([(-8.55, y, 0), (-9.0, y - .06, 0), (-9.45, y - .45, 0), (-9.55, y - .9, 0), (-9.55, 1.3, 0)], 8), R, 28), "cb_brass", shadow=False)
    S.add(lathe([(.9, -1.9), (.9, -.6), (1.0, -.55), (1.0, -.40), (1.45, -.36), (1.5, -.30), (1.5, -.12), (1.45, -.08), (1.45, .02), (1.5, .06), (1.5, .24), (1.45, .30), (1.15, .42), (.9, .8), (.72, .95), (.72, 1.35), (.5, 1.38)], 44).move((-9.55, .1, 0)), "cb_cast", shadow=False)
    for a in range(14):
        u = 2 * math.pi * a / 14
        B.add((-9.55 + 1.28 * math.cos(u), .44, 1.28 * math.sin(u)), (0, 1, 0), .085)


def _outlet(S):
    """the glass tube from the tank's floor round to the nozzle, and the glass of the feed pipe: added after the fuel, so that it is drawn over it"""
    S.add(along_x(lathe([(.50, -6.42), (.50, -4.42)], 44)).move((0, PIPE_Y, 0)), "cb_glass", shadow=False)
    p = W.crv(TUBE, 7)
    q = p[((p[:, 1] < -.50) | (p[:, 0] > 2.0)) & (p[:, 1] < 1.45)]
    S.add(tube(np.c_[q, np.zeros(len(q))], .225, 32, caps=False), "cb_glass", shadow=False)
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    side = np.c_[-t[:, 1], t[:, 0], np.zeros(len(q))]            # to the left of the way, in the plane of the picture

    def strip(a0, a1, r, mat, n=5):
        """a part of the tube's round, from a0 to a1 degrees (0 = left edge as seen from the front, 90 = towards the viewer)"""
        a = np.radians(np.linspace(a0, a1, n))
        N = np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * np.array([0, 0, 1.0])
        m = W.facing(sheet(np.c_[q, np.zeros(len(q))][:, None] + r * N), (3.2, .3, 60))
        m.n = N.reshape(-1, 3)
        S.add(m, mat, shadow=False)
    strip(-6, 24, .2262, "cb_glass_edge", 7)                      # thick glass at both edges
    strip(156, 186, .2262, "cb_glass_edge", 7)
    strip(48, 57, .2275, "cb_shine", 3)                           # two highlights along it
    strip(121, 125, .2275, "cb_shine", 2)
    S.add(lathe([(.30, -.30), (.42, -.30), (.42, -.27)], 24).move((1.5, 0, 0)), "cb_brass", shadow=False)
    S.add(lathe([(.36, -.58), (.40, -.55), (.40, -.33), (.36, -.30)], 6, smooth=False).move((1.5, 0, 0)), "cb_brass", shadow=False)
    S.add(lathe([(.25, -.66), (.29, -.64), (.29, -.58), (.36, -.58)], 28).move((1.5, 0, 0)), "cb_brass_old", shadow=False)
    for at, rot in (((2.45, -1.08, 0), (0, 0, 90)), ((TX, .10, 0), (0, 0, 0))):
        S.add(lathe([(.232, -.16), (.262, -.15), (.262, -.11), (.31, -.11), (.325, -.09), (.325, .09), (.31, .11), (.262, .11), (.262, .15), (.232, .16)], 30).move(at, rot), "cb_brass", shadow=False)
    S.add(tube([(2.45, -1.3, 0), (2.45, -1.9, 0)], .06, 10), "cb_steel", shadow=False)      # a support on the deck
    S.add(lathe([(.24, 0), (.24, .05), (.10, .09), (.10, .2), (0, .2)], 20).move((2.45, -1.84, 0)), "cb_steel", shadow=False)
    # nozzle: hexagon, slim brass jet with a hole
    S.add(lathe([(.24, 1.36), (.28, 1.38), (.28, 1.44), (.35, 1.46), (.35, 1.62)], 28).move((TX, 0, 0)), "cb_brass_old", shadow=False)
    S.add(lathe([(.33, 1.60), (.36, 1.63), (.36, 1.80), (.33, 1.83), (.2, 1.83)], 6, smooth=False).move((TX, 0, 0)), "cb_brass", shadow=False)
    S.add(lathe([(.23, 1.82), (.215, 1.90), (.17, 1.98), (.155, 2.10), (.150, NOZ - .015), (.135, NOZ), (.105, NOZ), (.095, NOZ - .02), (.095, 1.9)], 32).move((TX, 0, 0)), "cb_brass", shadow=False)
    for a in (-80, 0, 80):                                        # thin arms that hold the nozzle in the middle
        d = np.array([math.sin(math.radians(a)), 0, -math.cos(math.radians(a))])
        S.add(tube([np.array([TX, 1.54, 0]) + d * .30, np.array([TX, 1.54, 0]) + d * .73], .05, 10), "cb_mach", shadow=False)


def _throat(S, B):
    """the engine's windpipe, cut in half: bowl, narrow waist, air horn on the right, flap above, elbow to the engine"""
    inn = np.vstack([[0, -1.50], W.crv(THROAT[1:-1], 5), [.88, 5.40]])
    out = [(0, -1.72), (.62, -1.72), (.95, -1.60), (1.10, -1.30), (1.12, .50), (1.36, .54), (1.38, .58), (1.38, .92), (1.36, .96), (1.10, 1.0), (1.02, 1.5), (.98, 2.2), (1.02, 2.9), (1.10, 3.36), (1.36, 3.40), (1.38, 3.44), (1.38, 3.76), (1.36, 3.80), (1.10, 3.84), (1.10, 5.05), (1.42, 5.08), (1.45, 5.12), (1.45, 5.40)]
    hy, hr = HORN
    hole = lambda R: (lambda p: np.where(p[:, 0] > 0, np.hypot(p[:, 1] - hy, p[:, 2]) - R, 9.0))
    fine = lambda pr: np.vstack([W.dense(np.array([a, b]), .16)[:-1] for a, b in zip(pr[:-1], pr[1:])] + [pr[-1:]])
    for prof, r, mat in ((inn[::-1], hr, "cb_bore"), (np.array(out), hr + .12, "cb_cast")):
        m = W.clip(lathe(fine(prof), 40, arc=180), hole(r))[0]
        m.uv = np.c_[np.arctan2(-m.v[:, 2], m.v[:, 0]) * .9, m.v[:, 1] + np.where(m.v[:, 1] < -1.4, np.hypot(m.v[:, 0], m.v[:, 2]), 0)]      # tool marks run round, no seam
        S.add(m.move((TX, 0, 0)), mat, shadow=False)
    m = capface(np.vstack([out, inn[::-1]]))
    S.add(Mesh(m.v * [-1, 1, 1], m.i[:, ::-1], m.n, m.uv).move((TX, 0, .004)), "cb_cut", shadow=False)
    o, i = np.array(out), inn                                     # right side: two pieces, the horn's opening between them
    at = lambda y: (np.interp(y, i[:, 1], i[:, 0]), y)
    lo = np.vstack([o[o[:, 1] < hy - hr - .13], [(1.115, hy - hr - .12), (1.115, hy - hr), at(hy - hr)], i[i[:, 1] < hy - hr][::-1]])
    up = np.vstack([[(1.115, hy + hr)], o[o[:, 1] > hy + hr + .01], i[i[:, 1] > hy + hr][::-1], [at(hy + hr)]])
    for q in (lo, up):
        S.add(capface(q).move((TX, 0, .004)), "cb_cut", shadow=False)
    # air horn: half a pipe that opens like a trumpet
    e = lambda x: float(hr + .34 * np.clip((x - 6.0) / .75, 0, 1) ** 2)
    xs = np.linspace(TX + 1.04, HORN_X, 16)
    hi, ho = [(e(x), float(x)) for x in xs], [(e(x) + .11, float(x)) for x in xs]
    lip = [(ho[-1][0] - .02, HORN_X + .06), (hi[-1][0] + .02, HORN_X + .06)]
    S.add(along_x(half(ho + lip + hi[-1:], 30)).move((0, hy, 0)), "cb_brass", shadow=False)
    q = [(hr, float(x)) for x in np.linspace(TX + .72, xs[0], 7)[:-1]] + hi
    m = W.clip(along_x(half(q[::-1], 30)).move((0, hy, 0)), lambda p: np.hypot(p[:, 0] - TX, p[:, 2]) - .945)[0]
    m.uv = np.c_[m.v[:, 0], np.arctan2(m.v[:, 2], m.v[:, 1] - hy) * hr]
    S.add(m, "cb_floor", shadow=False)
    S.add(along_x(cutface(ho + lip + hi[::-1])).move((0, hy, .004)), "cb_cut", shadow=False)
    for y0, s in ((.98, 1), (.52, -1), (3.82, 1), (3.38, -1)):    # bolts of the flanges
        for k in range(6):
            u = math.radians(12 + 31.2 * k)
            if s < 0 and y0 < 1 and k == 0:
                continue
            B.add((TX + 1.24 * math.cos(u), y0 - .02 * s, -1.24 * math.sin(u)), (0, s, 0), .075)
    # where the tube goes through the wall: a brass gland
    S.add(along_x(lathe([(.24, -.16), (.36, -.16), (.38, -.13), (.38, -.02), (.34, 0)], 6, smooth=False)).move((TX - 1.10, -1.08, 0)), "cb_brass", shadow=False)
    S.add(along_x(lathe([(.33, 0), (.33, .05), (.24, .06)], 26)).move((TX - .96, -1.08, 0)), "cb_brass_old", shadow=False)
    # flap, cut like the pipe; turns about z
    S.node("flap", (TX, 4.42, 0), (0, 0, 62))
    fp = [(0, -.035), (.80, -.035), (.850, -.012), (.850, .012), (.80, .035), (0, .035)]
    S.add(half(fp, 30), "cb_brass", node="flap")
    S.add(cutface(fp).move((0, 0, .003)), "cb_cut", node="flap", shadow=False)
    S.add(cyl(.075, 1.4, seg=18).move((0, 0, -1.36), (90, 0, 0)), "cb_mach", node="flap")
    S.add(hexa(.13, .07).move((0, 0, .02), (90, 0, 0)), "cb_brass", node="flap")
    for x in (-.35, .35):
        S.add(lathe([(.045, 0), (.04, .018), (0, .02)], 10).move((x, .035, -.12)), "cb_steel", node="flap")
    # elbow to the engine, lit warmly from inside
    path = W.crv([(TX, 5.38, 0), (TX, 5.9, -.02), (TX, 6.5, -.35), (TX, 6.9, -1.0), (TX, 7.0, -1.8), (TX, 7.0, -3.0)], 7)
    S.add(tube(path, 1.12, 36, caps=False), "cb_cast", shadow=False)
    t = tube(path, .88, 30, caps=False)
    S.add(Mesh(t.v, t.i[:, ::-1], -t.n, t.uv), "cb_copper", shadow=False)
    S.add(lathe([(.88, 5.40), (1.45, 5.40), (1.47, 5.43), (1.47, 5.64), (1.44, 5.68), (1.12, 5.68)], 44).move((TX, 0, 0)), "cb_cast", shadow=False)
    S.add(W.facing(cyl(.86, .02, seg=30).move((TX, 6.98, -2.6), (90, 0, 0)), (TX, 6.6, 0)), "cb_glow", shadow=False)
    for k in range(10):
        u = math.radians(36 * k)
        B.add((TX + 1.29 * math.cos(u), 5.66, -1.29 * math.sin(u)), (0, 1, 0), .08)


def _back(S, B):
    """rich machine parts round and behind: the engine's side with covers, pipes, ribs and a warm glow. Free of everything behind the hatch window"""
    z = -2.45

    def pan(x0, x1, y0, y1, mat):
        S.add(box(x1 - x0, y1 - y0, .7, .06).move(((x0 + x1) / 2, y0, z - .35)), mat, shadow=False)
    pan(-15, -2.15, -4, 1.55, "cb_block2")
    pan(-15, -2.15, 1.62, 4.75, "cb_block")
    pan(-15, 15, 4.82, 10.55, "cb_block2")
    pan(-15, 15, 10.62, 22, "cb_block")
    pan(2.15, 15, -4, 4.75, "cb_block")
    pan(-2.1, 2.1, -4, .10, "cb_block2")
    for x0, x1, h, mat in ((-14.2, -2.4, 2.6, "cb_block"), (6.6, 14.5, 2.6, "cb_block2"), (-1.9, 2.0, 1.7, "cb_block")):      # cooling ribs low down
        S.add(many(box(.16, h, .42, .05), [((x, -1.9, z + .20), (0, 0, 0), 1) for x in np.arange(x0, x1, .58)]), mat, shadow=False)
    # long cylinder cover over everything, with studs and leads
    cov = W.rpoly([(-1.62, -.1), (-1.62, .25), (-1.40, .62), (-1.05, .95), (-.55, 1.18), (0, 1.25), (.55, 1.18), (1.05, .95), (1.40, .62), (1.62, .25), (1.62, -.1)], .12, 3)
    for x0, x1 in ((-14, -5.05), (-4.95, 2.9), (5.95, 14)):
        m = sheet(np.array([[(x, 8.0 + a, z + b) for a, b in cov] for x in np.linspace(x0, x1, 8)]))
        S.add(m.outward(((x0 + x1) / 2, 8.0, z - 2)), "cb_cast", shadow=False)
        for y in (6.18, 9.82):
            S.add(box(x1 - x0, .28, .32, .05).move(((x0 + x1) / 2, y - .14, z + .10)), "cb_cast", shadow=False)
            for x in np.arange(x0 + .4, x1, .82):
                B.add((x, y, z + .26), (0, 0, 1), .11)
        for x in np.arange(x0 + 1.1, x1 - .5, 1.64):
            S.add(box(.20, 2.3, .12, .04).move((x, 6.9, z + 1.16)), "cb_cast", shadow=False)
    for x in np.arange(-13.2, 14, 2.4):                           # high up: round lids and a row of thick pipes, for far cameras
        S.add(W.zlathe([(.86, 0), (.86, .16), (.78, .24), (.50, .28), (.46, .40), (0, .44)], 36).move((x, 12.1, z)), "cb_cast", shadow=False)
        for k in range(6):
            B.add((x + .68 * math.cos(k * math.pi / 3), 12.1 + .68 * math.sin(k * math.pi / 3), z + .24), (0, 0, 1), .09, "cb_brass_old")
        S.add(box(.26, 7, .36, .06).move((x + 1.2, 13.9, z + .1)), "cb_block2", shadow=False)
    for y, r, mat in ((10.75, .13, "cb_brass_old"), (13.55, .24, "cb_copper"), (14.2, .16, "cb_steel")):
        S.add(tube([(-15, y, z + .45), (0, y, z + .45), (15, y, z + .45)], r, 16), mat, shadow=False)
    for x in np.arange(-13, 2.4, 1.3):                            # sparking leads: brass sockets and black cables
        S.add(W.zlathe([(.20, 0), (.20, .16), (.14, .20), (.14, .42), (.08, .46), (0, .46)], 16).move((x, 5.55, z)), "cb_brass", shadow=False)
        S.add(tube(W.crv([(x, 5.55, z + .40), (x + .04, 5.54, z + .66), (x + .25, 5.58, z + .82), (x + .55, 5.66, z + .76), (x + .79, 5.58, z + .55), (x + .86, 5.36, z + .42), (x + .86, 5.20, z + .40)], 6), .075, 12), "cb_black", shadow=False)
        S.add(lathe([(.135, 0), (.135, .10), (.12, .13), (.105, .13), (.105, .19), (.05, .22)], 16).move((x + .86, 5.19, z + .40)), "cb_brass", shadow=False)      # the cable goes down into the conduit
    S.add(tube([(-15, 5.06, z + .40), (-6, 5.06, z + .40), (3.0, 5.06, z + .40)], .16, 14), "cb_brass_old", shadow=False)
    # left field: round covers and pipes
    S.add(W.zlathe([(1.42, 0), (1.42, .22), (1.34, .30), (1.02, .34), (.96, .46), (.52, .54), (.46, .70), (0, .74)], 56).move((-4.55, .45, z)), "cb_cast", shadow=False)
    for k in range(12):
        a = math.radians(30 * k + 15)
        B.add((-4.55 + 1.2 * math.cos(a), .45 + 1.2 * math.sin(a), z + .31), (0, 0, 1), .10)
    S.add(W.zlathe([(1.02, 0), (1.02, .16), (.94, .22), (.60, .26), (.55, .42), (0, .46)], 48).move((-7.6, 1.0, z)), "cb_brass_old", shadow=False)
    for k in range(9):
        a = math.radians(40 * k)
        B.add((-7.6 + .82 * math.cos(a), 1.0 + .82 * math.sin(a), z + .23), (0, 0, 1), .08)
    for y, r, mat in ((4.32, .20, "cb_copper"), (3.92, .11, "cb_steel"), (2.05, .15, "cb_copper")):
        S.add(tube([(-15, y, z + .30), (-9, y, z + .30), (-3.15, y, z + .30)], r, 18), mat, shadow=False)
        for x in (-12.4, -9.8, -6.4, -3.9):
            S.add(box(.24, 2 * r + .22, .16, .03, False).move((x, y, z + .10)), "cb_steel", shadow=False)
            S.add(W.xlathe([(r + .01, -.10), (r + .035, -.09), (r + .035, .09), (r + .01, .10)], 18).move((x, y, z + .30)), "cb_steel", shadow=False)
    S.add(tube(W.crv([(-3.2, 4.32, z + .30), (-2.88, 4.28, z + .30), (-2.78, 3.9, z + .30), (-2.78, 1.0, z + .30), (-2.78, -1.9, z + .30)], 8), .20, 18), "cb_copper", shadow=False)
    # right field: exhaust stacks, a warm fire behind louvres
    for x in (6.9, 8.7, 10.5):
        S.add(tube(W.crv([(x, 6.0, z + .1), (x, 5.4, z + .9), (x + .1, 4.3, z + 1.25), (x + .2, 3.1, z + 1.15), (x + .2, 2.2, z + .7), (x + .2, 1.5, z + .1)], 7), .52, 24), "cb_copper", shadow=False)
        for y, dx, dz, a in ((5.45, .02, .86, 35), (2.35, .2, .80, -22)):
            S.add(lathe([(.50, -.09), (.70, -.08), (.70, .08), (.50, .09)], 26).move((x + dx, y, z + dz), (a, 0, 0)), "cb_steel", shadow=False)
    S.add(box(1.5, 3.3, .10, .02).move((TX - .1, 1.0, z + .02)), "cb_glow", shadow=False)
    for y in np.arange(.95, 4.4, .30):
        S.add(box(1.9, .10, .34, .03, False).move((TX - .1, y, z + .16), (32, 0, 0)), "cb_block2", shadow=False)
    for x in (TX - 1.05, TX + .85):
        S.add(box(.22, 3.7, .40, .05).move((x, .8, z + .16)), "cb_block2", shadow=False)
        for y in (1.0, 2.0, 3.0, 4.2):
            B.add((x, y, z + .36), (0, 0, 1), .08, "cb_brass_old")
    for name, x, y, r, n, mat in (("gear1", -10.6, 3.5, .74, 20, "cb_brass"), ("gear2", -9.36, 4.0, .60, 16, "cb_steel")):      # two gear wheels that can turn
        S.node(name, (x, y, z + .55))
        a = np.arange(n * 4) * 2 * math.pi / (n * 4)
        rr = np.tile([r - .10, r, r, r - .10], n)
        S.add(yoke(np.c_[rr * np.cos(a), rr * np.sin(a)], .22, (0, 0, 0), .012), mat, node=name, shadow=False)
        S.add(W.zlathe([(.26, 0), (.26, .12), (.16, .14), (.16, .24), (0, .25)], 24).move((0, 0, .10)), "cb_steel", node=name, shadow=False)


def _deck(S, B):
    """what the machine stands on: a cast deck with raised pads, bolts, small pipes; big studs close to the lens at the lower edge"""
    y = -1.9
    S.add(box(30, .3, 22, .05).move((0, y - .62, 8.4)), "cb_block2", shadow=False)
    r = np.random.default_rng(31)                                 # cast plates side by side, with ribs, plugs and covers on them
    mats_ = ("cb_block", "cb_block2", "cb_floor", "cb_block")
    zs = (-2.5, -.3, 1.9, 3.5, 5.3, 7.4, 9.7, 12.2, 15.0, 18.4)
    for j in range(len(zs) - 1):
        x = -13.0 + .9 * (j % 2)
        while x < 13:
            w = float(r.choice([1.7, 2.2, 2.7]))
            S.add(box(w - .07, .42, zs[j + 1] - zs[j] - .07, .045).move((x + w / 2, y - .42 - .012 * int(r.integers(3)), (zs[j] + zs[j + 1]) / 2)), mats_[int(r.integers(4))], shadow=False)
            if zs[j] > 1.5:
                q = r.random()
                cx, cz = x + w / 2, (zs[j] + zs[j + 1]) / 2
                if q < .40:                                       # ribs
                    for k in range(4):
                        S.add(box(w * .66, .10, .10, .03).move((cx, y - .04, cz - .42 + .28 * k)), "cb_block2", shadow=False)
                elif q < .72:                                     # round cover with bolts
                    S.add(lathe([(.52, 0), (.52, .07), (.47, .10), (.30, .11), (.27, .17), (0, .19)], 32).move((cx, y - .03, cz)), "cb_cast" if r.random() < .6 else "cb_brass_old", shadow=False)
                    for k in range(6):
                        B.add((cx + .39 * math.cos(k * math.pi / 3), y + .07, cz + .39 * math.sin(k * math.pi / 3)), (0, 1, 0), .06)
                for ex in (x + .16, x + w - .16):
                    for ez in (zs[j] + .16, zs[j + 1] - .16):
                        B.add((ex, y - .02, ez), (0, 1, 0), .065, "cb_brass_old")
            x += w
    for x0, x1, z0, z1, mat in ((-3.0, 2.7, -1.2, 1.6, "cb_floor"), (3.0, 6.2, -1.6, 1.3, "cb_floor"), (-7.6, -3.4, -1.7, 2.4, "cb_block")):
        S.add(box(x1 - x0, .07, z1 - z0, .03).move(((x0 + x1) / 2, y, (z0 + z1) / 2)), mat, shadow=False)
        for x in (x0 + .22, x1 - .22):
            for z in (z0 + .22, z1 - .22):
                B.add((x, y + .07, z), (0, 1, 0), .10)
    S.add(lathe([(.95, 0), (.95, .10), (.80, .14), (.70, .20)], 40).move((TX, y + .07, -.1)), "cb_cast", shadow=False)
    for zz, r, mat in ((2.35, .13, "cb_copper"), (2.75, .09, "cb_brass_old")):      # pipes that run across in front
        S.add(tube(W.crv([(-14, y + .22, zz + .5), (-6, y + .22, zz + .1), (-2, y + .22, zz), (2.4, y + .22, zz), (4.2, y + .22, zz + .5), (6.4, y + .24, zz + .4), (14, y + .22, zz + .3)], 8), r, 14), mat, shadow=False)
        for x in (-4.6, -1.2, 1.9, 5.4):
            S.add(box(.20, .34, .30, .04).move((x, y, zz + (0 if abs(x) < 3 else .22))), "cb_steel", shadow=False)
    S.add(W.xlathe([(.12, -.30), (.24, -.28), (.24, -.05), (.20, -.04), (.20, .04), (.24, .05), (.24, .28), (.12, .30)], 6).flat().move((.25, y + .22, 2.35)), "cb_brass", shadow=False)
    for x, z, s in ((-2.15, 4.1, 1.0), (2.45, 3.9, 1.0), (-4.9, 4.6, 1.2), (5.9, 4.0, 1.1), (.2, 4.9, .8), (-8.6, 4.4, 1.2), (9.2, 4.6, 1.2)):      # large studs near the lens
        S.add(cyl(.62 * s, .07, .58 * s, 36).move((x, y, z)), "cb_mach", shadow=False)
        S.add(hexa(.48 * s, .30 * s, .22).move((x, y + .07, z), (0, 17 * x, 0)), "cb_steel", shadow=False)
        S.add(lathe([(.24 * s, 0), (.24 * s, .15 * s), (.20 * s, .19 * s), (0, .20 * s)], 24).move((x, y + .07 + .30 * s, z)), "cb_brass_old", shadow=False)
    for x in np.arange(-14, 14, 1.15):
        B.add((x, y, -1.95), (0, 1, 0), .09, "cb_brass_old")


def _shop(S):
    """far behind the hatch window: a warm workshop, soft and simple: a hanging lamp, shelves with tins, a bench"""
    z = -12.5
    S.add(box(34, 24, .4, .02).move((0, -7, z - .2)), "cb_plank", shadow=False)
    S.add(box(34, .4, 9, .02).move((0, -4.2, z + 4.4)), "cb_plank", shadow=False)
    r = np.random.default_rng(12)
    for y in (2.9, 5.9, -.4):
        S.add(box(20, .22, 1.3, .05).move((.5, y, z + .65)), "cb_plank", shadow=False)
        x = -9.0
        while x < 10:
            h, w = r.uniform(.8, 1.9), r.uniform(.32, .62)
            tin = f"cb_tin{int(r.integers(5))}"
            if r.random() < .55:
                S.add(cyl(w, h, seg=20).move((x + w, y + .22, z + .7)), tin, shadow=False)
                S.add(cyl(w * 1.05, .10, seg=20).move((x + w, y + .22 + h, z + .7)), "cb_steel", shadow=False)
            else:
                S.add(lathe([(w, 0), (w, h * .6), (w * .35, h * .85), (w * .35, h * 1.08), (0, h * 1.08)], 18).move((x + w, y + .22, z + .7)), tin, shadow=False)
            x += 2 * w + r.uniform(.08, .5)
    lx, ly, lz, q = 1.70, 3.62, -8.6, .62                         # the lamp hangs where one sees it through the window from the front
    S.add(tube([(lx, 16, lz), (lx, 10, lz), (lx, ly + 1.1 * q, lz)], .035, 8), "cb_black", shadow=False)
    S.add(lathe([(1.35, 0), (1.38, .03), (.62, .72), (.24, .92), (.22, 1.15), (0, 1.15)], 40).move((lx, ly, lz), scale=q), "cb_shade", shadow=False)
    S.add(W.facing(lathe([(0, .86), (.58, .70), (1.33, .02)], 40), (0, -30, 0)).move((lx, ly, lz), scale=q), "cb_bulb", shadow=False)
    S.add(sphere(.42, 22, 14).move((lx, ly + .10 * q, lz), scale=q), "cb_bulb", shadow=False)
    S.add(box(12, .35, 2.2, .06).move((-1.5, -2.4, z + 2.4)), "cb_plank", shadow=False)


def _light(S):
    """the beam through the hatch window, the net of light on the walls under the fuel's surface, lamps"""
    px, py, pr = PORT
    q = sq(1.0, 3.2, 40)
    q = np.vstack([q, q[:1]])
    q0 = np.c_[px + .90 * pr * q[:, 0], py + .90 * pr * q[:, 1], np.full(41, Z0 + .1)]
    q1 = np.c_[px + 1.08 * pr * q[:, 0], py + 1.08 * pr * q[:, 1], np.full(41, Z0 + .1)] + [-.95, -1.75, 2.35]
    m = sheet(np.array([q0, q1]))
    m.uv = np.stack([np.tile(np.abs(np.linspace(-1, 1, 41)) * .5, 2), np.repeat([1.0, .0], 41)], 1)
    S.node("beam", (0, 0, 0))
    S.add(m, "cb_beam", node="beam", shadow=False)
    S.node("light_net", (0, 0, 0))
    V = np.array([[(x, y * LEVEL, Z0 + .012) for x in (X0 + .22, X1 - .22)] for y in (.10, .97)])
    S.add(W.facing(sheet(V), (0, 1, 9)), "cb_net", node="light_net", shadow=False)
    V = np.array([[(x, .012, z) for x in (X0 + .34, X1 - .34)] for z in (Z0 + .25, Z1 - .06)])
    f = W.facing(sheet(V), (0, 9, 0))
    f.uv = f.v[:, [0, 2]]
    S.add(f, "cb_net", node="light_net", shadow=False)
    L = ("indoor", "shop", "tent", "salt", "night", "dusk")
    S.lamp((-.3, 3.5, 2.6), "#ffe9c8", 4.6, 9, L)                 # into the tank from the front
    S.lamp((px + .6, 4.4, -5.6), "#ffbf70", 26.0, 14, L)          # the workshop behind the window
    S.lamp((TX - .3, 5.5, 3.0), "#ffd29a", 9.0, 9, L)            # the throat; so high that its mirror image on the wall is out of the picture
    S.lamp((TX, 6.0, -.9), "#ff9040", 9.0, 6, L)                  # glow from the engine
    S.lamp((-5.6, 5.6, 3.4), "#ffe6c0", 4.0, 9, L)                # pipe and union
    S.lamp((-.6, -1.55, 4.2), "#ffcf98", 3.8, 7, L)               # under the tank; so low that the tank's red rim does not mirror it (it made a pale round spot there)


# ---------------------------------------------------------------- the fuel
def _put(S, name, meshes, on=False):
    S.node(name, (0, 0, 0), scale=1 if on else .001)
    for m, mt in (meshes if isinstance(meshes, list) else [(meshes, "cb_fuel")]):
        S.add(m, mt, node=name, shadow=False)


def _book():
    """the fluid pictures of enginefuel.npz, unpacked: places in 2 mm steps, neighbours stored as differences, one packed block for each kind of number"""
    import json
    import lzma
    f = os.path.join(HERE, "enginefuel.npz")
    if not os.path.exists(f):
        return {}
    q, Z, D = np.load(f), {}, {}
    for t in "ivntbd":
        b = lzma.decompress(q[t].tobytes())
        h = len(b) // 2
        w = np.empty(2 * h, np.uint8)
        w[::2], w[1::2] = np.frombuffer(b[:h], np.uint8), np.frombuffer(b[h:], np.uint8)
        Z[t] = [w.view("<i2"), 0]
    wide, unit = dict(i=3, v=3, n=3, t=2, b=6, d=6), dict(v=1 / 500, n=8, t=65535 / 63, b=1 / 2000, d=1 / 2000)
    for name, *many_ in json.loads(str(q["names"])):
        for t, n in zip("ivntbd", many_):
            if n:
                a, p = Z[t]
                x = a[p:p + n * wide[t]].astype(np.int32)
                Z[t][1] = p + n * wide[t]
                D[f"{name}|{t}"] = np.cumsum(x).reshape(n, 3) if t == "i" else np.cumsum(x.reshape(wide[t], n), 1).T * unit[t]
    return D


def _fuel(S):
    """all fuel: the flip-book from enginefuel.npz and the columns in pipe and tube. Hidden = scale .001"""
    D = _book()
    if D:
        for k in sorted({q.rsplit("|", 1)[0] for q in D if "|" in q}):
            _put(S, k, Mesh(D[k + "|v"].astype(float), D[k + "|i"].astype(np.int64), D[k + "|n"].astype(float) / 127, D[k + "|t"].astype(float) / 65535), on=k == "fuel_calm_00")
            for tag, mat in (("|b", "cb_bub"), ("|d", "cb_drop")):      # bubbles and loose drops: x, y, z, three radii
                if k + tag in D and len(D[k + tag]):
                    b = D[k + tag].astype(float)
                    r = b[:, 3:6].max(1)                          # the larger, the finer: the outline is never more than half a point off a true circle
                    for lo, hi, f_ in ((.060, 9, (16, 4)), (.036, .060, (14, 3)), (.022, .036, (10, 3)), (0, .022, (8, 2))):
                        q = (r > lo) & (r <= hi)
                        if q.any():
                            S.scatter(cap(*f_), mat, b[q, :3], scale=b[q, 3:6], node=k, shadow=False)
    _columns(S)
    _sprays(S)


def _level_in_pipe(x0, x1, r, h, seed=0, n=26, wob=.012):
    """fuel that fills a level round pipe (axis x) up to h (from -r to r): skin with a flat, faintly wavy top"""
    V, U = [], []
    for x in np.linspace(x0, x1, n):
        hh = h + wob * math.sin(x * 5.1 + seed) + wob * .6 * math.sin(x * 11.3 + 2 * seed)
        a0 = math.asin(max(-1, min(1, hh / r)))
        a = np.linspace(a0, -math.pi - a0, 22)
        ring = np.c_[r * np.cos(a), r * np.sin(a)]
        w = np.linspace(ring[-1, 0], ring[0, 0], 9)[1:-1]
        q = np.vstack([ring, np.c_[w, np.full(7, hh)], ring[:1]])
        V.append(np.c_[np.full(len(q), x), q[:, 1], q[:, 0]])
        U.append(hh - q[:, 1])
    m = sheet(np.array(V)).outward(((x0 + x1) / 2, h - .2 * r, 0))
    m.uv = fuv(.0, np.array(U).ravel() * 1.2)
    return m


def _columns(S):
    """fuel in the glass pipe, in the tap and in the outlet tube"""
    y, r = PIPE_Y, .425
    c = along_x(lathe([(r, -6.62), (r, -4.22)], 36)).move((0, y, 0))
    c.uv = fuv(0, np.abs(c.v[:, 1] - (y + r)) * .55 + .10)
    g = np.random.default_rng(2)
    bub = [(put(cap(18, 5), (x, y + .40 * math.sin(a), .40 * math.cos(a)), s), "cb_bub") for x, a, s in zip(g.uniform(-6.3, -4.5, 9), g.uniform(-.2, 1.1, 9), g.uniform(.018, .045, 9))]
    _put(S, "pipe_full", [(c, "cb_fuel")] + bub, on=True)
    _put(S, "pipe_thin", _level_in_pipe(-6.62, -4.22, r, -.27).move((0, y, 0)))
    # inside the open tap, behind the needle: there whenever the pipe is full
    p = [(0, SEAT - .02), (MOUTH_R - .012, SEAT - .02), (MOUTH_R - .012, SEAT - .075), (.345, SEAT - .24), (.345, -2.34), (0, -2.34)]
    m = along_x(half(p[::-1], 24)).outward((-2.15, 0, -.1)).move((0, y, 0))
    k = along_x(cutface(p)).move((0, y, -.02))
    for q in (m, k):
        q.uv = fuv(0, np.abs(q.v[:, 1] - (y + .36)) * .8 + .1)
    _put(S, "tap_full", [(m, "cb_fuel"), (k, "cb_fuel")], on=True)
    _pipe(S)


BEADS = ((1.24, -.5, .034, 0), (1.02, .45, .026, 1), (.78, -.15, .040, 0), (.52, .75, .024, 1), (.30, -.8, .030, 0), (-.18, .25, .042, 1), (-.36, -.55, .026, 0), (-.52, .7, .034, 1), (.92, -1.0, .018, 1), (.64, .1, .017, 0), (-.06, -.35, .016, 0), (.44, .3, .015, 1))      # height, round the glass, size, group


def _pipe(S):
    """the outlet tube: full; a gap opens and widens (out_break); running gaps; the last blobs shrink on their way into the nozzle (out_end); empty with creeping beads; a front of new fuel (out_fill)"""
    P = W.dense(W.crv(TUBE, 7), .045)
    P3 = np.c_[P, np.zeros(len(P))]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    E = L[-1]
    spot = lambda s: np.array([np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1]), 0.0])

    def piece(s0, s1, e0=.155, e1=.155, k=1.0, n=20):
        """a length of fuel in the glass from s0 to s1 with round ends, thinner by k"""
        s0, s1 = max(s0, 0.0), min(s1, E)
        e0, e1 = (e if 0 < q < E else 0 for e, q in ((e0, s0), (e1, s1)))
        w = s1 - s0
        if w < .02:
            return None
        if e0 + e1 > w * .98:
            e0, e1 = (e * w * .98 / (e0 + e1) for e in (e0, e1))
        c = 1 - np.cos(np.linspace(0, math.pi / 2, 5))
        m = np.linspace(s0 + e0, s1 - e1, max(2, int((w - e0 - e1) / .085) + 1))
        s = np.unique(np.round(np.r_[s0 + e0 * c, m, s1 - e1 * c], 5))
        d = np.maximum((s0 + e0 - s) / max(e0, 1e-6), (s - s1 + e1) / max(e1, 1e-6)).clip(0, 1)
        rr = TUBE_R * k * np.sqrt(np.clip(1 - d ** 2, .0004, 1))
        m = tube(np.stack([np.interp(s, L, P3[:, a]) for a in range(3)], 1), rr, n, caps=False)
        m.uv = fuv(0, .30 + .16 * (1 + np.cos(np.tile(np.linspace(0, 2 * math.pi, n + 1), len(s)))))
        return m

    def drop_at(s, q, up=0.0):
        x, y, _ = spot(s)
        return (cap(10, 3).move((x, y - (.10 if 1.9 < x < 4.0 else 0) + up, .07), scale=q), "cb_drop_in")

    def beads(grow, creep=0.0, over=-9.0, group=None, fine=(12, 3)):
        """what clings to the inside of the glass; creep = seconds of creeping; over = only what is higher than this"""
        o, g = [], np.random.default_rng(12)
        for y, a, q, j in BEADS:
            at = np.array([TX + .175 * math.sin(a), y + creep * CREEP["bead_b" if j else "bead_a"], .175 * math.cos(a)])
            tail = g.normal(0, .003, 4)
            if at[1] < over or (group is not None and j != group) or grow * q < .004:
                continue
            o.append((cap(*fine).move(at, scale=(q * grow, q * 1.35 * grow, q * .8 * grow)), "cb_drop_in"))
            if q > .031:
                for i in range(1, 5):                             # a thin tail below: they creep upwards
                    o.append((cap(8, 2).move(at + [tail[i - 1], -q * (1.2 + 1.1 * i), 0], scale=q * (.36 - .06 * i) * grow), "cb_drop_in"))
        return o

    def rests(grow, right=0.0):
        """flat rests along the top of the lying part and a few drops"""
        o = [(cap(18, 3).move((x, -1.08 + .128, .03), scale=(w * grow, .018 * grow, .075 * grow)), "cb_drop_in") for x, w in ((2.12, .15), (3.12, .24), (3.80, .13)) if x > right]
        return o + [(cap(10, 3).move((x, -1.08 - .10, .13), scale=(.03 * grow, .022 * grow, .02 * grow)), "cb_drop_in") for x in (2.05, 2.92, 3.22, 3.74) if x > right]
    _put(S, "out_full", piece(0, E), on=True)
    pit, SL = E / round(E / .92), .44                             # from slug to slug, length of a slug; everything runs a tenth of a pitch per picture
    ok = lambda ps: [(m, q) for m, q in ps if m is not None]
    for f in range(10):
        w = pit - SL                                              # the gaps, first as thin slits that widen
        w = w * (((f + 1) / 11) ** 1.4)
        ps = []
        for j in range(-2, int(E / pit) + 2):
            c = (j + f / 10) * pit + SL / 2
            e = .155 * min(1, w / .30)
            ps.append((piece(c - (pit - w) / 2, c + (pit - w) / 2, e, e), "cb_fuel"))
            if w > .30 and 0 < c + pit / 2 < E:
                ps.append(drop_at(c + pit / 2, .035 * (w - .30) / (pit - SL - .30)))
        _put(S, f"out_break_{f:02d}", ok(ps))
        ps = []
        for j in range(-1, int(E / pit) + 1):
            a = (j + f / 10) * pit
            ps.append((piece(a, a + SL), "cb_fuel"))
            if 0 < a + SL / 2 + pit / 2 < E:
                ps.append(drop_at(a + SL / 2 + pit / 2, .035))
        _put(S, f"out_gaps_{f:02d}", ok(ps))
    for f in range(27):                                           # nothing comes after them from the tank
        t = (f + 1) / 27
        k, ps = max(0.0, 1 - t ** 1.7) ** .55, []
        for j in range(0, int(E / pit) + 1):
            c = (j + f / 10) * pit + SL / 2
            w = SL * (1 - .62 * t) * (.35 + .65 * k)
            if c - w / 2 < E and k > .12:
                ps.append((piece(c - w / 2, c + w / 2, .155 * k, .155 * k, k, 16), "cb_fuel"))
            for i, q in enumerate((.035, .024, .018)):            # they lose drops behind them
                a = c - SL / 2 - .10 - .12 * i * t
                if 0 < a < E and (i == 0 or t > .25) and q * (1 - t ** 3) > .004:
                    ps.append(drop_at(a, q * (1 - t ** 3)))
        g = float(np.clip((t - .25) / .6, 0, 1))
        _put(S, f"out_end_{f:02d}", ok(ps) + (beads(g) + rests(g) if g > .1 else []))
    _put(S, "out_empty", rests(1.0))
    _put(S, "bead_a", beads(1.0, group=0, fine=(18, 5)))
    _put(S, "bead_b", beads(1.0, group=1, fine=(18, 5)))
    for f in range(18):                                           # new fuel from the tank to the nozzle
        a = .22 + (E - .22) * ((f + 1) / 18) ** 1.12
        x, y, _ = spot(a)
        ps = [(piece(0, a, 0, .155), "cb_fuel")]
        for i, (back, q) in enumerate(((.30, .060), (.52, .038), (.95, .052), (1.35, .030))):      # bubbles that it carries along
            if a - back > .15:
                ps.append((put(cap(16, 4), spot(a - back) + [.05 * math.sin(3 * i), .05 * math.cos(2 * i), .10], q), "cb_bub"))
        up = y if x > TX - .02 else -9.0
        ps += (rests(1.0, x) if x < 3.9 and y < -.5 else []) + beads(1.0, 3.0, up + .02)
        _put(S, f"out_fill_{f:02d}", ps)


def _sprays(S):
    """what comes out of the nozzle: spray_good (a neat fine cone), spray_weak (a few lost drops)"""
    g = np.random.default_rng(21)
    drop = by_side(lathe([(0, -1.0), (.80, -.55), (1.0, .05), (.45, .95), (0, 1.75)], 8))
    N, n = 6, 230
    ang, sp, ph, sz = g.uniform(0, 2 * math.pi, n), np.sqrt(g.uniform(0, 1, n)), g.uniform(0, 1, n), g.uniform(.010, .027, n)
    for f in range(N):
        name = f"spray_good_{f:02d}"
        u = (ph + f / N) % 1
        r = (.02 + .42 * u ** .8) * sp
        P = np.c_[TX + r * np.cos(ang), NOZ + .02 + 1.62 * u ** 1.1, -r * np.sin(ang) * .9]
        s = sz * (1.1 - .55 * u) * np.clip((1 - u) / .12, .15, 1)
        S.node(name, (0, 0, 0), scale=1 if f == 0 else .001)
        S.scatter(drop, "cb_drop", P, up=np.c_[np.cos(ang) * sp * .28, np.ones(n), -np.sin(ang) * sp * .28], scale=np.c_[s, s * 1.7, s], node=name, shadow=False)
        for a, b in ((.46, 1.75), (.27, 1.35)):
            t = np.linspace(0, 1, 7)
            m = lathe(np.c_[.06 + (a - .06) * t ** .8, b * t], 26)
            m.uv = np.c_[m.v[:, 0], m.v[:, 1] / b * .98 + .01]
            S.add(m.move((TX, NOZ, 0)), "cb_mist", node=name, shadow=False)
    small = by_side(lathe([(0, -1.0), (.95, -.25), (.70, .65), (0, 1.75)], 6))
    for f in range(11):                                           # the cone comes to its end: no new drops from below, the last ones fly on
        name = f"spray_fade_{f:02d}"
        S.node(name, (0, 0, 0), scale=.001)
        u = ph + f / 12
        k = (u < 1) & (u > f / 12)
        r = (.02 + .42 * u ** .8) * sp
        P = np.c_[TX + r * np.cos(ang), NOZ + .02 + 1.62 * u ** 1.1, -r * np.sin(ang) * .9]
        s = sz * (1.1 - .55 * u) * np.clip((1 - u) / .12, .15, 1)
        S.scatter(small, "cb_drop", P[k], up=np.c_[np.cos(ang) * sp * .28, np.ones(n), -np.sin(ang) * sp * .28][k], scale=np.c_[s, s * 1.7, s][k], node=name, shadow=False)
        for a, b in ((.46, 1.75), (.27, 1.35)):
            t = np.linspace(f / 12, 1, 7)
            m = lathe(np.c_[.06 + (a - .06) * t ** .8, b * t], 26)
            m.uv = np.c_[m.v[:, 0], (m.v[:, 1] / b - f / 12) / (1 - f / 12) * .98 + .01]
            S.add(m.move((TX, NOZ, 0)), "cb_mist", node=name, shadow=False)
    fly = by_side(lathe([(0, -1.62), (.22, -1.42), (.62, -.92), (.92, -.42), (1.0, .0), (.84, .50), (.46, .86), (0, 1.0)], 11))      # a drop on its way up, its tail below
    # lost drops: in the dive nothing pulls them back, they fly on up and out past the flap. Seven in half a second, then the same again
    EV = [(.02, 3.1, .42, .20, .046), (.09, 2.8, -.88, .10, .034), (.15, 3.4, .30, -.10, .028), (.22, 2.9, .50, .30, .050), (.30, 3.3, -.95, .25, .030), (.36, 3.0, .36, .05, .040), (.44, 3.2, .56, .22, .026)]      # born, up, right, front, size

    def lost(now, last=1e9):
        P, U, Q = [], [], []
        for tb, v, vx, vz, q in EV:
            for m in range(0, 4):
                age, born = now - tb + .5 * m, tb - .5 * m
                if age <= 0 or born >= last:
                    continue
                y = NOZ + .03 + v * age * (1 - .06 * age)
                k = min(1, age / .05) * float(np.clip((5.5 - y) / .5, 0, 1))
                if k > .05:
                    w = .13 * math.sin(30 * age + 9 * tb)
                    P.append((TX + .02 + vx * age, y, .04 + vz * age)), U.append((vx, v, vz)), Q.append((q * k * (1 - w), q * k * (1.05 + w), q * k * (1 - w)))
        return P, U, Q

    def tip(name, w, h):
        S.add(put(cap(20, 5), (TX, NOZ + .01, 0), (w, h, w)), "cb_drop", node=name, shadow=False)      # a bead at the nozzle's mouth
    for f in range(15):
        name = f"spray_weak_{f:02d}"
        S.node(name, (0, 0, 0), scale=.001)
        P, U, Q = lost(f / 30)
        S.scatter(fly, "cb_drop", P, up=U, scale=np.array(Q), node=name, shadow=False)
        tip(name, .085, .055 + .02 * math.sin(2 * math.pi * f / 15))
    for f in range(32):                                           # no new ones; those in the air fly on
        name = f"spray_end_{f:02d}"
        S.node(name, (0, 0, 0), scale=.001)
        P, U, Q = lost(f / 30, 0.0)
        if len(P):
            S.scatter(fly, "cb_drop", P, up=U, scale=np.array(Q), node=name, shadow=False)
        if f < 5:
            tip(name, .085, .055)
    # the very last drop: it swells on the tip, stretches upwards, lets go and drifts up out of the picture, wobbling; a flat bead stays
    for f in range(LAST_N):
        name = f"last_drop_{f:02d}"
        S.node(name, (0, 0, 0), scale=.001)
        g = lambda a, b: float(np.clip((f - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((f - a) / (b - a), 0, 1)))
        if f < 18:                                                # one piece with the nozzle: foot, neck, ball
            q = .056 + .036 * g(0, 10)
            yc = .012 + .055 * g(0, 10) + .16 * g(8, 18) + .06 * g(14, 18)
            neck = .085 - .068 * g(8, 18)
            foot = .100 - .020 * g(7, 17)
            y = np.linspace(-.012, yc + q, 30)
            top = np.sqrt(np.clip(q ** 2 - (y - yc) ** 2, 0, None))
            low = np.where(y < yc, neck + (foot - neck) * np.exp(-(np.maximum(y, 0) / .035) ** 2), 0)
            r = np.maximum(top, low)
            r[-1], r[0] = 0, foot
            r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
            S.add(by_side(lathe(np.c_[r, y], 20)).move((TX, NOZ, 0)), "cb_drop", node=name, shadow=False)
        else:
            t = (f - 18) / 30.0
            tip(name, .080 - .012 * g(18, 24), .034 - .010 * g(18, 24) + .010 * math.cos(30 * t) * math.exp(-7 * t))      # the rest springs back
            if f < LAST_N - 1:
                k = 1 + .34 * math.cos(17 * t) * math.exp(-2.6 * t)      # long, flat, long: it wobbles itself round, and passes the flap on its right side
                q = .078
                S.scatter(cap(24, 6), "cb_drop", [(TX + .045 * math.sin(3.4 * t) + .24 * t * t, NOZ + .30 + .70 * t + 1.55 * t * t, .06 * t)], scale=np.array([[q / math.sqrt(k), q * k, q / math.sqrt(k)]]), node=name, shadow=False)


# ---------------------------------------------------------------- the place
THIMBLE_IN = dict(pos=[-4.02, PIPE_Y, 0], rot=[0, 0, -90])        # in its seat: the hole looks to the tank
THIMBLE_OUT = dict(pos=[-4.30, 4.25, 1.05], rot=[24, 0, -66])     # held up in front of and above the open union
THIMBLE_OVER = dict(pos=[-4.10, 3.92, .10], rot=[0, 0, -90])      # straight above its seat, turned right
CAP_ON, CAP_OFF = [-3.59, PIPE_Y, 0], [-3.30, PIPE_Y + 2.45, -.75]


def engineinside(S):
    """the whole cutaway carburettor. See WA/notes/carb.md for the moving parts and the table of fuel pictures"""
    S.room = [-11, 9, -1.75, 8.5, -1.3, 19]
    mats(S)
    for q in ("indoor", "shop"):
        looks.dome(S, q)
    B = Bolts()
    _shop(S)
    _back(S, B)
    _deck(S, B)
    _tank(S, B)
    _tap(S, B)
    _float(S, B)
    _feed(S, B)
    _throat(S, B)
    B.put(S)
    thimble(S, (0, -60, 0), (0, 0, -90), .90, "thimble")
    _light(S)
    _fuel(S)
    _outlet(S)
    S.spot("tank", (0, 0, 0))
    S.spot("window", (PORT[0], PORT[1], -3.2))
