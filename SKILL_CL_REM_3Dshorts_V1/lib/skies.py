"""Things that stand in the sky or hang in the air: moon, sun, clouds, a sea of clouds, birds, smoke, rainbow, northern light, lightning, light shafts, fog, planets, stars.

The light itself (sun, haze, colour of the sky) belongs to a look; the looks of this pack are in index_skies.py.
az = compass angle in degrees (0 straight ahead towards -z, 90 right, 180 behind the usual camera), el = degrees above the horizon: the same meaning as the sun of a look.
Sky things stand 380 m away, just inside the painted dome (420 m). Glowing things add light, so they show best against a dark or deep blue sky and never hide what is behind them.
Clouds, smoke and fog are soft see-through cards: solid things hide them, but the drawn people are always painted over them.
"""
import math
import cv2
import numpy as np
import tex as T
from kit import Mesh, box, lathe, lines, many, sheet, sphere, trs, tube

FAR = 380.0


def mats(S):
    """nothing is shared here: every thing makes its own sk_ materials, named after its settings, so two moons can differ"""
    return


# ---------------------------------------------------------------- helpers
def way(az, el):
    """the direction (x, y, z) of a compass angle and a height angle"""
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)])


def _hang(S, node, az, el, R=FAR, scale=1.0):
    """a node far out in the sky that faces the middle of the place"""
    S.node(node, [float(q) for q in way(az, el) * R], (el, -az, 0), scale=scale)
    return node


def _quad(w, h, k=1, dx=0.0, dy=0.0, dz=0.0):
    """a flat upright sheet that faces +z, its picture running once over it"""
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, k + 1), np.linspace(-h / 2, h / 2, k + 1))
    m = sheet(np.stack([x + dx, y + dy, np.full_like(x, dz)], 2))
    m.uv = np.stack([(x / w + .5).ravel(), (y / h + .5).ravel()], 1)
    return m


def _n3(p, cell, seed=0, oct=4):
    """smooth noise 0..1 in space, for pictures that wrap round a ball; p = n x n x 3, a ball of radius 1 filling the picture. Coarse waves are worked out on a coarse grid"""
    vol = np.random.default_rng(seed).random(32768).astype(np.float32)
    n, out, amp, tot = p.shape[0], 0.0, 1.0, 0.0
    for k in range(oct):
        g = int(np.clip(cell * n / 14, 1, 24))
        c = p[::g, ::g].astype(np.float32) / cell + 7.3 * (k + 1)
        i = np.floor(c)
        f = c - i
        f = f * f * (3 - 2 * f)
        i = i.astype(np.int32)
        a, b = [(i[..., q] & 31) << (5 * q) for q in range(3)], [((i[..., q] + 1) & 31) << (5 * q) for q in range(3)]
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
        r = [vol[y + z + a[0]] * (1 - fx) + vol[y + z + b[0]] * fx for z in (a[2], b[2]) for y in (a[1], b[1])]
        v = (r[0] * (1 - fy) + r[1] * fy) * (1 - fz) + (r[2] * (1 - fy) + r[3] * fy) * fz
        if g > 1:
            v = cv2.resize(cv2.copyMakeBorder(v, 0, 1, 0, 1, cv2.BORDER_REPLICATE), None, fx=g, fy=g, interpolation=cv2.INTER_CUBIC)[:n, :p.shape[1]]
        out, tot, amp, cell = out + amp * v, tot + amp, amp * .5, cell * .5
    return np.clip((out / tot - .5) * 1.55 + .5, 0, 1)


def _st(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _out(x, a=None, seed=9):
    """0..255 colours to a stored picture with a little grain, so that soft glows never show steps; always four channels, which keeps the picture as painted"""
    r = np.random.default_rng(seed)
    h, w = x.shape[:2]
    x = x + r.uniform(-.7, .7, (h, w, 1)) * (x.max(2, keepdims=True) > .4)
    return np.dstack([T.done(x), np.full((h, w), 255, np.uint8) if a is None else T.done(a * 255)])


def _c(h, k=1.0):
    return "#%02x%02x%02x" % tuple(int(np.clip(q * k, 0, 255)) for q in T.rgb(h))


def _mx(a, b, t):
    return "#%02x%02x%02x" % tuple(int(round(q)) for q in T.rgb(a) * (1 - t) + T.rgb(b) * t)


def _tag(*q):
    """short name part from settings"""
    return "_".join(str(v).replace("#", "").replace(".", "").replace("-", "m") for v in q)


# ---------------------------------------------------------------- moon and sun
def _ball(n, edge=.985):
    """a ball seen from the front: grid -1..1, its surface points (x right, y up, z to the viewer), soft coverage"""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (x + .5) / n * 2 - 1, 1 - (y + .5) / n * 2
    d = np.hypot(x, y)
    q = np.minimum(d / edge, 1)
    z = np.sqrt(np.maximum(1 - q * q, 0))
    k = np.where(d > edge, edge / np.maximum(d, 1e-6), 1) / edge
    return d, np.stack([x * k, y * k, z], 2).astype(np.float32), _st(edge + .006, edge - .010, d)


def _pits(p, m, seed, deep, big=.085, rays=0, face=False):
    """craters all over a ball, as a change of brightness: walls lit from the upper left, darker floors, and light rays thrown out of the `rays` youngest"""
    r = np.random.default_rng(seed + 77)
    h = np.zeros(p.shape[:2], np.float32)
    for k in range(m):
        c = r.normal(0, 1, 3)
        if face:
            c[2] = abs(c[2])
        c /= np.linalg.norm(c)
        R = .008 + big * r.random() ** 4.6 if k >= rays else r.uniform(.018, .034)
        c = c.astype(np.float32)
        dot = p @ c
        q = dot > math.cos(1.9 * R)
        if q.any():
            v = p[q] - c
            side = (-v[:, 0] * .70 + v[:, 1] * .71) / (np.linalg.norm(v, axis=1) + 1e-6)
            b, soft = np.arccos(np.minimum(dot[q], 1)) / R, .6 + .4 * r.random()
            h[q] += deep * soft * (side * (.42 * np.exp(-((b - 1.24) / .22) ** 2) - 1.35 * np.exp(-((b - .80) / .17) ** 2)) + .20 * np.exp(-((b - 1) / .13) ** 2) - .20 * np.exp(-(b / .72) ** 4))
        if k < rays:
            v, a = p - c, np.arccos(np.clip(dot, -1, 1)) / R
            an = np.arctan2(v[..., 1] * c[2], v[..., 0])
            ray = np.clip(.5 * np.sin(an * 9 + k) + .5 * np.sin(an * 14 + 2.3 * k) + .25 * np.sin(an * 31 + k), 0, 1) ** 1.3
            h += deep * (ray * np.exp(-a / 6.5) * .85 + np.exp(-(a / 1.9) ** 2) * .55) * (a > .75)
    return h


def tex_moon(n=1024, phase=1.0, light="#fff3d6", sea="#968e9e", seed=3):
    """the face of a moon: cream highlands, grey seas, craters with bright rims and rays; phase 0..1 = how much of it is lit"""
    d, p, cov = _ball(n)
    w = p + .5 * (np.stack([_n3(p, .7, seed + k, 3) for k in (1, 2, 3)], 2) - .5)
    f = _n3(w, .80, seed + 5, 5)
    s = _st(.53, .67, f - .08 * p[..., 0] + .05 * p[..., 1]) * (.60 + .40 * _n3(p, .22, seed + 6, 3))
    fine = _n3(p, .16, seed + 7, 4)
    x = T.rgb(light) * (.86 + .20 * fine)[..., None]
    x = x * (1 - s[..., None]) + T.rgb(sea) * (.90 + .22 * fine)[..., None] * s[..., None]
    x = x * (1 + _pits(p, 420, seed, .34, .10, 5, True))[..., None]
    ph = math.pi * (1 - min(1.0, max(.0, phase)))
    lit = p @ np.array([math.sin(ph), 0, math.cos(ph)], np.float32)
    k = _st(-.03, .34, lit + .05 * (fine - .5)) * (.80 + .20 * np.clip(p[..., 2], 0, 1) ** .5) if phase < .995 else .82 + .18 * p[..., 2] ** .5
    x = x * (np.maximum(k, .0) + .10 * (phase < .995))[..., None] ** .8
    return _out(x * cov[..., None])


def tex_halo(n=512, core=.10, soft=2.2, ring=0.0):
    """a round glow that fades out to nothing at the edge: bright middle of the size `core`, optional faint ring"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    d = np.hypot(x, y)
    g = .62 * np.exp(-(np.maximum(d - core, 0) / .12)) + .38 * np.exp(-(np.maximum(d - core, 0) / .34) ** 1.2)
    g = g * np.clip((1 - d) / .5, 0, 1) ** soft
    if ring:
        g = g + ring * np.exp(-((d - .60) / .035) ** 2)
    return _out((np.clip(g, 0, 1) * 255)[..., None] * np.ones(3))


def moon(S, az=30, el=28, size=9.0, phase=1.0, node="moon", glow=True, color="#fff3d6", tilt=-18):
    """a big moon with grey seas and craters and a soft halo. size = radius in metres at 380 m (9 = about five times the real one); phase: 1 full, .5 half, .15 thin crescent (lit on the right; tilt=180 turns it round);
    glow=False leaves the halo out. The defaults hang it exactly where the light of the look moonlit_night comes from. Node `moon`: move, rot z, scale; hide it with scale .001"""
    ph = round(float(phase), 2)
    S.mat("sk_moon_" + _tag(ph, color), "#e9e4dc", T.get(S.texdir, "sk_moon_" + _tag(ph, color), tex_moon, 1024, ph, color), 1.0, kind="glow")
    _hang(S, node, az, el)
    S.add(_quad(2 * size, 2 * size), "sk_moon_" + _tag(ph, color), rot=(0, 0, tilt), node=node, shadow=False)
    if glow:
        S.mat("sk_moonhalo", "#7f9ce8", T.get(S.texdir, "sk_halo", tex_halo), 1.0, kind="glow", alpha=.20 + .26 * ph)
        S.add(_quad(13 * size, 13 * size, dz=-1.5), "sk_moonhalo", node=node, shadow=False)
    return {"az": az, "el": el, "radius": size, "light_from": [round(float(q), 4) for q in way(az, el)]}


def tex_sun(n=512):
    """the sun's own disc: nearly flat, a soft edge, a little darker at the limb"""
    d, p, cov = _ball(n, .90)
    k = (.86 + .14 * p[..., 2]) * _st(.93, .86, d) + .25 * np.exp(-(np.maximum(d - .88, 0) / .05)) * _st(1.0, .94, d)
    return _out((np.clip(k, 0, 1) * 255)[..., None] * np.ones(3))


def sun_disc(S, az=108, el=12, size=7, node="sun", color="#fff2c0"):
    """a visible sun with a wide soft bloom. size = radius in metres at 380 m. Give it the angles of the look's sun: golden (108, 12), sunset (52, 13), dusk (-58, 9), dawn (-74, 9), mist (24, 17), dusty (32, 27).
    Node `sun`: let it sink with pos y (and x, z), grow or redden it by building it in another colour"""
    t = _tag(color)
    S.mat("sk_sun_" + t, color, T.get(S.texdir, "sk_sundisc", tex_sun), 1.0, kind="glow")
    S.mat("sk_sunbloom_" + t, color, T.get(S.texdir, "sk_halo", tex_halo), 1.0, kind="glow", alpha=.55)
    _hang(S, node, az, el)
    S.add(_quad(2.2 * size, 2.2 * size), "sk_sun_" + t, node=node, shadow=False)
    S.add(_quad(17 * size, 17 * size, dz=-1.5), "sk_sunbloom_" + t, node=node, shadow=False)
    return {"az": az, "el": el, "radius": size}


# ---------------------------------------------------------------- clouds: many soft lumps, each a small curved card with a painted heap of vapour on it
HEAP = (("#a19ad0", "#c9c0e4"), ("#b9b0dc", "#ece2ee"), ("#d2c8e6", "#fff4ea"), ("#eadfe8", "#fffaec"))           # flat dark base, low, middle, top: (its shade, its light)
STORM = (("#1b2032", "#353f58"), ("#353f58", "#66728c"), ("#5c6882", "#a9b5c6"), ("#93a0b6", "#eef2f4"))
SMOKE = ((.55, 1.15), (.62, 1.45), (.75, 1.9), (.95, 2.4))


def _lumps(n, seed, flat=False, k=54, squash=1.0, soft=2.6):
    """one painted lump: a heap of small round puffs. Returns tone 0..1 (1 = lit from above) and coverage"""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (xx + .5) / n * 2 - 1, 1 - (yy + .5) / n * 2         # every puff is worked out only in its own window
    tone, al = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    P = [(0, -.08, .50), (-.24, -.12, .40), (.26, -.14, .38)]
    for j in range(k):
        a, d = r.uniform(0, 2 * math.pi), .66 * math.sqrt(r.uniform(.12, 1))
        s = (.10 + .20 * (1 - d / .70)) * r.uniform(.75, 1.3) + .035
        px, py = d * math.cos(a) * 1.02, d * math.sin(a) * .92 * squash
        P.append((px, py, min(s, .90 - math.hypot(px, py))))
    P[3:] = sorted(P[3:], key=lambda q: -q[1] + .35 * q[2])
    for px, py, s in P:
        if s <= .02:
            continue
        w = (slice(max(0, int((1 - py - s) / 2 * n)), int((1 - py + s) / 2 * n) + 2), slice(max(0, int((1 + px - s) / 2 * n)), int((1 + px + s) / 2 * n) + 2))
        dx, dy = (x[w] - px) / s, (y[w] - py) / s
        a = np.clip((1 - np.hypot(dx, dy)) * soft, 0, 1)
        a = a * a * (3 - 2 * a)
        t = np.clip(.50 + .50 * (dy * .82 - dx * .10) + .22 * py, 0, 1)
        tone[w], al[w] = tone[w] * (1 - a) + t * a, al[w] * (1 - a) + a
    al = al * _st(.97, .80, np.hypot(x, y))
    if flat:                                                      # the level underside
        al = al * _st(-.40, -.28, y + .05 * np.sin(x * 9 + seed))
    return tone, al


def tex_puffs(rows=HEAP, n=512, cols=4, seed=5, soft=2.6):
    """a sheet of painted cloud lumps: four shapes across, four tones up (row 0 at the bottom of the picture: the flat dark base; row 3: the bright tops)"""
    H = len(rows)
    x, a = np.zeros((n * H, n * cols, 3), np.float32), np.zeros((n * H, n * cols), np.float32)
    N = T.noise(n, 6, seed, 5)
    for j in range(H):
        for i in range(cols):
            t, al = _lumps(n, seed + 31 * i + 7 * j, flat=j == 0, soft=soft)
            t = np.clip(t + .16 * (N - .5), 0, 1)[..., None]
            sl = (slice((H - 1 - j) * n, (H - j) * n), slice(i * n, (i + 1) * n))
            x[sl] = T.rgb(rows[j][0]) + (T.rgb(rows[j][1]) - T.rgb(rows[j][0])) * t
            a[sl] = np.clip(al * 1.06 - .10 * (1 - al) * N, 0, 1)
    return _out(x, a)


def _card(k=4, bulge=.34, turn=.95):
    """a unit lump card facing +z: slightly domed, its normals spread like those of a ball, so the look's light models it"""
    x, y = np.meshgrid(np.linspace(-1, 1, k + 1), np.linspace(-1, 1, k + 1))
    d2 = np.clip(x * x + y * y, 0, 1.6)
    m = sheet(np.stack([x, y, bulge * (1 - d2)], 2))
    n = np.stack([x * turn, y * turn, np.ones_like(x)], 2).reshape(-1, 3)
    m.n = n / np.linalg.norm(n, axis=1, keepdims=True)
    m.uv = np.stack([(x + 1) / 2, (y + 1) / 2], 2).reshape(-1, 2)
    return m


def _cards(L, seed, cols=4, rows=4, body=None, up=.30, lean=.9, k=4, spin=14, turn=.95):
    """many lump cards as one mesh, drawn in the order given (farthest first). L = rows of (x, y, z, half width, half height, tone row); body = (centre, half sizes) of the whole cloud, which bends the light round it"""
    r = np.random.default_rng(seed)
    c = _card(k, turn=turn)
    V, N, U, I = [], [], [], []
    for j, (x, y, z, sx, sy, row) in enumerate(L):
        a = math.radians(r.uniform(-spin, spin) if row > 0 else r.uniform(-2, 2))
        ca, sa = math.cos(a), math.sin(a)
        f = -1.0 if r.random() < .5 else 1.0                      # half of them mirrored
        vx, vy = c.v[:, 0] * sx, c.v[:, 1] * sy
        V.append(np.stack([x + vx * ca - vy * sa, y + vx * sa + vy * ca, z + c.v[:, 2] * min(sx, sy)], 1))
        n = c.n.copy()
        if body is not None:
            o = (np.array([x, y, z]) - body[0]) / body[1]
            n = n + lean * o / max(1.0, np.linalg.norm(o))
        n[:, 1] += up
        N.append(n / np.linalg.norm(n, axis=1, keepdims=True))
        i, m = int(r.integers(cols)), .012
        u = c.uv[:, 0] if f > 0 else 1 - c.uv[:, 0]
        U.append(np.stack([(i + m + u * (1 - 2 * m)) / cols, (row + m + c.uv[:, 1] * (1 - 2 * m)) / rows], 1))
        I.append(c.i + j * len(c.v))
    return Mesh(np.vstack(V), np.vstack(I), np.vstack(N), np.vstack(U))


def _heap(r, w, h, m=110, storm=False):
    """the lumps of one cloud, w wide, h high, its flat base at y 0: a few towers side by side, big lumps inside, small ones on the crown"""
    k = int(r.integers(3, 6))
    tw = [(r.uniform(-.10, .10) * w, h, .30 * w)]
    for j in range(k - 1):
        s = -1 if j % 2 else 1
        tw.append((s * r.uniform(.16, .36) * w, h * r.uniform(.34, .74), w * r.uniform(.15, .24)))
    P = np.array([q[1] * q[2] for q in tw])
    P = P / P.sum()
    L = []
    for j in range(m):
        tx, th, hw = tw[int(r.choice(len(tw), p=P))]
        u = r.random() ** .85
        g = math.sqrt(max(.02, 1 - (u * .96) ** 2.4))             # how wide the tower still is at this height
        a, d = r.uniform(0, 2 * math.pi), math.sqrt(r.random())
        x, z = tx + hw * g * d * math.cos(a), .62 * hw * g * d * math.sin(a)
        s = h * (.10 + .17 * (1 - d) + .05 * r.random()) * (1.12 - .45 * u)
        y = max(u * th - s * .35, s * .55)
        t = y / h * 2.5 + .45 * d + .5 * (r.random() - .5) + (.35 if z > 0 else -.1)
        L.append((x, y, z, s * 1.55, s * 1.40, 1 + int(np.clip(t, 0, 2.99))))
    if storm:                                                     # the anvil: a wide flat crown that spreads with the high wind
        for j in range(m // 2):
            q = r.uniform(-1, 1)
            s = h * r.uniform(.07, .12) * (1.15 - .55 * abs(q))
            v = r.uniform(-1, 1)
            L.append((tw[0][0] + w * (.07 + .50 * q), h * (1.0 + .05 * v + .05 * abs(q)), .20 * w * r.uniform(-1, 1), s * 1.9, s * 1.05, 3 if v > -.35 else 2))
    n = max(7, int(w / h * 7))
    for j in range(n):                                            # the level base
        q = (j + r.uniform(.2, .8)) / n * 2 - 1
        s = h * r.uniform(.17, .25)
        L.append((q * .47 * w, s * .38, .24 * w * math.sqrt(1 - q * q) * r.uniform(-.8, 1), s * 1.9, s * 1.1, 0))
    L.sort(key=lambda q: q[2])
    return L


def tex_streaks(n=1024, seed=4):
    """combed ice cloud: long fine fibres that fan out and fray, two of them one above the other in the picture"""
    a = np.zeros((n, n), np.float32)
    r = np.random.default_rng(seed)
    for half in (0, 1):
        lay = np.zeros((n // 2, n), np.float32)
        t = np.linspace(0, 1, 40)
        for j in range(170):
            y0, L_, x0 = r.normal(.52, .13), r.uniform(.25, .72), r.uniform(.04, .34)
            q = np.stack([(x0 + t * L_) * n, (y0 + (y0 - .5) * .5 * t + .035 * np.sin(t * 3.0 + r.uniform(0, 1.2)) - .16 * t ** 2.4 * (1 if half else -1) * r.uniform(.4, 1)) * n / 2], 1)
            b = float(r.uniform(.04, .22))
            for i in range(39):
                cv2.line(lay, tuple(int(v * 8) for v in q[i]), tuple(int(v * 8) for v in q[i + 1]), b * math.sin(math.pi * (i + .5) / 39) ** .8 + float(lay[int(np.clip(q[i][1], 0, n // 2 - 1)), int(np.clip(q[i][0], 0, n - 1))]) * .72, int(r.integers(1, 5)), cv2.LINE_8, 3)
        lay = .40 * cv2.GaussianBlur(lay, (0, 0), 2.6) + .85 * cv2.GaussianBlur(lay, (0, 0), 13)
        y, x = np.mgrid[0:n // 2, 0:n].astype(np.float32)
        lay *= _st(0, .16, x / n) * _st(1, .80, x / n) * _st(0, .16, y / (n // 2)) * _st(1, .84, y / (n // 2))
        a[half * n // 2:(half + 1) * n // 2] = lay
    return _out(np.full((n, n, 3), 255, np.float32), np.clip(a * .85, 0, .85))


def clouds(S, kind="heap", n=9, seed=1, node="clouds", height=(48, 190), spread=500, az=0, size=1.0, tint=None):
    """real clouds of soft lumps with flat darker bases and bright tops, lit by the look. kind: "heap" (big fair-weather heaps), "puff" (small round ones), "storm" (dark towers with a spread crown), "streak" (combed ice cloud high up).
    They stand 170 to 370 m away (storm 170 to 300): the far ones low (base at height[0] metres), the near ones high (up to height[1]). spread = metres of sky they fill at that distance round the angle az (500 = 75 degrees, 2400 = all round).
    tint: colour they are multiplied with. Every cloud is a part `clouds_0`...: drift them with pos (a few metres per second, the near ones faster), hide one with scale .001.
    Hazy looks bleach far things: scale the node `clouds` to .5 and the picture stays the same with less haze"""
    r = np.random.default_rng(seed * 101 + {"heap": 1, "puff": 2, "storm": 3, "streak": 4}[kind])
    col = tint or {"heap": "#fff9f2", "puff": "#fffaf4", "storm": "#dfe1e6", "streak": "#fff9f4"}[kind]
    mat = "sk_cl_" + _tag(kind, col)
    if kind == "streak":
        S.mat(mat, col, T.get(S.texdir, "sk_streaks", tex_streaks), 1.0, 1.0, alpha=.96)
    else:
        S.mat(mat, col, T.get(S.texdir, "sk_puffs_" + ("storm" if kind == "storm" else "heap"), tex_puffs, STORM if kind == "storm" else HEAP), 1.0, 1.0, alpha=.985)
    S.node(node, (0, 0, 0))
    arc, out = spread / 380 * 180 / math.pi, []
    for k in range(n):
        a = az + ((k + .5 + r.uniform(-.32, .32)) / n - .5) * arc
        f = ((k * .618 + .15 * seed) % 1.0)                       # 0 = far and low, 1 = near and high
        d = 370 - 200 * f
        y = height[0] + (height[1] - height[0]) * f ** 1.5
        if kind == "heap":
            w = d * r.uniform(.24, .42) * size
            m = _cards(_heap(r, w, w * r.uniform(.42, .60), 120), seed * 7 + k, body=((0, w * .16, 0), (w * .5, w * .30, w * .3)))
        elif kind == "puff":
            w = d * r.uniform(.09, .16) * size
            m = _cards(_heap(r, w, w * r.uniform(.42, .56), 46), seed * 7 + k, body=((0, w * .16, 0), (w * .5, w * .30, w * .3)))
        elif kind == "storm":
            d = 300 - 130 * f
            w = d * r.uniform(.32, .44) * size
            h = w * r.uniform(.80, 1.05)
            y = height[0] * (.40 + .60 * f)
            m = _cards(_heap(r, w, h, 170, True), seed * 7 + k, body=((0, h * .4, 0), (w * .5, h * .55, w * .3)))
        else:
            y = height[0] * 1.5 + (height[1] - height[0]) * f
            w = d * r.uniform(.40, .80) * size
            q = []
            for j in range(int(r.integers(2, 5))):
                c = _quad(w * r.uniform(.6, 1), w * r.uniform(.16, .26), 2, w * r.uniform(-.25, .25), w * r.uniform(-.08, .08), j * 1.5)
                v0 = int(r.integers(2)) * .5
                u = c.uv[:, 0] if r.random() < .5 else 1 - c.uv[:, 0]
                c.uv = np.stack([u, v0 + c.uv[:, 1] * .5], 1)
                nn = c.v * [1 / w, 1 / w, 0] + [0, .5, 1]
                c.n = nn / np.linalg.norm(nn, axis=1, keepdims=True)
                q.append(c.move(rot=(0, 0, r.uniform(-7, 7))))
            m = q[0]
            for c in q[1:]:
                m = m + c
        p = way(a, 0) * d
        S.node(f"{node}_{k}", (round(float(p[0]), 2), round(float(y), 2), round(float(p[2]), 2)), (0, round(-a, 2), 0), parent=node)
        S.add(m, mat, node=f"{node}_{k}", shadow=False)
        out.append(dict(part=f"{node}_{k}", az=round(a, 1), away=round(d), base=round(float(y)), width=round(float(w))))
    return {"clouds": out}


def _turned(L, seed, yaw, pitch, up=.45, cols=4, rows=4, k=3, spin=14):
    """like _cards, but every card is turned by its own yaw and pitch (degrees). L = rows of (x, y, z, half width, half height, tone row)"""
    out = []
    for j, q in enumerate(L):
        m = _cards([(0, 0, 0, *q[3:])], seed * 977 + j, cols, rows, None, 0, 0, k, spin)
        M = trs((0, 0, 0), (float(pitch[j]), float(yaw[j]), 0))[:3, :3]
        n = m.n @ M.T + [0, up, 0]
        out.append((m.v @ M.T + np.array(q[:3]), n / np.linalg.norm(n, axis=1, keepdims=True), m.uv, m.i))
    o = np.cumsum([0] + [len(q[0]) for q in out])
    return Mesh(np.vstack([q[0] for q in out]), np.vstack([q[3] + a for q, a in zip(out, o)]), np.vstack([q[1] for q in out]), np.vstack([q[2] for q in out]))


def _domes(x, z, cell, seed):
    """round heaps side by side, 0..1: the highest of the nearest jittered balls"""
    r = np.random.default_rng(seed)
    per, J = r.permutation(1024), r.random((1024, 3))
    i, j, out = np.floor(x / cell).astype(int), np.floor(z / cell).astype(int), np.zeros_like(x, float)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            q = J[per[(per[(i + a) & 1023] + j + b) & 1023]]
            d = np.hypot((i + a + .5 + .8 * (q[..., 0] - .5)) * cell - x, (j + b + .5 + .8 * (q[..., 1] - .5)) * cell - z) / (cell * (.62 + .34 * q[..., 2]))
            out = np.maximum(out, np.sqrt(np.clip(1 - d * d, 0, 1)) * (.55 + .45 * q[..., 2]))
    return out


def tex_seatone(low="#a79ed2", high="#fffaf0", n=512):
    """from the shaded valleys (bottom of the picture) to the bright tops of a sea of clouds, faintly mottled"""
    v = np.linspace(1, 0, n)[:, None]
    t = np.clip(v ** 1.15 + .16 * (T.noise(n, 8, 5, 4) - .5) * np.sin(np.pi * v), 0, 1)[..., None]
    return _out(T.rgb(low) + (T.rgb(high) - T.rgb(low)) * t)


def cloud_sea(S, y=-40, seed=1, color="#cfc6ea", node=None, lumps=520, eye=0.0):
    """the top of a cloud layer seen from above, out to the horizon: for mountain tops, balconies in the sky and aircraft. y = its middle height (the camera belongs 15 to 80 m above it, near the middle of the place);
    eye = about the height of the camera: far out the sea lifts towards it, so that it meets the horizon; color = the shade in its hollows. A node (for example "sea") can be moved slowly along to fly over it, up to about 60 m from the middle"""
    if node:
        S.node(node, (0, 0, 0))
    t = _tag(color)
    S.mat("sk_sea_" + t, "#e2dee4", T.get(S.texdir, "sk_seatone_" + t, tex_seatone, color, "#fffaf0"), 1.0, 1.0)
    rows = tuple((_mx(color, "#ffffff", a), _mx(_mx(color, "#fff6ea", .35), "#fffaf2", b)) for a, b in ((.0, .1), (.10, .45), (.30, .80), (.55, 1.0)))
    S.mat("sk_seapuff_" + t, "#ece7e8", T.get(S.texdir, "sk_seapuff_" + t, tex_puffs, rows, 512, 4, 9, 2.0), 1.0, 1.0, alpha=.97)
    amp = 15.0

    def H(x, z):
        d = np.hypot(x, z)
        a = .56 * _domes(x, z, 62, seed) + .28 * _domes(x + 9, z - 5, 27, seed + 1) + .13 * _domes(x, z, 11.5, seed + 2) * np.clip(1.4 - d / 210, .2, 1)
        q = np.clip((d - 150) / 262, 0, 1)
        return a, y + amp * (a - .55) * 2 * (1 - .72 * q) + (eye - 4.5 - y) * q ** 2.2
    A, R = np.meshgrid(np.linspace(0, 2 * math.pi, 401), np.r_[.02, np.geomspace(4, 414, 150)], indexing="ij")
    X, Z = np.sin(A) * R, -np.cos(A) * R
    a, Y = H(X, Z)
    m = sheet(np.stack([X, Y, Z], 2)).outward((0, -9999, 0))
    m.uv = np.stack([(X + .4 * Z).ravel() / 90, np.clip((a - .20) / .62, .02, .98).ravel()], 1)
    S.add(m, "sk_sea_" + t, node=node, shadow=False)
    r = np.random.default_rng(seed + 60)
    n = lumps * 5
    an, d = r.uniform(0, 2 * math.pi, n), 24 + 372 * r.random(n) ** .8
    x, z = np.sin(an) * d, -np.cos(an) * d
    h, yy = H(x, z)
    k = np.argsort(-(h + .15 * r.random(n)))[:lumps]
    k = k[np.argsort(-d[k])]
    L, yaw, pit = [], [], []
    for i in k:
        s = (3.2 + d[i] * .040) * r.uniform(.75, 1.4)
        L.append((x[i], yy[i] - s * .12, z[i], s * 1.7, s, int(np.clip(1 + (h[i] - .42) * 4.4 + r.uniform(-.4, .5), 1, 3))))
        yaw.append(-math.degrees(an[i]))
        pit.append(math.degrees(math.atan2(eye + 4 - yy[i], d[i])) * -.75)
    S.add(_turned(L, seed, yaw, pit, up=1.0), "sk_seapuff_" + t, node=node, shadow=False)
    return {"top": round(float(y + amp), 1), "middle": y}


# ---------------------------------------------------------------- birds
def _bird(up):
    """one bird of 1 m span flying to +x: a drop-shaped body with head, beak and fan tail, and two bent wings, raised or lowered. Returns (body, wings)"""
    from props import both
    b = sphere(.5, 12, 8).move(scale=(.46, .115, .125)) + sphere(.5, 10, 7).move((.225, .022, 0), scale=(.125, .095, .09)) + lathe([(.017, 0), (.0008, .062)], 6).move((.278, .018, 0), (0, 0, -96))
    b = b + both(Mesh([(-.17, .006, .030), (-.17, .006, -.030), (-.355, .012, -.082), (-.378, .016, 0), (-.355, .012, .082)], [(0, 1, 2), (0, 2, 3), (0, 3, 4)]).outward((-.25, -9, 0)))
    a1, a2 = (38, 12) if up else (-12, -34)
    W = None
    for s in (1, -1):
        P, y, z = [], .022, .035
        for k, (q, x0, x1) in enumerate(((0, .125, -.085), (.105, .150, -.100), (.215, .135, -.075), (.330, .060, -.085), (.420, -.030, -.110), (.475, -.115, -.140))):      # span, leading edge, trailing edge
            if k:
                e = math.radians(a1 + (a2 - a1) * min(1, max(0, (q - .12) / .16)))
                y, z = y + (q - last) * math.sin(e), z + (q - last) * math.cos(e)
            last = q
            P.append([(x0, y, s * z), ((x0 + x1) / 2 + .02, y + .014, s * z), (x1, y - .004, s * z)])
        w = both(sheet(np.array(P)))
        W = w if W is None else W + w
    return b, W


def birds(S, at=(0, 30, -40), n=12, kind="vee", node="birds", seed=1, span=1.1, yaw=0, color="#2a2833"):
    """a group of birds flying to +x (yaw turns it), dark against the sky: "vee" = a wedge of geese-like birds, "flock" = a loose crowd. span = wing span in metres.
    One moving part `birds`: every second bird has its wings up, the others down; move it with pos (about 9 m a second), a little up and down as it goes. `at` = the leader ("vee") or the middle ("flock")"""
    r = np.random.default_rng(seed + 400)
    t = _tag(color)
    S.mat("sk_bird_" + t, color, rough=.9)
    S.mat("sk_wing_" + t, _mx(color, "#8a8792", .16), rough=.9)
    if node:
        S.node(node, at, (0, yaw, 0))
    B = {q: _bird(q) for q in (True, False)}
    M = trs((0, 0, 0) if node else at, (0, 0 if node else yaw, 0))
    side = [0, 0]
    for k in range(n):
        if kind == "vee":
            s = 0 if k == 0 else (1 if (k % 2) ^ (k % 7 == 6) else -1)
            side[s > 0] += s != 0
            j = 0 if k == 0 else side[s > 0]
            p = np.array([-j * 1.55, .10 * j + r.uniform(-.25, .25), s * j * 1.25]) * span + r.normal(0, .12, 3) * span
        else:
            p = r.normal(0, 1, 3) * [2.9, 1.25, 2.4] * span * (n / 12) ** .4
        q = B[bool(k % 2)]
        rot, sc = (r.uniform(-9, 9), r.uniform(-7, 7) if kind == "vee" else r.uniform(-24, 24), r.uniform(-4, 9)), span * r.uniform(.90, 1.10)
        for m, mat in zip(q, ("sk_bird_" + t, "sk_wing_" + t)):
            m = m.move(p, rot, sc)
            if not node:
                m = m.move(M[:3, 3], (0, yaw, 0))
            S.add(m, mat, node=node, shadow=False)
    return {"span": span, "speed": 9.0, "wedge": round(max(side) * 1.55 * span, 1) if kind == "vee" else None}


# ---------------------------------------------------------------- smoke and steam
def _column(r, h, w, lean, m, grow, top):
    """the lumps of a rising column: h high, w = half width at the foot; it widens `grow` times, bends with the wind and breaks up at the top"""
    L = []
    ph = r.uniform(0, 6, 4)
    for j in range(m):
        u = ((j + r.uniform(0, 1)) / m) ** .92
        R = w * (.62 + (grow - .62) * u ** .82) * (1 + .13 * math.sin(u * 17 + ph[0]))
        cx = lean[0] * h * u ** 1.35 + w * .55 * math.sin(u * 7 + ph[1]) * u ** .5
        cz = lean[1] * h * u ** 1.35 + w * .55 * math.sin(u * 6 + ph[2]) * u ** .5
        a, d = r.uniform(0, 2 * math.pi), math.sqrt(r.random())
        s = R * (.80 - .40 * d) * r.uniform(.85, 1.2) * (1 if u < top else 1 - .55 * (u - top) / (1 - top))
        x, z = cx + R * .78 * d * math.cos(a), cz + R * .70 * d * math.sin(a)
        t = u * 2.6 + .9 * d * (.4 + .6 * r.random()) - .55 + r.uniform(-.35, .35)
        L.append((x, max(u * h, s * .75), z, s * 1.35, s * 1.30, int(np.clip(t, 0, 3.99))))
    L.sort(key=lambda q: q[2] + r.uniform(-.2, .2) * w)
    return L


def _plume(S, at, h, r, color, lean, node, seed, yaw, m, grow, rows, alpha, soft, wind, top, name, emit=0, turn=.95):
    g = np.random.default_rng(seed + 700)
    mat = f"sk_{name}_" + _tag(color, round(float(wind), 2))
    S.mat(mat, "#ffffff", T.get(S.texdir, f"sk_{name}tex_" + _tag(color), tex_puffs, tuple((_c(color, a), _c(color, b)) for a, b in rows), 512, 4, 21, soft), 1.0, 1.0, alpha=alpha, wind=wind, emit=emit)
    if node:
        S.node(node, at, (0, yaw, 0))
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))                   # the lean is a direction of the place, not of the cards
    ln = (lean[0] * c - lean[1] * s, lean[0] * s + lean[1] * c)
    q = _column(g, h, r, ln, m, grow, top)
    b = _cards(q, seed, body=None, up=.45, spin=40, turn=turn)
    S.add(b, mat, (0, 0, 0) if node else at, (0, 0 if node else yaw, 0), node=node, shadow=False)
    return {"height": h, "foot": r, "top": [round(lean[0] * h, 2), h, round(lean[1] * h, 2)], "top_radius": round(r * grow, 2)}


def smoke_column(S, at, h=40, r=3.0, color="#2e2a2c", lean=(.25, 0), node="smoke", seed=1, yaw=0, fire=False):
    """a rising column of heavy rounded smoke that widens and leans with the wind, darkest at the foot: fires, wrecks, battle, a burning town far off. h = height, r = half width at the foot (metres), lean = metres it drifts per metre of height (x, z).
    fire=True lays a warm glow on its foot. It rolls gently by itself. Node `smoke` (origin at the foot): grow it with scale y .001 to 1, then x and z; thin it with scale. Soft cards that face +z turned by yaw: good from about 50 degrees to both sides.
    The drawn people are always painted over it, so it belongs behind them"""
    q = _plume(S, at, h, r, color, lean, node, seed, yaw, int(min(260, 70 + h / r * 9)), 2.9, SMOKE, .97, 2.3, r * .10, .80, "smoke")
    if fire:
        S.mat("sk_firefoot", "#ff7a2a", T.get(S.texdir, "sk_halo", tex_halo), 1.0, kind="glow", alpha=.85)
        S.add(_quad(r * 7, r * 5, dy=r * .8, dz=r * 1.6), "sk_firefoot", (0, 0, 0) if node else at, (0, 0 if node else yaw, 0), node=node, shadow=False)
    return q


def steam_plume(S, at, h=7, r=.55, color="#f3f5f8", lean=(.35, 0), node="steam", seed=1, yaw=0):
    """a short white plume of steam or breath of a boiler: a locomotive's chimney, a kitchen, a hot spring, a factory pipe. Same settings and node as smoke_column; softer, and it breaks up sooner"""
    return _plume(S, at, h, r, color, lean, node, seed, yaw, int(min(130, 34 + h / r * 3.2)), 3.6, ((.84, .96), (.88, 1.0), (.92, 1.04), (.96, 1.06)), .58, 1.15, r * .16, .45, "steam", .10, .45)


# ---------------------------------------------------------------- rainbow, northern light, lightning, light shafts, fog
def tex_bow(n=512, w=256, flip=False):
    """the colours of a rainbow across the picture's height (violet at the bottom, inside; red at the top, outside), fading out at both edges, a little uneven along the bow"""
    v = np.linspace(1, 0, n)
    stops = [(.06, "#000000"), (.20, "#5a2ad0"), (.32, "#2a52f0"), (.44, "#14b4d8"), (.54, "#28d060"), (.64, "#e6e030"), (.75, "#ff9020"), (.86, "#ff2c28"), (.985, "#000000")]
    if flip:
        v = 1 - v
    x = np.stack([np.interp(v, [q[0] for q in stops], [T.rgb(q[1])[k] for q in stops]) for k in range(3)], 1)[:, None, :] * np.ones((1, w, 1))
    return _out(cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigmaX=1, sigmaY=n * .02) * (.86 + .14 * T.noise(w, 3, 8, 3, )[0][None, :, None]))


def rainbow(S, az=0, el=0, r=160, node="rainbow", strength=.34, double=True):
    """a faint wide arc of colour bands. az = where its middle stands (opposite the sun of the look looks right), el = height of the middle of the circle (0 = a half circle, -8 = flatter), r = radius in metres at 380 m, strength 0..1, double = a second, fainter bow outside.
    Node `rainbow`: fade it in by scale from .001 behind a cut, or build it weaker"""
    k = round(float(strength), 2)
    _hang(S, node, az, 0)
    S.nodes[node]["at"][1] = float(math.sin(math.radians(el)) * FAR)
    for name, R, a, fl in (("sk_bow", r, k, False), ("sk_bow2", r * 1.27, k * .34, True))[:2 if double else 1]:
        S.mat(f"{name}_{_tag(k)}", "#ffffff", T.get(S.texdir, name, tex_bow, 512, 256, fl), 1.0, kind="glow", alpha=a)
        t = np.linspace(-.12, math.pi + .12, 97)
        q = np.array([R * .925, R * 1.075])[:, None] if not fl else np.array([R * .90, R * 1.10])[:, None]
        m = sheet(np.stack([-np.cos(t) * q, np.sin(t) * q, np.zeros((2, 97)) - (2 if fl else 0)], 2))
        m.uv = np.stack([np.tile(t / math.pi, 2), np.repeat([.0, 1.0], 97)], 1)
        S.add(m, f"{name}_{_tag(k)}", node=node, shadow=False)
    return {"az": az, "radius": r, "sun_should_be_at": (az + 180) % 360}


def tex_aurora(a="#40f0a0", b="#b050e0", n=1024, seed=6):
    """a hanging curtain of light: a sharp bright lower edge, rays standing up from it, green below and violet above; it repeats sideways"""
    v = np.linspace(1, 0, n)[:, None]
    line = lambda c, s, o: T.noise(256, c, s, o, w=n * 1)[128][None, :] if False else cv2.resize(T.noise(512, c, s, o)[200][None, :], (n, 1), interpolation=cv2.INTER_CUBIC)
    big, ray, fine = line(4, seed, 3), line(26, seed + 1, 3), line(90, seed + 2, 2)
    foot = .05 + .035 * line(3, seed + 3, 2)
    top = .16 + .34 * big * (.45 + .55 * ray)
    up = np.clip((v - foot) / .022, 0, 1)
    I = up * np.exp(-np.maximum(v - foot, 0) / top) * (.34 + .66 * ray) * (.80 + .20 * fine) * (.30 + .70 * big)
    I = I + .55 * up * np.exp(-np.maximum(v - foot, 0) / .035) * (.4 + .6 * big)
    I = I * _st(1, .72, v)
    t = _st(.10, .62, v + .12 * (ray - .5))[..., None]
    col = T.rgb(a) * (1 - t) + T.rgb(b) * t
    col = col + (255 - col) * (.25 * np.exp(-np.maximum(v - foot, 0) / .03) * up)[..., None]
    return _out(np.clip(I, 0, 1)[..., None] ** .75 * col)


def aurora(S, az=0, seed=1, node="aurora", colors=("#40f0a0", "#b050e0"), strength=.8):
    """northern light: three tall folded curtains of light, green fading to violet, their rays wandering slowly by themselves. az = the middle of the display (about 100 degrees wide), strength 0..1. For the looks starry_night, moonlit_night, night.
    Node `aurora` with the parts aurora_0..2: sway them with pos x by a few metres or rot y by 2 degrees; fade by scale y"""
    r = np.random.default_rng(seed + 800)
    f = T.get(S.texdir, "sk_aurora_" + _tag(*colors), tex_aurora, colors[0], colors[1])
    S.node(node, (0, 0, 0), (0, -az, 0))
    for k, (d, e0, hh, a, fl, arc) in enumerate(((352, 15, 150, .55, .0030, 104), (300, 11, 118, .80, -.0042, 92), (255, 19, 120, .62, .0055, 60))):
        mat = f"sk_aur{k}_" + _tag(*colors, round(float(strength), 2))
        S.mat(mat, "#ffffff", f, 1.0, kind="glow", alpha=a * strength, flow=(fl, 0))
        S.node(f"{node}_{k}", (0, 0, 0), parent=node)
        t = np.linspace(0, 1, 220)
        p = r.uniform(0, 6, 5)
        A = (t - .5) * arc + 5.5 * np.sin(t * 19 + p[0]) + 2.6 * np.sin(t * 47 + p[1]) + r.uniform(-9, 9)     # the folds: the curtain runs back over itself
        D = d + 26 * np.sin(t * 13 + p[2]) + 12 * np.cos(t * 41 + p[3])
        E = e0 + 4.2 * np.sin(t * 6 + p[4]) + 1.5 * np.sin(t * 17 + p[1]) + (3 - 3 * k) * (t - .5) * 2
        q = np.array([way(x, 0) * y for x, y in zip(A, D)])
        lo = D * np.tan(np.radians(E))
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        v = np.linspace(0, 1, 9)[:, None]
        H = hh * (.72 + .28 * np.sin(t * 8 + p[0]))
        V = np.stack([q[:, 0] * (1 - .05 * v), lo + H * v, q[:, 2] * (1 - .05 * v)], 2)
        m = sheet(V)
        end = _st(0, .10, t) * _st(1, .90, t)                     # the ends run out: the bright foot sinks below the picture's lower edge
        m.uv = np.stack([np.tile(L / 330, 9), (.004 + (v * .99) * end + (1 - end) * .995).ravel()], 1)
        S.add(m, mat, node=f"{node}_{k}", shadow=False)
    S.mat("sk_aurveil_" + _tag(colors[0], round(float(strength), 2)), colors[0], T.get(S.texdir, "sk_halo", tex_halo), 1.0, kind="glow", alpha=.16 * strength)
    S.add(_quad(620, 260).move(way(0, 17) * 372, (17, 0, 0)), "sk_aurveil_" + _tag(colors[0], round(float(strength), 2)), node=node, shadow=False)
    return {"parts": [f"{node}_{k}" for k in range(3)], "az": az}


def _jag(r, a, b, rough, deep):
    """a crooked line from a to b: every half is broken again"""
    p = [np.asarray(a, float), np.asarray(b, float)]
    for _ in range(deep):
        q = [p[0]]
        for u, v in zip(p[:-1], p[1:]):
            L = np.linalg.norm(v - u)
            q += [u + (v - u) * r.uniform(.40, .60) + r.normal(0, 1, 3) * [1, .35, .6] * L * rough, v]
        p = q
    return np.array(p)


def tex_strip(n=256):
    """a soft bright band along the picture's height"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    g = (.5 * np.exp(-(x / .10) ** 2) + .5 * np.exp(-np.abs(x) / .22)) * np.clip((1 - np.abs(x)) / .4, 0, 1) * np.clip((1 - np.abs(y)) / .12, 0, 1)
    return _out((g * 255)[..., None] * np.ones(3))


def lightning(S, at, h=120, node="bolt", seed=1, on=False, color="#e8eeff", glow="#7f8cff"):
    """a jagged forked bolt from a cloud at height h down to the ground point `at`, facing the middle of the place. At rest it is hidden (node scale .001): flash it by setting the scale of `bolt` to 1 for 2 to 4 frames, off for 2, on again for 3,
    with a white light of the look's key at the same time. on=True leaves it visible (for a still). Two bolts: call it twice with other nodes and seeds"""
    r = np.random.default_rng(seed + 900)
    yaw = math.degrees(math.atan2(-at[0], -at[2])) if abs(at[0]) + abs(at[2]) > 1e-6 else 0.0
    S.node(node, at, (0, yaw, 0), scale=1.0 if on else .001)
    t = _tag(color, glow)
    S.mat("sk_bolt_" + t, color, kind="glow")
    S.mat("sk_boltsheath_" + t, glow, kind="glow", alpha=.40)
    S.mat("sk_boltglow_" + t, glow, T.get(S.texdir, "sk_strip", tex_strip), 1.0, kind="glow", alpha=.55)
    S.mat("sk_boltspot_" + t, _mx(glow, "#ffffff", .4), T.get(S.texdir, "sk_halo", tex_halo), 1.0, kind="glow", alpha=.8)
    k = h / 120
    main = _jag(r, (r.uniform(-.16, .16) * h, h, 0), (0, 0, 0), .115, 6)
    main[:, 1] = np.maximum(main[:, 1], 0)
    P = [(main, .34 * k, .22 * k)]
    for j in range(9):                                            # forks: they leave the trunk downwards and thin out
        i = int(r.integers(6, len(main) - 12))
        s, L = (-1 if j % 2 else 1), h * r.uniform(.12, .40) * (main[i][1] / h + .15)
        q = _jag(r, main[i], main[i] + [s * L * r.uniform(.55, 1.0), -L * r.uniform(.45, .95), r.uniform(-.3, .3) * L], .13, 4)
        q[:, 1] = np.maximum(q[:, 1], .5)
        P.append((q, .16 * k, .03 * k))
        if L > .16 * h:
            i = int(r.integers(4, len(q) - 3))
            L *= .45
            P.append((_jag(r, q[i], q[i] + [s * L * r.uniform(.2, .9), -L * r.uniform(.4, .9), 0], .14, 3), .08 * k, .02 * k))
    for p, a, b in P:
        w = np.linspace(a, b, len(p))
        S.add(tube(p, w, 5, False), "sk_bolt_" + t, node=node, shadow=False)
        S.add(tube(p, w * 2.6, 6, False), "sk_boltsheath_" + t, node=node, shadow=False)
        q = p[::4] if len(p) > 20 else p                          # a soft wide shine along it
        d = np.gradient(q, axis=0)
        n = np.stack([-d[:, 1], d[:, 0], 0 * d[:, 0]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        W = a * 30
        m = sheet(np.stack([q - n * W, q + n * W], 1) - [0, 0, 1.0 * k])
        m.uv = np.stack([np.tile([0., 1.], len(q)), np.repeat(np.linspace(.0, 1, len(q)), 2)], 1)
        S.add(m, "sk_boltglow_" + t, node=node, shadow=False)
    S.add(_quad(64 * k, 40 * k, dx=main[0][0], dy=h), "sk_boltspot_" + t, node=node, shadow=False)
    S.add(_quad(30 * k, 14 * k, dy=1.5 * k), "sk_boltspot_" + t, node=node, shadow=False)
    return {"height": h, "hit": [round(float(q), 2) for q in at], "from": [round(float(q), 2) for q in trs(at, (0, yaw, 0))[:3, :3] @ main[0] + np.array(at)], "light": {"color": color, "from_height": h}}


def tex_ray(n=512, seed=4):
    """a light shaft: bright at the top, soft at the sides, faint long streaks in it, gone at the bottom"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    s = cv2.resize(T.noise(256, 9, seed, 3)[100][None, :], (n, 1), interpolation=cv2.INTER_CUBIC)
    g = np.exp(-(np.abs(x - .5) / .20) ** 2.4) * (.62 + .50 * s) * (1 - y) ** 1.25 * _st(0, .05, y) * np.clip((.5 - np.abs(x - .5)) / .12, 0, 1)
    return _out((np.clip(g, 0, 1) * 255)[..., None] * np.ones(3))


def light_rays(S, at, yaw=0, tilt=35, w=8, L=30, n=5, node=None, color="#fff0c8", strength=.30, seed=1):
    """a fan of soft light shafts through clouds, trees, a broken roof or a window. at = the middle of the opening they come from (their upper, bright end); they lean `tilt` degrees from straight down towards the direction yaw (0 = towards +z, 90 = +x),
    are spread over w metres and L metres long. strength 0..1 for each. They are seen from every side and never hide anything. A node (origin at the opening) can swing a little (rot y by 2 degrees) or be hidden with scale .001"""
    r = np.random.default_rng(seed + 60)
    mat = "sk_ray_" + _tag(color, round(float(strength), 2))
    S.mat(mat, color, T.get(S.texdir, "sk_ray", tex_ray), 1.0, kind="glow", alpha=strength)
    if node:
        S.node(node, at, (0, yaw, 0))
    base = trs((0, 0, 0) if node else at, (0, 0 if node else yaw, 0))
    for k in range(n):
        q = (k + .5) / n * 2 - 1 + r.uniform(-.10, .10)
        ww, ll = w / n * r.uniform(1.0, 2.1), L * r.uniform(.78, 1.05)
        rows = []
        for v in (0, .34, .67, 1):
            rows.append([(-ww / 2 * (1 + .55 * v), -ll * v, 0), (ww / 2 * (1 + .55 * v), -ll * v, 0)])
        m = sheet(np.array(rows, float))
        m.uv = np.stack([np.tile([0., 1.], 4), np.repeat([1, .66, .33, 0.], 2)], 1)
        for t in (0, 90):                                         # two crossed sheets: it keeps its width from every side
            g = m.move(rot=(0, t, 0)).move((q * w / 2, r.uniform(-.3, .3), r.uniform(-.12, .12) * w), (-tilt + r.uniform(-1.5, 1.5), 0, q * 5.5))
            S.add(Mesh(g.v @ base[:3, :3].T + base[:3, 3], g.i, g.n @ base[:3, :3].T, m.uv), mat, node=node, shadow=False)
    f = base[:3, :3] @ np.array([0, -L * math.cos(math.radians(tilt)), L * math.sin(math.radians(tilt))])
    return {"foot": [round(float(q), 2) for q in f + np.array(at if node else base[:3, 3])], "length": L}


def tex_fog(n=1024, seed=12):
    """a bank of fog from the side: dense and even low down, torn soft billows along its upper edge; it repeats sideways"""
    h = n // 2
    v = np.linspace(1, 0, h)[:, None]
    big, mid, fin = T.noise(h, 2, seed, 3, w=n), T.noise(h, 5, seed + 1, 4, w=n), T.noise(h, 16, seed + 2, 3, w=n)
    top = .46 + .34 * (big - .5) + .30 * (mid - .5)
    a = _st(.34, -.20, v - top) * (.72 + .34 * mid + .10 * (fin - .5)) * _st(.0, .16, v) * _st(1, .86, v)
    x = T.rgb("#ffffff") * (.90 + .10 * np.clip(.5 * mid + .5 * v, 0, 1))[..., None]
    return _out(x, np.clip(a, 0, 1))


def fog_bank(S, at, w=120, d=40, h=6, node="fog", color="#dfe6ee", yaw=0, n=8, dense=.42):
    """low fog lying over water, a field or a marsh: n soft upright layers behind each other that drift slowly by themselves and close up into a bank. at = the middle of its foot, w wide, d deep (towards the viewer), h high; it faces +z turned by yaw. dense = cover of one layer 0..1.
    See-through: solid things stand in it properly, but the drawn people are always painted over it. So keep every person in FRONT of it: at least 2 m nearer to the camera than its front edge (at z + d / 2). Node `fog`: drift it with pos, lift or clear it with scale y"""
    mat = "sk_fog_" + _tag(color, round(float(dense), 2))
    f = T.get(S.texdir, "sk_fog", tex_fog)
    if node:
        S.node(node, at, (0, yaw, 0))
    r = np.random.default_rng(31)
    for k in range(n):
        j = k % 3
        S.mat(f"{mat}_{j}", color, f, 1.0, 1.0, alpha=dense, flow=((.0016, -.0011, .0024)[j], 0))
        z = -d / 2 + d * (k + .5) / n
        ww, hh = w * (1 - .10 * abs(k / max(1, n - 1) * 2 - 1)) * r.uniform(.92, 1.0), h * r.uniform(.72, 1.08) * (1 - .45 * k / n)
        t, v = np.linspace(-1, 1, 41), np.linspace(0, 1, 5)[:, None]
        env = np.clip(1 - np.abs(t) ** 3.2, 0, 1) ** .6           # it thins out to nothing at both ends
        V = np.stack([t * ww / 2 * np.ones_like(v), hh * v * env - .02, z + .8 * np.sin(t * 5 + k) - .10 * hh * v], 2)
        m = sheet(V)
        q = np.tile([0, .86, .5], (len(m.v), 1))
        m.n = q / np.linalg.norm(q, axis=1, keepdims=True)
        m.uv = np.stack([np.tile(t * ww / (h * 9) + k * .37, 5), np.repeat(v[:, 0] * .996 + .002, 41)], 1)
        S.add(m, f"{mat}_{j}", (0, 0, 0) if node else at, (0, 0 if node else yaw, 0), node=node, shadow=False)
    return {"front": round(d / 2, 2), "safe_distance": 2.0, "height": h}


# ---------------------------------------------------------------- planets and stars
def tex_planet(kind="blue", n=1400, lit=-42, seed=8):
    """a whole planet as seen from space, drawn on a ball: "blue" (sea, land, ice, swirling cloud, a thin shell of air), "red" (rust plains, dark basins, craters, an ice cap), "ringed" (banded gas ball with a storm eye and rings), "moon" (grey and cratered). lit = the side the light comes from"""
    edge = {"ringed": .42, "blue": .90, "red": .94, "moon": .97}[kind]
    d, p, cov = _ball(n, edge)
    a = math.radians(lit)
    sun = np.array([math.sin(a) * .93, .36, math.cos(a) * .93], np.float32)
    sun /= np.linalg.norm(sun)
    c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
    g = np.stack([p[..., 0] * c + p[..., 1] * s, p[..., 1] * c - p[..., 0] * s, p[..., 2]], 2)      # its axis leans
    l = p @ sun
    w = g + .45 * (np.stack([_n3(g, .60, seed + k, 4) for k in (1, 2, 3)], 2) - .5)
    fine = _n3(g, .11, seed + 9, 4)
    ex = 0
    if kind == "blue":
        f = _n3(w, .92, seed + 4, 6) + .05 * (fine - .5)
        land = _st(.565, .582, f)[..., None]
        sea = T.rgb("#0b3f92") + (T.rgb("#1f8fc4") - T.rgb("#0b3f92")) * _st(.42, .57, f)[..., None] ** 2
        hi = _st(.60, .78, f)[..., None]
        dry = _st(.42, .62, _n3(g, .5, seed + 12, 4) - .45 * np.abs(np.abs(g[..., 1]) - .38) + .06)[..., None]
        soil = T.rgb("#3f8a3a") * (1 - dry) + T.rgb("#cda962") * dry
        soil = soil * (.80 + .40 * fine)[..., None] * (1 - hi * .55) + T.rgb("#a98a5e") * hi * .55
        x = sea * (1 - land) + soil * land
        ice = _st(.80, .88, np.abs(g[..., 1]) + .10 * (_n3(g, .2, seed + 14, 3) - .5))[..., None]
        x = x * (1 - ice) + T.rgb("#f2f7ff") * ice
        q = np.stack([w[..., 0], w[..., 1] * 2.1, w[..., 2]], 2)
        q = q + .55 * (np.stack([_n3(q, .42, seed + k, 3) for k in (31, 32, 33)], 2) - .5)
        cl = np.clip(_st(.46, .80, .62 * _n3(q, .50, seed + 20, 6) + .38 * _n3(q, .16, seed + 21, 5)) * 1.15, 0, 1)
        for lon, lat, rr, sg in ((.35, .30, .24, 1), (-.45, -.34, .20, -1)):      # two spiral storms
            v = np.array([math.sin(lon), lat, math.cos(lon) * .9], np.float32)
            v /= np.linalg.norm(v)
            e = g - v
            e = e + .10 * rr * (np.stack([_n3(g, .10, seed + k, 3) for k in (41, 42, 43)], 2) - .5) * 4
            dd, an = np.linalg.norm(e, axis=2) / rr, np.arctan2(e[..., 1], e[..., 0])
            tw = _n3(np.stack([np.cos(an + sg * 3.2 * np.log(dd + .08)), np.sin(an + sg * 3.2 * np.log(dd + .08)), dd * .7], 2), .42, seed + 44, 5)      # cloud drawn out along the spiral
            arm = _st(.36, .74, tw + .22 * np.cos(2 * an + sg * 6.4 * np.log(dd + .08)) + .16 - .22 * dd)
            m = _st(1.5, .45, dd)
            cl = cl * (1 - m) + np.clip(arm * _st(1.45, .5, dd) + .8 * _st(.34, .12, dd) - 1.2 * _st(.075, .035, dd), 0, 1) * m
        sh = np.roll(np.roll(cl, int(n * .007) * (1 if lit < 0 else -1), 1), int(n * .004), 0)
        x = x * (1 - .45 * sh[..., None]) * (1 - cl[..., None]) + T.rgb("#ffffff") * (.90 + .10 * fine)[..., None] * cl[..., None]
        hv = sun + np.array([0, 0, 1], np.float32)
        gl = np.clip(p @ (hv / np.linalg.norm(hv)), 0, 1) ** 60
        ex = (gl * .42 * (1 - land[..., 0]) * (1 - cl))[..., None] * T.rgb("#fff2d8")
        air, rim = "#7fc0ff", .85
    elif kind == "red":
        f = _n3(w, .85, seed + 4, 6)
        x = T.rgb("#d9733f") * (1 - _st(.45, .60, f))[..., None] + T.rgb("#eda566") * _st(.45, .60, f)[..., None]
        dk = _st(.54, .66, _n3(w, .62, seed + 7, 5) - .25 * np.abs(g[..., 1] + .1))[..., None]
        x = (x * (1 - .62 * dk) + T.rgb("#5c2f2c") * .62 * dk) * (.82 + .36 * fine)[..., None]
        ice = _st(.86, .91, g[..., 1] + .07 * (_n3(g, .16, seed + 14, 3) - .5))[..., None]
        x = x * (1 - ice) + T.rgb("#fff4ec") * ice
        cr = np.abs(g[..., 1] + .16 + .10 * np.sin(g[..., 0] * 5 + 1) + .05 * (fine - .5))      # one long canyon
        k = _st(.034 * (.4 + fine), .004, cr) * _st(.62, .30, np.abs(g[..., 0] - .10))
        x = x * (1 - .42 * k)[..., None]
        x = x * (1 + _pits(g, 60, seed, .20))[..., None]
        air, rim = "#ffb890", .42
    elif kind == "moon":
        f = _st(.48, .60, _n3(w, .80, seed + 4, 5))[..., None]
        x = (T.rgb("#d8d4cc") * (1 - f) + T.rgb("#8f8c94") * f) * (.80 + .40 * fine)[..., None]
        x = x * (1 + _pits(g, 700, seed, .42, .15, 6))[..., None]
        air, rim = "#ffffff", .0
    else:
        y = g[..., 1] + .030 * (_n3(np.stack([g[..., 0], g[..., 1] * 3, g[..., 2]], 2), .35, seed + 4, 4) - .5)
        tab = np.array([T.rgb(q) for q in ("#a98a78", "#cbb08c", "#e9d3a4", "#c99a6a", "#f2e0b8", "#e0b07a", "#f6e8c8", "#d29a68", "#ecd2a0", "#b98e6e", "#d8bd94", "#9a8478")])
        t = np.clip((y + 1) / 2, 0, .999) * (len(tab) - 1)
        i, q = t.astype(int), _st(.25, .75, t % 1)[..., None]
        x = tab[i] * (1 - q) + tab[np.minimum(i + 1, len(tab) - 1)] * q
        x = x * (.93 + .14 * _n3(np.stack([g[..., 0] * .5, g[..., 1] * 7, g[..., 2] * .5], 2), .30, seed + 5, 4))[..., None]
        v = np.hypot((g[..., 0] - .28) / .17, (g[..., 1] + .30) / .085)
        m = _st(1.1, .75, v)[..., None]
        x = x * (1 - m * .75) + (T.rgb("#c4603c") + 40 * np.sin(v * 9)[..., None]) * m * .75
        air, rim = "#ffe2b0", .30
    day = _st(-.10, .52, l + .03 * (fine - .5))
    x = x * (day * (.90 + .12 * np.clip(l, 0, 1)) + .018)[..., None] * (.70 + .30 * p[..., 2] ** .6)[..., None] + ex * day[..., None]
    if rim:
        fr = (1 - p[..., 2]) ** 3.2 * _st(-.25, .35, l)
        x = x * (1 - .5 * fr * rim)[..., None] + T.rgb(air) * (fr * rim)[..., None]
    x = x * cov[..., None]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    xx, yy = (xx + .5) / n * 2 - 1, 1 - (yy + .5) / n * 2
    if rim:                                                       # the shell of air outside the edge, on the lit side
        u = (xx * sun[0] + yy * sun[1]) / np.maximum(d, 1e-6) / math.hypot(sun[0], sun[1])
        x = x + T.rgb(air) * (np.exp(-np.maximum(d - edge, 0) / (.020 if kind == "blue" else .010)) * (1 - cov) * _st(-.55, .8, u) * rim * _st(1, .96, d))[..., None]
    if kind == "ringed":
        ra, sq = math.radians(16), .30
        rx, ry = xx * math.cos(ra) + yy * math.sin(ra), (yy * math.cos(ra) - xx * math.sin(ra)) / sq
        q = np.hypot(rx, ry) / edge
        prof = np.clip(.62 + .5 * np.sin(q * 41) * .4 + .5 * np.sin(q * 97 + 1) * .3 + .25 * np.sin(q * 211), .15, 1)
        op = _st(1.26, 1.30, q) * _st(2.30, 2.26, q) * (1 - .93 * _st(1.90, 1.915, q) * _st(1.975, 1.96, q)) * (.45 + .55 * _st(1.26, 1.6, q)) * prof
        front = (ry < 0) | (d > edge)
        e2 = np.array([-math.sin(ra) * sq, math.cos(ra) * sq, -math.sqrt(1 - sq * sq)])
        P = rx[..., None] * np.array([math.cos(ra), math.sin(ra), 0]) + ry[..., None] * e2      # the ring in space, for the ball's shadow on it
        al = P @ sun
        sha = 1 - .93 * _st(1.02, .93, np.linalg.norm(P - al[..., None] * sun, axis=2) / edge) * _st(.05, -.05, al)
        rc = (T.rgb("#e8d2a6") * (1 - _st(1.5, 2.2, q))[..., None] + T.rgb("#c9b8a4") * _st(1.5, 2.2, q)[..., None]) * sha[..., None]
        o = (op * front)[..., None]
        ry2 = (yy * math.cos(ra) - xx * math.sin(ra) - .10 * edge) / sq
        q2 = np.hypot(rx, ry2) / edge
        band = _st(1.28, 1.34, q2) * _st(2.2, 2.1, q2) * (ry2 < 0) * cov
        x = x * (1 - .55 * band)[..., None]                       # and the ring's shadow on the ball
        x = x * (1 - o) + rc * o
    return _out(x)


def planet(S, az, el, size=40, kind="blue", node="planet", lit=-42, tilt=0, halo=True):
    """a planet hanging in the sky of a space story: kind "blue" (sea, land and swirling cloud of an invented world), "red", "ringed", "moon". size = radius in metres at 380 m (40 = 12 degrees wide; a horizon-filling world: 200 with el -20).
    lit = side the light comes from (-90 left, 0 full, 90 right). For dark looks (starry_night): it glows, and a dark disc behind it hides the stars. Node `planet`: drift with pos, turn slowly with rot z, grow with scale"""
    e = {"ringed": .42, "blue": .90, "red": .94, "moon": .97}[kind]
    t = _tag(kind, int(lit))
    S.mat("sk_planet_" + t, "#ffffff", T.get(S.texdir, "sk_planet_" + t, tex_planet, kind, 1400, lit), 1.0, kind="glow")
    S.mat("sk_planetback", "#03040a", kind="flat")
    _hang(S, node, az, el)
    a = np.linspace(0, 2 * math.pi, 73)
    R = size * .985
    S.add(Mesh(np.vstack([[[0, 0, 0]], np.stack([np.cos(a[:-1]) * R, np.sin(a[:-1]) * R, 0 * a[:-1]], 1)]), [[0, 1 + k, 1 + (k + 1) % 72] for k in range(72)]), "sk_planetback", (0, 0, -1.2), node=node, shadow=False)
    S.add(_quad(2 * size / e, 2 * size / e), "sk_planet_" + t, rot=(0, 0, tilt), node=node, shadow=False)
    if halo:
        c = {"blue": "#3f7fe0", "red": "#c0603a", "ringed": "#b08a5a", "moon": "#8f95a8"}[kind]
        S.mat("sk_planethalo_" + kind, c, T.get(S.texdir, "sk_halo", tex_halo), 1.0, kind="glow", alpha=.16)
        S.add(_quad(4.6 * size, 4.6 * size, dz=-2.0, dx=math.sin(math.radians(lit)) * size * .25), "sk_planethalo_" + kind, node=node, shadow=False)
    return {"az": az, "el": el, "radius": size}


def tex_star(n=128):
    """one star: a hard bright point in a small soft glow, a very faint cross"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    d = np.hypot(x, y)
    g = _st(.20, .08, d) + .30 * np.exp(-(d / .22) ** 2) + .16 * np.exp(-np.abs(x) / .30 - np.abs(y) / .022) + .16 * np.exp(-np.abs(y) / .30 - np.abs(x) / .022)
    return _out((np.clip(g * np.clip((1 - d) / .3, 0, 1), 0, 1) * 255)[..., None] * np.ones(3))


def tex_band(n=2048, seed=14):
    """the band of far stars across a night sky: clouds of light, dark dust lanes, fine star grain; it fades out at its long edges"""
    h = n // 4
    v = np.abs(np.linspace(-1, 1, h))[:, None]
    big, mid, dust = T.noise(h, 2, seed, 4, w=n), T.noise(h, 6, seed + 1, 5, w=n), T.noise(h, 3, seed + 2, 6, w=n)
    vv = np.linspace(-1, 1, h)[:, None] + .30 * (big - .5)
    g = np.exp(-(vv / .34) ** 2) * (.45 + .75 * mid) + .35 * np.exp(-(vv / .13) ** 2)
    g = g * (1 - .82 * _st(.52, .70, dust) * np.exp(-((vv - .04) / .22) ** 2)) * _st(1, .72, v)
    x = np.clip(g, 0, 1.2)[..., None] * (T.rgb("#7f90d8") * (1 - .6 * np.exp(-(vv / .16) ** 2))[..., None] + T.rgb("#ecd2c0") * .6 * np.exp(-(vv / .16) ** 2)[..., None])
    r = np.random.default_rng(seed)
    for _ in range(5200):
        a, b = int(r.integers(0, n)), int(np.clip(r.normal(.5, .17), .03, .97) * h)
        x[b, a] = np.minimum(255, x[b, a] + r.uniform(40, 200))
    return _out(cv2.GaussianBlur(x.astype(np.float32), (0, 0), .7))


def star_field(S, n=1500, seed=1, node="stars", band=True, size=1.0):
    """extra bright stars all over the sky, small and large, white, blue and warm, with the pale band of far stars across it (band=False leaves that out). Use with starry_night, also moonlit_night (n=400, band=False). size = how large the points are.
    Node `stars`: turn it slowly with rot y (or rot x) for a sky that wheels or a flying ship"""
    r = np.random.default_rng(seed + 1200)
    S.node(node, (0, 0, 0))
    S.mat("sk_star", "#ffffff", T.get(S.texdir, "sk_star", tex_star), 1.0, kind="glow")
    B = trs((0, 0, 0), (0, 24, 58))[:3, :3]                       # the plane of the band: x runs along it, y is its pole
    u = r.normal(0, 1, (n * 3, 3))
    k = r.random(n * 3) < .38
    u[k, 1] *= .20
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    u = np.where(k[:, None], u @ B.T, u)
    u = u[u[:, 1] > .02][:n]
    s = (1.0 + 2.8 * r.random(len(u)) ** 6 + 1.0 * r.random(len(u)) ** 2) * 1.6 * size
    c = np.array([(1., 1., 1.), (.70, .82, 1.), (1., .86, .66), (.86, .92, 1.)])[r.choice(4, len(u), p=(.42, .25, .13, .20))] * (.35 + .65 * r.random((len(u), 1)) ** .8)
    c = np.where(s[:, None] > 3.4 * size, np.maximum(c, c / c.max(1, keepdims=True) * .95), c)
    S.scatter(_quad(1, 1), "sk_star", u * 400, rot=np.stack([np.degrees(np.arcsin(u[:, 1])), -np.degrees(np.arctan2(u[:, 0], -u[:, 2])), 0 * s], 1), scale=np.stack([s, s, s], 1), color=c, node=node, shadow=False)
    if band:
        S.mat("sk_band", "#ffffff", T.get(S.texdir, "sk_band", tex_band), 1.0, kind="glow", alpha=.20)
        a, e = np.meshgrid(np.linspace(0, 2 * math.pi, 121), np.radians(np.linspace(-17, 17, 9)), indexing="ij")
        V = np.stack([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)], 2) * 408 @ B.T
        m = sheet(V)
        m.uv = np.stack([a.ravel() / (2 * math.pi) * 3, (e.ravel() / math.radians(34) + .5) * .996 + .002], 1)
        S.add(m, "sk_band", node=node, shadow=False)
    return {"stars": len(u)}
