"""Things of an old sea war: the sealed clay pot (always the same), its broken remains, snakes that really slither, and a leader's letter.
pot(S, node)          a pot: y = 0 is its foot, H high; a part of its own, to be held, passed and thrown
broken(S, node)       what is left after the smash: the lower half lying open, big sherds, the lid
snake(S, node)        a chain of parts; crawl(node, path, ...) gives the plan keys that make every link follow the head's track
letter(S, node)       an unrolled papyrus with a rude drawing; roll(S, node) the same letter rolled up with its ribbon"""
import math

import cv2
import numpy as np

import props as P
import tex as T
from kit import Mesh, cyl, lathe, many, sheet, sphere, tube

H, R = .62, .245
OUT = np.array([(.001, 0), (.105, 0), (.125, .02), (.150, .06), (.205, .15), (.240, .26), (.245, .34), (.225, .42), (.175, .485), (.125, .515), (.112, .545), (.122, .575), (.140, .590)])


def pot_tex(n=1024, seed=4):
    """burnt orange clay with black bands: a running wave, a row of teeth, a zigzag. v = 0 at the foot"""
    r = np.random.default_rng(seed)
    x = T.paint("#d2703a", "#a94e27", "#ee9a58", np.clip(T.noise(n, 5, seed, 4) * .7 + .15 + .16 * T.strokes(n, 1500, 200, 6, 0, .05, seed), 0, 1)).astype(np.float32).copy()
    k = (38, 26, 32)
    Y = lambda v: int((1 - v) * n)
    for a, b in ((0, .085), (.335, .355), (.62, .64), (.90, 1.0)):
        x[Y(b):Y(a)] = k
    m = 12
    for j in range(m + 1):                                         # wave
        c = (int((j + .5) * n / m), Y(.47))
        cv2.ellipse(x, c, (32, 48), 0, 170, 450, k, 15, cv2.LINE_AA)
        cv2.line(x, (c[0] - 32, c[1]), (c[0] - 62, c[1] + 42), k, 15, cv2.LINE_AA)
    for j in range(24):                                            # teeth
        a = j * n / 24
        cv2.fillPoly(x, [np.int32([(a, Y(.64)), (a + n / 24, Y(.64)), (a + n / 48, Y(.74))])], k, cv2.LINE_AA)
        cv2.fillPoly(x, [np.int32([(a, Y(.085)), (a + n / 24, Y(.085)), (a + n / 48, Y(.20))])], k, cv2.LINE_AA)
    x *= (1 + .16 * (T.noise(n, 40, seed + 1, 3) - .5))[..., None]
    for _ in range(60):
        cv2.circle(x, (int(r.integers(0, n)), int(r.integers(0, n))), int(r.integers(2, 6)), (232, 160, 104), -1, cv2.LINE_AA)
    return T.done(x)


def skin_tex(n=512, seed=6):
    """a viper from above: u along the body, v round it; dark zigzag along the back, pale belly, scales"""
    y, x = np.mgrid[0:n, 0:n] / n
    im = np.ones((n, n, 3), np.float32) * T.rgb("#a3b83a")
    b = np.abs(y - .5)                                             # 0 on the back
    z = np.abs((x * 2) % 1 - .5) * 2                               # zigzag
    im[np.abs(y - .5 - (z - .5) * .20) < .085] = T.rgb("#3a2230")
    im[((b - .255) / .040) ** 2 + ((((x * 4) % 1) - .5) / .24) ** 2 < 1] = T.rgb("#4a4a24")         # soft spots along the side
    im[b > .37] = T.rgb("#f4e6b0")
    s = (np.sin((x * 26 + y * 26) * 2 * np.pi) * np.sin((x * 26 - y * 26) * 2 * np.pi))
    return T.done(im * (1 + .10 * s)[..., None])


def letter_tex(n=1024, seed=8):
    """a rude letter: a donkey with a crown, its tongue out; scribbled lines and a thumb print"""
    w, h = 768, n
    x = T.paint("#ecd7a4", "#cfae70", "#faeecb", np.clip(T.noise(n, 6, seed, 5)[:, :w] * .8 + .12, 0, 1)).astype(np.float32).copy()
    x *= (1 + .05 * np.sin(np.arange(w) * .5))[None, :, None] * (1 + .04 * np.sin(np.arange(h) * .42))[:, None, None]
    x = T.done(x).copy()
    k, L = (52, 34, 44), cv2.LINE_AA
    f = lambda p, c: cv2.fillPoly(x, [np.int32(p)], c, L)
    o = lambda p, t=9, close=True: cv2.polylines(x, [np.int32(p)], close, k, t, L)
    for sd in (-1, 1):                                             # ears
        c = 384 + sd * 118
        e = [(c - sd * 28, 330), (c + sd * 66, 150), (c + sd * 88, 176), (c + sd * 56, 330)]
        f(e, (150, 132, 140)); o(e)
        f([(c + sd * 6, 312), (c + sd * 62, 190), (c + sd * 40, 312)], (232, 160, 160))
    a = np.linspace(0, 2 * np.pi, 60)
    hd = np.stack([384 + 150 * np.cos(a), 420 + 170 * np.sin(a)], 1)
    f(hd, (150, 132, 140)); o(hd)
    mz = np.stack([384 + 128 * np.cos(a), 560 + 88 * np.sin(a)], 1)
    f(mz, (226, 206, 196)); o(mz)
    for sd in (-1, 1):                                             # eyes looking at each other, nostrils
        cv2.circle(x, (384 + sd * 62, 392), 40, (255, 250, 240), -1, L); cv2.circle(x, (384 + sd * 62, 392), 40, k, 8, L)
        cv2.circle(x, (384 + sd * 40, 400), 15, k, -1, L)
        cv2.ellipse(x, (384 + sd * 50, 536), (13, 20), 0, 0, 360, k, -1, L)
    cv2.ellipse(x, (384, 578), (78, 34), 0, 10, 170, k, 9, L)
    t = [(384, 606), (440, 600), (452, 680), (424, 706), (394, 680)]
    f(t, (226, 84, 84)); o(t, 8)
    c = [(262, 290), (246, 168), (318, 226), (384, 140), (450, 226), (522, 168), (506, 290)]
    f(c, (240, 186, 60)); o(c, 10)
    for q in ((246, 168), (384, 140), (522, 168)):
        cv2.circle(x, q, 15, (214, 60, 50), -1, L); cv2.circle(x, q, 15, k, 6, L)
    r = np.random.default_rng(seed)
    for j in range(4):                                             # scribble that is no real writing
        u = np.linspace(110, 658 - (170 if j == 3 else 0), 90)
        cv2.polylines(x, [np.int32(np.stack([u, 780 + 52 * j + 13 * np.sin(u * .16 + j) * np.sin(u * .043 + j * 2) + r.normal(0, 2, 90)], 1))], False, k, 8, L)
    return x


def mats(S):
    P.mats(S)
    if "pt_clay" in S.mats:
        return
    g = lambda n, f, *a, **k: T.get(S.texdir, n, f, *a, **k)
    S.mat("pt_clay", "#ffffff", g("pt_clay", pot_tex), 1.0, .55, bump=.35)
    S.mat("pt_in", "#8f4526", rough=.9)
    S.mat("pt_edge", "#e79a62", rough=.9)
    S.mat("pt_lid", "#ffffff", g("pt_lid", T.planks, "#cf9455", 1024, 5, 41), .5, .8, bump=.4)
    S.mat("pt_rope", "#e6cf98", rough=.95)
    S.mat("pt_seal", "#c9262c", rough=.35)
    S.mat("sn_skin", "#ffffff", g("sn_skin", skin_tex), 1.0, .38)
    S.mat("sn_head", "#8fa532", rough=.4)
    S.mat("sn_dark", "#3a2230", rough=.4)
    S.mat("sn_eye", "#ffd23a", rough=.2, emit=.35)
    S.mat("sn_tongue", "#e8324a", rough=.4)
    S.mat("lt_page", "#ffffff", g("lt_page", letter_tex), 1.0, .9)
    S.mat("lt_back", "#e2c98f", rough=.95)
    S.mat("lt_ribbon", "#c9262c", rough=.6)


def _round(prof, seg=30, v1=None):
    m = lathe(prof, seg)
    a = np.arctan2(m.v[:, 2], m.v[:, 0]) / (2 * np.pi) + .5
    m.uv = np.stack([a, m.v[:, 1] / (v1 or .59)], 1)
    n = len(prof)                                                  # the seam: the last column belongs to u = 1
    if len(m.v) == n * (seg + 1):
        k = m.v.reshape(-1, n, 3) if np.ptp(m.v[:n, 1]) > .01 else None
        if k is not None:
            m.uv[:, 0] = np.repeat(np.linspace(0, 1, seg + 1), n)
        else:
            m.uv[:, 0] = np.tile(np.linspace(0, 1, seg + 1), n)
    return m


def _reddle(sg):
    t = np.linspace(0, 1, 11)
    return tube(np.stack([sg * (.125 + .150 * np.sin(np.pi * t) ** .75 + .075 * t), .555 - .205 * t, t * 0], 1), [.022] * 11, 8)


def pot_parts(lid=True):
    o = [(_round(OUT), "pt_clay", .013), (_reddle(1), "pt_clay_h", .010), (_reddle(-1), "pt_clay_h", .010)]
    if lid:
        o += lid_parts(.585)
    return o


def lid_parts(y):
    a = np.linspace(0, 2 * np.pi, 41)
    o = [(cyl(.150, .034, .150, 24).move((0, y, 0)), "pt_lid", .011), (sphere(.036, 12, 8).move((0, y + .055, 0)), "pt_lid", .008)]
    for b in (0, math.pi / 2):                                     # cords over the lid, tied under the rim
        q = np.array([(.118, y - .055), (.158, y - .012), (.156, y + .036), (.04, y + .046), (-.04, y + .046), (-.156, y + .036), (-.158, y - .012), (-.118, y - .055)])
        o.append((tube(np.stack([q[:, 0] * math.cos(b + .6), q[:, 1], q[:, 0] * math.sin(b + .6)], 1), .0095, 6), "pt_rope", .004))
    o.append((tube(np.stack([np.cos(a) * .120, a * 0 + y - .050, np.sin(a) * .120], 1), .014, 6), "pt_rope", .005))
    o.append((cyl(.050, .018, .044, 18).move((0, 0, 0), (90, 0, 0)).move((0, y - .060, .122)), "pt_seal", .008))      # the red wax seal faces front
    o.append((tube([(.0, y - .05, .125), (.03, y - .16, .185)], .007, 5), "pt_rope", .003))
    return o


def pot(S, node, at=(0, 0, 0), rot=(0, 0, 0), lid=True, parent=None, lidnode=None):
    mats(S)
    if "pt_clay_h" not in S.mats:
        S.mat("pt_clay_h", "#4a2a26", rough=.55)
    S.node(node, at, rot, parent=parent) if parent else S.node(node, at, rot)
    for m, mat, ink in pot_parts(lid and not lidnode):
        S.add(m, mat, node=node, ink=ink * .8, edge=0, keep_ink=True)
    if not lid or lidnode:                                         # you look into it: dark inside, thick rim
        S.add(P.both(lathe([(.001, .05), (.12, .07), (.215, .26), (.215, .36), (.14, .49), (.105, .54), (.128, .588)], 24)), "pt_in", node=node)
    if lidnode:
        S.node(lidnode, (0, .585, 0), parent=node)
        for m, mat, ink in lid_parts(0):
            S.add(m, mat, node=lidnode, ink=ink)


def heap(S, spots, node=None):
    """many pots at once for stacks and far decks: [(x, y, z, turn)]"""
    mats(S)
    if "pt_clay_h" not in S.mats:
        S.mat("pt_clay_h", "#4a2a26", rough=.55)
    pl = [((x, y, z), (0, a, 0), 1) for x, y, z, a in spots]
    k = dict(node=node) if node else {}
    for m, mat, ink in pot_parts():
        S.add(many(m, pl), mat, ink=ink * .55, edge=0, keep_ink=True, **k)


def _sherd(a0, a1, v0, v1, seed, jag=True):
    """a curved piece of the wall with thickness"""
    r = np.random.default_rng(seed)
    nu, nv = 9, 7
    a, v = np.meshgrid(np.linspace(a0, a1, nu), np.linspace(v0, v1, nv))
    if jag:
        a[:, 0] += r.uniform(-.10, .10, nv); a[:, -1] += r.uniform(-.10, .10, nv)
        v[-1] += r.uniform(-.055, .045, nu); v[0] += r.uniform(-.03, .03, nu) if v0 > .02 else 0
    q = np.interp(v, OUT[1:, 1], OUT[1:, 0])
    o = np.stack([np.cos(a) * q, v, np.sin(a) * q], 2)
    i = np.stack([np.cos(a) * (q - .020), v, np.sin(a) * (q - .020)], 2)
    A = sheet(o); A.uv = np.stack([(a / 6.283) % 1, v / .59], 2).reshape(-1, 2)
    B = sheet(i)
    rim = [np.concatenate([w[0], w[:, -1], w[-1, ::-1], w[::-1, 0]]) for w in (o, i)]
    return A, B, sheet(np.array(rim)), o.reshape(-1, 3).mean(0)


def broken(S, node, at=(0, 0, 0), rot=(0, 0, 0), seed=1, lid=True, parts=False):
    """the open lower half on its side, five big sherds round it, the lid. Lies on y = 0. parts=True: every sherd its own node <node>_0.. so that it can twitch"""
    mats(S)
    S.node(node, at, rot)
    r = np.random.default_rng(seed)

    def piece(q, pos, turn, name):
        A, B, C, c = q
        n = node
        if parts:
            n = f"{node}_{name}"
            S.node(n, pos, parent=node)
        for m, mat, ink in ((P.both(A), "pt_clay", .010), (P.both(B), "pt_in", 0), (P.both(C), "pt_edge", .004)):
            m = m.move(tuple(-c)).move((0, 0, 0), turn)
            S.add(m.move((0, 0, 0) if parts else pos), mat, node=n, ink=ink)
    A, B, C, c = _sherd(0, 6.2, .012, .30, seed * 7)
    n = f"{node}_b" if parts else node
    if parts:
        S.node(n, (0, .20, 0), parent=node)
    for m, mat, ink in ((P.both(A), "pt_clay", .011), (P.both(B), "pt_in", 0), (P.both(C), "pt_edge", .004), (cyl(.105, .02, .10, 20), "pt_clay", .008)):
        m = m.move((0, -.15, 0)).move((0, 0, 0), (0, 0, -74))      # lies on its side, open to +x
        S.add(m if parts else m.move((0, .235, 0)), mat, node=n, ink=ink)
    for k in range(5):
        a = k * 1.256 + r.uniform(-.3, .3)
        d = r.uniform(.40, .66)
        q = _sherd(k * 1.2, k * 1.2 + r.uniform(.8, 1.25), .32, .56, seed * 11 + k)
        nrm = math.degrees(k * 1.2 + .5)
        piece(q, (math.cos(a) * d, .055, math.sin(a) * d), (0, nrm, 84 + r.uniform(-9, 9)), f"s{k}")
    if lid:
        a = r.uniform(0, 6.28)
        for m, mat, ink in lid_parts(0)[:2]:
            S.add(m.move((0, 0, 0), (12, 0, 0)).move((math.cos(a) * .72, .03, math.sin(a) * .72)), mat, node=node, ink=ink)




# ---------------------------------------------------------------- snakes
LINKS, STEP = 15, .088                                             # 1.3 m long


def _thick(s):
    """half the thickness along the body, 0 = neck, 1 = tail"""
    return .056 * np.interp(s, [0, .07, .25, .6, .85, 1], [.62, .74, 1.0, .92, .50, .10])


def _head(S, node):
    q = [(-.050, .030, .026), (-.02, .042, .030), (.018, .058, .034), (.055, .050, .030), (.092, .034, .022), (.115, .014, .012)]
    a = np.linspace(0, 2 * np.pi, 17)
    V = np.array([np.stack([np.full(17, x), np.sin(a) * h + .012 * (h > .02), np.cos(a) * w], 1) for x, w, h in q])
    m = sheet(V)
    m = m if ((m.v - [0.03, 0, 0]) * m.n).sum(1).mean() > 0 else Mesh(m.v, m.i[:, ::-1])
    S.add(m, "sn_head", node=node, ink=.009)
    S.add(tube([(.020, .044, -.022), (.052, .043, -.034), (.012, .050, 0), (.052, .043, .034), (.020, .044, .022)], .0075, 5), "sn_dark", node=node)
    for s in (-1, 1):
        S.add(sphere(.0135, 10, 7).move((.060, .028, s * .038)), "sn_eye", node=node, ink=.004)
        S.add(sphere(.0070, 8, 6).move((.067, .030, s * .0475)), "sn_dark", node=node)
    for s in (-1, 1):
        S.add(tube([(.108, .004, 0), (.150, .006, 0), (.182, .012, s * .017)], [.005, .0045, .002], 5), "sn_tongue", node=node)


def snake(S, node, at=(0, -60, 0), size=1.0):
    """the head is <node>, the links <node>_1 .. ; all lie parked until crawl() or curl() gives them keys"""
    mats(S)
    S.node(node, at)
    if size != 1:
        pass
    _head(S, node)
    for k in range(1, LINKS):
        S.node(f"{node}_{k}", at)
        s0, s1 = (k - 1) / (LINKS - 1), k / (LINKS - 1)
        xs = np.linspace(.056, -.056, 5)                           # a little longer than the step, so the joints never open
        r = np.array([float(_thick(np.clip(s0 + (s1 - s0) * (.5 - x / STEP), 0, 1))) for x in xs])
        a = np.linspace(0, 2 * np.pi, 13)
        V = np.array([np.stack([np.full(13, x), np.cos(a) * q * .86, np.sin(a) * q], 1) for x, q in zip(xs, r)])
        m = sheet(V)
        m = m if (m.v[:, 1:] * m.n[:, 1:]).sum(1).mean() > 0 else Mesh(m.v, m.i[:, ::-1])
        m.uv = np.stack([np.repeat((k + .5 - xs / STEP) / 4.0, 13), np.tile(np.where(a <= np.pi, .5 - a / np.pi * .5, (a - np.pi) / np.pi * .5) % 1, 5)], 1)
        m.uv[:, 1] = np.tile(.5 + np.where(a <= np.pi, a, a - 2 * np.pi) / (2 * np.pi) * .98, 5)
        S.add(m, "sn_skin", node=f"{node}_{k}", ink=.008 if k < LINKS - 2 else .004)
        S.add(sphere(float(_thick(s0)) * .97, 10, 7).move((STEP / 2, 0, 0), (0, 0, 0), (1, .86, 1)), "sn_head", node=f"{node}_{k}")


def _track(path, wave=.055, length=.52):
    """a fine line through the points with the sideways swing of a snake laid on it"""
    p = np.asarray(path, float)
    from scipy.interpolate import PchipInterpolator
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.arange(0, d[-1], .02)
    q = PchipInterpolator(d, p)(s)
    t = np.gradient(q, axis=0)
    n = np.stack([-t[:, 2], t[:, 0] * 0, t[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    flat = np.clip(1 - np.abs(t[:, 1]) / (np.linalg.norm(t, axis=1) + 1e-9) * 1.4, 0, 1)      # no swing where it climbs
    q = q + n * (wave * np.sin(s * 2 * np.pi / length) * flat)[:, None]
    D = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return D, q


def crawl(node, path, start, speed=.55, at=0.0, secs=2.0, step=1 / 15, raise_=0.0, wave=.055, y=.040, hold=None):
    """plan keys: the head runs along the path from `start` metres on, every link goes exactly where the head went before: no sliding sideways.
    path has to begin at least 1.3 m before start. speed m/s or a function of time giving metres since the start; raise_ lifts the neck"""
    D, Q = _track(path, wave)
    pos = lambda s: np.array([np.interp(s, D, Q[:, c]) for c in range(3)])
    n = int(math.ceil(secs / step)) + 1
    o = {}
    run = speed if callable(speed) else (lambda t: speed * t)
    for k in range(LINKS):
        ks, last = [], None
        for j in range(n):
            t = min(secs, j * step)
            s = min(start + run(t), D[-1] - .02)
            if k == 0:
                a, b = pos(s - .05), pos(s + .02)
                p = pos(s)
            else:
                a, b = pos(s - k * STEP - STEP / 2 + 0), pos(s - k * STEP + STEP / 2)
                p = (a + b) / 2
            up = raise_ * max(0, 1 - k / 4.0) ** 1.4
            d = b - a
            if raise_ and k:
                d = d + [0, (raise_ * max(0, 1 - (k - .5) / 4.0) ** 1.4 - raise_ * max(0, 1 - (k + .5) / 4.0) ** 1.4), 0]
            yaw = math.degrees(math.atan2(-d[2], d[0]))
            if last is not None:
                yaw = last + (yaw - last + 180) % 360 - 180
            last = yaw
            pit = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
            q = dict(at=round(at + t, 3) if j else -5, pos=[round(float(p[0]), 4), round(float(p[1]) + y + up, 4), round(float(p[2]), 4)], rot=[0, round(yaw, 2), round(pit, 2)])
            if j:
                q.update(at=round(at + (j - 1) * step, 3), dur=round(step, 4), ease="linear")
            ks.append(q)
        o[node if k == 0 else f"{node}_{k}"] = ks
    return o


def coiled(S, at, yaw=0, seed=1, size=1.0, node=None, turns=2.1):
    """a snake at rest in loose rings with its head up, one solid piece, for the crowd of snakes"""
    mats(S)
    a = np.linspace(0, turns * 2 * np.pi, 70)
    s = a / a[-1]
    rr = (.27 - .17 * s) * size
    y = .04 * size + .085 * s ** 1.5 * size + .20 * np.clip((s - .84) / .16, 0, 1) ** 1.3 * size
    p = np.stack([np.cos(a) * rr, y, np.sin(a) * rr], 1)
    c, z = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    p = p @ np.array([[c, 0, -z], [0, 1, 0], [z, 0, c]]) + np.asarray(at, float)
    m = tube(p, _thick(1 - s) * size, 11, caps=False)
    n = len(m.v) // 70
    if n * 70 == len(m.v):
        c_ = m.v.reshape(70, n, 3)[:, :n - 1].mean(1)              # which way each point looks from the middle of the body: up = the back with its zigzag
        tg = np.gradient(c_, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        up = np.array([0, 1.0, 0]) - tg * tg[:, [1]]; up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-9
        o = m.v - np.repeat(c_, n, 0)
        ang = np.arctan2((o * np.repeat(np.cross(tg, up), n, 0)).sum(1), (o * np.repeat(up, n, 0)).sum(1))
        m.uv = np.stack([np.repeat(s * 7, n), .5 + ang / (2 * np.pi) * .98], 1)
    k = dict(node=node) if node else {}
    S.add(m, "sn_skin", ink=.008, **k)
    d = p[-1] - p[-4]
    old = getattr(S, "into", None)
    yw = math.degrees(math.atan2(-d[2], d[0]))
    hd = f"{node or 'coil'}_h{int(abs(at[0]) * 977 + abs(at[2]) * 131 + seed) % 99991}"
    S.node(hd, tuple(p[-1] + [0, .01, 0]), (0, yw, 6), **(dict(parent=node) if node else {}))
    _head(S, hd)


# ---------------------------------------------------------------- the letter
def letter(S, node, at=(0, -60, 0), rot=(0, 0, 0), parent=None):
    """open: .50 wide, .66 high, both ends still curled round their sticks; the drawing faces +z; the pivot is the middle"""
    mats(S)
    S.node(node, at, rot, **(dict(parent=parent) if parent else {}))
    v = np.linspace(0, 1, 26)
    z = .035 * np.sin((v - .5) * np.pi) ** 2 + .012 * np.sin(v * 9)
    for off, mat, flip in ((.004, "lt_page", 0), (-.004, "lt_back", 1)):
        G = np.array([np.stack([np.full(26, x), (v - .5) * .62, z + off], 1) for x in np.linspace(-.24, .24, 7)])
        m = sheet(G)
        want = 1 if not flip else -1
        m = m if m.n[:, 2].mean() * want > 0 else Mesh(m.v, m.i[:, ::-1])
        m.uv = np.stack([np.repeat(np.linspace(0, 1, 7), 26), np.tile(v, 7)], 1)
        S.add(m, mat, node=node, ink=.010 if flip else 0)
    for y, zz in ((.325, z[-1]), (-.325, z[0])):
        S.add(cyl(.030, .50, .030, 14).move((0, -.25, 0)).move((0, 0, 0), (0, 0, 90)).move((0, y, zz)), "lt_back", node=node, ink=.009)
        S.add(cyl(.013, .60, .013, 10).move((0, -.30, 0)).move((0, 0, 0), (0, 0, 90)).move((0, y, zz)), "wood_dark", node=node, ink=.006)
        for s in (-1, 1):
            S.add(sphere(.022, 10, 7).move((s * .305, y, zz)), "brass", node=node, ink=.006)


def roll(S, node, at=(0, -60, 0), rot=(0, 0, 0), parent=None):
    """rolled up with a red ribbon and seal; it stands along y, the pivot is the middle"""
    mats(S)
    S.node(node, at, rot, **(dict(parent=parent) if parent else {}))
    S.add(cyl(.050, .46, .050, 18).move((0, -.23, 0)), "lt_back", node=node, ink=.010)
    S.add(cyl(.014, .56, .014, 10).move((0, -.28, 0)), "wood_dark", node=node, ink=.006)
    for y in (-.285, .285):
        S.add(sphere(.024, 10, 7).move((0, y, 0)), "brass", node=node, ink=.006)
    S.add(cyl(.054, .034, .054, 18).move((0, -.017, 0)), "lt_ribbon", node=node, ink=.006)
    S.add(cyl(.030, .016, .028, 14).move((0, 0, 0), (90, 0, 0)).move((0, 0, .050)), "lt_ribbon", node=node, ink=.005)
