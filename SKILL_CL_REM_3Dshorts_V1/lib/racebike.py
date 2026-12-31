"""A racing motorbike of the 1930s with one tall finned cylinder, bevel-driven camshaft, girder fork and rigid rear. Every name starts with nt_.

Metres. Nose to +x, y up, the rider's right hand is +z, ground y = 0, origin on the ground half-way between the wheels.
Both axles lie .71 m from the middle and .34 m high (the tyre radius). Rolling forward turns the wheels by -168.5 degrees a metre about z.
"""
import math
import os

import cv2
import numpy as np
from scipy import ndimage

import forge as FG
import motors as MO
import tex as T
import wheels as W
from kit import Mesh, box, cyl, lathe, many, sheet, sphere, trs, tube
from wheels import Prof, Solid, crv, rbox, rmax, rpoly, smin, xlathe, zlathe

PI = math.pi
RW = .34                                                          # tyre radius
FA, RA = np.array([.71, RW, 0.]), np.array([-.71, RW, 0.])        # front and rear axle
RAKE = 26.0
HD = np.array([.425, .80, 0.])                                    # middle of the steering head
AX = np.array([-math.sin(math.radians(RAKE)), math.cos(math.radians(RAKE)), 0.])      # steering axis, upwards
FW = np.array([AX[1], -AX[0], 0.])                                # square to it, forwards


# ---------------------------------------------------------------- painted surfaces
def tex_enamel(base="#d3d6db", n=1024, seed=5, chip="#6b6259", chips=60, dust="#a8946f", dirty=.35):
    """stove enamel that has raced: fine wiping scratches, a few chips, dust in soft clouds"""
    r = np.random.default_rng(seed)
    x = np.ones((n, n, 3), np.float32) * T.rgb(base)
    x *= (.965 + .07 * T.noise(n, 4, seed, 4))[..., None]
    d = np.clip(T.noise(n, 5, seed + 1, 5) * 2 - .95, 0, 1) * dirty
    x = x * (1 - d[..., None]) + T.rgb(dust) * d[..., None]
    lay = np.zeros((n, n), np.float32)
    for _ in range(170):
        a, L, p = r.normal(.1, .5), r.uniform(20, 130), r.uniform(0, n, 2)
        cv2.line(lay, tuple(int(v) for v in p), (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), float(r.uniform(-.09, .10)), 1, cv2.LINE_AA)
    x *= (1 + lay)[..., None]
    for _ in range(chips):
        p, s = r.uniform(0, n, 2), r.uniform(1.5, 5.5)
        q = np.array([[p[0] + math.cos(a) * s * r.uniform(.5, 1.3), p[1] + math.sin(a) * s * r.uniform(.5, 1.3)] for a in np.linspace(0, 2 * PI, 8)[:-1]])
        cv2.fillPoly(x, [q.astype(np.int32)], tuple(float(v) for v in T.rgb(chip)), cv2.LINE_AA)
    return T.done(x)


def tex_cast(base="#b4b8bd", n=1024, seed=9, oil=.55):
    """sand-cast alloy that sweats oil: grain, brown film in soft patches, dark runs downwards"""
    x = np.ones((n, n, 3), np.float32) * T.rgb(base)
    x *= (.90 + .20 * T.noise(n, 60, seed, 2))[..., None] * (.92 + .16 * T.noise(n, 5, seed + 1, 4))[..., None]
    f = np.clip(T.noise(n, 4, seed + 2, 5) * 2.2 - 1.0, 0, 1) * oil
    x = x * (1 - f[..., None] * .75) + T.rgb("#6a5438") * f[..., None] * .75
    run = np.clip(T.rust_runs(n, 26, seed + 3, 7, 230), 0, 1) * .55 * oil
    x = x * (1 - run[..., None]) + T.rgb("#2c2420") * run[..., None]
    return T.done(x)


def tex_hide(base="#8a4f2a", n=1024, seed=13, worn="#c08a55"):
    """old saddle leather: grain, creases, pale rubbed places"""
    x = np.ones((n, n, 3), np.float32) * T.rgb(base)
    g = T.noise(n, 90, seed, 2)
    x *= (.86 + .28 * g)[..., None]
    w = np.clip(T.noise(n, 4, seed + 1, 4) * 2.1 - .95, 0, 1) * .6
    x = x * (1 - w[..., None]) + T.rgb(worn) * w[..., None]
    x = T.cracks(x, n, 34, T.hx("#4a2816"), seed + 2, 16, 1)
    return T.done(x)


def tex_plan(n=512, seed=17):
    """a rolled paper map: cream with thin roads and a river"""
    r = np.random.default_rng(seed)
    x = np.ones((n, n, 3), np.float32) * T.rgb("#efe3c4")
    x *= (.93 + .12 * T.noise(n, 6, seed, 4))[..., None]
    for c, w, k in (("#7fae9a", 7, 2), ("#c8583c", 4, 5), ("#8a7a5a", 2, 9)):
        for _ in range(k):
            p = r.uniform(0, n, 2)
            a = r.uniform(0, 6.3)
            q = [p]
            for _ in range(26):
                a += r.normal(0, .35)
                q.append(q[-1] + 24 * np.array([math.cos(a), math.sin(a)]))
            cv2.polylines(x, [np.array(q, np.int32)], False, tuple(float(v) for v in T.rgb(c)), w, cv2.LINE_AA)
    return T.done(x)


def mats(S):
    """every material of the bike; safe to call more than once"""
    if "nt_chrome" in S.mats:
        return
    for n, c, r, m in (("nt_chrome", "#e3e9f0", .12, .92), ("nt_steel", "#a6adb7", .36, .55), ("nt_dull", "#7b7f88", .52, .4), ("nt_red", "#c8211f", .24, .05), ("nt_tyre", "#2b2a2e", .88, 0), ("nt_tread", "#38363a", .93, 0),
                       ("nt_brass", "#dba73f", .24, .75), ("nt_copper", "#c8743e", .28, .7), ("nt_rubber", "#1f1e23", .82, 0), ("nt_cable", "#26242a", .6, 0), ("nt_oil", "#17120f", .08, .1), ("nt_white", "#f3eddb", .34, 0),
                       ("nt_digit", "#17161b", .4, 0), ("nt_chain", "#6d6a66", .38, .6), ("nt_pit", "#141317", .95, 0), ("nt_knob", "#1a191e", .30, 0), ("nt_blue", "#8c8688", .24, .8), ("nt_cord", "#d9c08a", .9, 0), ("nt_mud", "#8d7753", .98, 0),
                       ("nt_far_silver", "#cfd3d9", .28, .2), ("nt_far_black", "#1d1d23", .22, .05), ("nt_far_alloy", "#a9adb3", .5, .4), ("nt_far_seat", "#7d4726", .6, 0)):
        S.mat(n, c, rough=r, metal=m)
    g = lambda name, fn, *a, **k: T.get(S.texdir, "nt_" + name, fn, *a, **k)
    S.mat("nt_silver", "#dfe2e8", g("silver", tex_enamel, "#b4bac3", 1024, 5, "#6d6762", 34, "#9d9074", .20), .60, .20, metal=.34)
    S.mat("nt_black", "#ffffff", g("black", tex_enamel, "#202026", 1024, 6, "#8d8a86", 46, "#6f6350", .22), .55, .20, metal=.05)
    S.mat("nt_iron", "#ffffff", g("iron", tex_cast, "#3d3c42", 1024, 21, .35), .40, .62, metal=.25, bump=.3)
    S.mat("nt_alloy", "#ffffff", g("alloy", tex_cast, "#bcc0c6", 1024, 9, .55), .34, .40, metal=.38, bump=.35)
    S.mat("nt_polish", "#ffffff", g("polish", tex_cast, "#d2d6dc", 1024, 23, .22), .50, .24, metal=.6)
    S.mat("nt_hide", "#ffffff", g("hide", tex_hide, "#8a4f2a", 1024, 13), .32, .56, bump=.45)
    S.mat("nt_hide_dk", "#ffffff", g("hide_dk", tex_hide, "#4f2f1f", 1024, 14, "#8a5a38"), .30, .55, bump=.45)
    S.mat("nt_bag", "#ffffff", g("bag", tex_hide, "#a8703a", 1024, 15, "#d9a868"), .34, .66, bump=.5)
    S.mat("nt_map", "#ffffff", g("map", tex_plan), .34, .85)


# ---------------------------------------------------------------- shapes
def slab(p, th, b=.003, fan=True):
    """a plate in the x-y plane, thickness th along z (centred), its edges bevelled by b; p counter-clockwise or not. fan=False for outlines with hollows"""
    p = np.asarray(p, float)
    if .5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.c_[d[:, 1], -d[:, 0]] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    q = p - n * b
    h = th / 2
    c = min(b, h * .9)
    rows = [np.c_[a, np.full(len(p), z)] for a, z in ((q, -h), (p, -h + c), (p, h - c), (q, h))]
    m = sheet(np.array([np.vstack([r, r[:1]]) for r in rows]))
    if fan:
        k = len(q)
        V = np.vstack([q.mean(0)[None], q])
        I = np.array([[0, 1 + j, 1 + (j + 1) % k] for j in range(k)])
    else:
        V, I = q, np.array(FG._ears(q))
    up, dn = np.tile([0, 0, 1.], (len(V), 1)), np.tile([0, 0, -1.], (len(V), 1))
    return m + Mesh(np.c_[V, np.full(len(V), h)], I, up) + Mesh(np.c_[V, np.full(len(V), -h)], I[:, ::-1], dn)


def disc(r, seg=24):
    a = np.linspace(0, 2 * PI, seg, endpoint=False)
    return np.c_[np.cos(a), np.sin(a)] * r


def hull2(a, ra, b, rb, n=12):
    """outline round two circles"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    t = math.atan2(d[1], d[0])
    k = math.acos(np.clip((ra - rb) / L, -1, 1))
    A = np.linspace(t + k, t + 2 * PI - k, n)
    B = np.linspace(t - k, t + k, n)
    return np.vstack([a + np.c_[np.cos(A), np.sin(A)] * ra, b + np.c_[np.cos(B), np.sin(B)] * rb])


def nut(r=.0085, h=.007, dome=True):
    """hexagon nut with the end of its bolt, standing on z = 0, facing +z"""
    m = cyl(r, h, seg=6).flat()
    if dome:
        m = m + lathe([(r * .55, h), (r * .5, h * 1.5), (.0001, h * 1.62)], 6)
    return m.move(rot=(90, 0, 0))


def nuts(spots, r=.0085, h=.007):
    """nuts on both kinds of faces: spots = (x, y, z, side)"""
    return many(nut(r, h), [((x, y, z), (0, 0 if s > 0 else 180, 0), 1) for x, y, z, s in spots])


def coil(a, b, r, turns, w, belly=0.0, seg=10):
    """spring between two points; belly > 0 makes it barrel shaped"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    d /= L
    u = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    t = np.linspace(0, 1, int(turns * seg) + 1)
    q = r * (1 + belly * np.sin(PI * t))[:, None]
    e = np.clip(np.linspace(0, turns, len(t)) - 0, 0, None)
    h = np.interp(e, [0, 1, turns - 1, turns], [0, w * 2 / L, 1 - w * 2 / L, 1])      # flat end turns
    p = a + d * (h * L)[:, None] + (np.cos(t * turns * 2 * PI)[:, None] * u + np.sin(t * turns * 2 * PI)[:, None] * v) * q
    return tube(p, w, 6)


def collar(a, b, r, t=0.0, seg=16):
    """a cast lug round a tube: thicker in the middle, with rounded lips"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    f = np.array([0, .06, .2, .8, .94, 1])
    return tube(a + (b - a) * f[:, None], np.array([r * .86, r * .97, r, r, r * .97, r * .86]) + t, seg)


def chain(path, pitch, w, plate=.0115):
    """roller chain along a closed path (x, y): real side plates, joined by rollers. Returns (plates, rollers)"""
    p = W.dense(np.asarray(path, float), .003, True)
    P = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = int(round(s[-1] / pitch / 2)) * 2
    q = np.array([[np.interp(x, s, P[:, k]) for k in (0, 1)] for x in np.linspace(0, s[-1], n, endpoint=False)])
    L = s[-1] / n
    a = np.linspace(-PI / 2, PI / 2, 3)
    o = np.vstack([np.c_[L / 2 + np.cos(a) * plate / 2, np.sin(a) * plate / 2], [(0, plate * .36)], np.c_[-L / 2 - np.cos(a) * plate / 2, -np.sin(a) * plate / 2], [(0, -plate * .36)]])
    k = len(o)
    I = np.array([[0, j, j + 1] for j in range(1, k - 1)])
    def pl(z0, z1):
        V = np.vstack([np.c_[o, np.full(k, z0)], np.c_[o, np.full(k, z1)]])
        j = np.arange(k)
        jj = (j + 1) % k
        return Mesh(V, np.vstack([I[:, ::-1], I + k, np.stack([j, jj, jj + k], 1), np.stack([j, jj + k, j + k], 1)])).flat()
    out = pl(w / 2, w / 2 + .0026) + pl(-w / 2 - .0026, -w / 2)
    inn = pl(w / 2 - .0028, w / 2 - .0002) + pl(-w / 2 + .0002, -w / 2 + .0028)
    nx = np.roll(q, -1, 0)
    mid, an = (q + nx) / 2, np.degrees(np.arctan2(nx[:, 1] - q[:, 1], nx[:, 0] - q[:, 0]))
    sp = [((m[0], m[1], 0), (0, 0, b), 1) for m, b in zip(mid, an)]
    rol = cyl(plate * .34, w + .007, seg=6, cap=True).move((0, 0, -(w + .007) / 2), (90, 0, 0))
    return many(out, sp[::2]) + many(inn, sp[1::2]), many(rol, [((a_[0], a_[1], 0), (0, 0, 0), 1) for a_ in q])


def sprocket(r, teeth, th, holes=5, hole=.30, hub=.30):
    """toothed wheel in the x-y plane, r = pitch radius, with round windows"""
    p = []
    for k in range(teeth):
        a = 2 * PI * k / teeth
        d = PI / teeth
        for u, v in ((-.62, .945), (-.28, 1.065), (.28, 1.065), (.62, .945)):
            p.append((math.cos(a + u * d) * r * v, math.sin(a + u * d) * r * v))
    hs = [disc(r * hole * .72, 14) + r * .60 * np.array([math.cos(b), math.sin(b)]) for b in (np.arange(holes) + .5) / max(holes, 1) * 2 * PI]
    return FG.holed(p, hs, th)


_FONTS = ("C:/Windows/Fonts/GILB____.TTF", "C:/Windows/Fonts/ROCKB.TTF", "C:/Windows/Fonts/arialbd.ttf")
_GL = {}


def _glyph(text, font):
    if (text, font) not in _GL:
        from PIL import Image, ImageDraw, ImageFont
        f = font if font and os.path.exists(font) else next((q for q in _FONTS if os.path.exists(q)), T.FONT)
        f = ImageFont.truetype(f, 170)
        x0, y0, x1, y1 = f.getbbox(text)
        im = Image.new("L", (x1 - x0 + 40, y1 - y0 + 40), 0)
        ImageDraw.Draw(im).text((20 - x0, 20 - y0), text, font=f, fill=255)
        a = (np.array(im) > 127).astype(np.uint8)
        d = cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
        _GL[text, font] = cv2.GaussianBlur(d, (0, 0), 1.1), y1 - y0, (x1 - x0) / (y1 - y0)
    return _GL[text, font]


def letters(text, h, depth=.012, font=None, step=None, wide=1.0):
    """raised solid letters in the x-y plane, their face at z = 0 looking to +z, middle at 0. depth = how far their sides go back; wide stretches them"""
    d, H, k = _glyph(text, font)
    w = h * k
    s = step or h / 14
    u, v = np.meshgrid(np.linspace(-w / 2 - .004, w / 2 + .004, int(w / s) + 2), np.linspace(-h / 2 - .004, h / 2 + .004, int(h / s) + 2))
    flat = sheet(np.stack([u, v, np.zeros_like(u)], 2))
    q = H / h
    g = lambda p: ndimage.map_coordinates(d, [(h / 2 - p[:, 1]) * q + 20, (p[:, 0] + w / 2) * q + 20], order=1, mode="nearest") / q
    m = MO.clip(flat, g)[0]
    f = m.i if np.cross(m.v[m.i[0, 1]] - m.v[m.i[0, 0]], m.v[m.i[0, 2]] - m.v[m.i[0, 0]])[2] > 0 else m.i[:, ::-1]
    m = Mesh(m.v, f, np.broadcast_to([0., 0, 1], m.v.shape))
    m = m + MO.rim(m, 0, depth)
    return m.move(scale=(wide, 1, 1)) if wide != 1 else m


def st(u, v, z=0.0):
    """a point given in the steering head's own directions: u forwards, v up along the axis"""
    return HD + FW * u + AX * v + np.array([0, 0, z])


def guard(c, r, half, a0, a1, n=22, drop=.012, th=.0035):
    """mudguard round a wheel: outer skin, inner skin, wired edges. angles in degrees from +x"""
    t = np.radians(np.linspace(a0, a1, n))
    u = np.linspace(-1, 1, 9)
    f = lambda q, d: np.array([[c + np.array([math.cos(a) * (r - drop * x * x - d), math.sin(a) * (r - drop * x * x - d), x * half]) for x in u] for a in q])
    out = sheet(f(t, 0)).outward(c)
    inn = sheet(f(t, th))
    k = out.outward(c)
    inn = Mesh(inn.v, inn.i, None) if np.sum(np.cross(inn.v[inn.i[:, 1]] - inn.v[inn.i[:, 0]], inn.v[inn.i[:, 2]] - inn.v[inn.i[:, 0]]) * (inn.v[inn.i[:, 0]] - c)) < 0 else Mesh(inn.v, inn.i[:, ::-1])
    G = f(t, th / 2)
    edge = [tube(np.vstack([G[:, 0], G[-1, 1:-1], G[::-1, -1], G[0, 1:-1][::-1], G[:2, 0]]), .0048, 6, caps=False)]
    return k, inn, edge[0]


# ---------------------------------------------------------------- the wheels
def _wheel(front):
    """one wheel round its own middle, axle along z: [(mesh, material)]. The drum brake sits on the left of the front wheel and on the right of the rear one"""
    out = []
    A = lambda m, mat: out.append((m, mat))
    N = 60
    s, hw = .045, .041 if front else .047
    rc = RW - s
    t = list(np.radians(np.linspace(-128, 128, 21)))
    if front:                                                      # ribbed front tyre: four grooves run round it
        P = []
        g = [-46, -16, 16, 46]
        ang = sorted(set([-128, -112, -95, -80, -66, -56, -31, -24, -8, 0, 8, 24, 31, 56, 66, 80, 95, 112, 128]) | {q + d for q in g for d in (-5, -3, 3, 5)})
        for a in ang:
            k = .0052 if any(abs(a - q) < 3.5 for q in g) else 0
            b = math.radians(a)
            P.append((rc + (s - k) * math.cos(b), (hw - k * .8) * math.sin(b)))
        A(zlathe(P, N), "nt_tyre")
    else:                                                          # block tread behind
        A(zlathe([(rc + (s - .0065 * (abs(a) < .95)) * math.cos(a), (hw - .003 * (abs(a) < .95)) * math.sin(a)) for a in t], N), "nt_tyre")
        n = 58
        b1, b2, b3 = box(.0225, .0085, .024, 0, False), box(.0205, .0085, .019, 0, False), box(.012, .0075, .012, 0, False)
        sp1, sp2, sp3 = [], [], []
        for k in range(n):
            a = 2 * PI * k / n
            tr = lambda m, w, d: None
            sp1.append(((math.cos(a) * (RW - .0043), math.sin(a) * (RW - .0043), 0), (0, 0, math.degrees(a) - 90), 1))
            for sg in (-1, 1):
                a2 = a + PI / n
                e = math.radians(33) * sg
                rr = rc + (s - .0043) * math.cos(e)
                sp2.append((k, sg, a2, rr, (hw - .003) * math.sin(e)))
                e = math.radians(56) * sg
                sp3.append((k, sg, a, rc + (s - .0036) * math.cos(e), (hw - .002) * math.sin(e)))
        A(many(b1, sp1), "nt_tread")
        for bb, sp, tilt in ((b2, sp2, 33), (b3, sp3, 56)):
            ms = {sg: bb.move(rot=(sg * tilt, 0, 0)) for sg in (-1, 1)}
            for sg in (-1, 1):
                A(many(ms[sg], [((math.cos(a) * rr, math.sin(a) * rr, z), (0, 0, math.degrees(a) - 90), 1) for _, g_, a, rr, z in sp if g_ == sg]), "nt_tread")
    for sg in (-1, 1):                                             # two moulded rings on each side wall
        A(W.torus(.300, .0017, 48, 4).move((0, 0, sg * (hw * .995))), "nt_tyre")
    A(zlathe([(.2830, .0330), (.2815, .0362), (.2700, .0352), (.2620, .0300), (.2585, .0170), (.2545, .0140), (.2540, 0), (.2545, -.0140), (.2585, -.0170), (.2620, -.0300), (.2700, -.0352), (.2815, -.0362), (.2830, -.0330)], N), "nt_chrome")
    A(zlathe([(.2532, .0112), (.2526, 0), (.2532, -.0112)], N), "nt_black")
    for sg in (-1, 1):
        A(zlathe([(.2536, sg * .0118 + .0016), (.2534, sg * .0118 - .0016)], N), "nt_red")
    d = -1 if front else 1                                         # side of the drum
    H = lambda prof, seg=36: zlathe(prof, seg) if d > 0 else zlathe(prof, seg).move(rot=(0, 180, 0))
    A(H([(.0001, -.046), (.026, -.046), (.030, -.043), (.0445, -.0415), (.0460, -.0390), (.0445, -.0365), (.030, -.0345), (.0275, -.026), (.0275, .012), (.040, .020), (.078, .0225), (.0875, .0245), (.0885, .0275), (.0865, .0300), (.0835, .0315),
         (.0835, .0355), (.0862, .0370), (.0862, .0395), (.0835, .0410), (.0835, .0450), (.0862, .0465), (.0862, .0490), (.0835, .0505), (.0835, .0560), (.0800, .0585), (.0770, .0585), (.0765, .0540), (.0001, .0540)], 34), "nt_polish")
    sk, nip = [], []
    for j in range(40):
        a = 2 * PI * (j + .5) / 40
        sg = 1 if j % 2 else -1
        tw = math.radians(34 if j % 4 < 2 else -34)
        big = sg == d
        rh, zh = (.0855, d * .0272) if big else (.0425, -d * .0390)
        tw *= .62 if big else 1.15
        p = np.array([math.cos(a + tw) * rh, math.sin(a + tw) * rh, zh + sg * .0016])
        q = np.array([math.cos(a) * .2545, math.sin(a) * .2545, sg * .0045])
        sk.append(tube([p, q], .0024, 5, caps=False))
        e = (p - q) / np.linalg.norm(p - q)
        nip.append(tube([q, q + e * .017], [.0046, .0038], 5, caps=False))
        nip.append(sphere(.0040, 5, 3).move(tuple(p)))
    A(W.shift(sk[0], 0) if len(sk) == 1 else _join(sk), "nt_chrome")
    A(_join(nip), "nt_brass" if front else "nt_steel")
    v = tube([(.2530, 0, 0), (.2380, 0, 0), (.2240, 0, 0)], [.0052, .0042, .0042], 8)
    A(v.move(rot=(0, 0, 100)), "nt_brass")
    A(tube([(.2250, 0, 0), (.2150, 0, 0)], .0056, 8).move(rot=(0, 0, 100)), "nt_knob")
    if front:
        return out
    # rear sprocket on the left, bolted to the hub
    A(sprocket(.0860, 25, .0058, 5, .34).move((0, 0, -.0850)), "nt_steel")
    A(zlathe([(.0001, -.047), (.034, -.047), (.036, -.050), (.036, -.0815), (.0001, -.0815)][::-1], 24).outward((0, 0, -.065)), "nt_polish")
    A(zlathe([(.031, -.0880), (.031, -.0925), (.022, -.0945), (.0001, -.0945)], 20).outward((0, 0, -.08)), "nt_dull")
    A(nuts([(math.cos(a) * .0262, math.sin(a) * .0262, -.0930, -1) for a in np.arange(5) / 5 * 2 * PI], .0052, .0040), "nt_steel")
    return out


def _join(ms):
    """many meshes in one go"""
    n = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + k for m, k in zip(ms, n)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]))


# ---------------------------------------------------------------- the whole machine
class _Bike:
    """records the parts in the bike's own metres; a mesh for a moving part is carried into that part's space"""

    def __init__(s):
        s.R = W.Rec()
        s.R.part("head", tuple(HD), (0, 0, RAKE))
        s.R.part("steer", (0, 0, 0), (0, 0, 0), "head")
        s.M = np.linalg.inv(trs(HD, (0, 0, RAKE)))
        s.R.part("w0", tuple((s.M @ np.r_[FA, 1])[:3]), (0, 0, 0), "steer")
        s.R.part("w1", tuple(RA))
        s.at = {}

    def pivot(s, name, at, rot=(0, 0, 0)):
        s.R.part(name, tuple(float(q) for q in at), rot)
        s.at[name] = np.asarray(at, float)

    def __call__(s, m, mat, part=None, shadow=True):
        if part == "steer":
            m = Mesh(m.v @ s.M[:3, :3].T + s.M[:3, 3], m.i, m.n @ s.M[:3, :3].T, m.uv)
        elif part in s.at:
            m = m.move(tuple(-s.at[part]))
        s.R.add(m, mat, part=part, shadow=shadow)


ENG = np.array([.055, .265, 0.])                                  # crankshaft
GBX = np.array([-.165, .275, 0.])                                 # gearbox shaft
KICK = np.array([-.205, .292, .205])
STAND_UP = -86.0


def _oval(w=.235, h=.180, th=.012, n=30):
    a = np.linspace(0, 2 * PI, n, endpoint=False)
    return slab(np.c_[np.cos(a) * w / 2, np.sin(a) * h / 2], th, .004)


def _plate(b, M, part, number):
    """oval number plate with a raised rim and a raised figure; M(mesh) puts it in place"""
    a = np.linspace(0, 2 * PI, 37)
    b(M(_oval()), "nt_white", part)
    b(M(tube(np.c_[np.cos(a) * .1125, np.sin(a) * .085, np.full(37, .0062)], .0036, 6, caps=False)), "nt_digit", part)
    b(M(nuts([(x, 0, .006, 1) for x in (-.098, .098)], .0050, .003)), "nt_steel", part)
    if number:
        b(M(letters(str(number), .112, .009).move((0, 0, .0125))), "nt_digit", part)


def _build(bags, number):
    b = _Bike()
    k, up = b, np.array([0, 1., 0])
    # -------------------------------------------------- frame: brazed tubes with cast lugs
    seat, foot = np.array([-.225, .655, 0]), np.array([-.262, .200, 0])
    top0, low0 = st(-.004, .060), st(-.004, -.085)
    dn = np.array([.258, .235, 0])
    F = "nt_black"
    k(tube([st(0, -.118), st(0, .100)], .0245, 18), F)
    for v in (-.112, .094):
        k(tube([st(0, v - .010), st(0, v - .006), st(0, v + .006), st(0, v + .010)], [.027, .0305, .0305, .027], 18), F)
    k(tube([top0, seat], .0150, 12), F)
    k(tube([low0, dn], .0165, 12), F)
    k(collar(top0 + (seat - top0) * .015, top0 + (seat - top0) * .13, .0205), F)
    k(collar(low0 + (dn - low0) * .015, low0 + (dn - low0) * .15, .0220), F)
    k(tube([seat + [0, .006, 0], foot], .0155, 12), F)
    k(collar(seat + [0, .030, 0], seat - [.004, .050, 0], .0215), F)
    k(slab(rpoly([(-.030, -.020), (.030, -.020), (.034, .040), (-.034, .040)], .010, 4), .150, .006).move(tuple(dn + [0, -.020, 0])), F)
    k(slab(rpoly([(-.030, -.024), (.028, -.024), (.028, .030), (-.030, .030)], .010, 4), .236, .006).move(tuple(foot + [0, -.006, 0])), F)
    for s in (-1, 1):
        z = np.array([0, 0, s])
        k(tube(crv([dn + z * .062, (.236, .172, s * .068), (.180, .143, s * .070), (-.12, .143, s * .070), (-.215, .160, s * .070), foot + z * .070], 6), .0125, 10), F)
        k(tube(crv([foot + z * .112, (-.42, .247, s * .117), RA + [.055, -.012, s * .118]], 5), [.0135] * 11 if False else .0125, 10), F)
        k(tube(crv([seat + z * .020 + [-.006, -.010, 0], (-.34, .573, s * .066), (-.47, .497, s * .105), RA + [.030, .040, s * .118]], 6), .0112, 10), F)
        k(slab(rpoly([(-.034, -.036), (.062, -.030), (.068, .006), (.046, .052), (.010, .056), (-.034, .012)], .012, 4), .012, .003).move(tuple(RA + z * .118)), F)      # rear fork end
        k(nuts([tuple(RA + z * .124) + (s,)], .0150, .013), "nt_steel")
        k(slab(disc(.0215, 18), .003, .001).move(tuple(RA + z * .1255)), "nt_steel")
        k(tube([RA + [.050, 0, s * .118], RA + [.086, .002, s * .118]], .0045, 6), "nt_steel")                          # chain adjuster
    k(tube([RA + [0, 0, -.125], RA + [0, 0, .125]], .0085, 10), "nt_steel")
    k(tube([(-.405, .560, -.092), (-.405, .560, .092)], .0100, 8), F)
    # -------------------------------------------------- engine: crankcase, cylinder, head, camshaft drive
    f = lambda x, y, z: smin(smin(rmax(np.hypot(x - ENG[0], y - ENG[1]) - .108, np.abs(z) - .053, .016), rbox(x, y, z, (.055, .352, 0), (.066, .026, .048), .014), .03),
                             np.minimum(rbox(x, y, z, (.185, .225, 0), (.060, .024, .032), .012), rbox(x, y, z, (-.050, .195, 0), (.060, .030, .032), .012)), .035)
    k(Solid(f, (-.13, .13, -.08), (.27, .40, .08)).net((.0165, .0165, .0140)), "nt_alloy")
    a = np.radians(np.linspace(0, 360, 61))
    k(tube(np.c_[ENG[0] + np.cos(a) * .1105, ENG[1] + np.sin(a) * .1105, 0 * a], .0042, 6, caps=False), "nt_alloy")      # joint of the two halves
    lug = [(ENG[0] + math.cos(q) * .114, ENG[1] + math.sin(q) * .114) for q in np.radians([-155, -118, -80, -42, 8, 38, 150])]
    for x, y in lug:
        k(tube([(x, y, -.026), (x, y, .026)], .0115, 10), "nt_alloy")
        k(nuts([(x, y, .026, 1), (x, y, -.026, -1)], .0082, .007), "nt_steel")
    fin = lambda w, d, th, r: slab(rpoly([(-w, -d), (w, -d), (w, d), (-w, d)], r, 4), th, .0014).move(rot=(-90, 0, 0))
    cx = ENG[0]
    k(cyl(.066, .150, seg=28).move((cx, .372, 0)), "nt_iron")
    k(slab(rpoly([(-.074, -.066), (.074, -.066), (.074, .066), (-.074, .066)], .020, 5), .013, .002).move((cx, .3835, 0), (-90, 0, 0)), "nt_iron")
    k(many(cyl(.0072, .010, seg=6).flat(), [((cx + x, .390, z), (0, 15, 0), 1) for x in (-.060, .060) for z in (-.052, .052)]), "nt_steel")
    for j in range(7):
        k(fin(.079, .072, .0062, .036).move((cx, .4035 + j * .0163, 0)), "nt_iron")
    k(cyl(.070, .090, seg=28).move((cx, .512, 0)), "nt_alloy")
    for j in range(5):
        w = (.102, .104, .102, .096, .088)[j]
        k(fin(w, .078 - .003 * (j == 4), .0066, .038).move((cx + .004, .5205 + j * .0185, 0)), "nt_alloy")
    for x in (-.052, .052):                                         # long studs through the fins
        for z in (-.050, .050):
            k(tube([(cx + x, .39, z), (cx + x, .612, z)], .0046, 6), "nt_steel")
            k(cyl(.0078, .010, seg=6).flat().move((cx + x, .603, z)), "nt_steel")
    cam = lambda x, y, z: smin(rbox(x, y, z, (cx, .641, .004), (.036, .027, .056), .016), smin(rbox(x, y, z, (cx + .052, .634, 0), (.034, .017, .026), .013), rbox(x, y, z, (cx - .052, .634, 0), (.034, .017, .026), .013), .02), .025)
    k(Solid(cam, (cx - .11, .59, -.07), (cx + .11, .69, .08)).net((.0095, .0085, .0095)), "nt_polish")
    k(nuts([(cx + x, y, .0605, 1) for x, y in ((-.026, .624), (.026, .624), (-.026, .658), (.026, .658))], .0048, .004), "nt_steel")
    for sx in (-1, 1):                                              # hairpin valve springs in the open
        o = np.array([cx + sx * .082, .612, 0])
        for z in (-.030, .030):
            k(coil(o + [0, 0, z - .012], o + [0, 0, z + .012], .0110, 3, .0026), "nt_blue")
            k(tube([o + [-.0105 * sx, 0, z - .012], o + [-.040 * sx, .010, z - .010]], .0024, 5), "nt_blue")
            k(tube([o + [-.0105 * sx, .002, z + .012], o + [-.040 * sx, -.004, z + .010]], .0024, 5), "nt_blue")
        k(tube([o + [0, 0, -.045], o + [0, 0, .045]], .0045, 7), "nt_steel")
    # the bevel drive on the right: lower box, chrome tube, upper box
    zt = .101
    k(slab(hull2((cx, .265), .064, (-.082, .400), .043, 16), .030, .008).move((0, 0, .066)), "nt_polish")                # timing cover, back to the magneto
    q = hull2((cx, .265), .055, (-.082, .400), .034, 6)
    k(nuts([(x, y, .0808, 1) for x, y in q], .0048, .0034), "nt_steel")
    k(zlathe([(.046, .078), (.046, .108), (.041, .1165), (.030, .1205), (.0001, .1215)], 28).move((cx, .265, 0)), "nt_polish")
    k(nuts([(cx + math.cos(q) * .036, .265 + math.sin(q) * .036, .1172, 1) for q in np.arange(5) / 5 * 2 * PI + .3], .0044, .0034), "nt_steel")
    k(lathe([(.030, .285), (.030, .306), (.024, .320), (.0205, .330), (.0205, .337)], 20).move((cx, 0, zt)), "nt_polish")
    hexa = lambda r, h: (cyl(r, h, seg=6).flat() + lathe([(r * .92, h), (r * .80, h + .004), (r * .66, h + .004)], 12))
    k(hexa(.0235, .016).move((cx, .336, zt)), "nt_brass")
    k(cyl(.0142, .235, seg=20).move((cx, .350, zt)), "nt_chrome")
    k(tube([(cx, .470, zt), (cx, .476, zt), (cx, .482, zt)], [.0152, .0168, .0152], 16), "nt_chrome")
    k(hexa(.0235, .015).move((cx, .598, zt), (180, 0, 0)), "nt_brass")
    k(lathe([(.0200, .594), (.0200, .604), (.0260, .616), (.0260, .640)], 20).move((cx, 0, zt)), "nt_polish")
    k(zlathe([(.036, .052), (.036, .116), (.032, .1245), (.022, .1285), (.0001, .1295)], 26).move((cx, .641, 0)), "nt_polish")
    k(nuts([(cx + math.cos(q) * .0275, .641 + math.sin(q) * .0275, .1252, 1) for q in np.arange(4) / 4 * 2 * PI + .5], .0042, .0034), "nt_steel")
    # magneto on its platform behind the cylinder
    mg = np.array([-.082, .400, 0])
    k(slab(rpoly([(-.052, -.006), (.045, -.006), (.045, .006), (-.052, .006)], .004, 3), .100, .002).move(tuple(mg + [0, -.045, -.004])), "nt_alloy")
    k(zlathe([(.0355, .055), (.0370, .050), (.0370, -.030), (.0330, -.034), (.0330, -.050), (.0290, -.057), (.0001, -.058)][::-1], 26).outward((0, 0, 0)).move(tuple(mg)), "nt_dull")
    k(slab(hull2((0, -.004), .044, (0, .012), .042, 14), .046, .006).move(tuple(mg + [0, .004, .010])), "nt_red")
    k(slab(rpoly([(-.018, -.010), (.018, -.010), (.018, .010), (-.018, .010)], .005, 3), .012, .002).move(tuple(mg + [.0, .008, -.057])), "nt_brass")
    k(lathe([(.012, 0), (.0125, .018), (.008, .026), (.0001, .027)], 14).move(tuple(mg + [-.012, .044, -.004])), "nt_knob")
    # sparking plug on the left with its lead
    pg = np.array([cx + .038, .560, -.060])
    k(tube([pg, pg + [.012, .010, -.026]], .0100, 6), "nt_brass")
    k(tube([pg + [.012, .010, -.026], pg + [.024, .021, -.054], pg + [.026, .023, -.060]], [.0075, .0058, .0030], 10), "nt_white")
    k(sphere(.0072, 10, 6).move(tuple(pg + [.027, .024, -.062])), "nt_knob")
    k(tube(crv([pg + [.027, .024, -.062], pg + [.010, .060, -.082], (cx - .070, .622, -.092), (-.085, .560, -.080), (-.098, .480, -.034), tuple(mg + [-.012, .068, -.004])], 7), .0048, 7), "nt_cable")
    # carburettor behind the head, open mouth to the rear, round float chamber on the left
    cy = .566
    k(slab(rpoly([(-.030, -.020), (.030, -.020), (.030, .020), (-.030, .020)], .016, 5), .009, .002).move((cx - .094, cy, 0), (0, 90, 0)), "nt_polish")
    k(xlathe([(.0215, -.150), (.0215, -.046)], 22).move((.0, cy, 0)), "nt_polish")
    k(xlathe([(.0190, -.120), (.0205, -.145), (.0245, -.157), (.0330, -.166), (.0370, -.1675), (.0375, -.1655), (.0350, -.1610), (.0265, -.150), (.0225, -.138), (.0215, -.120)], 28).move((0, cy, 0)), "nt_brass")
    k(xlathe([(.0195, -.122), (.0001, -.122)], 18).move((0, cy, 0), (0, 180, 0), (1, 1, 1)).move((-.244, 0, 0)), "nt_pit")
    mx = -.088
    k(lathe([(.0001, .500), (.013, .500), (.013, .514), (.0245, .518), (.0260, .524), (.0260, .604), (.0285, .606), (.0285, .620), (.0240, .627), (.010, .631), (.0065, .642), (.0001, .643)], 26).move((mx, 0, 0)), "nt_brass")
    k(many(box(.0030, .0135, .0030, 0), [((mx + math.cos(q) * .0285, .6065, math.sin(q) * .0285), (0, -math.degrees(q), 0), 1) for q in np.arange(24) / 24 * 2 * PI]), "nt_brass")
    fc = np.array([-.100, 0, -.066])
    k(tube([(mx, .507, -.004), (mx - .006, .505, -.034), (fc[0], .505, fc[2])], [.0095, .0085, .0110], 10), "nt_brass")
    k(lathe([(.0001, .496), (.010, .496), (.012, .503), (.022, .507), (.0285, .515), (.0295, .522), (.0295, .574), (.0325, .576), (.0325, .586), (.0290, .591), (.014, .596), (.0105, .598), (.0105, .606), (.0045, .608), (.0045, .619), (.0001, .620)], 30).move(tuple(fc)), "nt_polish")
    k(cyl(.0115, .009, seg=6).flat().move((fc[0], .4895, fc[2])), "nt_brass")
    k(many(cyl(.0030, .004, seg=6), [((fc[0] + math.cos(q) * .0265, .588, fc[2] + math.sin(q) * .0265), (0, 0, 0), 1) for q in np.arange(3) / 3 * 2 * PI + .4]), "nt_steel")
    k(tube(crv([(-.030, .706, -.072), (-.032, .672, -.080), (-.062, .640, -.100), (-.120, .600, -.108), (-.142, .545, -.092), (-.120, .496, -.074), (fc[0], .4935, fc[2])], 7), .0050, 8), "nt_copper")
    k(lathe([(.0095, .672), (.0095, .688), (.0130, .690), (.0130, .706)], 6, smooth=False).move((-.030, 0, -.072)), "nt_brass")
    k(slab(rpoly([(-.004, -.005), (.026, -.004), (.026, .004), (-.004, .005)], .003, 3), .004, .001).move((-.030, .681, -.084)), "nt_brass")
    # -------------------------------------------------- gearbox, engine plates, both chains
    k(Solid(lambda x, y, z: rbox(x, y, z, (GBX[0] - .012, .272, -.004), (.066, .074, .066), .026), (-.27, .17, -.09), (-.08, .37, .08)).net((.0150, .0150, .0150)), "nt_alloy")
    k(slab(hull2((GBX[0] - .036, .296), .044, (GBX[0] + .018, .252), .046, 14), .026, .007).move((0, 0, .070)), "nt_polish")
    k(nuts([(x, y, .0825, 1) for x, y in hull2((GBX[0] - .036, .296), .036, (GBX[0] + .018, .252), .038, 4)], .0046, .0034), "nt_steel")
    k(lathe([(.012, 0), (.013, .010), (.008, .013), (.0001, .0135)], 12).move((GBX[0] + .030, .343, .010)), "nt_brass")     # filler
    pl = rpoly([(-.015, .158), (.020, .205), (-.040, .350), (-.125, .372), (-.246, .330), (-.282, .215), (-.262, .172), (-.120, .150)], .016, 4)
    for s in (-1, 1):
        k(slab(pl, .007, .002, fan=False).move((0, 0, s * .0485)), "nt_dull")
        k(nuts([(x, y, s * .052, s) for x, y in ((-.020, .186), (-.050, .335), (-.120, .357), (-.232, .318), (-.262, .214), (-.130, .166))], .0085, .007), "nt_steel")
    zp, zc = -.118, -.0850
    c0, c1, c2 = (cx, ENG[1]), (GBX[0], GBX[1]), (RA[0], RA[1])
    p1, r1 = chain(MO._belt(c0, .0330, c1, .0610, 18), .0165, .0100, .0100)
    k(p1.move((0, 0, zp)), "nt_chain")
    k(r1.move((0, 0, zp)), "nt_steel")
    p2, r2 = chain(MO._belt(c1, .0360, c2, .0860, 22), .0216, .0110, .0125)
    k(p2.move((0, 0, zc)), "nt_chain")
    k(r2.move((0, 0, zc)), "nt_steel")
    k(sprocket(.0330, 12, .0065, 0).move((*c0, zp)), "nt_steel")
    k(sprocket(.0360, 11, .0070, 0).move((*c1, zc)), "nt_steel")
    k(tube([(*c0, -.050), (*c0, zp - .010)], .0140, 12), "nt_steel")
    k(nuts([(*c0, zp - .006, -1)], .0170, .014), "nt_steel")
    k(tube([(*c1, -.060), (*c1, zp)], .0160, 12), "nt_steel")
    cl = lambda prof, mat, seg=36: k(zlathe(prof, seg).move(rot=(0, 180, 0)).move((*c1, zp)), mat)           # clutch: toothed drum, plates, dome with spring cups
    k(sprocket(.0610, 23, .0065, 0).move((*c1, zp)), "nt_steel")
    cl([(.0570, .0030), (.0570, .0230), (.0555, .0245), (.0500, .0245)], "nt_dull")
    k(many(box(.0055, .0200, .0205, .001, False), [((c1[0] + math.cos(q) * .0565, c1[1] + math.sin(q) * .0565, zp - .0135), (0, 0, math.degrees(q)), 1) for q in np.arange(14) / 14 * 2 * PI]), "nt_steel")
    cl([(.0515, .0200), (.0515, .0285), (.0490, .0305), (.0200, .0315), (.0170, .0355), (.0001, .0365)], "nt_polish")
    for q in np.arange(5) / 5 * 2 * PI + .3:
        x, y = c1[0] + math.cos(q) * .0345, c1[1] + math.sin(q) * .0345
        k(zlathe([(.0098, .028), (.0098, .0345), (.0070, .0365), (.0055, .0340), (.0001, .0340)], 14).move(rot=(0, 180, 0)).move((x, y, zp)), "nt_brass")
    sec = [(-.021, 0), (.021, 0), (.0225, .003), (.021, .0055), (-.021, .0055), (-.0225, .003)]
    pg_ = np.vstack([c0 + np.c_[np.cos(q), np.sin(q)] * .0460 for q in [np.radians(np.linspace(20, 98, 7))]] + [np.asarray(c1) + np.c_[np.cos(q), np.sin(q)] * .0740 for q in [np.radians(np.linspace(98, 172, 8))]])
    k(W.sweep(np.c_[pg_, np.full(len(pg_), zp - .004)], sec), "nt_polish")                                           # strip guard over the primary chain
    k(tube([(-.050, .338, -.052), (-.052, .345, zp + .006)], .0050, 6), "nt_steel")
    # rear chain guard: a light strip over the top run
    gp = np.array([(-.255, .336), (-.40, .366), (-.54, .398), (-.66, .4405), (-.735, .4470), (-.790, .4270)])
    gp = crv(np.c_[gp, np.full(len(gp), zc)], 5)
    k(W.sweep(gp, [(-.014, 0), (.014, 0), (.0155, .003), (.014, .0055), (-.014, .0055), (-.0155, .003)]), "nt_black")
    k(tube([(-.470, .383, zc - .010), (-.468, .490, -.100)], .0042, 6), "nt_steel")
    k(tube([(-.735, .445, zc - .008), (-.716, .398, -.112)], .0042, 6), "nt_steel")
    # -------------------------------------------------- exhaust: one bend, long pipe on the right, round silencer, fishtail
    ex = crv([(cx + .070, .553, 0), (cx + .118, .552, .004), (cx + .172, .530, .010), (cx + .196, .468, .020), (cx + .184, .370, .042), (cx + .150, .262, .078), (cx + .085, .190, .118), (cx - .040, .168, .143), (-.140, .168, .150), (-.262, .182, .153)], 5)
    k(tube(ex, .0215, 14), "nt_blue")
    k(xlathe([(.0225, -.006), (.0390, -.004), (.0390, .002), (.0290, .004), (.0290, .007), (.0370, .009), (.0370, .015), (.0290, .017), (.0225, .019)], 26).move((cx + .092, .553, .002)), "nt_polish")
    s0, s1 = np.array([-.250, .180, .153]), np.array([-.660, .236, .160])
    d = (s1 - s0) / np.linalg.norm(s1 - s0)
    L = np.linalg.norm(s1 - s0)
    q = np.array([(0, .0235), (.02, .0245), (.055, .030), (.095, .0465), (.115, .0500), (.125, .0520), (.135, .0500), (.300, .0500), (.310, .0520), (.320, .0500), (.345, .0460), (.385, .0290), (L, .0245)])
    k(tube(s0 + d * q[:, :1], q[:, 1], 28), "nt_chrome")
    k(tube([s0 - d * .012, s0 + d * .016], .0275, 16), "nt_steel")
    k(nuts([tuple(s0 + [0, .028, .008]) + (1,)], .0070, .008), "nt_steel")
    fs = [(.000, .0245, .0245), (.030, .0270, .0215), (.080, .0390, .0160), (.150, .0570, .0125), (.215, .0720, .0110), (.232, .0740, .0125), (.236, .0725, .0100)]
    a = np.linspace(0, 2 * PI, 33)
    n_ = np.cross(d, [0, 0, 1.])
    n_ = n_ / np.linalg.norm(n_) * (1 if np.cross(d, [0, 0, 1.])[1] > 0 else -1)
    sup = lambda v, e: np.sign(v) * np.abs(v) ** e
    G = np.array([[s1 + d * x + n_ * h * sup(math.sin(t_), .75) + np.array([0, 0, w * sup(math.cos(t_), .75)]) for t_ in a] for x, h, w in fs])
    k(sheet(G).outward(s1 + d * .1), "nt_chrome")
    G2 = np.array([[s1 + d * x + n_ * h * sup(math.sin(t_), .75) + np.array([0, 0, w * sup(math.cos(t_), .75)]) for t_ in a] for x, h, w in ((.236, .0725, .0100), (.232, .0695, .0075), (.170, .0560, .0070), (.169, .0010, .0010))])
    m = sheet(G2)
    k(Mesh(m.v, m.i if np.sum(np.cross(m.v[m.i[:, 1]] - m.v[m.i[:, 0]], m.v[m.i[:, 2]] - m.v[m.i[:, 0]]) @ -d) > 0 else m.i[:, ::-1]) if False else W.facing(m, tuple(s1 + d * .3)), "nt_pit")
    tail = s1 + d * .236
    k(tube([tuple(s0 + d * .125 + [0, .050, -.006]), (-.372, .262, .128)], .0065, 6), "nt_steel")
    k(tube([tuple(s0 + d * .310 + [0, .050, -.010]), (-.560, .296, .124)], .0065, 6), "nt_steel")
    k(tube([tuple(s1 + [0, .024, -.006]), tuple(RA + [.034, -.020, .126])], .0060, 6), "nt_steel")
    # -------------------------------------------------- petrol tank: silver, black side panels with red lines, leather knee pads
    out_ = Prof(rpoly([(-.118, .708), (-.122, .790), (-.070, .858), (.060, .892), (.200, .902), (.318, .880), (.368, .815), (.350, .738), (.250, .700), (.050, .698)], [.03, .05, .07, .2, .2, .07, .05, .05, .06, .1], 6))
    hw = lambda x: np.interp(x, [-.13, -.06, .02, .12, .22, .30, .38], [.074, .090, .108, .126, .130, .118, .086])
    B = Solid(lambda x, y, z: rmax(out_(x, y), np.abs(z) - hw(x) + .22 * np.maximum(y - .815, 0) + .10 * np.maximum(.750 - y, 0), .050), (-.16, .66, -.17), (.41, .94, .17))
    tank = B.net((.0165, .0145, .0150))
    pan = rpoly([(-.104, .728), (.255, .722), (.330, .770), (.334, .812), (.270, .848), (.060, .848), (-.070, .822)], [.020, .05, .04, .03, .06, .10, .05], 6)
    P0 = Prof(pan)
    rest = tank
    for s in (-1, 1):
        g = lambda p, s=s: np.where(p[:, 2] * s > .02, -P0(p[:, 0], p[:, 1]), -1.0)
        side, other = MO.clip(rest, g, B)
        k(side, "nt_black")
        rest = other
        loop = np.vstack([pan, pan[:2]])
        for o, w in ((.0, .0036), (-.011, .0014)):
            q = W.dense(loop, .017)
            nq = np.gradient(q, axis=0)
            nq = np.c_[nq[:, 1], -nq[:, 0]] / (np.linalg.norm(nq, axis=1, keepdims=True) + 1e-9)
            c = B.side(q + nq * o, s, .0004, None)
            k(tube(c, w, 4, caps=False), "nt_red")
        kp = rpoly([(-.108, .738), (.030, .734), (.062, .762), (.058, .806), (.010, .832), (-.074, .816)], .022, 6)
        P1 = Prof(kp)
        pad = MO.keep(tank, lambda p, s=s: np.where(p[:, 2] * s > .02, -P1(p[:, 0], p[:, 1]), -1.0), B)
        inn = -P1(pad.v[:, 0], pad.v[:, 1])
        th = .0125 * np.sqrt(np.clip(1 - (1 - np.clip(inn / .014, 0, 1)) ** 2, 0, 1)) + .0015
        k(Mesh(pad.v + pad.n * th[:, None], pad.i), "nt_hide")
        q = W.dense(np.vstack([kp, kp[:2]]), .008)
        nq = np.gradient(q, axis=0)
        nq = np.c_[nq[:, 1], -nq[:, 0]] / (np.linalg.norm(nq, axis=1, keepdims=True) + 1e-9)
        c = B.side(q - nq * .010, s, .0126, None)
        k(_join([tube(c[j:j + 2] * 1.0, .0013, 4) for j in range(0, len(c) - 1, 2)]), "nt_cord")                    # stitches
        k(tube(B.side(q[::2], s, .0012, None), .0030, 5, caps=False), "nt_hide_dk")
    k(rest, "nt_silver")
    t0 = B.top([(.215, 0), (.216, 0)], 0, None)[0]
    k(lathe([(.044, -.010), (.044, .002), (.040, .005), (.040, .010), (.0375, .013), (.0375, .024), (.034, .028), (.012, .031), (.0001, .0315)], 34).move(tuple(t0), (0, 0, -4)), "nt_chrome")
    k(slab(rpoly([(-.048, -.007), (.046, -.007), (.056, 0), (.046, .007), (-.048, .007)], .005, 3), .007, .002).move((0, .034, 0), (90, 0, 0)).move(tuple(t0), (0, 24, -4)), "nt_steel")
    k(tube([t0 + [-.030, .030, .020], t0 + [-.030, .040, .020]], .0060, 8), "nt_steel")
    t1 = B.top([(.105, 0), (.106, 0)], 0, None)[0]
    k(lathe([(.024, -.006), (.024, .004), (.020, .012), (.0001, .014)], 22).move(tuple(t1)), "nt_brass")                 # oil pump cap
    c = []
    for q in np.radians(np.linspace(8, 172, 21)):                   # strap over the tank with a buckle
        e = np.array([0, math.sin(q), -math.cos(q)])
        c.append(B._lay(B.cast([np.array([.030, .775, 0]) + e * .30], -e), .0015)[0])
    c = np.array(c)
    k(_strap(c, B.grad(c), .0135, .0045), "nt_hide_dk")
    k(_buckle().move(tuple(c[10] + [0, .0055, 0]), (0, 90, 0)), "nt_brass")
    # -------------------------------------------------- saddle on springs, pad on the mudguard
    sf = Prof(rpoly([(-.158, .708), (-.168, .738), (-.205, .744), (-.330, .7385), (-.420, .757), (-.468, .778), (-.490, .766), (-.478, .716), (-.400, .690), (-.250, .690)], [.012, .012, .03, .1, .06, .02, .018, .03, .06, .06], 5), .008, .2)
    sw = lambda x: np.interp(x, [-.50, -.46, -.40, -.34, -.27, -.21, -.15], [.104, .126, .134, .118, .072, .040, .028])
    SB = Solid(lambda x, y, z: rmax(sf(x, y + .055 * np.clip(np.abs(z) / .13, 0, 1.2) ** 2.2 * np.clip((-.24 - x) / .12, 0, 1)), np.abs(z) - sw(x), .018), (-.52, .60, -.16), (-.13, .81, .16))
    k(SB.net((.0150, .0135, .0150)), "nt_hide")
    ed = np.array([(x, sw(x) - .006) for x in np.linspace(-.478, -.166, 40)])
    ring_ = np.vstack([np.c_[ed[:, 0], ed[:, 1]], np.c_[ed[::-1, 0], -ed[::-1, 1]], ed[:1]])
    c = SB.top(ring_, .0006, None)
    k(tube(c, .0032, 6, caps=False), "nt_hide_dk")
    k(many(lathe([(.0085, 0), (.0075, .004), (.0001, .006)], 10), [(tuple(q), (0, 0, 0), 1) for q in SB.top([(-.176, 0), (-.462, -.092), (-.470, -.045), (-.472, 0), (-.470, .045), (-.462, .092)], 0, None)]), "nt_brass")
    for x in (-.255, -.345, -.415):
        w = float(sw(x)) * .70
        k(tube(SB.top([(x, z) for z in np.linspace(-w, w, 9)], .0004, None), .0016, 4), "nt_hide_dk")
    k(tube([(-.172, .690, -.014), (-.172, .690, .014)], .0105, 10), "nt_steel")
    k(slab(rpoly([(-.020, -.035), (.016, -.035), (.014, .012), (-.012, .012)], .008, 3), .020, .003).move((-.180, .676, 0)), "nt_black")
    for s in (-1, 1):
        k(coil((-.405, .574, s * .078), (-.412, .694, s * .078), .0205, 6.5, .0046, .28), "nt_chrome")
        k(lathe([(.0001, 0), (.026, 0), (.026, .005), (.016, .011), (.0001, .012)], 18).move((-.405, .566, s * .078)), "nt_steel")
        k(lathe([(.0001, 0), (.014, 0), (.024, .006), (.024, .010), (.0001, .010)], 18).move((-.412, .688, s * .078)), "nt_steel")
    # oil tank on the right, tool box on the left
    ot = rpoly([(-.258, .452), (-.258, .628), (-.352, .634), (-.392, .560), (-.352, .452)], [.018, .018, .022, .03, .03], 5)
    k(slab(ot, .082, .014).move((0, 0, .066)), "nt_silver")
    q = W.dense(np.vstack([ot, ot[:1]]), .012)
    ce = ot.mean(0)
    k(tube(np.c_[ce + (q - ce) * .80, np.full(len(q), .1076)], .0018, 5, caps=False), "nt_red")
    k(lathe([(.019, 0), (.019, .010), (.016, .014), (.0001, .015)], 18).move((-.312, .632, .072)), "nt_brass")
    k(tube(crv([(-.285, .456, .078), (-.286, .415, .080), (-.245, .400, .088), (-.150, .352, .096), (-.060, .235, .094), (-.022, .215, .070)], 6), .0062, 8), "nt_copper")
    k(tube(crv([(-.330, .456, .060), (-.330, .400, .066), (-.262, .378, .088), (-.150, .330, .104), (-.040, .205, .100), (-.005, .195, .070)], 6), .0050, 8), "nt_copper")
    k(tube(crv([(cx + .020, .290, .118), (cx + .040, .330, .122), (cx + .040, .480, .120), (cx + .040, .600, .120), (cx + .018, .641, .131)], 6), .0036, 7), "nt_copper")
    k(many(cyl(.0085, .010, seg=6).flat(), [((-.285, .444, .078), (0, 0, 0), 1), ((-.330, .444, .060), (0, 0, 0), 1)]), "nt_brass")
    tb = rpoly([(-.262, .446), (-.262, .622), (-.340, .630), (-.392, .560), (-.352, .446)], [.012, .012, .02, .03, .02], 4)
    k(slab(tb, .060, .008).move((0, 0, -.068)), "nt_black")
    ce = tb.mean(0)
    k(slab(ce + (tb - ce) * .88, .010, .003).move((0, 0, -.101)), "nt_black")
    k(tube(np.c_[ce + (np.vstack([tb, tb[:1]]) - ce) * .80, np.full(len(tb) + 1, -.1062)], .0016, 5, caps=False), "nt_red")
    k(zlathe([(.016, 0), (.017, .006), (.012, .012), (.0001, .013)], 16).move((ce[0], ce[1] + .010, -.105), (0, 180, 0)), "nt_brass")
    k(box(.030, .006, .006, .002, False).move((ce[0], ce[1] + .010, -.119)), "nt_brass")
    # -------------------------------------------------- mudguards
    o, i_, e = guard(RA, .374, .061, 22, 171)
    k(o, "nt_black")
    k(i_, "nt_mud")
    k(e, "nt_black")
    for dz in (-1, 1):
        q = np.radians(np.linspace(24, 169, 28))
        k(tube(np.c_[RA[0] + np.cos(q) * (.374 - .012 * .55 + .0006), RA[1] + np.sin(q) * (.374 - .012 * .55 + .0006), np.full(28, dz * .061 * .74)], .0014, 5), "nt_red")
        for an in (128, 163):
            p = RA + np.array([math.cos(math.radians(an)) * .360, math.sin(math.radians(an)) * .360, dz * .064])
            k(tube([RA + [-.012, .014, dz * .126], p], .0052, 7), "nt_steel")
            k(nuts([(p[0], p[1], p[2], dz)], .0066, .005), "nt_steel")
    if not bags:                                                    # the crouching pad
        pb = Solid(lambda x, y, z: rbox(x, y, z, (0, .030, 0), (.128, .026, .074), .024) - .004 * np.cos(x * 60) * np.clip(y * 30, 0, 1), (-.16, -.02, -.10), (.16, .08, .10))
        k(pb.net((.016, .013, .016)).move((-.655, .712, 0), (0, 0, 8)), "nt_hide")
        a = np.linspace(0, 2 * PI, 41)
        k(tube(np.c_[sup(np.cos(a), .35) * .124, np.full(41, .031), sup(np.sin(a), .35) * .072], .0030, 6, caps=False).move((-.655, .712, 0), (0, 0, 8)), "nt_hide_dk")
    for s in (-1, 1):                                               # oval plates at the rear
        def M(m, s=s):
            return m.move((-.835, .585, s * .108), (0, 0 if s > 0 else 180, 0))
        _plate(k, M, None, number)
        k(tube([(-.800, .612, s * .100), (-.780, .664, s * .058)], .0055, 6), "nt_steel")
        k(tube([(-.870, .560, s * .100), (-.905, .600, s * .058)], .0055, 6), "nt_steel")
    # -------------------------------------------------- foot rests, gear pedal, brake pedal
    for s in (-1, 1):
        k(slab(rpoly([(-.030, -.050), (.020, -.050), (.020, .016), (-.020, .016)], .010, 4), .010, .002).move((-.168, .362, s * .058)), "nt_steel") if s > 0 else None
        k(tube([(-.170, .365, s * .050), (-.170, .365, s * .162)], .0088, 10), "nt_steel")
        k(tube([(-.170, .365, s * .160), (-.170, .365, s * .166), (-.170, .365, s * .264), (-.170, .365, s * .272)], [.0130, .0160, .0160, .0125], 14), "nt_rubber")
        k(many(W.torus(.0160, .0022, 10, 4), [((-.170, .365, s * z), (0, 0, 0), 1) for z in np.linspace(.176, .256, 7)]), "nt_rubber")
    k(zlathe([(.016, .080), (.016, .100), (.0001, .102)], 14).move((-.130, .250, 0)), "nt_steel")
    k(tube(crv([(-.130, .250, .094), (-.118, .252, .150), (-.080, .262, .186), (-.012, .274, .192)], 6), .0070, 8), "nt_steel")
    k(tube([(-.012, .274, .190), (-.012, .274, .240)], .0095, 10), "nt_rubber")
    k(tube(crv([(-.225, .250, -.140), (-.150, .205, -.158), (-.060, .222, -.170), (-.030, .262, -.172)], 6), .0075, 8), "nt_steel")
    k(slab(rpoly([(-.026, -.022), (.026, -.022), (.026, .022), (-.026, .022)], .006, 3), .008, .002).move((-.026, .270, -.186), (78, 0, 8)), "nt_steel")
    k(tube([(-.225, .250, -.146), (-.225, .250, -.105)], .0105, 10), "nt_steel")
    # rear brake arm and rod on the right
    k(slab(hull2((0, 0), .013, (.010, .062), .009, 8), .008, .002).move((RA[0] + .030, RA[1] - .050, .100), (0, 0, 150)), "nt_steel")
    k(zlathe([(.0830, .0560), (.0790, .0640), (.0480, .0680), (.0200, .0720), (.0200, .1050), (.0001, .1050)], 34).move(tuple(RA)), "nt_polish")
    k(tube([(RA[0] + .000, RA[1] - .104, .104), (-.262, .196, .098)], .0040, 6), "nt_steel")
    # oil that found its way out
    r = np.random.default_rng(3)
    dr = [(cx + x, .157 + .6 * abs(x) ** 2, z) for x, z in ((-.03, .008), (.012, -.012), (.05, .006))] + [(-.082, .333, .0835), (cx - .038, .222, .0835), (GBX[0] + .02, .206, .0845), (-.20, .197, .02), (cx + .05, .232, .0835)]
    k(many(sphere(1, 7, 4), [(q, (0, 0, 0), (.0042, .0085, .0036)) for q in dr]), "nt_oil")
    k(tube([(cx - .036, .246, .0815), (cx - .037, .236, .0823), (cx - .038, .222, .0825)], [.0012, .0020, .0030], 6), "nt_oil")
    k(tube([(-.080, .358, .0815), (-.081, .345, .0823), (-.082, .333, .0825)], [.0012, .0020, .0030], 6), "nt_oil")

    # ================================================== everything that steers
    q_ = "steer"
    k(tube([st(0, -.130), st(0, .150)], .0150, 14), "nt_steel", q_)
    for s in (-1, 1):
        k(tube(crv([FA + [.004, .012, s * .083], st(.072, -.330, s * .080), st(.090, -.120, s * .073), st(.092, .112, s * .066)], 7), np.linspace(.0115, .0150, 22), 12), F, q_)
        k(tube(crv([FA + [-.022, .018, s * .083], st(.030, -.330, s * .080), st(.034, -.150, s * .074), st(.066, -.010, s * .070), st(.090, .070, s * .067)], 6), .0095, 9), F, q_)
        k(slab(rpoly([(-.034, -.020), (.022, -.026), (.028, .050), (-.034, .048)], .012, 4), .012, .003).move(tuple(FA + [0, 0, s * .083])), F, q_)
        k(nuts([tuple(FA + [0, 0, s * .089]) + (s,)], .0140, .012), "nt_steel", q_)
        k(tube([st(.040, -.215, s * .077), st(.082, -.225, s * .077)], .0072, 7), F, q_)
        for v, u1, dv in ((-.096, .086, .004), (.086, .092, .006)):                   # links between head and fork
            p, e = st(0, v), st(u1, v + dv)
            ang = math.degrees(math.atan2(e[1] - p[1], e[0] - p[0]))
            L = float(np.linalg.norm(e - p))
            k(slab(hull2((0, 0), .0155, (L, 0), .0140, 9), .009, .002).move((p[0], p[1], s * .0480), (0, 0, ang)), "nt_steel", q_)
            k(nuts([(p[0], p[1], s * .0525, s), (e[0], e[1], s * .0820, s)], .0100, .008), "nt_steel", q_)
    for v, u1, dv in ((-.096, .086, .004), (.086, .092, .006)):
        k(tube([st(0, v, -.052), st(0, v, .052)], .0085, 9), "nt_steel", q_)
        k(tube([st(u1, v + dv, -.083), st(u1, v + dv, .083)], .0085, 9), "nt_steel", q_)
    k(tube([st(.090, -.128, -.074), st(.090, -.128, .074)], .0110, 10), F, q_)
    k(slab(rpoly([(-.024, -.012), (.024, -.012), (.024, .012), (-.024, .012)], .008, 3), .060, .004).move(tuple(st(.092, -.120)), (0, 0, RAKE)), F, q_)
    k(slab(hull2((0, 0), .030, (.088, .004), .026, 12), .016, .004).move(rot=(-90, 0, 0)).move(tuple(st(0, .122)), (0, 0, RAKE)), F, q_)
    k(coil(st(.092, -.110), st(.088, .112), .0190, 9, .0050, .55), "nt_chrome", q_)
    k(tube([st(0, -.096, -.054), st(0, -.096, -.060), st(0, -.096, -.0601), st(0, -.096, -.068), st(0, -.096, -.0681), st(0, -.096, -.076)], [.034, .034, .029, .029, .034, .034], 26), "nt_dull", q_)      # friction damper and its hand wheel
    star = [(math.cos(a_) * (.030 + .0045 * math.cos(6 * a_)), math.sin(a_) * (.030 + .0045 * math.cos(6 * a_))) for a_ in np.linspace(0, 2 * PI, 48, endpoint=False)]
    k(slab(star, .016, .005).move(tuple(st(0, -.096, -.088))), "nt_knob", q_)
    k(slab(star, .015, .005).move(rot=(-90, 0, 0)).move(tuple(st(0, .176)), (0, 0, RAKE)), "nt_knob", q_)                     # steering damper
    k(tube([st(0, .130), st(0, .172)], .0100, 12), "nt_steel", q_)
    # bars, grips, levers
    ctr = st(.036, .152)
    k(box(.046, .036, .072, .009, False).move(tuple(ctr - [0, .004, 0]), (0, 0, RAKE)), "nt_polish", q_)
    k(nuts([], .006, .005) if False else many(cyl(.0056, .010, seg=6).flat(), [(tuple(ctr + AX * .014 + FW * x + [0, 0, z]), (0, 0, RAKE), 1) for x in (-.015, .015) for z in (-.026, .026)]), "nt_steel", q_)
    half = np.array([(ctr[0], ctr[1], 0), (ctr[0] + .002, ctr[1], .055), (ctr[0] + .024, ctr[1] + .004, .130), (ctr[0] + .022, ctr[1] + .002, .200), (ctr[0] - .030, ctr[1] - .012, .262), (.290, .924, .296), (.200, .906, .322)])
    bar = crv(np.vstack([half[:0:-1] * [1, 1, -1], half]), 5)
    k(tube(bar, .0112, 8), "nt_chrome", q_)
    g0, g1 = np.array([.305, .9270, .2905]), np.array([.196, .9052, .3232])
    gd = (g1 - g0) / np.linalg.norm(g1 - g0)
    for s in (-1, 1):
        S1 = np.array([1, 1, s])
        t_ = np.array([0, .03, .06, .5, .94, .97, 1.0])
        k(tube((g0 + (g1 - g0) * t_[:, None]) * S1, [.0150, .0185, .0172, .0180, .0172, .0190, .0130], 16), "nt_rubber", q_)
        for u in np.linspace(.12, .90, 9):
            c = (g0 + (g1 - g0) * u) * S1
            k(tube([c - gd * S1 * .0018, c + gd * S1 * .0018], .0190, 12), "nt_rubber", q_)
        pv = g0 + np.array([.030, .004, .020])
        k(tube([(g0 - gd * .038) * S1, (g0 - gd * .010) * S1], .0165, 14), "nt_steel", q_)
        k(slab(rpoly([(-.016, -.012), (.022, -.012), (.022, .012), (-.016, .012)], .006, 3), .012, .002).move(rot=(90, 0, 0)).move(tuple((g0 + [.024, .002, .014]) * S1)), "nt_steel", q_)
        lev = crv(np.array([pv + [.012, 0, .004], pv + [-.020, -.004, .030], pv + [-.080, -.018, .054], pv + [-.128, -.028, .058]]) * S1, 6)
        k(tube(lev, np.linspace(.0062, .0050, len(lev)), 9), "nt_polish", q_)
        k(sphere(.0095, 12, 8).move(tuple(lev[-1])), "nt_polish", q_)
        k(tube([(pv + [0, -.010, 0]) * S1, (pv + [0, .011, 0]) * S1], .0060, 8), "nt_steel", q_)
    pv = g0 + np.array([.030, .004, .020])
    k(tube(crv([pv + [.012, .004, 0], pv + [.085, .044, -.040], (.500, .990, .170), (.545, .960, .060), st(.128, -.010, -.050), st(.112, -.120, -.086), st(.096, -.330, -.094), FA + [.040, .110, -.096], FA + [.030, .078, -.098]], 7), .0040, 7), "nt_cable", q_)
    k(tube(crv([pv * [1, 1, -1] + [.012, .004, 0], pv * [1, 1, -1] + [.070, .040, .040], (.440, .985, -.170), (.425, .930, -.105), st(-.030, .020, -.060)], 7), .0040, 7), "nt_cable", q_)
    k(tube(crv([g0 + [.018, .006, -.004], g0 + [.080, .036, -.050], (.420, .975, .150), (.405, .925, .100), st(-.030, .010, .060)], 7), .0036, 7), "nt_cable", q_)
    k(tube(crv([st(-.030, .020, -.060), (.330, .730, -.070), (.200, .690, -.060), (.02, .678, -.050), (-.110, .640, -.060), (-.150, .420, -.075), (-.140, .355, -.060)], 7), .0040, 7), "nt_cable")
    k(tube(crv([st(-.030, .010, .060), (.320, .725, .070), (.180, .690, .060), (.010, .682, .030), (-.062, .668, .008), (mx, .640, 0)], 7), .0036, 7), "nt_cable")
    # front brake: still plate with its arm on the left
    k(zlathe([(.0830, .0560), (.0790, .0650), (.0480, .0690), (.0200, .0720), (.0200, .0760), (.0001, .0760)], 34).move(rot=(0, 180, 0)).move(tuple(FA)), "nt_polish", q_)
    k(slab(hull2((0, 0), .012, (.004, .050), .008, 8), .007, .002).move(tuple(FA + [.026, .030, -.096])), "nt_steel", q_)
    k(tube([FA + [.026, .030, -.064], FA + [.026, .030, -.100]], .0070, 8), "nt_steel", q_)
    k(tube([FA + [-.050, .000, -.0700], st(.034, -.330, -.080)], .0060, 7), "nt_steel", q_)                              # torque stay
    o, i_, e = guard(FA, .368, .054, 44, 178)
    k(o, "nt_black", q_)
    k(i_, "nt_mud", q_)
    k(e, "nt_black", q_)
    for dz in (-1, 1):
        q = np.radians(np.linspace(46, 176, 26))
        k(tube(np.c_[FA[0] + np.cos(q) * (.368 - .012 * .55 + .0006), FA[1] + np.sin(q) * (.368 - .012 * .55 + .0006), np.full(26, dz * .054 * .74)], .0014, 5), "nt_red", q_)
        for an in (58, 168):
            p = FA + np.array([math.cos(math.radians(an)) * .354, math.sin(math.radians(an)) * .354, dz * .057])
            k(tube([FA + [0, .040, dz * .088], p], .0046, 7), "nt_steel", q_)
            k(nuts([(p[0], p[1], p[2], dz)], .0060, .005), "nt_steel", q_)
    pc = st(.172, .010)

    def Mf(m):
        return m.move(rot=(0, 90, 0)).move(tuple(pc), (0, 0, 12))
    _plate(k, Mf, q_, number)
    for z in (-.040, .040):
        k(tube([st(.094, .040, z * 1.6), pc + np.array([-.006, .020, z])], .0055, 6), "nt_steel", q_)
        k(tube([st(.094, -.070, z * 1.7), pc + np.array([-.006, -.040, z])], .0055, 6), "nt_steel", q_)

    # ================================================== wheels
    for w, fr in (("w0", True), ("w1", False)):
        for m, mat in _wheel(fr):
            b.R.add(m, mat, part=w)
    # ================================================== kick starter: pivot in the gearbox cover, lever up at 0, down at +130
    b.pivot("kick", KICK)
    k(tube([(KICK[0], KICK[1], .078), (KICK[0], KICK[1], .196)], .0100, 12), "nt_steel")
    k(coil((KICK[0], KICK[1], .092), (KICK[0], KICK[1], .118), .0155, 3.2, .0028), "nt_steel")
    a_ = math.radians(97)
    tip = KICK + np.array([math.cos(a_), math.sin(a_), 0]) * .190
    k(tube([KICK - [0, 0, .010], KICK + [0, 0, .012]], .0185, 16), "nt_steel", "kick")
    k(nuts([tuple(KICK + [0, 0, .012]) + (1,)], .0105, .007), "nt_steel", "kick")
    k(tube(crv([KICK, KICK + (tip - KICK) * .45 + [.004, 0, .004], tip + [0, -.004, .004]], 6), np.linspace(.0115, .0085, 13), 10), "nt_chrome", "kick")
    k(slab(disc(.0135, 14), .020, .004).move(tuple(tip + [0, 0, .004])), "nt_steel", "kick")
    k(tube([tip + [0, 0, .012], tip + [0, 0, .020], tip + [0, 0, .088], tip + [0, 0, .094]], [.0110, .0145, .0145, .0110], 14), "nt_rubber", "kick")
    k(many(W.torus(.0145, .0020, 12, 5), [(tuple(tip + [0, 0, z]), (0, 0, 0), 1) for z in np.linspace(.028, .080, 5)]), "nt_rubber", "kick")
    # ================================================== rear stand: down at 0, folded up at STAND_UP
    b.pivot("stand", RA)
    a_ = math.radians(240)
    e = RA + np.array([math.cos(a_), math.sin(a_), 0]) * (RW / math.sin(math.radians(60)) - .0085)
    for s in (-1, 1):
        k(tube([RA + [0, 0, s * .1360], RA + (e - RA) * .55 + [0, 0, s * .1360], e + [0, .004, s * .1330]], [.0085, .0095, .0100], 9), "nt_steel", "stand")
        k(slab(disc(.0185, 16), .006, .0015).move(tuple(RA + [0, 0, s * .1360])), "nt_steel", "stand")
        k(slab(rpoly([(-.030, -.006), (.030, -.006), (.030, .004), (-.030, .004)], .003, 3), .034, .002).move(tuple(e + [0, -.0010, s * .1390])), "nt_steel", "stand")
    k(tube([e + [0, .006, -.133], e + [0, .006, .133]], .0085, 9), "nt_steel", "stand")
    # ================================================== carrier with the tool bag
    if bags:
        for s in (-1, 1):
            k(tube(crv([(-.505, .735, s * .070), (-.560, .752, s * .088), (-.860, .752, s * .088), (-.905, .748, s * .060)], 6), .0070, 8), "nt_steel")
            k(tube([(-.560, .750, s * .088), (-.560, .560, s * .1000), (-.640, .420, s * .119)], .0060, 7), "nt_steel")
            k(tube([(-.840, .750, s * .088), (-.830, .640, s * .080)], .0060, 7), "nt_steel")
        for x in np.linspace(-.590, -.860, 6):
            k(tube([(x, .756, -.088), (x, .756, .088)], .0052, 7), "nt_steel")
        k(tube([(-.905, .748, -.060), (-.905, .748, .060)], .0070, 8), "nt_steel")
        b.pivot("bag", (-.715, .762, 0))
        for m, mat in _bag():
            b.R.add(m, mat, part="bag")
    info = dict(length=2.14, wheel_r=RW, wheels={"front": FA.tolist(), "rear": RA.tolist()}, hip=(-.330, .735, 0.), grips=[tuple(np.round((g0 + (g1 - g0) * .5) * [1, 1, s], 3).tolist()) for s in (-1, 1)],
                feet=[(-.170, .382, -.215), (-.170, .382, .215)], kick=tuple(np.round(KICK, 3).tolist()), kick_pedal=tuple(np.round(tip + [0, 0, .054], 3).tolist()), kick_down=130.0, stand_up=STAND_UP,
                bag=(-.715, .762, 0.), tail=tuple(np.round(tail, 3).tolist()), headlamp=tuple(np.round(st(.185, .010), 3).tolist()), carb=(-.100, .566, 0.), float_bowl=tuple(np.round([fc[0], .545, fc[2]], 3).tolist()))
    return b.R, info


def _strap(c, n, w, th):
    """a leather strap along points c lying on a body whose outward directions are n; w = half width"""
    t = np.gradient(c, axis=0)
    o = np.cross(t, n)
    o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-12
    sec = [(-1, 0), (-1, .7), (-.8, 1), (.8, 1), (1, .7), (1, 0)]
    m = sheet(np.array([[p + o_ * w * a + n_ * th * b for a, b in sec] for p, o_, n_ in zip(c, o, n)]))
    return m if np.sum(m.n[2::6] * n) > 0 else Mesh(m.v, m.i[:, ::-1])


def _buckle(w=.034, h=.030):
    p = rpoly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], .006, 4)
    m = tube(np.c_[np.vstack([p, p[:2]]), np.zeros(len(p) + 2)], .0022, 6, caps=False) + tube([(0, -h / 2, .001), (0, h / 2, .003)], .0017, 5)
    return m.move(rot=(-90, 0, 0))


def _bag():
    """worn leather tool bag, origin under its middle: [(mesh, material)]. A spanner looks out on the left, a rolled map lies under the straps"""
    out = []
    A = lambda m, mat: out.append((m, mat))
    B = Solid(lambda x, y, z: rbox(x, y, z, (0, .094, 0), (.112 - .10 * (y - .09) ** 2 * 10, .092, .148 - .12 * np.maximum(y - .10, 0)), .034) + .004 * np.sin(z * 40 + x * 18) * np.clip(y * 6, 0, 1), (-.17, -.02, -.20), (.17, .23, .20))
    A(B.net((.0135, .0125, .0135)), "nt_bag")
    # flap: the body's own skin lifted off, from the back over the top and down the front (the front looks to -x, away from the rider)
    fl = B.net((.0135, .0125, .0135))
    top = MO.keep(fl, lambda p: np.where(p[:, 0] < 0, p[:, 1] - .078 - .018 * np.cos(p[:, 2] * 20), p[:, 1] - .160), B)
    A(Mesh(top.v + top.n * .0075, top.i, top.n), "nt_hide")
    A(MO.rim(Mesh(top.v + top.n * .0075, top.i, top.n), 0, .009), "nt_hide_dk")
    for z in (-.082, .082):                                         # straps with buckles
        c = B.front([(y, z) for y in np.linspace(.012, .165, 9)], -1, .010, None)
        t = B.top([(x, z) for x in np.linspace(-.075, .075, 8)], .010, None)
        q = np.vstack([c, t])
        V = np.array([[p + [0, 0, d] for d in (-.0125, .0125)] for p in q])
        m = sheet(V)
        m = W.facing(m, (0, .09, z)) if False else (m if np.sum(m.n @ np.array([-.5, 1, 0])) > 0 else Mesh(m.v, m.i[:, ::-1]))
        A(m, "nt_hide_dk")
        A(MO.rim(m, 0, .005), "nt_hide_dk")
        A(_buckle(.036, .034).move(rot=(0, 90, 0)).move(rot=(0, 0, 90)).move((c[4][0] - .006, c[4][1], z)), "nt_brass")
    st_ = B.front([(.052, z) for z in np.linspace(-.120, .120, 25)], -1, .0014, None)
    A(_join([tube(st_[j:j + 2], .0014, 4) for j in range(0, len(st_) - 1, 2)]), "nt_cord")
    A(tube(crv([(.0, .186, -.050), (0, .222, -.040), (0, .232, 0), (0, .222, .040), (0, .186, .050)], 7), .0082, 9), "nt_hide_dk")                     # handle
    # spanner: open jaw up, sticking out at the left end
    a = np.radians(np.linspace(58, 302, 17))
    jaw = np.vstack([np.c_[np.cos(a), np.sin(a)] * .030, [(.004, -.013), (-.006, -.0105), (-.012, 0), (-.006, .0105), (.004, .013)]])
    sp = slab(jaw, .010, .002, fan=False).move((-.0, 0, 0), (0, 0, 180 + 15)) + slab(rpoly([(-.160, -.0095), (-.022, -.0105), (-.022, .0105), (-.160, .0095)], .004, 3), .0085, .002)
    A(sp.move(rot=(0, 0, 90)).move((.034, .222, -.118), (-24, 34, 0)), "nt_chrome")
    # rolled map on top at the back, held by a string
    A(tube([(.052, .200, -.150), (.056, .204, .172)], .0215, 18), "nt_map")
    for zz, sg in ((-.150, -1), (.172, 1)):                         # the roll's spiral ends
        q = np.linspace(0, 5.6 * PI, 60)
        A(tube(np.c_[.054 + np.cos(q) * (.004 + .0175 * q / q[-1]), .202 + np.sin(q) * (.004 + .0175 * q / q[-1]), np.full(60, zz + sg * .0012)], .0011, 4), "nt_hide_dk")
    for zz in (-.060, .092):
        A(W.torus(.0226, .0018, 18, 5).move((.0545, .2025, zz)), "nt_cord")
    return out


# ---------------------------------------------------------------- the cheap one for the other riders
def _far():
    b = _Bike()
    k = b
    F, AL, SI = "nt_far_black", "nt_far_alloy", "nt_far_silver"
    seat, foot, dn = np.array([-.225, .655, 0]), np.array([-.262, .200, 0]), np.array([.258, .235, 0])
    k(tube([st(0, -.118), st(0, .150)], .026, 8), F)
    for a, c in ((st(0, .06), seat), (st(0, -.085), dn), (seat, foot)):
        k(tube([a, c], .016, 6, caps=False), F)
    for s in (-1, 1):
        k(tube([dn + [0, 0, s * .06], (.18, .143, s * .07), foot + [0, 0, s * .07], foot + [0, 0, s * .112], RA + [0, 0, s * .118]], .013, 5), F)
        k(tube([seat, (-.47, .497, s * .105), RA + [0, 0, s * .118]], .012, 5), F)
        k(tube([FA + [0, 0, s * .083], st(.09, -.12, s * .073), st(.092, .112, s * .066)], .014, 6), F, "steer")
        k(tube([FA + [-.02, .01, s * .083], st(.034, -.15, s * .074), st(.09, .07, s * .067)], .010, 5), F, "steer")
    f = lambda: None
    k(cyl(.108, .106, seg=20).move((ENG[0], ENG[1], -.053), (90, 0, 0)), AL)
    k(cyl(.066, .155, seg=12).move((ENG[0], .36, 0)), F)
    fin = lambda w, d: slab(rpoly([(-w, -d), (w, -d), (w, d), (-w, d)], .036, 3), .009, .001).move(rot=(-90, 0, 0))
    for j in range(4):
        k(fin(.079, .072).move((ENG[0], .405 + j * .028, 0)), F)
    for j in range(4):
        k(fin(.103 - .004 * j, .078).move((ENG[0], .522 + j * .024, 0)), AL)
    k(box(.15, .055, .11, .015, False).move((ENG[0], .640, 0)), AL)
    k(cyl(.015, .32, seg=8).move((ENG[0], .30, .101)), SI)
    k(slab(hull2((ENG[0], .265), .064, (-.082, .400), .043, 7), .06, .008).move((0, 0, .08)), AL)
    k(box(.13, .145, .15, .03, False).move((-.177, .272, .0)), AL)
    k(cyl(.060, .030, seg=16).move((GBX[0], GBX[1], -.118), (-90, 0, 0)), AL)
    k(tube(np.c_[np.vstack([MO._belt((ENG[0], ENG[1]), .033, (GBX[0], GBX[1]), .061, 7)] * 1 + [MO._belt((ENG[0], ENG[1]), .033, (GBX[0], GBX[1]), .061, 7)[:1]]), np.full(15, -.118)], .008, 4), F)
    q = MO._belt((GBX[0], GBX[1]), .036, (RA[0], RA[1]), .086, 9)
    k(tube(np.c_[np.vstack([q, q[:1]]), np.full(19, -.085)], .008, 4), F)
    k(tube([(-.09, .50, 0), (-.09, .64, 0)], .026, 10), "nt_brass")
    k(tube([(-.03, .566, 0), (-.13, .566, 0), (-.165, .566, 0)], [.021, .021, .036], 10), "nt_brass")
    ex = [(.125, .553, 0), (.225, .530, .010), (.250, .468, .020), (.205, .262, .078), (.140, .190, .118), (-.14, .168, .150), (-.262, .182, .153), (-.35, .194, .155), (-.375, .197, .155), (-.55, .221, .158), (-.60, .228, .159), (-.66, .236, .160)]
    k(tube(ex, [.0215] * 7 + [.030, .050, .050, .030, .025], 9), "nt_steel")
    k(slab([(-.66, .212), (-.66, .262), (-.89, .345), (-.885, .195)], .024, .004).move((0, 0, .160)), "nt_steel")
    out_ = Prof(rpoly([(-.118, .708), (-.122, .790), (-.070, .858), (.060, .892), (.200, .902), (.318, .880), (.368, .815), (.350, .738), (.250, .700), (.050, .698)], .05, 5))
    hw = lambda x: np.interp(x, [-.13, -.06, .02, .12, .22, .30, .38], [.074, .090, .108, .126, .130, .118, .086])
    B = Solid(lambda x, y, z: rmax(out_(x, y), np.abs(z) - hw(x) + .22 * np.maximum(y - .815, 0), .050), (-.18, .64, -.19), (.43, .96, .19))
    tank = B.net((.030, .028, .030))
    P0 = Prof(rpoly([(-.104, .728), (.255, .722), (.330, .770), (.334, .812), (.270, .848), (.060, .848), (-.070, .822)], .03, 4))
    side, rest = MO.clip(tank, lambda p: np.where(np.abs(p[:, 2]) > .02, -P0(p[:, 0], p[:, 1]), -1.0), B)
    k(side, F)
    k(rest, SI)
    q = np.vstack([P0.p[::14], P0.p[:1]])
    for s in (-1, 1):
        k(tube(B.side(q, s, .001, None), .0045, 4, caps=False), "nt_red")
    sf = Prof(rpoly([(-.158, .700), (-.168, .738), (-.330, .7385), (-.468, .778), (-.490, .766), (-.478, .700), (-.250, .690)], .02, 4), .008, .2)
    sw = lambda x: np.interp(x, [-.50, -.46, -.40, -.34, -.27, -.21, -.15], [.104, .126, .134, .118, .072, .040, .028])
    k(Solid(lambda x, y, z: rmax(sf(x, y), np.abs(z) - sw(x), .018), (-.53, .64, -.17), (-.12, .82, .17)).net((.034, .026, .034)), "nt_far_seat")
    k(box(.25, .05, .145, .02, False).move((-.655, .742, 0), (0, 0, 8)), "nt_far_seat")
    k(slab(rpoly([(-.258, .452), (-.258, .628), (-.352, .634), (-.392, .560), (-.352, .452)], .02, 3), .20, .012), F)
    for c, a0, a1, h, p in ((RA, 22, 171, .061, None), (FA, 44, 178, .054, "steer")):
        t = np.radians(np.linspace(a0, a1, 13))
        G = np.array([[c + np.array([math.cos(a) * (.372 - .012 * x * x), math.sin(a) * (.372 - .012 * x * x), x * h]) for x in (-1, 0, 1)] for a in t])
        m = sheet(G).outward(c)
        k(m, F, p)
        k(Mesh(m.v - m.n * .003, m.i[:, ::-1], -m.n), F, p)
    for s in (-1, 1):
        a = np.linspace(0, 2 * PI, 14, endpoint=False)
        k(slab(np.c_[np.cos(a) * .1175, np.sin(a) * .090], .012, .003).move((-.835, .585, s * .108)), "nt_white")
        k(tube([(-.170, .365, s * .05), (-.170, .365, s * .27)], .014, 6), F)
    a = np.linspace(0, 2 * PI, 14, endpoint=False)
    k(slab(np.c_[np.cos(a) * .1175, np.sin(a) * .090], .012, .003).move(rot=(0, 90, 0)).move(tuple(st(.172, .010)), (0, 0, 12)), "nt_white", "steer")
    ctr = st(.036, .152)
    half = np.array([(ctr[0], ctr[1], 0), (ctr[0] + .024, ctr[1] + .004, .130), (ctr[0] + .022, ctr[1] + .002, .200), (ctr[0] - .030, ctr[1] - .012, .262), (.290, .924, .296), (.200, .906, .322)])
    k(tube(np.vstack([half[:0:-1] * [1, 1, -1], half]), [.019, .019] + [.012] * 7 + [.019, .019], 7), F, "steer")
    k(tube([st(.092, -.11), st(.09, .0), st(.088, .11)], [.020, .031, .020], 8), "nt_steel", "steer")
    for w in ("w0", "w1"):
        N = 28
        out = lambda m, mat, w=w: b.R.add(m, mat, part=w)
        out(zlathe([(.270, -.036), (.296, -.043), (.322, -.038), (.337, -.018), (.340, 0), (.337, .018), (.322, .038), (.296, .043), (.270, .036)], N), "nt_tyre")
        out(zlathe([(.282, .035), (.262, .030), (.254, 0), (.262, -.030), (.282, -.035)], N), "nt_steel")
        out(zlathe([(.0001, -.060), (.080, -.060), (.084, -.030), (.032, -.022), (.032, .036), (.0001, .040)][:], 14).outward((0, 0, 0)), AL)
        sp = []
        for j in range(20):
            a = 2 * PI * j / 20
            sg, tw = (1 if j % 2 else -1), (.35 if j % 4 < 2 else -.35)
            r0 = .032 if sg > 0 else .080
            sp.append(tube([(math.cos(a + tw) * r0, math.sin(a + tw) * r0, sg * .032), (math.cos(a) * .258, math.sin(a) * .258, 0)], .0034, 3, caps=False))
        out(_join(sp), "nt_steel")
    b.pivot("kick", KICK)
    b.pivot("stand", RA)
    return b.R


_KEEP = {}
INFO = {}


def racebike(S, at=(0, 0, 0), yaw=0.0, node="bike", bags=False, stand=False, far=False, number="7", steer=0.0, color=None):
    """the racing motorbike, about 90,000 triangles (far=True: about 10,000, for other riders). number: raised figure on the oval plates ("" = blank). color: other tank paint, only for the far ones. steer: degrees the bars are turned at rest.
    Parts: <node>; <node>_steer rot y (+ = to the left); <node>_w0, <node>_w1 rot z (forward = minus 168.5 a metre); <node>_kick rot z 0 up to 130 down; <node>_stand rot z 0 down, -86 folded; with bags <node>_bag.
    Returns the rider's points in the bike's own metres (world(at, yaw, p) turns them into the place's)"""
    mats(S)
    key = ("far",) if far else (bool(bags), str(number or ""))
    if key not in _KEEP:
        if far:
            _KEEP[key] = _far(), dict(_KEEP[False, ""][1]) if (False, "") in _KEEP else None
        else:
            _KEEP[key] = _build(*key)
    R, info = _KEEP[key]
    keep = dict(R.n)
    a, r, p = R.n["stand"]
    R.n["stand"] = (a, (0, 0, 0 if stand else STAND_UP), p)
    a, r, p = R.n["steer"]
    R.n["steer"] = (a, (0, steer, 0), p)
    paint = {}
    if color:
        m = "nt_tank_" + color[1:].lower()
        S.mat(m, color, rough=.24, metal=.05)
        paint = {"nt_far_silver": m}
    W.put(S, R, at, yaw, node, paint)
    R.n = keep
    return dict(info or POINTS)


POINTS = dict(length=2.14, wheel_r=RW, hip=(-.330, .735, 0.), grips=[(.251, .916, -.307), (.251, .916, .307)], feet=[(-.170, .382, -.215), (-.170, .382, .215)], bag=(-.715, .762, 0.), headlamp=(.587, .890, 0.))


def world(at, yaw, p, lean=0.0, pitch=0.0):
    """a point of the bike (its own metres) in the place's metres"""
    return tuple(float(q) for q in (trs(at, (lean, yaw, pitch)) @ np.r_[np.asarray(p, float), 1])[:3])


_TO_STEER = np.linalg.inv(trs(HD, (0, 0, RAKE)))


def on_steer(p):
    """a point given in the bike's metres (bars straight), in the metres of <node>_steer: for hands that hold the bars"""
    return tuple(round(float(q), 4) for q in (_TO_STEER @ np.r_[np.asarray(p, float), 1])[:3])


def roll(metres):
    """turn of both wheels (rot z in degrees) after so many metres forward"""
    return -math.degrees(metres / RW)


def lab(S):
    """a test place: the bike standing alone, for look.py"""
    import looks
    looks.dome(S, "day")
    S.room = [-20, 20, .05, 12, -20, 20]
    racebike(S, (0, 0, 0), 0, stand=True)
