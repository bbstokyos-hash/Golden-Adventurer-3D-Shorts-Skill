"""The bold cast: a second way of drawing people. A weighted black outline, round heads, own hair and clothes.

A design with "line": [thin, heavy] is drawn this way: the outline in % of the face width, thin on the lit side, heavy on the shaded side
(the bold people of cast.py use [2.3, 9.0]). A design without "line" is drawn exactly as before. Faces, poses, movement and held things are the same for both.

hair      pony pigtails mohawk afro crop, and from boldcast.py: braid backcap bubble flattop topbun widowpeak veil pomp horns nemes swimcap
          pompom dreads flow wig jester paper dino beehive buns. Several of these are headwear, drawn with the hair: give such a person no "hat".
hat       fedora
outfit    courier trench biker tracktop raincoat, those of boldcast.py (one function each) and of antique.py: seaman general royal marine envoy
A new outfit is a function with @outfit that draws with a Cloth (below); a new hairstyle is a function in HAIR.
"""
import math

import numpy as np

import puppet as PU
import wardrobe as WR

INK, FACE_W = PU.INK, PU.HEAD[0] * 2
sh, mix, ring, spl, rot, curve = PU.shade, PU.mixc, PU.ring, PU.spl, PU.rot, PU.curve
sin, cos, rad = math.sin, math.cos, math.radians

# ---------------------------------------------------------------- the closed set of colours
CORAL, MUSTARD, TEAL, NAVY, PLUM, SAND, CREAM, BROWN = "#e2603f", "#f0b12f", "#1f8f86", "#34406f", "#86417f", "#d3b27e", "#fbf0da", "#6b3b28"
LINE = (2.3, 9.0)                                                 # % of the face width: thin side, heavy side

# ---------------------------------------------------------------- the weighted line
CTX = dict(line=None, side=1, head=False, body=None)
DOT = np.stack([np.cos(np.linspace(0, 2 * np.pi, 16, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False))], 1)
_grow, _draw, _hair, _hat, _clothes, _inked = PU.grow, PU.draw, PU._hair, WR.hat, WR.clothes, PU.Pen.inked
soft = lambda q: np.clip(q, 0, 1) ** 2 * (3 - 2 * np.clip(q, 0, 1))


def grow(p, w, seed=0, vary=.38):
    """the plain way of growing a shape; pieces inside the figure get a thin, nearly even line"""
    if not CTX["line"] or vary != .38 or w <= 0:
        return _grow(p, w, seed, vary)
    p, n, k = weigh(p, w)
    return p + n * k[:, None]


def weigh(p, w):
    """the outline of a shape: its points, which way is out, and the width of the line there.
    Thin where the shape looks to the light, heavy where it looks away, swelling slowly: a small notch never turns into a blob"""
    p = np.asarray(p, float)
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / (np.hypot(d[:, 0], d[:, 1]) + 1e-9)[:, None]
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        n = -n
    c = n @ np.array([.88 * CTX["side"], -.475])                  # 1 = straight away from the light
    if w < .020:                                                  # a button, a badge, a pocket
        return p, n, w * (.78 + .30 * soft(c * .5 + .5))
    thin, heavy = (q / 100 * FACE_W * min(1.0, w / PU.OUT) for q in CTX["line"])
    k = thin + (heavy - thin) * soft((c + .72) / 1.52)
    e = np.hypot(*(np.roll(p, -1, 0) - p).T)
    at, T = np.r_[0, np.cumsum(e)[:-1]], e.sum()
    m = int(np.clip(T / .008, 48, 400))
    g = np.arange(m) * T / m
    u = np.fft.irfft(np.fft.rfft(np.interp(g, at, k, period=T)) * np.exp(-2 * (np.pi * .026 * np.fft.rfftfreq(m, T / m)) ** 2), m)
    k = np.interp(at, g, u, period=T)
    if CTX["head"]:                                               # hair and hat: the edge that lies on the face stays thin
        k = .0135 + (k - .0135) * soft((np.hypot(p[:, 0] / PU.HEAD[0], p[:, 1] / PU.HEAD[1]) - .98) / .12)
    return p, n, k


def ink(P, p, w):
    """the outline of a shape: round at every corner, no holes where the line folds over itself"""
    p = np.asarray(p, float)
    p = p[np.hypot(*(p - np.roll(p, 1, 0)).T) > 1e-5]
    p, n, k = weigh(p, w)
    m = len(p)
    e = np.roll(p, -1, 0) - p
    a = np.arctan2(e[:, 1], e[:, 0])
    turn = (a - np.roll(a, 1) + np.pi) % (2 * np.pi) - np.pi      # how sharply it turns at each point
    bend = np.abs(turn)
    if min((turn > -.02).mean(), (turn < .02).mean()) < 1 and max((turn > -.02).all(), (turn < .02).all()):
        P.fill(p + n * k[:, None], INK)                           # a plain round shape: one piece
    else:
        P.fill(p, INK)
        en = np.stack([e[:, 1], -e[:, 0]], 1) / (np.hypot(e[:, 0], e[:, 1]) + 1e-9)[:, None]
        en *= np.where((en * n).sum(1) < 0, -1, 1)[:, None]
        i, bend = 0, bend.copy()
        while i < m:                                              # smooth runs as one strip
            j, t = i, 0.0
            while j - i < 14 and j < m:
                j += 1
                t += bend[j % m]
                if bend[j % m] > .30 or t > .9:
                    break
            q = np.arange(i, j + 1) % m
            nn = en[q[:-1]]
            o = np.vstack([nn[:1], (nn[1:] + nn[:-1]) / 2, nn[-1:]])
            o /= np.hypot(o[:, 0], o[:, 1])[:, None] + 1e-9
            P.fill(np.vstack([p[q], (p[q] + o * k[q][:, None])[::-1]]), INK)
            i = j
            bend[j % m] = 9                                       # no hairline gap where two strips meet
    for i in np.flatnonzero(bend > .16):                          # corners as a round dot
        P.fill(p[i] + DOT * k[i], INK)


def rounded(p, sig, n=None):
    """the same closed shape with every corner rounded off"""
    p = np.asarray(p, float)
    e = np.hypot(*(np.roll(p, -1, 0) - p).T)
    at, T = np.r_[0, np.cumsum(e)[:-1]], e.sum()
    m = 512
    g = np.arange(m) * T / m
    d = np.exp(-2 * (np.pi * sig * np.fft.rfftfreq(m, T / m)) ** 2)
    q = np.stack([np.fft.irfft(np.fft.rfft(np.interp(g, at, p[:, i], period=T)) * d, m) for i in (0, 1)], 1)
    return q[np.linspace(0, m, n or len(p), endpoint=False).astype(int)]


def prof(v):
    """half width of a round body: straight sides, soft shoulders"""
    return 1.03 - .13 * np.clip(v, 0, 1) ** 2.4


def body_shape(n, W, H, leg, hang, flare):
    a = np.linspace(math.pi / 2, -math.pi / 2, 120)
    v = .5 + .54 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / 2.7)
    x, y = np.abs(np.cos(a)) ** (2 / 2.7) * W * prof(v), v * H
    if hang:
        up = v > .34
        b = np.linspace(0, 1, 40)
        low = leg * hang + .34 * H                                # from the waist to the hem
        side = np.stack([W * prof(.34) * (1 + flare * .95 * b ** 1.25 + .045 * np.sin(np.pi * b)), .34 * H - b * low], 1)
        u = np.linspace(1, 0, 24)[1:]
        hem = np.stack([side[-1, 0] * u, side[-1, 1] - .030 * (1 - u * u)], 1)
        r = np.vstack([np.stack([x[up], y[up]], 1), side, hem])
    else:
        r = np.stack([x, y], 1)
    q = np.vstack([r, (r * [-1, 1])[::-1][1:-1]])
    return rounded(q, .024 if hang else .010, n)


def inked(s, p, c, w=PU.OUT, seed=0, **k):
    if CTX["body"] and abs(w - PU.OUT * 1.02) < 1e-9:             # the body itself: its outline is made round before anything is drawn on it
        p[:] = body_shape(len(p), *CTX["body"])
        CTX["body"] = None
    if CTX["line"] and w >= .020:
        ink(s, p, w)
        s.fill(p, c, **k)
    else:
        _inked(s, p, c, w, seed, **k)


LINE = (2.3, 9.0)


def draw(d, st):
    line = d.get("line") or (LINE if d.get("outfit") in OUTFIT else None) if not d.get("kind") else None      # these outfits are made for the bold line and bring it along
    if not line:
        return _draw(d, st)
    g = np.array((st.get("light") or {}).get("dir") or (-.6, .8), float)
    side = 1 if g[0] <= 0 else -1                                 # light from the left: the right side is heavy
    old, fit, skirt = dict(CTX), d.get("outfit"), None
    CTX.update(line=line, side=side * (-1 if st.get("flip", 1) < 0 else 1), head=False)
    if fit in OUTFIT and fit in WR.SKIRT:                         # a long coat folds up on the lap: it never goes into the ground
        skirt = WR.SKIRT[fit]
        free = 1 - .80 * st.get("sit", 0) - max(0, st.get("crouch", 0)) * .26 / (PU.LEG * d.get("legs", 1))
        WR.SKIRT[fit] = (min(skirt[0], max(.04, free - .145)), skirt[1])
    CTX["body"] = (PU.BODY_W * d.get("wide", 1), PU.BODY_H * d.get("tall", 1), PU.LEG * d.get("legs", 1), *WR.SKIRT.get(fit, (0, 0)))
    flat, PU._prof = PU._prof, prof
    try:
        return _draw(d, st)
    finally:
        CTX.update(old)
        PU._prof = flat
        if skirt:
            WR.SKIRT[fit] = skirt


# ---------------------------------------------------------------- hair
DEFAULT = dict(hair_c="#5a3322", trim_c="#f0b12f", cap_c="#1f8f86", hat_c="#a9794a", body_c2="#fbf0da")      # colours a design leaves out
HW, HH = PU.HEAD
PU.FRINGE.update(                                                 # every fringe stays above the eyebrows: they carry the expression
    pony=([(.86, .04), (.72, .44), (.36, .74), (-.06, .68), (-.46, .56), (-.70, .38), (-.86, .02)], (.34, .24)),
    pigtails=([(.86, .06), (.70, .44), (.42, .56), (.16, .66), (0, .80), (-.16, .66), (-.42, .56), (-.70, .44), (-.86, .06)], None),
    crop=([(.80, .30), (.60, .52), (.24, .66), (-.24, .66), (-.60, .52), (-.80, .30)], None),
    afro=([(.82, .14), (.66, .48), (.34, .62), (0, .60), (-.34, .63), (-.66, .48), (-.82, .14)], None),
    buzz=([(.80, .30), (.62, .58), (.34, .72), (0, .74), (-.34, .72), (-.62, .58), (-.80, .30)], None),
)
PU.NAPE.update(pony=-.10, pigtails=-.36, afro=-.44, buzz=-.50, crop=-.50)
HALF, HALF_BIG = np.linspace(0, np.pi, 9), np.linspace(0, np.pi, 31)
R2 = (.7548776662, .5698402910)                                   # two steps that never fall into rows


def away():
    """the direction the light goes: where shade and heavy line lie"""
    v = np.array([.88 * CTX["side"], -.475])
    return v / np.hypot(*v)


def soft_line(pts, w, n=34):
    """a lock of hair: points along it, the way across, half its width"""
    l = spl(pts, n)
    t = np.gradient(l, axis=0)
    t /= (np.hypot(t[:, 0], t[:, 1]) + 1e-9)[:, None]
    r = np.interp(np.linspace(0, 1, len(l)), np.linspace(0, 1, len(w)), w)
    r = np.convolve(np.r_[[r[0]] * 3, r, [r[-1]] * 3], np.ones(7) / 7, "valid") / 2
    return l, np.stack([-t[:, 1], t[:, 0]], 1), r


def sweep(P, l, r, c, **k):
    """a round brush pulled along a line: never a hole or a corner, however tightly the line bends"""
    r = np.broadcast_to(np.asarray(r, float), (len(l),))
    v = np.diff(l, axis=0)
    th = np.arctan2(v[:, 1], v[:, 0])
    t = np.gradient(l, axis=0)
    t /= (np.hypot(t[:, 0], t[:, 1]) + 1e-9)[:, None]
    m = np.stack([-t[:, 1], t[:, 0]], 1) * r[:, None]
    good = ((np.diff(l + m, axis=0) * v).sum(1) > 0) & ((np.diff(l - m, axis=0) * v).sum(1) > 0)      # the brush does not fold back here
    i, n = 0, len(v)
    while i < n:                                                  # as long as it runs smoothly: one piece with round ends
        j, w = i + 1, 0.0
        while good[i] and j < n and good[j]:
            w += abs((th[j] - th[j - 1] + np.pi) % (2 * np.pi) - np.pi)
            if w > 1.6:
                break
            j += 1
        h = HALF if r[i] < .035 else HALF_BIG
        a, b = th[i] + np.pi / 2 + h, th[j - 1] - np.pi / 2 + h
        P.fill(np.vstack([l[i + 1:j] - m[i + 1:j], l[j] + r[j] * np.stack([np.cos(b), np.sin(b)], 1), (l[i + 1:j] + m[i + 1:j])[::-1], l[i] + r[i] * np.stack([np.cos(a), np.sin(a)], 1)]), c, **k)
        i = j


def lock_ink(P, l, r, w=1.0):
    """the weighted line round a lock: the brush is fatter than the lock and a little off to the shaded side"""
    thin, heavy = (q / 100 * FACE_W * w for q in CTX["line"] or (3.6, 4.6))
    q = np.clip(r / .050, .30, 1)
    sweep(P, l + away() * ((heavy - thin) / 2 * q)[:, None], r + (heavy + thin) / 2 * q, INK)


def leaf(P, pts, w, c, n=26, **k):
    """a soft stroke, fat in the middle and pointed at both ends"""
    l, m, _ = soft_line(pts, (1, 1), n)
    t = (np.sin(np.linspace(0, np.pi, len(l))) ** .75 * w / 2)[:, None]
    P.fill(np.vstack([l + m * t, (l - m * t)[::-1]]), c, **k)


def lock_fill(P, l, m, r, c, strands=2, edge=0):
    H, n = away(), len(l)
    if edge:
        sweep(P, l, r + edge, INK)
    sweep(P, l, r, sh(c, .66))
    sweep(P, l - H * (r * .20)[:, None], r * .80, c)              # the lit part, one clear edge
    g = 1 if m[n // 2] @ H > 0 else -1
    i, j = int(n * .16), int(n * .60)
    leaf(P, (l - H * (r * .46)[:, None])[i:j:3], float(r.max()) * .34, mix(c, "#ffffff", .22))
    for q in range(strands):
        i, j, o = int(n * (.16 + .16 * q)), int(n * (.66 + .12 * q)), (.05, .52, -.32)[q]
        P.line(l[i:j] + m[i:j] * (r[i:j] * o * g)[:, None], .016, INK, .004)


def lock(P, pts, w, c, seed=0, strands=2):
    l, m, r = soft_line(pts, w)
    lock_ink(P, l, r)
    lock_fill(P, l, m, r, c, strands)


def strokes(P, D, lines, k, r=1.03, w=.021):
    """bold curved strokes that sit on the head and go round with it: (degrees from the nose, height) from the thick end to the tip"""
    for q in lines:
        q = spl(q, 26)
        xy, z = PU.globe(q[:, 0], q[:, 1], D, r)
        show = z > .10 * np.sqrt(np.maximum(0, 1 - np.minimum(1, q[:, 1] ** 2)))
        if show[0]:
            n = len(show) if show.all() else int(np.argmin(show))
            if n > 6:
                P.line(xy[:n], w, INK, .004, k=k)


def plump(P, d, seed, D, head, name, puff, lines, sigma=4.0):
    """one round volume of hair: its edge on the face, one shade, one soft light, a few strokes"""
    c, H = d["hair_c"], away()
    v, y, ed = hairline_seen(name, D, 0, sigma)
    lowq = PU.globe(v, y, 0)[0] * np.stack([1 + .012 * np.clip((np.abs(v) - 66) / 24, 0, 1), np.ones(len(v))], 1)
    A = np.linspace(ed(y[-1]), math.pi - ed(y[0]), 90)
    k = 1.012 + (puff(np.degrees(A)) - (.045 if d.get("hat") else 0) - 1.012) * soft(np.sin(np.linspace(0, np.pi, 90)) * 1.7)
    q = rounded(np.vstack([np.stack([np.cos(A) * HW * k, np.sin(A) * HH * k], 1), lowq]), .009, 170)
    P.fill(q + [.008, -.026], "#7d6fae", a=.26, k=head)
    P.inked(q, sh(c, .68), PU.OUT, seed)
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    P.fill(np.stack([np.cos(a) * HW * 1.10, np.sin(a) * HH * 1.16], 1) - H * .062 + [0, .02], c, k=q)
    if not d.get("hat"):
        t = np.radians(90 + CTX["side"] * np.linspace(14, 58, 9))
        leaf(P, np.stack([np.cos(t) * HW * .93, np.sin(t) * HH * .97 + .012], 1), .058, mix(c, "#ffffff", .20), k=q)
    strokes(P, D, lines, q)
    return q


def tie(P, x, y, c, r=.040):
    P.inked(ring(x, y, r * 1.25, r, 22, 2.4), c, .013, 1)
    P.line([(x - r * .5, y + r * .30), (x + r * .3, y + r * .38)], .007, "#ffffff", .003, a=.8)


def h_pony(P, d, seed, layer, deg, head):
    D = (deg + 180) % 360 - 180
    a = rad(180 + D - 30 * math.exp(-(D / 24) ** 2))              # tied high at the back; seen from the front it has swung to one side
    s, front = sin(a), cos(a) > .05

    def tail():
        x0 = s * .40 * HW
        lock(P, [(x0, HH * .86), (x0 + s * .52 * HW, HH * 1.42), (s * 1.72 * HW, HH * 1.16), (s * 2.02 * HW, HH * .18), (s * 1.74 * HW, -HH * .56), (s * 1.92 * HW, -HH * 1.02)],
             (.12, .25, .31, .28, .19, .045), d["hair_c"], seed, 2)
        tie(P, x0 + s * .10 * HW, HH * 1.12, d.get("trim_c", CORAL), .044)
    if layer == "under":
        if not front:
            tail()
        return
    back = [[(g * l, y0), (g * (l + 22), y1), (g * (l + 52), .93)] for g in (-1, 1) for l, y0, y1 in ((62, .30, .66), (92, .02, .52), (128, -.02, .50))]
    plump(P, d, seed, D, head, "pony", lambda z: 1.10 + .055 * np.exp(-((z - 90) / 40) ** 2),
          [[(16, .80), (-14, .80), (-46, .52)], [(20, .90), (-28, .92), (-66, .50)], [(26, .80), (44, .66), (58, .36)]] + back)      # the fringe sweeps from the parting to both sides
    if front:
        tail()


def h_pigtails(P, d, seed, layer, deg, head):
    D = (deg + 180) % 360 - 180

    def tail(sd):
        s, o = sin(rad(sd * 96 + deg)), sin(rad(sd * 122 + deg))  # tied over the ears, they stand out and a little back
        x0, y0 = s * 1.00 * HW, HH * .30
        lock(P, [(x0 + o * .025, y0 + .012), (x0 + o * .155, y0 + .060), (x0 + o * .285, y0 - .050), (x0 + o * .255, y0 - .195), (x0 + o * .300, y0 - .290)], (.030, .165, .225, .185, .050), d["hair_c"], seed + sd, 2)
        tie(P, x0 + o * .030, y0 + .014, d.get("trim_c", CORAL), .040)
    if layer == "over":
        lines = [[(g * a, b) for a, b in q] for g in (-1, 1) for q in ([(10, .90), (34, .80), (58, .52)], [(20, .97), (62, .82), (82, .48)], [(166, .90), (142, .80), (114, .48)], [(168, .66), (148, .56), (122, .36)])]
        q = plump(P, d, seed, D, head, "pigtails", lambda z: 1.10 + .045 * np.exp(-((z - 90) / 44) ** 2), lines)
        strokes(P, D, [[(0, .80), (0, .92), (0, .995)], [(180, -.28), (180, .3), (180, .97)]], q, 1.06, .017)      # the parting
    for sd in (-1, 1):
        if (cos(rad(sd * 96 + deg)) > .02) == (layer == "over"):
            tail(sd)


def h_crop(P, d, seed, layer, deg, head):
    if layer == "over":
        lines = [[(g * l, y0), (g * (l + 5), (y0 + y1) / 2), (g * (l - 3), y1)] for g in (-1, 1) for l, y0, y1 in ((70, -.02, .42), (92, -.06, .40), (124, -.36, .30), (152, -.40, .26))]
        plump(P, d, seed, (deg + 180) % 360 - 180, head, "crop", lambda z: 1.10 + .05 * np.exp(-((z - 90) / 42) ** 2), lines)


def stubble(P, D, v, y, c, head, n=70, top=.94, deep=1.5):
    for i in range(n):
        l_, y_ = (i * 360 * R2[0] + D) % 360 - 180, top - deep * ((i * R2[1]) % 1)
        if abs(l_) < 80 and y_ > np.interp(l_, v, y) + .07:
            g = PU.globe([l_], [y_], 0)[0][0]
            P.line([g, g + [.003, .015]], .006, c, k=head)


def round_hairline(name, wave=0.0, sigma=7.0):
    """the library's hairline without its corners, once round the head and a bit"""
    lon, low, _ = PU._hairline(name)
    g = np.arange(-60, 300, 1.5)
    y = np.interp(g, lon, low, period=360)
    q = np.exp(-.5 * (np.arange(-20, 21) * 1.5 / sigma) ** 2)
    y = np.convolve(np.r_[y[-20:], y, y[:20]], q / q.sum(), "valid") + wave * np.abs(np.sin(np.radians(g * 9)))
    return np.r_[g - 360, g, g + 360], np.r_[y, y, y]


def hairline_seen(name, D, wave=0.0, sigma=7.0):
    lon, low = round_hairline(name, wave, sigma)
    sel = (lon + D > -120) & (lon + D < 120)
    v, y = PU.seen(lon[sel], low[sel], D)[0]
    return v, y, lambda q: math.asin(max(-1, min(1, q)))


def h_mohawk(P, d, seed, layer, deg, head):
    c, D = d["hair_c"], (deg + 180) % 360 - 180
    sn, cs = sin(rad(D)), cos(rad(D))
    if layer == "over":
        v, y, ed = hairline_seen("buzz", D)                           # shaved sides: a flat tone where hair would grow
        lowq = PU.globe(v, y, 0)[0]
        A = np.linspace(ed(y[-1]), math.pi - ed(y[0]), 60)
        P.fill(np.vstack([np.stack([np.cos(A) * HW, np.sin(A) * HH], 1), lowq]), mix(sh(c, .55), d.get("skin", "#fff7e8"), .42), k=head)
        P.line(lowq, .009, sh(c, .50), k=head)
        stubble(P, D, v, y, sh(c, .42), head)
    F = np.array([64, 80, 97, 115, 134, 154.0])                   # one crest over the middle of the head, from the forehead to the neck
    L = np.array([.190, .262, .300, .275, .225, .165])
    B = np.array([.80, .96, 1, 1, .92, .80])
    r0 = .072 * abs(sn) + .098 * abs(cs)
    fan = []
    for i, (f, l) in enumerate(zip(F, L)):
        if (cos(rad(f)) * cs > -.12) != (layer == "over"):
            continue
        y0, z0, g = sin(rad(f)), cos(rad(f)), rad(90 + (f - 90) * .62)
        e = np.array([sn * cos(g), sin(g)])
        b = np.array([sn * z0 * HW, y0 * HH]) * .93 + e * r0 * .30
        tip = np.array([-sn * .075 + .050 * cs, 0])               # all tips blow the same way: back, and a little to one side from the front
        fan.append((z0 * cs, i, soft_line([b, b + e * l * .36 - tip * .30, b + e * l * .74 + tip * .10, b + e * l * 1.10 + tip * 1.15], np.array([.72, 1.08, 1.10, .84, .46, .10]) * 2 * r0 * B[i], 30)))
    fan.sort(key=lambda q_: q_[0])
    for _, i, (l, m, r) in fan:                                      # first all the ink, then all the colour: one crest with one line round it
        lock_ink(P, l, r)
    for _, i, (l, m, r) in fan:
        lock_fill(P, l, m, r, c, 1, .0055)


def h_afro(P, d, seed, layer, deg, head):
    c, D = d["hair_c"], (deg + 180) % 360 - 180
    lit, dark = mix(c, "#c9804a", .26), sh(c, .66)
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    bump = .985 + .085 * np.abs(np.sin(a * 4.5 + .55 + rad(D) * .5)) ** .8
    o, H = np.array([-.05 * sin(rad(D)), HH * .36]), away()       # it sits on the head, not round the chin
    big = np.stack([ca * HW * 1.44 * (1 - .16 * np.clip(-sa, 0, 1) ** 1.5), sa * HH * np.where(sa > 0, 1.24, .98)], 1) * bump[:, None] + o
    glow = np.stack([ca * HW * 1.26, sa * HH * 1.10], 1) + o - H * .085

    def curls(k_, ok):
        for i in range(64):                                      # little curls that go round with the head
            l_, y_ = (i * 360 * R2[0] + D) % 360 - 180, 1.0 - 1.85 * ((i * R2[1]) % 1)
            if abs(l_) > 78:
                continue
            x_, q_ = math.sqrt(max(0, 1 - y_ * y_)) * sin(rad(l_)), y_
            g = o + [HW * 1.30 * x_, HH * (1.12 if q_ > 0 else .84) * q_]
            if ok(g):
                u = ((g - o - (-H * .085)) / [HW * 1.26, HH * 1.10])
                on = u @ u < 1
                P.line(rot(ring(g[0], g[1], .046 * max(.5, cos(rad(l_))), .040, 24)[1:15], i * 1.7, g), .018, sh(c, .52) if i % 3 or not on else mix(lit, "#ffffff", .16), .005, k=k_)
    if layer == "under":
        phones(P, d, D, False)
        P.inked(big, dark, PU.OUT, seed)
        P.fill(glow, lit, k=big)
        curls(big, lambda g: np.hypot(g[0] / HW, g[1] / HH) > (1.02 if g[1] > -.1 else .95))      # only those that show beside the head
        return
    v, y, ed = hairline_seen("afro", D, -.035)
    lowq = PU.globe(v, y, 0)[0] * np.stack([1 + .10 * np.clip((np.abs(v) - 62) / 24, 0, 1), np.ones(len(v))], 1)
    A = np.linspace(ed(y[-1]), math.pi - ed(y[0]), 80)
    cap = rounded(np.vstack([np.stack([np.cos(A) * HW * 1.205, np.sin(A) * HH * 1.205], 1), lowq]), .020, 170)
    P.fill(cap + [.006, -.024], "#7d6fae", a=.26, k=head)
    sweep(P, lowq[1:-1:2], .0135, INK)
    for g in (-1, 1):                                             # the tip beside the cheek has its own line
        e = cap[(cap[:, 0] * g > .6 * HW) & (cap[:, 1] < HH * .10)]
        if len(e) > 6 and e[:, 1].min() < -.25 * HH:
            P.fill(_grow(rounded(np.vstack([e, [[g * .7 * HW, HH * .10]]]) if e[:, 1].max() < 0 else e, .004), .0135, 0, 0), INK)
    P.fill(cap, dark)
    P.fill(glow, lit, k=cap)
    curls(cap, lambda g: np.hypot(g[0] / HW, g[1] / HH) < 1.12 and g[1] / HH > np.interp(g[0], lowq[:, 0], y) + .05)
    phones(P, d, D, True)


def phones(P, d, D, over):
    """headphones: a band over the hair from ear to ear, a cup on each ear"""
    c = d.get("phones_c")
    if not c:
        return
    sn, cs = sin(rad(D)), cos(rad(D))
    t = np.linspace(math.pi * .03, math.pi * .97, 48)
    far = max(.26, float(soft((.24 - abs(sn)) / .10)))             # the far half goes behind the hair: near the top it narrows and is gone
    u_ = np.cos(t) * np.sign(sn or 1)
    t, u_ = (t[u_ < far], u_[u_ < far]) if over else (t[u_ > .02], u_[u_ > .02])
    if len(t) > 3:
        f = np.clip((far - u_) / .24, .12, 1) ** .7 if over and far < 1 else np.ones(len(t))
        q = np.stack([np.cos(t) * HW * 1.31 * cs - .05 * sn, HH * .16 + np.sin(t) * HH * 1.56], 1)
        H, up = away(), np.stack([np.cos(t) * cs, np.sin(t)], 1)
        q = q + up * ((1 - f) * .024)[:, None]
        sweep(P, q + H * .007, .021 * f + .014, INK)
        sweep(P, q, .021 * f, sh(c, .72))
        sweep(P, q - H * .005 * f[:, None], .015 * f, c)
        u = (t > math.pi * .22) & (t < math.pi * .50)
        if u.sum() > 5:
            leaf(P, (q - H * .010)[u][::2], .013, mix(c, "#ffffff", .5))
    for sd in sorted((-1, 1), key=lambda e: -e * sn):
        z, x = -sd * sn, sd * cs * HW * 1.24 - .02 * sn
        if (z > -.30) != over:
            continue
        w = .058 + .062 * abs(sn)
        P.inked(ring(x - sd * cs * .030, HH * .06, w * .8, .112, 32, 2.5), NAVY, .017, 1)
        P.inked(ring(x + sd * cs * .012, HH * .06, w, .098, 32, 2.5), c, .017, 1)
        if abs(sn) > .35:
            P.fill(ring(x, HH * .06, w * .52, .052, 24), sh(c, .72))
        P.line([(x - w * .30, HH * .22), (x - w * .36, HH * .04)], .005, "#ffffff", .012, a=.75)


HAIR = dict(crop=h_crop, pony=h_pony, pigtails=h_pigtails, mohawk=h_mohawk, afro=h_afro)


def hair(P, d, seed, layer, deg=0, head=None):
    old, CTX["head"] = CTX["head"], True
    try:
        f = HAIR.get(d.get("hair"))
        return f(P, {**DEFAULT, **d}, seed, layer, deg, head) if f else _hair(P, d, seed, layer, deg, head)
    finally:
        CTX["head"] = old


# ---------------------------------------------------------------- the fedora
def hat(P, d, view, seed, deg=0, head=None, fig=None):
    old, CTX["head"] = CTX["head"], True
    try:
        if d.get("hat") != "fedora":
            return _hat(P, d, view, seed, deg, head, fig)
        d = {**DEFAULT, **d}
        c, back = d["hat_c"], view == "back"
        cs, sn, hx = cos(rad(deg)), sin(rad(deg)), CTX["side"]
        tl, o = rad(-5) * cs, (0, HH * .7)
        S = np.array(PU.HEAD)
        R = lambda q: rot((np.asarray(q, float) + [0, .07]) * S, tl, o)
        flat = dict(a=.999)                                       # painted as it is: the library adds no second shade
        L = lambda pts, w, col=INK, w1=None, **k: P.line(R(spl(pts, 24)), w, col, w1, **k)
        dip = .10 * cs                                            # the brim is snapped down over the eyes and up at the back
        e = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        bx, by = 1.56 + .05 * abs(sn), .185
        curl = .10 * np.abs(np.cos(e)) ** 3                       # the sides turn up a little
        brim = np.stack([np.cos(e) * bx + .10 * sn * (1 if abs(sn) > .3 else abs(sn) / .3), .66 + np.sin(e) * by - dip * np.sin(e) * -.6 - dip * .5 + curl + .06 * sn * np.cos(e) * -1], 1)
        if head is not None and not back:
            P.fill(R(brim) + [.006, -.040], "#6f62a6", a=.30, k=head)
        b = R(brim)
        P.inked(b, c, PU.OUT, seed)
        P.fill(R(brim * [.96, 1] + [0, -.085]), sh(c, .66), k=b, **flat)  # the shaded lower half of the brim
        P.fill(R(brim * [.98, .80] + [-.05 * hx, .165]), sh(c, 1.10), k=b, **flat)
        top = [(-.86, .66), (-.93, 1.02), (-.84, 1.40), (-.56, 1.66), (-.20, 1.70), (.04, 1.61), (.26, 1.69), (.58, 1.64), (.85, 1.38), (.93, 1.00), (.86, .64)]
        q = R(np.vstack([spl(top, 70), spl([(.86, .64), (.4, .55 - dip * .3), (0, .53 - dip * .4), (-.4, .56 - dip * .3), (-.86, .66)], 24)]))
        P.inked(q, c, PU.OUT * .95, seed)
        P.fill(R(np.vstack([spl([(hx * .50, 1.75), (hx * .34, 1.30), (hx * .46, .50)], 16), [(hx * 1.2, .5), (hx * 1.2, 1.8)]])), sh(c, .72), k=q, **flat)
        L([(-hx * .70, 1.02), (-hx * .64, 1.32), (-hx * .46, 1.54)], .005, sh(c, 1.5), .022, k=q)
        if not back or abs(sn) > .5:                              # the pinch in the crown looks where the face looks
            x = .05 + .50 * sn
            L([(x - .16 * abs(cs), 1.60), (x - .02, 1.36), (x + .02 * cs, 1.14)], .020, INK, .004, k=q)
            if abs(cs) > .6:
                L([(x + .22 * abs(cs), 1.62), (x + .13, 1.40), (x + .10 * cs, 1.22)], .013, INK, .003, k=q)
        u = np.linspace(-1.2, 1.2, 24)
        dn = -.10 * (1 - (u / 1.2) ** 2) - dip * .4 * (1 - (u / 1.2) ** 2)
        for g, col in ((.026, INK), (0, d.get("band_c", NAVY))):
            P.fill(R(np.vstack([np.stack([u, .68 + dn - g], 1), np.stack([u, .93 + dn + g], 1)[::-1]])), col, k=q, **flat)
        P.fill(R(np.vstack([np.stack([u, .84 + dn], 1), np.stack([u, .87 + dn], 1)[::-1]])), sh(d.get("band_c", NAVY), 1.35), k=q, **flat)
        P.fill(R(np.vstack([np.stack([u * 0 + hx * (.40 + .1 * u), .66 + dn + .28 * (u + 1.2) / 2.4], 1), [(hx * 1.3, 1.1), (hx * 1.3, .4)]])), "#190f2e", k=q, a=.30)
        a = float((62 + deg + 180) % 360 - 180)                   # the bow of the band, over one ear
        if abs(a) < 84:
            x, f = .92 * sin(rad(a)), max(.25, cos(rad(a)))
            P.inked(R([(x - .15 * f, .62), (x + .15 * f, .64), (x + .17 * f, .92), (x - .13 * f, .90)]), sh(d.get("band_c", NAVY), 1.12), .012, 1)
            P.line(R([(x + .02, .64), (x + .02, .90)]), .008)
    finally:
        CTX["head"] = old


# ---------------------------------------------------------------- clothes
WR.SKIRT.update(trench=(.40, .20), raincoat=(.34, .26))
OUTFIT = {}


def outfit(f):
    OUTFIT[f.__name__] = f
    return f


class Cloth:
    """the wardrobe's way of drawing on a body: u -1..1 round the front, v 0..1 from hips to neck"""

    def __init__(s, P, d, b, view, phi):
        s.P, s.d, s.b, s.phi, s.front, s.back = P, d, b, phi, view != "back", view == "back"
        s.c, s.c2, s.trim = d["body_c"], d.get("body_c2", CREAM), d.get("trim_c", MUSTARD)
        s.W, s.H, s.LEG = PU.BODY_W * d.get("wide", 1), PU.BODY_H * d.get("tall", 1), PU.LEG * d.get("legs", 1)
        s.hang, s.flare = WR.SKIRT.get(d.get("outfit"), (0, 0))
        s.hx = CTX["side"]

    def M0(s, q):
        q = np.asarray(q, float)
        u, v = q[:, 0], q[:, 1]
        return np.stack([s.W * PU._prof(np.clip(v, 0, 1)) * (1 + s.flare * np.clip(-v, 0, 1)) * u, np.where(v < 0, v * s.LEG, s.H * v) - .026 * (1 - np.minimum(1, u * u))], 1)

    def turn(s, u):
        """a place on the front (or, seen from behind, on the back) after the turn"""
        a = s.phi if s.front else (s.phi - 180)
        return 1.12 * np.sin(np.radians(np.clip(WR._lon(np.asarray(u, float) / 1.12, a), -90, 90)))

    def M(s, q):
        q = np.array(q, float)
        q[:, 0] = s.turn(q[:, 0])
        return s.M0(q)

    def dense(s, q):
        return np.vstack([np.linspace(a, e, 9)[:-1] for a, e in zip(q, list(q[1:]) + [q[0]])])

    def F(s, q, col, **o):
        s.P.fill(s.M(s.dense([tuple(e) for e in q])), col, k=s.b, **o)

    def F0(s, q, col, **o):
        s.P.fill(s.M0(s.dense([tuple(e) for e in q])), col, k=s.b, **o)

    def L(s, q, w=.012, col=INK, w1=None, **o):
        s.P.line(s.M(spl(q, 22) if len(q) > 2 else np.linspace(q[0], q[1], 14)), w, col, w1, k=s.b, **o)

    def box(s, q, col, w=.011, soft_=.30):
        q, o = np.asarray(q, float), []
        for a, p, b in zip(np.roll(q, 1, 0), q, np.roll(q, -1, 0)):
            a, b, t = p + (a - p) * soft_, p + (b - p) * soft_, np.linspace(0, 1, 6)[:, None]
            o.append((1 - t) ** 2 * a + 2 * t * (1 - t) * p + t * t * b)
        o = np.vstack(o)
        m = s.M(np.vstack([np.linspace(a, b, 4)[:-1] for a, b in zip(o, np.roll(o, -1, 0))]))
        s.P.fill(_grow(m, w, 0, 0), INK, k=s.b)
        s.P.fill(m, col, k=s.b)
        return m

    def band(s, v0, v1, col, ink=.018, **o):
        u = np.linspace(-1.3, 1.3, 24)
        if ink:
            s.P.fill(s.M0(np.vstack([np.stack([u, u * 0 + v0 - ink], 1), np.stack([u, u * 0 + v1 + ink], 1)[::-1]])), INK, k=s.b)
        s.P.fill(s.M0(np.vstack([np.stack([u, u * 0 + v0], 1), np.stack([u, u * 0 + v1], 1)[::-1]])), col, k=s.b, **o)

    def dot(s, u, v, col, r=.016, hole=False):
        x, y = s.M([(u, v)])[0]
        f = max(.35, cos(rad(float(WR._lon(np.array(u) / 1.12, s.phi if s.front else s.phi - 180)))))
        s.P.fill(ring(x, y, (r + .008) * f, r + .008, 20), INK, k=s.b)
        s.P.fill(ring(x, y, r * f, r, 20), col, k=s.b)
        s.P.fill(ring(x - r * .3 * f, y + r * .3, r * .28 * f, r * .28, 10), "#ffffff", a=.85, k=s.b)

    def shade(s, v0=-1.1, v1=1.12, edge=.44, k=.72):
        """one flat tone of shade down the heavy side, with a clear soft-cut edge"""
        v = np.linspace(v0, v1, 26)
        e = edge + .07 * np.sin(v * 5.2 + 1) - .10 * np.clip(.35 - v, 0, 1)
        s.P.fill(s.M0(np.vstack([np.stack([e * s.hx, v], 1), np.stack([v * 0 + 1.4 * s.hx, v], 1)[::-1]])), "#2a1740", k=s.b, a=1 - k)
        s.P.fill(s.M0(np.vstack([np.stack([(e + .30) * s.hx, v], 1), np.stack([v * 0 + 1.4 * s.hx, v], 1)[::-1]])), "#2a1740", k=s.b, a=(1 - k) * .55)
        v = np.linspace(.18, .92, 16)
        s.P.fill(s.M0(np.vstack([np.stack([-s.hx * (.80 + .02 * np.sin(v * 9)), v], 1), np.stack([-s.hx * (.68 - .03 * np.cos(v * 6)), v], 1)[::-1]])), "#ffffff", k=s.b, a=.26)

    def folds(s, *rows):
        """tapered creases: (u, v) to (u, v)"""
        for a, m, e in rows:
            s.L([a, m, e], .015, INK, .003)


def zipper(s, v0, v1, u=0.0, col="#e9ebf2"):
    s.L([(u, v0), (u, v1)], .026)
    s.L([(u, v0), (u, v1)], .011, col)
    n = int(abs(v1 - v0) * 22)
    for v in np.linspace(v0, v1, n)[1:-1]:
        s.L([(u - .030, v), (u + .030, v)], .0045)


@outfit
def courier(s):
    """windbreaker in two colours with a zip, and a messenger bag on a wide strap"""
    c, c2, t = s.c, s.c2, s.trim
    u = np.linspace(-1.3, 1.3, 30)
    dip = .60 + .10 * np.abs(u) * .6
    s.P.fill(s.M0(np.vstack([np.stack([u, dip], 1), np.stack([u, u * 0 + 1.2], 1)[::-1]])), c2, k=s.b)       # the light yoke
    s.P.line(s.M0(np.stack([u, dip], 1)), .013, k=s.b)
    s.P.line(s.M0(np.stack([u, dip - .040], 1)), .012, sh(c, .70), k=s.b)
    s.band(-.2, .085, sh(c, .72), .014)                           # ribbed hem
    for x in np.linspace(-.95, .95, 13):
        s.L([(x, -.05), (x, .075)], .007, sh(c, .42))
    if s.front:
        for sd in (-1, 1):                                        # stand-up collar, a little open
            s.box([(sd * .03, .86), (sd * .20, .92), (sd * .54, .98), (sd * .50, 1.14), (sd * .10, 1.12)], c, .012)
        zipper(s, .86, .085)
        s.box([(-.025, .74), (.045, .74), (.055, .66), (-.015, .66)], MUSTARD, .008)
        s.box([(.30, .47), (.72, .50), (.72, .535), (.30, .505)], sh(c, .58), .008)            # chest pocket with its own zip
        s.box([(.69, .485), (.76, .485), (.76, .42), (.70, .42)], MUSTARD, .007)
        for sd in (-1, 1):
            s.L([(sd * .34, .30), (sd * .62, .14)], .018, INK, .010)
        s.folds(((-.80, .44), (-.62, .40), (-.50, .33)), ((.86, .36), (.68, .30), (.60, .22)))
    else:
        s.box([(-.42, .74), (.42, .74), (.42, .80), (-.42, .80)], "#eef0f4", .008)             # a bright strip that shines at night
        s.folds(((-.5, .46), (-.3, .38), (-.22, .24)), ((.52, .42), (.34, .36), (.24, .20)))
    s.shade()
    k = -1 if s.front else 1                                      # the strap goes from one shoulder to the bag on the other hip
    q = [(k * .60, 1.14), (k * .02, .60), (-k * .92, .13)]
    s.L(q, .080)
    s.L(q, .054, t)
    s.L([(a - .02, b + .03) for a, b in q], .007, sh(t, 1.45))
    a = rad(74 + s.phi)
    z, x = cos(a), sin(a)
    if z > -.75:                                                  # the bag hangs over the edge of the body and goes round with it
        w = .070 + .075 * max(0, 1 - abs(x) * .75)
        cx, cy = s.W * 1.06 * x, s.H * .02
        B = np.array(ring(cx, cy, w * 1.15, .108, 36, 4.2))
        s.P.inked(B, t, .021, 2)
        s.P.fill(np.vstack([[(cx + s.hx * w * .35, cy + .12)], [(cx + s.hx * w * .30, cy - .12)], [(cx + s.hx * w * 1.4, cy - .12)], [(cx + s.hx * w * 1.4, cy + .12)]]), sh(t, .70), k=B)
        fl = np.vstack([[(cx - w * 1.2, cy + .12)], spl([(cx - w * 1.2, cy - .005), (cx, cy - .040), (cx + w * 1.2, cy - .005)], 14), [(cx + w * 1.2, cy + .12)]])
        s.P.line(fl[1:-1], .012, k=B)
        s.P.fill(ring(cx, cy - .036, .017, .017, 16), INK)
        s.P.fill(ring(cx, cy - .036, .010, .010, 14), MUSTARD)
        s.P.line([(cx - w * .7, cy + .075), (cx - w * .1, cy + .080)], .005, "#ffffff", .012, a=.7, k=B)


@outfit
def trench(s):
    """long double-breasted coat: wide collar, storm flap, straps on the shoulders, tied belt"""
    c, lo = s.c, sh(s.c, .82)
    belt = s.d.get("belt_c", BROWN)
    s.band(-.86, -.375, sh(c, .90), .010)                         # a seam above the hem
    if s.front:
        s.F([(-.30, 1.14), (.30, 1.14), (.02, .60), (-.04, .60)], s.c2)
        s.box([(-.085, .93), (.085, .93), (.055, .84), (.10, .66), (0, .60), (-.10, .66), (-.055, .84)], s.d.get("tie_c", CORAL), .009)
        s.L([(.10, .62), (.13, .30), (.16, -.86)], .013)          # the edge of the overlap
        s.box([(.28, .70), (.92, .60), (1.06, .66), (.98, 1.02), (.44, 1.10)], lo, .010)       # storm flap on one shoulder
        for sd in (-1, 1):                                        # wide lapels with a notch
            s.box([(sd * .03, .56), (sd * .36, .68), (sd * .58, .72), (sd * .50, .82), (sd * .64, .86), (sd * .52, 1.14), (sd * .24, 1.14)], sh(c, 1.14), .012)
            s.L([(sd * .50, .82), (sd * .30, .86)], .009, INK, .004)
        for v in (.46, .14, -.12):
            for u in (-.26, .42):
                s.dot(u, v, BROWN, .019)
        for sd in (-1, 1):
            s.box([(sd * .52, -.10), (sd * .90, -.05), (sd * .92, -.10), (sd * .54, -.15)], sh(c, 1.08), .010)      # slanted pocket flaps
        s.folds(((-.70, .24), (-.60, .12), (-.62, -.02)), ((.74, .24), (.66, .10), (.72, -.02)), ((-.30, .22), (-.32, .08), (-.24, -.06)))
    else:
        s.box([(-1.05, .66), (-.5, .60), (0, .56), (.5, .60), (1.05, .66), (.80, 1.16), (-.80, 1.16)], lo, .011)     # rain cape across the back
        s.L([(0, .20), (0, -.86)], .015)
        s.folds(((-.42, .20), (-.46, .02), (-.40, -.14)), ((.44, .20), (.48, .0), (.40, -.12)))
    s.band(.24, .335, belt, .017)
    s.band(.300, .312, sh(belt, 1.45), 0)
    if s.front:
        s.box([(-.20, .215), (.08, .215), (.08, .36), (-.20, .36)], MUSTARD, .010)
        s.box([(-.13, .255), (.01, .255), (.01, .32), (-.13, .32)], belt, .006)
        s.box([(.12, .33), (.26, .33), (.34, -.02), (.18, -.04)], belt, .010)                  # the loose end hangs down
    s.shade()


@outfit
def biker(s):
    """leather jacket: slanted zip, wide lapels with studs, quilted shoulders; a cream shirt with a flash on it"""
    c, hi, metal = s.c, sh(s.c, 1.30), "#d5d9e4"
    s.band(-.2, .11, sh(c, .74), .014)
    if s.front:
        s.F([(-.62, 1.14), (.56, 1.14), (.46, .11), (-.12, .11)], s.c2)
        s.L([(-.30, .96), (.02, .88), (.32, .97)], .010, sh(s.c2, .70))
        s.box([(.00, .74), (.26, .74), (.17, .585), (.33, .585), (.02, .25), (.10, .47), (-.06, .47)], s.trim, .010)      # the flash
        s.L([(-.56, 1.12), (-.24, .60), (-.12, .11)], .018)       # the open edges
        s.L([(.56, 1.12), (.50, .60), (.47, .11)], .018)
        s.L([(-.50, 1.05), (-.205, .60), (-.085, .12)], .007, metal)
        s.box([(-.27, .50), (-.52, .58), (-.84, .70), (-.72, .79), (-.88, .87), (-.70, 1.15), (-.52, 1.15)], hi, .013)
        s.box([(.50, .54), (.68, .64), (.90, .72), (.79, .80), (.92, .88), (.74, 1.15), (.55, 1.15)], hi, .013)
        for u, v in ((-.64, .735), (-.72, .865), (-.62, 1.00), (.74, .755), (.80, .865), (.68, 1.00)):
            s.dot(u, v, metal, .0105)
        s.box([(-.86, .36), (-.44, .26), (-.43, .295), (-.85, .395)], metal, .007)             # slanted pocket zips
        s.box([(.62, .26), (.92, .34), (.92, .375), (.61, .295)], metal, .007)
        s.box([(-.44, .015), (-.20, .015), (-.20, .125), (-.44, .125)], metal, .009)
        s.box([(-.37, .045), (-.27, .045), (-.27, .095), (-.37, .095)], INK, .002)
        s.folds(((-.90, .52), (-.74, .48), (-.62, .50)), ((.92, .52), (.78, .46), (.66, .46)))
    else:
        s.L([(-1.0, .82), (0, .88), (1.0, .82)], .012)
        a = np.linspace(math.pi / 2, math.pi / 2 + 2 * math.pi, 10, endpoint=False)
        q = np.stack([np.cos(a) * np.where(np.arange(10) % 2, .19, .46), .50 + np.sin(a) * np.where(np.arange(10) % 2, .068, .165) * 1.05], 1)
        s.box([tuple(e) for e in q], s.trim, .012)
        for u in (-.5, -.25, 0, .25, .5):
            s.dot(u, .06, metal, .010)
    s.shade()


@outfit
def tracktop(s):
    """track jacket: two stripes over the shoulders and round the hem, stand-up collar, a record on a chain"""
    c, t = s.c, s.trim
    s.band(-.2, .13, sh(c, .72), .014)
    s.band(.035, .080, t, 0)
    for sd in (-1, 1):
        for a in (.70, .90):
            s.L([(sd * (a - .06), 1.14), (sd * a, .84), (sd * (a + .10), .56)], .040)
            s.L([(sd * (a - .06), 1.14), (sd * a, .84), (sd * (a + .10), .56)], .022, t)
    if s.front:
        s.F([(-.16, 1.14), (.16, 1.14), (.01, .78), (-.01, .78)], CREAM)
        for sd in (-1, 1):
            s.box([(sd * .02, .78), (sd * .20, .86), (sd * .52, .96), (sd * .46, 1.15), (sd * .16, 1.15)], sh(c, 1.16), .012)
            s.L([(sd * .09, .88), (sd * .28, .955), (sd * .48, 1.02)], .012, t)
        zipper(s, .78, .13)
        for sd in (-1, 1):
            s.L([(sd * .40, .40), (sd * .68, .22)], .020, INK, .012)
        s.folds(((-.84, .50), (-.68, .44), (-.58, .36)), ((.86, .48), (.72, .42), (.62, .34)))
        ch = s.M(spl([(-.42, .98), (-.30, .70), (0, .545), (.30, .70), (.42, .98)], 22))
        s.P.line(ch, .026, k=s.b)
        for e in ch[::1]:
            s.P.fill(ring(e[0], e[1], .0085, .0085, 8), MUSTARD, k=s.b)
        x, y = s.M([(0, .46)])[0]
        f = max(.4, cos(rad(s.phi)))
        s.P.fill(ring(x, y, .068 * f, .068, 30), INK)
        s.P.fill(ring(x, y, .058 * f, .058, 30), "#33293f")
        for r in (.049, .040):
            s.P.line(ring(x, y, r * f, r, 30), .0035, "#6d6180")
        s.P.fill(ring(x, y, .026 * f, .026, 22), CORAL)
        s.P.fill(ring(x, y, .006, .006, 10), CREAM)
        s.P.line([(x - .042 * f, y + .018), (x - .024 * f, y + .040)], .004, "#ffffff", .011, a=.8)
    else:
        s.L([(-.6, .84), (0, .80), (.6, .84)], .012)
        s.box([(-.36, .48), (.36, .48), (.36, .62), (-.36, .62)], t, .011)
        s.L([(-.22, .55), (.22, .55)], .020, sh(c, .70))
        s.folds(((-.5, .38), (-.34, .30), (-.28, .18)), ((.5, .38), (.36, .30), (.28, .18)))
    s.shade()


@outfit
def raincoat(s):
    """short raincoat: hood on the shoulders, toggles on loops, two big pockets, drops of rain"""
    c, t = s.c, s.c2
    s.band(-.86, -.235, sh(c, .84), .009)
    if s.front:
        hood = [(-1.0, 1.02), (-.62, .80), (0, .69), (.62, .80), (1.0, 1.02)]                 # the hood lies round the neck
        s.L(hood, .170, INK, .170)
        s.L(hood, .138, sh(c, .74), .138)
        s.L([(a, b + .018) for a, b in hood], .100, sh(c, 1.18), .100)
        s.L([(-.60, .93), (-.30, .82), (0, .785), (.30, .82), (.60, .93)], .012, INK, .004)
        s.L([(.10, .56), (.10, -.86)], .013)
        s.L([(.035, .56), (.035, -.86)], .007, sh(c, .66))
        for v in (.47, .27, .07):                                 # toggles
            s.L([(-.20, v + .012), (.02, v), (.24, v + .010)], .024)
            s.L([(-.20, v + .012), (.02, v), (.24, v + .010)], .009, CREAM)
            s.box([(-.05, v - .032), (.15, v - .032), (.15, v + .032), (-.05, v + .032)], t, .009)
        for sd in (-1, 1):
            q = [(sd * .30, .13), (sd * .84, .13), (sd * .82, -.13), (sd * .34, -.13)]
            s.box(q, sh(c, .95), .011)
            s.box([(sd * .27, .15), (sd * .87, .15), (sd * .86, .065), (sd * .28, .065)], sh(c, 1.14), .010)
            s.dot(sd * .57, .085, t, .011)
        s.folds(((-.84, .54), (-.70, .46), (-.64, .34)), ((.86, .52), (.74, .44), (.70, .32)))
    else:
        s.box([(-.70, 1.16), (-.62, .84), (-.34, .60), (0, .50), (.34, .60), (.62, .84), (.70, 1.16)], sh(c, 1.14), .014)      # the hood hangs down the back
        s.L([(-.34, 1.10), (0, .74), (.34, 1.10)], .015, INK, .015)
        s.L([(0, .40), (0, -.86)], .012)
        s.folds(((-.52, .34), (-.46, .14), (-.52, -.04)), ((.52, .34), (.46, .14), (.52, -.04)))
    s.shade()
    for u, v in ((-.62, .70), (.52, .62), (-.44, .26), (.70, .28), (-.70, -.17), (.20, -.18)):                       # rain on it
        x, y = s.M([(u, v)])[0]
        s.P.fill(np.vstack([[(x, y + .020)], spl([(x + .009, y + .002), (x, y - .009), (x - .009, y + .002)], 10)]), "#ffffff", a=.85, k=s.b)


def clothes(P, d, b, view, phi, fig=None):
    f = OUTFIT.get(d.get("outfit"))
    if not f:
        return _clothes(P, d, b, view, phi, fig)
    d = {**DEFAULT, **d}
    s = Cloth(P, d, b, view, phi)
    f(s)
    if d.get("wear"):
        L = lambda q, w=.011, col=INK, w1=None, **o: s.L(q, w, col, w1, **o)
        WR._wear_body(P, d, b, s.M, s.F, L, lambda q, c, w=.011: s.box(q, c, w), lambda a, e, c, ink=True, **o: s.band(a, e, c), lambda u, v, c=MUSTARD, r=.016: s.dot(u, v, c, r), s.front)


PU.grow, PU.draw, PU._hair, WR.hat, WR.clothes, PU.Pen.inked = grow, draw, hair, hat, clothes, inked

import boldcast  # noqa: E402  the hair and clothes of the other twenty, only after everything above is in place
import antique  # noqa: E402,F401  clothes of an old sea war

WR.HATS += ("fedora",)
WR.OUTFITS += tuple(OUTFIT)
PU.HATS, PU.OUTFITS = WR.HATS, WR.OUTFITS
