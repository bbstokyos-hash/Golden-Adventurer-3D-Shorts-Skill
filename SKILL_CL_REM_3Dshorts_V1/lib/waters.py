"""Painted moving water that faces the camera, a new drawing for every frame. Used through "flames" in a plan.

pour    water falling through a hole: {"kind": "pour", "on": [x, y of the foot, z], "w": 6, "h": 22, "half": 1.0, "at": cue, "fall": 0.6}
        the first water needs `fall` seconds to reach the foot, then it keeps running
geyser  a jet that shoots up from its foot, opens and rains back: "h" = height it reaches, "w" = width of the picture
splash  one crown of water, once: "wide" = half width of what hit the water
spray   the restless foam where falling water lands; "wide" = half width
splash and spray take "tint": "dirt" and become thrown earth.
All sizes in metres.
"""
import math
import numpy as np

TONES = ((.0, "#1d7f8e"), (.27, "#3fabb4"), (.50, "#86dbd8"), (.70, "#d3f7f0"), (.84, "#fbfffe"))      # from shade to foam
LINE = "#173541"
JET = ("#6fa9b2", "#a9d3d6", "#d3edec", "#effaf8", "#ffffff")         # water torn up by air is almost white
DIRT = ("#5b3a24", "#7d5433", "#a87443", "#c9975c", "#e6bf86")       # the same five steps for thrown earth ("tint": "dirt")


def _bgr(h):
    return np.array([int(h[i:i + 2], 16) for i in (5, 3, 1)], np.float32)


def _steps(v, soft=.018):
    """value -> flat paint with slightly soft borders"""
    out = np.broadcast_to(_bgr(TONES[0][1]), (*v.shape, 3)).copy()
    for at, c in TONES[1:]:
        out += (_bgr(c) - out) * np.clip((v - at) / soft + .5, 0, 1)[..., None]
    return out


def _finish(den, tone, px, line=.055, fade=None):
    """den: metres inside the edge (negative = outside). px: pixels per metre"""
    a = np.clip(den * px / 1.6 + .5, 0, 1)
    rim = np.clip((line * 1.0 - den) * px / 1.6 + .5, 0, 1)
    col = _steps(tone)
    col += (_bgr(LINE) - col) * (rim * .92)[..., None]
    if fade is not None:
        a = a * fade
    return col, a


def _drops(col, a, P, px, line=.03, paint=(LINE, "#f4fffd")):
    """round drops with a fine dark edge; P = list of x, y (pixels), radius (metres)"""
    import cv2
    for r0, c in ((line, paint[0]), (0, paint[1])):
        m = np.zeros(a.shape, np.uint8)
        for x, y, r in P:
            q = (r + r0) * px
            if q > .8:
                cv2.circle(m, (int(x * 16), int(y * 16)), int(q * 16), 255, -1, cv2.LINE_AA, 4)
        k = m.astype(np.float32) / 255
        col += (_bgr(c) - col) * k[..., None]
        a = np.maximum(a, k)
    return col, a


def _fingers(q):
    """every finger of thrown water alive now: x0, vx, vy, age of its head, age of its tail, radius, random number; and gravity"""
    K, W, H, t, seed = q["kind"], q["W"], q["H"], q["t"], q["seed"]
    wide = q.get("wide", .02 * W)
    rise = {"geyser": .95, "splash": .30, "spray": .25}[K]        # seconds from the foot to the top
    top = H * (.84 if K == "geyser" else .80)
    g, v0, life = 2 * top / rise ** 2, 2 * top / rise, rise * 2.0
    O = []
    if K == "splash":
        r = np.random.default_rng(seed)
        n = 34
        for j in range(n):
            x = (j + r.uniform(-.4, .4)) / (n - 1) * 2 - 1
            b = r.uniform(0, .04)
            O.append((x * wide * .9, (x * .95 + r.normal(0, .12)) * W * .30 / rise, v0 * r.uniform(.45, 1.0) * (1 - .30 * x * x), t - b, t - b - r.uniform(.10, .20), top * .050 * r.uniform(.7, 1.5), r.uniform()))
    else:
        step = .0065 if K == "geyser" else life / 90
        i0 = max(0, int((t - life) / step)) if K == "geyser" else int(math.floor((t - life) / step))
        for i in range(i0, int(t / step) + 1):
            r = np.random.default_rng((i + 99991) * 13 + seed * 2003)
            b, x = i * step, r.uniform(-1, 1)
            if K == "geyser":
                side = r.normal(0, 1)
                O.append((x * wide * .6, side * W * .088 / rise, v0 * (1.04 - .36 * r.uniform() ** 1.7 - .12 * min(1, abs(side) / 2)), t - b, t - b - r.uniform(.07, .20), W * .027 * r.uniform(.5, 1.6), r.uniform()))
            else:
                O.append((x * wide, (x * .35 + r.normal(0, .30)) * top * .60 / rise, v0 * r.uniform(.35, 1.0) * (1 - .25 * abs(x)), t - b, t - b - r.uniform(.07, .15), top * .060 * r.uniform(.7, 1.5), r.uniform()))
    return [o for o in O if o[3] > 0 and o[4] < life], g, v0, top, rise


def _thrown(q):
    """geyser, splash, spray: one body of water with tapering fingers; ink only round the outside"""
    import cv2
    w, h, W, H, t, seed, K = q["w"], q["h"], q["W"], q["H"], q["t"], q["seed"], q["kind"]
    px = w / W
    O, g, v0, top, rise = _fingers(q)
    col = np.broadcast_to(_bgr(TONES[2][1]), (h, w, 3)).astype(np.uint8).copy()
    mask = np.zeros((h, w), np.uint8)
    xy = lambda x, y: np.round(np.stack([(x + W / 2) * px, (H - y) * px], 1) * 16).astype(np.int32)
    pal = DIRT if q.get("tint") == "dirt" else JET if K == "geyser" else [c for _, c in TONES]
    edge_c = "#2c1a14" if q.get("tint") == "dirt" else LINE
    tone = lambda i: tuple(float(v) for v in _bgr(pal[i]))
    poly = lambda P, c: (cv2.fillPoly(col, [P], c, cv2.LINE_AA, 4), cv2.fillPoly(mask, [P], 255, cv2.LINE_AA, 4))
    if K == "geyser":                                             # the hard jet
        tip = top * (1 - (1 - min(1, t / rise)) ** 2)
        y = np.linspace(0, tip, 60)
        u = y / top
        half = (.034 + .072 * u ** .9) * W * np.clip((tip - y) / (.22 * top), 0, 1) ** .7
        wob = lambda k: 1 + .16 * np.sin(u * 23 - t * 31 + k) + .12 * np.sin(u * 51 - t * 57 + k * 2)
        mid = .010 * W * np.sin(u * 6 - t * 6) * u
        edge = lambda f: xy(np.r_[mid - half * f * wob(0), (mid + half * f * wob(2))[::-1]], np.r_[y, y[::-1]])
        jet = [(edge(1), tone(1))]
    else:
        jet, n = [], 40                                           # the low foam everything comes out of
        x = np.linspace(-1, 1, n)
        wide = q.get("wide", .02 * W)
        k = min(1, t / .10) * (max(0, 1 - t / .62) if K == "splash" else 1)
        y = top * .26 * k * np.sqrt(np.clip(1 - x * x, 0, 1)) * (1 + .30 * np.sin(x * 9 + t * 17) + .22 * np.sin(x * 21 - t * 23))
        jet = [(xy(np.r_[x * wide * 1.12, 1.12 * wide], np.r_[y, 0]), tone(3))]
    body, light, P = [], [], []
    earth = q.get("tint") == "dirt"
    for x0, vx, vy, a1, a0, rad, rnd in O:
        if earth:                                                 # clods, not splashes
            a0 = a1 - (a1 - a0) * .30
        late = K == "geyser" and a1 > rise * 1.02                 # falling water breaks up into drops
        if not earth and K != "geyser" and a1 > rise * 1.05:
            f_ = a1 / rise - 1.05
            rad, a0 = rad * max(.22, 1 - f_ * 1.25), a1 - (a1 - a0) * max(.28, 1 - f_ * 1.5)
        if late:
            rad = rad * max(.25, 1 - (a1 / rise - 1.02) * 1.7)
            a0 = a1 - (a1 - a0) * .7
        k = np.linspace(0, 1, 18)                                  # 0 tail .. 1 head
        if not earth:
            k = 1 - (1 - k) ** 1.6                                # more points at the round head
        age = max(0, a0) + (a1 - max(0, a0)) * k
        x, y = x0 + vx * age, vy * age - g / 2 * age ** 2
        if y.max() < 0:
            continue
        r = rad * ((k ** .75) * np.clip((1 - k) / .16, 0, 1) ** .5 if earth else k ** 1.25 * np.sqrt(np.clip(1 - ((k - .72) / .28) ** 2 * (k > .72), 0, 1)) * .92) * (.7 + .5 * min(1.5, a1 / rise))
        tx, ty = np.gradient(x), np.gradient(y)
        ln = np.hypot(tx, ty) + 1e-9
        nx, ny = ty / ln, -tx / ln
        if a0 <= 0:
            r = np.maximum(r, rad * .8 * (1 - k) ** .3)
        rib = lambda f0, f1: xy(np.r_[x + nx * r * f0, (x + nx * r * f1)[::-1]], np.r_[y + ny * r * f0, (y + ny * r * f1)[::-1]])
        s = 1 if ty[12] > 0 else -1
        if earth:
            body.append((y[-1], rnd, rib(-1, 1), rib(s * .25, s * 1), rib(-s * .75, -s * .20)))
        else:                                                     # wet: a thin lower edge and a sliver of light
            bow = np.sin(np.pi * k) ** .8
            body.append((y[-1], rnd, rib(-1, 1), rib(s * (1 - .38 * bow), s * 1), rib(s * (-.42 - .17 * bow), s * (-.42 + .17 * bow))))
        for m in range((4 if late else 1) if K == "geyser" else 5 if earth else 6 if a1 > rise * 1.15 else 3):                  # drops thrown ahead of the finger and beside it
            e = np.random.default_rng(int(rnd * 1e7) + m)
            ag = a1 + e.uniform(-.14 if late else -.06 if a1 > rise * 1.15 else 0, .05)
            yy = vy * e.uniform(.96, 1.14) * ag - g / 2 * ag ** 2
            if yy > 0:
                P.append(((x0 + vx * e.uniform(.9, 1.7) * ag + e.normal(0, rad * 1.5) + W / 2) * px, (H - yy) * px, rad * e.uniform(.12, .42) * (.8 if K == "geyser" else 1)))
    for d in jet:
        poly(*d)
    body.sort(key=lambda o: o[1])
    for yy, rnd, full, shade, shine in body:
        base = 3 if rnd > .55 else 2
        poly(full, tone(base))
        cv2.fillPoly(col, [shade], tone(1 if base == 2 else 2), cv2.LINE_AA, 4)
        cv2.fillPoly(col, [shine], tone(4), cv2.LINE_AA, 4)
    if K == "geyser":                                             # fast bright threads in front of the jet
        r = np.random.default_rng(seed + 1)
        for j in range(26):
            c, u0 = r.uniform(-.8, .8), (r.uniform() + t * r.uniform(1.5, 2.1)) % 1.15
            uu = np.linspace(max(0, u0 - r.uniform(.10, .26)), u0, 14) * .92
            if uu[-1] * top > tip:
                continue
            f = (.022 + .050 * uu ** .9) * W
            cx = c * f + .010 * W * np.sin(uu * 6 - t * 6) * uu
            z = W * r.uniform(.002, .0075) * np.sin(np.linspace(0, np.pi, 14))
            cv2.fillPoly(col, [xy(np.r_[cx - z, (cx + z)[::-1]], np.r_[uu * top, uu[::-1] * top])], tone(int(r.choice([0, 1, 4, 4, 4, 3]))), cv2.LINE_AA, 4)
    out = col.astype(np.float32)
    a = mask.astype(np.float32) / 255
    t_ = max(1, int(round(max(dict(geyser=.0024, splash=.0042, spray=.0024)[K] * W, .012) * px)))
    ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t_ + 1, 2 * t_ + 1))).astype(np.float32) / 255
    out = out * a[..., None] + _bgr(edge_c) * (1 - a[..., None])
    if K == "geyser":                                             # mist hangs round the jet
        m_ = cv2.resize(mask, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        m_ = cv2.resize(cv2.GaussianBlur(m_, (0, 0), W * .060 * px / 8) * 1.1 + cv2.GaussianBlur(m_, (0, 0), W * .022 * px / 8) * .5, (w, h), interpolation=cv2.INTER_LINEAR)
        m_ = np.clip(m_, 0, .62)
        out = out * ring[..., None] + _bgr("#eef8f7") * (1 - ring[..., None])
        ring = ring + (1 - ring) * m_
    out, a = _drops(out, ring, P, px, 0 if K == "geyser" else t_ / px * .8, (edge_c, pal[3] if edge_c != LINE else "#f4fffd"))
    Y = H - (np.arange(h, dtype=np.float32)[:, None] + .5) / px
    a = a * np.clip(Y / (.02 * H), 0, 1)
    x_ = np.arange(w)[None]
    a = a * np.clip(np.minimum(x_, w - 1 - x_) / 6, 0, 1)
    return np.dstack([np.clip(out, 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8)


def picture(q, field):
    """one drawing, BGRA. q: kind, t (seconds since it started), w, h (pixels), W, H (metres) and the sizes above"""
    import cv2
    w, h, W, H, t, seed = q["w"], q["h"], q["W"], q["H"], q["t"], q["seed"]
    px = w / W
    X, Y = np.meshgrid((np.arange(w, dtype=np.float32) + .5) / px - W / 2, H - (np.arange(h, dtype=np.float32) + .5) / px)
    roll = lambda F, metres: np.roll(F, int(round(metres * px)), 0)
    r = np.random.default_rng(seed)
    if q["kind"] == "pour":
        v, d = q.get("speed", 24.0), H - Y
        half = q["half"] * (1 + .95 * np.exp(-d / (q["half"] * .9)) - .10 * np.clip(d / H, 0, 1))
        e = roll(field(w, h, 2, 9, seed, 3), v * t)
        c = .10 * q["half"] * np.sin(d * .9 - t * 9)
        x = X - c
        half = half * (.86 + .34 * e) + .05 * np.sin(d * 5.1 - t * 40 + np.sign(x) * 1.3)
        den = half - np.abs(x)
        s = np.clip(x / half, -1, 1)                               # threads crowd together at the sides, so it looks round
        u = (np.arcsin(s) / math.pi + .5) * (w - 1)
        yy = (np.arange(h, dtype=np.float32)[:, None] - v * t * px) % h
        yy = np.broadcast_to(yy, (h, w)).astype(np.float32)
        S = lambda cx, cy, k, o=2: cv2.remap(field(w, h, cx, cy, seed + k, o), u.astype(np.float32), yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tone = .50 + (S(9, 4, 1) - .5) * 1.15 + (S(22, 7, 2) - .5) * .75 - .20 * s - .10 * s * s
        tone += .30 * np.clip(1 - den / (.16 * q["half"]), 0, 1) * (e > .45)
        fr = t / max(q["fall"], .05) * H + (field(w, h, 7, 2, seed + 5, 3)[h // 2] - .5) * 4.2 * q["half"]
        den = np.minimum(den, (fr[None, :] - d) * .55)
        tone += .55 * np.clip(1 - (fr[None, :] - d) / (2.0 * q["half"]), 0, 1)            # the front is white
        col, a = _finish(den, tone, px, .035 * q["half"] + .02)
        n = 46
        o, sd, j, R = r.uniform(0, 1, n), r.choice([-1, 1], n), r.uniform(.95, 1.45, n), r.uniform(.03, .10, n) * q["half"]
        k = (o * H + v * 1.05 * t) % H
        on = k < t / max(q["fall"], .05) * H + 1.0
        col, a = _drops(col, a, [((W / 2 + s_ * j_ * q["half"]) * px, k_ * px, R_) for s_, j_, k_, R_, g in zip(sd, j, k, R, on) if g and k_ > 1.6 * q["half"]], px)
        if q.get("cut"):
            a = a * np.clip((Y - q["cut"]) * 4, 0, 1)
        a = a * np.clip(d / q.get("melt", 1.0), 0, 1)              # grows out of the water above it
    else:
        return _thrown(q)
    x_, y_ = np.arange(w)[None], np.arange(h)[:, None]
    a = a * np.clip(np.minimum(x_, w - 1 - x_) / 6, 0, 1) * np.clip(y_ / 4, 0, 1)
    return np.dstack([np.clip(col, 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8)


ASPECT = dict(pour=.28, geyser=.55, splash=1.7, spray=2.6)        # width : height, when the plan gives only one of them
KINDS = tuple(ASPECT)


def put(q, t, cam):
    """what to paint and where it stands at time t"""
    k, on, u = q["kind"], q["on"], t - q["t0"]
    H = q.get("h", 4.0)
    W = q.get("w", H * ASPECT[k])
    life = {"splash": .72}.get(k, 1e9)
    if u < 0 or u > life:
        return []
    px = min(q.get("px", 1500 / max(W, H)), 1500 / max(W, H)) if k != "pour" else min(1900 / H, 110)
    u = round(u * 30) / 30
    if k == "spray":
        u = u % 1000
    pic = dict(kind=k, t=round(u, 4), w=int(W * px), h=int(H * px), W=W, H=H, seed=int(q.get("seed", 1)))
    up = 0.0
    if "rise" in q:                                               # the water it falls into comes up: [seconds after the cue, seconds it takes, metres]
        a_, d_, m_ = q["rise"]
        up = m_ * min(1, max(0, (t - q["t0"] - a_) / d_))
        if k == "pour":
            pic["cut"], up = round(up, 3), 0.0
    for key in ("half", "fall", "speed", "wide", "melt", "tint"):
        if key in q:
            pic[key] = q[key]
    if k == "pour":
        pic.setdefault("half", W * .17); pic.setdefault("fall", H / 30)
    yaw = math.degrees(math.atan2(cam[0] - on[0], cam[2] - on[2]))
    return [(pic, dict(x=float(on[0]), y=round(float(on[1]) + up, 4), z=float(on[2]), ox=round(-W / 2, 4), oy=0.0, w=round(W, 4), h=round(H, 4), yaw=round(yaw, 2), gain=q.get("gain", 1.0)))]
