"""Poured water that falls at real speed.

The stream is a set of ready-made pictures (one per video frame, a loop of LOOP frames). Bulges and bright strands ride down it with the fall, it
thins as it speeds up and breaks into blobs near the ground. A second set shows the front of the water dropping when he starts, a third its tail when
the jug runs dry. Loose drops and the splash are an effect of their own (`wsplash`). The body of who pours: "work": pour, lug, lugwalk, shakejug (puppet.py)."""
import math
import numpy as np

FPS, LOOP, FADE = 30, 12, 7
T = LOOP / FPS                                                   # seconds until the pattern repeats
VX, VY, GR = 1.15, .30, 9.81                                     # speed over the lip, gravity
ROUND = 18                                                       # points round the stream
BEAT = .95                                                       # seconds between two heaves of the boy

_q = np.random.default_rng(5)
_A = _q.uniform(.45, 1, (6, 5)) / np.array([1, 1.2, 1.4, 1.9, 2.6])
_P = _q.uniform(0, 2 * np.pi, (6, 5))


def wave(k, s):
    """smooth noise number k, repeats every T seconds, about -1 .. 1"""
    s = np.asarray(s, float)
    return sum(_A[k][j] * np.sin(2 * np.pi * (j + 1) * s / T + _P[k][j]) for j in range(5)) / 1.75


def fall_time(h):
    return (-VY + math.sqrt(VY * VY + 2 * GR * h)) / GR


def _tube(kit, P, ra, rb, U, turn, bump):
    """surface round the points P (in the x-y plane, bent in z). ra: half width across the fall (z), rb: half thickness"""
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    side = np.cross(d, [0, 0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    a = np.linspace(0, 2 * np.pi, ROUND + 1)
    V, UV = [], []
    for i in range(len(P)):
        k = 1 + bump[i] * np.sin(3 * a + 9 * U[i]) + bump[i] * .6 * np.sin(5 * a - 14 * U[i] + 1)
        an = a + turn[i]
        V.append(P[i] + np.outer(np.cos(an) * ra[i] * k, [0, 0, 1.0]) + np.outer(np.sin(an) * rb[i] * k, side[i]))
        UV.append(np.stack([np.full(ROUND + 1, U[i]), a / (2 * np.pi)], 1))
    m = kit.sheet(np.array(V))
    m.uv = np.array(UV).reshape(-1, 2)
    c = m.v.reshape(len(P), ROUND + 1, 3).mean(1) if hasattr(m, "v") else None
    return m, c


def strand(kit, mouth, h, ph, t0, t1, k, r0, vz=0.0, dv=0.0, off=0.0, wide=1.0, late=0.0, flat=1.0, vx=VX):
    """one strand of the stream between the fall times t0 and t1, seen ph seconds into the loop"""
    n = max(5, int(round((t1 - t0) / .0085)) + 1)
    s = np.linspace(t0, t1, n)
    w = s - ph                                                    # a bit of water keeps its shape while it falls
    e = np.clip(s / fall_time(h), 0, 1)
    P = np.stack([mouth[0] + (vx + dv) * s, mouth[1] - VY * s - GR / 2 * s * s, np.full(n, mouth[2] + off) + vz * s], 1)
    P[:, 2] += .030 * e ** 1.3 * wave(k, w)
    P[:, 0] += .022 * e ** 1.3 * wave((k + 1) % 6, w)
    slim = np.sqrt((VY + .9) / (VY + .9 + GR * s))                # it speeds up, so it gets thinner
    grow = (.10 + .52 * np.clip((e - late) / (1 - late), 0, 1) ** 1.5)
    r = r0 * (.52 + .48 * slim) * np.clip(1 + grow * 1.55 * wave((k + 2) % 6, w), .06, 2.1)
    lip = np.exp(-(s / .075) ** 2)
    ends = np.ones(n)
    m_ = max(2, int(.026 / .0085))
    cap = np.sqrt(np.clip(1 - (1 - np.arange(1, m_ + 1) / m_) ** 2, 0, 1))
    if t0 > .001:
        if abs(t0 - .07) < 1e-6:
            ends[:m_] = cap
        else:                                                     # the tail when the pouring stops: it thins out to a thread
            k_ = min(max(m_, n // 2), 15)
            ends[:k_] = (np.arange(1, k_ + 1) / k_) ** .85
    ends[-m_:] = np.minimum(ends[-m_:], cap[::-1])
    r = np.maximum(r * ends, .0015)
    return _tube(kit, P, r * (1 + .45 * lip * wide), r * (1 - .38 * lip) * (flat + (1 - flat) * .6 * e), w / T, .6 * wave((k + 3) % 6, w) * e, .05 + .11 * e)[0]


def stream(kit, mouth, h, ph, t0=0.0, t1=None):
    end = fall_time(h) + .012
    t1 = end if t1 is None else min(t1, end)
    out = [strand(kit, mouth, h, ph, t0, t1, 0, .054, late=.30)]
    if t1 - t0 > .10:
        a = max(t0, .07)
        if t1 - a > .06:
            out += [strand(kit, mouth, h, ph + .13, a, t1, 3, .017, vz=.085, dv=.055, off=.012, wide=0, late=0),
                    strand(kit, mouth, h, ph + .27, a, t1, 4, .014, vz=-.075, dv=-.050, off=-.014, wide=0, late=0)]
    return out


def pour(S, kit, parent, name, h, r0, flat=1.0, vx=VX, mouth=(0, 0), scale=1.0, yaw=0, thin=False, back=True, mat="wa_fall"):
    """a stream of any size on the part `parent`: its lip is h above the parent's ground at (mouth x, z). Nodes name_f.. (running), name_b.. (beginning), name_e.. (ending); stream_keys(name, h / scale, ...) times them"""
    H_ = h / scale
    m = (0, H_, 0)

    def pic(ph, t0=0.0, t1=None):
        end = fall_time(H_) + .012
        t1 = end if t1 is None else min(t1, end)
        out = [strand(kit, m, H_, ph, t0, t1, 0, r0, late=.30, flat=flat, vx=vx)]
        if not thin and t1 - max(t0, .07) > .06:
            a = max(t0, .07)
            out += [strand(kit, m, H_, ph + .13, a, t1, 3, r0 * .32, vz=1.5 * r0, dv=.055, off=r0 * .5, wide=0, vx=vx), strand(kit, m, H_, ph + .27, a, t1, 4, r0 * .26, vz=-1.4 * r0, dv=-.05, off=-r0 * .5, wide=0, vx=vx)]
        g = _sum(out)
        m_ = g.move((mouth[0], 0, mouth[1]), (0, yaw, 0), (scale, scale, scale))
        m_.uv = g.uv
        return m_
    OFF = (0, -900, 0)
    for q in range(LOOP):
        S.node(f"{name}_f{q}", OFF, parent=parent)
        S.add(pic(q / FPS), mat, node=f"{name}_f{q}", shadow=False)
    for q in range(steps(H_) if back else 0):
        S.node(f"{name}_b{q}", OFF, parent=parent)
        S.add(pic(q / FPS, 0, (q + 1) / FPS), mat, node=f"{name}_b{q}", shadow=False)
        S.node(f"{name}_e{q}", OFF, parent=parent)
        S.add(pic(q / FPS, (q + .4) / FPS), mat, node=f"{name}_e{q}", shadow=False)


def landing(S, kit, parent, name, x, z, k=1.0):
    """where a big stream lands: a crown, foam and rings k times the size of the jug's. Nodes name_g0.., and name_z0.. as it dies down"""
    for q in range(FADE):
        S.node(f"{name}_z{q}", (0, -900, 0), parent=parent)
        u = 1 - (q + 1) / (FADE + 1)
        S.add(_crown(kit, 0, 0, q / FPS).move((x, .012 * u, z), (0, 0, 0), (k * (.5 + .5 * u), k * .8 * u ** 1.3, k * (.5 + .5 * u))), "wa_foam", node=f"{name}_z{q}", shadow=False)
    for q in range(LOOP):
        S.node(f"{name}_g{q}", (0, -900, 0), parent=parent)
        c = _crown(kit, 0, 0, q / FPS).move((x, .012, z), (0, 0, 0), (k, k * .8, k))
        S.add(c, "wa_foam", node=f"{name}_g{q}", shadow=False)
        S.add(_crown(kit, 0, 0, q / FPS + .17).move((x, .012, z), (0, 77, 0), (k * .62, k * 1.15, k * .62)), "wa_foam", node=f"{name}_g{q}", shadow=False)
        for j in range(3):
            u = (q / LOOP + j / 3) % 1
            S.add(_ringflat(kit, x, z, k * (.12 + .22 * u), k * .03 * (1 - u) + .004, .036, j * 2.0), "wa_ring", node=f"{name}_g{q}", shadow=False)


def paint(n=512):
    """clear pale water with long bright strands and darker lanes; the alpha channel lets the sand show through between the strands. Repeats both ways."""
    import cv2
    q = np.random.default_rng(12)
    a = np.zeros((n, n), np.float32)
    for v0, cnt, hh in ((1.0, 34, (3, 9)), (-.8, 26, (6, 16)), (1.0, 40, (1, 4))):
        for _ in range(cnt):
            x, y, l, h, v = q.integers(0, n), q.integers(0, n), q.integers(60, 230), q.integers(*hh), v0 * q.uniform(.4, 1)
            for dx in (-n, 0, n):
                for dy in (-n, 0, n):
                    cv2.ellipse(a, (int(x + dx), int(y + dy)), (int(l // 2), int(h)), 0, 0, 360, float(v), -1, cv2.LINE_AA)
    a = cv2.GaussianBlur(np.tile(a, (3, 3)), (0, 0), 1.6)[n:2 * n, n:2 * n]
    lo, mid, hi = (np.array(c, np.float32) for c in ((58, 138, 178), (134, 200, 222), (255, 255, 255)))
    t = np.clip(a, -1, 1)[..., None]
    rgb = np.where(t < 0, mid + (lo - mid) * -t, mid + (hi - mid) * t)
    al = np.where(t < 0, .50 + .18 * -t, .50 + .50 * t) * 255
    return np.clip(np.concatenate([rgb, al], 2), 0, 255).astype(np.uint8)


def _crown(kit, x, z, ph):
    """the little crown of water thrown up where the stream lands"""
    a = np.linspace(0, 2 * np.pi, 61)
    V = []
    for s in np.linspace(0, 1, 6):
        w = np.array([wave(1, T * q / (2 * np.pi) + ph) * .72 + .28 * wave(4, 2 * T * q / (2 * np.pi) - ph) for q in a])
        hgt = (.036 + .062 * np.clip(w + .35, 0, 1.4)) * math.sin(math.pi * min(1, s * .62 + .02))
        r = .035 + .115 * s + .02 * w * s
        V.append(np.stack([x + np.cos(a) * r, .012 + hgt, z + np.sin(a) * r], 1))
    return kit.sheet(np.array(V), False)


def _soak(S, kit, x, ph, k, node, layers):
    """dark soaked sand under the falling water: thin see-through layers with uneven edges, so there is no hard rim"""
    a = np.linspace(0, 2 * np.pi, 49)
    for j, r0 in enumerate((.115, .175, .235)[:layers]):
        e = np.array([k * r0 * (1 + .16 * wave((2 + j) % 6, T * v / (2 * np.pi) + ph * .5) + .10 * math.sin(3 * v + 2 * j)) for v in a])
        S.add(kit.sheet(np.array([np.tile([x, .030 - .002 * j, 0], (49, 1)), np.stack([x + np.cos(a) * e * 1.15, a * 0 + .029 - .002 * j, np.sin(a) * e * .9], 1)]), False), "wa_pool", node=node, shadow=False)


def _ringflat(kit, x, z, r, w, y, seed=0.0):
    a = np.linspace(0, 2 * np.pi, 49)
    k = 1 + .05 * np.sin(3 * a + seed) + .03 * np.sin(7 * a + 2 * seed)
    return kit.sheet(np.array([np.stack([x + np.cos(a) * k * q, a * 0 + y, z + np.sin(a) * k * q * .9], 1) for q in (r, r + w)]), False)


def mats(S, tex):
    if "wa_fall" in S.mats:
        return
    S.mat("wa_fall", "#ffffff", tex.get(S.texdir, "wa_fall", paint), 1.0, .06, emit=.10, alpha=.97)
    S.mat("wa_cup", "#ffffff", tex.get(S.texdir, "wa_fall", paint), 1.0, .06, emit=.10)      # not see-through: the engine draws people over see-through water, also people who stand behind it
    S.mat("wa_pool", "#5e3a20", rough=.10, alpha=.24)              # soaked sand right under the water: three soft layers of it
    S.mat("wa_ring", "#f3e6d2", rough=.12, emit=.06, alpha=.20)
    S.mat("wa_drop", "#a6ddf4", rough=.06, emit=.20, alpha=.94)
    S.mat("wa_foam", "#bfe6f7", rough=.2, emit=.10, alpha=.52)


def build(S, kit, tex, node, mouth, foot):
    """adds the pictures of the stream (…_f0.. running, …_b0.. beginning, …_e0.. ending) and of the place where it lands (…_g0..)"""
    mats(S, tex)
    h = mouth[1] + .02
    OFF = (0, -60, 0)
    S.node(node + "_foot", OFF, parent=node)
    n_ = steps(h)
    for q in range(LOOP):
        S.node(f"{node}_f{q}", OFF, parent=node + "_pour")
        S.add(_sum(stream(kit, mouth, h, q / FPS)), "wa_fall", node=f"{node}_f{q}", shadow=False)
        S.node(f"{node}_g{q}", OFF, parent=node + "_foot")
        ph = q / FPS
        S.add(_crown(kit, foot[0], 0, ph), "wa_foam", node=f"{node}_g{q}", shadow=False)
        _soak(S, kit, foot[0], ph, 1.0, f"{node}_g{q}", 3)
        for j in range(2):
            u = (q / LOOP + j / 2) % 1
            S.add(_ringflat(kit, foot[0], 0, .10 + .15 * u, .013 * (1 - u) + .002, .036, j * 2.0), "wa_ring", node=f"{node}_g{q}", shadow=False)
        S.node(f"{node}_i{q}", OFF, parent=node + "_foot")        # where the thin trickle lands: half the size, no rings
        S.add(_crown(kit, 0, 0, ph).move((foot[0], .004, 0), (0, 0, 0), (.50, .55, .50)), "wa_foam", node=f"{node}_i{q}", shadow=False)
        _soak(S, kit, foot[0], ph, .55, f"{node}_i{q}", 2)
    for q in range(FADE):                                         # the water stops: the crown falls back into the ground and the shine soaks away
        S.node(f"{node}_z{q}", OFF, parent=node + "_foot")
        u = 1 - (q + 1) / (FADE + 1)
        S.add(_crown(kit, 0, 0, q / FPS).move((foot[0], .004 * u, 0), (0, 0, 0), (.12 + .88 * u, u ** 1.1, .12 + .88 * u)), "wa_foam", node=f"{node}_z{q}", shadow=False)
        _soak(S, kit, foot[0], q / FPS, .6 + .4 * u, f"{node}_z{q}", 3 if q < 2 else 2 if q < 5 else 1)
    for q in range(LOOP):                                         # a thin trickle: `node`_h0..
        S.node(f"{node}_h{q}", OFF, parent=node + "_pour")
        S.add(strand(kit, mouth, h, q / FPS, 0, fall_time(h) + .012, 0, .021, late=.15) + strand(kit, mouth, h, q / FPS + .2, .10, fall_time(h) + .012, 3, .009, vz=.10, dv=.07, off=.01, wide=0), "wa_fall", node=f"{node}_h{q}", shadow=False)
    S.node(node + "_drip", OFF, parent=node)                      # one last drop
    S.add(kit.lathe([(.0005, -.026), (.013, -.022), (.0205, -.010), (.0195, .003), (.013, .018), (.006, .034), (.0005, .050)], 14), "wa_drop", node=node + "_drip", shadow=False)
    for q in range(n_):
        S.node(f"{node}_b{q}", OFF, parent=node + "_pour")
        S.add(_sum(stream(kit, mouth, h, q / FPS, 0, (q + 1) / FPS)), "wa_fall", node=f"{node}_b{q}", shadow=False)
        S.node(f"{node}_e{q}", OFF, parent=node + "_pour")
        S.add(_sum(stream(kit, mouth, h, q / FPS, (q + .4) / FPS)), "wa_fall", node=f"{node}_e{q}", shadow=False)


def _sum(m):
    o = m[0]
    for q in m[1:]:
        o = o + q
    return o


def steps(h):
    """how many frames the front of the water needs to reach the ground"""
    return int(fall_time(h) * FPS)


# ---------------------------------------------------------------- for the script that writes plan.json
def stream_keys(node, h, t0, t1, on=None, off=None, pad=(1.2, 1.2), ground=True, fade=0):
    """fade: how many ending pictures (…_z0..) of the landing place there are. Which picture shows on which frame, for a shot from t0 to t1. on / off: seconds (whole video) when the water starts and stops, or None"""
    A, B = int(round((t0 - pad[0]) * FPS)), int(round((t1 + pad[1]) * FPS))
    n = steps(h)
    f_on = None if on is None else int(round(on * FPS))
    f_off = None if off is None else int(round(off * FPS))
    seq, gnd = [], []
    for f in range(A, B + 1):
        a = b = None
        if (f_on is None or f >= f_on) and (f_off is None or f < f_off + n):
            if f_on is not None and f < f_on + n:
                a = f"b{f - f_on}"
            elif f_off is not None and f >= f_off:
                a = f"e{f - f_off}"
            else:
                a = f"f{(f - (f_on or 0)) % LOOP if f_off is None else (f - f_off) % LOOP}"
        if (f_on is None or f >= f_on + n) and (f_off is None or f < f_off + n):
            b = f"g{f % LOOP}"
        elif fade and f_off is not None and f_off + n <= f < f_off + n + fade:
            b = f"z{f - f_off - n}"
        seq.append((f, a)), gnd.append((f, b))
    out = {}
    for L in (seq, gnd) if ground else (seq,):
        was = "first"
        for f, a in L:
            if a == was:
                continue
            at = round(f / FPS - t0 - .006, 3)
            if was not in ("first", None):
                out[f"{node}_{was}"].append(dict(at=at, pos=[0, -60, 0]))
            if a:
                out.setdefault(f"{node}_{a}", [dict(at=-5, pos=[0, -60, 0])]).append(dict(at=at, pos=[0, 0, 0]))
            was = a
    return out


def heave(t):
    """how the jug moves in his hands while he pours: (degrees more tilt, metres up)"""
    a = 2 * math.pi * t / BEAT
    return -5.5 * math.sin(a) - 1.8 * math.sin(2 * a + 1), .016 * math.sin(a + 2.2) + .005 * math.sin(3 * a)


# ---------------------------------------------------------------- the effect: loose drops and the splash
def wsplash(q, r):
    """drops beside the stream and round the place it lands. path: [[second in the shot, x, y, z], ...] of the landing place; lip: [dx, dy] from there to the jug's mouth"""
    K = np.array(q["path"], float)
    ts = q["shot_t0"] + K[:, 0]
    at = lambda t: np.stack([np.interp(t, ts, K[:, i]) for i in (1, 2, 3)], -1)
    n, m = q.get("n", 96), q.get("side", 9)
    life = r.uniform(.24, .50, n)
    off, C = r.uniform(0, 1, n), 48
    ang, sp, up, sz = r.uniform(0, 2 * np.pi, (C, n)), r.uniform(.25, 1.15, (C, n)), r.uniform(.9, 2.5, (C, n)), r.uniform(.0045, .0135, (C, n)) * q.get("size", 1)
    mud = np.arange(n) % 12 == 0
    lx, ly = q.get("lip", [-.6, 1.5])
    sprd, powr = q.get("spread", .05), q.get("power", 1.0)
    sp, up = sp * powr, up * powr
    lt = fall_time(ly)
    o2, vx, vz, s2 = r.uniform(0, 1, m), r.choice([-1, 1], (C, m)) * r.uniform(.14, .28, (C, m)), r.uniform(-.24, .24, (C, m)), r.uniform(.005, .011, (C, m)) * q.get("size", 1)
    ix, iy = np.arange(n), np.arange(m)

    def f(t):
        from fx import grp, _stack
        c = np.floor((t - q["shot_t0"]) / life + off)
        born = q["shot_t0"] + (c - off) * life
        u, j = t - born, (c.astype(int)) % C
        p = at(born)
        a, v = ang[j, ix], sp[j, ix]
        x, z = p[:, 0] + .82 * (at(t)[0] - p[:, 0]) + np.cos(a) * (sprd + v * u), p[:, 2] + np.sin(a) * (sprd + v * u)      # thrown water keeps most of the sledge's speed
        y = p[:, 1] + .03 + up[j, ix] * u - GR / 2 * u * u
        ok = (y > p[:, 1]) & (born >= q["t0"]) & (born < q["t1"])
        out = [grp(_stack(x[k], y[k], z[k], sz[j, ix][k], a[k]), "drop", col, True, em) for k, col, em in ((ok & ~mud, "#c4e9f7", .46), (ok & mud, "#9a683a", .05))]
        if m:
            c = np.floor((t - q["shot_t0"]) / lt + o2)
            born = q["shot_t0"] + (c - o2) * lt
            u, j = t - born, (c.astype(int)) % C
            p = at(born)
            ok = (born >= q["t0"] - lt) & (born < q["t1"] - lt) & (u > .05)
            out.append(grp(_stack((at(t)[0] + lx + (VX + vx[j, iy]) * u)[ok], (p[:, 1] + ly - VY * u - GR / 2 * u * u)[ok], (p[:, 2] + vz[j, iy] * u)[ok], s2[j, iy][ok], u[ok]), "drop", "#c4e9f7", True, .30))
        return [g for g in out if len(g["pts"])]
    return f
