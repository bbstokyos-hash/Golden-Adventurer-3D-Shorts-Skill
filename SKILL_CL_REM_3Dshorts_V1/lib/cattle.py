"""What a cow and a calf do (cow3d.py draws them). They are solid: barrel, neck, skull, ears, horns, four jointed legs, real combed hair, lit by the sun of
the scene and drawn for the angle the camera really has, so one animal gives front, side, back and everything between.

    cast: {"who": "bess", "at": [2, 0, 1], "heading": "-x", "look": "camera", "do": [{"at": 1.0, "walk": [0, 1], "dur": 3}]}

PLAN KEYS of an animal (at the start and in any "do" event)
  at        [x, y, z] middle of the four feet
  heading   where the nose points on the ground: "+x" "-x" "+z" "-z" or degrees (0 = +x, 90 = +z). The view follows from the camera.
  view      picks the picture whatever the camera does: front left right back side front_left front_right back_left back_right, or "auto"
  look      ahead camera left right half_left half_right up down back, [turn, pitch] degrees against the body, or a point [x, y, z]
  face      calm deadpan bored shock happy sleep worry angry (other names fall back to the nearest)
  head      0 normal, 1 down in the hay, -1 held high          chew  0 or 1 (a calm cow chews by herself)
  tail      0 hanging .. 1 straight up (a calf's joy)          lean  screen lean in radians, + to our right    tilt  head tilt
  brace     on a leaning wagon: share of the lean her body takes back, feet stay on the floor (.35)
  walk      [x, z] or [x, y, z], "dur", "back": true walks backwards; feet stay planted; turning is stepped with the feet
  ramp      (at the start only) [[x, y, z], [x, y, z], ...] the line of the ground she walks on; every hoof then stands at its height, "at" and
            "walk" need no y. Level before the first and after the last point. Example, yard up to the near bay: [[0, 0, 4.6], [0, .5, 1.8], [0, .45, 1.6]]
  round     -1 on a half turn: hindquarters past the camera instead of the face
  act       moo startle flick swish nod stomp lick jump shake
  blink     false at the start: she never blinks in this shot (for a key picture or a thumbnail)
  says      a line whose words move the mouth
A cow on a wagon ("ride": "wg") leans with it.
"""
import hashlib
import math
import os

import numpy as np

import puppet as PU
import cow3d as C3

INK, OUT = PU.INK, PU.OUT
FPS = 30
VIEW = dict(front=0, left=-90, right=90, back=180, side=-90, front_left=-42, front_right=42, back_left=-138, back_right=138)
HEAD_TO = {"+x": 0, "-x": 180, "+z": 90, "-z": -90}
# upper lid open 0..1, inner end of the lid line down (+) , pupil size, white all round, mouth corners (+ up)
MOOD = dict(calm=(.60, .00, 1.0, 0, -.010), deadpan=(.46, .05, 1.0, 0, -.016), bored=(.36, .0, 1.0, 0, -.020), shock=(1.0, 0, .52, 1, -.004), happy=(.0, 0, 1, 2, .022),
            sleep=(.0, 0, 1, 0, .0), worry=(.95, -.22, .80, 0, -.018), angry=(.55, .24, .95, 0, -.020), curious=(1.0, 0, 1.12, 0, .026))
SAME = dict(smug="deadpan", proud="sleep", grin="happy", laugh="happy", shout="worry", sad="worry", think="bored", strain="angry", awe="curious", wink="calm", doubt="deadpan")
MARK = hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8] + C3.MARK

COW = dict(
    body=[(.40, .845, 0, .335, .345, .315), (.0, .825, 0, .50, .365, .345), (-.46, .875, 0, .325, .325, .305)], hip=(-.60, 1.105, .13, .12, .070, .085),
    neck=((.50, .945, 0, .235, .275, .235), (.17, .175, .165)), head=(.76, 1.145), low=(.98, .50), hs=1.0, legs=((.40, .175), (-.53, .175)), stag=(.035, -.055, .05, -.045), hipy=.66, l1=.305, l2=.265,
    thick=(.225, .112), hoof=.086, tail=(-.775, 1.07), tl=.66, eye=1.0, stride=.74, duty=.64, off=(0, .5, .75, .25), lift=.085, speed=1.0, belly=.655)
CALF = dict(
    body=[(.17, .535, 0, .185, .180, .158), (.0, .525, 0, .235, .172, .160), (-.20, .550, 0, .170, .172, .150)], hip=(-.27, .675, .06, .07, .045, .05),
    neck=((.225, .575, 0, .115, .135, .110), (.095, .10, .095)), head=(.375, .700), low=(.52, .30), hs=.70, legs=((.185, .095), (-.225, .095)), stag=(.02, -.03, .03, -.03), hipy=.43, l1=.200, l2=.178,
    thick=(.118, .066), hoof=.056, tail=(-.345, .625), tl=.32, eye=1.26, stride=.60, duty=.52, off=(0, .5, .5, 0), lift=.095, speed=1.35, belly=.43)


def _shut(x):
    return max(0.0, min(1.0, x))


def _s(x):
    x = _shut(x)
    return x * x * (3 - 2 * x)


def _near(a, b):
    """angle b moved by whole turns so that it lies next to a"""
    return a + (b - a + 180) % 360 - 180


def _trap(k, r):
    """0..1 at an even speed with a soft start and stop; r = share of the time for each"""
    k, r = _shut(k), min(.5, max(1e-3, r))
    v = 1 / (1 - r)
    if k < r:
        return v * k * k / (2 * r)
    if k > 1 - r:
        return 1 - v * (1 - k) ** 2 / (2 * r)
    return v * (k - r / 2)


def _foot(d, D, S, off, duty):
    """where a foot stands along a walk of length D when the body is at d: planted, then swung to its next hold. Returns (place, lift 0..1)"""
    if D <= 1e-6 or d <= 0:
        return 0.0, 0.0
    hold = lambda n: min(D, max(0.0, (n + off + duty / 2) * S))

    def H_(n):
        h = hold(n) if (n + off) * S > 1e-6 else 0.0               # a hold taken before the walk began is where she stood
        return D if (n + off + duty) * S >= D and h > 0 else h     # the last step lands where the leg can stand at rest
    n = math.floor(d / S - off)
    A, B = H_(n), H_(n + 1)
    a_, b_ = max(0.0, (n + off + duty) * S), min(D, (n + 1 + off) * S)
    if (n + off) * S <= 1e-6:                                     # the first step is not left hanging behind
        a_ = min(a_, .50 * S)
    if d <= a_ or B - A < 1e-6:
        return A, 0.0
    f = _shut((d - a_) / max(b_ - a_, 1e-6))
    return A + (B - A) * _s(f), math.sin(math.pi * f) * min(1, (B - A) / (S * .5))


def _cam_of(s):
    """(camera place, picture right, picture up) of the picture that is being drawn; compile.plate leaves it on the animal"""
    c = getattr(s, "cam_now", None)
    return tuple(np.array(q, float) for q in c) if c else (np.array(TEST_CAM, float), None, None)


TEST_CAM = (0.0, 1.0, 1e4)


def _roll(M, p, cam):
    """lean of the part's own "up" in the picture, + to our right"""
    pos, rt, up = cam
    if rt is None:
        v = pos - p
        v = v / np.linalg.norm(v)
        rt = np.array([v[2], 0, -v[0]]) / (math.hypot(v[0], v[2]) + 1e-9)
        up = np.cross(v, rt)
    u = M[:3, 1] / (np.linalg.norm(M[:3, 1]) + 1e-9)
    return math.atan2(float(u @ rt), float(u @ up))


def _num(s, key, default, t, dur, ease=_s):
    v = float(s.spec.get(key, default) or 0)
    for e in s.ev:
        if key in e and t >= e["t"]:
            v += (float(e[key] or 0) - v) * ease((t - e["t"]) / e.get("dur_" + key, dur))
    return v


def _deg(q):
    return float(HEAD_TO[q]) if isinstance(q, str) else float(q)


def _ground(pts, x, z):
    """height of a ramp line under a point; level before the first and after the last point"""
    P_ = np.asarray(pts, float)
    v = P_[-1][[0, 2]] - P_[0][[0, 2]]
    v = v / (np.hypot(*v) + 1e-9)
    return float(np.interp((x - P_[0][0]) * v[0] + (z - P_[0][2]) * v[1], (P_[:, [0, 2]] - P_[0][[0, 2]]) @ v, P_[:, 1]))


def _track(s, t):
    p, h, out = _track0(s, t)
    ramp = s.spec.get("ramp")
    if ramp:
        G = CALF if s.d["kind"] == "calf" else COW
        a = math.radians(h if h is not None else 180.0)
        c_, s_ = math.cos(a), math.sin(a)
        gr = []
        for i, (dx, dz, up) in enumerate(out["legs"]):
            X, Z = G["legs"][i // 2][0] + G["stag"][i] + dx, G["legs"][i // 2][1] * (1 if i % 2 == 0 else -1) + dz
            gr.append(_ground(ramp, p[0] + c_ * X + s_ * Z, p[2] + s_ * X - c_ * Z))
        L = .42 * G["hs"]
        y = (_ground(ramp, p[0] + c_ * L, p[2] + s_ * L) + _ground(ramp, p[0] - c_ * L, p[2] - s_ * L)) / 2      # the body goes evenly, not with single hooves
        p = np.array([p[0], y, p[2]])
        out = dict(out, legs=[(a_, b_, round(u_ + g_ - y, 4)) for (a_, b_, u_), g_ in zip(out["legs"], gr)])
    return p, h, out


def _track0(s, t):
    """position, heading, and the four feet (in the animal's own axes) at time t"""
    G = CALF if s.d["kind"] == "calf" else COW
    p = s.p0.copy()
    first = next((e for e in s.ev if "walk" in e or "heading" in e), None)
    h = s.spec.get("heading")
    if h is None:
        h = None if first is None else first.get("heading")
        if h is None and first is not None:
            q = first["walk"]
            v = np.array([q[0] - p[0], q[-1] - p[2]])
            h = math.degrees(math.atan2(v[1], v[0])) + (180 if first.get("back") else 0)
    known = h is not None
    h = _deg(h) if known else 180.0
    rest = [np.array([G["legs"][i // 2][0] + G["stag"][i], G["legs"][i // 2][1] * (1 if i % 2 == 0 else -1)]) for i in range(4)]
    R = lambda deg, v: np.array([math.cos(math.radians(deg)) * v[0] + math.sin(math.radians(deg)) * v[1], math.sin(math.radians(deg)) * v[0] - math.cos(math.radians(deg)) * v[1]])
    out = dict(moving=0.0, phase=0.0, legs=[(0, 0, 0)] * 4, turning=0.0)
    for e in s.ev:
        if t < e["t"] or not ("walk" in e or "heading" in e):
            continue
        u, back = t - e["t"], bool(e.get("back"))
        q = v = None
        if "walk" in e:
            q = e["walk"]
            q = np.array(q if len(q) == 3 else [q[0], p[1], q[1]], float)
            v = (q - p)[[0, 2]]
        D = float(np.hypot(*v)) if v is not None else 0.0
        h1 = _near(h, _deg(e["heading"])) if "heading" in e else _near(h, math.degrees(math.atan2(v[1], v[0])) + (180 if back else 0)) if D > .02 else h
        if abs(h1 - h) > 178:                                     # a half turn: nose past the default camera (+z); "round": -1 goes the other way
            sg = 1 if math.sin(math.radians(h + 90)) >= 0 else -1
            h1 = h + 180 * sg * (-1 if e.get("round") == -1 else 1)
        dh = h1 - h
        td = e.get("dur_turn", (.95 if s.d["kind"] == "calf" else 1.5) * max(.30, abs(dh) / 90)) if abs(dh) > 1 else 0.0
        if "walk" not in e and "dur" in e:
            td = e["dur"] if abs(dh) > 1 else 0.0
        t0 = td * .62 if abs(dh) > 45 else 0.0                    # turns round first, then goes
        dur = max(.3, e.get("dur", t0 + D / (e.get("speed", G["speed"])) + .3) - t0) if D else 1e-6
        ku = _shut(u / td) if td else 1.0
        hh = h + dh * _s(ku)
        kw = _trap((u - t0) / dur, .35 / dur) if D else 0.0
        d = D * kw
        dirn = v / D if D else np.zeros(2)
        moving = D > 0 and t0 < u < t0 + dur
        run = e.get("gait") == "run"
        S, duty, off = G["stride"] * (1.45 if run else 1), G["duty"] * (.80 if run else 1), G["off"]
        legs = []
        for i in range(4):
            f, up = _foot(d, D, S, off[i], duty)
            nst = max(1, math.ceil(abs(dh) / 38))                 # turning on the spot: each foot steps round in its turn
            x = ku * nst
            m = min(nst - 1, math.floor(x))
            w = _shut(((x - m) - (0, .46, .23, .69)[i]) / .31)
            fh = h + dh * (m + _s(w)) / nst if td else h1
            up2 = math.sin(math.pi * w) if td and abs(dh) > 8 else 0.0
            foot = dirn * (f - d) + R(fh, rest[i])
            c_, s_ = math.cos(math.radians(hh)), math.sin(math.radians(hh))
            loc = np.array([foot[0] * c_ + foot[1] * s_, foot[0] * s_ - foot[1] * c_])
            legs.append((round(float(loc[0] - rest[i][0]), 4), round(float(loc[1] - rest[i][1]), 4), round(float(max(up * G["lift"] * (1.5 if run else 1), up2 * G["lift"] * .7)), 4)))
        done = u >= max(td, t0 + dur if D else 0)
        if D:
            p = p + (q - p) * kw
        h = hh if not done else h1
        amp = min(1, (u - t0) / .3, (t0 + dur - u) / .3) if moving else 0.0
        out = dict(moving=max(0, amp), phase=d / S, legs=legs, turning=math.sin(math.pi * ku) if td else 0.0, run=run)
    return p, h if known else None, out


def _idle(seed, t, every, dur, salt):
    """a small thing done now and then by itself: 0..1 through it, or None"""
    n = math.floor(t / every)
    for m in (n, n - 1):
        r = math.sin((m + 1) * 12.9898 + seed * 78.233 + salt * 37.7) * 43758.5453
        t0 = (m + .15 + .6 * (r - math.floor(r))) * every
        if t0 <= t < t0 + dur:
            return (t - t0) / dur
    return None


def beast_state(s, t):
    d, calf = s.d, s.d["kind"] == "calf"
    hs = .70 if calf else 1.0
    g = lambda key, dv: next((e[key] for e in reversed(s.ev) if key in e and t >= e["t"]), s.spec.get(key, dv))
    p, h, mv = _track(s, t)
    fr = getattr(s, "frame", None)                                # stands on a moving part: goes with every turn of it
    M = np.asarray(fr(t), float) if fr else None
    w = (M @ np.r_[p, 1])[:3] if M is not None else p
    if s.carry and M is None:
        w = p + s.carry(t)
    cam = _cam_of(s)
    v = (cam[0] - w)[[0, 2]]
    v = v / (np.hypot(*v) + 1e-9)
    right = np.array([v[1], -v[0]])

    def to_cam(vec):                                              # a direction on the ground: 0 = at us, 90 = to our right
        return math.degrees(math.atan2(float(vec @ right), float(vec @ v)))

    def ground(deg):
        f = np.array([math.cos(math.radians(deg)), 0, math.sin(math.radians(deg))])
        if M is not None:
            f = M[:3, :3] @ f
        return f[[0, 2]] / (np.hypot(f[0], f[2]) + 1e-9)
    auto = to_cam(ground(h)) if h is not None else (90.0 if s.spec.get("flip", 1) < 0 else -90.0)
    conv = lambda q: auto if q in (None, "auto") else (float(VIEW[q]) if isinstance(q, str) else float(q))
    yb = conv(s.spec.get("view"))
    if s.spec.get("view") == "side" and s.spec.get("flip", 1) < 0:
        yb = 90.0
    for e in s.ev:
        if "view" in e and t >= e["t"]:
            yb += (_near(yb, conv(e["view"])) - yb) * _s((t - e["t"]) / e.get("dur_view", .9 if not calf else .5))
    # ---- where the head points
    lim = 112.0

    def aim(q):
        """(bearing against the camera, pitch)"""
        if isinstance(q, str):
            if q in ("ahead", "auto", None):
                return yb, 0.0
            if q == "back":
                return yb + (lim if s.seed % 2 else -lim), 0.0
            tb = dict(camera=(0, 0), left=(-58, 0), right=(58, 0), half_left=(-28, 0), half_right=(28, 0), up=(0, .30), down=(0, -.30))
            if q not in tb:
                raise SystemExit(f"{s.spec['who']}: unknown look '{q}'; use ahead back {' '.join(tb)}, [turn, pitch] or a point [x, y, z]")
            y, pi = tb[q]
            if q in ("up", "down"):
                y = yb
        elif len(q) == 2:
            y, pi = yb + float(q[0]), math.radians(float(q[1]))
        else:
            r = np.array(q, float) - w
            y = to_cam(r[[0, 2]] / (math.hypot(r[0], r[2]) + 1e-9))
            G = CALF if calf else COW
            pi = max(-.5, min(.45, .7 * math.atan2(r[1] - G["head"][1], math.hypot(r[0], r[2]))))
        y = yb + max(-lim, min(lim, _near(yb, y) - yb))
        return y, pi
    yh, pi = aim(s.spec.get("look", "ahead"))
    for e in s.ev:
        if "look" in e and t >= e["t"]:
            y1, p1 = aim(e["look"])
            k = _s((t - e["t"]) / e.get("dur_look", .30 if calf else .75))
            yh, pi = yh + (_near(yh, y1) - yh) * k, pi + (p1 - pi) * k
    # ---- mood
    name = g("face", "curious" if calf else "calm")
    name = SAME.get(name, name)
    mood = list(MOOD.get(name, MOOD["calm"]))
    st = dict(t=round(t, 4), face=PU.face("calm"), hands=[[.25, 0], [-.25, 0]], view="front", yaw=0.0, legs=mv["legs"])
    amp, ph = mv["moving"], mv["phase"]
    if calf:
        st["bob"] = amp * (.040 * abs(math.sin(2 * math.pi * ph)) * (1.8 if mv.get("run") else 1) - .010)
        st["hy"] = amp * .020 * math.sin(4 * math.pi * ph + .8)
    else:
        st["bob"] = amp * (.012 * math.sin(4 * math.pi * ph) - .012)
        st["hy"] = amp * .030 * math.sin(4 * math.pi * ph + 1.2)
        st["hx"] = amp * .018 * math.cos(4 * math.pi * ph + 1.2)
    st["bob"] += -.012 * hs * mv["turning"]
    st["hy"] += .010 * hs * PU._n(s.seed + 2, t, .9)
    pi += amp * .05 * math.sin(4 * math.pi * ph + 2.0) + .020 * PU._n(s.seed + 5, t, .7)
    tilt = _num(s, "tilt", 0, t, .35) + .025 * PU._n(s.seed + 9, t, .6)
    tail = _num(s, "tail", 0, t, .35)
    if calf:
        tail = max(tail, .8 * amp)
    lean = _num(s, "lean", 0, t, .4)
    head = _num(s, "head", 0, t, .9 if not calf else .5)
    swish, ears, jaw, jz, flick = 0.0, 0.0, 0.0, 0.0, [0.0, 0.0]
    bell = .20 * amp * math.sin(4 * math.pi * ph + 2.2) + .03 * math.sin(t * 1.7)
    u = _idle(s.seed, t, 3.1, 1.25, 1)
    if u is not None:
        swish += math.sin(2 * math.pi * u) * math.sin(math.pi * u) * .9
    swish += .10 * math.sin(t * 1.6 + s.seed) + .22 * amp * math.sin(2 * math.pi * ph)
    u = _idle(s.seed, t, 2.3 if not calf else 1.7, .30, 2)
    if u is not None:
        flick[int(t / 2.3 * 7) % 2 if False else (math.floor(t / 2.3) % 2)] += math.sin(2 * math.pi * u * 1.5) * .9
    # ---- chewing: round and round, a short stop to think now and then
    chew = g("chew", 1 if not calf and name in ("calm", "deadpan", "bored", "happy") else 0)
    if chew:
        cy = t % 6.3
        k = float(chew) * _s(min(1, cy / .3, max(0, (5.55 - cy) / .25)) if cy < 5.55 else 0)
        c_ = 2 * math.pi * t / (.92 if not calf else .66)
        jz, jaw = .046 * k * math.sin(c_), k * (.12 + .20 * (.5 + .5 * math.cos(c_)))
        tilt += .018 * k * math.sin(c_ - .5)
        if not calf and g("straw", True):
            st["straw"] = 1
    blink = 0.0
    for q in s.blinks if s.spec.get("blink", True) else ():
        k = (t - q) * FPS
        n = 5 if calf else 9                                      # a cow takes her time
        if 0 <= k < n:
            blink = max(0.0, math.sin(math.pi * min(1, (k + .5) / n))) ** .6
    for e in s.ev:                                                # a change of mood: a blink first
        k = (t - e["t"]) * FPS
        if "face" in e and 0 <= k < 5 and e["face"] not in ("shock",):
            blink = max(blink, math.sin(math.pi * (k + .5) / 5))
    for wd in s.says:
        if wd["s"] <= t < wd["e"]:
            jaw, jz = .25 + .55 * abs(math.sin((t - wd["s"]) * 14)), 0.0
            st.pop("straw", None)
    for e in s.ev:
        if "act" not in e or t < e["t"]:
            continue
        u, k = t - e["t"], e["act"]
        if k == "moo":
            D = e.get("dur", 1.35)
            if u < D:
                q = _s(min(1, u / .28, (D - u) / .35))
                jaw, jz = max(jaw * (1 - q), q * (1.0 + .06 * math.sin(t * 31))), jz * (1 - q)
                pi += .34 * q
                head -= .55 * q
                lean += 0
                mood[0] = mood[0] * (1 - q) + .22 * q
                ears -= .35 * q
                st.pop("straw", None)
                st["flare"] = q
        elif k in ("startle", "startled"):
            D = e.get("dur", 1.5)
            if u < D:
                q = min(1, u / .10) * _s(min(1, (D - u) / .5))
                hop = math.sin(math.pi * min(1, u / .30)) if u < .30 else 0
                st["bob"] += .075 * hs * hop
                st["legs"] = [(x + (.05 if i < 2 else -.05) * hs * q, z + (.05 if i % 2 == 0 else -.05) * hs * q, y + (.055 * hs * hop)) for i, (x, z, y) in enumerate(st["legs"])]
                head -= .9 * q
                ears += 1.0 * q
                tail = max(tail, .55 * q)
                mood = list(MOOD["shock"])
                jaw, jz = jaw * (1 - q) + (.12 * q if u < .7 else 0), jz * (1 - q)
                blink = 0.0
                bell += .5 * math.exp(-u * 3) * math.sin(u * 17)
                st.pop("straw", None)
        elif k == "flick":
            if u < .55:
                x = math.sin(u / .55 * math.pi * 4) * math.sin(math.pi * u / .55)
                flick = [flick[0] + x, flick[1] - x * .8]
        elif k == "swish":
            if u < 1.3:
                swish += 1.35 * math.sin(2 * math.pi * u / 1.3 * 1.5) * math.sin(math.pi * u / 1.3)
        elif k == "nod":
            if u < .8:
                pi -= .24 * math.sin(math.pi * u / .8 * 2) * math.sin(math.pi * u / .8)
                bell += .2 * math.sin(u * 14) * math.sin(math.pi * u / .8)
        elif k == "shake":
            if u < .9:
                x = math.sin(math.pi * u / .9)
                yh += 16 * x * math.sin(u * 19)
                tilt += .10 * x * math.sin(u * 19 + 1)
                flick = [x * math.sin(u * 38), -x * math.sin(u * 38)]
                bell += .5 * x * math.sin(u * 19 + 2)
        elif k == "stomp":
            if u < .75:
                x = math.sin(math.pi * u / .5) if u < .5 else 0
                L_ = list(st["legs"])
                L_[e.get("leg", 0)] = (L_[0][0] + .05 * x, L_[0][1], L_[0][2] + .17 * hs * max(0, x))
                st["legs"] = L_
        elif k == "lick":
            if u < 1.0:
                st["lick"] = round(math.sin(math.pi * u), 3)
                st.pop("straw", None)
                pi += .10 * math.sin(math.pi * u)
        elif k == "jump":                                         # a glad little buck
            D = e.get("dur", .55)
            if u < D + .15:
                x = u / D
                y = max(0, math.sin(math.pi * min(1, x)))
                hi = e.get("high", .22 if calf else .10)
                st["bob"] += hi * y - .035 * hs * math.exp(-((u - D) / .05) ** 2)
                st["legs"] = [(xx + ((.03 if i < 2 else -.11) * hs * y), z, yy + hi * y * (1.45 if i < 2 else 1.10)) for i, (xx, z, yy) in enumerate(st["legs"])]
                tail, ears = max(tail, .9 * y), ears + .5 * y
    hop = _num(s, "hop", 0, t, .2)
    if hop:                                                       # keeps bouncing on the spot
        y = abs(math.sin(t * 5.6 + s.seed))
        st["bob"] += .10 * hs * hop * y
        st["legs"] = [(x, z, yy + .10 * hs * hop * y) for x, z, yy in st["legs"]]
        ears += .4 * y * hop
    # ---- a leaning floor
    roll = 0.0
    if M is not None:
        roll = _roll(M, w, cam)
        lean -= roll * float(g("brace", .35)) * 1.0
    gz = g("gaze", None)
    lead = max(-1, min(1, (yh - yb) / 90))
    gx, gy = (gz if gz else (.55 * math.sin(math.radians(yh)) if abs(yh) < 70 else 0.0, 0.0))
    look_on = next((e for e in reversed(s.ev) if "look" in e and t >= e["t"]), None)
    if look_on and not gz:                                        # the eyes go first, the head comes after
        k = t - look_on["t"]
        y1, _ = aim(look_on["look"])
        gx += max(-1, min(1, _near(yh, y1) - yh) / 25 if abs(_near(yh, y1) - yh) > 2 else 0) * 1.0 if k < 1.2 else 0
        gx = max(-1.1, min(1.1, gx))
    if calf:
        gx += .12 * PU._n(s.seed + 31, t, .8)
    st.update(yaw_b=round(yb, 1), yaw_h=round(yh, 1), pitch=pi, tilt=tilt, tail=tail, swish=swish, ears=ears, flick=[round(float(x), 3) for x in flick], jaw=jaw, jawz=jz, blink=blink,
              gx=gx, gy=gy, head=head, lean=lean, bell=bell, roll=-roll, mood=[round(float(x), 4) for x in mood])
    st["legs"] = [tuple(round(float(x), 4) for x in q) for q in st["legs"]]
    for k, v_ in list(st.items()):
        if isinstance(v_, (float, np.floating)):
            st[k] = round(float(v_), 4)
    if cam[1] is not None:                                        # the picture hangs at her nearest hoof and is drawn for the eye's real place
        ca, sa = math.cos(math.radians(yb)), math.sin(math.radians(yb))
        k = (.46, .56) if calf else (1.0, 1.0)
        st["fwd"] = round((.47 * ca if ca > 0 else -.60 * ca) * k[0] + .20 * abs(sa) * k[1] + (.25 if mv.get("run") else .17 if calf else .24) * abs(ca) * amp, 3)      # and room for a hoof set forwards
        s.spec["turn"] = 0
        if M is not None and h is not None and abs(sa) > .35:      # on a wagon, seen from beside: the picture stands along her body, between the rails
            hd = ground(h)
            nr = np.array([-hd[1], hd[0]])
            nr = nr if nr @ v > 0 else -nr
            st["fwd"] = round(.20 * k[1], 3)
            w = w + np.array([nr[0], 0, nr[1]]) * st["fwd"]
            v1 = (cam[0] - w)[[0, 2]]
            v1 = v1 / (np.hypot(*v1) + 1e-9)
            dl = math.degrees(math.atan2(float(v @ np.array([v1[1], -v1[0]])), float(v @ v1)))
            st["yaw_b"], st["yaw_h"] = round(st["yaw_b"] + dl, 1), round(st["yaw_h"] + dl, 1)
            pl_ = math.degrees(math.atan2(nr[0], nr[1]) - math.atan2(v1[0], v1[1]))
            s.spec["turn"] = st["plane"] = round((pl_ + 180) % 360 - 180, 2)
        else:
            w = w + np.array([v[0], 0, v[1]]) * st["fwd"]
        q = cam[0] - w
        st["eye"] = (round(float(q[1]), 2), round(float(math.hypot(q[0], q[2])), 2))
    return w, st
