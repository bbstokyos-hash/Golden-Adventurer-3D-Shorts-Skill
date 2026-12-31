"""Keyed whole-body movement, laid over the rig's own poses. This is what makes a movement accurate: feet that stay planted,
hands that lie on the thing they hold, a body that goes with the work.

A person in plan.json carries `"move": ...` (ready movements by name, see actions.py and `catalog.py moves`) or, written by hand,
    "acting": {"tracks": {channel: [[time, value, ease], ...]}}
time = seconds from the START OF THE SHOT, or a cue ("L3:4"). The stage is the line on the ground that the camera sees as "to the right"
(taken from the shot's `az`; `"stage": degrees` on the person sets another one). x = metres along it from the person's `at`.

Channels (r = the limb on OUR right, l = on our left, as in the poses):
  root   [x, y]   the standing point, moved along the stage and up
  hip    [x, y]   the hips against the root: sideways, and up (+) or down (-) from standing height
  lean arch stretch tilt crouch sit    body lean (radians, + to our right), bend, squash, head tilt, knees, seat
  rf lf  [x, y]   a foot ON THE STAGE: metres from `at`, height above the ground. A planted foot keeps its numbers while the root moves on.
  knee toe bend   [r, l]  which way each knee bends, each foot points, each elbow goes (steps, no easing)
  rh lh  [x, y]   hand targets in body units, as in the poses (the hand goes with the body)
  rw lw  [x, y]   hand targets on the stage: metres from `at`, height above the ground
  rt lt  [x, y, z] or ["node", x, y, z]     a point of the WORLD or of a moving part: the hand covers it in the picture, whatever the camera does ("" lets go)
  rk lk  0..1     0: the hand follows rh / lh, 1: it follows rw / lw or rt / lt
  ru lu  0/1      that hand reaches high: the arm goes up BEHIND the head and stretches (only with rk / lk)
  look   [turn, x, y]      away 0..1 (1 = back to us)      face  a name, or [name, {settings}]
  snowed 0..1     how much thrown snow sticks to hat, face and clothes
  prop   a name or "" (step)   prop_ang degrees   prop_hand, prop_top (steps)   finger, behind  lists (steps)
  prop_end  where the far end of a held rope or chain is: [x, y] on the stage, or a point of the world, or of a moving part, as in rt
  prop_slack 0..1 how deep it hangs        prop_run  metres that a chain has run through the hands
Eases: s (soft both ends), lin, in, out, in3, out3, back (overshoots a little), hold (jumps at its time).
"""
import math

import numpy as np

import puppet as PU

FPS = 30
EASE = {
    "s": lambda x: x * x * (3 - 2 * x),
    "lin": lambda x: x,
    "in": lambda x: x * x,
    "out": lambda x: 1 - (1 - x) ** 2,
    "in3": lambda x: x ** 3,
    "out3": lambda x: 1 - (1 - x) ** 3,
    "back": lambda x: 1 + 2.4 * (x - 1) ** 3 + 1.4 * (x - 1) ** 2,
    "hold": lambda x: 0.0,
}
STEP = ("knee", "toe", "bend", "face", "prop", "prop_hand", "prop_top", "finger", "behind", "snowed", "ru", "lu")
NUMBER = ("lean", "arch", "stretch", "tilt", "crouch", "sit", "rk", "lk", "away", "prop_ang", "prop_slack", "prop_run")
PAIR = ("root", "hip", "rf", "lf", "rh", "lh", "rw", "lw")
CHANNELS = STEP + NUMBER + PAIR + ("rt", "lt", "prop_end", "look")
ARM = .63                                                         # metres from shoulder to hand with the arm stretched


def val(K, t):
    """value of one track at time t"""
    if t <= K[0][0]:
        return K[0][1]
    for a, b in zip(K, K[1:]):
        if t < b[0]:
            if isinstance(b[1], str) or isinstance(a[1], str) or b[2] == "hold":
                return a[1]
            k = EASE[b[2]]((t - a[0]) / max(b[0] - a[0], 1e-6))
            return (np.asarray(a[1], float) + (np.asarray(b[1], float) - np.asarray(a[1], float)) * k).tolist()
    return K[-1][1]


def step(K, t):
    """last key at or before t: (value, its time, is it the first key)"""
    cur, at, first = K[0][1], K[0][0], True
    for q in K[1:]:
        if t >= q[0]:
            cur, at, first = q[1], q[0], False
    return cur, at, first


def target(K, t):
    """a world target at time t: (node or None, [x, y, z]), or None when the hand is free. Between two points of the same thing the hand slides."""
    def split(v):
        if not v:
            return None
        return (v[0], [float(q) for q in v[1:4]]) if isinstance(v[0], str) else (None, [float(q) for q in v[:3]])
    a = b = K[0]
    for q in K:
        if q[0] <= t:
            a = b = q
        else:
            b = q
            break
    va, vb = split(a[1]), split(b[1])
    if va is None or vb is None or b is a or va[0] != vb[0] or b[2] == "hold":
        return va
    k = EASE[b[2]]((t - a[0]) / max(b[0] - a[0], 1e-6))
    return va[0], [p + (q - p) * k for p, q in zip(va[1], vb[1])]


def frame(d, st):
    """where the body is in the drawing, the same sums as puppet.draw makes"""
    seed, t = d.get("seed", 1), st["t"]
    tall = d.get("tall", 1)
    bH, leg = PU.BODY_H * tall, PU.LEG * d.get("legs", 1)
    sit = st.get("sit", 0)
    lean = st.get("lean", 0) + .010 * PU._n(seed, t, 1.1)
    arch = st.get("arch", 0) + lean * .16 + .004 * PU._n(seed + 11, t, .8)
    sq = 1 + st.get("stretch", 0)
    hip = np.array([st.get("sway", 0) + .007 * PU._n(seed + 3, t, .9), leg * (1 - .80 * sit) - st.get("crouch", 0) * .26 + st.get("bob", 0)])
    hip = hip + [-.30 * math.sin(lean) * (1 - sit), -.10 * abs(math.sin(lean)) * (1 - sit)]
    br = (1 + .012 * math.sin(t * 2.1 + seed)) / math.sqrt(sq)
    return hip, math.sin(lean), math.cos(lean), arch, sq, br, bH, tall


def to_body(F, fr):
    """a point of the drawing (metres from the standing point) as a hand target in body units"""
    hip, ux, uy, arch, sq, br, bH, tall = fr
    dx, dy = F[0] - hip[0], F[1] - hip[1]
    X, Y = uy * dx - ux * dy, ux * dx + uy * dy
    return [(X - arch * min(max(Y / bH, 0), 1.2) ** 2) / br, Y / (sq * tall)]


def to_fig(b, fr):
    """the way back: a point in body units as a point of the drawing"""
    hip, ux, uy, arch, sq, br, bH, tall = fr
    y = b[1] * tall * sq
    x = b[0] * br + arch * min(max(y / bH, 0), 1.2) ** 2
    return [hip[0] + ux * y + uy * x, hip[1] + uy * y - ux * x]


def shoulder(d, st, i):
    """the shoulder of arm i in the drawing"""
    fr = frame(d, st)
    return to_fig([(1 if i == 0 else -1) * PU.BODY_W * d.get("wide", 1) * .74, .82 * PU.BODY_H], fr)


def surface(s, ax, sc):
    """the height of the ground along a person's stage line, measured from their `at` (a place with uneven ground gives S.surface(...))"""
    land = getattr(s, "land", None)
    if land is None or s.spec.get("ground") is False or s.spec.get("ride") or getattr(s, "raw_", False):
        return None
    x0, y0, z0 = (float(v) for v in s.p0)
    if abs(y0) > .02 and abs(y0 - land(x0, z0)) > .25:            # stands on a deck, a ladder or a roof
        return None
    return lambda x: (land(x0 + ax[0] * x * sc, z0 + ax[1] * x * sc) - y0) / sc


def apply(s, t, p, st):
    """s = the actor, t = film second, p and st = what the rig made; returns them with the keyed movement laid over"""
    A = s.acting
    T = A["tracks"]
    t = t - s.t0                                                  # keys count from the start of the shot
    ax, sc = A["axis"], s.spec.get("scale", 1.0)
    g = lambda k, d=None: val(T[k], t) if k in T else d
    root = g("root", [0, 0])
    up = surface(s, ax, sc)
    if up:
        root = [root[0], root[1] + .5 * (up(root[0] - .15) + up(root[0] + .15))]
    p = p + np.array([ax[0] * root[0], root[1], ax[1] * root[0]]) * sc
    hip = g("hip", [0, 0])
    st["sway"] = st.get("sway", 0) + hip[0]
    st["bob"] = st.get("bob", 0) + hip[1]
    for k in ("lean", "arch", "stretch", "tilt", "crouch", "sit"):
        if k in T:
            st[k] = st.get(k, 0) + float(val(T[k], t))
    if "rf" in T or "lf" in T or up:
        f = [g("rf", [root[0] + .105, 0]), g("lf", [root[0] - .105, 0])]
        if up:
            f = [[q[0], q[1] + up(q[0])] for q in f]
        st["feet"] = [(round(q[0] - root[0], 4), round(q[1] - root[1], 4)) for q in f]
    for k in ("knee", "toe", "bend"):
        if k in T:
            v, at, first = step([q for i, q in enumerate(T[k]) if i == 0 or list(q[1]) != list(T[k][i - 1][1])], t)     # only real changes count
            u = 1.0 if first or k == "bend" else min(1.0, (t - at) / .24)
            if u < 1:                                             # a knee or a foot swings over to the other side, it never snaps
                old = step([q for q in T[k] if q[0] < at], at)[0]
                v = [round(a + (b - a) * u * u * (3 - 2 * u), 3) for a, b in zip(old, v)]
            st[k] = list(v)
    if any(k in T for k in ("rh", "lh", "rw", "lw", "rt", "lt")):
        st.pop("elbow", None)                                     # keyed hands: the side of the elbow follows from the hand
    if "face" in T:                                               # face first: strong feelings move the whole body a little
        name, at, first = step(T["face"], t)
        st["face"] = PU.face(name) if isinstance(name, str) else PU.face(name[0], **name[1])
        nm = name if isinstance(name, str) else name[0]
        k = (t - at) * FPS
        if not first and 0 <= k < 7:                              # a quick blink and nod on every change of mood
            st["blink"] = max(st.get("blink", 0), (.6, 1, .5, 0, 0, 0, 0)[int(k)])
            st["tilt"] = st.get("tilt", 0) + .075 * math.sin(math.pi * (k + 1) / 8) * (1 if s.seed % 2 else -1)
        if nm in ("laugh", "strain", "shock"):
            f_, a_ = {"laugh": (13.0, .020), "strain": (31.0, .006), "shock": (36.0, .004)}[nm]
            st["stretch"] = st.get("stretch", 0) + a_ * math.sin(t * f_ + s.seed)
            st["tilt"] = st.get("tilt", 0) + a_ * 1.6 * math.sin(t * f_ * .5 + s.seed)
    if "look" in T or "away" in T:
        yaw, gx, gy = g("look", [st.get("yaw", 0), st.get("gx", 0), st.get("gy", 0)])
        away = float(g("away", 0))
        if away:
            yaw = (1 - away) * yaw + away * (4.5 - max(-1, min(1, yaw)))
        st.update(yaw=float(yaw), gx=float(gx), gy=float(gy), view="back" if away > .5 else "front")
    fr = frame(s.d, st)
    H = np.array(st["hands"], float)
    hang, reach = [None, None], [None, None]
    for i, side in enumerate("rl"):
        hb, hw, ht, hk, hu = side + "h", side + "w", side + "t", side + "k", side + "u"
        if hb in T:
            H[i] = np.array(val(T[hb], t), float) + .008 * np.array([PU._n(s.seed + 4 * i, t, 1.2), PU._n(s.seed + 5 + 4 * i, t, 1.0)])
        k = min(1.0, float(g(hk, 0)))
        if k <= 1e-3:
            continue
        high = hu in T and bool(step(T[hu], t)[0])
        world = target(T[ht], t) if ht in T else None
        if world:                                                 # worked out in the picture, where the camera is known (see aim below)
            reach[i] = [world[0], world[1], round(k, 3), high]
        elif hw in T:
            w = val(T[hw], t)
            if high:
                hang[i] = [round(w[0] - root[0], 4), round(w[1] - root[1], 4)]
                st["grip_k"] = round(k, 3)
                continue
            H[i] = H[i] + (np.array(to_body([w[0] - root[0], w[1] - root[1]], fr)) - H[i]) * k
    st["hands"] = H.round(4).tolist()
    if any(hang):
        st["grip"] = hang
    if any(reach):
        st["reach"] = reach
    if "prop" in T:
        name = step(T["prop"], t)[0]
        for k in ("prop", "prop_ang", "prop_hand", "prop_top"):
            st.pop(k, None)
        if name:
            st.update(prop=name, prop_ang=math.radians(float(g("prop_ang", 0))), prop_hand=int(step(T["prop_hand"], t)[0]) if "prop_hand" in T else 0,
                      prop_top=bool(step(T["prop_top"], t)[0]) if "prop_top" in T else False)
    if st.get("prop"):
        for k in ("prop_slack", "prop_run"):
            if k in T:
                st[k] = float(val(T[k], t))
        if "prop_end" in T:
            far_end(st, T["prop_end"], t, root)
    if "snowed" in T:                                             # 0..1: how much snow sticks to them (detail.py draws it)
        v = float(step(T["snowed"], t)[0])
        if v:
            st["snowed"] = v
    for k in ("finger", "behind"):
        if k in T:
            v = tuple(step(T[k], t)[0])
            st.pop(k, None)
            if v:
                st[k] = v
    for k, v in list(st.items()):
        if isinstance(v, (float, np.floating)):
            st[k] = round(float(v), 4)
    return p, st


def far_end(st, K, t, root=(0, 0)):
    """the far end of a held rope or chain: a stage point is ready at once, a point of the world waits for the camera (aim below)"""
    v = step(K, t)[0]
    if v and len(v) == 2 and not isinstance(v[0], str):
        w = val(K, t)
        st["prop_end"] = [round(w[0] - root[0], 4), round(w[1] - root[1], 4)]
    elif v:
        st["reach_end"] = target(K, t)


def aim(d, st, q, eye, R, sc, where):
    """hands that hold something of the world: the point is moved along the eye's line onto the plane the person is drawn on, so the hand covers it in the picture.
    q = the standing point, R = the 3 x 3 turn of the drawing, where(node, point) = a world point"""
    fr, n = frame(d, st), R[:, 2]

    def plane(node, point):
        w = np.asarray(where(node, point), float)
        v = w - eye
        w = eye + v * float((q - eye) @ n) / float(v @ n)
        return [float((w - q) @ R[:, 0]) / sc, float((w - q) @ R[:, 1]) / sc]
    end = st.pop("reach_end", None)
    if end:
        st["prop_end"] = [round(v, 4) for v in plane(*end)]
    H = np.array(st["hands"], float)
    hang = list(st.get("grip") or [None, None])
    for i, r in enumerate(st.pop("reach", ())):
        if not r:
            continue
        F = plane(r[0], r[1])
        if r[3]:
            hang[i] = [round(F[0], 4), round(F[1], 4)]
            st["grip_k"] = r[2]
        else:
            H[i] = H[i] + (np.array(to_body(F, fr)) - H[i]) * r[2]
    st["hands"] = H.round(4).tolist()
    if any(hang):
        st["grip"] = hang
    return st


def check(tracks, who=""):
    """stops early, with a clear message, when a track cannot work"""
    for k, K in tracks.items():
        if k not in CHANNELS:
            raise SystemExit(f"{who}: no movement channel called '{k}'; there are: {', '.join(CHANNELS)}")
        for a, b in zip(K, K[1:]):
            if b[0] < a[0] - 1e-6:
                raise SystemExit(f"{who}: channel '{k}' has a key at {b[0]:.2f} after one at {a[0]:.2f}; write each channel in order of time")
        for q in K:
            if len(q) > 2 and q[2] not in EASE:
                raise SystemExit(f"{who}: channel '{k}': no ease called '{q[2]}'; there are: {', '.join(EASE)}")
