"""Helpers for a script that writes plan.json (a Short with many cameras, vehicles and keyed movements is easier to write as a small program).

    import sys; sys.path.insert(0, "<skill>/lib")
    import plans as P
    w = P.Words("shorts/x")                                          cues by word instead of by counting: w("L3", "tree") -> "L3:7", w("L3", "tree", -.1)
    S = P.Shots()
    S.add(0, "corner", "clearday", P.view((0, 1.7, 9), (0, 1.4, 0), 40, push=2), cast=[...])
    S.add(w("L2", "car"), "corner", "clearday", P.view(...), nodes=P.drive("car", [(0, -9), (0, 8)], 5.0, r=.345))
    P.save("shorts/x", S, setup={"corner": {}})                       then: python tools/check_plan.py shorts/x

CAMERA
  view(pos, target, fov=40, push=0, pan=0, **o)       a camera from where it stands and what it looks at, as the plan's "cam". Everything a plan camera
                                                      can do is an angle and a width round a point; people think in "from here, looking there"
  move(at, dur, pos, target, fov=40)                  one entry of a shot's "moves": the camera glides there (eased) from wherever it is
  follow(span, v, az=0)                               the "pan" that keeps up with something that moves along the picture at v metres a second (+ = to our right)
  riding(cam, node, x0, dur, dir=-1)                  a camera that looks INTO a rolling vehicle at a slant: a pan alone would carry it in through the glass. This sets the pan so
                                                      that the camera keeps its distance to the side, and returns the vehicle's own keys, so that the cabin stands still in the picture
  Rules that made cameras calm and clear: one move a shot, slow (push 1 to 4), no shake; fly on ("travel") only where nobody has to change place; keep posts and
  flags off the side the camera travels along; a tall thing (a lorry behind people) wants el 10 to 15; a slow pull-back tells "how big it is" better than a cut.

VEHICLES (nose = +x of the part; wheels and sizes: the vehicle's own module)
  drive(node, path, v, r=.36, at=0, wheels=..., land=None, back=False, turn=None)
                                                      along a path of points (x, z) at v metres a second from the cue `at`: place, turning, slope of the ground,
                                                      rolling wheels that match the speed, front wheels that steer into the bends. back=True drives tail first
  roll(x0, x1, ...)                                   short form of drive() along x
  steering(node, [(cue, degrees, seconds)], tilt=28)  the steering wheel; + = to the left. For hands on it use the movement "steer"
  spray(path, v, kind="snow", ...)                    snow, dust or water thrown up at the wheels all along the way (effects of the shot)

THINGS THAT PEOPLE MOVE
  towed(node, take, at, off, dur)                     a sledge or crate on a rope behind a walking Take: it follows the walker's body, not a clock
  parts(*dicts)                                       joins the keys of several helpers into one "nodes"
  key(at, pos, rot, dur, ease)                        one key

SIZES
  `python tools/check_plan.py` prints the share of wide and close pictures. Run it before drawing anything: a first draft usually has too many wide pictures
  (more than a third) and hardly any faces.
"""
import json
import math
import os
import re

import numpy as np

GONE = [0, -80, 0]                                                # where a part waits that is not in the picture yet


# ------------------------------------------------------------------ cues
class Words:
    """w = Words(SHORT); w("L3", "tree") is the cue of the word "tree" in line L3 of script.json; a number shifts it by seconds; nth=2 = its second time in that line"""

    def __init__(s, short):
        q = json.load(open(os.path.join(short, "script.json"), encoding="utf8"))["lines"]
        s.idx = {k["id"]: [re.sub(r"[\W_]", "", t.lower()) for t in k["text"].split()] for k in q}

    def __call__(s, line, word=None, off=0.0, nth=1):
        if line not in s.idx:
            raise SystemExit(f"script.json has no line {line}")
        if word is None:
            return line if not off else f"{line}{off:+.2f}"
        w = re.sub(r"[\W_]", "", word.lower())
        hit = [i for i, q in enumerate(s.idx[line]) if q == w]
        if len(hit) < nth:
            raise SystemExit(f"{line} has no word '{word}'" + (f" number {nth}" if nth > 1 else "") + ": " + " ".join(s.idx[line]))
        c = f"{line}:{hit[nth - 1] + 1}"
        return c if not off else f"{c}{off:+.2f}"


def after(cue, s):
    """a cue some seconds later: after("L3:4", .3) -> "L3:4+0.30"; numbers work too"""
    if isinstance(cue, (int, float)):
        return round(cue + s, 3)
    m = re.match(r"^(.*?)([+-]\d*\.?\d+)?$", cue)
    d = float(m.group(2) or 0) + s
    return m.group(1) if abs(d) < .005 else f"{m.group(1)}{d:+.2f}"


# ------------------------------------------------------------------ cameras
def view(pos, target, fov=40, push=0, pan=0, **o):
    d = [a - b for a, b in zip(pos, target)]
    L = math.sqrt(sum(q * q for q in d))
    if L < .05:
        raise SystemExit("view: the camera stands on the point it looks at")
    c = dict(on=[round(float(q), 3) for q in target], az=round(math.degrees(math.atan2(d[0], d[2])), 2), el=round(math.degrees(math.asin(d[1] / L)), 2), fov=fov,
             span=round(L * 2 * math.tan(math.radians(fov) / 2) * 9 / 16, 3), x=.5, y=.5, push=push, pan=pan, roll=0)
    c.update(o)
    return c


def move(at, dur, pos, target, fov=40, **o):
    c = {k: v for k, v in view(pos, target, fov).items() if k in ("on", "az", "el", "fov", "span")}
    c.update(o)
    return dict(at=at, dur=dur, to=c)


def follow(span, v, az=0):
    return round(100 * v * math.cos(math.radians(az)) / span, 2)


def riding(cam, node, x0, dur, dir=-1, y=0.0):
    az = math.radians(cam["az"])
    if abs(math.sin(az)) < .12:
        raise SystemExit("riding: this camera looks straight at the side; a plain follow() pan is right for it")
    d0 = cam["span"] * 16 / 9 / (2 * math.tan(math.radians(cam["fov"]) / 2))
    d = lambda u: d0 * math.exp(-cam["push"] / 100 * u)
    U = dur + .1
    pan = math.cos(az) * (d(U) - d0) / (math.sin(az) * cam["span"] * d(U) / d0 * U)
    cam["pan"] = round(100 * pan, 2)
    x = lambda u: math.cos(az) * cam["span"] * d(u) / d0 * pan * u + math.sin(az) * (d(u) - d0)
    t = [i / 10 for i in range(int(U * 10) + 2)]
    if x(t[-1]) * dir < 0:
        raise SystemExit("riding: with this push the camera drifts against the drive; turn the sign of push, or az")
    return {node: [key(-5, [x0, y, 0])] + [key(a, [x0 + x(b), y, 0], dur=round(b - a, 3), ease="linear") for a, b in zip(t, t[1:])]}


# ------------------------------------------------------------------ keys of moving parts
def key(at, pos=None, rot=None, dur=None, ease=None, **o):
    d = {"at": at}
    if pos is not None:
        d["pos"] = [round(float(v), 3) for v in pos]
    if rot is not None:
        d["rot"] = [round(float(v), 2) for v in rot]
    if dur is not None:
        d["dur"] = dur
    if ease:
        d["ease"] = ease
    d.update(o)
    return d


def parts(*ds):
    out = {}
    for d in ds:
        for n, v in d.items():
            out[n] = out.get(n, []) + list(v)
    return out


def _path(pts, step):
    """a smooth way through the points, cut into pieces of about `step` metres: places, direction, distance so far"""
    P = np.array(pts, float)
    if len(P) == 2:
        n = max(2, int(np.linalg.norm(P[1] - P[0]) / step) + 1)
        Q = P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]
    else:
        E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        Q = []
        for a, b, c, d in zip(E, E[1:], E[2:], E[3:]):
            n = max(2, int(np.linalg.norm(c - b) / step) + 1)
            u = np.linspace(0, 1, n, endpoint=False)[:, None]
            Q.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3))
        Q = np.vstack(Q + [P[-1:]])
    D = np.gradient(Q, axis=0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    return Q, D / np.linalg.norm(D, axis=1)[:, None], s


FRONT, WHEELS = ("fl", "fr"), ("w0", "w1", "w2", "w3")


def drive(node, path, v, r=.36, at=0, wheels=WHEELS, front=FRONT, land=None, y=.025, back=False, base=2.8, y0=0.0):
    """path = [(x, z), ...]; land = the ground's height function (x, z) -> y (S.land of the place, for example towncorner.H); base = metres between the axles;
    r = wheel radius; wheels, front = endings of the parts that roll and that steer (() for a thing without them)"""
    Q, D, s = _path(path, .9)
    h = land or (lambda x, z: y0)
    sg = -1 if back else 1
    yaw = np.degrees(np.unwrap(np.arctan2(-D[:, 1] * sg, D[:, 0] * sg)))
    N, st, prev = [], [], None
    for i, (q, t) in enumerate(zip(Q, s / v)):
        nose, tail = q + D[i] * base / 2 * sg, q - D[i] * base / 2 * sg
        a, b = float(h(*nose)), float(h(*tail))
        pos, rot = [q[0], (a + b) / 2 + y, q[1]], [0, yaw[i], math.degrees(math.atan2(a - b, base))]
        bend = (yaw[min(i + 1, len(Q) - 1)] - yaw[max(i - 1, 0)]) / max(1e-6, s[min(i + 1, len(Q) - 1)] - s[max(i - 1, 0)])       # degrees a metre
        steer = float(np.clip(math.degrees(math.atan(math.radians(bend) * base)) * sg, -32, 32))
        if prev is None:
            N.append(key(-5, pos, rot))
            st.append(key(-5, rot=[0, steer, 0]))
        else:
            d = round(float(t - prev), 3)
            N.append(key(after(at, float(prev)), pos, rot, d, "linear"))
            st.append(key(after(at, float(prev)), rot=[0, steer, 0], dur=d, ease="linear"))
        prev = t
    out = {node: N}
    T, turn = float(s[-1] / v), -math.degrees(s[-1] / r) * sg
    for i, w in enumerate(wheels):                                # the wheels turn exactly as far as the way is long, and stop with it
        out[f"{node}_{w}"] = [key(-5, rot=[0, 0, 40 * i]), key(at, rot=[0, 0, 40 * i + turn], dur=round(T, 3), ease="linear")]
    if len(path) > 2:
        for w in front:
            out[f"{node}_{w}"] = st
    return out


def roll(node, x0, x1, v, z=0.0, **o):
    """straight along x from x0 to x1"""
    return drive(node, [(x0, z), (x1, z)], v, **o)


def steering(node, seq, tilt=28):
    return {node + "_wheel": [key(c, rot=[-tilt, -90, a], dur=d) for c, a, d in seq]}


SPRAY = {"snow": dict(kind="kick", speed=.9, r=.034, puffs=2, pr=.20), "dust": dict(kind="puffs", n=2, r=.16, rise=.35, color="#cdb892", life=.8), "water": dict(kind="burst", speed=2.0, up=1.2, r=.03, life=.55, color="#cfeaf6")}


def spray(path, v, kind="snow", at=0, dur=None, wheels=(-1.4, 1.4), side=.9, every=.16, n=8, y=.05, **o):
    """wheels = where the axles are along the vehicle, side = how far beside its middle the near wheels run (towards the viewer)"""
    Q, D, s = _path(path, .4)
    out, t = [], 0.0
    while t < (dur or s[-1] / v):
        i = min(int(np.searchsorted(s, t * v)), len(Q) - 1)
        for j, w in enumerate(wheels):
            nz = np.array([-D[i][1], D[i][0]])
            nz = nz if nz[1] > 0 else -nz
            q = Q[i] + D[i] * w + nz * side
            e = dict(SPRAY[kind], at=after(at, round(t + .06 * j, 2)), on=[round(float(q[0]), 2), y, round(float(q[1]), 2)], seed=int(t * 100) + j)
            e.setdefault("n", n)
            if kind == "snow":
                e["side"] = [round(float(-D[i][0]) * .9, 2), .1, .5]
            e.update(o)
            out.append(e)
        t += every
    return out


def towed(node, take, at, off, y=0.0, dur=1.5, step=.08):
    """`take` = the walker's Take (takes.py) standing at `at`; off = where the thing's middle is on his stage, metres to our right of him"""
    import acting
    x = lambda t: acting.val(take.tr["root"], t)[0] + off
    w = lambda t: [at[0] + take.axis[0] * x(t), y, at[2] + take.axis[1] * x(t)]
    n = int(dur / step) + 2
    return {node: [key(-5, w(0))] + [key(round(i * step, 3), w((i + 1) * step), dur=step, ease="linear") for i in range(n)]}


# ------------------------------------------------------------------ the list of shots
class Shots(list):
    def add(s, at, place, look, cam, cast=(), join="cut", id=None, **o):
        q = dict(id=id or f"s{len(s) + 1:02d}", at=at, set=place, look=look, cam=cam, cast=list(cast))
        if join != "cut":
            q["in"] = join
        q.update(o)
        s.append(q)
        return q


def save(short, shots, **plan):
    """writes SHORT/plan.json; everything else of the plan (setup, music, accept ...) comes as keywords"""
    ids = [s["id"] for s in shots]
    if len(set(ids)) < len(ids):
        raise SystemExit("two shots have the same id: " + ", ".join(sorted({i for i in ids if ids.count(i) > 1})))
    clean = lambda q: q.item() if hasattr(q, "item") else q.tolist() if hasattr(q, "tolist") else str(q)
    f = os.path.join(short, "plan.json")
    json.dump(dict(plan, shots=list(shots)), open(f + ".new", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=clean)
    os.replace(f + ".new", f)                                     # a plan that failed half way never replaces the old one
    print(f"{f}: {len(shots)} shots")
