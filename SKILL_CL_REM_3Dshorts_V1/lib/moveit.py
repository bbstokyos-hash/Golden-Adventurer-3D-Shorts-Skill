"""Helpers for plan scripts: ready movements baked at planning time, things that follow bodies, true throws, bounces and rolls. Import it in a script that writes a plan, with the skill's lib folder on sys.path."""
import json, math
import numpy as np
from scipy.spatial.transform import Rotation as RO
import puppet as PU, acting as AC, compile as C, takes as TK

FPS, G = 30, 9.81
K = lambda t, p=None, r=None, d=None, ease=None, **o: dict(at=round(t, 4), **({"pos": [round(float(v), 4) for v in p]} if p is not None else {}), **({"rot": [round(float(v), 2) for v in r]} if r is not None else {}),
                                                           **({"dur": round(d, 4)} if d else {}), **({"ease": ease} if ease else {}), **o)


def bake(plan, script, words, people, underfoot=None):
    """every "move" of the plan -> "acting" tracks + its dust and sounds, now, so that things can follow the bodies (and precheck.py sees them)"""
    clock, shots, _ = C.timeline(dict(script=script, words=words, plan=plan))
    plan["_cast"] = {c["who"]: C.design(c["who"], people) for s in plan["shots"] for c in s.get("cast", [])}
    TK.expand(plan, shots, clock, lambda s: underfoot)
    plan.pop("_cast")
    return [(s["t0"], s["t1"]) for s in shots]


def person(shot, who):
    return next(c for c in shot["cast"] if c.get("id", c["who"]) == who)


def val(p, ch, t, d=(0, 0)):
    T = p["acting"]["tracks"]
    return AC.val(T[ch], t) if ch in T else d


LAND = lambda x, z: 0.0                                           # set it to the place's own floor: moveit.LAND = places.deck_h


def place(p, t, dx=0.0, h=0.0, dz=0.0):
    """world point dx metres to our right of a moving person, h over their floor, dz towards the camera"""
    ax, at = p["acting"]["axis"], p["at"]
    at = at if len(at) == 3 else [at[0], LAND(at[0], at[1]), at[1]]
    x, y = val(p, "root", t)
    return np.array([at[0] + ax[0] * (x + dx) - ax[1] * dz, at[1] + y + h, at[2] + ax[1] * (x + dx) + ax[0] * dz])


def hold_h(d):
    """foot of a pot whose handles (.44 up) hang .30 m under the shoulders of this person: the arms stay open, the elbows stay calm"""
    return round(PU.LEG * d.get("legs", 1) + .82 * PU.BODY_H * d.get("tall", 1) - .30 - .44, 3)


def held(p, t0, t1, dx=0.0, h=.42, dz=.34, lag=.05, sway=1.0):
    """keys for a thing in both hands: goes with the root and hips, a breath behind them (follow-through)"""
    o = []
    n = int(math.ceil((t1 - t0) * FPS))
    for i in range(n + 1):
        t = t0 + i / FPS
        hip, lean = np.array(val(p, "hip", t - lag)), float(val(p, "lean", t - lag, 0.0))
        cr = float(val(p, "crouch", t - lag, 0.0))
        sit = float(val(p, "sit", t - lag, 0.0))
        q = place(p, t, dx + hip[0] * .8 + .55 * math.sin(lean) * sway, max(h + hip[1] * .9 - .26 * cr - .50 * sit, .02), dz)
        o.append(K(t, q, [0, 0, -math.degrees(lean) * .8 * sway], 1 / FPS if i else 0, "linear"))
    for k in o[1:]: k["at"] = round(k["at"] - 1 / FPS, 4)          # a key arrives at at + dur
    return o


def euler(R, prev=None):
    a = R.as_euler("YXZ", degrees=True)
    c = []
    for q in ((a[1], a[0], a[2]), (180 - a[1], a[0] + 180, a[2] + 180)):
        if prev is not None: q = tuple(v - 360 * round((v - w) / 360) for v, w in zip(q, prev))
        c.append(np.array(q))
    return c[0] if prev is None else min(c, key=lambda q: np.abs(q - prev).sum())


def frames(P, t0, prev=None):
    """[(place, Rotation), ...] one per frame -> keys"""
    o = []
    for i, (p, R) in enumerate(P):
        prev = euler(R, prev)
        o.append(K(t0 + (i - 1) / FPS if i else t0, p, prev, 1 / FPS if i else 0, "linear"))
    return o


def fly(a, b, T, spin=0.0, r0=0.0):
    """true throw from a to b in T seconds; it rises g T T / 8 over a level line (T .42 -> .22 m, .60 -> .44 m, .75 -> .69 m). spin = whole degrees about the view line"""
    a, b, n = np.array(a, float), np.array(b, float), max(2, int(round(T * FPS)))
    T = n / FPS
    v = (b - a) / T + np.array([0, G * T / 2, 0])
    return [(a + v * t - np.array([0, G / 2 * t * t, 0]), RO.from_euler("z", r0 + spin * t / T, degrees=True)) for t in np.arange(n + 1) / FPS]


R0, HR = .245, .300                                               # belly of the pot, reach of its handles
LIE = lambda th: RO.from_euler("YXZ", [90, th, 90], degrees=True)  # lying, lid towards the camera, turned th; + rolls to our right (+x)


def tumble(a, v, floor, turns=1.0, e=.34, rub=1.5, stop=.05, lie_at=None):
    """thrown pot: flies with speed v, turns over, lands on its side, two dying bounces, rolls and bumps over its handles, rocks still.
    Returns (frames, [(second, strength 0..1, place), ...] of the contacts). It must be made of clay that holds."""
    p, v, dt, P, hits, t = np.array(a, float), np.array(v, float), 1 / FPS / 8, [], [], 0.0
    yf = lambda th: floor + max(R0, HR * abs(math.cos(math.radians(th))))
    up, S0 = v[1], RO.identity()
    tl = (up + math.sqrt(max(up * up + 2 * G * (p[1] - floor - R0), 0))) / G      # first touch
    S1, th, om, n, down = LIE(0), 0.0, 0.0, 0, False
    rel = (S0.inv() * S1).as_rotvec()
    while t < 6:
        if not down:
            v[1] -= G * dt
            p = p + v * dt
            k = min(1, t / tl)
            if t >= tl: th += om * dt
            if p[1] <= yf(th) and v[1] < 0 and t >= tl * .98:
                hits.append((round(t, 3), min(1, abs(v[1]) / 4), p.copy()))
                p[1], v[1], v[0], v[2] = yf(th), -v[1] * e, v[0] * .82, v[2] * .6
                om = math.degrees(v[0] / R0)
                down = v[1] < .45
        else:
            s = abs(v[0])
            v[0] -= math.copysign(min(s, rub * dt), v[0])
            v[2] *= 1 - 3 * dt
            p = p + [v[0] * dt, 0, v[2] * dt]
            th += math.degrees(v[0] / R0) * dt
            p[1] = yf(th)
            if s < stop: break
        n += 1
        t += dt
        if n % 8 == 0:
            w = min(1, t / tl)
            P.append((p.copy(), LIE(th) if t >= tl else RO.from_euler("z", -360 * turns * w * np.sign(v[0] or 1), degrees=True) * S0 * RO.from_rotvec(rel * w)))
    q = P[-1][0]
    for i in range(30):                                            # rocks to rest
        u = i / FPS
        d = 9 * math.exp(-u * 5) * math.sin(u * 17)
        P.append((q + [math.radians(d) * R0, yf(th + d) - q[1], 0], LIE(th + d)))
    return [(np.array(a, float), S0)] + P, hits


def rattle(at, t0, dur=.9, amp=7.0, f0=5.0, f1=15.0):
    """a standing pot set down hard: rocks from edge to edge of its foot, faster and smaller (a spinning coin does the same)"""
    o = []
    for i in range(int(dur * FPS) + 1):
        u = i / FPS / dur
        ph = 2 * math.pi * dur * (f0 * u + (f1 - f0) * u * u / 2)
        z = amp * (1 - u) ** 1.6 * math.sin(ph) if i < int(dur * FPS) else 0
        o.append((np.array(at, float) + [0, .125 * math.sin(math.radians(abs(z))), 0], RO.from_euler("z", z, degrees=True)))
    return frames(o, t0)


def dust(t, on, k=1.0, wood=True, seed=3):
    """low landing dust: grains hop ankle high, two flat puffs hug the floor and are gone in .6 s"""
    c = dict(color="#c9a06a", grain="#e8d2a6") if wood else dict(color="#b08d63", grain="#d9bd92")
    return dict(kind="kick", at=round(max(0, t), 3), on=[round(float(v), 3) for v in on], n=int(6 + 8 * k), speed=round(.5 + .5 * k, 2), r=.018, puffs=2, pr=round(.07 + .06 * k, 3), seed=seed, **c)


def scene(shot, t0, cuts):
    """one action, several cameras. shot = a baked shot that starts at film second t0 (its times are plain numbers); cuts = [(second in the action, cam, join, {more keys}), ...], the first at 0.
    Every person, thing and effect runs through the cut in the middle of the step. Returns the plan's shots."""
    o = []
    for i, (c, cam, join, more) in enumerate(cuts):
        s = json.loads(json.dumps({k: v for k, v in shot.items() if k not in ("cast", "nodes", "fx", "sfx", "cam")}))
        sh = lambda v: round(v - c, 4)
        s.update(id=shot["id"] + "abcdefgh"[i], at=round(t0 + c, 4), cam=cam, nodes={n: [dict(k, at=sh(k["at"])) for k in q] for n, q in shot.get("nodes", {}).items()}, cast=[])
        for p in shot["cast"]:
            p = json.loads(json.dumps(p))
            if "acting" in p: p["acting"]["tracks"] = {n: [[sh(q[0]), *q[1:]] for q in K_] for n, K_ in p["acting"]["tracks"].items()}
            if "do" in p: p["do"] = [dict(e, at=sh(e["at"])) for e in p["do"]]
            s["cast"].append(p)
        e = cuts[i + 1][0] if i + 1 < len(cuts) else 1e9
        s["fx"] = [dict(f, at=sh(f["at"]), **({"until": sh(f["until"])} if "until" in f else {})) for f in shot.get("fx", []) if f["at"] < e and f["at"] > c - 1.2]
        s["sfx"] = [dict(f, at=sh(f["at"])) for f in shot.get("sfx", []) if c <= f["at"] < e]
        if join != "cut": s["in"] = join
        s.update(more)
        o.append(s)
    return o


def flag(S, name, at, w=1.5, h=.8, n=9, mat="gl_main_red", taper=0.0, P=None):
    """places.py: a flag of n linked strips, tied at its left edge; fly() it with waves()"""
    from kit import sheet
    d = w / n
    for k in range(n):
        S.node(f"{name}{k}", (d, 0, 0) if k else at, parent=f"{name}{k - 1}" if k else None)
        a, b = h / 2 * (1 - taper * k / n), h / 2 * (1 - taper * (k + 1) / n)
        S.add(P.both(sheet(np.array([[(0, a, 0), (d, b, 0)], [(0, -a, 0), (d, -b, 0)]]))), mat, node=f"{name}{k}")


def waves(name, n=9, amp=13, per=1.1, droop=-5):
    """plan: a wave runs from the pole to the free end, for ever"""
    return {f"{name}{k}": [K(-5, r=[0, 0, 0 if k else droop], swing=[[0, (amp * (.5 + .5 * k / n)) * (1 if k else .6), 0], [0, round(-.16 * k, 3), 0], per])] for k in range(n)}
