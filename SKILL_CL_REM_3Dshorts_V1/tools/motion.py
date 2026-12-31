"""Checks every movement of a Short frame by frame, with numbers, before anything is drawn (one to three minutes; nothing is drawn).

  python motion.py SHORT              all shots
  python motion.py SHORT s04 s07      only these
  python motion.py SHORT --all        also the small faults (from 3 cm; without it only what a viewer sees)

What it finds, with the shot, the person and the second:
  slide      a foot that stands on the ground moves over it           -> key the foot on the stage ("rf", "lf"), or use a ready movement ("walk")
  sunk       a foot is under the ground                               -> give the person no height of their own ("at": [x, z]) or key the height of the root
  short leg  a leg does not reach the place it is told to stand on    -> shorter steps, lower the hips ("hip": [0, -.05])
  floats     both feet are off the ground without a jump
  hand       a hand stops short of the thing it is told to hold       -> stand nearer, or lean and bend towards it
  flip       an elbow or knee jumps to the other side in one frame    -> key "bend" or "knee" at a moment when the limb is straight
  snap       a limb or the whole person leaps within one frame        -> more time between the two keys
  grip       the hand is not on the thing it carries
  face       arms or things cover the face for longer than half a second
  size       a person is far bigger or smaller than people are
  still      somebody does not move at all for more than two seconds
It cannot see whether a movement tells the story, or whether somebody stands inside a table: draw stills and look (review.py).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import acting as AC                                              # noqa: E402
import compile as C                                              # noqa: E402
import puppet as PU                                              # noqa: E402
from kit import trs                                              # noqa: E402

LOG = dict(j=[], prop=[])
_joint, _prop = PU.joint, PU._prop


def joint(a, b, l1, l2, bend):
    e, h = _joint(a, b, l1, l2, bend)
    LOG["j"].append((np.array(a, float), np.array(b, float), np.array(e, float), np.array(h, float)))
    return e, h


def held(P, kind, x, y, ang):
    n = len(P.o)
    _prop(P, kind, x, y, ang)
    LOG["prop"] += P.o[n:]


def limbs(d, st):
    """draws one state and listens: legs [2] and arms [2] as (start, place asked for, knee or elbow, real end), the shapes of the thing held"""
    LOG["j"], LOG["prop"] = [], []
    PU.draw(d, st)
    last = {}
    for q in LOG["j"]:                                            # the rig may try both elbows: its last try counts
        last[tuple(q[0].round(5))] = q
    L = list(last.values())
    return L[:2], L[2:4], list(LOG["prop"])


def gap(shapes, p):
    """metres from a hand to the thing it holds"""
    import cv2
    best = 9.0
    for s in shapes:
        q = (np.asarray(s["p"], float) * 1000).astype(np.float32).reshape(-1, 1, 2)
        best = min(best, max(0.0, -cv2.pointPolygonTest(q, (float(p[0] * 1000), float(p[1] * 1000)), True) / 1000))
    return best


def covered(st, arms):
    """True while an arm crosses the middle of the face"""
    if st.get("view") == "back" or st.get("past") or len(arms) < 2:
        return False
    mid, a = (arms[0][0] + arms[1][0]) / 2, st.get("lean", 0) + st.get("tilt", 0)
    head = mid + .36 * np.array([math.sin(a), math.cos(a)])
    return any(_dist(head, p, q) < .11 for s_, _, e, h in arms for p, q in ((s_, e), (e, h)))


def _dist(p, a, b):
    p, a, b = (np.asarray(q, float)[:2] for q in (p, a, b))
    u = float(np.clip((p - a) @ (b - a) / ((b - a) @ (b - a) + 1e-9), 0, 1))
    return float(np.linalg.norm(p - a - u * (b - a)))


def person(rows, act, land):
    """rows = one per frame: t, q (place), d, st, sc, M. Returns [(kind, second, centimetres, text)]"""
    out = []
    gy = lambda x, z: float(land(x, z)) if land else 0.0
    riding = "ride" in act.spec
    for r in rows:
        r["legs"], r["arms"], r["pr"] = limbs(r["d"], r["st"])
        fl = r["st"].get("flip", 1)
        r["w"] = lambda v, M=r["M"], fl=fl: (M @ [v[0] * fl, v[1], 0, 1])[:3]
    loop = act.spec.get("work") in ("run", "crouchwalk", "push", "lugwalk", "haulstep")       # these run on the spot, for a camera or a floor that goes along
    spin = lambda r: bool(r["st"].get("spin")) or len(r["legs"]) < 2
    # feet
    if not riding:
        for i, side in enumerate(("right foot", "left foot")):
            run, worst, sunk = [], (0, 0), (0, 0)

            def close():
                if len(run) > 2:
                    P = np.array([p for _, p in run])
                    far = np.linalg.norm(P - P[0], axis=1)
                    if far.max() > .025:
                        out.append(("slide", run[0][0], far.max() * 100, f"{side} slides {far.max() * 100:.0f} cm while it stands ({run[0][0]:.2f} to {run[-1][0]:.2f} s)"))
                run.clear()
            for r in rows:
                if spin(r):
                    close()
                    continue
                _, ask, _, got = r["legs"][i]
                foot = r["w"](got - [0, .016])
                h = foot[1] - gy(foot[0], foot[2])
                low = min(r["w"](L[3])[1] - .016 - gy(*r["w"](L[3])[[0, 2]]) for L in r["legs"])
                miss = float(np.hypot(*(ask - got))) * r["sc"]
                if miss > worst[0] and low < .03:
                    worst = (miss, r["t"])
                if -h > sunk[0]:
                    sunk = (-h, r["t"])
                if h < .012 and not loop:
                    run.append((r["t"], foot))
                else:
                    close()
            close()
            if worst[0] > .03:
                out.append(("short leg", worst[1], worst[0] * 100, f"{side} stops {worst[0] * 100:.0f} cm short of its place"))
            if sunk[0] > .05:
                out.append(("sunk", sunk[1], sunk[0] * 100, f"{side} is {sunk[0] * 100:.0f} cm under the ground"))
        air = [r["t"] for r in rows if not spin(r) and min(r["w"](L[3])[1] - .016 - gy(*r["w"](L[3])[[0, 2]]) for L in r["legs"]) > .05 and not r["st"].get("sit")]
        if len(air) > 24:                                         # a jump lasts less
            out.append(("floats", air[0], len(air), f"both feet are off the ground for {len(air) / C.FPS:.1f} s"))
    # joints
    for name in ("legs", "arms"):
        for i in (0, 1):
            nm, pv = ("right ", "left ")[i] + ("knee" if name == "legs" else "elbow"), None
            for r in rows:
                if len(r[name]) < 2:
                    pv = None
                    continue
                a, _, e, g = r[name][i]
                v = g - a
                off = float(v[0] * (e - a)[1] - v[1] * (e - a)[0]) / (float(np.hypot(*v)) + 1e-9)       # metres of the joint beside the line of the limb, with its side
                if pv is not None and r["t"] - pv[3] < .05:
                    jump, end = float(np.hypot(*((e - a) - pv[1]))), float(np.hypot(*((g - a) - pv[2])))
                    if off * pv[0] < 0 and min(abs(off), abs(pv[0])) > .035 and jump > .09 and jump > 2 * end:
                        out.append(("flip", r["t"], jump * 100, f"{nm} jumps to the other side ({jump * 100:.0f} cm in one frame)"))
                    elif jump > .16 and jump > 2.5 * end:
                        out.append(("snap", r["t"], jump * 100, f"{nm} leaps {jump * 100:.0f} cm in one frame while its end moves {end * 100:.0f}"))
                pv = (off, e - a, g - a, r["t"])
    for a, e in zip(rows, rows[1:]):
        dq = float(np.linalg.norm(e["q"] - a["q"]))
        if dq > .24 and not riding:
            out.append(("snap", e["t"], dq * 100, f"the whole person moves {dq * 100:.0f} cm in one frame"))
        if len(a["arms"]) == 2 == len(e["arms"]):
            dh = max(float(np.hypot(*(x[3] - y[3]))) for x, y in zip(a["arms"], e["arms"]))
            if dh > .45:
                out.append(("snap", e["t"], dh * 100, f"a hand moves {dh * 100:.0f} cm in one frame"))
    # hands on things
    TR = act.acting["tracks"] if "acting" in act.spec else {}
    for i, k in enumerate("rl"):
        w = (0, 0)
        for r in rows:
            gr = r["st"].get("grip")
            tied = (TR.get(k + "k") is not None and float(AC.val(TR[k + "k"], r["t"] - act.t0)) > .98) or (gr and gr[i] and r["st"].get("grip_k", 1) > .98)
            if tied and len(r["arms"]) == 2:
                m = float(np.hypot(*(r["arms"][i][1] - r["arms"][i][3]))) * r["sc"]
                w = max(w, (m, r["t"]))
        if w[0] > .03:
            out.append(("hand", w[1], w[0] * 100, f"{('right', 'left')[i]} hand stops {w[0] * 100:.0f} cm short of what it holds"))
    w, hid = (0, 0), []
    for n, r in enumerate(rows):
        if r["pr"] and len(r["arms"]) == 2 and n % 2 == 0:
            for h in ([a[3] for a in r["arms"]] if r["st"].get("prop") in PU.TOOLS else [r["arms"][r["st"].get("prop_hand", 0)][3]]):
                w = max(w, (gap(r["pr"], h), r["t"]))
        if covered(r["st"], r["arms"]):
            hid.append(r["t"])
    if w[0] > .035:
        out.append(("grip", w[1], w[0] * 100, f"a hand is {w[0] * 100:.0f} cm away from the thing it carries"))
    if len(hid) > .5 * C.FPS:
        out.append(("face", hid[0], len(hid), f"an arm lies across the face for {len(hid) / C.FPS:.1f} s"))
    # size, life
    k = rows[0]["sc"]
    if not .5 <= k <= 1.3 and rows[0]["d"].get("kind") in (None, "man", "person"):
        out.append(("size", rows[0]["t"], 99, f"scale {k:g}: people are 1; a child is about .7, somebody far away is set back, not made small"))
    if len(rows) > 2 * C.FPS:
        sig = lambda r: np.r_[r["q"], *[a[3] for a in r["arms"]], r["st"].get("lean", 0), r["st"].get("tilt", 0)]
        S_ = [sig(r) for r in rows]
        n = max((sum(1 for _ in g) for g in _still(S_)), default=0)
        if n > 2 * C.FPS:
            out.append(("still", rows[0]["t"], n, f"does not move for {n / C.FPS:.1f} s"))
    return out


def _still(S_):
    run = []
    for a, b in zip(S_, S_[1:]):
        if a.shape == b.shape and np.abs(a - b).max() < .0004:
            run.append(1)
        elif run:
            yield run
            run = []
    if run:
        yield run


SMALL = dict(slide=6, flip=14, grip=6, hand=5)                   # centimetres (short leg: 6) under which a viewer sees nothing
SMALL["short leg"] = 6


def check(S, only=(), every=False, log=print):
    PU.joint, PU._prop = joint, held
    os.environ.setdefault("KEEP_TEX", "1")
    _, shots, end = C.timeline(C.load_short(S))
    ids = [s["id"] for s in shots]
    bad = [q for q in only if q not in ids]
    if bad:
        raise SystemExit(f"no shot called {', '.join(bad)}; there are: {', '.join(ids)}")
    want = [f for f in range(int(math.ceil(end * C.FPS))) if not only or any(s["t0"] <= f / C.FPS < s["t1"] for s in shots if s["id"] in only)]
    frames, plates, shots, figs = C.compile_short(S, want, log=lambda *a, **k: None, watch=True)
    total = 0
    for s in shots:
        if only and s["id"] not in only:
            continue
        rows = [{} for _ in s["actors"]]
        for f, fr in zip(want, frames):
            t = f / C.FPS
            if not s["t0"] - 1e-6 <= t < s["t1"] - 1e-6:
                continue
            P = plates[max(fr["p"], key=lambda q: q[1])[0]]
            left = [(g, *figs[id(g)]) for g in P["figs"] if id(g) in figs]
            for i, a in enumerate(s["actors"]):                   # a figure belongs to the person of the same name; two of one name keep their order
                hit = next((q for q in left if q[0]["img"].rsplit("_", 2)[0] == a.spec["who"].replace("~", "_")), None)
                if hit:
                    left = [q for q in left if q[0] is not hit[0]]
                    g, d, st, sc = hit
                    q = np.array([g["x"], g["y"], g["z"]])
                    rows[i].setdefault("r", []).append(dict(t=t, q=q, d=d, st=st, sc=sc, M=trs(q, (g["tilt"], g["yaw"], 0), sc)))
        for a, r in zip(s["actors"], rows):
            if not r.get("r") or r["r"][0]["d"].get("kind") in ("sheep", "duck", "rooster", "dog", "horse"):
                continue
            seen = {}
            for q in sorted(person(r["r"], a, s["land_"]), key=lambda q: -q[2]):
                if every or q[2] >= SMALL.get(q[0], 0):
                    seen.setdefault(q[0], []).append(q)
            for k, v in seen.items():
                total += 1
                log(f"  LOOK {s['id']} {a.spec.get('id', a.spec['who']):12s} {k:9s} at {v[0][1]:.2f} s: {v[0][3]}" + (f" (and {len(v) - 1} more like it)" if len(v) > 1 else ""))
    log(f"{total} things to look at" if total else "every foot, hand and joint is where it should be")
    return total


if __name__ == "__main__":
    A = [q for q in sys.argv[1:] if not q.startswith("--")]
    if not A:
        raise SystemExit(__doc__)
    sys.exit(1 if check(os.path.abspath(A[0]).replace("\\", "/"), A[1:], "--all" in sys.argv) else 0)
