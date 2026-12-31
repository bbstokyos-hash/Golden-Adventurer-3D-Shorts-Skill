"""Checks SHORT/plan.json against the measured ranges before anything is rendered.

  python check_plan.py SHORT           needs script.json, voice/words.json and plan.json
  python check_plan.py SHORT --guess   before the voice exists: spreads the words evenly at the measured pace

Looks at pace, joins, camera moves, shot sizes, timing on words, and whether faces and signs stay clear of captions and app buttons.
Exit code 0 = ready to draw, 1 = fix the lines marked FIX.
"""
import json
import math
import os
import re
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
import compile as C                                              # noqa: E402

TOP, BOTTOM, RIGHT = 8.0, 78.0, 90.0                               # % of the frame covered by the app's own buttons and titles
CAP = (67.5, 74.0)                                                 # % band used by captions


def guess(S):
    L = json.load(open(S + "/script.json", encoding="utf8"))["lines"]
    W, t = [], 0.0
    for q in L:
        for w in C.tokens(q["text"]):
            d = .10 + .032 * len(w)
            W.append(dict(w=w, s=round(t, 3), e=round(t + d, 3)))
            t += d + (.18 if re.search(r"[.?!]", w) else .07 if w.endswith(",") else 0)
    k = len(W) / 221.3 * 60 / t
    return [dict(w=w["w"], s=round(w["s"] * k, 3), e=round(w["e"] * k, 3)) for w in W]


def project(cam, p):
    """where a point lands, in % of the frame; None when behind the camera"""
    pos, tgt, fov = np.array(cam[:3]), np.array(cam[3:6]), cam[6]
    f = (tgt - pos) / np.linalg.norm(tgt - pos)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    v = np.array(p, float) - pos
    z = v @ f
    if z < .1:
        return None
    tf = math.tan(math.radians(fov) / 2)
    return 50 + 50 * (v @ r) / (z * tf * C.ASPECT), 50 - 50 * (v @ u) / (z * tf), z, 100 / (2 * z * tf)


def size_name(h):
    """head height as a share of the frame"""
    return "extreme_close" if h > .37 else "close" if h > .28 else "medium_close" if h > .20 else "medium_to_full" if h > .10 else "wide"


def _nodes(s, clock, node0):
    """t -> pos and turn of every moving part the shot moves (spin, swing and bob are left out: enough to judge framing)"""
    EASE = dict(linear=lambda x: x, out=lambda x: 1 - (1 - x) ** 2.2, **{"in": lambda x: x ** 2.2})

    def f(t):
        o = {}
        for k, keys in s.get("nodes", {}).items():
            if k not in node0:
                continue
            cur = np.r_[node0[k]["at"], node0[k]["rot"]].astype(float)
            for q in keys:
                ta, d = clock.at(q.get("at", 0), s["t0"]), q.get("dur", 0)
                if t >= ta:
                    nx = np.r_[q.get("pos", cur[:3]), q.get("rot", cur[3:])].astype(float)
                    cur = C.lerp(cur, nx, EASE.get(q.get("ease"), C.smooth)(1.0 if d <= 0 else min(1, (t - ta) / d)))
            o[k] = cur
        return o
    return f


def _carry(s, k, p0, clock, node0):
    """where a moving part has taken a rider at time t: every turn, roll and dive, parents included"""
    N_ = _nodes(s, clock, node0)

    def f(t):
        M, n, N = np.eye(4), k, N_(t)
        while n:
            q = N[n] if n in N else [*node0[n]["at"], *node0[n]["rot"]]
            M, n = C.trs(q[:3], q[3:6]) @ M, node0[n].get("parent")
        return (M @ np.r_[p0, 1.0])[:3] - p0
    return f


def acting(S, J, clock, shots, end, say, out):
    """a strong Short acts the story out: the hook moves at once, every line is shown by a body or a thing, and people fill the screen.
    See references/acting.md."""
    beats, people_t, idle, moved = [], 0.0, [], False
    for s in shots:
        at = lambda c: clock.at(c, s["t0"])
        mine = []
        for c in s.get("cast", []):
            for e in c.get("do", []):
                mine.append(at(e.get("at", 0)))
            T_ = (c.get("acting") or {}).get("tracks") or {}          # keyed movement: a new pose of the hands, the body or the face is one beat, at most two a second
            last_ = -9
            for u in sorted(at(k[0]) for ch in ("rw", "lw", "rh", "lh", "rt", "lt", "lean", "face") for a_, k in zip(T_.get(ch, []), T_.get(ch, [])[1:]) if k[1] != a_[1]):
                if u - last_ >= .5:
                    mine.append(u)
                    last_ = u
            if c.get("work"):                                         # a repeated whole-body action counts once a second
                mine += list(np.arange(s["t0"], s["t1"], 1.0))
        things, puffs = [], []                                        # a car with four wheels, or a trail of spray, is one thing going on: at most four a second
        for k, keys in s.get("nodes", {}).items():
            for q in keys:
                if q.get("dur") or q.get("spin") or q.get("bob") or q.get("swing"):
                    things.append(max(s["t0"], at(q.get("at", 0))))
                    moved = moved or bool(q.get("dur"))
        for q in s.get("fx", []) + s.get("shake", []):
            puffs.append(max(s["t0"], at(q.get("at", 0))))
        for T in (things, puffs):
            last_ = -9
            for u in sorted(T):
                if u - last_ >= .25:
                    mine.append(u)
                    last_ = u
        if s.get("cast"):
            people_t += s["t1"] - s["t0"]
            if not any(c.get("do") or c.get("work") or c.get("acting") for c in s["cast"]) and not s.get("nodes"):
                idle.append(s["id"])
        beats += [t for t in mine if s["t0"] - .05 <= t < s["t1"]]
    beats.sort()
    rate = len(beats) / end * 10
    line = f"acting beats in the plan every 10 s: {rate:.1f} (8 or more: gestures, faces, things moving, effects)"
    (out.append(("ok", line)) if rate >= 8 else say("FIX" if rate < 5 else "LOOK", line + "; give every line its gesture, face or moving thing on its word"))
    auto = sum(1 for s in shots for a in s.get("actors", []) for e in a.ev if e.get("auto"))
    tot = rate + auto / end * 10
    line = f"all movement every 10 s, with the rig's own small moves: {tot:.1f} (the measured Shorts change a pose or face every 0.3 to 0.6 s: 17 or more)"
    (out.append(("ok", line)) if tot >= 17 else say("FIX" if tot < 12 else "LOOK", line + "; more plan beats, or people in more shots"))
    s0 = shots[0]
    first = [t for t in beats if t < .6]
    if not s0.get("cast") or not first:
        say("FIX", "the hook: the first picture needs a person already doing the act, and something must move before 0.6 s (a `do`, an `act` or a moving part); see references/acting.md")
    dead = []
    for ln, (a, b, q) in clock.lines.items():
        t0, t1 = clock.words[a]["s"] - .1, clock.words[b - 1]["e"] + .1
        if not any(t0 <= t <= t1 for t in beats):
            dead.append(ln)
    if dead:
        say("FIX" if len(dead) > .2 * len(clock.lines) or "L1" in dead else "LOOK", "nothing acts while these lines are spoken: " + ", ".join(dead) + "; put the line's verb on its word (a gesture, a face, the thing moving)")
    if idle:
        say("FIX" if len(idle) > .25 * len(shots) else "LOOK", "people stand still for the whole shot: " + ", ".join(idle))
    share = 1 - people_t / end
    if share > .2:
        say("FIX" if share > .3 else "LOOK", f"{share:.0%} of the time shows no people (strong Shorts: about 15 %); the story is acted by people")
    if not moved:
        say("FIX", "the story's key object never moves: build it as a moving part (`nodes`) and move it on its words")


def main(S, use_guess=False):
    T = json.load(open(ROOT + "/targets.json", encoding="utf8"))
    if use_guess or not os.path.exists(S + "/voice/words.json"):
        os.makedirs(S + "/voice", exist_ok=True)
        if not os.path.exists(S + "/voice/words.json"):
            json.dump(guess(S), open(S + "/voice/words.json", "w", encoding="utf8"), ensure_ascii=False)
            print("no voice yet: made-up word times written; the voice step replaces them")
    J = C.load_short(S)
    clock, shots, end = C.timeline(J)
    ok = J["plan"].get("accept", {})
    out = []

    def say(kind, msg, key=None):
        out.append(("note" if key in ok else kind, msg + (f"  [accepted: {ok[key]}]" if key in ok else "")))

    def rng(sec, key, v, label, kind="FIX"):
        t = T[sec][key]
        mark = "ok" if t["min"] - 1e-6 <= v <= t["max"] + 1e-6 else kind
        line = f"{label}: {v:.2f} (range {t['min']:g} to {t['max']:g}, typical {t['target']:g})"
        out.append((mark, line)) if mark == "ok" else say(mark, line, key)
    n = len(shots)
    L = [s["t1"] - s["t0"] for s in shots]
    J_ = [s["in"] for s in shots[1:]]
    rng("editing", "duration", end, "length in seconds")
    rng("editing", "changes_per_min", (n - 1) / end * 60, "picture changes a minute")
    rng("editing", "shot_len_median", float(np.median(L)), "typical shot in seconds", "LOOK")
    rng("editing", "shot_len_longest", max(L), "longest shot in seconds", "LOOK")
    rng("editing", "first_change", shots[1]["t0"], "first change at second")
    rng("editing", "changes_first_5s", sum(s["t0"] < 5 for s in shots[1:]), "changes in the first 5 s")
    rng("editing", "share_hard_cut", J_.count("cut") / len(J_), "share of cuts")
    rng("editing", "share_blend", J_.count("blend") / len(J_), "share of blends")
    rng("editing", "share_travel", J_.count("travel") / len(J_), "share of travels")
    ws = np.array([q["s"] for q in clock.words])
    off = [s["id"] for s in shots[1:] if np.abs(ws - s["t0"]).min() > .11]
    if len(off) > .4 * (n - 1):
        say("FIX", "joins not on a word: " + ", ".join(off))
    # sizes and safe zones
    import sets as ST
    tally, spots = {}, {}
    tmp = S + "/job_check"
    home = C.channel(S)
    for name in dict.fromkeys(s["set"] for s in shots):            # the same kept places as the render uses: a place is built once for both
        _, spots[name] = ST.kept(name, tmp + "/scene", S + "/job/tex" if os.path.exists(S + "/job/tex/made_by.txt") else tmp + "/tex", J["sets"], J["plan"].get("setup", {}).get(name), S + "/out/places", [f for f in (home, S) if f],
                                 want={s.get("look", "day") for s in shots if s["set"] == name})
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    last = None
    for i, s in enumerate(shots):
        sc = spots[s["set"]]
        s["room"], s["land_"], s["mats0"], s["node0"] = sc.room, C.landing(sc), sc.mats, sc.nodes
        for k in list(s.get("nodes", {})) + s.get("hide", []):
            if k not in sc.nodes:
                say("FIX", f"{s['id']}: the place has no moving part called {k}")
        A = [C.Actor(c, s, clock, sc.spots, J["cast"]) for c in s.get("cast", [])]
        if s.get("follow") and s["follow"] not in sc.nodes:
            say("FIX", f"{s['id']}: the camera follows '{s['follow']}', but the place has no moving part with that name")
        for a_ in A:                                               # a rider is judged where the moving part takes them, as in the render
            k_ = a_.spec.get("ride")
            if k_ and k_ in sc.nodes:
                a_.carry = _carry(s, k_, a_.p0.copy(), clock, sc.nodes)
            elif k_:
                say("FIX", f"{s['id']}: {a_.spec['who']} rides '{k_}', but the place has no moving part with that name")
        for f in s.get("fx", []):                                  # every effect is built once here, so a missing setting stops now and not in the render
            try:
                C.FX.make(f, s, clock)
            except (KeyError, TypeError, ValueError) as e:
                say("FIX", f"{s['id']}: effect '{f.get('kind')}' needs the setting {e}; see `catalog.py` for its settings")
            except SystemExit as e:
                say("FIX", str(e))
        for f in s.get("flames", []):
            if "on" not in f:
                say("FIX", f"{s['id']}: flames '{f.get('kind')}' need \"on\": [x, y, z]")
        cam = C.Cam(s.get("cam", {}), s, clock, A, sc.spots)
        s["cam_"], s["actors"] = cam, A
        if s.get("follow") in sc.nodes:
            cam.track = C.follower(s, _nodes(s, clock, sc.nodes))
        C.listen(s, clock)
        C.fidget(s, clock, J["plan"].get("setup", {}).get("fidget", True))
        t = s["t0"] + (s["t1"] - s["t0"]) * .55
        c = cam.at(t)
        heads = []
        for a in A:
            q, _ = a.state(t)
            k = a.spec.get("scale", 1.0)
            h = project(c, q + [0, dict(sheep=.75, duck=.45, rooster=.55).get(a.d.get("kind"), 1.5) * k, 0])
            if h and -5 < h[0] < 105 and -5 < h[1] < 105:
                heads.append((a, h[0], h[1], C.HEAD_M * k * h[3] / 100))
        if heads:
            big = max(heads, key=lambda q: q[3])
            kind = size_name(big[3])
            on = s.get("cam", {}).get("on")
            main_ = next((q for q in heads if q[0].spec["who"] == on), None)
            if main_:
                x, y, r = main_[1], main_[2], main_[3] * 50
                if y - r < 1:
                    say("LOOK", f"{s['id']}: the top of {on}'s head leaves the frame")
                if y + r * .7 > CAP[0]:
                    say("FIX", f"{s['id']}: captions would cover {on}'s face; raise the person (smaller y)")
                if not 12 < x < 88:
                    say("FIX", f"{s['id']}: {on} is at the edge of the frame ({x:.0f} %)")
            elif isinstance(on, str):
                say("FIX", f"{s['id']}: {on} is not in view")
        else:
            kind = "object_insert" if s.get("cam", {}).get("span", 9) < 6 else "wide_without_people"
        tally[kind] = tally.get(kind, 0) + (s["t1"] - s["t0"]) / end
        for q in s.get("cards", []):
            a = clock.at(q.get("at", 0), s["t0"])
            if not s["t0"] - .5 <= a < s["t1"]:
                say("FIX", f"{s['id']}: sign '{q['text']}' appears outside its shot")
                continue
            t = min(max(a, s["t0"]) + .5, s["t1"] - .05)
            e = project(cam.at(t), q["on"])
            if e is None:
                say("FIX", f"{s['id']}: sign '{q['text']}' is behind the camera")
                continue
            half = q.get("w", 2) * e[3] / C.ASPECT / 2
            hh = q.get("w", 2) * e[3] * .42
            if e[0] - half < 1 or e[0] + half > 99:
                say("FIX", f"{s['id']}: sign '{q['text']}' is cut off at the side ({e[0] - half:.0f} to {e[0] + half:.0f} %)")
            elif e[0] + half > RIGHT and e[1] > 45:
                say("LOOK", f"{s['id']}: sign '{q['text']}' reaches under the app buttons on the right")
            if e[1] - hh < TOP - 4:
                say("LOOK", f"{s['id']}: sign '{q['text']}' is very high ({e[1] - hh:.0f} %)")
            if e[1] > CAP[0] and e[1] - hh < CAP[1]:
                say("FIX", f"{s['id']}: sign '{q['text']}' collides with the captions")
        key = (s["set"], kind)
        if s["in"] == "cut" and last and last[0] == s["set"] and last[1] == kind and i:
            say("LOOK", f"{s['id']}: hard cut to the same place at the same size looks like a mistake; change the size or use a travel")
        last = key
    for s in shots:                                                # people who should speak are on screen
        for ln, (a, b, q) in clock.lines.items():
            if q.get("by") and s["t0"] <= clock.words[a]["s"] < s["t1"]:
                says = [c["who"] for c in s.get("cast", []) if ln in ([c["says"]] if isinstance(c.get("says"), str) else c.get("says", []))]
                if not says:
                    say("LOOK", f"{s['id']}: {ln} is spoken by {q['by']}, but nobody in the shot has \"says\": \"{ln}\"")
    acting(S, J, clock, shots, end, say, out)
    M = T["shot_size_mix"]
    mix = ", ".join(f"{k.replace('_', ' ')} {tally.get(k, 0):.0%} (ref {v['share']:.0%})" for k, v in M.items())
    out.append(("info", "time by shot size: " + mix))
    tight = sum(tally.get(k, 0) for k in ("extreme_close", "close", "medium_close"))
    if tight < .08:
        say("LOOK", f"only {tight:.0%} of the time is close on a face; the references spend about 19 %")
    for k, m in out:
        print(f"  {k:4s} {m}")
    bad = sum(k == "FIX" for k, _ in out)
    print("ready to draw" if not bad else f"{bad} to fix")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(main(os.path.abspath(sys.argv[1]), "--guess" in sys.argv))
