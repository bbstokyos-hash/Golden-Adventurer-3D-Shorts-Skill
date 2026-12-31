"""Turns script + word timings + shot plan into a job folder that the renderer draws.

Every picture is a "plate": one camera view of one place at one moment. A video frame is one plate, or two during a blend.
"""
import json
import math
import os
import re
import shutil
import sys
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import puppet as PU                                              # noqa: E402
import looks as LK                                               # noqa: E402
import fx as FX                                                  # noqa: E402
from kit import trs                                              # noqa: E402
import flames as FL                                              # noqa: E402
import acting as ACT                                             # noqa: E402
import animals as AN_                                             # noqa: E402
import wardrobe as WR_                                            # noqa: E402
import holds as HOLD                                             # noqa: E402
import detail as DET                                             # noqa: E402
import greekdress                                                # noqa: E402,F401  ancient Greek dress adds itself to detail and holds
import bold as BOLD                                              # noqa: E402
import golden_adventurer as GA                                   # noqa: E402
import golden_buildings as GB                                    # noqa: E402,F401
import tex as T                                                  # noqa: E402
from cast import CAST                                            # noqa: E402

PU.LAYERS[:] = [HOLD, DET, BOLD, BOLD.boldcast, BOLD.antique, GA, GA.GW]      # style layers; any edit redraws the people

FPS, W, H = 30, 1080, 1920
ASPECT = W / H
HARD = ("hit", "boom", "crash", "thud", "crack", "clang", "sub_drop")
SIZES = {"xcu": .42, "cu": .32, "mcu": .235, "med": .165, "full": .125, "wide": .075, "xwide": .040}   # head height / frame height
HEAD_M = .60
CAP_MIN = .17                                                   # seconds; quicker words share a caption with the next one
DEFAULT_PUSH, DEFAULT_PAN = 5.7, 2.7                             # % per second, measured between big moves

smooth = lambda x: (lambda q: q * q * q * (q * (q * 6 - 15) + 10))(min(1, max(0, x)))
back = lambda x: 1 + 2.2 * (min(1, max(0, x)) - 1) ** 3 + 1.2 * (min(1, max(0, x)) - 1) ** 2
lerp = lambda a, b, k: np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * k
dump = lambda o, p: json.dump(o, open(p, "w", encoding="utf8"), separators=(",", ":"), ensure_ascii=False)


def read(p):
    return json.load(open(p, encoding="utf8"))


def tokens(text):
    return [w for w in re.split(r"\s+", text.replace("—", " ").strip()) if re.search(r"\w", w)]


# ---------------------------------------------------------------- time
class Clock:
    """cues: 'L3' start of line 3, 'L3:4' start of its 4th word, 'L3:end' its end, 'L3+0.4' plus seconds, or a number"""

    def __init__(s, script, words):
        s.words, s.lines, k = words, {}, 0
        for ln in script["lines"]:
            n = len(tokens(ln["text"]))
            s.lines[ln["id"]] = (k, k + n, ln)
            k += n
        if k != len(words):
            raise SystemExit(f"script has {k} words but the timing file has {len(words)}; run the voice step again")

    def at(s, cue, base=0.0):
        if isinstance(cue, (int, float)):
            return base + cue
        m = re.fullmatch(r"(\w+?)(?::(\d+|end))?([+-][\d.]+)?", cue)
        if not m or m[1] not in s.lines:
            raise SystemExit("unknown cue: " + str(cue))
        a, b, _ = s.lines[m[1]]
        if m[2] == "end":
            t = s.words[b - 1]["e"]
        else:
            k = a + int(m[2] or 1) - 1
            if k >= b:
                raise SystemExit(f"cue {cue}: that line has only {b - a} words")
            t = s.words[k]["s"]
        return t + float(m[3] or 0)


def captions(words, n):
    """one or two words at a time, swapped exactly on the word"""
    out, k = [], 0
    clean = lambda w: re.sub(r"^[\"“”'(]+|[\"“”.,;:)]+$", "", w).replace("—", "")
    while k < len(words):
        g = [words[k]]
        a = words[k]["w"]
        if k + 1 < len(words) and not re.search(r"[.,;:!?]$", a):
            b = words[k + 1]["w"]
            quick = words[k + 1]["s"] - words[k]["s"]              # a word gone in under 7 frames cannot be read alone
            if len(clean(a) + clean(b)) <= 10 and words[k + 1]["e"] - words[k]["s"] < .55 and quick < CAP_MIN:
                g.append(words[k + 1])
        out.append([int(round(g[0]["s"] * FPS)), " ".join(clean(w["w"]) for w in g)])
        k += len(g)
    lane = [""] * n
    out[0][0] = 0
    for i, (f, t) in enumerate(out):
        e = out[i + 1][0] if i + 1 < len(out) else n
        for q in range(f, min(max(e, f + 1), n)):
            lane[q] = t
    return lane, out


FACE_ = {}                                                        # (shot, person) -> how much of the face is in shade

# ---------------------------------------------------------------- people
def design(who, extra=None):
    """a cast name, or name~7 for a recoloured extra of the same build"""
    table = {**CAST, **(extra or {})}
    base, _, v = who.partition("~")
    if base not in table:
        raise SystemExit("no character called " + base)
    d = dict(table[base])
    if v and d.get("kind") == "sheep":
        d["seed"] = int(v) * 3 + 1
    elif v and d.get("kind") in PU.SOLID:
        pass
    elif v:
        r = np.random.default_rng(int(v) * 7 + 3)
        pick = lambda q: q[int(r.integers(len(q)))]
        d.update(seed=int(v) * 3 + 1, body_c=pick(["#3f9a86", "#c4452f", "#e0a02a", "#5b6fb5", "#8a5aa8", "#d9d2c0", "#6b8f4a", "#b5653a"]), hair_c=pick(["#2c2430", "#5a3322", "#8a5429", "#8f8f99", "#b5622c"]),
                 body_c2=pick(["#3d5a92", "#5a4636", "#f1ece0", "#33506b"]), hat_c=pick(["#c4452f", "#2f4b8f", "#4f7a4a", "#d8a02a", "#5a4a64"]), tall=round(float(r.uniform(.93, 1.08)), 3), wide=round(float(r.uniform(.9, 1.18)), 3))
        d["hair"] = pick(["short", "swoop", "curly", "bowl", "slick", "spiky", "bun", "long"])
        d["outfit"] = pick([d.get("outfit", "plain")] * 3 + ["stripes", "overalls", "shirt", "cardigan", "tunic"])
        for q in ("moustache", "beard", "stubble", "glasses"):
            d.pop(q, None)
        q = float(r.random())
        d.update(dict(moustache=pick(["brush", "walrus", "curled"])) if q < .22 and d["hair"] not in ("bun", "long") else dict(glasses=True) if q < .40 else dict(cheeks=True) if q < .6 else {})
        if d.get("hat") != "scarf" and r.random() < .55:
            d.pop("hat", None)
        elif d.get("hat") != "scarf":
            d["hat"] = pick([d.get("hat") or "flatcap", "flatcap", "beanie"])
    if d.get("kind") in PU.SOLID:
        import solids
        return solids.design(d, who)
    return d


def viseme(word, k):
    s = re.sub(r"[^a-z]", "", word.lower()) or "a"
    out = []
    for c in s:
        v = "flat" if c in "mbp" else "oh" if c in "ouw" else "shout" if c == "a" else "teeth" if c in "eisz" else "open" if c in "lrntdk" else None
        if v and (not out or out[-1] != v):
            out.append(v)
    return (out or ["open"])[min(len(out or [1]) - 1, k)]


LOOK = {"left": (-.75, -1, 0), "right": (.75, 1, 0), "camera": (0, 0, 0), "up": (.1, .2, 1), "down": (.1, 0, -1), "half_left": (-.4, -.6, 0), "half_right": (.4, .6, 0)}



def _look(q, who):
    if q not in LOOK:
        raise SystemExit(f"{who}: unknown look '{q}'; use one of {', '.join(LOOK)} or [yaw, x, y]")
    return LOOK[q]


def spring(k):
    """0 to 1 with a small overshoot that dies away"""
    return 1 - math.exp(-3.6 * k) * math.cos(3.4 * k) if k > 0 else 0.0


def steps(D, d, fast, u, leg=.72):
    """the feet of a walk or run of D metres in d seconds, u seconds after its start: (body so far, how far the first and the second foot are ahead of the body with
    their height, phase of the step). A foot on the ground stays where it is; the body rides over it. The first and the last step are half as long."""
    long_, quick = (.86, .17) if fast else (.46, .22)              # longest step in metres for a leg of .72, shortest time for one
    n = max(3, math.ceil(D / (long_ * leg / .72)) + 1, round(d / (.28 if fast else .44)))
    n = max(3, min(n, int(d / quick)))
    n += 1 - n % 2                                                # the foot in front lands last, the other one beside it
    L = D / (n - 1)

    def body(s):
        s = min(n, max(0, s))
        return L * s * s / 2 if s < 1 else D - L * (n - s) ** 2 / 2 if s > n - 1 else L * (s - .5)
    air = .30 if fast else 0.0                                    # a runner leaves the ground: the next foot lifts before the other one lands
    k = u / d * n
    own = (.105, -.105)
    out = []
    for f in (0, 1):
        x0, x1, w = own[f], own[f], 0.0
        for i in range(f, n, 2):
            a, b = i - (air if i else 0), i + .94
            land = D + own[f] if i >= n - 2 else body(i + 1 + (1 - air) / 2)
            if k >= b:
                x0 = x1 = land
            elif k > a:
                x1, w = land, (k - a) / (b - a)
                break
            else:
                break
        out.append((x0 + (x1 - x0) * smooth(w) - body(k), (.26 if fast else .11) * math.sin(math.pi * w ** .8) if 0 < w < 1 else 0.0))
    return body(k), out, k


class Actor:
    """one character in one shot; state(t) gives everything the rig needs"""

    def __init__(s, spec, shot, clock, spots, extra):
        s.spec, s.d = spec, design(spec["who"], extra)
        s.seed = s.d.get("seed", 1) + T_hash(spec["who"]) % 11
        p = spec.get("at", "origin")
        p = spots[p]["at"] if isinstance(p, str) else p
        s.land = shot.get("land_")                                # height of the ground of this place, when it is not flat
        s.p0 = np.array(p if len(p) == 3 else [p[0], s.land(p[0], p[1]) if s.land else 0, p[1]], float)
        s.t0, s.t1, s.shift, s.carry = shot["t0"], shot["t1"], 0.0, None
        ev = [dict(q, t=clock.at(q.get("at", 0), shot["t0"])) for q in spec.get("do", [])]
        s.ev = sorted(ev, key=lambda q: q["t"])
        s.says = []
        for ln in ([spec["says"]] if isinstance(spec.get("says"), str) else spec.get("says", [])):
            a, b, _ = clock.lines[ln]
            s.says += clock.words[a:b]
        r = np.random.default_rng(s.seed * 13)
        if "acting" in spec:                                      # times may be cues; the stage line comes from the camera of the shot
            A_ = spec["acting"]
            az = math.radians(spec.get("stage", shot.get("cam", {}).get("az", 0)))
            sec = lambda q: clock.at(q, shot["t0"]) - shot["t0"] if isinstance(q, str) else q
            s.acting = dict(axis=A_.get("axis") or [round(math.cos(az), 4), round(-math.sin(az), 4)],
                            tracks={k: [[sec(q[0]), q[1], q[2] if len(q) > 2 else "s"] for q in K] for k, K in A_["tracks"].items()})
            ACT.check(s.acting["tracks"], f"shot {shot.get('id')}, {spec['who']}")
        s.blinks = np.cumsum(r.uniform(1.7, 4.2, 60)) - r.uniform(0, 2) + shot["t0"] - 4

    def chan(s, key, default, t, dur, f=smooth):
        """value of a channel that eases from event to event"""
        v = np.asarray(s.spec.get(key, default), float) if not isinstance(s.spec.get(key, default), str) else s.spec.get(key, default)
        cur = v
        for e in s.ev:
            if key in e and t >= e["t"]:
                nxt = e[key]
                k = f((t - e["t"]) / e.get("dur_" + key, dur))
                cur = (cur, nxt, k)
        return cur

    def prev(s, ev, key, default):
        """value of a channel just before an event"""
        v = s.spec.get(key, default)
        for e in s.ev:
            if e is ev:
                return v
            v = e.get(key, v)
        return v

    def state(s, t):
        if s.d.get("kind") in PU.SOLID and not getattr(s, "plain", False):      # a solid animal moves by its own rules
            import solids
            return solids.state(s, t)
        s.shift = 0.0
        g = lambda key, d: next((e[key] for e in reversed(s.ev) if key in e and t >= e["t"]), s.spec.get(key, d))
        st = dict(t=round(t, 4))

        def blend(key, default, conv, dur, f):
            cur = conv(s.spec.get(key, default))
            for e in s.ev:
                if key in e and t >= e["t"]:
                    cur = lerp(cur, conv(e[key]), f((t - e["t"]) / dur))
            return cur
        conv = lambda q: PU.POSES[q] if isinstance(q, str) else q
        hands = np.array(conv(s.spec.get("pose", "rest")), float)
        side = lambda H: np.array([PU.elbow(s.d, *H[i], i, g("prop", None)) for i in (0, 1)])       # where the elbows point: it follows the pose, not the way there
        elb = side(hands)
        lead = kick = 0.0
        for e in s.ev:                                            # a pose change: dip the other way, swing past, settle; the left hand follows a little later
            if "pose" in e and t >= e["t"]:
                goal, u = np.array(conv(e["pose"]), float), t - e["t"]
                elb = lerp(elb, side(goal), smooth((u - .06) / .24))
                for i in (0, 1):
                    w = max(0.0, u - .035 * i * e.get("slow", 1)) / e.get("slow", 1)      # "slow": 2 takes twice as long, for arms that fold
                    dip = -.12 * math.sin(math.pi * min(1, w / .08)) if w < .08 else 0
                    k = dip if w < .08 else spring((w - .08) / .30) * smooth((w - .08) / .11)      # three to four pictures on the way: a quick move, never a jump
                    hands[i] = hands[i] + (goal[i] - hands[i]) * k
                big = float(np.clip(np.abs(goal - np.array(conv(s.prev(e, "pose", "rest")), float)).max() / .6, 0, 1))
                if u < .9:
                    kick += big * (-.045 * math.sin(math.pi * u / .10) if u < .10 else .050 * math.exp(-(u - .10) * 7) * math.cos((u - .10) * 15))
                    lead += big * .05 * math.exp(-u * 6) * math.sin(u * 14) * (1 if goal[0, 0] >= 0 else -1)
        hands = hands.tolist()
        yaw, gx, gy = blend("look", "camera", lambda q: _look(q, s.spec.get("who")) if isinstance(q, str) else q, .20, smooth)
        away, = blend("view", "front", lambda q: [1.0 if q == "back" else 0.0], .42, smooth)      # a person turns round, the drawing is never swapped
        st["lean"], = blend("lean", 0, lambda q: [q], .25, smooth)
        st["sit"], = blend("sit", 0, lambda q: [q], .35, smooth)
        for e in s.ev:                                            # sitting down and standing up: one foot after the other steps to its new place
            if "sit" in e and 0 <= t - e["t"] < .35:
                wd = lambda q: .105 + .28 * q + (.22 * s.spec.get("stance", 0))
                a_, b_, u = wd(s.prev(e, "sit", 0)), wd(e["sit"]), (t - e["t"]) / .35
                if abs(a_ - b_) > .02:
                    k1, k2 = smooth(u / .55), smooth((u - .45) / .55)
                    st["feet"] = [(a_ + (b_ - a_) * k1, .05 * math.sin(math.pi * k1)), (-a_ - (b_ - a_) * k2, .05 * math.sin(math.pi * k2))]
        st["crouch"], = blend("crouch", 0, lambda q: [q], .25, back)
        st["flush"], = blend("flush", 0, lambda q: [q], .4, smooth)
        st["tilt"], = blend("tilt", 0, lambda q: [q], .2, back)
        for key, rest in (("stance", 0), ("goggles", 1), ("soot", 0)):
            v, = blend(key, rest, lambda q: [q], .2, smooth)
            if v != rest or key == "goggles" and any(key in e for e in (s.spec, *s.ev)):      # flying goggles rest on the forehead when nothing is said, so 1 has to be said too
                st[key] = round(float(v), 3)
        name = g("face", "calm")
        le = next((e for e in reversed(s.ev) if "face" in e and t >= e["t"]), None)
        if le is not None and (t - le["t"]) * FPS < .999 and le["t"] > s.t0 + .02:
            name = s.prev(le, "face", "calm")                     # the eyes close on the old mood and open on the new one
        st["face"] = PU.face(name)
        st["stretch"] = kick + (.012 * math.sin(t * 2.1 + s.seed) if name not in ("sleep", "deadpan") else 0)
        st["arch"] = lead
        st["tilt"] += lead * 1.3
        # weight moves slowly from one foot to the other, so nobody stands like a post
        wt = PU._n(s.seed + 21, t, .55)
        st["sway"] = .022 * wt
        st["arch"] -= .030 * wt
        st["tilt"] += .035 * wt
        if name in ("laugh", "strain", "shock"):                  # whole-body energy of strong feelings
            q = {"laugh": (13.0, .020), "strain": (31.0, .006), "shock": (36.0, .004)}[name]
            st["stretch"] += q[1] * math.sin(t * q[0] + s.seed)
            st["tilt"] += q[1] * 1.6 * math.sin(t * q[0] * .5 + s.seed)
        elif name == "sad":
            st["arch"] += .035 * (1 if gx >= 0 else -1)
            st["tilt"] += .05 * (1 if gx >= 0 else -1)
        bl = 0.0
        for q in s.blinks:
            k = (t - q) * FPS
            if 0 <= k < 4 and q > s.t0 + .30 and not any("face" in e and e["t"] - .20 < q < e["t"] + .55 for e in s.ev):      # none right after a cut or beside a change of mood: that flickers
                bl = (.5, 1, 1, .5)[int(k)]
        for e in s.ev:
            k = (t - e["t"]) * FPS
            if "face" in e and 0 <= k < 7:                        # quick blink and nod on a change of mood
                bl = max(bl, (.6, 1, .5, 0, 0, 0, 0)[int(k)])
                st["tilt"] += .075 * math.sin(math.pi * (k + 1) / 8) * (1 if s.seed % 2 else -1)
        st["blink"] = bl
        hands = np.array(hands, float)
        hands += .012 * np.array([[PU._n(s.seed, t, 1.2), PU._n(s.seed + 5, t, 1.0)], [PU._n(s.seed + 9, t, 1.1), PU._n(s.seed + 2, t, .9)]])
        for w in s.says:                                          # lip movement and small beats while speaking
            if w["s"] <= t < w["e"]:
                st["viseme"] = viseme(w["w"], int((t - w["s"]) * FPS / 2.5))
                st["stretch"] += .022 * math.sin((t - w["s"]) / max(w["e"] - w["s"], .1) * math.pi)
                st["tilt"] += .045 * (1 if int(w["s"] * 7) % 2 else -1) * math.sin((t - w["s"]) / max(w["e"] - w["s"], .1) * math.pi)
                hands[0, 1] += .030 * math.sin((t - w["s"]) / max(w["e"] - w["s"], .1) * math.pi)
        # strikes, throws and shakes: wind up, hold, swing, settle
        for e in s.ev:
            if "act" in e and e["t"] <= t < e["t"] + 1.2:
                k = (t - e["t"]) * FPS
                if e["act"] == "strike":
                    up, dn = np.array([.44, .98]), np.array([.62, .02])
                    elb[0] = elb[0] + (-1 - elb[0]) * (smooth(k / 5) if k < 22 else 1 - smooth((k - 22) / 10))
                    hands[0] = lerp(hands[0], up, back(k / 7)) if k < 13 else lerp(up, dn, min(1, (k - 13) / 2.5)) if k < 22 else lerp(dn, hands[0], smooth((k - 22) / 10))
                    st["lean"] += (-.10 * smooth(k / 7) if k < 13 else .22 * min(1, (k - 13) / 2.5) if k < 22 else .22 * (1 - smooth((k - 22) / 10)))
                elif e["act"] == "jump":
                    hi = e.get("high", .30)                       # bend the knees, off the ground at frame 4, the legs follow and tuck, down at 14, the knees take it
                    v = (k - 4) / 10
                    st["bob"] = 4 * hi * v * (1 - v) if 0 < v < 1 else 0.0
                    st["crouch"] += .85 * smooth(k / 3) * (1 - smooth((k - 3) / 2)) + (.95 * smooth((k - 13.5) / 2) * (1 - smooth((k - 16) / 8)))
                    if 0 < v < 1:
                        lift_ = st["bob"] + .10 * math.sin(math.pi * v)
                        st["feet"] = [(.12, max(0, lift_ - .015)), (-.12, max(0, lift_ - .05 * math.sin(math.pi * v)))]
                    w_ = smooth(k / 3) * (1 - smooth((k - 12) / 9))
                    r_ = smooth((k - 3) / 3)                      # the arms go up with the flight
                    if g("prop", None) is None and g("pose", "rest") == "rest":
                        up_ = np.array([[.48, .74], [-.48, .74]])
                        hands = lerp(hands + w_ * (1 - r_) * np.array([[.07, .02], [-.07, .02]]), up_, w_ * r_)
                        elb = lerp(elb, side(up_), w_ * r_)
                elif e["act"] == "shake":
                    st["sway"] += .022 * math.sin(k * 2.2) * (1 - k / 36)
        # whole-body work that goes on until another "work" (or false) replaces it
        wk, w0, wb = s.spec.get("work"), s.t0, None
        for e in s.ev:
            if "work" in e and t >= e["t"]:
                wb, wk, w0 = wk, e["work"], e["t"]
        if wk:
            q = wk if isinstance(wk, dict) else dict(kind=wk)
            per = q.get("per", dict(swing=1.0, dig=1.05, crank=.8, push=.9, pull=1.1, run=.56, flail=.42, crouchwalk=.7, blow=1.6, pour=.95, lug=1.1, lugwalk=.8, haulstep=1.6, shakejug=.30)[q["kind"]])
            u = (t - w0) / per + q.get("phase", 0)
            if q.get("once") and u >= q.get("stop", .995):
                u = q.get("stop", .995)
            o = PU.work(q["kind"], u % 1, t)
            k = smooth((t - w0) / .16) if w0 > s.t0 else 1.0
            if q["kind"] in ("swing", "dig", "crank", "push", "pull", "run", "crouchwalk", "pour", "lug", "lugwalk", "haulstep", "shakejug"):       # these work to our right: elbows below the arms in front, forward overhead
                elb = lerp(elb, np.array([-1.0, -1.0]), k)
            else:
                elb = lerp(elb, side(np.array(o["hands"], float)), k)
            o["hands"] = np.array(o["hands"], float)
            if k < 1:
                o["hands"] = lerp(hands, o["hands"], k)
                for key in ("lean", "crouch", "stance", "tilt"):
                    if key in o:
                        o[key] = st.get(key, 0) + (o[key] - st.get(key, 0)) * k
            hands = o.pop("hands")
            base_lean = s.spec.get("lean", 0)
            for key in ("lean", "tilt", "sway"):
                if key in o:
                    o[key] += (base_lean if key == "lean" else st.get(key, 0))
            o["bob"] = o.get("bob", 0) + st.get("bob", 0)
            st.update(o)
        # thrown by a blast, falling, diving for cover
        for e in s.ev:
            if e.get("act") in ("blown", "dive", "duck") and t >= e["t"]:
                u, sg = t - e["t"], e.get("side", -1 if e["act"] == "blown" else 1)
                far, up, d = e.get("far", 1.8), e.get("high", .9), e.get("dur", .75)
                k = min(1, u / d)
                if e["act"] == "duck":
                    st["crouch"] += 1.1 * back(min(1, u / .22))
                    st["lean"] += .35 * smooth(u / .2)
                    hands = lerp(hands, np.array(PU.POSES["cower"]), smooth(u / .18))
                    elb = lerp(elb, side(np.array(PU.POSES["cower"], float)), smooth(u / .24))
                    continue
                s.shift = sg * far * (1 - (1 - k) ** 1.6)
                st["spin"] = -sg * (1.50 * smooth(k * 1.1) + (.10 * math.sin((u - d) * 22) * math.exp(-(u - d) * 7) if u > d else 0))
                st["bob"] = st.get("bob", 0) + up * 4 * k * (1 - k) - .50 * smooth(k) + (.07 * abs(math.sin((u - d) * 12)) * math.exp(-(u - d) * 6) if u > d else 0)
                hands = lerp(hands, np.array([[.50, .92], [-.50, .88]]), smooth(u / .14))
                st["feet"] = [(.22 + .10 * math.sin(u * 17), .10 * k), (-.20 + .10 * math.cos(u * 15), .16 * k)]
        hop = s.spec.get("hop", 0)
        if hop:
            st["stretch"] += .05 * hop * math.cos(2 * (t * 7.2 + s.seed)) * -1
            st["bob"] = abs(math.sin(t * 7.2 + s.seed)) * .09 * hop
        # walking
        p = s.p0.copy()
        for e in s.ev:
            if "walk" in e and t >= e["t"]:
                q = e["walk"]
                q = np.array(q if len(q) == 3 else [q[0], s.p0[1], q[1]], float)
                fast = e.get("gait") == "run"
                d = e.get("dur", float(np.hypot(*(q - p)[[0, 2]])) / (4.6 if fast else 1.7) + (.22 if fast else .26))
                D = float(np.hypot(*(q - p)[[0, 2]]))
                k = min(1, (t - e["t"]) / d)
                dx = q[0] - p[0]
                if D < .02:
                    p = lerp(p, q, k)
                    continue
                done_, ft, ph = steps(D, d, fast, min(d, t - e["t"]), PU.LEG * s.d.get("legs", 1) * s.spec.get("scale", 1.0))
                p = lerp(p, q, done_ / D)
                if k < 1:
                    sg = 1 if dx >= 0 else -1
                    amp = min(1, k * 6, (1 - k) * 6)
                    al = abs(dx) / D / s.spec.get("scale", 1.0)    # the feet move in the picture's own line: a walk towards us shows them less
                    rel = [(x * al, y) for x, y in ft]
                    if sg < 0:
                        rel = [(-rel[1][0], rel[1][1]), (-rel[0][0], rel[0][1])]
                    leg_ = PU.LEG * s.d.get("legs", 1)
                    reach_ = min(.93, (max(abs(x) for x, y in rel if y < .06 or not fast) if min(y for _, y in rel) < .06 else 0) / leg_ + .03)
                    st.update(feet=[(x if abs(dx) > .1 else x + (.095 if i == 0 else -.095), y) for i, (x, y) in enumerate(rel)], toe=[1 + (sg - 1) * amp, -1 + (sg + 1) * amp], knee=[1 + (sg - 1) * amp, -1 + (sg + 1) * amp],
                              bob=(.050 if fast else .012) * abs(math.sin(math.pi * ph)) * amp - leg_ * (1 - math.sqrt(1 - reach_ ** 2)))
                    st["lean"] += (.30 if fast else .07) * sg * amp
                    if abs(yaw) < .2 and abs(dx) > .3:
                        yaw, gx = .6 * sg * amp, .8 * sg
                    if g("prop", None) is None and g("pose", "rest") == "rest":
                        r_ = float(np.clip((rel[0][0] - rel[1][0]) / (.95 if fast else .60), -1, 1)) * amp       # each arm swings against its leg
                        if fast:
                            H_ = np.array([[.13 * sg - .30 * r_, .30 + .16 * -r_ * sg], [.02 * sg + .30 * r_, .30 + .16 * r_ * sg]])
                            hands, elb = lerp(hands, H_, amp), lerp(elb, np.array([-sg, -sg], float), amp)
                        else:
                            hands[0] += [-.13 * r_, .045 * abs(r_)]
                            hands[1] += [.13 * r_, .045 * abs(r_)]
        if away:
            yaw = (1 - away) * yaw + away * (4.5 - max(-1, min(1, yaw))) * g("round", 1)      # "round": -1 turns over the other shoulder
        st.update(yaw=float(yaw), gx=float(gx), gy=float(gy), hands=hands.round(4).tolist(), view="back" if away > .5 else "front", flip=g("flip", 1), elbow=[round(float(q), 3) for q in elb])
        if g("pose", "rest") in ("point", "wave"):
            st["finger"] = (0,)
        pr = g("prop", None)
        if pr:
            st.update(prop=pr, prop_ang=math.radians(g("prop_ang", 0)), prop_hand=g("prop_hand", 0), prop_top=bool(g("prop_top", False)))
            if g("prop_end", None):
                ACT.far_end(st, [[0, g("prop_end")]], 0)
            if g("prop_slack", None) is not None:
                st["prop_slack"] = g("prop_slack")
        if g("snowed", 0):                                        # 0..1: snow that sticks to them (detail.py)
            st["snowed"] = g("snowed", 0)
        if g("pose", "rest") == "behind":                          # hands on the back: hidden from the front, in front of the back when seen from behind
            st["hands_back"] = True
            st["behind"] = () if st["view"] == "back" else (0, 1)
        for k, v in list(st.items()):
            if isinstance(v, (float, np.floating)):
                st[k] = round(float(v), 4)
        p = p + [s.shift, 0, 0]
        if s.carry:                                               # sits on a moving part: "ride": "dozer"; `at` is then measured from that part
            p = p + s.carry(t)
        if "acting" in s.spec:                                    # keyed movement laid over everything above (see acting.py)
            p, st = ACT.apply(s, t, p, st)
            if not s.raw_ and "elbow" not in st:
                st["hang"] = [2 if abs(q) == 4 else abs(q) == 3 for q in st.get("bend", (1, 1))]      # see puppet.py
                st["elbow"], st["bend"] = s.elbows(t), tuple(q if abs(q) == 2 else 1 for q in st.get("bend", (1, 1)))
        return p, st

    raw_, sides_ = False, None

    def elbows(s, t):
        """which way both elbows point in a keyed movement. The whole shot is looked at once: a side is kept through short crossings, and a real change
        swings over in a fifth of a second at the moment the arm is straightest. Nothing snaps."""
        a, n = s.t0 - 1.2, int((s.t1 - s.t0 + 2.4) * FPS)
        if s.sides_ is None:
            s.raw_ = True
            try:
                R = [s.state(a + i / FPS)[1] for i in range(n)]       # (only the arms matter here)
            finally:
                s.raw_ = False
            out = []
            for i in (0, 1):
                sd = 1 if i == 0 else -1
                H = np.array([r["hands"][i] for r in R], float)
                v = np.array([PU.elbow(s.d, h[0], h[1], i, r.get("prop")) * np.sign(r.get("bend", (1, 1))[i]) for h, r in zip(H, R)])
                far = np.hypot(H[:, 0] - sd * PU.BODY_W * s.d.get("wide", 1) * .74, H[:, 1] * s.d.get("tall", 1) - PU.BODY_H * s.d.get("tall", 1) * .82)
                w, cur = [], 1 if v[0] >= 0 else -1
                for q in v:                                       # a side counts as changed when it is clear
                    cur = 1 if q > .5 else -1 if q < -.5 else cur
                    w.append(cur)
                j = 1
                while j < n:                                      # a change that lasts less than .4 s is not made at all
                    if w[j] != w[j - 1]:
                        k = next((m for m in range(j, n) if w[m] != w[j]), n)
                        if k - j < .4 * FPS and k < n:
                            w[j:k] = [w[j - 1]] * (k - j)
                            j = k + 1
                            continue
                    j += 1
                o, turn = np.array(w, float), [j for j in range(1, n) if w[j] != w[j - 1]]
                for j in turn:
                    lo, hi = max(4, j - 6), min(n - 5, j + 7)
                    c = lo + int(np.argmax(far[lo:hi])) if hi > lo else j
                    x, y = w[j - 1], w[j]
                    o[min(j, c):max(j, c)] = x if c > j else y
                    for m in range(max(0, c - 4), min(n, c + 5)):
                        o[m] = x + (y - x) * smooth((m - c + 4) / 8)
                out.append(o)
            s.sides_ = np.array(out).T
        return [round(float(q), 3) for q in s.sides_[min(max(int(round((t - a) * FPS)), 0), n - 1)]]


def T_hash(t):
    return int(hashlib.md5(t.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- camera
_01 = lambda x: min(1.0, max(0.0, x))
GLIDE = {"linear": _01, "out": lambda x: 1 - (1 - _01(x)) ** 2, "in": lambda x: _01(x) ** 2}      # a move's "glide": how the camera covers its way ("linear" follows a thing at steady speed); without it: smooth


class Cam:
    def __init__(s, spec, shot, clock, actors, spots):
        s.shot, s.actors, s.spots, s.clock, s.track = shot, actors, spots, clock, None
        k = shot["index"]
        s.base = dict(size="med", az=0, el=4, fov=34, x=.5, y=.46, push=DEFAULT_PUSH if k % 4 != 2 else -DEFAULT_PUSH, pan=DEFAULT_PAN * (1 if k % 2 else -1), roll=(.9 if k % 2 else -.9))
        s.base.update(spec)
        s.shakes = [dict(q, t=clock.at(q.get("at", 0), shot["t0"])) for q in shot.get("shake", [])]
        s.moves = []
        cur = dict(s.base)
        for m in shot.get("moves", []):
            nx = {**cur, **m["to"], "glide": m.get("glide")}
            if "span" in m["to"]:
                nx.pop("size", None)
            elif "size" in m["to"]:
                nx.pop("span", None)
            s.moves.append((clock.at(m["at"], shot["t0"]), m.get("dur", 1.45), nx))
            cur = nx
        s.cur = cur
        # the camera punches in on a hit: a shake or a hard sound pushes the framing about a fifth closer in half a second
        if shot.get("punch", True):
            last = max([m[0] + m[1] for m in s.moves] or [-1e9])
            hits = sorted({q["t"] for q in s.shakes} | {clock.at(q.get("at", 0), shot["t0"]) for q in shot.get("sfx", []) if q.get("kind") in HARD})
            for th in hits[:1]:
                if th > last and th < shot["t1"] - .3:
                    nx = dict(cur)
                    if "span" in nx:
                        nx["span"] = nx["span"] * .78
                    else:
                        order = list(SIZES)
                        nx["size"] = order[max(0, order.index(nx.get("size", "med")) - 1)]
                    s.moves.append((th - .04, .45, nx))

    def more(s, shot):
        """the same camera goes on through the next shot; that shot may add moves"""
        s.actors = list(s.actors) + list(shot["actors"])
        cur = s.cur
        for m in shot.get("moves", []):
            nx = {**cur, **m["to"], "glide": m.get("glide")}
            if "span" in m["to"]:
                nx.pop("size", None)
            elif "size" in m["to"]:
                nx.pop("span", None)
            s.moves.append((s.clock.at(m["at"], shot["t0"]), m.get("dur", 1.45), nx))
            cur = nx
        s.cur = cur
        s.shakes += [dict(q, t=s.clock.at(q.get("at", 0), shot["t0"])) for q in shot.get("shake", [])]
        return s

    def solve(s, c, t, t0):
        """camera position and look point for settings c; drift runs from t0"""
        on = c.get("on")
        if on is None:
            on = s.actors[0].spec["who"] if s.actors else [0, 1, 0]
        names = on if isinstance(on, list) and on and isinstance(on[0], str) else [on] if isinstance(on, str) else None
        tf = math.tan(math.radians(c["fov"]) / 2)
        if names:
            P = []
            for n in names:
                a = next((a for a in s.actors if a.spec["who"] == n or a.spec.get("id") == n), None)
                if a is None:
                    if n not in s.spots:
                        raise SystemExit(f"shot {s.shot['id']}: camera cannot find '{n}'")
                    P.append(np.array(s.spots[n]["at"]))
                else:
                    q, _ = a.state(t)
                    fr = SIZES.get(c.get("size"), .16)
                    h = (1.50 if fr >= .15 else 1.22 if fr > .10 else 1.0) * (1 - .22 * a.spec.get("sit", 0))
                    P.append(q + [0, h, 0])
            tgt = np.mean(P, 0)
        else:
            tgt = np.array(on, float)
        tgt = tgt + np.array(c.get("off", [0, 0, 0]), float)
        dist = c["span"] / ASPECT / (2 * tf) if "span" in c else HEAD_M / (SIZES[c["size"]] * 2 * tf)
        u = t - t0
        k = c["push"] / 100 * u                                     # a push runs freely for a normal shot, then eases off: at most about 63 % closer (or 2.7 times further) in a long one
        k = math.copysign(abs(k) if abs(k) < .6 else .6 + .4 * (1 - math.exp(-(abs(k) - .6) / .4)), k)
        dist *= math.exp(-k)
        az, el, fov = math.radians(c["az"]), math.radians(c["el"]), c["fov"]
        fw = -np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
        rt = np.array([math.cos(az), 0, -math.sin(az)])
        up = np.cross(rt, fw)
        wide = 2 * dist * tf * ASPECT
        sh = rt * wide * ((.5 - c["x"]) + c["pan"] / 100 * u) + up * 2 * dist * tf * (c["y"] - .5)
        n = lambda q: PU._n(s.shot["index"] * 3 + q, t, .55)
        sh = sh + (rt * n(1) + up * n(2)) * wide * .004
        # a wall or the edge of the place: stand closer with a wider lens, so the framing stays the same
        tgt, room = tgt + sh, s.shot["room"]
        m = dist
        for a in range(3):
            if abs(fw[a]) > 1e-6:
                for edge in (room[a * 2], room[a * 2 + 1]):
                    k = (tgt[a] - edge) / fw[a]
                    if k > .3 and k < m and (-fw[a]) * (edge - tgt[a]) > 0:
                        m = k
        if m < dist:
            m = max(m, dist * .30)
            fov, dist = math.degrees(2 * math.atan(tf * dist / m)), m
        return np.r_[tgt - fw * dist, tgt, min(fov, 84), c["roll"] * math.sin(u * .55 + s.shot["index"]) + c.get("tilt", 0), dist]

    def at(s, t):
        v = s.solve(s.base, t, s.shot["t0"])
        for m0, d, c in s.moves:
            if t > m0:
                v = lerp(v, s.solve(c, t, m0 + d * .5), GLIDE.get(c.get("glide"), smooth)((t - m0) / d))
        if s.track:                                               # "follow": "bike": the camera numbers are measured from that moving part and go with it
            v = s.track(t, v)
        for q in s.shakes:                                        # a blast or a heavy engine shakes the camera
            u = t - q["t"]
            if 0 <= u < q.get("dur", .8):
                a = q.get("amp", .02) * v[8] * ((1 - u / q.get("dur", .8)) ** 1.6 if not q.get("steady") else 1)
                a *= math.tan(math.radians(v[6]) / 2) / .4245 * min(1, .25 + u / .1)   # the same jolt on screen with every lens, and it swells in over three frames
                f = q.get("freq", 13)
                d = a * np.array([PU._n(61, t, f), PU._n(62, t, f * 1.2), PU._n(63, t, f * .8)])
                v = v.copy()
                v[:3] += d
                v[3:6] += d * .6
                v[7] += a / v[8] * 60 * PU._n(64, t, f)
        return v


# ---------------------------------------------------------------- sprites (run in worker processes)
def _paint(job):
    path, kind, a, b, ppm = job
    if os.path.exists(path):
        return 0
    import cv2
    if kind == "fig":
        sh = PU.draw(a, b)
        im = PU.raster(sh, _window(sh), ppm, 2 if ppm > 330 else 3)
        im = cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA)
    elif kind == "flame":
        im = FL.picture(**a)
    else:
        im = cv2.cvtColor(FX.card(**a), cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(path + ".part.png", im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(path + ".part.png", path)
    return 1


def _window(sh):
    P = np.vstack([np.asarray(s["p"]) for s in sh])
    a, b = P.min(0) - .03, P.max(0) + .03
    return [float(a[0]), float(a[1]), float(b[0]), float(b[1])]


def _box(a):
    return _window(PU.draw(*a))


# ---------------------------------------------------------------- the job
def load_short(folder):
    S = dict(script=read(f"{folder}/script.json"), plan=read(f"{folder}/plan.json"), words=read(f"{folder}/voice/words.json"), cast={}, sets={})
    home = channel(folder)
    for f in ([home] if home else []) + [folder]:                 # the channel's own people and places, then this Short's
        if os.path.exists(f"{f}/cast.json"):
            S["cast"].update(read(f"{f}/cast.json"))
        S["sets"].update(extras(f))
    if any("move" in c for q in S["plan"]["shots"] for c in q.get("cast", [])):      # ready movements become keyed movement, with their effects and sounds
        import sets as ST
        import takes
        clock, shots, _ = timeline(S)
        opt = S["plan"].get("setup", {})
        S["plan"]["_cast"] = {c["who"]: design(c["who"], S["cast"]) for q in S["plan"]["shots"] for c in q.get("cast", [])}      # a movement knows the size of its person
        takes.expand(S["plan"], shots, clock, lambda q: opt.get(q["set"], {}).get("underfoot", ST.UNDERFOOT.get(q["set"])))
    return S


def follower(s, nodes):
    """camera numbers measured from a moving part (`follow`), turned with its heading when `follow_turn` is set: (t, camera) -> camera in the place"""
    k, turn = s["follow"], s.get("follow_turn", True)
    if k not in s["node0"]:
        raise SystemExit(f"shot {s['id']}: nothing called {k} to follow")

    def f(t, v):
        N, M, n = nodes(t), np.eye(4), k
        while n:
            b = s["node0"][n]
            q = N.get(n)
            q = [*b["at"], *b["rot"]] if q is None else q
            M, n = trs(q[:3], q[3:6]) @ M, b.get("parent")
        a = math.atan2(-M[2, 0], M[0, 0]) if turn else 0.0        # heading of the part's nose (+x)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        v = np.array(v, float)
        v[:3], v[3:6] = M[:3, 3] + R @ v[:3], M[:3, 3] + R @ v[3:6]
        return v
    return f


GROUND = {}


def landing(sc):
    """the height function of a place; heights are remembered on a grid of 5 mm, since snow and hills take long to work out"""
    f = _landing(sc)
    if f is None:
        return None
    k = getattr(f, "__module__", ""), getattr(f, "__qualname__", ""), json.dumps(getattr(sc, "land", None), default=lambda o: str(id(o)))
    if k not in GROUND:
        seen = {}

        def height(x, z):
            q = round(float(x) * 200), round(float(z) * 200)
            if q not in seen:
                seen[q] = float(f(q[0] / 200, q[1] / 200))
            return seen[q]
        GROUND[k] = height
    return GROUND[k]


def _landing(sc):
    """the height function of a place: S.land = a function, "module.function", or [file, function] as a kept place stores it"""
    f = getattr(sc, "land", None)
    if f is None or callable(f):
        return f
    import importlib
    import importlib.util
    if isinstance(f, str):
        m, _, n = f.rpartition(".")
        return getattr(importlib.import_module(m), n)
    p, n = f
    k = "land_" + hashlib.md5(p.encode()).hexdigest()[:8]
    if k not in sys.modules:
        if os.path.dirname(p) not in sys.path:
            sys.path.append(os.path.dirname(p))
        sp = importlib.util.spec_from_file_location(k, p)
        sys.modules[k] = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(sys.modules[k])
    return getattr(sys.modules[k], n)


def workers():
    """worker processes for drawing: one less than the processor has, fewer when memory is short"""
    n = max(1, (os.cpu_count() or 4) - 1)
    try:
        if os.name == "nt":
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "a", "b", "c", "d", "e")]
            m = M()
            m.n = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            free = m.free
        else:
            free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return max(1, min(n, int(free / 2 ** 30 / .45)))
    except (AttributeError, ValueError, OSError):
        return n


def channel(folder):
    """the nearest folder above that holds channel.json"""
    f = os.path.abspath(folder)
    while os.path.dirname(f) != f:
        f = os.path.dirname(f)
        if os.path.exists(f + "/channel.json"):
            return f
    return None


OUTSIDE = ("day", "morning", "sunset", "grey", "desert", "dusk", "line", "salt")


def listen(s, clock):
    """nobody freezes while another talks: each listener turns to the speaker on the first words, nods, and settles.
    "react": false on a person turns it off; their own "look" events always win."""
    talk = [a for a in s["actors"] if a.spec.get("says")]
    for sp in talk[:1]:
        t = clock.at(sp.spec["says"], s["t0"])
        xs = float(sp.state(t)[0][0])
        for a in s["actors"]:
            if a is sp or a.spec.get("react") is False or "acting" in a.spec or any("look" in e for e in a.ev):
                continue
            side = "right" if xs > float(a.state(t)[0][0]) else "left"
            a.ev += [dict(t=t + .18, look="half_" + side, auto=True), dict(t=t + .55, tilt=.09, auto=True), dict(t=t + .85, tilt=0.0, auto=True)]
            a.ev.sort(key=lambda q: q["t"])


HOLDING = ("hold", "carry", "push", "grab", "press", "steer", "binoc", "reach")


def fidget(s, clock, plan_on=True):
    """nobody stops acting between beats: when a person has had no event for 0.35 s, clear accents land on the next words,
    about every 0.4 s while they talk and 0.5 s otherwise: a head tilt, a hand gesture, a lean, a knee dip.
    Each goes through the rig's own dip and overshoot. "fidget": false on a person or in the plan's setup turns it off."""
    ws = [w["s"] for w in clock.words]
    for a in s["actors"]:
        if not plan_on or a.spec.get("fidget") is False or a.d.get("kind") or a.spec.get("work") or "acting" in a.spec:
            continue
        talk = {round(w["s"], 3) for w in a.says}
        busy = sorted([(e["t"], e["t"] + (e.get("dur", .9) if ("act" in e or "walk" in e) else .15)) for e in a.ev if not e.get("auto")])
        held = any(k in a.spec for k in ("grip", "prop")) or any(("grip" in e or "prop" in e) for e in a.ev)
        val = lambda key, d, t: next((e[key] for e in reversed(a.ev) if key in e and e["t"] <= t), a.spec.get(key, d))
        r = np.random.default_rng(a.seed * 7 + s["index"])
        t, k, add = s["t0"] + .25, 0, []
        edges = [s["t0"]] + [b for _, b in busy]
        while t < s["t1"] - .25:
            if any(x - .15 <= t <= y + .2 for x, y in busy):        # leave room around the plan's own beats
                t += .1
                continue
            if t - max(e for e in edges if e <= t) < .35:                # a plan beat just ended: let it read first
                t += .1
                continue
            near = [w for w in ws if t <= w <= t + .3]
            tw = near[0] if near else t
            gap = .32 if any(abs(tw - q) < .05 for q in talk) else .42
            sg = 1 if k % 2 else -1
            step = k % 6
            pose = val("pose", "rest", tw)
            q = {}
            if step == 0:
                q = {"tilt": float(val("tilt", 0, tw)) + .18 * sg}
            elif step == 1 and not held and not (isinstance(pose, str) and pose in HOLDING):
                h = np.array(PU.POSES[pose] if isinstance(pose, str) else pose, float).copy()
                i = int(r.integers(0, 2))
                h[i] += [r.choice([-.10, .10, .14]), r.uniform(.08, .16)]
                q = {"pose": h.round(3).tolist(), "_base": pose}
            elif step == 2:
                q = {"tilt": float(a.spec.get("tilt", 0)), "lean": float(val("lean", 0, tw)) + .10 * sg}
            elif step == 3:
                b = next((e.get("_base") for e in reversed(add) if "_base" in e), None)
                q = {"pose": b} if b is not None else {"tilt": float(val("tilt", 0, tw)) - .14 * sg}
            elif step == 4:
                q = {"lean": float(a.spec.get("lean", 0)), "crouch": float(val("crouch", 0, tw)) + .11}
            else:
                q = {"crouch": float(a.spec.get("crouch", 0))}
            if q:
                add.append(dict(q, t=tw, auto=True))
            k += 1
            t = tw + gap * r.uniform(.85, 1.15)
        for e in add:
            e.pop("_base", None)
        a.ev = sorted(a.ev + add, key=lambda e: e["t"])


def life(s):
    """background life for a shot that has none of its own: birds far off outdoors, dust in the light indoors.
    "life": false in a shot (or in the plan's setup) turns it off."""
    if not s.get("life", PLAN_LIFE[0]) or s.get("fx"):
        return []
    c = s["cam_"].at(s["t0"])
    pos, tgt = c[:3], c[3:6]
    f = (tgt - pos) * [1, 0, 1]
    f = f / max(1e-6, np.linalg.norm(f))
    look = s.get("look", "day")
    if (look in OUTSIDE or LK.LOOKS[look].get("birds")) and s["set"] not in ("seabed", "room", "workshop", "tent"):
        d = 55.0
        on = pos + f * d + [0, .30 * d + 6, 0]
        side = np.array([-f[2], f[0]])
        return [dict(kind="birds", on=[round(float(v), 2) for v in on], way=[float(side[0]), float(side[1])], n=6)]
    if look in ("indoor", "shop", "tent"):
        return [dict(kind="motes", on=[round(float(v), 2) for v in (tgt * [1, 0, 1] + [0, 1.6, 0])], size=[5, 2.4, 5], n=120)]
    return []


PLAN_LIFE = [True]


def extras(folder):
    """reads places.py: PLACES = {name: function} and optionally PROPS = {name: function} for things people hold"""
    p = f"{folder}/places.py"
    if not os.path.exists(p):
        return {}
    import importlib.util
    if os.path.abspath(folder) not in sys.path:                    # places.py may import modules that lie next to it
        sys.path.append(os.path.abspath(folder))
    sp = importlib.util.spec_from_file_location("places_" + hashlib.md5(p.encode()).hexdigest()[:6], p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    PU.PROPS.update(getattr(m, "PROPS", {}))
    return getattr(m, "PLACES", {})


def _ready(folders):
    """worker processes need the same extra hand props"""
    for f in folders:
        extras(f)


def timeline(S):
    """adds start and end seconds to every shot"""
    clock = Clock(S["script"], S["words"])
    shots = [dict(s) for s in S["plan"]["shots"]]
    end = S["words"][-1]["e"] + S["plan"].get("tail", .30)
    for i, s in enumerate(shots):
        s["index"] = i
        s["t0"] = 0.0 if i == 0 else clock.at(s["at"], 0) + s.get("lead", 0)
    for i, s in enumerate(shots):
        s["t1"] = shots[i + 1]["t0"] if i + 1 < len(shots) else end
        if s["t1"] - s["t0"] < .2:
            raise SystemExit(f"shot {s['id']} is shorter than 0.2 s; check its cue")
        s["in"] = s.get("in", "cut") if i else "cut"
        if s["in"] == "travel" and shots[i - 1]["set"] != s["set"]:
            raise SystemExit(f"shot {s['id']}: the camera can only travel inside one place")
    return clock, shots, end


def compile_short(folder, only=None, quick=False, log=print, watch=False):
    """only = list of frame numbers for stills. Returns the job folder.
    watch=True: nothing is drawn; returns (frames, plates, shots, {id of a figure: (design, state, scale)}) for tools/motion.py"""
    S = load_short(folder)
    clock, shots, end = timeline(S)
    PLAN_LIFE[0] = S["plan"].get("setup", {}).get("life", True)
    n = int(math.ceil(end * FPS))
    out = f"{folder}/job"
    os.makedirs(out, exist_ok=True)
    os.makedirs(out + "/spr", exist_ok=True)                      # finished drawings are kept and reused
    src = hashlib.md5(b"".join(open(m.__file__, "rb").read() for m in (PU, FX, FL, FL.WA, WR_, AN_, *PU.LAYERS))
                      + b"".join(open(f, "rb").read() for f in sorted({q.__code__.co_filename for q in PU.PROPS.values() if hasattr(q, "__code__")}) if os.path.exists(f))).hexdigest()
    import sets as ST
    lib = os.path.dirname(os.path.abspath(T.__file__))
    mark = hashlib.md5(b"".join(open(os.path.join(lib, m), "rb").read() for m in ST.painters(lib))).hexdigest()
    mark += LK.STYLE
    old = out + "/tex/made_by.txt"                                # painted surfaces are kept until the code that paints them changes
    if os.path.isdir(out + "/tex") and not os.environ.get("KEEP_TEX") and (not os.path.exists(old) or open(old).read() != mark):      # KEEP_TEX=1: quick looks keep the finished surfaces
        shutil.rmtree(out + "/tex")
    os.makedirs(out + "/tex", exist_ok=True)
    open(old, "w").write(mark)
    LK.WANT = {s.get("look", "day") for s in shots}
    spots = {}
    LAMPS = {}
    for name in dict.fromkeys(s["set"] for s in shots):
        info, sc = ST.kept(name, out + "/scene", out + "/tex", S["sets"], S["plan"].get("setup", {}).get(name), folder + "/out/places", [f for f in (channel(folder), folder) if f],
                           want={s.get("look", "day") for s in shots if s["set"] == name})
        spots[name] = sc.spots
        LAMPS[name] = getattr(sc, "lamps", [])
        for s in shots:
            if s["set"] == name and "sky_" + s.get("look", "day") not in sc.mats:
                raise SystemExit(f"place '{name}' has no '{s.get('look', 'day')}' sky")
            for k in list(s.get("nodes", {})) + s.get("hide", []):
                if s["set"] == name and k not in sc.nodes:
                    raise SystemExit(f"shot {s['id']}: '{name}' has no moving part called '{k}' (it has: {', '.join(sc.nodes)})")
        s0 = sc.nodes
        for s in shots:
            if s["set"] == name:
                s["node0"], s["room"], s["mats0"], s["land_"] = s0, sc.room, sc.mats, landing(sc)
    T.get(out + "/tex", "blob", T.blob)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "bangers.woff2"), out + "/caption.woff2")
    for s in shots:
        s["actors"] = [Actor(c, s, clock, spots[s["set"]], S["cast"]) for c in s.get("cast", [])]
        listen(s, clock)
        fidget(s, clock, S["plan"].get("setup", {}).get("fidget", True))
        if s.get("same_cam"):                                     # the camera of the shot before runs on unbroken: for years or seasons that melt into each other
            s["cam_"] = shots[s["index"] - 1]["cam_"].more(s)
        else:
            s["cam_"] = Cam(s.get("cam", {}), s, clock, s["actors"], spots[s["set"]])
        for f in s.get("fx", []):                                 # effects of a movement are measured from the ground of the place
            if f.pop("land", None) and s["land_"]:
                f["on"] = [f["on"][0], f["on"][1] + float(s["land_"](f["on"][0], f["on"][2])), f["on"][2]]
        s["fx_"] = [FX.make(f, s, clock) for f in s.get("fx", []) + life(s)]
        s["cards_"] = [dict(c, t0=clock.at(c.get("at", 0), s["t0"]), t1=clock.at(c["until"], s["t0"]) if "until" in c else 1e9) for c in s.get("cards", [])]
    for s, nx in zip(shots, shots[1:]):                            # a sign folds away before a travelling camera can cut it in half
        for q in s["cards_"]:
            if nx["in"] == "travel" and "until" not in q:
                q["t1"] = nx["t0"]
    for s in shots:
        s["flames_"] = [dict({"look": s["look"]} if q["kind"] == "engine" else {}, **q, t0=clock.at(q.get("at", -99), s["t0"]), t1=clock.at(q["until"], s["t0"]) if "until" in q else 1e9) for q in s.get("flames", [])]
        s["lights_"] = [dict(q, t0=clock.at(q.get("at", -99), s["t0"]), t1=clock.at(q["until"], s["t0"]) if "until" in q else 1e9) for q in s.get("lights", [])]
        keys = s.get("key", [])
        s["key_"] = [dict(q, t0=clock.at(q.get("at", -99), s["t0"])) for q in (keys if isinstance(keys, list) else [keys])]
    plates, frames, paint, fxb, fxn = [], [], {}, [], 0
    lane, caps = captions(S["words"], n)

    def nodes_at(s, t):
        o = {}
        for k, keys in s.get("nodes", {}).items():
            b = s["node0"][k]
            cur = np.r_[b["at"], b["rot"], b.get("scale", (1, 1, 1))].astype(float)
            for q in keys:
                ta, d = clock.at(q.get("at", 0), s["t0"]), q.get("dur", 0)
                if t < ta:
                    continue
                nx = np.r_[q.get("pos", cur[:3]), q.get("rot", cur[3:6]), np.broadcast_to(np.asarray(q.get("scale", cur[6:9]), float), 3)].astype(float)
                kf = 1.0 if d <= 0 else min(1, (t - ta) / d)
                E_ = {"smooth": smooth, "inout": smooth, "linear": lambda x: x, "in": lambda x: x ** 2.2, "out": lambda x: 1 - (1 - x) ** 2.2, "back": back}
                if q.get("ease", "smooth") not in E_:
                    raise SystemExit(f"shot {s['id']}: no ease called {q['ease']}; there are: {', '.join(E_)}")
                kf = E_[q.get("ease", "smooth")](kf)
                cur = lerp(cur, nx, kf)
                if "swing" in q:                                  # there and back for ever: [[x, y, z degrees], [when each one leads, 0..1], seconds]
                    amp, ph, per = q["swing"]
                    cur[3:6] += [a_ * math.sin((( t - ta) / per + h_) * 2 * math.pi) for a_, h_ in zip(amp, ph)]
                if "spin" in q:                                   # degrees per second on x, y, z
                    cur[3:6] += np.array(q["spin"], float) * (t - ta)
                if "bob" in q:                                    # [height m, tilt deg, seconds per swing]
                    a, b2, per = q["bob"]
                    cur[1] += a * math.sin(t * 2 * math.pi / per)
                    cur[5] += b2 * math.sin(t * 2 * math.pi / per * .8 + 1)
                    cur[3] += b2 * .6 * math.sin(t * 2 * math.pi / per * .63)
            o[k] = [round(float(v), 4) for v in (cur if np.abs(cur[6:9] - 1).max() > 1e-6 or b.get("scale", [1, 1, 1]) != [1, 1, 1] else cur[:6])]
        return o

    def paint_at(s, t):
        """"paint": {"grass": [{"at": "L5", "dur": 2, "color": "#c9a94a"}]}: a material changes colour while the picture runs (seasons, frost, wet, dry)"""
        o = {}
        for k, keys in s.get("paint", {}).items():
            if k not in s["mats0"]:
                raise SystemExit(f"shot {s['id']}: '{s['set']}' has no material called '{k}'")
            c = np.array(PU._rgb(s["mats0"][k]["color"]), float)
            for q in keys:
                ta, d = clock.at(q.get("at", 0), s["t0"]), q.get("dur", 0)
                if t >= ta:
                    c = lerp(c, PU._rgb(q["color"]), 1.0 if d <= 0 else smooth((t - ta) / d))
            o[k] = "#%02x%02x%02x" % tuple(int(round(min(255, max(0, v)))) for v in c)
        return o

    def on_node(s, t, name, p):
        """world position of a point that belongs to a moving part"""
        N, p = nodes_at(s, t), np.r_[np.asarray(p, float), 1.0]
        while name:
            if name not in s["node0"]:
                raise SystemExit(f"shot {s['id']}: nothing called {name} to hold")
            b = s["node0"][name]
            v = N.get(name) or [*b["at"], *b["rot"]]
            p, name = trs(v[:3], v[3:6], v[6:9] if len(v) > 6 else b.get("scale", 1.0)) @ p, b.get("parent")
        return p[:3]

    for s in shots:                                               # a camera that rides beside a vehicle
        if s.get("follow"):
            s["cam_"].track = follower(s, lambda t, s=s: nodes_at(s, t))

    def grips(a, s, t, st, q, cam, yaw, tilt, sc, roll=0.0):
        """"grip": [[node, [x, y, z]] or null for the hand on our right, the same for the left one]: hands stay on a moving handle"""
        ev, was, t0, soon = a.spec.get("grip"), None, a.t0, .27
        if ev or any(e.get("grip") for e in a.ev):
            st["one_rule"] = 1
        for e in a.ev:
            if "grip" in e and t >= e["t"]:
                was, ev, t0, soon = ev, e["grip"], e["t"], e.get("grip_in", .27)      # grip_in: seconds the hands take to reach it
        none = [None, None]
        ev, was = ev or none, (was or none) if t0 > a.t0 else (ev or none)
        k = smooth((t - t0) / soon) if t0 > a.t0 else 1.0
        if not any(ev) and (not any(was) or k >= 1):
            return
        R_ = trs(q, (tilt, yaw, roll))[:3]
        m = st.get("flip", 1)

        def seen(h):
            if h is None:
                return None
            w = on_node(s, t, *h)                                 # where the eye sees the handle, on the plane the person is drawn on
            v, n = w - cam, R_[:, 2]
            w = cam + v * float((q - cam) @ n) / float(v @ n)
            return np.array([float((w - q) @ R_[:, 0]) / sc * m, float((w - q) @ R_[:, 1]) / sc])
        A_, B_ = [seen(h) for h in was], [seen(h) for h in ev]
        o, wt_ = [], []
        for x, y in zip(A_, B_):                                  # taking hold, letting go and changing from one handle to another all take a quarter of a second
            o.append(None if x is None and y is None else (y if x is None else x if y is None else x + (y - x) * k).round(4).tolist())
            wt_.append(round(1.0 if x is not None and y is not None else k if y is not None else 1 - k if x is not None else 0.0, 3))
        st["grip"], st["grip_w"] = o, wt_

        def pull(G):                                              # the body goes with the hands
            g_ = [h for h in G if h is not None]
            return (.30 * sum(h[0] for h in g_) / len(g_), max(0, min(.4, .7 * (1.02 - sum(h[1] for h in g_) / len(g_))))) if g_ else (0.0, 0.0)
        (la, ca), (lb, cb) = pull(A_), pull(B_)
        st["lean"] = st.get("lean", 0) + la + (lb - la) * k
        if not st.get("sit"):
            st["crouch"] = st.get("crouch", 0) + ca + (cb - ca) * k

    def pegs(a, s, t, st, q, cam, yaw, tilt, sc, roll=0.0):
        """"pegs": [[node, [x, y, z]] or null, the same for the other leg]: feet stay on footrests or a floor that moves, knees bend to the front; null = that leg is not drawn"""
        ev = a.spec.get("pegs")
        if not ev:
            return
        R_ = trs(q, (tilt, yaw, roll))[:3]
        o, m, n = [], st.get("flip", 1), R_[:, 2]
        for h in ev:
            if h is None:
                o.append(None)
                continue
            v = on_node(s, t, *h) - cam
            w = cam + v * float((q - cam) @ n) / float(v @ n)
            o.append([round(float((w - q) @ R_[:, 0]) / sc * m, 4), round(float((w - q) @ R_[:, 1]) / sc, 4)])
        st["feet"] = o
        fr = getattr(a, "frame", None)
        if fr:
            x = fr(t)[:3, 0]
            x = float(x @ R_[:, 0]) / float(np.linalg.norm(x)) * m    # how much of the vehicle's nose points to our right
            if abs(x) > .30:
                g = 1 if x > 0 else -1
                st["knee"], st["toe"] = (g, g), (g, g)

    figs_ref = []
    for s in shots:
        for a in s["actors"]:
            if "ride" in a.spec:
                if a.spec["ride"] not in s["node0"]:
                    raise SystemExit(f"shot {s['id']}: nothing called {a.spec['ride']} to ride on")

                def frame(t, s=s, k=a.spec["ride"]):
                    """the moving part's own space at time t, parents included: a rider goes with every turn, roll and dive"""
                    N, M = nodes_at(s, t), np.eye(4)
                    while k:
                        b = s["node0"][k]
                        v = N.get(k) or [*b["at"], *b["rot"]]
                        M, k = trs(v[:3], v[3:6], v[6:9] if len(v) > 6 else b.get("scale", 1.0)) @ M, b.get("parent")
                    return M
                a.frame = frame
                a.carry = lambda t, f=frame, p0=a.p0.copy(): (f(t) @ np.r_[p0, 1.0])[:3] - p0

    def plate(s, t, cam, also=None):
        """also = (other shot, share) while the camera travels"""
        nonlocal fxn
        c = cam
        pos, tgt, fov = np.array(c[:3]), np.array(c[3:6]), float(c[6])
        tf = math.tan(math.radians(fov) / 2)
        P = dict(set=s["set"], look=s.get("look", "day"), cam=[round(float(v), 4) for v in c[:8]], nodes=nodes_at(s, t), mat=paint_at(s, t), hide=s.get("hide", []), figs=[], fx=[], t=round(t, 3))
        if s.get("shade"):
            P["shade"] = s["shade"]                              # a fixed shadow area (metres), so that no shadow switches on while the camera pulls back
        people, cards, fxs = [(a, s) for a in s["actors"]], [(q, s) for q in s["cards_"]], list(s["fx_"])
        if also:
            o, k = also
            mine = {a.spec["who"]: a for a, _ in people}
            for a in o["actors"]:
                if a.spec["who"] in mine:
                    if k < .5:
                        people = [(x, y) for x, y in people if x is not mine[a.spec["who"]]] + [(a, o)]
                else:
                    people.append((a, o))
            cards += [(q, o) for q in o["cards_"]]
            fxs += o["fx_"]
            P["nodes"] = {**nodes_at(o, t), **P["nodes"]} if k >= .5 else {**P["nodes"], **nodes_at(o, t)}
            P["hide"] = s.get("hide", []) if k >= .5 else o.get("hide", [])
            P["mat"] = {**paint_at(o, t), **P["mat"]} if k >= .5 else {**P["mat"], **paint_at(o, t)}
        fw = (tgt - pos) / np.linalg.norm(tgt - pos)
        rt = np.cross(fw, [0, 1, 0])
        rt /= np.linalg.norm(rt)
        up = np.cross(rt, fw)
        foc = None
        lk = LK.LOOKS[P["look"]]
        sun, sunc, shade_, pk, ps = np.array(LK.sun_dir(lk)), lk["sunc"], lk.get("pshade", "#8f93dc"), *lk.get("people", (.22, .30))
        fire_ = next((q for q in reversed(s["key_"]) if t >= q["t0"]), None)
        if fire_ and fire_.get("color"):                              # a fire or a lamp takes over from the sun
            fl = 1 + fire_.get("flicker", .10) * (PU._n(3, t, 9.0) * .7 + PU._n(8, t, 17.0) * .3)
            v = np.array(fire_["from"], float) - tgt
            sun, sunc, pk, ps = v / np.linalg.norm(v), fire_["color"], fire_.get("people", .85), fire_.get("dark", .62)
            power = fire_.get("k", 1.0) * lk["key"] * fl
            if "fade" in fire_:
                power *= max(fire_.get("rest", .15), 1 - (t - fire_["t0"]) / fire_["fade"])
            P["key"] = [*(round(float(q), 4) for q in sun), sunc, round(float(power), 3), round(float(fire_.get("fill", 1.0)), 3)]
            shade_ = fire_.get("shade", shade_)
        P["lights"] = []
        for q in s["lights_"]:
            if q["t0"] <= t < q["t1"]:
                fl = 1 + q.get("flicker", 0) * (PU._n(5, t, 8.0) * .7 + PU._n(9, t, 15.0) * .3)
                P["lights"].append([*(float(v) for v in q["on"]), q.get("color", "#ffc27a"), round(q.get("k", 8) * fl, 3), q.get("range", 14)])
        for q in LAMPS.get(s["set"], []):                         # the place's own lamps, lit in dark looks
            if P["look"] in q["looks"]:
                P["lights"].append([*q["at"], q["color"], q["k"], q["range"]])
        P["lights"] = sorted(P["lights"], key=lambda l: float(np.linalg.norm(np.array(l[:3]) - tgt)))[:6]
        for a, sh_ in people:
            a.cam_now = (pos, rt, up)
            q, st = a.state(t)
            if a.spec.get("dangle") and st.get("sit", 0) > 0:             # sits on a bench: "dangle" = metres from the standing point down to the feet, "feet_x" = half the distance between them
                st["feet"] = [(round(x_ * a.spec.get("feet_x", .12), 4), round(-float(a.spec["dangle"]) * st["sit"], 4)) for x_ in (1, -1)]
            v = sun if not fire_ or not fire_.get("color") else np.array(fire_["from"], float) - (q + [0, 1, 0])
            near = min(P["lights"], key=lambda l: np.linalg.norm(np.array(l[:3]) - q - [0, 1, 0]), default=None)
            c_, k_, s_ = sunc, pk, ps
            if near is not None and near[4] / (np.linalg.norm(np.array(near[:3]) - q - [0, 1, 0]) ** 2 + .5) > .5:
                v, c_, k_, s_ = np.array(near[:3]) - q - [0, 1, 0], near[3], .8, .5
            ang = round(math.atan2(float(v @ up), float(v @ rt)) / (math.pi / 8)) * math.pi / 8
            fx_ = -1 if st.get("flip", 1) < 0 and False else 1
            fk = (sh_.get("id"), id(a))
            if fk not in FACE_:                                       # judged once, at the middle of the shot, so the shade never jumps while the camera moves
                tm = (sh_["t0"] + sh_["t1"]) / 2
                cm = sh_["cam_"].at(tm)
                fm = np.array(cm[3:6]) - np.array(cm[:3])
                fm /= np.linalg.norm(fm)
                toward = -float(v @ fm) / (float(np.linalg.norm(v)) + 1e-9)   # 1: the light comes from behind the camera, -1: from behind the person
                FACE_[fk] = round(.2 + .8 * ((1 - toward) / 2) ** .8, 1)
            face_ = FACE_[fk]
            st["light"] = dict(c=c_, dir=[round(math.cos(ang) * fx_, 3), round(math.sin(ang), 3)], k=round(k_, 1), shade=shade_, s=round(s_, 1), step=int(LK.INK), face=face_)
            sc = a.spec.get("scale", 1.0)
            v = q + [0, .95 * sc, 0] - pos
            z = float(v @ fw)
            if z < .25 or abs(float(v @ rt)) > z * tf * ASPECT + 1.3 * sc or abs(float(v @ up)) > z * tf + 1.5 * sc:
                continue
            ppm = min(H / (2 * z * tf) * 1.12 * sc, 760)
            ppm = round(max(28, 28 * 1.18 ** math.ceil(math.log(max(ppm, 28) / 28, 1.18))), 1)
            roll, rider = 0.0, getattr(a, "frame", None) if a.d.get("kind") not in PU.SOLID else None
            base_ = np.eye(3)
            if rider:                                             # the drawing turns to the eye round the vehicle's own upright, so it stays in the seat through a dive or a roll
                base_ = rider(t)[:3, :3]
                base_ = base_ / np.linalg.norm(base_, axis=0)
                if a.spec.get("upright"):                         # "upright": 0..1 = how much somebody straightens up against a leaning floor
                    ax_ = np.cross(base_[:, 1], [0, 1, 0])
                    n_ = float(np.linalg.norm(ax_))
                    if n_ > 1e-6:
                        g_, K_ = math.asin(min(1.0, n_)) * a.spec["upright"], np.cross(np.eye(3), ax_ / n_)
                        base_ = (np.eye(3) + math.sin(g_) * K_ + (1 - math.cos(g_)) * K_ @ K_) @ base_
            v_ = base_.T @ (pos - q)
            yaw = math.degrees(math.atan2(v_[0], v_[2])) + a.spec.get("turn", 0)
            el = math.degrees(math.atan2(v_[1] - 1, math.hypot(v_[0], v_[2])))
            tilt = round(-max(-20, min(26, el * .55)), 2)
            if rider:
                R3 = base_ @ trs((0, 0, 0), (tilt, yaw, 0))[:3, :3]                    # back to turns about y, x, z
                tilt = math.degrees(math.asin(max(-1.0, min(1.0, -R3[1, 2]))))
                yaw, roll = math.degrees(math.atan2(R3[0, 2], R3[2, 2])), math.degrees(math.atan2(R3[1, 0], R3[1, 1]))
            grips(a, s, t, st, np.array(q, float), pos, yaw, tilt, sc, roll)
            pegs(a, s, t, st, np.array(q, float), pos, yaw, tilt, sc, roll)
            if "reach" in st or "reach_end" in st:                                     # hands of a keyed movement that hold something of the world
                ACT.aim(a.d, st, np.array(q, float), pos, trs(q, (tilt, yaw, roll))[:3, :3], sc, lambda n_, p_: on_node(sh_, t, n_, p_))
            if a.spec.get("toward"):                              # the drawing stands this many metres nearer to the eye and looks the same: a near leg passes in front of the machine
                k_ = 1 - a.spec["toward"] / max(float(np.linalg.norm(pos - q)), .5)
                q, sc = pos + (q - pos) * k_, sc * k_
            tint = _mul(LK.LOOKS[P["look"]]["figure"], a.spec.get("lit", 1.0))
            f = dict(x=round(float(q[0]), 4), y=round(float(q[1]), 4), z=round(float(q[2]), 4), yaw=round(yaw, 2), tilt=round(tilt, 2), roll=round(roll, 2), tint=tint, sh=0 if a.spec.get("no_shadow") else sc)
            key = hashlib.md5(json.dumps([a.d, st, src], sort_keys=True).encode()).hexdigest()[:16]
            f["img"] = f"{a.spec['who'].replace('~', '_')}_{key}_{int(ppm)}.png"
            figs_ref.append((f, (a.d, st), ppm, sc))
            P["figs"].append(f)
            names = s.get("cam", {}).get("on")
            if foc is None or a.spec["who"] == names:
                foc = z
        for q in s["flames_"]:
            if q["t0"] <= t < q["t1"]:
                for pic, f in FL.put(q, t, pos, LK.STYLE):
                    f_ = "flame_" + hashlib.md5(json.dumps([pic, src], sort_keys=True).encode()).hexdigest()[:16] + ".png"
                    paint[f_] = (f"{out}/spr/{f_}", "flame", pic, None, 0)
                    P["figs"].append(dict(img=f_, tint="#ffffff", sh=0, tilt=0, **f))
        for q, sh in cards:
            if not q["t0"] <= t < q["t1"]:
                continue
            txt = q["text"]
            if "count" in q:
                a, b = q["count"][:2]
                k = smooth((t - q["t0"] - .1) / q.get("count_dur", 1.5))
                v = int(a * (b / a) ** k) if q.get("log") and a > 0 else int(a + (b - a) * k)
                txt = txt.replace("#", f"{v:,}")
            pop = back((t - q["t0"]) * FPS / 8) if q.get("pop", True) else 1.0
            leave = min(1, max(0, (q["t1"] - t) * FPS / 4))
            k = max(.01, pop * leave)
            card = dict(text=txt, style=q.get("style", "board"), color=q.get("color", "#c5432d"), ink=q.get("ink", "#fff6df"), sub=q.get("sub"))
            f_ = "card_" + hashlib.md5(json.dumps([card, src], sort_keys=True).encode()).hexdigest()[:16] + ".png"
            paint[f_] = (f"{out}/spr/{f_}", "card", card, None, 0)
            at = np.array(q["on"], float)
            w = q.get("w", 2.0)
            ratio = FX.card_ratio(**card)
            yaw = math.degrees(math.atan2(pos[0] - at[0], pos[2] - at[2])) if q.get("face", True) else q.get("yaw", 0)
            P["figs"].append(dict(img=f_, x=float(at[0]), y=float(at[1]), z=float(at[2]), ox=-w * k / 2, oy=0.0, w=w * k, h=w * k * ratio, yaw=round(yaw, 2), tilt=0, tint="#ffffff", sh=0))
        for f in fxs:
            for g in f(t):
                a = np.asarray(g.pop("pts"), "<f4").reshape(-1, 5)
                a = a[a[:, 3] > 1e-4]
                if not len(a):
                    continue
                g.update(n=len(a), off=fxn)
                fxn += a.size
                fxb.append(a.tobytes())
                P["fx"].append(g)
        d = float(c[8])
        P["focus"] = round(s.get("focus", foc if foc is not None and foc < d * 1.6 else d), 3)
        size = d * 2 * math.tan(math.radians(34) / 2)
        P["blur"] = round(s.get("blur", .56 * float(np.clip(1.02 - size * .062, .24, .88)) if not quick else 0), 3)   # the background goes soft as in the measured Shorts; people stay sharp
        P["glare"] = [round(q, 4) for q in LK.glare({**LK.LOOKS[P["look"]], **({"glare": s["glare"]} if "glare" in s else {})}, P["cam"][:3], P["cam"][3:6])]
        plates.append(P)
        return len(plates) - 1

    def view(t, tc=None):
        """what the frame at time t shows: [(shot, camera, travel-with)] with weights; tc = time the camera is taken at (motion blur)"""
        tc = t if tc is None else tc
        cur = next(i for i in range(len(shots) - 1, -1, -1) if t >= shots[i]["t0"] - 1e-6)
        for i in (cur, cur + 1):                                  # a join is centred on the cue
            if i == 0 or i >= len(shots):
                continue
            s, p = shots[i], shots[i - 1]
            if s["in"] == "blend":
                d = s.get("blend", 14) / FPS
            elif s["in"] in ("travel", "whip"):
                d = s.get(s["in"], 1.35 if s["in"] == "travel" else .40)
            else:
                continue
            k = (t - (s["t0"] - d / 2)) / d
            kc = (tc - (s["t0"] - d / 2)) / d
            if 0 < k < 1:
                if s["in"] == "blend":
                    w = round(min(1, max(0, k)), 4)
                    return [(p, p["cam_"].at(tc), None, round(1 - w, 4)), (s, s["cam_"].at(tc), None, w)]
                kc = min(1, max(0, kc))
                if s["in"] == "whip":                             # the old view swings away, the new one swings in from the other side
                    a = s.get("whip_deg", 70) * (1 if s.get("whip_dir", "right") == "right" else -1)
                    q, u = (p, -a * (kc / .5) ** 2.4) if kc < .5 else (s, a * (1 - (kc - .5) / .5) ** 2.4)
                    c = np.array(q["cam_"].at(tc), float)
                    th = math.radians(u)
                    v = c[3:6] - c[:3]
                    c[3:6] = c[:3] + [v[0] * math.cos(th) - v[2] * math.sin(th), v[1], v[0] * math.sin(th) + v[2] * math.cos(th)]
                    c[7] = c[7] + u * .08
                    return [(q, c, None, 1)]
                e = smooth(kc)
                c = lerp(p["cam_"].at(tc), s["cam_"].at(tc), e)
                c[1] += s.get("lift", 0) * math.sin(math.pi * e)
                return [(s, c, (p, smooth(k)), 1)]
        s = shots[cur]
        return [(s, s["cam_"].at(tc), None, 1)]

    def speed(a, b):
        """how far the picture slides between two cameras, as a share of the picture width"""
        fa, fb = np.array(a[3:6]) - np.array(a[:3]), np.array(b[3:6]) - np.array(b[:3])
        ang = math.acos(float(np.clip(fa @ fb / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-9), -1, 1)))
        far = max(float(np.linalg.norm(fa)), .5)
        mv = float(np.linalg.norm(np.array(a[:3]) - np.array(b[:3]))) / far
        return (ang + mv) / max(math.radians(float(a[6])) * 9 / 16, .05) + abs(float(a[7]) - float(b[7])) / 40

    blur_on = S["plan"].get("setup", {}).get("motion_blur", True) and not quick and not watch
    want = range(n) if only is None else only
    for f in want:
        t = f / FPS
        base = view(t)
        sp = max(speed(c, view(t, t + 1 / FPS)[j][1]) for j, (_, c, _, _) in enumerate(base)) if blur_on and len(view(t, t + 1 / FPS)) == len(base) else 0
        m = 1 if sp < .05 else 3 if sp < .09 else min(11, 5 + 2 * int((sp - .07) / .05))     # faster moves get more samples, so the smear is smooth, never a row of copies               # a fast camera smears a little: the shutter is open about a quarter of a frame
        done = []
        for i in range(m):
            tc = t + ((i + .5) / m - .5) * .28 / FPS if m > 1 else t
            for s, c, also, w in (view(t, tc) if m > 1 else base):
                done.append([plate(s, t, c, also), round(w / m, 5)])
        frames.append(dict(p=done, cap=lane[f]))
    if watch:
        return frames, plates, shots, {id(f): (*a_, sc) for f, a_, _, sc in figs_ref}
    # figure sizes, then paint every picture on all cores
    uniq = {}
    for f, args, ppm, sc in figs_ref:
        uniq.setdefault(f["img"], (args, ppm))
    with ProcessPoolExecutor(workers(), initializer=_ready, initargs=([f for f in (channel(folder), folder) if f],)) as ex:
        keys = list(uniq)
        boxes = dict(zip(keys, ex.map(_box, [uniq[k][0] for k in keys], chunksize=8)))
        for f, _, ppm, sc in figs_ref:
            b = boxes[f["img"]]
            f.update(ox=round(b[0] * sc, 4), oy=round(b[1] * sc, 4), w=round((b[2] - b[0]) * sc, 4), h=round((b[3] - b[1]) * sc, 4))
        jobs = [(f"{out}/spr/{k}", "fig", *uniq[k][0], uniq[k][1]) for k in keys] + list(paint.values())
        done = 0
        for _ in ex.map(_paint, jobs, chunksize=4):
            done += 1
            if done % 500 == 0:
                log(f"  drawn {done}/{len(jobs)}", flush=True) if log is print else log(f"  drawn {done}/{len(jobs)}")
    if only is None:                                              # a full compile clears drawings no frame uses any more
        used = set(keys) | set(paint)
        for f in os.listdir(out + "/spr"):
            if f not in used:
                os.remove(f"{out}/spr/{f}")
    open(out + "/fx.bin", "wb").write(b"".join(fxb) or b"\0" * 20)
    L = {}
    for k, v in LK.LOOKS.items():
        v["grade"].setdefault("lift", .09)                         # a Short's own looks get the measured blue-violet darks too
        v.setdefault("rays", .5)
        L[k] = {**v, "sundir": [round(q, 5) for q in LK.sun_dir(v)], "bounce": _mix(v["shade"], "#d8a878", .45), "lamps": LK.LAMPS.get(k, 0)}
    job = dict(style=LK.STYLE, fps=FPS, w=W, h=H, sets=list(spots), looks=L, plates=plates, frames=frames, caption=dict(size=72, baseline=1290, ascent=.90, outline=6),
               shots=[dict(id=s["id"], t0=round(s["t0"], 3), t1=round(s["t1"], 3), join=s["in"]) for s in shots], only=None if only is None else list(only))
    dump(job, out + "/job.json")
    dump([dict(f=a, text=b) for a, b in caps], out + "/captions.json")
    log(f"compiled {len(frames)} frames, {len(plates)} plates, {len(jobs)} drawings, {end:.2f} s")
    return out


def _mul(h, k):
    if not isinstance(k, (int, float)):
        c = PU._rgb(k)
        return "#%02x%02x%02x" % tuple(int(a * b / 255) for a, b in zip(PU._rgb(h), c))
    return "#%02x%02x%02x" % tuple(int(min(255, v * k)) for v in PU._rgb(h))


def _mix(a, b, k):
    return PU.mixc(a, b, k)
