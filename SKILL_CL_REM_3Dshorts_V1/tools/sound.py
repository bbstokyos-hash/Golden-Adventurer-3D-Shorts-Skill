"""Sound for a Short: effects and music made by code, mixed with the voice to the measured loudness.

  python sound.py SHORT        writes SHORT/out/mix.wav, SHORT/out/sound.json and, if the picture exists, SHORT/out/final.mp4

Effects come by themselves from the shot plan: camera travels, moves and whips stay silent (setup "move_whooshes": true gives them a whoosh), signs a pop, counters ticks, every effect its own noise,
and every place a quiet background. In a shot, "sfx": [{"kind": "bleat", "at": "L2:14", "gain": -6}] adds one and
"mute_auto": true removes the automatic ones. In the plan,
"music": {"mood": "curious|bright|tense|sly", "bpm": 129, "energy": [["L1", .9], ["L14", .2], ...]} shapes the score.
"""
import json
import os
import re
import subprocess
import sys
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
import compile as C                                              # noqa: E402
import synth as Y                                                # noqa: E402

SR = Y.SR
db = lambda x: 10 * np.log10(np.mean(np.square(x)) + 1e-12)
amp = lambda d: 10 ** (d / 20)
TARGETS = os.path.join(ROOT, "targets.json")
WHOOSH_PER_S = .17                                                # between the two measured sets (0.14 and 0.19)
SWELL = 3.0                                                      # dB between energy 0 and 1


def events(plan, clock, shots, end):
    """(time, kind, seconds, gain dB, pan) for everything that makes a noise"""
    MOVE_WHOOSH = bool(plan.get("setup", {}).get("move_whooshes"))
    E = []
    add = lambda t, k, d=None, g=0.0, p=0.0: E.append([max(0.0, float(t)), k, d, float(g), float(p)]) if t < end - .03 else None
    last = {}
    for i, s in enumerate(shots):
        t0, t1 = s["t0"], s["t1"]
        side = .35 if i % 2 else -.35
        if not s.get("mute_auto"):
            if s["in"] == "travel" and MOVE_WHOOSH:                 # camera flights are silent unless the plan asks
                d = s.get("travel", 1.47)
                add(t0 - d * .34, "whoosh", min(.75, d * .55), -8, side)
            elif s["in"] == "whip" and MOVE_WHOOSH:
                add(t0 - .22, "whoosh", .42, -4, side)
            elif s["in"] == "blend" and i % 2 == 0:
                add(t0 - .4, "soft_whoosh", .8, -8, side)
            for m in (s.get("moves", []) if MOVE_WHOOSH else []):
                add(clock.at(m["at"], t0) + .15, "whoosh", .6, -10, -side)
            for c in s.get("cards", []):
                t = clock.at(c.get("at", 0), t0)
                add(t, "pop", None, -4, side * .5)
                if "count" in c:
                    d = min(c.get("count_dur", 1.5), t1 - t)
                    for k in np.linspace(0, 1, max(3, int(d * 7))):
                        add(t + .1 + d * k ** .8, "tick", None, -20 + 4 * k, .1)
                    if t + .1 + d < t1:
                        add(t + .1 + d, "ding", None, -11, .1)
            for f in s.get("fx", []):
                t = clock.at(f.get("at", 0), t0)
                a = max(t, t0)
                u = min(t1, clock.at(f["until"], t0) if "until" in f else t1)
                k, kind = f["kind"], None
                if u - a < .15:
                    continue
                if k == "burst":
                    kind = ("splash", 1.4, -3) if f.get("shape") == "drop" else ("crack", None, -3)
                elif k == "puffs":
                    if f.get("sound", True) and t >= t0 - .05:
                        kind = ("puff", None, -8)
                elif k == "blast":
                    kind = ("boom", None, 0)
                elif k in ("fill", "stream"):
                    kind = ("patter", min(u - a, 4), -14) if f.get("shape", "ball") == "ball" else ("splash", min(u - a, 2), -10)
                elif k == "heap" and t >= t0 - .05:
                    kind = ("patter", min(f.get("dur", 2), u - a), -10)
                elif k == "bubbles":
                    kind = ("bubbles", min(u - a, 3), -12)
                elif k == "rope":
                    kind = ("creak", .8, -10)
                elif k == "hero_ball":
                    kind = ("shimmer", None, -9)
                if kind and a - last.get(kind[0], -9) > .12:
                    last[kind[0]] = a
                    add(a, *kind, side * .6)
            for f in s.get("flames", []):
                if f.get("sound") is False:
                    continue
                a = max(t0, clock.at(f.get("at", -99), t0))
                u = min(t1, clock.at(f["until"], t0) if "until" in f else t1)
                if u - a < .15:
                    continue
                if f["kind"] == "blast":
                    add(a, "boom", None, 2 if f.get("h", 2) > 8 else -4)
                elif f["kind"] in ("pillar", "gas"):
                    add(a, "roar" if f["kind"] == "pillar" else "hiss", u - a + .12, f.get("gain_db", -12))
            for c in s.get("cast", []):
                for q in [c] + c.get("do", []):                   # tools ring when they land
                    w = q.get("work")
                    w = dict(kind=w) if isinstance(w, str) else w
                    if w and w["kind"] in ("swing", "dig"):
                        t = clock.at(q.get("at", 0), t0) if q is not c else t0
                        per, hit = w.get("per", 1.0 if w["kind"] == "swing" else 1.05), .70 if w["kind"] == "swing" else .22
                        t += ((hit - w.get("phase", 0)) % 1) * per
                        while t < t1:
                            add(t, "clang" if w["kind"] == "swing" else "puff", None, -9 if w["kind"] == "swing" else -14, side * .5)
                            t += per
                for d in c.get("do", []):
                    t = clock.at(d.get("at", 0), t0)
                    if d.get("act") == "strike":
                        add(t + .5, "crack", None, -2)
                    elif d.get("act") == "jump":
                        add(t + .45, "thud", None, -8)
                    elif "walk" in d:
                        for k in range(int(d.get("dur", 1.4) / (14 / 30))):
                            if t + k * 14 / 30 < t1:
                                add(t + k * 14 / 30, "step", None, -20, side * .4)
        for q in s.get("sfx", []):
            add(clock.at(q.get("at", 0), t0), q["kind"], q.get("dur"), q.get("gain", -6), q.get("pan", 0))
    # extra whooshes on plain cuts only when the plan asks for them: a whoosh on every camera move sounds busy
    if plan.get("setup", {}).get("cut_whooshes"):
        W = [e[0] for e in E if e[1] in ("whoosh", "soft_whoosh")]
        cand = [(s["t0"], i) for i, s in enumerate(shots) if i and s["in"] not in ("travel", "whip") and not s.get("mute_auto")]
        while len(W) < WHOOSH_PER_S * end and cand:
            gap = lambda t: min([abs(t - w) for w in W] or [99])
            t, i = max(cand, key=lambda c: gap(c[0]))
            cand.remove((t, i))
            if gap(t) < 2.2:
                break
            W.append(t)
            add(t - .16, "whoosh", .34, -4, .35 if i % 2 else -.35)
    return sorted(E, key=lambda e: e[0])


def lay(E, n, seed=3):
    out = np.zeros((n, 2))
    for i, (t, k, d, g, p) in enumerate(E):
        if k not in Y.SFX:
            raise SystemExit(f"no sound called {k}; there are: {', '.join(Y.SFX)}")
        r = np.random.default_rng(seed * 1000 + i)
        x = Y.SFX[k](r, d) if d else Y.SFX[k](r)
        x[-240:] *= np.linspace(1, 0, 240)
        a = int(t * SR)
        x = x[:n - a] * amp(g)
        if k in MOVING:                                           # passes by: travels across, in the direction of its pan
            q = np.clip(p + np.sign(p or 1) * np.linspace(-.7, .7, len(x)), -1, 1)
        else:
            q = p
        out[a:a + len(x), 0] += x * np.sqrt(.5 - q / 2) * 1.2
        out[a:a + len(x), 1] += x * np.sqrt(.5 + q / 2) * 1.2
    return out


MOVING = ("whoosh", "soft_whoosh", "swish")
INSIDE = ("indoor", "shop", "tent", "lamp")                       # looks that mean a room around the sound


def _ir(r, dur, pre, lo, hi):
    """a made-up room: dense noise that dies away, darker as it fades; one per ear"""
    t = np.arange(int(dur * SR)) / SR
    out = []
    for _ in range(2):
        x = Y.filt(r.normal(0, 1, len(t)), lo, hi) * np.exp(-t * 6.9 / dur)
        x = x * (1 - .6 * t / dur) + Y.filt(x, hi=1500) * .6 * t / dur
        out.append(np.r_[np.zeros(int(pre * SR)), x])
    return np.array(out).T / np.sqrt(np.sum(np.array(out) ** 2) / 2)


def room(fx, shots, n):
    """effects get the space of the place they happen in: a short slap and air outdoors, a warmer longer tail indoors"""
    from scipy.signal import fftconvolve
    r = np.random.default_rng(11)
    inside = np.zeros(n)
    for s in shots:
        if s.get("look", "day") in INSIDE or s["set"] in ("room", "workshop", "tent", "hall"):
            inside[int(s["t0"] * SR):int(s["t1"] * SR)] = 1
    inside = uniform_filter1d(inside, int(.25 * SR))[:, None]
    wet_out = np.stack([fftconvolve(fx[:, c], _ir(r, .45, .012, 300, 6000)[:, c])[:n] for c in range(2)], 1)
    wet_in = np.stack([fftconvolve(fx[:, c], _ir(r, .85, .02, 200, 5000)[:, c])[:n] for c in range(2)], 1)
    return fx + amp(-17) * wet_out * (1 - inside) + amp(-12) * wet_in * inside


def follow(x, fast, slow):
    """level in dB, rising and falling at two speeds, one value per ms"""
    h = SR // 1000
    e = np.sqrt(np.add.reduceat(x * x, np.arange(0, len(x), h)) / h + 1e-12)
    out, v = np.empty(len(e)), 0.0
    ka, kb = np.exp(-1 / fast), np.exp(-1 / slow)
    for i, q in enumerate(e):
        v = q + (v - q) * (ka if q > v else kb)
        out[i] = v
    return 20 * np.log10(out + 1e-9)


def per_sample(g, n):
    return np.interp(np.arange(n), np.arange(len(g)) * (SR // 1000), g)


def limiter(x, ceil):
    """look-ahead limiter working on the 4x oversampled peak"""
    pk = np.zeros(len(x))
    for c in range(x.shape[1]):
        u = np.abs(resample_poly(x[:, c], 4, 1))[:len(x) * 4].reshape(-1, 4).max(1)
        pk = np.maximum(pk, u)
    g = np.minimum(1, amp(ceil) / (pk + 1e-9))
    w = int(.004 * SR) | 1
    g = uniform_filter1d(minimum_filter1d(g, w * 2 + 1), w)
    return x * g[:, None]


def loudness(x):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-af", "ebur128=peak=true", "-f", "null", "-"], input=x.astype("<f4").tobytes(), capture_output=True).stderr.decode("utf8", "replace")
    s = p[p.rfind("Summary"):]
    g = lambda q: float(re.search(q + r":\s*(-?[\d.]+)", s)[1])
    return g(r"\bI"), g("LRA"), g("Peak")


BANDS = [("band_below_120hz", 20, 120), ("band_120_400hz", 120, 400), ("band_400_4000hz", 400, 4000), ("band_above_4khz", 4000, 16000)]


def bands(m):
    F = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m), 1 / SR)
    return {k: 10 * np.log10(F[(f >= a) & (f < b)].sum() / F.sum() + 1e-12) for k, a, b in BANDS}


def tone(x, gains):
    """gentle four-band tone control with smooth joins; gains in dB per band"""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    c = np.log2([60, 220, 1300, 7500])
    g = amp(np.interp(np.log2(f + 1), c, gains))
    return np.fft.irfft(np.fft.rfft(x, axis=0) * g[:, None], len(x), axis=0)


def mix(S, folder, log=print):
    if os.path.exists(folder + "/noises.py"):                       # a Short may bring sounds of its own: noises.py with install()
        sys.path.insert(0, os.path.abspath(folder))
        import noises
        noises.install()
    tg = json.load(open(TARGETS, encoding="utf8"))["sound"]
    clock, shots, end = C.timeline(S)
    n = int(np.ceil(end * C.FPS) / C.FPS * SR)
    sr, v = wavfile.read(folder + "/voice/voice.wav")
    v = v.astype(np.float64) / 32768
    v = (v.mean(1) if v.ndim > 1 else v)
    if sr != SR:
        v = resample_poly(v, SR, sr)
    v = np.pad(v, (0, max(0, n - len(v))))[:n]
    v[-int(.06 * SR):] *= np.linspace(1, 0, int(.06 * SR))
    # steady voice: quick compressor, then a slow ride
    lv = follow(v, 4, 90)
    sp = np.zeros(n, bool)
    for w in S["words"]:
        sp[int(max(0, w["s"] - .03) * SR):int((w["e"] + .03) * SR)] = True
    ref = 20 * np.log10(np.sqrt(np.mean(v[sp] ** 2)))
    v = v * amp(per_sample(-np.clip(lv - (ref - 2), 0, 18) * .34, n))
    lv = follow(v, 350, 350)
    ref = 20 * np.log10(np.sqrt(np.mean(v[sp] ** 2)))
    v = v * amp(per_sample(uniform_filter1d(np.clip(ref - lv, -4, 4) * (lv > ref - 12), 200) * .15, n))
    v *= amp(-18) / np.sqrt(np.mean(v[sp] ** 2))
    # effects and background
    E = events(S["plan"], clock, shots, end)
    fx = room(lay(E, n), shots, n) * amp(-11.7 + S["plan"].get("music", {}).get("effects_db", 0))                                    # effects level, measured against the references
    amb = np.zeros((n, 2))
    for k in dict.fromkeys(s["set"] for s in shots):
        g = np.zeros(n)
        for s in shots:
            if s["set"] == k:
                g[int(s["t0"] * SR):int(s["t1"] * SR)] = 1
        g = uniform_filter1d(g, int(.35 * SR))
        amb += Y.bed(k, n / SR, 5)[:n] * g[:, None]
    amb *= amp(-38) / (np.sqrt(np.mean(amb ** 2)) + 1e-9)
    # score
    mu = S["plan"].get("music", {})
    pts = [(clock.at(a, 0), b) for a, b in mu.get("energy", [[0, .85], [end * .45, .6], [end * .62, .35], [end * .78, .9]])]
    ts, es = np.array([p[0] for p in pts]), [p[1] for p in pts]
    energy = lambda t: es[max(0, int(np.searchsorted(ts, t + .05, "right")) - 1)]
    m = Y.music(n / SR, mu.get("bpm", 129), mu.get("mood", "curious"), int(mu.get("seed", sum(map(ord, S["script"]["title"])) % 97)), energy)
    m = np.pad(m, ((0, max(0, n - len(m))), (0, 0)))[:n]
    lm = follow(m.mean(1), 600, 600)                               # keep quiet passages from vanishing
    m = m * amp(per_sample(np.clip(np.median(lm) - lm, -4, 6) * .25, n))[:, None]
    m /= np.sqrt(np.mean(m ** 2))
    duck = per_sample(uniform_filter1d(np.where(follow(v, 8, 160) > -32, 1.0, 0.0), 60), n)
    m = m * amp(-2.5 * duck)[:, None]
    fx = fx * amp(-1.5 * duck)[:, None]
    gaps = [(a["e"] + .07, b["s"] - .05) for a, b in zip(S["words"], S["words"][1:]) if b["s"] - a["e"] > .22]
    want = tg["voice_over_music"]["target"]
    gm, eq = -27.0, np.zeros(4)
    # the whole mix swells and sinks a little with the story, so the loud moments have something to rise from
    lv = np.array([energy(t) for t in np.arange(0, n / SR, .05)])
    swell = amp(np.interp(np.arange(n) / SR, np.arange(len(lv)) * .05, uniform_filter1d((lv - lv.mean()) * SWELL, 30)))
    m, fx, amb = m * swell[:, None], fx * swell[:, None], amb * swell[:, None]
    for a, b, d in mu.get("rests", []):                          # the score holds its breath: [from, to, dB]; music and air sink, effects stay
        ta, tb = clock.at(a, 0), clock.at(b, 0)
        k = uniform_filter1d(((np.arange(n) / SR >= ta) & (np.arange(n) / SR < tb)).astype(float), int(.16 * SR))
        m, amb = m * amp(d * k)[:, None], amb * amp(d * .7 * k)[:, None]
    vv = np.repeat((v * swell)[:, None], 2, 1)
    for _ in range(16):
        x = tone(vv + fx + amb + m * amp(gm), eq)
        mono = x.mean(1)
        B = bands(mono)
        for k, (name, _, _) in enumerate(BANDS):
            eq[k] = np.clip(eq[k] + .6 * (tg[name]["target"] - B[name]), -8, 8)
        eq -= eq.mean()
        bg = tone(amb + m * amp(gm), eq).mean(1)                 # music and background only: effects in the pauses come on top
        gl = [db(bg[int(a * SR):int(b * SR)]) for a, b in gaps if b - a > .08]
        if gl:
            gm = np.clip(gm + .7 * (db(mono[sp]) - np.median(gl) - want), -34, -16)
    x = tone(vv + fx + amb + m * amp(gm), eq)
    f = int(.02 * SR)
    x[:f // 4] *= np.linspace(0, 1, f // 4)[:, None]
    x[-f:] *= np.linspace(1, 0, f)[:, None]
    g = tg["loudness"]["target"] - loudness(x)[0]
    ceil = tg["true_peak"]["target"] - .1
    for _ in range(5):
        y = limiter(x * amp(g), ceil)
        I, lra, tp = loudness(y)
        if abs(I - tg["loudness"]["target"]) < .08:
            break
        g += tg["loudness"]["target"] - I
    os.makedirs(folder + "/out", exist_ok=True)
    wavfile.write(folder + "/out/mix.wav", SR, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    info = dict(seconds=n / SR, loudness=I, loudness_range=lra, true_peak=tp, music_gain=float(gm), tone=eq.round(1).tolist(), effects=len(E), events=[[round(e[0], 2), e[1]] for e in E])
    json.dump(info, open(folder + "/out/sound.json", "w"), indent=0)
    log(f"mix: {n / SR:.2f} s, {I:.1f} LUFS, range {lra:.1f} LU, peak {tp:.1f} dBTP, {len(E)} effects, tone {eq.round(1).tolist()}")
    return folder + "/out/mix.wav"


def _aac(wav, out, limit=None):
    """encode the mix as AAC; limit (0..1) first runs a 4x oversampled limiter, because AAC can raise the true peak by several dB"""
    af = [] if limit is None else ["-af", f"aresample={SR * 4},alimiter=limit={limit:.4f}:attack=1:release=50:level=false,aresample={SR}"]
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, *af, "-c:a", "aac", "-b:a", "256k", out], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("ffmpeg: " + r.stderr[-400:])
    s = subprocess.run(["ffmpeg", "-hide_banner", "-i", out, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    s = s[s.rfind("Summary"):]
    return float(re.search(r"Peak:\s*(-?[\d.]+)", s)[1])


def encode_audio(folder, log=print):
    """AAC for the final file whose true peak stays inside the measured range; returns the .m4a path"""
    tp = json.load(open(TARGETS, encoding="utf8"))["sound"]["true_peak"]
    wav, out = folder + "/out/mix.wav", folder + "/out/mix.m4a"
    peak = _aac(wav, out)
    if peak <= tp["max"]:
        return out
    log(f"AAC raised the true peak to {peak:.1f} dBTP; limiting before encoding")
    lo, hi, best = .2, 1.0, None
    for _ in range(8):                                            # bisection on the limiter ceiling
        mid = (lo + hi) / 2
        peak = _aac(wav, out, mid)
        if peak > tp["max"] - .1:
            hi = mid
        else:
            best = mid
            if peak >= tp["target"] - .4:
                break
            lo = mid
    if best is None:
        raise SystemExit("could not bring the true peak inside the range; check out/mix.wav")
    peak = _aac(wav, out, best)
    log(f"audio: true peak {peak:.1f} dBTP after limiting at {best:.3f}")
    return out


def join(folder, log=print):
    p = folder + "/out/picture.mp4"
    if not os.path.exists(p):
        log("no picture yet; render first, then run this again")
        return None
    out = folder + "/out/final.mp4"
    a = encode_audio(folder, log)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", p, "-i", a, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-maxrate", "24M", "-bufsize", "48M", "-pix_fmt", "yuv420p", "-g", "60",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "copy", "-movflags", "+faststart", "-map_metadata", "-1", out], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("ffmpeg: " + r.stderr[-400:])
    os.remove(a)
    log(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    F = os.path.abspath(sys.argv[1])
    mix(C.load_short(F), F)
    join(F)
