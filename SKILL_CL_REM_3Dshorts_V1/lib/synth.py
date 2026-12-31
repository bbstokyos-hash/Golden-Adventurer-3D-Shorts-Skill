"""Every sound is computed here from sine waves and noise: no samples, nothing to license.

SFX[name](rng, seconds) returns a mono array at 48 kHz peaking near 1. bed(name, seconds) returns a quiet stereo background.
music(...) returns a stereo score that follows the energy of the story.
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

SR = 48000
TAU = 2 * np.pi


def T(d):
    return np.arange(int(d * SR)) / SR


def filt(x, lo=None, hi=None, order=2):
    if lo and hi:
        return sosfilt(butter(order, [lo, min(hi, SR * .45)], "band", fs=SR, output="sos"), x, axis=0)
    return sosfilt(butter(order, lo or min(hi, SR * .45), "high" if lo else "low", fs=SR, output="sos"), x, axis=0)


def env(t, a, d, hold=0.0):
    """rise in a seconds, then fall to about 5 % in d seconds"""
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-np.maximum(t - a - hold, 0) * 3 / d)


def norm(x, p=1.0):
    return x * p / (np.abs(x).max() + 1e-9)


def sat(x, k=1.5):
    """gentle tape-like saturation: rounds the peaks and makes a sound feel close and solid"""
    return np.tanh(k * x / (np.abs(x).max() + 1e-9)) / np.tanh(k)


def modal(t, modes):
    """a struck object: modes = [(frequency, amplitude, decay per second)]; metal rings long, wood dies fast"""
    return sum(a * np.sin(TAU * f * t + i) * np.exp(-t * k) for i, (f, a, k) in enumerate(modes))


def hit(r, d=1.4):
    """the cinematic hit on a big moment: a deep drop, a hard crack and a metallic ring that fades"""
    t = T(d)
    sub = np.sin(glide(80, 30, t, .35)) * env(t, .002, .9)
    crack_ = filt(r.normal(0, 1, len(t)), 1500, 9000) * env(t, .0003, .02)
    body = filt(r.normal(0, 1, len(t)), 200, 1800) * env(t, .001, .14)
    ring = modal(t, [(r.uniform(300, 380) * q, a, k) for q, a, k in ((1, .4, 3), (2.4, .25, 4), (4.1, .15, 6))])
    return norm(sat(1.2 * sub + .6 * crack_ + .7 * body + .5 * ring, 1.8))


def sub_drop(r, d=1.2):
    """a low tone falling away under a reveal"""
    t = T(d)
    return norm(np.sin(glide(110, 32, t, .5)) * env(t, .01, d * .8) * np.minimum(1, (d - t) / .05))


def swish(r, d=.25):
    """a fast flick past the ear"""
    t = T(d)
    u = np.clip(t / d, 0, 1)
    return norm(sweep_noise(r, t, 1200, 7500, 1.1) * np.sin(np.pi * u ** 1.5) ** 3)


def glide(f0, f1, t, curve=1.0):
    k = (t / t[-1]) ** curve
    return np.cumsum(f0 * (f1 / f0) ** k) * TAU / SR


def sweep_noise(r, t, f0, f1, width=.6):
    """noise whose centre slides from f0 to f1 (overlapping filtered blocks)"""
    n, x = len(t), r.normal(0, 1, len(t) + 4096)
    out, w, h = np.zeros(n + 4096), np.hanning(2048), 512
    f = np.fft.rfftfreq(2048, 1 / SR) + 1
    for k in range(0, n, h):
        c = f0 * (f1 / f0) ** (k / n)
        g = np.exp(-(np.log(f / c) / width) ** 2)
        out[k:k + 2048] += np.fft.irfft(np.fft.rfft(x[k:k + 2048] * w) * g) * w
    return norm(out[:n])


# ---------------------------------------------------------------- single sounds
def whoosh(r, d=.55):
    """something passing close: airy noise that rises in pitch, swells to about two thirds and drops away fast"""
    t = T(d)
    u = np.clip(t / d, 0, 1)
    a = np.where(u < .68, (u / .68) ** 1.6, ((1 - u) / .32) ** 2.2)
    body = sweep_noise(r, t, 320, r.uniform(3800, 5200), 1.0)
    air = filt(r.normal(0, 1, len(t)), lo=3500) * a ** 1.3
    low = filt(r.normal(0, 1, len(t)), hi=180) * a
    return norm(body * a + .55 * norm(air) + .30 * norm(low))


def soft_whoosh(r, d=.8):
    t = T(d)
    u = np.clip(t / d, 0, 1)
    a = np.sin(np.pi * u ** .85) ** 2
    return norm(sweep_noise(r, t, 260, 2600, .95) * a + .3 * norm(filt(r.normal(0, 1, len(t)), lo=3000)) * a)


def pop(r, d=.16):
    """a sign or name popping on: a round wet blip with a soft click on top and a little air after"""
    t = T(d)
    f = r.uniform(.9, 1.12)
    body = np.sin(glide(260 * f, 900 * f, t, .4)) * env(t, .003, .085)
    body += .35 * np.sin(2 * glide(260 * f, 900 * f, t, .4)) * env(t, .003, .05)
    click = filt(r.normal(0, 1, len(t)), 2500, 9000) * env(t, .0005, .006)
    air = filt(r.normal(0, 1, len(t)), 1500, 6000) * env(t, .01, .06) * .12
    return norm(sat(body + .5 * click + air, 1.4))


def tick(r, d=.05):
    """a counter step: a small hard wooden knock"""
    t = T(d)
    f = r.uniform(.95, 1.05)
    return norm(modal(t, [(1850 * f, 1, 90), (4170 * f, .55, 140), (6320 * f, .3, 200)]) + .6 * filt(r.normal(0, 1, len(t)), 3000) * env(t, .0003, .003))


def ding(r, d=1.1):
    """a small bell: inharmonic partials that beat a little, struck with a hard tip"""
    t = T(d)
    b = 1318.5 * r.uniform(.995, 1.005)
    x = modal(t, [(b * .5, .35, 3.2), (b, 1, 4.5), (b * 1.0035, .7, 4.6), (b * 2.76, .45, 8), (b * 5.40, .22, 14), (b * 8.93, .12, 22)])
    return norm(x * np.minimum(t / .0015, 1) + .3 * filt(r.normal(0, 1, len(t)), 4000) * env(t, .0003, .004))


def thud(r, d=.45):
    """something heavy landing: a knock on top, a woody body, a low thump underneath"""
    t = T(d)
    low = np.sin(glide(95 * r.uniform(.9, 1.1), 42, t, .35)) * env(t, .002, .22)
    body = filt(r.normal(0, 1, len(t)), 140, 700) * env(t, .001, .07)
    knock = modal(t, [(r.uniform(180, 260), .6, 25), (r.uniform(420, 560), .4, 40)])
    click = filt(r.normal(0, 1, len(t)), 2000, 7000) * env(t, .0005, .004)
    return norm(sat(1.1 * low + .7 * body + .5 * knock + .35 * click, 1.6))


def crack(r, d=.5):
    """a shot or a sharp hit: a hard crack, a snap of body, a low punch and the slap coming back off the land"""
    t = T(d)
    crack_ = filt(r.normal(0, 1, len(t)), 1200, 9000) * env(t, .0002, .012)
    snap = filt(r.normal(0, 1, len(t)), 300, 3000) * env(t, .0005, .045)
    punch = np.sin(glide(130, 55, t, .3)) * env(t, .001, .09)
    tail = filt(r.normal(0, 1, len(t)), 250, 2500) * np.exp(-t / .12) * np.minimum(1, t / .03) * .35
    for q in r.uniform(.03, .22, 3):                              # the echo off hills and walls
        k = int(q * SR)
        tail[k:] += filt(r.normal(0, 1, len(t) - k), 400, 2200) * env(t[:len(t) - k], .002, .05) * r.uniform(.1, .25)
    return norm(sat(crack_ + .8 * snap + .9 * punch + tail, 2.2))


def boom(r, d=2.0):
    """a blast: a crack, a sub drop that you feel, a rumble that rolls on with a slow flutter, and debris"""
    t = T(d)
    sub = np.sin(glide(70, 26, t, .4)) * env(t, .003, 1.3)
    roll = filt(r.normal(0, 1, len(t)), 30, 380) * env(t, .01, 1.1) * (1 + .35 * np.sin(TAU * 3.1 * t + r.uniform(0, 6)))
    mid = filt(r.normal(0, 1, len(t)), 380, 2400) * env(t, .002, .32)
    crack_ = filt(r.normal(0, 1, len(t)), 2000, 9000) * env(t, .0003, .03)
    debris = np.zeros(len(t))
    for q in r.uniform(.15, d * .7, 18):
        k = int(q * SR)
        u = t[:len(t) - k]
        debris[k:] += filt(r.normal(0, 1, len(u)), 1500, 6000) * env(u, .0005, .012) * r.uniform(.05, .2)
    return norm(sat(1.3 * sub + 1.0 * roll + .55 * mid + .45 * crack_ + debris, 1.8))


def splash(r, d=1.5):
    t = T(d)
    x = sweep_noise(r, t, 1500, 500, 1.0) * env(t, .02, .7) + .6 * filt(r.normal(0, 1, len(t)), hi=420) * env(t, .01, .35)
    return norm(x + .5 * norm(bubble_run(r, d)) * env(t, .15, .9))


def bubble_run(r, d=1.5, rate=26):
    t, x = T(d), np.zeros(int(d * SR))
    for s in np.sort(r.uniform(0, d - .08, int(d * rate))):
        q = T(r.uniform(.03, .08))
        f = r.uniform(380, 1300)
        y = np.sin(glide(f, f * r.uniform(1.3, 2.0), q)) * np.sin(np.pi * q / q[-1]) ** 2 * r.uniform(.2, 1)
        k = int(s * SR)
        x[k:k + len(y)] += y[:len(x) - k]
    return norm(x)


def patter(r, d=1.5, rate=75):
    """a stream of small light objects pattering down"""
    x = np.zeros(int(d * SR) + 4000)
    for s in r.uniform(0, d - .03, int(d * rate)):
        q = T(.03)
        f = r.uniform(700, 2400)
        x[int(s * SR):int(s * SR) + len(q)] += np.sin(TAU * f * q) * env(q, .001, .014) * r.uniform(.1, 1) ** 2
    t = T(d)
    return norm((x[:len(t)] + .05 * sweep_noise(r, t, 900, 1100, .8)) * np.minimum(1, np.minimum(t / .08, (d - t) / .2)))


def puff(r, d=.6):
    """smoke or dust bursting out: a soft thump with air pushed after it"""
    t = T(d)
    return norm(sweep_noise(r, t, 800, 240, .9) * env(t, .02, .32) + .5 * np.sin(glide(90, 45, t)) * env(t, .003, .12))


def groan(r, d=1.6):
    """big metal under load"""
    t = T(d)
    f = 70 * (1 + .25 * np.sin(TAU * .7 * t + r.uniform(0, 6)) + .04 * np.sin(TAU * 6.3 * t))
    ph = np.cumsum(f) * TAU / SR
    x = sum(np.sin(ph * k) / k ** .7 for k in (1, 2, 3, 5, 7, 9, 12))
    x = np.tanh(1.8 * x) * (1 + .6 * np.sin(TAU * 23 * t) ** 8)
    return norm(filt(x, 90, 1800) * np.sin(np.pi * np.clip(t / d, 0, 1) ** .6) ** 1.2)


def whistle(r, d=1.5):
    """steam train: five pipes a little out of tune, with air round them; slides up at the start"""
    t = T(d)
    up = 1 - .10 * np.exp(-t / .07) - .06 * np.clip((t - d + .22) / .22, 0, 1)
    x = 0
    for f, g in ((392, 1), (494, .8), (587, .85), (698, .6), (784, .4)):
        ph = np.cumsum(f * r.uniform(.994, 1.006) * up * (1 + .004 * np.sin(TAU * 5.3 * t + f))) * TAU / SR
        x = x + g * (np.sin(ph) + .32 * np.sin(2 * ph) + .14 * np.sin(3 * ph))
    x = np.tanh(.7 * x) + .30 * filt(r.normal(0, 1, len(t)), 900, 5200)
    return norm(x * np.minimum(1, np.minimum(t / .05, (d - t) / .20)))


def crash(r, d=1.4):
    """wood breaking, then pieces landing one after another"""
    t = T(d)
    n = r.normal(0, 1, len(t))
    x = 1.2 * filt(n, 60, 420) * np.exp(-t / .16) + filt(n, 700, 5200) * np.exp(-t / .07)
    for k in range(15):
        a = r.uniform(.03, .95) ** 1.3 * d * .8
        u = np.clip(t - a, 0, None)
        f = r.uniform(180, 900)
        x = x + (t >= a) * (np.sin(TAU * f * u) + .7 * np.sin(TAU * f * 2.7 * u)) * np.exp(-u / r.uniform(.015, .05)) * r.uniform(.2, .6) * (1 - .6 * a / d)
    return norm(x * np.minimum(1, (d - t) / .1))


def creak(r, d=.7):
    t = T(d)
    rate = 30 + 55 * (t / d)
    x = np.diff(np.floor(np.cumsum(rate) / SR), prepend=0) * r.uniform(.5, 1, len(t))
    return norm(filt(x, 450, 2600, 2) * np.sin(np.pi * t / d))


def bleat(r, d=.65):
    """a sheep, roughly"""
    t = T(d)
    f = r.uniform(290, 380) * (1 + .05 * np.sin(TAU * r.uniform(8, 10) * t)) * (1 - .12 * t / d)
    ph = np.cumsum(f) / SR
    x = 2 * (ph % 1) - 1
    x = sum(filt(x, c * .86, c * 1.16) * g for c, g in ((760, 1), (1500, .7), (2600, .35)))
    return norm(x * (1 + .5 * np.sin(TAU * 9 * t)) * np.minimum(1, np.minimum(t / .04, (d - t) / .18)))


def engine(r, d=2.0):
    """propellers"""
    t = T(d)
    ph = np.cumsum(62 * (1 + .02 * np.sin(TAU * .9 * t))) * TAU / SR
    x = sum(np.sin(ph * k + k) / k ** .8 for k in range(1, 12)) * (1 + .5 * np.sin(ph / 2)) + .6 * filt(r.normal(0, 1, len(t)), 200, 1500) * (1 + np.sin(ph))
    return norm(filt(x, 60, 2500) * np.minimum(1, np.minimum(t / .25, (d - t) / .5)))


def step(r, d=.12):
    """a footstep: heel then toe, a little grit under the sole"""
    t = T(d)
    heel = filt(r.normal(0, 1, len(t)), 150, 1400) * env(t, .002, .03) + .6 * np.sin(glide(120, 70, t)) * env(t, .002, .04)
    k = int(r.uniform(.035, .055) * SR)
    toe = np.zeros(len(t))
    toe[k:] = filt(r.normal(0, 1, len(t) - k), 600, 4000) * env(t[:len(t) - k], .001, .018) * .5
    grit = filt(r.normal(0, 1, len(t)), 2500, 8000) * (r.random(len(t)) < .02) * env(t, .002, .06) * 3
    return norm(heel + toe + grit)


def scribble(r, d=.5):
    t = T(d)
    return norm(filt(r.normal(0, 1, len(t)), 2200, 7000) * np.abs(np.sin(TAU * 7 * t + 1.5 * np.sin(TAU * 2.3 * t))) ** 2 * np.minimum(1, (d - t) / .1))


def shimmer(r, d=1.2):
    t = T(d)
    x = np.zeros(len(t))
    for k, f in enumerate((1046.5, 1318.5, 1568, 2093, 2637)):
        s = int(k * .06 * SR)
        x[s:] += np.sin(TAU * f * t[:len(t) - s]) * np.exp(-t[:len(t) - s] * 5) * .6
    return norm(x)


def riser(r, d=1.2):
    """tension before a reveal: air that climbs, a tone stack that rises with a quickening pulse, cut dead at the top"""
    t = T(d)
    u = t / d
    air = sweep_noise(r, t, 400, 7000, 1.0)
    ph = glide(98, 392, t, 1.4)
    tone_ = sum(np.sin(ph * k + k) / k for k in (1, 2, 3, 4)) * .5
    pulse = .65 + .35 * np.sin(np.cumsum(TAU * (3 + 22 * u ** 2) / SR)) ** 2
    return norm((air + tone_) * pulse * u ** 2.0 * np.minimum(1, (d - t) / .012))


def gasp(r, d=.9):
    """a small crowd cheering or laughing: short vowel bursts from many throats"""
    t = T(d)
    x = np.zeros(len(t))
    for _ in range(14):
        f0, n = r.uniform(130, 330), int(r.integers(2, 5))
        s = r.uniform(0, d * .25)
        for k in range(n):
            q = T(.13)
            ph = np.cumsum(f0 * (1.12 - .25 * q / .13)) * 1 / SR
            y = 2 * (ph % 1) - 1 + .3 * r.normal(0, 1, len(q))
            y = (filt(y, 600, 900) + .7 * filt(y, 1050, 1400)) * np.sin(np.pi * q / .13)
            a = int((s + k * .17) * SR)
            if a + len(y) < len(x):
                x[a:a + len(y)] += y * r.uniform(.4, 1)
    return norm(x)


def roar(r, d=2.0):
    """a big fire or jet of gas: low rumble, tearing mids, slow flutter"""
    t = T(d)
    n = r.normal(0, 1, len(t))
    f = .72 + .28 * np.interp(t, np.arange(0, d + .2, .07), r.random(len(np.arange(0, d + .2, .07))))
    x = norm(filt(n, 35, 170)) * 1.0 + norm(filt(r.normal(0, 1, len(t)), 170, 900)) * .42 * f + norm(filt(r.normal(0, 1, len(t)), 1400, 5200)) * .10 * f
    return norm(x * f * np.minimum(1, t / .12) * np.minimum(1, (d - t) / .18))


def clang(r, d=.7):
    """steel on steel: many bright partials that ring and beat"""
    t = T(d)
    f = r.uniform(.94, 1.06)
    x = modal(t, [(q * f, a, k) for q, a, k in ((523, .5, 7), (527, .4, 7.5), (1187, .8, 9), (1904, .6, 12), (2871, .5, 17), (4312, .35, 24), (6020, .2, 35))])
    return norm(sat(x + .8 * filt(r.normal(0, 1, len(t)), 1500) * env(t, .0003, .008), 1.3))


def hiss(r, d=1.5):
    """escaping gas"""
    t = T(d)
    return norm(filt(r.normal(0, 1, len(t)), 1800, 9000) * np.minimum(1, t / .05) * np.minimum(1, (d - t) / .2))


def blow(r, d=.6):
    """a breath blowing out a flame"""
    t = T(d)
    return norm(filt(r.normal(0, 1, len(t)), 300, 2600) * np.sin(np.pi * np.minimum(1, t / d)) ** .7)


def cheer(r, d=1.7):
    """a small crowd shouts for joy: many voices, each with its own pitch, sliding up and falling"""
    t, x = T(d), np.zeros(int(d * SR))
    for _ in range(16):
        a, q = r.uniform(0, .22), r.uniform(.55, .95) * (d - .3)
        u = T(q)
        f = r.choice([150, 190, 240, 300, 360]) * r.uniform(.9, 1.1) * (1 + .22 * np.sin(np.pi * np.clip(u / q, 0, 1) ** .7)) * (1 + .012 * np.sin(2 * np.pi * r.uniform(5, 7) * u + r.uniform(0, 6)))
        ph = np.cumsum(f) / SR
        v = 2 * (ph % 1) - 1 + .25 * r.normal(0, 1, len(u))
        k = r.uniform(.9, 1.15)
        v = filt(v, 600 * k, 1000 * k) + .55 * filt(v, 1200 * k, 1900 * k) + .2 * filt(v, 2500 * k, 3300 * k)
        v = v * np.minimum(1, u / .07) * np.minimum(1, (q - u) / (q * .5)) * r.uniform(.5, 1)
        s = int(a * SR)
        x[s:s + len(v)] += v[:len(x) - s]
    return norm(x)


def coins(r, d=.6):
    t, x = T(d), np.zeros(int(d * SR))
    for s in np.sort(r.uniform(0, d * .55, 11)):
        q = T(.16)
        f = r.uniform(3200, 6200)
        v = sum(np.sin(2 * np.pi * f * m * q) * np.exp(-q * r.uniform(28, 60)) / (1 + j) for j, m in enumerate((1, 1.47, 2.09))) * r.uniform(.3, 1)
        k = int(s * SR)
        x[k:k + len(v)] += v[:len(x) - k]
    return norm(x)


def squelch(r, d=.55):
    """wet mud gives way: a low suck with bubbles"""
    t = T(d)
    x = sweep_noise(r, t, 260, 900, .8) * env(t, .05, .22) + .8 * np.sin(glide(120, 60, t)) * env(t, .01, .16)
    return norm(norm(x) + .45 * norm(bubble_run(r, d, 40)) * env(t, .08, .3))


def splat(r, d=.5):
    t = T(d)
    x = filt(r.normal(0, 1, len(t)), 250, 2600) * env(t, .003, .09) + .9 * np.sin(glide(150, 55, t)) * env(t, .003, .12)
    return norm(norm(x) + .35 * norm(bubble_run(r, d, 34)) * env(t, .05, .25))


def pour(r, d=1.2):
    """water runs in a thick stream"""
    t = T(d)
    n = filt(r.normal(0, 1, len(t)), 350, 3200) * (1 + .35 * np.sin(2 * np.pi * 9 * t + 2 * np.sin(2 * np.pi * 2.3 * t)))
    return norm((.5 * norm(n) + norm(bubble_run(r, d, 60))) * np.minimum(1, t / .08) * np.minimum(1, (d - t) / .15 + .02))


def pat(r, d=.18):
    t = T(d)
    return norm(filt(r.normal(0, 1, len(t)), 200, 1400) * env(t, .002, .03) + np.sin(glide(190, 110, t)) * env(t, .002, .05))


SFX = dict(cheer=cheer, coins=coins, squelch=squelch, splat=splat, pour=pour, pat=pat, roar=roar, clang=clang, hiss=hiss, blow=blow, whoosh=whoosh, soft_whoosh=soft_whoosh, pop=pop, tick=tick, ding=ding, thud=thud, crack=crack, boom=boom, splash=splash, bubbles=bubble_run, patter=patter, puff=puff,
           groan=groan, whistle=whistle, crash=crash, creak=creak, bleat=bleat, engine=engine, step=step, scribble=scribble, shimmer=shimmer, riser=riser, crowd=gasp, hit=hit, sub_drop=sub_drop, swish=swish)


# ---------------------------------------------------------------- places
def bed(name, d, seed=1):
    r = np.random.default_rng(seed)
    t = T(d)
    n = lambda lo, hi: np.stack([filt(r.normal(0, 1, len(t)), lo, hi) for _ in (0, 1)], 1)
    wave = lambda p, q: (.55 + .45 * np.sin(TAU * t / p + q))[:, None] ** 2
    if name == "harbour":
        x = norm(n(250, 1500)) * wave(4.3, 0) + .6 * norm(n(80, 350)) * wave(6.1, 2)
    elif name == "seabed":
        x = 1.1 * norm(n(50, 240)) * wave(5.2, 1) + .12 * np.stack([bubble_run(r, d, 5)] * 2, 1)
    elif name == "airfield":
        x = norm(n(120, 700)) * wave(7, 0) + .25 * norm(n(900, 2500)) * wave(3.7, 1)
    elif name == "street":
        x = norm(n(90, 600)) * wave(9, 0) + .2 * norm(n(700, 2500))
    elif name == "wellfield":                                     # desert wind
        x = norm(n(160, 900)) * wave(6.3, 0) + .5 * norm(n(900, 2600)) * wave(4.1, 2)
    else:
        x = .5 * norm(n(90, 420))
    return norm(x)


# ---------------------------------------------------------------- music
MODES = dict(curious=([0, 2, 3, 5, 7, 8, 10], [0, 5, 3, 4]), bright=([0, 2, 4, 5, 7, 9, 11], [0, 4, 5, 3]), tense=([0, 2, 3, 5, 7, 8, 11], [0, 0, 5, 4]), sly=([0, 2, 3, 5, 7, 9, 10], [0, 3, 0, 4]))


def _pluck(f, d, r, bright=1.0):
    t = T(d)
    x = sum(np.sin(TAU * f * k * (1 + .0004 * k * k) * t) * np.exp(-t * (5 + 3.2 * k)) / k ** (1.5 - .4 * bright) for k in range(1, 8) if f * k < 9000)
    return (x + .12 * r.normal(0, 1, len(t)) * np.exp(-t * 180)) * np.minimum(t / .003, 1)


def _mallet(f, d):
    t = T(d)
    return (np.sin(TAU * f * t) * np.exp(-t * 7) + .35 * np.sin(TAU * f * 3.93 * t) * np.exp(-t * 22)) * np.minimum(t / .002, 1)


def _bass(f, d):
    t = T(d)
    x = np.sin(TAU * f * t) + .65 * np.sin(TAU * 2 * f * t) + .35 * np.sin(TAU * 3 * f * t) + .14 * np.sin(TAU * 4 * f * t)
    return x * np.minimum(t / .006, 1) * np.exp(-t * 3.2) * np.minimum(1, (d - t) / .03)


def music(dur, bpm=129, mood="curious", seed=1, energy=lambda t: .7):
    """energy(t) 0..1 decides how many instruments play: below .25 only plucks, above .8 the full band"""
    r = np.random.default_rng(seed * 101 + 7)
    n = int((dur + 2) * SR)
    L = {k: np.zeros((n, 2)) for k in ("pluck", "mallet", "bass", "drums", "pad")}
    beat = 60 / bpm
    scale, prog = MODES[mood]
    root = 45 + int(r.integers(0, 6))                             # A2 to D3
    hz = lambda deg, octv=0: 440 * 2 ** ((root + scale[deg % 7] + 12 * (deg // 7 + octv) - 69) / 12)

    def put(lane, x, t, g, pan=0.0):
        k = int(t * SR)
        if k < 0 or k >= n:
            return
        x = x[:n - k]
        L[lane][k:k + len(x), 0] += x * g * np.sqrt(.5 - pan / 2)
        L[lane][k:k + len(x), 1] += x * g * np.sqrt(.5 + pan / 2)
    motif = [int(q) for q in r.choice([0, 2, 4, 7, 4, 2, 5, 9], 8)]
    motif2 = [int(q) for q in r.choice([0, 2, 4, 5, 7], 8)]
    kick = np.sin(glide(130, 48, T(.16), .4)) * env(T(.16), .002, .10)
    q = T(.12)
    clap = filt(r.normal(0, 1, len(q)), 900, 4500) * env(q, .002, .05)
    hat = filt(r.normal(0, 1, len(T(.05))), 6500, 14000) * env(T(.05), .001, .02)
    bars = int((dur + 1) / (4 * beat)) + 1
    for b in range(bars):
        t0 = b * 4 * beat
        ch = prog[b % 4]
        for s in range(8):                                        # eighths, swung a hair
            t = t0 + s * beat / 2 + (.012 if s % 2 else 0)
            e = float(energy(min(t, dur)))
            if e <= 0:
                continue
            put("pluck", _pluck(hz(ch + (0, 2, 4, 2, 7, 4, 2, 4)[s], 1), .5, r, e), t, .55 if s % 2 else .8, -.35)
            if e > .3 and s in (0, 3, 6) or e > .75 and s == 5:
                put("bass", _bass(hz(ch, 0) if hz(ch, 0) > 100 else hz(ch, 0) * 2, beat * .9), t, .85)
            m = motif if (b // 4) % 2 == 0 else motif2
            if e > .45 and (b % 4 != 3 or s < 4) and (s * 5 + b) % 8 < 2 + 5 * e:
                put("mallet", _mallet(hz(ch + m[s], 2), .6), t, .42 * e, .35)
            if e > .5 and s % 4 == 0:
                put("drums", kick, t, .9)
            if e > .55 and s % 4 == 2:
                put("drums", clap, t, .40, .08)
            if e > .4:
                put("drums", hat, t, .16 if s % 2 else .08, -.2)
        e = float(energy(min(t0, dur)))
        if e > 0:
            t = T(4 * beat + .3)
            x = sum(np.sin(TAU * hz(ch + k, 1) * t * (1 + dt)) for k in (0, 2, 4) for dt in (-.0016, .0016))
            put("pad", x * np.minimum(1, np.minimum(t / .5, (t[-1] - t) / .4)), t0, .10 + .05 * (1 - e))
    out = L["pluck"] * .50 + L["mallet"] * .7 + L["bass"] * .62 + L["drums"] * .42 + L["pad"]
    # a small room
    m = out.mean(1)
    wet = np.zeros_like(out)
    for ms, g, c in ((31, .30, 0), (43, .26, 1), (67, .20, 0), (83, .17, 1), (127, .12, 0), (151, .10, 1)):
        k = int(ms * SR / 1000)
        wet[k:, c] += m[:-k] * g
    return norm(out + filt(wet, 200, 5000))[:int(dur * SR)]


import enginesounds                                               # noqa: E402  engines, motorbikes, a roller coaster, fuel


