"""Engine sounds, all computed here (no samples): the V12, its coughs, its silence, the motorbike, the coaster, the fuel.
synth.py loads this module, so a plan can call them by name."""
import numpy as np

import synth as Y
from synth import SR, T, TAU, env, filt, norm


def _fade(x, a=.02, b=.06):
    t = np.arange(len(x)) / SR
    d = len(x) / SR
    return x * np.minimum(1, np.minimum(t / a, (d - t) / b))


def _v12(r, rpm, d, load=1.0):
    """twelve cylinders: rpm(t) is a curve; load brings the growl"""
    t = T(d)
    n = np.asarray(rpm, float) * np.ones(len(t))
    ph = np.cumsum(n / 60) * TAU / SR                             # crankshaft
    ph = ph + .006 * np.cumsum(filt(r.normal(0, 1, len(t)), None, 9)) / SR * 60
    fire = 6 * ph                                                 # six explosions a turn
    x = np.zeros(len(t))
    for k, a in ((.5, .5), (1, .34), (1.5, .62), (3, .80), (4.5, .34), (6, 1.0), (9, .34), (12, .52), (18, .26), (24, .12)):
        x += a * np.sin(k * ph + 1.7 * k)
    x = np.tanh(1.5 * x / 2)
    crack = filt(r.normal(0, 1, len(t)), 350, 3800) * np.maximum(0, np.sin(fire)) ** 5
    air = filt(r.normal(0, 1, len(t)), 90, 900) * (.6 + .4 * np.sin(1.43 * ph))      # three blades behind the gear
    return x + load * (.55 * crack / (np.abs(crack).max() + 1e-9) * 2 + .30 * norm(air))


def v12(r, d=2.0):
    """the engine at full power, seen from beside it"""
    return norm(_fade(filt(_v12(r, 2850 + 40 * np.sin(TAU * .7 * T(d)), d), 45, 6500), .05, .10))


def v12_far(r, d=2.0):
    """the same engine from a distance"""
    return norm(_fade(filt(_v12(r, 2650 + 30 * np.sin(TAU * .5 * T(d)), d, .4), 60, 1100), .15, .25))


def _gate(r, t, on, soft=.012):
    """engine that fires only now and then: on = list of (start, length, strength)"""
    g = np.zeros(len(t))
    for a, n, k in on:
        g = np.maximum(g, k * np.clip(np.minimum((t - a) / soft, (a + n - t) / (soft * 3)), 0, 1))
    return g


def _pop(r, t, at, k=1.0):
    u = t - at
    e = np.where(u > 0, np.exp(-np.maximum(u, 0) * 38), 0)
    return k * e * (np.sin(TAU * 74 * u) + .9 * filt(r.normal(0, 1, len(t)), 120, 2600))


def cough(r, d=.95):
    """the mixture is wrong: it misses, bangs, catches, misses"""
    t = T(d)
    x = _v12(r, 2500 - 700 * t / d, d) * _gate(r, t, [(0, .10, 1), (.20, .07, .8), (.36, .16, .9), (.62, .05, .7), (.76, .10, .6)])
    for a, k in ((.11, 1.5), (.285, 1.9), (.53, 1.3), (.69, 1.7)):
        x = x + _pop(r, t, a * d / .95, k * 2.2)
    return norm(_fade(filt(x, 45, 5200), .004, .05))


def die(r, d=1.1):
    """it runs down and stops"""
    t = T(d)
    u = t / d
    x = _v12(r, 2600 * (1 - u) ** 1.25 + 120, d, 1 - u) * (1 - u) ** .7 * _gate(r, t, [(0, .16, 1), (.24, .10, .9), (.42, .09, .8), (.58, .08, .6), (.74, .06, .45), (.88, .05, .3)])
    for a, k in ((.17, 1.3), (.35, 1.0), (.66, .7)):
        x = x + _pop(r, t, a, k * 2)
    return norm(_fade(filt(x, 40, 4200), .004, .05))


def wake(r, d=1.3):
    """it catches again: bang, bang, then the note climbs"""
    t = T(d)
    u = t / d
    x = _v12(r, 900 + 1900 * np.clip((u - .15) / .85, 0, 1) ** .7, d) * _gate(r, t, [(.04, .08, .8), (.20, .10, .9), (.36, d, 1)]) * (.55 + .45 * u)
    for a, k in ((.02, 1.6), (.16, 1.4), (.31, 1.2)):
        x = x + _pop(r, t, a, k * 2)
    return norm(_fade(filt(x, 45, 6000), .004, .15))


def full(r, d=2.2):
    """the throttle goes open: a wall of sound that rises"""
    t = T(d)
    u = t / d
    x = _v12(r, 1900 + 1150 * np.minimum(1, u * 2.6) ** .8, d, 1.3) * (.45 + .55 * np.minimum(1, u * 3)) + _pop(r, t, .015, 2.6)
    return norm(_fade(filt(np.tanh(.8 * x), 42, 7500), .004, .25))


def pass_by(r, d=1.6):
    """an engine that goes past and away: the note drops"""
    t = T(d)
    u = (t / d - .38) * 6
    n = 2850 * (1 - .10 * np.tanh(u))
    return norm(_fade(filt(_v12(r, n, d, .9), 60, 4200) / (1 + (u * .55) ** 2), .05, .2))


def dive_wind(r, d=2.0):
    """air that gets faster and faster"""
    t = T(d)
    u = t / d
    n = r.normal(0, 1, len(t))
    a = filt(n, 180, 900) * (1 - .4 * u) + 1.4 * filt(n, 700, 2600) * u
    whistle = np.sin(np.cumsum(520 + 620 * u + 9 * np.sin(TAU * 5.3 * t)) * TAU / SR) * .16 * u ** 1.5
    return norm(_fade((a / (np.abs(a).max() + 1e-9) + whistle) * (.25 + .75 * u), .15, .2))


def hush(r, d=1.6):
    """after the engine stops: only thin air along the wings"""
    t = T(d)
    n = r.normal(0, 1, len(t))
    x = filt(n, 500, 1500) * (.7 + .3 * np.sin(TAU * .9 * t)) + .5 * filt(n, 2200, 5200) * (.6 + .4 * np.sin(TAU * 1.7 * t + 1))
    return norm(_fade(x, .10, .35))


def windmill(r, d=1.5):
    """a dead propeller pushed round by the wind: soft slow beats"""
    t = T(d)
    ph = np.cumsum(5.2 * (1 - .45 * t / d)) * TAU / SR
    return norm(_fade(filt(r.normal(0, 1, len(t)), 160, 900) * np.maximum(0, np.sin(ph)) ** 6, .02, .15))


def _single(r, hz, d, load=1.0):
    """one big cylinder: hz(t) explosions a second"""
    t = T(d)
    f = np.asarray(hz, float) * np.ones(len(t)) * (1 + .012 * filt(r.normal(0, 1, len(t)), None, 14) * 40)
    ph = np.cumsum(f) / SR
    u = ph % 1
    beat = np.exp(-u * 7) * np.sin(TAU * (.02 + u) * 2.6) + .5 * np.exp(-u * 16) * np.sin(TAU * u * 9)
    n = filt(r.normal(0, 1, len(t)), 300, 3400) * np.exp(-u * 9)
    return 1.2 * beat + load * .8 * n / (np.abs(n).max() + 1e-9) * 2 + .25 * np.sin(TAU * ph * 4 + 1)


def moto(r, d=2.0):
    """the racing single, flat out"""
    t = T(d)
    return norm(_fade(filt(_single(r, 44 + 5 * np.minimum(1, t / d), d), 45, 5500), .04, .12))


def moto_pass(r, d=1.5):
    """the motorbike goes past"""
    t = T(d)
    u = (t / d - .42) * 6
    return norm(_fade(filt(_single(r, 47 * (1 - .11 * np.tanh(u)), d), 50, 5000) / (1 + (u * .6) ** 2), .05, .15))


def moto_start(r, d=1.4):
    """a kick, a bang, then it runs and pulls away"""
    t = T(d)
    u = t / d
    x = _single(r, 15 + 26 * np.clip((u - .3) / .7, 0, 1), d) * _gate(r, t, [(.16, .05, .8), (.30, d, 1)]) * (.6 + .4 * u)
    x = x + .8 * filt(r.normal(0, 1, len(t)), 500, 2400) * env(t, .05, .12) + _pop(r, t, .15, 1.6) + _pop(r, t, .28, 1.8)
    return norm(_fade(filt(x, 45, 5200), .004, .15))


def starter(r, d=1.0):
    """an electric starter whines, then the big engine catches"""
    t = T(d)
    u = t / d
    w = np.sin(np.cumsum(240 + 380 * np.minimum(1, u * 2.2)) * TAU / SR) * np.clip((.55 - u) / .08, 0, 1) * .5
    x = w + _v12(r, 700 + 900 * np.clip((u - .4) / .6, 0, 1), d) * _gate(r, t, [(.40 * d, .06, .7), (.52 * d, d, 1)])
    x = x + _pop(r, t, .39 * d, 2.4) + _pop(r, t, .51 * d, 2.0)
    return norm(_fade(filt(x, 45, 5000), .02, .2))


def clack(r, d=.9):
    """the chain pulls the car over the crest"""
    t = T(d)
    x = np.zeros(len(t))
    for a in np.arange(.02, d - .05, .13):
        u = t - a
        e = np.where(u > 0, np.exp(-np.maximum(u, 0) * 70), 0)
        x += e * (np.sin(TAU * 310 * u) + .6 * np.sin(TAU * 830 * u) + .7 * filt(r.normal(0, 1, len(t)), 900, 4200))
    return norm(_fade(x))


def rails(r, d=1.6):
    """the car runs away down the drop"""
    t = T(d)
    u = t / d
    n = r.normal(0, 1, len(t))
    ph = np.cumsum(6 + 17 * u) * TAU / SR
    x = filt(n, 70, 420) * (.5 + .5 * np.maximum(0, np.sin(ph)) ** 3) * 1.5 + .5 * filt(n, 900, 3600) * u
    return norm(_fade(x * (.35 + .65 * u), .05, .15))


def _drops(r, d, n, lo, hi, dur=.06):
    t = T(d)
    x = np.zeros(len(t))
    for _ in range(n):
        a, f = r.uniform(0, max(.01, d - dur)), r.uniform(lo, hi)
        i, m = int(a * SR), int(dur * SR)
        u = np.arange(m) / SR
        m = min(m, len(x) - i)
        x[i:i + m] += (r.uniform(.4, 1) * np.sin(TAU * (f * u + f * 5 * u * u)) * np.exp(-u * 60))[:m]
    return x


def lift(r, d=1.0):
    """the fuel lets go of the floor: a swelling, rising swash"""
    t = T(d)
    u = t / d
    n = r.normal(0, 1, len(t))
    return norm(_fade(filt(n, 120, 500) * u ** .7 + .8 * filt(n, 500, 1600) * u ** 2 + 1.6 * _drops(r, d, int(26 * d), 380, 900), .10, .05))


def slam(r, d=.9):
    """a heavy mass of liquid hits a metal lid"""
    t = T(d)
    n = r.normal(0, 1, len(t))
    x = 1.6 * np.sin(TAU * (58 + 40 * np.exp(-t * 22)) * t) * np.exp(-t * 9) + 1.1 * filt(n, 250, 2600) * np.exp(-t * 7) + .30 * np.sin(TAU * 412 * t) * np.exp(-t * 8) + .18 * np.sin(TAU * 967 * t) * np.exp(-t * 11)
    return norm(_fade(x + 1.2 * _drops(r, d, 18, 500, 1300), .002, .15))


def gulp(r, d=1.0):
    """a pipe that draws air instead of fuel"""
    t = T(d)
    x = np.zeros(len(t))
    for a in np.arange(.02, d - .12, .21):
        u = np.maximum(t - a, 0)
        x += np.where(t > a, np.sin(TAU * (130 * u + 520 * u * u)) * np.exp(-u * 20) * np.minimum(1, u * 90), 0)
    return norm(_fade(x + .25 * filt(r.normal(0, 1, len(t)), 700, 2600) * (.4 + .6 * np.maximum(0, np.sin(TAU * 4.7 * t)))))


def jet(r, d=1.6):
    """fuel pours in through a tap that stands wide open"""
    t = T(d)
    n = r.normal(0, 1, len(t))
    x = filt(n, 260, 1400) + .7 * filt(n, 1400, 5200) + .5 * filt(n, 60, 180)
    return norm(_fade(x / np.abs(x).max() * (1 + .2 * np.sin(TAU * 7 * t)) + .5 * _drops(r, d, int(30 * d), 260, 800), .03, .10))


def trickle(r, d=1.4):
    """a thin, neat stream"""
    t = T(d)
    n = r.normal(0, 1, len(t))
    return norm(_fade(.5 * filt(n, 1200, 4200) / 1.5 + _drops(r, d, int(34 * d), 700, 1700, .035), .05, .12))


def drown(r, d=1.2):
    """everything fills up: the sound goes under"""
    t = T(d)
    u = t / d
    n = r.normal(0, 1, len(t))
    a, b = filt(n, 200, 2600), filt(n, 50, 260)
    return norm(_fade(a / np.abs(a).max() * (1 - u) + 1.3 * b / np.abs(b).max() * u ** .6 + .9 * _drops(r, d, int(24 * d), 120, 420, .10), .01, .25))


def ratchet(r, d=1.0):
    """a hand wheel turns a toothed quadrant"""
    t = T(d)
    x = np.zeros(len(t))
    for a in np.arange(.01, d - .03, .085):
        u = t - a
        e = np.where(u > 0, np.exp(-np.maximum(u, 0) * 110), 0)
        x += e * (np.sin(TAU * 1240 * u) + .7 * np.sin(TAU * 2150 * u))
    return norm(_fade(x + .10 * filt(r.normal(0, 1, len(t)), 200, 900)))


def lathe(r, d=1.0):
    """a small lathe cuts brass"""
    t = T(d)
    n = filt(r.normal(0, 1, len(t)), 2400, 6500)
    x = .35 * sum(np.sin(TAU * 118 * k * t + k) / k for k in range(1, 7)) + n / np.abs(n).max() * (.7 + .3 * np.sin(TAU * 19 * t))
    return norm(_fade(x, .06, .10))


def boing(r, d=.8):
    """a spring jumps out of a proud machine"""
    t = T(d)
    return norm(_fade(np.sin(TAU * (190 * t + 26 * np.sin(TAU * 9 * t) / 9)) * np.exp(-t * 5) + .4 * np.sin(TAU * (571 * t + 60 * np.sin(TAU * 9 * t) / 9)) * np.exp(-t * 7), .002, .1))


def clink(r, d=.7):
    """a small brass thing is set down on metal"""
    t = T(d)
    return norm(_fade(sum(a * np.sin(TAU * f * t) * np.exp(-t * q) for f, a, q in ((2210, 1, 9), (3470, .7, 13), (5120, .45, 18), (1330, .3, 12))), .001, .1))


ALL = {k: f for k, f in globals().items() if callable(f) and not k.startswith("_") and getattr(f, "__module__", "") == __name__ and k not in ("install",)}

_bed = Y.bed


def bed(name, d, seed=1):
    """the quiet air of each place with engines"""
    r, t = np.random.default_rng(seed), T(d)
    n = lambda lo, hi: np.stack([filt(r.normal(0, 1, len(t)), lo, hi) for _ in (0, 1)], 1)
    wave = lambda p, q: (.55 + .45 * np.sin(TAU * t / p + q))[:, None] ** 2
    if name.startswith("high"):
        x = norm(n(180, 1100)) * wave(3.9, 0) + .4 * norm(n(1200, 3600)) * wave(2.7, 1)
    elif name == "engineshed":
        x = .8 * norm(n(70, 320)) + .10 * norm(n(900, 2400)) * wave(5.1, 0)
    elif name == "engineinside":
        x = norm(n(50, 300)) * wave(4.4, 1) + .10 * norm(n(500, 1500)) * wave(1.9, 0)
    elif name in ("seacoaster", "bankedtrack"):
        x = .8 * norm(n(120, 800)) * wave(6.2, 0) + .35 * norm(n(500, 2200)) * wave(3.1, 2)
    elif name == "fighterfield":
        x = norm(n(120, 700)) * wave(7, 0) + .25 * norm(n(900, 2500)) * wave(3.7, 1)
    else:
        return _bed(name, d, seed)
    return norm(x)


def install():
    Y.SFX.update({k: f for k, f in ALL.items() if k != "install"})
    Y.bed = bed


install()
