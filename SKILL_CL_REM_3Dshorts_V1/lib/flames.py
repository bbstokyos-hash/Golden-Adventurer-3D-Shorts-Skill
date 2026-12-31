"""Painted flames, smoke columns and explosions, as loops of drawn pictures that face the camera.

In a plan: "flames": [{"kind": "pillar", "on": [0, 0, -40], "h": 60, "w": 24, "gain": 1.4}]
kinds  pillar  a roaring jet, narrow at the foot and billowing at the top
       camp    a small fire with separate tongues (torches, camp fires)
       smoke   a dark column, drawn behind the flame that makes it
       blast   an explosion, once, from its cue: flash, fireball, smoke ("dur" seconds)
       glow    a soft halo of light
       sheet   a flat burning edge along the ground
       flash   blinding white that fades in `dur` seconds; put it behind people and they turn into shapes
       gas     a pale jet of unlit gas
Moving water is painted the same way (waters.py): pour, geyser, splash, spray.
`gain` above 1 makes it shine brighter than white paper, so it glows.
"""
import math
import numpy as np
import waters as WA

LOOP = 24                                                        # drawings in one loop, shown at 24 a second
RAMP = {                                                         # value -> colour, from the outer edge to the core
    "fire": [(0, "#7a1226"), (.10, "#c9261c"), (.24, "#f2541b"), (.44, "#ff9420"), (.66, "#ffd04a"), (.86, "#fff3b4"), (1, "#fffdf0")],
    "smoke": [(0, "#1c1524"), (.30, "#33283a"), (.60, "#54424c"), (.85, "#83645c"), (1, "#c08a5c")],
}
_grid = {}


def _noise(w, h, cx, cy, seed, oct=4):
    """noise that repeats over the picture in both directions"""
    import cv2
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    r = np.random.default_rng(seed)
    for _ in range(oct):
        g = r.random((cy, cx)).astype(np.float32)
        g = np.pad(g, 3, mode="wrap")
        sx, sy = w / cx, h / cy
        M = np.float32([[sx, 0, -3 * sx + sx / 2], [0, sy, -3 * sy + sy / 2]])
        out += cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC) * amp
        tot += amp
        amp *= .55
        cx, cy = cx * 2, cy * 2
    out /= tot
    return (out - out.min()) / (out.max() - out.min())


def _field(w, h, cx, cy, seed, oct=4):
    k = (w, h, cx, cy, seed, oct)
    if k not in _grid:
        _grid[k] = _noise(*k)
    return _grid[k]


def _colour(v, ramp, style):
    """v 0..1 -> colour; the ink style paints it in steps, the lit style melts them together"""
    if style == "ink":
        n = 6
        f = v * n
        i = np.floor(f)
        e = np.clip((f - i - .88) / .12, 0, 1)
        v = np.clip((i + e) / (n - 1), 0, 1)
    at = [q[0] for q in RAMP[ramp]]
    rgb = np.array([[int(q[1][i:i + 2], 16) for i in (5, 3, 1)] for q in RAMP[ramp]], np.float32)
    return np.stack([np.interp(v, at, rgb[:, i]) for i in range(3)], 2)


def picture(kind, i=0, style="ink", w=64, h=64, seed=1, dur=24, alpha=1.0, **water):
    """one drawing, BGRA, straight alpha"""
    if kind == "engine":
        import smoke3d
        return smoke3d.picture(water["q"], water["t"], water["cam"], water["box"], w, h)
    if kind in WA.KINDS:
        return WA.picture(dict(kind=kind, w=w, h=h, seed=seed, **water), _field)
    import cv2
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x + .5) / w * 2 - 1, 1 - (y + .5) / h                # u -1..1 across, v 0 at the foot .. 1 at the top
    k = i / LOOP
    if kind == "flash":
        a = np.clip(1.15 - (i + .5) / dur * 1.15, 0, 1) ** 1.3 * np.clip((1 - np.hypot(u, v * 2 - 1)) * 3, 0, 1)
        return np.dstack([np.broadcast_to(np.array([236, 250, 255], np.float32), (h, w, 3)), a * 255]).astype(np.uint8)
    if kind == "glow":
        r = np.hypot(u, v * 2 - 1)
        a = np.clip(1 - r, 0, 1) ** 2.2
        c = np.array([60, 150, 255], np.float32)
        return np.dstack([np.broadcast_to(c, (h, w, 3)), a * 190]).astype(np.uint8)
    roll = lambda F, n: np.roll(F, -int(round(n * h)), 0)         # upwards; n whole pictures per loop keeps the loop closed
    gas = kind == "gas"
    kind = "pillar" if gas else kind
    if kind in ("pillar", "camp", "smoke", "sheet"):
        big = roll(_field(w, h, 3, 4 if kind != "pillar" else 7, seed), k)
        mid = roll(_field(w, h, 5, 10 if kind != "pillar" else 16, seed + 1), 2 * k)
        fine = roll(_field(w, h, 11, 22 if kind != "pillar" else 40, seed + 2, 3), 3 * k)
        bend = (roll(_field(w, h, 1, 2, seed + 3, 2), k) - .5)
        if kind == "pillar":
            half = .10 + .52 * np.clip(v, 0, 1) ** .62
            half = half * np.where(v > .74, np.sqrt(np.clip(1 - ((v - .74) / .27) ** 2, 0, 1)), 1)
            rough = .10 + .95 * np.clip(v * 1.5, 0, 1)
        elif kind == "smoke":
            half = .20 + .62 * v ** .8
            half = half * np.where(v > .80, np.sqrt(np.clip(1 - ((v - .80) / .20) ** 2, 0, 1)), 1)
            rough = .35 + .7 * v
        elif kind == "sheet":
            half, rough = 0, .9
        else:
            half = .62 * np.clip(v / .10 + .35, 0, 1) * np.clip(1 - v, 0, 1) ** .75
            rough = .45 + .9 * v
        if kind == "sheet":
            s = .42 * (1 - np.abs(u) ** 6) - v + (big - .5) * .7 + (mid - .5) * .45
            den = s / .40
        else:
            c_ = bend * (.10 + .70 * v) * (1 if kind != "pillar" else .55)
            den = (half - np.abs(u - c_) + ((big - .5) * .62 + (mid - .5) * .42 + (fine - .5) * .20) * rough * (.55 if kind == "pillar" else .5)) / (half + .10)
        val = np.clip(den, -1, 1)
        if kind == "smoke":
            lit = np.clip(.30 + (big - .5) * 1.3 + (mid - .5) * .8 - v * .25 + (.5 - u) * .10, 0, 1)
            a = np.clip(den / .10, 0, 1) * np.clip((1 - v) * 4, 0, 1) * np.clip(v * 7 - .2, 0, 1) * (.96 if style == "ink" else .80)
            col = _colour(lit, "smoke", style)
        else:
            heat = np.clip(val * (1.30 - .55 * v) + (mid - .5) * .30, 0, 1)
            col = _colour(heat, "fire", style)
            a = np.clip(den / (.035 if style == "ink" else .16), 0, 1)
            if style != "ink":
                a = a ** .8
    elif kind == "blast":
        q = (i + .5) / dur                                       # 0..1 through the explosion
        r = np.random.default_rng(seed)
        grow = 1 - (1 - min(1, q * 2.2)) ** 3
        F = np.full((h, w), -1, np.float32)
        shade = np.zeros((h, w), np.float32)
        n = 30
        ang, rad = r.uniform(0, 6.28, n), np.sqrt(r.uniform(0, 1, n))
        up = v * 2 - 1
        for j in range(n):                                       # lumps of fire that fly out, then rise
            px = math.cos(ang[j]) * rad[j] * .62 * grow
            py = math.sin(ang[j]) * rad[j] * .50 * grow - .18 + q * .42 * (1 - rad[j] * .5)
            R = (.12 + .25 * grow) * (1.15 - .5 * rad[j]) * (1 - .25 * q)
            d = 1 - np.hypot(u - px, up - py) / R
            F = np.maximum(F, d)
            shade = np.maximum(shade, d * (1.2 - rad[j] * .6))
        wob = roll(_field(w, h, 6, 6, seed + 4), k) - .5
        F = F + wob * .55
        hot = np.clip(1.25 - q * 2.1, 0, 1)
        heat = np.clip(shade * (.55 + hot) + wob * .5, 0, 1) * np.clip(hot * 1.4, 0, 1)
        fire_, smoke_ = _colour(heat, "fire", style), _colour(np.clip(.25 + shade * .55 + wob * .8 + (up + 1) * .12, 0, 1), "smoke", style)
        m = np.clip(heat * 5 - .4, 0, 1)[..., None]
        col = smoke_ * (1 - m) + fire_ * m
        a = np.clip(F / (.06 if style == "ink" else .20), 0, 1) * np.clip((1 - q) * 3, 0, 1)
        if q < .10:
            e = np.clip((1.05 - np.hypot(u, up) / (.35 + q * 6)) * 6, 0, 1)
            col = col * (1 - e[..., None]) + np.array([214, 246, 255], np.float32) * e[..., None]
            a = np.maximum(a, e)
    else:
        raise SystemExit(f"no flame called {kind}; there are: pillar camp smoke sheet blast glow")
    if gas:                                                       # the same jet, but unlit: white streaks you can see through
        l = np.clip(.35 + (mid - .5) * 1.4 + (fine - .5) * .8, 0, 1)
        col = np.array([238, 236, 226], np.float32) * (.72 + .28 * l[..., None])
        a = a * np.clip(1 - v * 1.1, 0, 1) ** 1.3 * (.30 + .55 * l)
    if style == "ink" and not gas:                         # a drawn line round the outside
        solid = ((den > .05) if kind == "smoke" else (a > .5)).astype(np.uint8)
        t = max(2, w // 110)
        ring = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1))) - solid
        line = np.array([30, 16, 60] if kind != "smoke" else [34, 20, 26], np.float32)
        col = np.where(ring[..., None] > 0, line, col)
        a = np.maximum(a, ring.astype(np.float32) * (np.clip((1 - v) * 5, 0, 1) * (np.clip(v * 7 - .2, 0, 1) if kind == "smoke" else 1) * (alpha if kind == "smoke" else 1) if kind != "blast" else 1))
    if kind in ("pillar", "camp"):                                # tongues thin out before the top of the picture
        a = a * np.clip((1 - v) * 14, 0, 1)
    edge = np.clip(np.minimum(x, w - 1 - x) / 6, 0, 1) * np.clip(y / 6, 0, 1)
    return np.dstack([np.clip(col, 0, 255), np.clip(a * edge * alpha * 255, 0, 255)]).astype(np.uint8)


SIZE = dict(pillar=(880, 2200), camp=(360, 480), smoke=(640, 1280), sheet=(900, 300), blast=(760, 760), glow=(256, 256), flash=(64, 64), gas=(400, 1000))


def put(q, t, cam, style):
    """pictures for one moment: [(what to paint, where it stands), ...]"""
    if q["kind"] == "engine":                                     # smoke with depth, see smoke3d.py
        import smoke3d
        return smoke3d.put(q, t, cam)
    if q["kind"] in WA.KINDS:
        return WA.put(q, t, cam)
    k, on = q["kind"], np.array(q["on"], float)
    if k not in SIZE:
        raise SystemExit(f"no flame called {k}; there are: {' '.join([*SIZE, *WA.KINDS])}")
    W, H = q.get("w", q.get("h", 2.0) * SIZE[k][0] / SIZE[k][1]), q.get("h", 2.0)
    seed = int(q.get("seed", 1))
    if k in ("blast", "flash"):
        d = q.get("dur", 1.5)
        n = int(round(d * 30))
        i = int((t - q["t0"]) * 30 + 1e-6)
        if not 0 <= i < n:
            return []
        pic = dict(kind=k, i=i, dur=n)
    else:
        i = 0 if k == "glow" else int(t * q.get("fps", 24) * q.get("speed", 1) + 7 * seed) % LOOP
        pic = dict(kind=k, i=i)
    s = 1.0
    if "grow" in q:                                              # seconds to reach full size
        e = min(1, max(0, (t - q["t0"]) / q["grow"]))
        s = 1 + 2.2 * (e - 1) ** 3 + 1.2 * (e - 1) ** 2
    if "shrink" in q:                                            # [cue seconds before `until`]
        s *= min(1, max(0, (q["t1"] - t) / q["shrink"])) ** .6
    if s <= .01:
        return []
    w, h = W * (s ** .5), H * s
    yaw = math.degrees(math.atan2(cam[0] - on[0], cam[2] - on[2]))
    oy = -h / 2 if k in ("blast", "glow", "flash") else -.01 * h
    sx, sy = SIZE[k]
    f = q.get("res", 1.0)
    return [(dict(pic, alpha=q.get("alpha", 1.0), style=style, w=int(sx * f), h=int(sy * f), seed=seed), dict(x=float(on[0]), y=float(on[1]), z=float(on[2]), ox=round(-w / 2, 4), oy=round(oy, 4), w=round(w, 4), h=round(h, 4), yaw=round(yaw, 2), gain=q.get("gain", {"smoke": 1.0, "gas": 1.0, "flash": 2.0}.get(k, 1.35))))]
