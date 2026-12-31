"""Hero machines and close-up props: a full tank, dials and gauges, screens (monitor, old television, phone), flags.
Everything faces +x (the tank) or +z (props facing the camera by default); turn with yaw.

    M.tank(S, at, yaw, node="tank", color="#5f6b3c")      moving parts: tank, tank_turret (turn on y), tank_gun (tilt on z)
    M.gauge(S, at, yaw, name="boiler")                     moving part: boiler_needle (turn on z: -135 is empty, +135 is full)
    M.screen(S, at, yaw, kind="monitor"|"tv"|"phone", text="...", color="#7dffa8")
    M.flag(S, at, yaw, colors=("#c8352b", "#f4efe2", "#2c4a8c"), node="flag")    sway it with "rot" keys
"""
import math
import numpy as np
import cv2
import tex as T
import props as P
import rides as V
from kit import Mesh, box, cyl, lathe, sphere, sheet, tube, extrude, many, trs

INK = .03


def _mats(S):
    if "wood" not in S.mats:
        P.mats(S)
    V.mats(S)


def _node(S, node, at, yaw):
    """build in the node's own space when a node is given"""
    if node:
        if node not in S.nodes:
            S.node(node, at, (0, yaw, 0))
        return (0, 0, 0), 0
    return at, yaw


# ---------------------------------------------------------------- tank
def tank(S, at=(0, 0, 0), yaw=0, node="tank", color="#5f6b3c", mark=True, L=6.2, W=2.9):
    """a battle tank, about 6.2 m long, with linked tracks, road wheels, riveted plates, a turret and a gun"""
    _mats(S)
    node = node or "tank"
    key = "tankplate_" + color[1:]
    S.mat(key, "#ffffff", T.get(S.texdir, key, T.plates, color, 1024, 3, 4, 61, .18), 2.6, .55, .15, bump=.5)
    S.mat("tank_dark", "#%02x%02x%02x" % tuple(T.hx(color, .55)), rough=.6, metal=.2)
    S.mat("track_steel", "#3a3836", rough=.55, metal=.5)
    S.mat("tank_star", "#f2efe2", rough=.6)
    at, yaw = _node(S, node, at, yaw)
    R = trs(at, (0, yaw, 0))
    p = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    A = lambda m, mat, q=(0, 0, 0), r=(0, 0, 0), **k: S.add(m.move(q, r), mat, at, (0, yaw, 0), node=node, **k)
    half = L / 2 - .5
    for s in (-1, 1):                                             # tracks: link by link round the wheels
        z = s * (W / 2 - .33)
        loop = []
        for t in np.linspace(0, 1, 96, endpoint=False):
            a = 2 * math.pi * t
            x = (half if math.cos(a) > 0 else -half) + math.cos(a) * .42
            y = .46 + math.sin(a) * .42 * (1.0 if math.sin(a) > 0 else .98)
            loop.append((x, y, math.degrees(a)))
        A(many(box(.17, .07, .62, .012), [((x, y - .035, z), (0, 0, ang + 90), 1.0) for x, y, ang in loop]), "track_steel", ink=.006)
        for k, x in enumerate(np.linspace(-half + .25, half - .25, 6)):          # road wheels
            A(lathe([(.001, .02), (.33, .02), (.36, -.02), (.36, -.14), (.001, -.14)], 22), "tank_dark", (x, .42, z + s * .30), (90 * s, 0, 0), ink=.012)
            A(cyl(.10, .05, seg=12), "track_steel", (x, .42, z + s * .31), (90 * s, 0, 0))
        for x in (-half, half):                                   # drive sprocket and idler
            A(lathe([(.001, .02), (.40, .02), (.40, -.14), (.001, -.14)], 12), "tank_dark", (x, .46, z + s * .30), (90 * s, 0, 0), ink=.012)
        for x in np.linspace(-half + .9, half - .9, 3):           # return rollers on top
            A(cyl(.09, .14, seg=10), "track_steel", (x, .86, z + s * .25), (90 * s, 0, 0))
        A(box(L - .3, .07, .78, .02), key, (0, 1.0, z), ink=.016)                 # fender
        A(box(L - .6, .42, .06, .02), key, (0, .58, z + s * .42), ink=.012)       # side skirt
    hull = [(-L / 2, .7), (-L / 2, 1.62), (-L / 2 + .35, 1.78), (.9, 1.78), (L / 2, 1.08), (L / 2, .7)]
    A(extrude(hull, W - 1.3), key, ink=INK)
    A(box(L - .4, .2, W - .05, .03), key, (0, 1.0, 0), ink=.02)
    A(box(1.9, .07, 1.5, .02), "tank_dark", (-1.6, 1.78, 0), ink=.012)       # engine grille
    for zz in np.linspace(-.6, .6, 7):
        A(box(1.7, .03, .05, .01), "track_steel", (-1.6, 1.85, zz))
    for s in (-1, 1):
        A(lathe([(.001, 0), (.13, 0), (.15, .08), (.001, .1)], 14), "headlight", (L / 2 - .2, 1.25, s * .9), (0, 0, -90), ink=.01)
        A(box(.16, .26, .26, .03), "tank_dark", (L / 2 - .05, .85, s * .7), ink=.01)            # tow hooks
        A(box(1.2, .14, .2, .03), "wood_dark", (-.4, 1.08, s * (W / 2 - .02)), ink=.01)         # spare track/tool box on the fender
    tn, gn = node + "_turret", node + "_gun"
    S.node(tn, (-.1, 1.76, 0), (0, 0, 0), parent=node)
    S.add(lathe([(1.18, 0), (1.22, .12), (1.05, .62), (.75, .78), (.001, .8)], 30).move((0, 0, 0), (0, 0, 0), (1.15, 1, 1)), key, (0, 0, 0), node=tn, ink=INK)
    S.add(cyl(1.25, .08, seg=30), "tank_dark", (0, -.02, 0), node=tn)
    S.add(cyl(.36, .16, seg=18), key, (-.5, .76, .42), node=tn, ink=.014)              # commander's hatch
    S.add(cyl(.04, 1.1, seg=6), "track_steel", (-.9, .7, -.6), node=tn, ink=.006)        # aerial
    S.add(box(.5, .55, 1.0, .12), key, (1.18, .12, 0), node=tn, ink=.018)                # mantlet
    S.node(gn, (1.35, .40, 0), (0, 0, 0), parent=tn)
    S.add(cyl(.12, 3.0, .10, seg=16).move((0, 0, 0), (0, 0, -90)), key, (0, 0, 0), node=gn, ink=.018)
    S.add(cyl(.16, .35, seg=16).move((0, 0, 0), (0, 0, -90)), "tank_dark", (2.75, 0, 0), node=gn, ink=.012)
    if mark:
        for s in (-1, 1):
            S.add(_star(.34).move((0, 0, 0), (0, 0 if s > 0 else 180, 0)), "tank_star", (0, .4, s * 1.17), node=tn, shadow=False)
    rv = [(x, 1.6, s * (W / 2 - .63)) for x in np.linspace(-L / 2 + .4, .8, 12) for s in (-1, 1)]   # rivet rows
    A(many(sphere(.03, 6, 4), [(q, (0, 0, 0), 1.0) for q in rv]), "tank_dark", shadow=False)
    o = np.array(S.nodes[node]["at"]); y0 = S.nodes[node]["rot"][1]
    S.spot(node + "_top", (trs(o, (0, y0, 0)) @ [-.6, 2.6, 0, 1])[:3], y0)


def _star(r):
    a = np.linspace(0, 2 * math.pi, 11)[:-1] + math.pi / 2
    q = [(math.cos(u) * (r if k % 2 == 0 else r * .4), math.sin(u) * (r if k % 2 == 0 else r * .4)) for k, u in enumerate(a)]
    v = [[0, 0, .02]] + [[x, y, .02] for x, y in q]
    i = [[0, k + 1, (k + 1) % 10 + 1] for k in range(10)]
    return Mesh(np.array(v), np.array(i))


# ---------------------------------------------------------------- gauge
def _disc(r, n=40):
    a = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    v = np.vstack([[0, 0, 0], np.stack([np.cos(a) * r, np.sin(a) * r, a * 0], 1)])
    uv = np.vstack([[.5, .5], np.stack([.5 + .5 * np.cos(a), .5 + .5 * np.sin(a)], 1)])
    return Mesh(v, np.array([[0, k + 1, (k + 1) % n + 1] for k in range(n)]), uv=uv)


def _dial(n=512, zones=((0, .6, "#3fae5a"), (.6, .85, "#f2c23a"), (.85, 1, "#d8402c"))):
    x = np.zeros((n, n, 3), np.uint8)
    c = n // 2
    cv2.circle(x, (c, c), c - 2, (250, 246, 232), -1, cv2.LINE_AA)
    for a, b, col in zones:                                       # coloured arcs from -135 to +135 degrees
        cv2.ellipse(x, (c, c), (int(c * .78), int(c * .78)), -90, -135 + 270 * a, -135 + 270 * b, T.hx(col), int(c * .10), cv2.LINE_AA)
    for k in range(28):
        u = math.radians(-135 + 270 * k / 27 - 90)
        r0 = c * (.58 if k % 3 == 0 else .64)
        cv2.line(x, (int(c + math.cos(u) * r0), int(c + math.sin(u) * r0)), (int(c + math.cos(u) * c * .70), int(c + math.sin(u) * c * .70)), (40, 36, 44), 8 if k % 3 == 0 else 3, cv2.LINE_AA)
    cv2.circle(x, (c, c), c - 8, (70, 56, 40), 14, cv2.LINE_AA)
    return x


def gauge(S, at, yaw=0, name="gauge", r=.22, mat="brass"):
    """a round dial with green, yellow and red zones; spin <name>_needle on z from -135 (empty) to +135 (full) degrees"""
    _mats(S)
    S.mat("dialface", "#ffffff", T.get(S.texdir, "dialface", _dial), 1.0, .5)
    S.mat("needle_red", "#d8302a", rough=.4)
    S.mat("dialglass", "#ffffff", rough=.04, alpha=.10)
    R = trs(at, (0, yaw, 0))
    S.add(lathe([(.001, 0), (r + .05, 0), (r + .05, .06), (r + .02, .09), (.001, .09)], 30).move((0, 0, 0), (90, 0, 0)), mat, at, (0, yaw, 0), ink=.012)
    S.add(_disc(r), "dialface", (R @ [0, 0, .092, 1])[:3], (0, yaw, 0), shadow=False)
    S.node(name + "_needle", (R @ [0, 0, .10, 1])[:3], (0, yaw, 0))
    S.add(box(.018, r * .82, .008, .003), "needle_red", (0, 0, 0), node=name + "_needle", shadow=False)
    S.add(cyl(.03, .02, seg=10).move((0, 0, 0), (90, 0, 0)), mat, (R @ [0, 0, .1, 1])[:3], (0, yaw, 0), shadow=False)
    S.add(_disc(r * .98), "dialglass", (R @ [0, 0, .115, 1])[:3], (0, yaw, 0), shadow=False)


# ---------------------------------------------------------------- screens
def _screen_tex(text, color, w=768, h=576, lines=True):
    x = np.zeros((h, w, 3), np.uint8)
    x[:] = (10, 22, 16) if color.lower() in ("#7dffa8", "#5cff8a") else (14, 18, 34)
    col = T.hx(color)
    if lines:
        for y in range(0, h, 4):
            x[y] = (x[y] * .6).astype(np.uint8)
    y = int(h * .22)
    for row in (text or "").upper().split("\n")[:6]:
        s = min(2.6, (w * .86) / max(1, len(row) * 22))
        cv2.putText(x, row, (int(w * .07), y), cv2.FONT_HERSHEY_DUPLEX, s, col, 3, cv2.LINE_AA)
        y += int(56 * s + 20)
    g = cv2.GaussianBlur(x, (0, 0), 6)
    return cv2.addWeighted(x, 1, g, .8, 0)


def screen(S, at, yaw=0, kind="monitor", text="", color="#7dffa8", name=None):
    """a glowing screen with words on it: an office monitor, an old television on legs, or a phone in the hand (kind='phone', at = its middle)"""
    _mats(S)
    key = name or "screen_" + V.slug(text or kind)[:20] + color[1:]
    S.mat(key, "#ffffff", T.get(S.texdir, "sign_" + key, _screen_tex, text, color), 1.0, kind="glow", emit=1.3)
    S.mat("case_cream", "#e7dcc0", rough=.5)
    S.mat("case_dark", "#2e2b33", rough=.45)
    R = trs(at, (0, yaw, 0))
    q = lambda x, y, z: (R @ [x, y, z, 1])[:3]
    face = lambda w, h: Mesh([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, h, 0], [-w / 2, h, 0]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
    if kind == "monitor":
        S.add(box(.62, .50, .5, .05), "case_cream", q(0, .12, -.1), (0, yaw, 0), ink=.014)
        S.add(box(.25, .12, .25, .02), "case_cream", at, (0, yaw, 0), ink=.01)
        S.add(face(.5, .38), key, q(0, .18, .155), (0, yaw, 0), shadow=False)
    elif kind == "tv":
        for s in (-1, 1):
            for z in (-1, 1):
                S.add(cyl(.025, .5, .015, seg=6), "wood_dark", q(s * .32, 0, z * .18), (0, yaw, 0), ink=.006)
        S.add(box(.86, .66, .52, .06), "wood_red", q(0, .5, 0), (0, yaw, 0), ink=.018)
        S.add(face(.56, .46), key, q(-.08, .6, .265), (0, yaw, 0), shadow=False)
        for y in (.9, .75):
            S.add(cyl(.035, .04, seg=10).move((0, 0, 0), (90, 0, 0)), "brass", q(.32, y, .27), (0, yaw, 0), shadow=False)
        S.add(tube([(.1, 1.16, 0), (.35, 1.5, -.05)], .008, 4), "silver", at, (0, yaw, 0))
        S.add(tube([(-.1, 1.16, 0), (-.4, 1.46, -.02)], .008, 4), "silver", at, (0, yaw, 0))
    elif kind == "phone":
        S.add(box(.075, .15, .012, .01), "case_dark", q(0, -.075, 0), (0, yaw, 0), ink=.004)
        S.add(face(.064, .13), key, q(0, -.066, .0065), (0, yaw, 0), shadow=False)
    else:
        raise SystemExit(f"no screen kind {kind}; there are: monitor, tv, phone")
    S.lamp(q(0, .4 if kind != "phone" else 0, .6), color, .8 if kind != "phone" else .3, 2.5, ("night", "indoor", "dusk", "firenight", "tent", "shop"))


# ---------------------------------------------------------------- flag
def flag(S, at, yaw=0, colors=("#c8352b", "#f4efe2", "#2c4a8c"), h=6.0, w=1.8, node="flag", stripes="h", seed=1):
    """a pole with a flag in folds of cloth; the cloth is a node, so "rot" keys make it sway"""
    _mats(S)
    S.add(lathe([(.08, 0), (.06, .1), (.04, h), (.001, h + .02)], 12), "silver", at, ink=.012)
    S.add(sphere(.07, 10, 7), "gold", (at[0], at[1] + h + .04, at[2]), ink=.008)
    key = "flagcloth_" + "".join(c[1:] for c in colors) + stripes

    def paint(n=512):
        x = np.zeros((n, n, 3), np.uint8)
        k = len(colors)
        for i, c in enumerate(colors):
            if stripes == "h":
                x[i * n // k:(i + 1) * n // k] = T.hx(c)
            else:
                x[:, i * n // k:(i + 1) * n // k] = T.hx(c)
        return x
    S.mat(key, "#ffffff", T.get(S.texdir, key, paint), 1.0, .85)
    S.node(node, (at[0], at[1] + h - .1, at[2]), (0, yaw, 0))
    ph = np.random.default_rng(seed).uniform(0, 6)
    G = np.array([[[u * w, -v * w * .62, .14 * math.sin(u * 7 + ph + v) * u] for u in np.linspace(0, 1, 18)] for v in np.linspace(0, 1, 8)])
    m = sheet(G)
    m = Mesh(m.v, m.i, m.n, np.array([[u, 1 - v] for v in np.linspace(0, 1, 8) for u in np.linspace(0, 1, 18)]) * 1.0)
    S.add(m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv), key, (0, 0, 0), node=node, shadow=True, ink=.006)
