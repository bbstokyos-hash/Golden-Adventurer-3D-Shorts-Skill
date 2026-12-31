"""What stands on the deck of a war galley: tower, screens, awning, tackle, stores, and parts that stand close to the lens. Same axes as wargalley.py."""
import math

import numpy as np

import wargalley as G
import props as P
from kit import box, cyl, lathe, many, sag, sheet, sphere, tube

D, Q = G.DECK, G.POOP


def rope(p, r=.026, n=6): return tube(p, r, n)


def block(S, A, at):
    A(box(.13, .22, .09, .03), "gl_beam", (at[0], at[1] - .22, at[2]), ink=.010)
    A(cyl(.045, .11, .045, 10).move((0, 0, -.055), (90, 0, 0)), "gl_iron", (at[0], at[1] - .11, at[2]))


def jar(h=.95):
    q = np.array([(.001, 0), (.10, 0), (.13, .04), (.30, .42), (.32, .62), (.20, .82), (.13, .88), (.17, .97), (.17, 1.0), (.12, 1.0), (.10, .90), (.001, .86)])
    return lathe(q * [h, h], 20)


def coil(S, A, x, y, z, r=.32, turns=4, node=None):
    t = np.linspace(0, turns * 2 * math.pi, turns * 20)
    A(tube(np.stack([np.cos(t) * (r - .012 * t / 6.28), .045 + .05 * t / 6.28, np.sin(t) * (r - .012 * t / 6.28)], 1), .04, 7), "gl_rope", (x, y, z), ink=.008, **({"node": node} if node else {}))


def crate(A, x, y, z, w=.7, h=.6, yaw=0, node=None, lid=True):
    k = {"node": node} if node else {}
    A(box(w, h, w, .02), "gl_plank", (x, y, z), (0, yaw, 0), ink=.014, **k)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    for a in (-1, 1):
        for b in (-1, 1):
            u, v = a * (w / 2 - .02), b * (w / 2 - .02)
            A(box(.10, h + .03, .10, .015), "gl_beam", (x + u * c + v * s, y, z - u * s + v * c), (0, yaw, 0), ink=.008, **k)
    if lid: A(box(w + .06, .06, w + .06, .015), "gl_beam", (x, y + h, z), (0, yaw, 0), ink=.010, **k)


def sacks(A, x, y, z, n=3, s=1.0, seed=1):
    r = np.random.default_rng(seed)
    q = lathe([(.001, 0), (.24, .02), (.30, .16), (.27, .34), (.12, .46), (.07, .50), (.13, .58), (.001, .56)], 16)
    for k in range(n):
        A(q, "gl_hide", (x + (k - n / 2) * .44 * s, y, z + r.uniform(-.1, .1)), (r.uniform(-6, 6), r.uniform(0, 360), r.uniform(-10, 10)), ink=.012)


def dress(S, node="h0"):
    A = lambda m, mat, at=(0, 0, 0), rot=(0, 0, 0), ink=0.0, node=node, **k: S.add(m, mat, at, rot, ink=ink, edge=0, keep_ink=ink > 0, node=node, **k)
    zr = lambda x: -float(G.half(x)) + .10
    # ---- the far side: posts, a high top beam, crossed laths, hide screens laced between
    X = np.arange(-5.4, 8.5, 1.15)
    for k, x in enumerate(X):
        A(box(.13, 1.42, .12, .02), "gl_beam", (x, D, zr(x)), ink=.012)
        A(sphere(.085, 10, 7), "gl_gold", (x, D + 1.48, zr(x)), ink=.008)
        if k == len(X) - 1: break
        a, b = np.array([x, D, zr(x)]), np.array([X[k + 1], D, zr(X[k + 1])])
        A(tube([a + [0, 1.33, 0], b + [0, 1.33, 0]], .062, 8), "gl_oar", ink=.010)
        if k % 3 == 1:                                             # a hide screen
            u, v = np.meshgrid(np.linspace(.05, .95, 9), np.linspace(0, 1, 5))
            p = a + (b - a) * u[..., None] + [0, .72, .05] + np.array([0, .54, 0]) * v[..., None]
            p[..., 1] -= .05 * np.sin(np.pi * u) * (v > .5)
            p[..., 2] += .05 * np.sin(np.pi * u) * np.sin(np.pi * v)
            A(P.both(sheet(p)), "gl_hide")
            for q in np.linspace(.08, .92, 6):
                c = a + (b - a) * q
                A(tube([c + [0, 1.24, .08], c + [.03, 1.41, .0]], .014, 5), "gl_rope")
        else:
            for p, q in (((0, .74), (1, 1.26)), ((0, 1.26), (1, .74))):
                A(tube([a + (b - a) * p[0] + [0, p[1], 0], a + (b - a) * q[0] + [0, q[1], 0]], .026, 6), "gl_oar", ink=.006)
    # ---- fighting tower: closes the view towards the stern
    x0, z0, w, d, h = -7.15, -.95, 1.9, 1.75, 2.75
    A(box(w - .12, h - .3, d - .12, .02), "gl_plank", (x0, D, z0), ink=.018)
    for a in (-1, 1):
        for b in (-1, 1):
            A(box(.18, h, .18, .02), "gl_beam", (x0 + a * w / 2, D, z0 + b * d / 2), ink=.014)
    for y in (.08, 1.25, h - .30):
        for b in (-1, 1):
            A(box(w + .1, .16, .10, .02), "gl_beam", (x0, D + y, z0 + b * (d / 2 + .02)), ink=.010)
            A(box(.10, .16, d + .1, .02), "gl_beam", (x0 + b * (w / 2 + .02), D + y, z0), ink=.010)
    A(box(w + .5, .12, d + .5, .02), "gl_oar", (x0, D + h - .06, z0), ink=.014)
    for b in (-1, 1):                                              # teeth in red with a yellow foot
        for k in range(4):
            A(box(.36, .62, .11, .02), "gl_main_red", (x0 - .93 + k * .62, D + h + .06, z0 + b * (d / 2 + .20)), ink=.014)
            A(box(.11, .62, .36, .02), "gl_main_red", (x0 + b * (w / 2 + .20), D + h + .06, z0 - .84 + k * .56), ink=.014)
        A(box(w + .52, .22, .13, .02), "gl_band_red", (x0, D + h + .05, z0 + b * (d / 2 + .20)), ink=.012)
        A(box(.13, .22, d + .52, .02), "gl_band_red", (x0 + b * (w / 2 + .20), D + h + .05, z0), ink=.012)
    A(box(.72, 1.55, .08, .02), "gl_black", (x0 + w / 2 + .03, D + .02, z0 + .28), (0, 90, 0))      # a door on the side of the bow
    A(box(.92, .13, .16, .02), "gl_oar", (x0 + w / 2 + .05, D + 1.58, z0 + .28), (0, 90, 0), ink=.010)
    for k, a in enumerate((x0 - .45, x0 + .45)):                    # shields on the wall that we see
        A(G.shield(.36, 22), f"gl_sh_red{k}", (a, D + 1.82, z0 + d / 2 + .06), ink=.012)
    for a in (-.22, .22):
        A(tube([(x0 + a, D, z0 + d / 2 + .55), (x0 + a, D + h, z0 + d / 2 + .16)], .04, 7), "gl_oar", ink=.008)
    for k in range(8):
        q = (k + 1) / 9
        A(tube([(x0 - .25, D + h * q, z0 + d / 2 + .55 - .39 * q), (x0 + .25, D + h * q, z0 + d / 2 + .55 - .39 * q)], .030, 6), "gl_oar", ink=.006)
    # ---- stern: striped awning on gilt poles, chair, standards
    t = np.linspace(-1, 1, 25)
    for j in range(8):
        a, b = -12.4 + j * .36, -12.4 + (j + 1) * .36
        g = np.array([np.stack([t * 0 + x, Q + 2.05 + .30 * (1 - t * t) + .04 * math.sin(x * 5), t * 1.45], 1) for x in (a, b)])
        A(P.both(sheet(g)), "gl_main_red" if j % 2 == 0 else "gl_band_red")
    for x in (-12.4, -9.52):
        for sg in (-1, 1):
            A(tube([(x, Q, sg * 1.42), (x, Q + 2.05, sg * 1.42)], .055, 8), "gl_gold", ink=.010)
            A(sphere(.09, 10, 7), "gl_gold", (x, Q + 2.12, sg * 1.42), ink=.008)
    n = 25
    for sg in (-1, 1):                                             # fringe of hanging cloth tongues
        for k in range(12):
            A(box(.20, .24, .03, .01), "gl_gold" if k % 2 else "gl_main_red", (-12.28 + k * .245, Q + 1.82, sg * 1.45), ink=.006)
    A(box(.7, .10, .6, .02), "gl_beam", (-11.4, Q + .52, 0), ink=.012)
    A(box(.10, .95, .6, .03), "gl_main_red", (-11.74, Q + .55, 0), ink=.012)
    for a in (-.28, .28):
        for b in (-.24, .24): A(box(.08, .54, .08, .01), "gl_beam", (-11.4 + a, Q, b), ink=.008)
    # ---- mast foot, beam for the ropes, hanging coils
    mx = G.MASTX
    A(box(.95, .32, .95, .04), "gl_beam", (mx, D, 0), ink=.016)
    for y in (.45, .52, .59, 1.9, 1.97, 3.2, 3.27, 3.34):
        A(tube([(mx + math.cos(a) * .315, D + y, math.sin(a) * .315) for a in np.linspace(0, 2 * math.pi, 19)], .038, 6, caps=False), "gl_rope", ink=.006)
    yb, zb = D + 1.02, -.92
    for a in (-1, 1): A(box(.15, 1.2, .15, .02), "gl_beam", (1.7 + a * .95, D, zb), ink=.012)
    A(box(2.3, .15, .17, .03), "gl_oar", (1.7, yb, zb), ink=.014)
    for k in range(6):
        x = .82 + k * .35
        A(tube([(x, yb - .16, zb), (x, yb + .34, zb)], .03, 7), "gl_gold", ink=.007)
        if k % 2 == 0:                                             # a hank of rope over the pin
            t = np.linspace(0, 2 * math.pi, 22)
            for q in (0, .05): A(tube(np.stack([x + (.13 + q * .4) * np.sin(t), yb - .16 - .26 * (1 - np.cos(t)) + .30, zb + .12 + q + 0 * t], 1), .027, 6, caps=False), "gl_rope", ink=.006)
        top = (mx + .24, D + 9.2, (-3.6, -1.4, 1.2, 3.2, -2.5, 2.2)[k])
        if k in (0, 1, 4): A(rope([(x, yb + .2, zb), top], .022), "gl_rope")
    for x, z in ((-1.1, -2.0), (5.2, -2.2)):                        # hanging ropes with blocks from the yard
        A(rope([(mx + .24, D + 9.2, z * 1.3), (x, D + 2.4, z)], .026), "gl_rope", ink=.005)
        block(S, A, (x, D + 2.4, z))
        A(rope([(x, D + 2.18, z), (x + .05, D + 1.4, z)], .024), "gl_rope", ink=.005)
    # lanterns on brackets at the far rail
    for x in (-3.05, 7.3):
        A(tube([(x, D + 1.3, zr(x)), (x, D + 2.15, zr(x)), (x + .22, D + 2.25, zr(x) + .1)], .03, 6), "gl_iron", ink=.007)
        A(lathe([(.02, .40), (.10, .34), (.13, .26), (.13, .06), (.09, 0), (.001, 0)], 8), "gl_gold", (x + .22, D + 1.82, zr(x) + .1), ink=.010)
    # ---- stores
    for x, z, s in ((7.35, -1.55, 1.0), (7.0, -1.95, .85), (-4.0, 1.95, .8)): A(jar(.95 * s), "gl_hide", (x, D, z), ink=.014)
    crate(A, -5.55, D, -1.95, .66, .58, 6)
    crate(A, -5.5, D + .64, -1.95, .5, .42, -14)
    sacks(A, -4.6, D, -2.0, 2, seed=3)
    coil(S, A, .15, D + .02, -2.05, .30); coil(S, A, 7.9, D + .02, -1.35, .26)
    # ---- parts for the edge of the picture, close to the lens; parked until a shot sets them
    P0 = (0, -60, 0)
    for n_ in "abcde": S.node("fg" + n_, P0)
    B = lambda n_: (lambda *a, **k: A(*a, **{**k, "node": "fg" + n_}))
    a = B("a"); crate(a, 0, 0, 0, .9, .62, 0, "fga", False)
    for k, (x, z) in enumerate(((-.2, .12), (.2, -.1), (.12, .26))):
        a(sphere(.21, 18, 12), "gl_hide", (x, .66, z), ink=.014); a(cyl(.09, .10, .11, 14), "gl_hide", (x, .84, z), ink=.012)
    a = B("b"); coil(S, a, 0, 0, 0, .42, 5, "fgb"); a(cyl(.23, .46, .28, 18), "gl_plank", (.62, 0, .1), ink=.016)
    for y in (.06, .36): a(tube([(.62 + math.cos(q) * (.24 + y * .11), y, .1 + math.sin(q) * (.24 + y * .11)) for q in np.linspace(0, 6.284, 19)], .022, 5, caps=False), "gl_iron")
    a = B("c"); a(G.shield(.52, 26), "gl_sh_red1", (0, .52, 0), (-12, 0, 0), ink=.016)
    for k in range(3): a(tube([(-.5 + k * .1, 0, -.15), (-.75 + k * .22, 2.7, -.35)], .026, 7), "gl_oar", ink=.008)
    a = B("d"); a(tube([(-1.2, .2, 0), (1.2, .2, 0)], .20, 14), "gl_sail_red", ink=.016)
    for x in (-.8, -.1, .6): a(tube([(x, .2 + math.cos(q) * .215, math.sin(q) * .215) for q in np.linspace(0, 6.284, 19)], .026, 6, caps=False), "gl_rope", ink=.006)
    a = B("e"); a(rope([(0, 0, 0), (0, 3.0, 0)], .035, 8), "gl_rope", ink=.008); a(box(.20, .34, .15, .04), "gl_beam", (0, -.34, 0), ink=.014); a(cyl(.075, .18, .075, 14).move((0, 0, -.09), (90, 0, 0)), "gl_iron", (0, -.16, 0), ink=.006); a(rope([(0, -.34, 0), (.03, -1.2, .02)], .032, 8), "gl_rope", ink=.008)
    S.node("hidebox", P0)                                          # a tall stores chest that a grown general can duck behind
    crate(A, 0, 0, 0, 1.15, .98, 0, "hidebox")
    for a in (-.3, .3): A(box(.09, 1.0, .06, .015), "gl_iron", (a, .0, .575), ink=.006, node="hidebox")
    A(box(.2, .2, .07, .02), "gl_gold", (0, .72, .59), ink=.008, node="hidebox")
