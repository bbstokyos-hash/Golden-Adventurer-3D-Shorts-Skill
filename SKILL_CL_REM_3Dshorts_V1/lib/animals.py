"""More animals for the cast: ox, horse, duck and rooster. Side-on, facing left; flip = -1 turns them. The sheep and the camel are in puppet.py.

design keys: kind, seed, body_c, mane_c / wing_c / neck_c (accents), collar_c (horse: leather work collar)
"""
import math

import numpy as np

import puppet as pu

INK, OUT = pu.INK, pu.OUT


def _eye(P, e, r, bl, look=-.25):
    """dot eye with a white; bl = blink 0..1"""
    P.fill(pu.ring(*e, r * 1.28, r * 1.28 * max(.2, 1 - bl)), INK)
    P.fill(pu.ring(*e, r, r * max(.1, 1 - bl)), "#fffefb")
    P.fill(pu.ring(e[0] + r * look, e[1], r * .52, r * .58 * max(.1, 1 - bl)), INK)


def _flip(P, st):
    if st.get("flip", 1) < 0:
        pu._map(P.o, lambda q: q * [-1, 1])
    return P.o


def horse(d, st):
    """work horse, 2.1 m at the ears"""
    P = pu.Pen()
    spl, ring, shade, rot = pu.spl, pu.ring, pu.shade, pu.rot
    t, seed, bob = st["t"], d.get("seed", 1), st.get("bob", 0) * .7
    c, mane = d.get("body_c", "#a8623a"), d.get("mane_c", "#3a2620")
    lo, y0, feet = shade(c, .68), 1.12 + bob, st.get("feet")
    for i, x in enumerate((-.36, .42, -.24, .55)):                # far legs first, darker
        s_ = (i + i // 2) % 2
        dx, dy = feet[s_] if feet else (0, 0)
        dx = (dx - (.095 if s_ == 0 else -.095)) * 1.15 if feet else 0
        kn = np.array([x + dx * .45 + (.02 if x > 0 else -.03), .56 + dy * .8 + bob])
        ft = np.array([x + dx, .05 + dy])
        leg, col = spl([(x, y0 - .10), kn, ft], 20), lo if i < 2 else c
        P.line(leg, .165, INK, .092)
        P.line(leg, .132, col, .062)
        P.inked(np.array([[-.060, .085], [.052, .085], [.066, -.045], [-.098, -.045]]) + ft, "#fbf3e2", .012, seed + i)
        P.inked(np.array([[-.086, .0], [.060, .0], [.068, -.048], [-.104, -.048]]) + ft, "#3b3040", .010, seed + i)
    w = .05 * math.sin(t * 2.7)
    tail = np.vstack([spl([(.66, y0 + .20), (.90, y0 + .12), (.96 + w, y0 - .30), (.84 + w, y0 - .62)], 24), spl([(.84 + w, y0 - .62), (.78 + w * .6, y0 - .30), (.68, y0 + .04)], 18)])
    P.inked(tail, mane, OUT * .8, seed)
    nod = .035 * pu._n(seed + 2, t, 1.2) + st.get("pitch", 0) * .06
    hd = np.array([-1.00, y0 + .78 + nod])
    neck = np.vstack([spl([(-.16, y0 + .26), (-.46, y0 + .56), tuple(hd + [.20, .17])], 24), spl([tuple(hd + [-.02, -.12]), (-.74, y0 + .22), (-.60, y0 - .16)], 24)])
    P.inked(neck, c, OUT, seed)
    a = np.linspace(0, 2 * np.pi, 110, endpoint=False)
    br = 1 + .010 * math.sin(t * 2 + seed)
    dip = -.055 * np.exp(-((np.degrees(a) - 95) / 26) ** 2) + .035 * np.exp(-((np.degrees(a) - 40) / 22) ** 2)
    body = np.stack([np.cos(a) * .70, y0 + np.sin(a) * (.335 + dip) * br], 1)
    P.inked(body, c, OUT * 1.1, seed, l=[-.1, y0 + .34, .12, y0 - .36, lo])
    P.fill(np.vstack([spl([(-.62, y0 - .08), (-.56, y0 + .24), (-.20, y0 + .22)], 16), spl([(-.28, y0), (-.46, y0 - .18), (-.58, y0 - .12)], 16)]), c)     # neck flows into the chest
    for i in range(7):                                            # mane in separate locks
        u = i / 6
        p = np.array([-.22, y0 + .34]) * (1 - u) + (hd + [.20, .20]) * u + [-.07 * math.sin(u * math.pi), .07 * math.sin(u * math.pi)]
        q = np.array([.11 + .015 * math.sin(t * 3 + i), -.13])
        P.inked(np.vstack([spl([p + [-.07, .04], p + [.06, .07], p + q], 12), spl([p + q, p + [.02, -.05], p + [-.07, -.03]], 12)]), mane, OUT * .55, seed + i)
    if d.get("collar_c"):
        k = d["collar_c"]
        q = np.vstack([spl([(-.30, y0 + .40), (-.50, y0 + .12), (-.50, y0 - .24)], 20), spl([(-.34, y0 - .30), (-.34, y0 + .06), (-.16, y0 + .34)], 20)])
        P.inked(q, k, OUT * .85, seed)
        P.line(spl([(-.28, y0 + .32), (-.43, y0 + .06), (-.43, y0 - .20)], 16), .018, shade(k, 1.6), .008)
        P.line(spl([(-.38, y0 - .02), (.10, y0 - .05), (.72, y0 - .02)], 16), .052, INK)
        P.line(spl([(-.38, y0 - .02), (.10, y0 - .05), (.72, y0 - .02)], 16), .030, k)
    for s_ in (1, 0):
        ear = np.array([[-.045, 0], [.045, 0], [.018, .17], [-.004, .19]])
        P.inked(rot(ear, -.28 + .30 * s_) + hd + [.10 + .05 * s_, .15], lo if s_ else c, OUT * .7, seed)
    h = np.vstack([spl([(.20, .10), (.08, .19), (-.12, .11), (-.32, -.12), (-.42, -.27), (-.36, -.40), (-.22, -.40), (-.08, -.23), (.10, -.15), (.20, -.04)], 80)]) + hd
    P.inked(h, c, OUT, seed, l=[float(hd[0] - .1), float(hd[1] + .12), float(hd[0] + .02), float(hd[1] - .30), lo])
    P.fill(np.vstack([spl([(-.10, .10), (-.22, -.02), (-.35, -.20)], 16), spl([(-.31, -.21), (-.16, -.03), (-.04, .12)], 16)]) + hd, "#fbf3e2", k=h)
    P.fill(ring(*(hd + [-.32, -.33]), .13, .105, 30), shade(c, .52), k=h)
    P.fill(ring(*(hd + [-.375, -.285]), .016, .012, 14), INK)
    talk = st.get("viseme") not in (None, "flat") or st["face"]["mouth"] in ("oh", "shout", "laugh")
    if talk:
        P.inked(ring(*(hd + [-.25, -.385]), .075, .050, 24), "#5a1c2a", .012)
        P.fill(np.array([[-.30, -.352], [-.20, -.352], [-.20, -.375], [-.30, -.375]]) + hd, "#fffaf0")
    else:
        P.line(spl([hd + [-.39, -.355], hd + [-.29, -.345], hd + [-.20, -.325]], 14), .014, INK, .006)
    _eye(P, hd + [-.075, .045], .038, st.get("blink", 0))
    P.inked(np.vstack([spl([(.10, .20), (-.02, .20), (-.14, .05)], 14), spl([(-.14, .05), (-.02, .09), (.08, .10)], 14)]) + hd, mane, OUT * .55, seed)          # forelock
    return _flip(P, st)


def duck(d, st):
    """white farm duck, .62 m tall"""
    P = pu.Pen()
    spl, ring, shade, rot = pu.spl, pu.ring, pu.shade, pu.rot
    t, seed, bob = st["t"], d.get("seed", 1), st.get("bob", 0)
    c, feet = d.get("body_c", "#fffaf0"), st.get("feet")
    lo, y0 = pu.mixc(c, "#8d7fb8", .42), .22 + bob
    for i, x in enumerate((-.04, .07)):
        dx, dy = feet[i] if feet else (0, 0)
        dx = (dx - (.095 if i == 0 else -.095)) * .5 if feet else 0
        P.line([(x, y0 - .04), (x + dx, .03 + dy)], .034, INK)
        P.line([(x, y0 - .04), (x + dx, .03 + dy)], .016, "#f08a24")
        P.inked(np.array([[.03, .035], [-.09, .0], [.035, -.012]]) + [x + dx, .012 + dy], "#f08a24", .010)
    body = spl([(-.20, y0 + .10), (-.14, y0 - .06), (.06, y0 - .09), (.22, y0 + .02), (.37, y0 + .20), (.24, y0 + .16), (.06, y0 + .17), (-.10, y0 + .20), (-.20, y0 + .10)], 70)
    nod = .016 * pu._n(seed, t, 1.8)
    hd = np.array([-.17, y0 + .37 + nod])
    neck = np.vstack([spl([(-.20, y0 + .06), (-.225, y0 + .22), tuple(hd + [-.06, -.02])], 14), spl([tuple(hd + [.07, -.04]), (-.06, y0 + .24), (.02, y0 + .12)], 14)])
    P.inked(neck, c, OUT * .85, seed)
    P.inked(body, c, OUT * .9, seed)
    P.fill(spl([(-.17, y0 - .0), (-.02, y0 - .035), (.18, y0 + .02), (.34, y0 + .17), (.24, y0 + .02), (.06, y0 - .10), (-.14, y0 - .07), (-.17, y0)], 50), lo, k=body)
    P.line(body, OUT * .9)
    P.fill(np.vstack([spl([(-.17, y0 + .08), (-.17, y0 + .20)], 8), spl([(-.08, y0 + .22), (-.02, y0 + .08)], 8)]), c)
    f = .5 + .5 * math.sin(t * 26) if st["face"]["mouth"] in ("shout", "shock", "oh", "wavy") or st.get("bob", 0) > .03 else 0
    wing = rot(spl([(-.08, .05), (.06, .08), (.23, .02), (.14, -.05), (0, -.05), (-.08, .05)], 40), f * 1.1, (-.06, .03)) + [.02, y0 + .06]
    P.inked(wing, d.get("wing_c", shade(c, .92)), OUT * .7, seed)
    P.inked(ring(*hd, .098, .092, 40), c, OUT * .85, seed)
    open_ = .030 if st.get("viseme") not in (None, "flat") or f else .006
    P.inked(np.array([[-.07, -.030 - open_], [-.17, -.045 - open_], [-.16, -.066 - open_], [-.06, -.055 - open_]]) + hd, "#d86f16", .010)
    P.inked(spl([(-.07, .018), (-.15, -.006), (-.205, -.022), (-.17, -.040), (-.07, -.036), (-.07, .018)], 30) + hd, "#f6a02c", .011)
    _eye(P, hd + [-.030, .030], .024, st.get("blink", 0))
    return _flip(P, st)


def rooster(d, st):
    """farm rooster, .80 m tall"""
    P = pu.Pen()
    spl, ring, shade, rot = pu.spl, pu.ring, pu.shade, pu.rot
    t, seed, bob = st["t"], d.get("seed", 1), st.get("bob", 0)
    c, feet = d.get("body_c", "#c4522a"), st.get("feet")
    nk, y0 = d.get("neck_c", "#f0a63a"), .32 + bob
    for i, x in enumerate((-.03, .08)):
        dx, dy = feet[i] if feet else (0, 0)
        dx = (dx - (.095 if i == 0 else -.095)) * .55 if feet else 0
        q = np.array([x + dx, .02 + dy])
        for a_, b_ in (((x, y0 - .06), q), (q, q + [-.085, 0]), (q, q + [.05, 0])):
            P.line([a_, b_], .034, INK)
            P.line([a_, b_], .016, "#f2c230")
    for k, (a0, L, col) in enumerate(((.10, .34, "#2c5a52"), (.42, .40, "#3f8a78"), (.78, .40, "#24463f"), (1.12, .33, "#3f8a78"))):       # tail: four sickle feathers
        a_ = a0 + .04 * math.sin(t * 3 + k)
        p = np.array([.20, y0 + .10])
        e = p + [math.cos(a_) * L, math.sin(a_) * L]
        m = p + [math.cos(a_ + .45) * L * .62, math.sin(a_ + .45) * L * .62]
        P.inked(np.vstack([spl([p, m, e], 16), spl([e, (m + p) / 2 + [.055, -.01], p + [.02, -.07]], 14)]), col, OUT * .65, seed + k)
    body = spl([(-.21, y0 + .14), (-.17, y0 - .04), (0, y0 - .12), (.17, y0 - .03), (.27, y0 + .16), (.10, y0 + .12), (-.08, y0 + .20), (-.21, y0 + .14)], 70)
    P.inked(body, c, OUT * .9, seed, l=[0, float(y0 + .16), 0, float(y0 - .12), shade(c, .66)])
    hd = np.array([-.17, y0 + .37 + .018 * pu._n(seed, t, 2.2)])
    neck = np.vstack([spl([(-.24, y0 + .06), (-.25, y0 + .22), tuple(hd + [-.07, -.01])], 14), spl([tuple(hd + [.075, .0]), (-.05, y0 + .22), (.04, y0 + .10)], 14), [[-.03, y0 + .04], [-.07, y0 + .10], [-.11, y0 + .02], [-.15, y0 + .09], [-.19, y0 + .02]]])
    P.inked(neck, nk, OUT * .8, seed)
    for dx in (-.07, 0, .07):
        P.inked(ring(hd[0] + dx - .01, hd[1] + .105 - abs(dx) * .4, .046, .056, 20), "#e02f2b", OUT * .6, seed)
    P.inked(ring(*hd, .088, .086, 40), nk, OUT * .8, seed)
    P.inked(ring(hd[0] - .075, hd[1] - .100, .030, .052, 20), "#e02f2b", OUT * .55, seed)
    o = .035 if st.get("viseme") not in (None, "flat") or st["face"]["mouth"] in ("shout", "oh", "laugh", "wavy") else 0
    P.inked(np.array([[-.065, -.020 - o * .4], [-.150, -.040 - o], [-.065, -.052 - o * .6]]) + hd, "#d89a1c", .010)
    P.inked(np.array([[-.070, .030], [-.175, -.010], [-.070, -.026]]) + hd, "#f6c83a", .011)
    _eye(P, hd + [-.026, .026], .024, st.get("blink", 0))
    P.line([hd + [-.065, .066], hd + [.008, .050]], .014)
    f = .5 + .5 * math.sin(t * 24) if st["face"]["mouth"] in ("shout", "oh", "wavy") else 0
    wing = rot(spl([(-.10, .06), (.04, .08), (.18, .0), (.08, -.06), (-.06, -.04), (-.10, .06)], 40), f * 1.0, (-.07, .04)) + [.0, y0 + .04]
    P.inked(wing, d.get("wing_c", "#8c2f2a"), OUT * .7, seed)
    for k in (0, 1):
        P.line(rot(spl([(.0 + .06 * k, .03), (.05 + .06 * k, -.0), (.04 + .05 * k, -.035)], 8), f * 1.0, (-.07, .04)) + [0, y0 + .04], .010, INK, .004)
    return _flip(P, st)


def ox(d, st):
    """draught ox, 1.75 m at the horns, heavy front and a wooden yoke (yoke_c)"""
    P = pu.Pen()
    spl, ring, shade, rot = pu.spl, pu.ring, pu.shade, pu.rot
    t, seed, bob = st["t"], d.get("seed", 1), st.get("bob", 0) * .7
    c, lo = d.get("body_c", "#6b4a3a"), shade(d.get("body_c", "#6b4a3a"), .66)
    strain = .0 if st["face"]["mouth"] != "grid" else 1.0        # face "strain": head down, pulling
    y0, feet = .98 + bob - .05 * strain, st.get("feet")
    for i, x in enumerate((-.44, .44, -.30, .58)):                # far legs first, darker
        s_ = (i + i // 2) % 2
        dx, dy = feet[s_] if feet else (0, 0)
        dx = (dx - (.095 if s_ == 0 else -.095)) * .9 if feet else .16 * strain
        kn = np.array([x + dx * .45 + (.02 if x > 0 else -.03), .46 + dy * .8 + bob])
        ft = np.array([x + dx, .05 + dy])
        leg, col = spl([(x, y0 - .12), kn, ft], 20), lo if i < 2 else c
        P.line(leg, .200, INK, .118)
        P.line(leg, .164, col, .086)
        P.inked(np.array([[-.076, .030], [.070, .030], [.078, -.048], [-.100, -.048]]) + ft, "#2f2630", .011, seed + i)
    w = .07 * math.sin(t * 3.1)
    tail = spl([(.80, y0 + .22), (.96, y0 + .02), (.95 + w, y0 - .44)], 18)
    P.line(tail, .052, INK, .036)
    P.line(tail, .026, c, .014)
    P.inked(ring(.95 + w, y0 - .50, .042, .085, 22), "#2f2630", .012, seed)
    nod = .03 * pu._n(seed + 2, t, 1.2) + st.get("pitch", 0) * .06 - .20 * strain
    hd = np.array([-1.05, y0 + .34 + nod])
    neck = np.vstack([spl([(-.10, y0 + .34), (-.52, y0 + .52), tuple(hd + [.14, .20])], 24), spl([tuple(hd + [.02, -.16]), (-.78, y0 - .22), (-.50, y0 - .34)], 24)])
    P.inked(neck, c, OUT, seed, l=[-.6, y0 + .4, -.5, y0 - .35, lo])
    a = np.linspace(0, 2 * np.pi, 110, endpoint=False)
    br = 1 + .012 * math.sin(t * 2 + seed)
    hump = .075 * np.exp(-((np.degrees(a) - 118) / 20) ** 2) + .03 * np.exp(-((np.degrees(a) - 32) / 18) ** 2)
    body = np.stack([np.cos(a) * .84, y0 + np.sin(a) * (.40 + hump) * br], 1)
    P.inked(body, c, OUT * 1.1, seed, l=[-.1, y0 + .40, .10, y0 - .42, lo])
    P.fill(np.vstack([spl([(-.74, y0 - .12), (-.64, y0 + .28), (-.26, y0 + .30)], 16), spl([(-.34, y0), (-.52, y0 - .24), (-.68, y0 - .16)], 16)]), c)
    for x in (.18, .34, .50):                                     # ribs and haunch
        P.line(spl([(x, y0 + .18), (x + .05, y0 - .02), (x, y0 - .20)], 12), .012, lo, .004, k=body)
    k = d.get("yoke_c", "#c08a4a")
    P.line(spl([(-.50, y0 + .06), (.10, y0 - .02), (.86, y0 + .02)], 16), .058, INK)
    P.line(spl([(-.50, y0 + .06), (.10, y0 - .02), (.86, y0 + .02)], 16), .032, "#e0b878")
    q = np.vstack([spl([(-.40, y0 + .62), (-.56, y0 + .20), (-.52, y0 - .34)], 20), spl([(-.40, y0 - .34), (-.42, y0 + .18), (-.26, y0 + .58)], 20)])
    P.inked(q, k, OUT * .85, seed, l=[-.5, y0 + .5, -.4, y0 - .3, shade(k, .7)])
    P.line(spl([(-.36, y0 + .54), (-.49, y0 + .18), (-.47, y0 - .26)], 14), .014, shade(k, 1.4), .006)
    horn = lambda s_: np.vstack([spl([(-.07, .19), (-.20, .32), (-.23, .50), (-.12, .68)], 20), spl([(-.12, .68), (-.125, .50), (-.06, .37), (.07, .24)], 20)]) + [.10 * s_, -.02 * s_]
    P.inked(horn(1.2) + hd, "#d8ccb0", OUT * .8, seed)
    P.inked(rot(ring(0, 0, .135, .060, 26), -.35) + hd + [.22, .10], lo, OUT * .8, seed)
    h = np.vstack([spl([(.18, .12), (.08, .24), (-.12, .20), (-.30, .0), (-.44, -.18), (-.46, -.32), (-.34, -.40), (-.16, -.36), (.04, -.22), (.18, -.08)], 80)]) + hd
    P.inked(h, c, OUT, seed, l=[float(hd[0] - .1), float(hd[1] + .14), float(hd[0] + .04), float(hd[1] - .30), lo])
    P.fill(ring(*(hd + [-.36, -.28]), .15, .125, 30), "#e6cdb4", k=h)
    P.fill(ring(*(hd + [-.42, -.22]), .020, .015, 14), INK)
    P.inked(horn(0) + hd, "#f3ead4", OUT * .8, seed)
    if strain or st["face"]["mouth"] in ("oh", "shout", "laugh"):
        P.inked(ring(*(hd + [-.30, -.355]), .075, .040, 24), "#5a1c2a", .012)
        P.fill(np.array([[-.36, -.325], [-.24, -.325], [-.24, -.345], [-.36, -.345]]) + hd, "#fffaf0")
    else:
        P.line(spl([hd + [-.45, -.315], hd + [-.34, -.335], hd + [-.22, -.315]], 14), .014, INK, .006)
    if strain:                                                    # squeezed eye
        P.line(np.array([[-.16, .09], [-.08, .045], [-.16, .0]]) + hd, .022, INK)
    else:
        _eye(P, hd + [-.12, .045], .042, st.get("blink", 0))
        P.line(spl([hd + [-.19, .105], hd + [-.12, .125], hd + [-.05, .105]], 10), .016, INK, .006)
    for i in range(5):                                            # tuft between the horns
        P.line(spl([hd + [.06 - .035 * i, .23], hd + [.02 - .045 * i, .18], hd + [-.02 - .045 * i, .12]], 8), .034, INK, .006)
    return _flip(P, st)


KINDS = {"ox": ox, "horse": horse, "duck": duck, "rooster": rooster}
