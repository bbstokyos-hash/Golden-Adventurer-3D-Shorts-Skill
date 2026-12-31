"""Golden Adventurer (D04) — Master pure-code character style engine for SKILL_CL_REM_3Dshorts_V1.

Hooks cleanly onto `puppet.draw` and `puppet.relight` (following the `bold.py` pattern)
so every character in `lib/cast.py` and any project's `cast.json` automatically renders
in the Golden Adventurer cinematic Storytime look while preserving 100% of the skill's
animation flow (`acting.py`, `actions.py`, `bigmoves.py`, `takes.py`, `compile.py`,
all 18 `FACES`, lip-sync `viseme`, `blink`, `gx`/`gy`, front/3-4/back turnarounds,
skirts, and held props via `holds.py`).

Toggle: set environment variable `SHORT_CHAR_STYLE=classic` to fall back to the
original `puppet.py` drawing style at any time.
"""
import math
import os
import cv2
import numpy as np
import puppet as PU
import wardrobe as WR
import golden_wardrobe as GW

ring, spl, curve, rot, joint, shade, mixc = (
    PU.ring, PU.spl, PU.curve, PU.rot, PU.joint, PU.shade, PU.mixc
)

# Signature Golden Adventurer palette & outline constants
INK = "#2b1714"       # Rich espresso-plum ink
OUT = 0.023           # Clean bold cinematic outline weight
ENABLED = os.environ.get("SHORT_CHAR_STYLE", "golden").lower() != "classic"

# Keep originals so classic mode or animal fallback works cleanly
_ORIG_DRAW = PU.draw
_ORIG_RELIGHT = PU.relight


# ---------------------------------------------------------------------------
# Color & Geometry Helpers
# ---------------------------------------------------------------------------
def _lum(hex_c):
    r, g, b = PU._rgb(hex_c)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _pick_pants_color(d):
    if d.get("pants_c"):
        return d["pants_c"]
    outfit = d.get("outfit", "plain")
    bc = d.get("body_c", "#8a4829")
    skin = d.get("skin", "#fffaf0")
    if outfit in ("mawashi", "lifeguard", "boxer"):
        return skin
    if outfit in ("ballerina",):
        return "#f7e6ea"
    if outfit in ("suit", "tux", "magician", "barber"):
        return shade(bc, 0.72) if _lum(bc) > 0.25 else "#1f2336"
    if outfit in ("cardigan", "waistcoat"):
        return "#363345"
    if outfit in ("uniform", "soldier", "safari", "coat", "marine", "general", "envoy", "jumpsuit", "firesuit", "astronaut", "beekeeper", "biker", "snowboarder", "dinokid", "armor"):
        return shade(bc, 0.78)
    if outfit in ("overalls",):
        return shade(bc, 0.88)
    if outfit in ("seaman",):
        return "#263c5e"
    return "#2a3b59"  # Signature Golden Adventurer dark indigo denim


def _pick_shoe_style(d):
    outfit = d.get("outfit", "plain")
    if outfit in ("suit", "tux", "waistcoat", "magician", "barber", "royal", "envoy", "diva"):
        return ("dress", "#3b2319", "#c99557", "#d9b88c")
    if outfit in ("hoodie", "polo", "tracktop", "stripes", "skater", "rollerskater", "striker", "hippie", "boxer"):
        return ("sneaker", "#4f2818", "#f7edd7", "#e8c488")
    if outfit in ("astronaut", "beekeeper"):
        return ("boot", "#d6dce6", "#586070", "#f2c144")
    if outfit in ("armor",):
        return ("boot", "#6a7382", "#3a404c", "#c8d0dc")
    return ("boot", "#4f2818", "#c99557", "#f7edd7")


def _pick_sleeve_color(d):
    outfit = d.get("outfit", "plain")
    bc = d.get("body_c", "#8a4829")
    c2 = d.get("body_c2", "#f7edd7")
    skin = d.get("skin", "#fffaf0")
    if outfit in ("mawashi", "lifeguard", "boxer", "ballerina", "diva"):
        return skin
    if outfit in ("waistcoat", "vest", "overalls", "harness", "pharaoh"):
        return c2
    return bc


def tube_poly(pts, w0, w1=None):
    pts = np.asarray(pts, float)
    if w1 is None:
        w1 = w0
    ws = np.linspace(w0, w1, len(pts))
    t = np.zeros_like(pts)
    t[1:-1] = pts[2:] - pts[:-2]
    t[0] = pts[1] - pts[0]
    t[-1] = pts[-1] - pts[-2]
    t /= (np.hypot(t[:, 0], t[:, 1]) + 1e-9)[:, None]
    nm = np.stack([-t[:, 1], t[:, 0]], 1)
    left = pts + nm * (ws[:, None] * 0.5)
    right = (pts - nm * (ws[:, None] * 0.5))[::-1]
    a0 = math.atan2(nm[0, 1], nm[0, 0])
    cap0 = pts[0] + np.stack([np.cos(np.linspace(a0 + math.pi, a0, 8)), np.sin(np.linspace(a0 + math.pi, a0, 8))], 1) * (w0 * 0.5)
    a1 = math.atan2(nm[-1, 1], nm[-1, 0])
    cap1 = pts[-1] + np.stack([np.cos(np.linspace(a1, a1 - math.pi, 8)), np.sin(np.linspace(a1, a1 - math.pi, 8))], 1) * (w1 * 0.5)
    return np.vstack([left, cap1[1:-1], right, cap0[1:-1]])


def draw_out(P, poly, fill_c, out_w=OUT, seed=2, vary=0.09, ink=INK, **kw):
    if out_w > 0 and ink:
        P.fill(PU.grow(poly, out_w, seed, vary), ink)
    P.fill(poly, fill_c, **kw)


def hwrap(q, deg, hw):
    """Smooth custom-width head projection (supports wide hats/hair without clamping)."""
    q = np.asarray(q, float)
    r = math.radians(deg)
    shift = math.sin(r) * hw * 0.28
    sq = 0.88 + 0.12 * math.cos(r)
    return np.stack([q[:, 0] * sq + shift, q[:, 1]], 1)


# ---------------------------------------------------------------------------
# Skeleton Kinematics (100% faithful to puppet.py channels)
# ---------------------------------------------------------------------------
def compute_rig(d, st):
    seed = d.get("seed", 2)
    t = st.get("t", 0.0)
    view_in = st.get("view", "front")
    deg = st.get("yaw", 0.0) * PU.TURN
    if view_in == "back" and abs(deg) < 100:
        deg = 180.0 - deg
    phi = math.copysign(np.interp(abs(deg), [0, 45, 180, 315, 360], [0, 16, 180, 344, 360]), deg)
    view = "front" if math.cos(math.radians(deg)) > 0 else "back"
    bview = "front" if math.cos(math.radians(phi)) > 0 else "back"
    yaw = max(-1.0, min(1.0, math.sin(math.radians(deg)) / math.sin(math.radians(PU.TURN))))

    tall = d.get("tall", 1.0)
    wide = d.get("wide", 1.0)
    bH = PU.BODY_H * tall * 1.05
    bW = PU.BODY_W * (0.85 + 0.35 * wide) * 1.12
    leg = PU.LEG * d.get("legs", 1.0) * (0.96 + 0.04 * tall)
    sit = st.get("sit", 0.0)
    lean = st.get("lean", 0.0) + 0.008 * PU._n(seed, t, 1.1)
    arch = st.get("arch", 0.0) + lean * 0.16 + 0.003 * PU._n(seed + 11, t, 0.8)
    sq = 1.0 + st.get("stretch", 0.0)
    hip = np.array([
        st.get("sway", 0.0) + 0.005 * PU._n(seed + 3, t, 0.9),
        leg * (1.0 - 0.80 * sit) - st.get("crouch", 0.0) * 0.26 + st.get("bob", 0.0),
    ], float)
    hip = hip + [-0.30 * math.sin(lean) * (1 - sit), -0.10 * abs(math.sin(lean)) * (1 - sit)]
    ux, uy = math.sin(lean), math.cos(lean)
    br = (1.0 + 0.010 * math.sin(t * 2.1 + seed)) / math.sqrt(sq)

    def toB(q):
        q = np.asarray(q, float)
        y = q[:, 1] * sq
        x = q[:, 0] * br + arch * np.clip(y / max(bH, 1e-4), 0, 1.2) ** 2
        return hip + np.stack([ux * y + uy * x, uy * y - ux * x], 1)

    B = lambda x, y: toB([(x, y)])[0]
    so = st.get("stance", 0.0)
    feet = st.get("feet") or ((0.118 + 0.26 * sit + 0.24 * so, 0.0), (-0.118 - 0.26 * sit - 0.20 * so, 0.0))
    kn_ = st.get("knee") or (1, -1)
    turn = 1 if yaw > 0.35 else (-1 if yaw < -0.35 else 0)

    legs_data = []
    for i, ft in enumerate(() if st.get("no_legs") else feet):
        if ft is None:
            continue
        sd = 1 if i == 0 else -1
        fx, fy = ft
        h0 = B(sd * bW * 0.42, 0.04)
        kn, ank = joint(h0, (fx, fy + 0.036), leg * 0.505, leg * 0.505, kn_[i])
        td = st["toe"][i] if st.get("toe") else (turn or sd)
        legs_data.append((i, sd, h0, kn, ank, td))

    hands = st.get("hands") or PU.POSES["rest"]
    arms_data = []
    for i, (hx, hy) in enumerate(hands):
        sd = 1 if i == 0 else -1
        s0 = B(sd * bW * 0.86 + yaw * 0.012, bH * 0.82)
        e = B(hx * max(0.96, wide * 0.96), hy * tall * 1.05)
        if st.get("grip") and st["grip"][i]:
            held = float((st.get("grip_w") or (st.get("grip_k", 1),) * 2)[i])
            e = e + (np.array(st["grip"][i], float) - e) * held
        v = e - s0
        sm = lambda q: min(1.0, max(0.0, q)) ** 2 * (3.0 - 2.0 * min(1.0, max(0.0, q)))
        low = sm((-0.45 * abs(v[0]) - 0.05 - v[1]) / 0.14 + 0.5)
        crossing = sm((-hx * sd - 0.02) / 0.10) * sm((0.05 - v[1]) / 0.12 + 0.5)
        chin = 0 if st.get("prop") == "binoculars" else sm((0.22 - abs(hx)) / 0.07) * sm((hy - 0.42) / 0.10)
        bend = sd * (2 * max(low, crossing, chin) - 1) * st.get("bend", (1, 1))[i]
        al = 0.315 * d.get("arms", 1.0) * 1.04
        if st.get("elbow"):
            b_ = st.get("bend", (1, 1))[i]
            bend = st["elbow"][i] * (1 if abs(b_) == 2 else b_)
        if st.get("hang") and st["hang"][i]:
            bend = min((1, -1), key=lambda q: joint(s0, e, al, al, q)[0][1])
            if st["hang"][i] == 2:
                bend = bend * min(1.0, abs(float(v[0])) / 0.08)
        el, ha = joint(s0, e, al, al, bend)
        arms_data.append((i, sd, s0, el, ha))

    hw = PU.HEAD[0] * 1.12 * d.get("head_w", 1.0)
    hh = PU.HEAD[1] * 1.10
    hl = st.get("tilt", 0.0) + lean * 0.45 + 0.014 * PU._n(seed + 7, t, 1.3) + yaw * 0.05
    hc = B(yaw * 0.03, bH * 0.96) + np.array([math.sin(hl), math.cos(hl)]) * (hh * 0.90) + [0, 0.003 * math.sin(t * 2.1 + seed)]

    f_ = st.get("face")
    if isinstance(f_, str):
        f_ = PU.face(f_)
    elif not isinstance(f_, dict):
        f_ = PU.face("calm")

    return dict(
        seed=seed, t=t, deg=deg, phi=phi, yaw=yaw, view=view, bview=bview,
        bW=bW, bH=bH, leg=leg, wide=wide, tall=tall, sit=sit,
        hip=hip, toB=toB, B=B, legs=legs_data, arms=arms_data,
        hw=hw, hh=hh, hl=hl, hc=hc, face=f_,
    )


# ---------------------------------------------------------------------------
# Hands, Arms, Legs, Shoes & Held Props
# ---------------------------------------------------------------------------
def draw_hand(P, ha, el, sd, col, scale=1.14, peace=False, gripping=False):
    dv = ha - el
    dv /= (np.hypot(*dv) + 1e-6)
    ang = math.atan2(dv[1], dv[0])
    s = scale
    sc = shade(col, 0.88)
    palm = rot(ring(0.028 * s, 0.0, 0.054 * s, 0.048 * s, 20, sq=2.2), ang) + ha
    th = rot(ring(0.018 * s, sd * 0.048 * s, 0.036 * s, 0.022 * s, 14), ang + sd * 0.45) + ha
    if gripping:
        # Compact closed gripping fist centered right at the prop grip point ha!
        fist = rot(ring(0.004 * s, 0.0, 0.052 * s, 0.046 * s, 20, sq=2.3), ang) + ha
        kn1 = rot(ring(0.020 * s, sd * 0.018 * s, 0.024 * s, 0.016 * s, 12), ang) + ha
        kn2 = rot(ring(0.022 * s, -sd * 0.014 * s, 0.024 * s, 0.016 * s, 12), ang) + ha
        thg = rot(ring(-0.004 * s, sd * 0.040 * s, 0.032 * s, 0.020 * s, 14), ang + sd * 0.35) + ha
        for fp in (kn2, kn1, fist, thg):
            P.fill(PU.grow(fp, OUT * 0.70, 3, 0.06), INK)
        for fp, c_ in ((kn2, sc), (kn1, col), (fist, col), (thg, col)):
            P.fill(fp, c_)
        return
    if peace:
        f1 = rot(ring(0.094 * s, sd * 0.026 * s, 0.055 * s, 0.019 * s, 14), ang + sd * 0.20) + ha
        f2 = rot(ring(0.098 * s, -sd * 0.016 * s, 0.055 * s, 0.019 * s, 14), ang - sd * 0.12) + ha
        f3 = rot(ring(0.060 * s, -sd * 0.034 * s, 0.028 * s, 0.020 * s, 12), ang) + ha
        f4 = rot(ring(0.042 * s, -sd * 0.042 * s, 0.022 * s, 0.017 * s, 12), ang) + ha
        for fp in (f4, f3, f2, f1, th, palm):
            P.fill(PU.grow(fp, OUT * 0.72, 3, 0.06), INK)
        for fp, c_ in ((f4, sc), (f3, sc), (f2, col), (f1, col), (palm, col), (th, col)):
            P.fill(fp, c_)
        c0 = rot(np.array([[0.010 * s, sd * 0.024 * s], [0.038 * s, sd * 0.008 * s], [0.034 * s, -sd * 0.018 * s]]), ang) + ha
        P.line(c0, 0.007 * s, INK, 0.003 * s)
    else:
        f1 = rot(ring(0.068 * s, sd * 0.023 * s, 0.034 * s, 0.018 * s, 14), ang) + ha
        f2 = rot(ring(0.074 * s, 0.0, 0.035 * s, 0.018 * s, 14), ang) + ha
        f3 = rot(ring(0.064 * s, -sd * 0.023 * s, 0.031 * s, 0.017 * s, 14), ang) + ha
        for fp in (f3, f2, f1, th, palm):
            P.fill(PU.grow(fp, OUT * 0.72, 3, 0.06), INK)
        for fp, c_ in ((f3, sc), (f2, col), (f1, col), (palm, col), (th, col)):
            P.fill(fp, c_)
        c0 = rot(np.array([[0.014 * s, sd * 0.020 * s], [0.040 * s, sd * 0.004 * s], [0.032 * s, -sd * 0.018 * s]]), ang) + ha
        P.line(c0, 0.007 * s, INK, 0.003 * s)


def draw_shoe(P, ank, td, style, body_c, sole_c, accent_c):
    if style == "boot":
        sh = np.array([
            ank + [-td * 0.064, 0.102], ank + [td * 0.058, 0.098],
            ank + [td * 0.070, 0.026], ank + [td * 0.170, 0.004],
            ank + [td * 0.172, -0.036], ank + [-td * 0.070, -0.036],
        ])
        draw_out(P, sh, body_c, OUT * 0.86)
        P.fill(np.array([ank + [-td * 0.074, -0.012], ank + [td * 0.176, -0.012], ank + [td * 0.172, -0.038], ank + [-td * 0.074, -0.038]]), sole_c, k=sh)
        for ly in (0.072, 0.046):
            P.line([ank + [td * 0.018, ly], ank + [td * 0.062, ly - 0.006]], 0.010, accent_c, k=sh)
    elif style == "dress":
        sh = spl(np.array([
            ank + [-td * 0.062, 0.042], ank + [td * 0.056, 0.040],
            ank + [td * 0.168, 0.006], ank + [td * 0.164, -0.034],
            ank + [-td * 0.068, -0.034], ank + [-td * 0.062, 0.042]
        ]), 26)[:-1]
        draw_out(P, sh, body_c, OUT * 0.86)
        P.fill(np.array([ank + [-td * 0.072, -0.014], ank + [td * 0.170, -0.014], ank + [td * 0.166, -0.036], ank + [-td * 0.072, -0.036]]), "#24130d", k=sh)
        P.line([ank + [td * 0.030, 0.026], ank + [td * 0.100, 0.010]], 0.012, accent_c, a=0.75, k=sh)
    else:
        sh = spl(np.array([
            ank + [-td * 0.064, 0.046], ank + [td * 0.058, 0.044],
            ank + [td * 0.170, 0.012], ank + [td * 0.172, -0.032],
            ank + [-td * 0.070, -0.032], ank + [-td * 0.064, 0.046]
        ]), 26)[:-1]
        draw_out(P, sh, body_c, OUT * 0.86)
        P.fill(np.array([ank + [-td * 0.074, -0.012], ank + [td * 0.176, -0.012], ank + [td * 0.172, -0.036], ank + [-td * 0.074, -0.036]]), sole_c, k=sh)
        P.line([ank + [td * 0.035, 0.032], ank + [td * 0.108, 0.016]], 0.014, accent_c, k=sh)


def draw_arm(P, R, d, st, a, front=True, draw_hand_now=True):
    i, sd, s0, el, ha = a
    sl_c = _pick_sleeve_color(d)
    cuff_c = d.get("body_c2", "#f7edd7") if d.get("outfit") not in ("shirt", "apron") else shade(sl_c, 0.84)
    if d.get("outfit") in ("suit", "tux"):
        cuff_c = d.get("body_c2", "#ffffff")
    if d.get("outfit") == "aviator_hoodie":
        cuff_c = "#5c2c18"
    skin = d.get("skin", "#fffaf0")
    sp = tube_poly(spl([s0, el, ha], 16), 0.138, 0.108)
    draw_out(P, sp, sl_c if front else shade(sl_c, 0.84), OUT * 0.90)
    P.line([el + [-0.032, 0.016], el + [0.026, -0.012]], 0.010, INK, 0.004, k=sp)
    P.line([el + [-0.018, -0.020], el + [0.028, -0.032]], 0.008, INK, 0.003, k=sp)
    dv = ha - el; dv /= (np.hypot(*dv) + 1e-6); ang = math.atan2(dv[1], dv[0])
    if d.get("outfit") not in ("mawashi", "lifeguard", "boxer", "ballerina", "diva"):
        cuff = rot(ring(-0.022, 0, 0.032, 0.058, 16, sq=2.8), ang) + ha
        draw_out(P, cuff, cuff_c if front else shade(cuff_c, 0.86), OUT * 0.72)
    if draw_hand_now:
        has_prop = bool(st.get("prop"))
        is_peace = (not has_prop) and (R["view"] == "front") and (abs(ha[0] - R["hip"][0]) > R["bW"] * 1.45) and (ha[1] > R["hip"][1] + R["bH"] * 0.84)
        draw_hand(P, ha, el, sd, skin, scale=1.14, peace=is_peace, gripping=has_prop and i == st.get("prop_hand", 0))


# ---------------------------------------------------------------------------
# Layered Outfits (All 63 Native) & Body Wear Accessories (Delegated to golden_wardrobe.py)
# ---------------------------------------------------------------------------
def draw_clothes(Q, R, d, body):
    GW.draw_outfit(Q, R, d, body)
    GW.draw_body_wear(Q, R, d, body)


# ---------------------------------------------------------------------------
# All 37 Hairstyles & Headgear (11 Core + 26 Boldcast), Hats, 18 Faces & Lip-Sync Visemes
# ---------------------------------------------------------------------------
def draw_hair_under(H, R, d):
    if GW.draw_extra_hair_under(H, R, d):
        return
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    hair = d.get("hair", "none")
    hc = d.get("hair_c", "#4a2c1d")
    if hair == "long":
        back = hwrap(spl([
            (-hw * 1.18, hh * 0.40), (-hw * 1.24, -hh * 0.55), (-hw * 0.96, -hh * 1.24),
            (0.0, -hh * 1.18), (hw * 0.96, -hh * 1.24), (hw * 1.24, -hh * 0.55), (hw * 1.18, hh * 0.40)
        ], 36), deg, hw)
        draw_out(H, back, shade(hc, 0.84), OUT * 0.95)
    elif hair == "bun":
        draw_out(H, hwrap(ring(0.0, hh * 1.24, 0.155, 0.138, 22), deg, hw), hc, OUT * 0.96)
        draw_out(H, hwrap(ring(0.0, hh * 1.04, 0.115, 0.036, 16, sq=2.6), deg, hw), "#eba934", OUT * 0.72)
    elif hair == "wild":
        for a_ in np.linspace(-0.15, math.pi + 0.15, 11):
            cx, cy = math.cos(a_) * hw * 1.02, math.sin(a_) * hh * 1.00 + 0.04
            draw_out(H, hwrap(ring(cx, cy, 0.102, 0.092, 16), deg, hw), shade(hc, 0.86), OUT * 0.82)
    elif hair == "curly":
        for a_ in np.linspace(0.0, math.pi, 9):
            cx, cy = math.cos(a_) * hw * 1.02, math.sin(a_) * hh * 1.00 + 0.03
            draw_out(H, hwrap(ring(cx, cy, 0.105, 0.098, 18), deg, hw), shade(hc, 0.86), OUT * 0.82)
    elif hair == "spiky":
        pts = []
        for k in range(11):
            a_ = math.pi * (1.08 - k / 10.0 * 1.16)
            r_ = 1.26 if k % 2 == 0 else 0.96
            pts.append((math.cos(a_) * hw * r_, math.sin(a_) * hh * r_ + 0.06))
        pts += [(hw * 0.95, -0.05), (-hw * 0.95, -0.05)]
        draw_out(H, hwrap(pts, deg, hw), shade(hc, 0.86), OUT * 0.84)


def draw_hair_over(H, R, d, head):
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    hair = d.get("hair", "none")
    hc = d.get("hair_c", "#4a2c1d")
    hi = mixc(hc, "#ffffff", 0.28)
    if hair in ("none", None):
        return
    if hair in GW.EXTRA_HAIRS and (R["view"] == "front" or hair in ("bubble", "horns", "nemes", "jester", "dino", "veil", "backcap", "paper", "pompom", "helm", "swimcap")):
        GW.draw_extra_hair_over(H, R, d, head)
        return

    # Full back-of-head hair coverage when turned away!
    if R["view"] == "back":
        if hair == "bald":
            back_band = spl([(-hw * 1.02, hh * 0.24), (-hw * 0.92, -hh * 0.42), (0, -hh * 0.56), (hw * 0.92, -hh * 0.42), (hw * 1.02, hh * 0.24), (hw * 0.65, -hh * 0.05), (0, -hh * 0.10), (-hw * 0.65, -hh * 0.05)], 34)
            draw_out(H, back_band, hc, OUT * 0.82, k=head)
            return
        if hair == "long":
            dome = np.stack([np.cos(np.linspace(math.pi, 0, 20)) * hw * 1.12, np.sin(np.linspace(math.pi, 0, 20)) * hh * 1.12], 1)
            tail = spl([(hw * 1.12, 0.0), (hw * 1.18, -hh * 0.62), (hw * 0.90, -hh * 1.18), (0.0, -hh * 1.14), (-hw * 0.90, -hh * 1.18), (-hw * 1.18, -hh * 0.62), (-hw * 1.12, 0.0)], 28)
            full = np.vstack([dome, tail[1:-1]])
            draw_out(H, full, hc, OUT * 0.92)
            H.line(curve((-hw * 0.50, hh * 0.56), (0, hh * 0.72), (hw * 0.50, hh * 0.56), 14), 0.022, hi, a=0.50, k=full)
            return
        dome = np.stack([np.cos(np.linspace(math.pi * 1.12, -math.pi * 0.12, 26)) * hw * 1.06, np.sin(np.linspace(math.pi * 1.12, -math.pi * 0.12, 26)) * hh * 1.08], 1)
        nape = spl([(hw * 0.98, -hh * 0.36), (hw * 0.58, -hh * 0.60), (0.0, -hh * 0.66), (-hw * 0.58, -hh * 0.60), (-hw * 0.98, -hh * 0.36)], 18)
        back_cap = np.vstack([dome, nape[1:-1]])
        draw_out(H, back_cap, hc, OUT * 0.92)
        H.line(curve((-hw * 0.48, hh * 0.56), (0, hh * 0.70), (hw * 0.48, hh * 0.56), 14), 0.020, hi, a=0.48, k=back_cap)
        if hair == "bun":
            draw_out(H, ring(0.0, hh * 1.12, 0.165, 0.145, 22), hc, OUT * 0.94)
            draw_out(H, ring(0.0, hh * 0.94, 0.118, 0.036, 16, sq=2.6), "#eba934", OUT * 0.72)
        return

    if hair == "wild":
        for cx, cy, rx, ry in [(-0.23, 0.26, 0.102, 0.078), (-0.08, 0.32, 0.118, 0.086), (0.09, 0.31, 0.118, 0.086), (0.24, 0.24, 0.098, 0.075)]:
            p = hwrap(ring(cx, cy, rx, ry, 20), deg, hw)
            draw_out(H, p, hc, OUT * 0.82)
            H.line(hwrap(curve((cx - rx * 0.45, cy + ry * 0.15), (cx, cy + ry * 0.42), (cx + rx * 0.45, cy + ry * 0.10), 10), deg, hw), 0.014, hi, a=0.65, k=p)
    elif hair == "curly":
        for cx, cy, rx, ry in [(-0.25, 0.22, 0.096, 0.082), (-0.11, 0.29, 0.110, 0.088), (0.06, 0.30, 0.112, 0.088), (0.22, 0.24, 0.096, 0.080)]:
            p = hwrap(ring(cx, cy, rx, ry, 20), deg, hw)
            draw_out(H, p, hc, OUT * 0.84)
            H.fill(hwrap(ring(cx - rx * 0.22, cy + ry * 0.22, rx * 0.34, ry * 0.24, 12), deg, hw), hi, a=0.45, k=p)
    elif hair == "bun":
        bangs = hwrap(spl([
            (-hw * 1.04, hh * 0.04), (-hw * 0.96, hh * 0.86), (0, hh * 1.12),
            (hw * 0.96, hh * 0.86), (hw * 1.04, hh * 0.04), (hw * 0.82, hh * 0.34),
            (hw * 0.45, hh * 0.56), (0.0, hh * 0.68), (-hw * 0.45, hh * 0.56), (-hw * 0.82, hh * 0.34)
        ], 38), deg, hw)
        draw_out(H, bangs, hc, OUT * 0.88)
        H.line(hwrap(curve((-hw * 0.52, hh * 0.78), (0, hh * 0.92), (hw * 0.52, hh * 0.78), 14), deg, hw), 0.020, hi, a=0.55, k=bangs)
    elif hair == "long":
        bangs = hwrap(spl([
            (-hw * 1.06, hh * 0.14), (-hw * 0.96, hh * 0.92), (0, hh * 1.14),
            (hw * 0.96, hh * 0.92), (hw * 1.06, hh * 0.14), (hw * 0.72, hh * 0.48),
            (hw * 0.22, hh * 0.38), (-hw * 0.08, hh * 0.62), (-hw * 0.66, hh * 0.42)
        ], 36), deg, hw)
        draw_out(H, bangs, hc, OUT * 0.88)
        H.line(hwrap(curve((-hw * 0.54, hh * 0.82), (0, hh * 0.96), (hw * 0.54, hh * 0.82), 14), deg, hw), 0.020, hi, a=0.55, k=bangs)
    elif hair == "slick":
        cap = hwrap(spl([
            (-hw * 1.04, hh * 0.08), (-hw * 0.96, hh * 0.90), (-hw * 0.22, hh * 1.16),
            (hw * 0.55, hh * 1.14), (hw * 1.02, hh * 0.78), (hw * 1.04, hh * 0.08),
            (hw * 0.84, hh * 0.36), (hw * 0.46, hh * 0.56), (-hw * 0.25, hh * 0.48), (-hw * 0.82, hh * 0.42)
        ], 40), deg, hw)
        draw_out(H, cap, hc, OUT * 0.88)
        H.line(hwrap(curve((-hw * 0.46, hh * 0.86), (hw * 0.12, hh * 0.98), (hw * 0.62, hh * 0.82), 14), deg, hw), 0.022, hi, a=0.65, k=cap)
    elif hair == "swoop":
        sw = hwrap(spl([
            (-hw * 1.04, hh * 0.10), (-hw * 0.98, hh * 0.88), (-hw * 0.30, hh * 1.24),
            (hw * 0.60, hh * 1.20), (hw * 1.10, hh * 0.76), (hw * 1.02, hh * 0.10),
            (hw * 0.82, hh * 0.42), (hw * 0.42, hh * 0.54), (-hw * 0.16, hh * 0.38), (-hw * 0.78, hh * 0.46)
        ], 40), deg, hw)
        draw_out(H, sw, hc, OUT * 0.90)
        H.line(hwrap(curve((-hw * 0.48, hh * 0.90), (hw * 0.12, hh * 1.06), (hw * 0.66, hh * 0.86), 14), deg, hw), 0.020, hi, a=0.60, k=sw)
    elif hair == "bowl":
        bw = hwrap(spl([(-hw * 1.06, hh * 0.30), (-hw * 0.98, hh * 0.94), (0, hh * 1.16), (hw * 0.98, hh * 0.94), (hw * 1.06, hh * 0.30), (hw * 0.55, hh * 0.36), (0, hh * 0.38), (-hw * 0.55, hh * 0.36)], 36), deg, hw)
        draw_out(H, bw, hc, OUT * 0.90)
        H.line(hwrap(curve((-hw * 0.58, hh * 0.76), (0, hh * 0.88), (hw * 0.58, hh * 0.76), 14), deg, hw), 0.020, hi, a=0.55, k=bw)
    elif hair == "spiky":
        sp = hwrap([(-hw * 1.02, hh * 0.32), (-hw * 0.92, hh * 0.98), (-hw * 0.44, hh * 1.28), (-hw * 0.12, hh * 0.96), (hw * 0.18, hh * 1.32), (hw * 0.52, hh * 0.96), (hw * 0.94, hh * 1.12), (hw * 1.02, hh * 0.32), (hw * 0.58, hh * 0.56), (0.04, hh * 0.38), (-hw * 0.52, hh * 0.56)], deg, hw)
        draw_out(H, sp, hc, OUT * 0.88)
    elif hair == "short":
        sh = hwrap(spl([
            (-hw * 1.02, hh * 0.16), (-hw * 0.94, hh * 0.92), (0, hh * 1.16),
            (hw * 0.94, hh * 0.92), (hw * 1.02, hh * 0.16), (hw * 0.64, hh * 0.56),
            (0.0, hh * 0.52), (-hw * 0.64, hh * 0.56)
        ], 34), deg, hw)
        draw_out(H, sh, hc, OUT * 0.88)
        H.line(hwrap(curve((-hw * 0.48, hh * 0.86), (0, hh * 0.98), (hw * 0.48, hh * 0.86), 12), deg, hw), 0.018, hi, a=0.55, k=sh)
    elif hair == "bald":
        for sd in (-1, 1):
            tuft = hwrap(spl([
                (sd * hw * 0.86, hh * 0.38), (sd * hw * 1.05, hh * 0.30),
                (sd * hw * 1.04, hh * 0.02), (sd * hw * 0.90, -hh * 0.06),
                (sd * hw * 0.94, hh * 0.16)
            ], 20), deg, hw)
            draw_out(H, tuft, hc, OUT * 0.72)
        H.fill(hwrap(ring(hw * 0.30, hh * 0.56, 0.095, 0.048, 16), deg, hw), "#ffffff", a=0.72, k=head)
    else:
        sh = hwrap(spl([(-hw * 1.02, hh * 0.32), (-hw * 0.90, hh * 0.96), (0, hh * 1.18), (hw * 0.90, hh * 0.96), (hw * 1.02, hh * 0.32), (0, hh * 0.54)], 30), deg, hw)
        draw_out(H, sh, hc, OUT * 0.88)


def draw_hat(H, R, d, head):
    GW.draw_hat(H, R, d, head)


def _draw_mouth(H, shape, mx, my, s, deg, hw):
    """Golden Adventurer expressive mouths + all 5 compile.py lip-sync visemes."""
    w = 0.064 * s
    dark, tongue, tooth = "#36161b", "#e36270", "#fffdf8"
    W = lambda q: hwrap(q, deg, hw)

    if shape == "flat":
        # Clean closed Storytime neutral mouth / MBP viseme
        H.line(W(spl([(mx - w * 0.88, my), (mx, my - 0.012), (mx + w * 0.88, my + 0.004)], 14)), 0.025, INK)
    elif shape == "line":
        H.line(W([[mx - w * 0.95, my + 0.002], [mx + w * 0.95, my + 0.002]]), 0.024, INK)
    elif shape == "side":
        H.line(W(curve((mx - w * 0.35, my - 0.010), (mx + w * 0.45, my + 0.012), (mx + w * 1.10, my + 0.004), 14)), 0.024, INK)
    elif shape == "smirk":
        H.line(W(spl([(mx - w * 0.78, my - 0.006), (mx + w * 0.12, my - 0.020), (mx + w * 0.95, my + 0.024)], 16)), 0.026, INK)
    elif shape == "smile":
        H.line(W(spl([(mx - w * 1.15, my + 0.014), (mx, my - 0.034), (mx + w * 1.22, my + 0.022)], 18)), 0.028, INK)
    elif shape == "frown":
        H.line(W(spl([(mx - w * 1.02, my - 0.024), (mx, my + 0.022), (mx + w * 1.02, my - 0.024)], 16)), 0.027, INK)
    elif shape == "wave":
        tt = np.linspace(-1, 1, 24)
        H.line(W(np.stack([mx + tt * w * 1.05, my + 0.014 * np.sin(tt * 6.2)], 1)), 0.022, INK)
    elif shape == "oh":
        m = W(ring(mx, my - 0.010, 0.040 * s, 0.050 * s, 24, sq=2.2))
        draw_out(H, m, dark, 0.014)
        H.fill(W(ring(mx, my - 0.034, 0.024 * s, 0.018 * s, 14)), tongue, k=m)
    elif shape == "open":
        m = W(ring(mx, my - 0.012, 0.056 * s, 0.038 * s, 24, sq=2.4))
        draw_out(H, m, dark, 0.014)
        H.fill(W(ring(mx, my - 0.032, 0.034 * s, 0.018 * s, 14)), tongue, k=m)
    elif shape in ("laugh", "shout"):
        h_ = (0.088 if shape == "laugh" else 0.096) * s
        ww = (1.42 if shape == "laugh" else 1.12) * w
        if shape == "laugh":
            m = W(spl([(mx - ww, my + 0.016), (mx + ww, my + 0.016), (mx + ww * 0.78, my - h_ * 0.72), (mx, my - h_), (mx - ww * 0.78, my - h_ * 0.72)], 28))
        else:
            m = W(spl([(mx - ww * 0.85, my + 0.024), (mx + ww * 0.85, my + 0.024), (mx + ww, my - h_ * 0.70), (mx, my - h_), (mx - ww, my - h_ * 0.70)], 28))
        draw_out(H, m, dark, 0.014)
        H.fill(W(ring(mx, my - h_ * 0.78, ww * 0.56, h_ * 0.34, 16)), tongue, k=m)
        cut = my - h_ * (0.18 if shape == "laugh" else 0.10)
        H.fill(W([[mx - ww * 1.2, my + 0.05], [mx + ww * 1.2, my + 0.05], [mx + ww * 1.2, cut], [mx - ww * 1.2, cut]]), tooth, k=m)
    elif shape in ("teeth", "grid"):
        ww = (1.45 if shape == "teeth" else 1.12) * w
        h_ = (0.056 if shape == "teeth" else 0.062) * s
        if shape == "grid":
            m = W(ring(mx, my - 0.008, ww, h_ * 0.70, 28, sq=3.4))
            draw_out(H, m, tooth, 0.014)
            H.line(W([[mx - ww, my - 0.008], [mx + ww, my - 0.008]]), 0.009, INK, k=m)
            for q in (-0.5, 0.0, 0.5):
                H.line(W([[mx + q * ww, my - h_], [mx + q * ww, my + h_]]), 0.008, INK, k=m)
        else:
            # Bright charismatic cartoon teeth grin (subtle upward corners)
            up = spl([(mx - ww, my + 0.016), (mx, my + 0.008), (mx + ww, my + 0.016)], 16)
            lo = spl([(mx + ww, my + 0.016), (mx + ww * 0.65, my - h_ * 0.74), (mx, my - h_ * 0.88), (mx - ww * 0.65, my - h_ * 0.74), (mx - ww, my + 0.016)], 20)
            m = W(np.vstack([up, lo[1:-1]]))
            draw_out(H, m, tooth, 0.014)
            H.line(W([[mx - ww, my - h_ * 0.34], [mx + ww, my - h_ * 0.34]]), 0.008, INK, k=m)
            for q in (-0.52, 0.0, 0.52):
                H.line(W([[mx + q * ww, my + 0.03], [mx + q * ww, my - h_]]), 0.007, INK, a=0.65, k=m)
    else:
        H.line(W(spl([(mx - w, my), (mx, my - 0.022), (mx + w, my + 0.006)], 16)), 0.026, INK)


def draw_face(H, R, d, st, head):
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    skin = d.get("skin", "#fffaf0")
    f = R["face"]
    eyes_mode = f.get("eyes", "lid")
    blink = st.get("blink", 0.0)
    lid = f.get("lid", 0.66) * (1.0 - blink)
    ang = f.get("ang", 0.0)
    lift = f.get("lift", 0.0)
    odd = f.get("odd", 0.0)
    mouth_shape = st.get("viseme") or f.get("mouth", "flat")

    bc = d.get("brow_c") or d.get("hair_c") or INK
    if _lum(bc) > 0.65:
        bc = shade(bc, 0.52)

    cx = st.get("gx", 0.0) * 0.018
    cy = st.get("gy", 0.0) * 0.018 + st.get("pitch", 0.0) * 0.04
    ey = cy - 0.006

    # Rosy Golden Adventurer cheek warmth + optional blush/flush/freckles/stubble
    for sd in (-1, 1):
        H.fill(hwrap(ring(cx + sd * 0.195, ey - 0.062, 0.050, 0.028, 16), deg, hw), "#ed8c72", a=0.38, k=head)
    if st.get("flush"):
        H.fill(head, "#e0453a", a=0.45 * st["flush"], k=head)
    if d.get("freckles"):
        for sd in (-1, 1):
            for dx, dy in ((-0.024, 0.005), (0.0, -0.008), (0.024, 0.004)):
                H.fill(hwrap(ring(cx + sd * 0.17 + dx, ey - 0.056 + dy, 0.007, 0.007, 8), deg, hw), "#b5694c", k=head)
    if d.get("stubble"):
        for i in range(60):
            a_, r_ = i * 2.399, 0.14 * math.sqrt((i % 30) / 30.0)
            H.fill(hwrap(ring(math.cos(a_) * r_ * 1.15, -0.145 + math.sin(a_) * r_ * 0.58, 0.004, 0.004, 6), deg, hw), "#8a7874", k=head)

    # Full beard behind mouth if present
    beard_c = d.get("beard_c") or d.get("hair_c") or "#3b2a22"
    if d.get("beard") == "full":
        bd = hwrap(spl([(-hw * 0.88, -0.04), (-hw * 0.78, -hh * 0.78), (0, -hh * 1.04), (hw * 0.78, -hh * 0.78), (hw * 0.88, -0.04), (hw * 0.55, -0.09), (0, -0.05), (-hw * 0.55, -0.09)], 36), deg, hw)
        draw_out(H, bd, beard_c, OUT * 0.80, k=head)
    elif d.get("beard") == "goatee":
        gt = hwrap(spl([(-0.088, -0.12), (0.088, -0.12), (0.068, -0.24), (0.0, -0.27), (-0.068, -0.24)], 22), deg, hw)
        draw_out(H, gt, beard_c, OUT * 0.65)

    # Eyes (supports ALL 7 puppet.py eye modes + blink + gaze!)
    gx, gy = st.get("gx", 0.0) * 0.014, st.get("gy", 0.0) * 0.012
    for sd in (-1, 1):
        ex = cx + sd * 0.112
        if blink > 0.72 or eyes_mode == "shut" or (eyes_mode not in ("arc", "squeeze", "wink") and lid < 0.16):
            H.line(hwrap(curve((ex - 0.056, ey + 0.006), (ex, ey - 0.018), (ex + 0.056, ey + 0.006), 14), deg, hw), 0.025, INK)
        elif eyes_mode == "ring" and lid > 0.35:
            ew = hwrap(ring(ex, ey, 0.066, 0.072, 26), deg, hw)
            draw_out(H, ew, "#fffdf8", 0.017)
            H.fill(hwrap(ring(ex + gx * 1.5, ey + gy * 1.4, 0.022, 0.024, 16), deg, hw), INK, k=ew)
            H.fill(hwrap(ring(ex + gx * 1.5 - 0.008, ey + gy * 1.4 + 0.008, 0.008, 0.008, 10), deg, hw), "#ffffff", k=ew)
        elif eyes_mode == "arc":
            H.line(hwrap(curve((ex - 0.058, ey - 0.012), (ex, ey + 0.054), (ex + 0.058, ey - 0.012), 16), deg, hw), 0.028, INK)
        elif eyes_mode == "squeeze":
            H.line(hwrap([(ex + sd * 0.044, ey + 0.036), (ex - sd * 0.038, ey), (ex + sd * 0.044, ey - 0.036)], deg, hw), 0.024, INK)
        elif eyes_mode == "wink" and sd > 0:
            H.line(hwrap(curve((ex - 0.056, ey - 0.010), (ex, ey + 0.034), (ex + 0.058, ey - 0.014), 14), deg, hw), 0.027, INK)
        elif eyes_mode == "dot":
            e = hwrap(ring(ex + gx, ey + gy, 0.040, 0.052, 22), deg, hw)
            H.fill(e, INK)
            H.fill(hwrap(ring(ex + gx - 0.012, ey + gy + 0.016, 0.014, 0.014, 10), deg, hw), "#ffffff", k=e)
        else:
            # Iconic Golden Adventurer bold half-lidded Storytime eyes!
            ry = 0.064
            eye = hwrap(ring(ex + gx, ey, 0.056, ry, 26), deg, hw)
            top_y = ey + ry * (2.0 * min(lid, 1.0) - 0.86)
            slope = ang * sd * 0.36
            H.fill(eye, INK)
            # Crisp lid cutoff line rotated by expression anger/sadness
            p_l = [ex - 0.078, top_y - slope * 0.078]
            p_r = [ex + 0.078, top_y + slope * 0.078]
            lid_mask = hwrap(np.array([p_l, p_r, [ex + 0.082, ey + 0.13], [ex - 0.082, ey + 0.13]]), deg, hw)
            H.fill(lid_mask, skin, k=head)
            H.line(hwrap([p_l, p_r], deg, hw), 0.025, INK)
            H.fill(hwrap(ring(ex + gx - 0.015, min(ey + 0.004, top_y - 0.018), 0.014, 0.014, 10), deg, hw), "#ffffff", a=0.88, k=eye)

        # Expressive Golden Adventurer eyebrows (react to ang, lift, odd!)
        hi = lift * 1.1 + (odd * 1.15 if sd > 0 else -odd * 0.30)
        by = ey + 0.106 + hi
        if abs(ang) < 0.08 and odd == 0 and eyes_mode in ("lid", "wink") and f.get("mouth") in ("smile", "smirk"):
            # Signature charismatic cocked brow for happy/smug
            if sd < 0:
                H.line(hwrap([[ex - 0.070, by], [ex + 0.068, by + 0.008]], deg, hw), 0.028, bc)
            else:
                H.line(hwrap(spl([(ex - 0.070, by + 0.010), (ex + 0.016, by + 0.056), (ex + 0.074, by + 0.042)], 14), deg, hw), 0.028, bc)
        else:
            bpts = rot(curve((ex - sd * 0.070, by - 0.006), (ex, by + 0.022), (ex + sd * 0.072, by - 0.004), 14), ang * sd * 0.78, (ex, by))
            H.line(hwrap(bpts, deg, hw), 0.028, bc)

    # Glasses / Monocle / Shades / Eyepatch
    if d.get("glasses"):
        for sd in (-1, 1):
            ex = cx + sd * 0.112
            if d["glasses"] == "square":
                gl = hwrap(np.array([[ex - 0.084, ey + 0.078], [ex + 0.084, ey + 0.078], [ex + 0.078, ey - 0.074], [ex - 0.078, ey - 0.074]]), deg, hw)
            else:
                gl = hwrap(ring(ex, ey + 0.004, 0.086, 0.082, 28), deg, hw)
            H.fill(gl, "#ffffff", a=0.22)
            H.line(np.vstack([gl, gl[0]]), 0.019, "#8a5226")
        H.line(hwrap([[cx - 0.026, ey + 0.014], [cx + 0.026, ey + 0.014]], deg, hw), 0.018, "#8a5226")

    # Mouth + lip-sync viseme
    ms = d.get("moustache")
    my = ey - (0.108 if not ms else 0.124)
    _draw_mouth(H, mouth_shape, cx, my, d.get("mouth", 1.0), deg, hw)

    # Moustaches
    mc = d.get("beard_c") or d.get("hair_c") or "#3a2620"
    if ms == "curled":
        for sd in (-1, 1):
            q = hwrap(spl([(cx + sd * 0.005, ey - 0.074), (cx + sd * 0.060, ey - 0.100), (cx + sd * 0.125, ey - 0.104), (cx + sd * 0.172, ey - 0.068), (cx + sd * 0.155, ey - 0.034)], 24), deg, hw)
            H.line(q, 0.048, INK, 0.016)
            H.line(q, 0.026, mc, 0.008)
    elif ms == "brush":
        bp = hwrap(spl([(cx - 0.122, ey - 0.062), (cx, ey - 0.050), (cx + 0.122, ey - 0.062), (cx + 0.132, ey - 0.110), (cx, ey - 0.100), (cx - 0.132, ey - 0.110)], 26), deg, hw)
        draw_out(H, bp, mc, 0.015)
    elif ms == "walrus":
        wp = hwrap(spl([(cx - 0.140, ey - 0.052), (cx, ey - 0.042), (cx + 0.140, ey - 0.052), (cx + 0.152, ey - 0.136), (cx, ey - 0.114), (cx - 0.152, ey - 0.136)], 28), deg, hw)
        draw_out(H, wp, mc, 0.016)


# ---------------------------------------------------------------------------
# Master draw(d, st) + Hook Installation
# ---------------------------------------------------------------------------
def _tint_ink(shapes):
    """Map legacy dark ink colors on 2D animal/prop shapes to Golden Adventurer espresso ink."""
    if not isinstance(shapes, list):
        return shapes
    for s in shapes:
        if isinstance(s, dict):
            c = str(s.get("c", "")).lower()
            if c in ("#1d1320", "#1c1220", "#221925", "#1a1220"):
                s["c"] = INK
            if "l" in s and isinstance(s["l"], list) and len(s["l"]) >= 5 and str(s["l"][4]).lower() == "#1d1320":
                s["l"][4] = INK
    return shapes


def draw(d, st):
    """Drop-in replacement for puppet.draw(d, st) rendering ANY human cast entry in Golden Adventurer style."""
    if not ENABLED:
        return _ORIG_DRAW(d, st)

    if d.get("kind"):
        import animals as AN
        old_pu, old_an = PU.INK, AN.INK
        PU.INK = AN.INK = INK
        try:
            return _tint_ink(_ORIG_DRAW(d, st))
        finally:
            PU.INK, AN.INK = old_pu, old_an

    import holds as HD
    if HD._wants(d, st):
        d, st = HD._before(d, st)

    R = compute_rig(d, st)
    P = PU.Pen()
    bW, bH, leg, sit, hip, toB = R["bW"], R["bH"], R["leg"], R["sit"], R["hip"], R["toB"]
    pants_c = _pick_pants_color(d)
    shoe_style, shoe_c, sole_c, acc_c = _pick_shoe_style(d)

    # Set up Fig so holds.py (held props, dual props, ropes, boxcam, weldkit) works seamlessly!
    Ls = PU._layers(d, st) if PU.LAYERS else ()
    fig = PU.Fig(d, st, Ls) if Ls else None
    if fig:
        AR_pts = [(a[2], a[3], a[4]) for a in R["arms"]]
        fig.__dict__.update(
            seed=R["seed"], t=R["t"], deg=R["deg"], phi=R["phi"], yaw=R["yaw"],
            view=R["view"], bview=R["bview"], tall=R["tall"], bW=bW, bH=bH,
            leg=leg, lw=PU.LIMB, sit=sit, hip=hip, toB=toB, arms=AR_pts,
        )
        if HD._wants(d, st):
            HD._under(P, fig)

    # 1) Full Golden Adventurer trouser legs & rugged boots/shoes
    for i, sd, h0, kn, ank, td in R["legs"]:
        draw_out(P, tube_poly(spl([h0, kn, ank], 16), 0.136, 0.094), pants_c if i == 0 else shade(pants_c, 0.84), OUT * 0.90)
        draw_shoe(P, ank, td, shoe_style, shoe_c, sole_c, acc_c)

    # 2) Held prop helper (reuses all 106 puppet._prop + holds.py props with espresso INK & Golden fists!)
    prop, ph = st.get("prop"), st.get("prop_hand", 0)
    behind = set(st.get("behind") or ())
    if R["bview"] == "back":
        behind = {0, 1}
    else:
        behind.add(1)  # default left arm slightly behind torso unless raised

    def draw_prop():
        if not prop:
            return
        old_pu, old_hd = PU.INK, HD.INK
        PU.INK = HD.INK = INK
        n0 = len(P.o)
        try:
            a_ph = R["arms"][ph]
            h1 = a_ph[4]
            skin_c = d.get("skin", "#fffaf0")
            if prop in PU.TOOLS:
                h2 = R["arms"][1 - ph][4]
                v = h1 - h2
                g_ = math.atan2(-v[0], v[1]) if np.hypot(*v) > 0.03 else st.get("prop_ang", 0)
                PU._prop(P, prop, h2[0], h2[1], g_)
                draw_hand(P, h2, R["arms"][1 - ph][3], R["arms"][1 - ph][1], skin_c, scale=1.12, gripping=True)
            else:
                PU._prop(P, prop, h1[0], h1[1], st.get("prop_ang", 0))
            if st.get("prop_b"):
                ib = 1 - ph
                a_b = R["arms"][ib]
                hb = a_b[4]
                HD.NOW["st"] = dict(st, prop_hand=ib, prop_ang=0)
                PU._prop(P, st["prop_b"], hb[0], hb[1], 0)
                HD.NOW["st"] = st
                draw_hand(P, hb, a_b[3], a_b[1], skin_c, scale=1.12, gripping=True)
            draw_hand(P, h1, a_ph[3], a_ph[1], skin_c, scale=1.12, gripping=True)
            _tint_ink(P.o[n0:])
        finally:
            PU.INK, HD.INK = old_pu, old_hd

    # Draw behind arms
    for i in (1, 0):
        if i in behind:
            draw_arm(P, R, d, st, R["arms"][i], front=(i == 0))
    far_prop = prop and (R["bview"] == "back") and (ph in behind) and not st.get("prop_top")
    if far_prop:
        draw_prop()

    # 3) Structured Golden Adventurer torso (with full skirt/robe support!)
    Q = PU.Pen()
    hang, flare = WR.skirt(d)
    if hang:
        ang = np.linspace(0, 2 * math.pi, 64, endpoint=False)
        cs, sn = np.cos(ang), np.sin(ang)
        v = 0.5 + 0.52 * np.sign(sn) * np.abs(sn) ** (2 / 2.7)
        top_body = np.stack([np.sign(cs) * np.abs(cs) ** (2 / 2.7) * bW * 1.04, v * bH], 1)
        top = top_body[v > 0.25]
        top = top[np.argsort(np.arctan2(top[:, 1] - bH * 0.25, top[:, 0]))]
        b_ = np.linspace(0, 1, 14)
        w_ = bW * (1.06 + flare * b_ ** 0.8)
        hem = np.linspace(-1, 1, 17)
        low = leg * hang
        body = np.vstack([
            top,
            np.stack([-w_, -b_ * low], 1),
            np.stack([hem * w_[-1], -low - 0.014 * np.abs(np.sin(hem * 7))], 1),
            np.stack([w_[::-1], -b_[::-1] * low], 1),
        ])
    else:
        body = ring(0, bH * 0.50, bW * 1.05, bH * 0.54, 52, sq=2.68)

    draw_out(Q, body, d.get("body_c", "#8a4829"), OUT * 1.02)
    draw_clothes(Q, R, d, body)
    # Soft head cast-shadow on shoulders
    Q.fill(body, "#2b1714", k=body, fl=[0, bH * 0.80, 0, bH * 1.04, 0.0, 0.34])

    if hang:
        low_ = leg * hang
        room_ = max(0.14, float(hip[1]) - 0.025)
        fit_ = min(1.0, room_ / max(low_, 1e-4))
        wide_ = min(1.48, 1.0 + 0.36 * min(1.0, sit) + 0.16 * (1.0 - fit_))

        def toS(q):
            q = np.asarray(q, float)
            y = np.minimum(q[:, 1], 0)
            k_ = np.clip(-y / max(low_ * 0.55, 1e-4), 0, 1)
            k_ = (k_ * k_ * (3 - 2 * k_))[:, None]
            down = np.stack([hip[0] + q[:, 0] * (1 + (wide_ - 1) * np.sqrt(np.clip(-y / max(low_, 1e-4), 0, 1))), hip[1] + y * fit_], 1)
            return toB(q) * (1 - k_) + down * k_
        PU._map(Q.o, toS)
    else:
        PU._map(Q.o, toB)
    P.o += Q.o

    # 4) Front non-high arms
    over = [i for i in (1, 0) if i not in behind]
    high = [i for i in over if R["arms"][i][4][1] > R["hc"][1] - R["hh"] * 0.95]
    if st.get("past") or (R["view"] == "back" and not prop):
        high = []
    for i in over:
        if i not in high:
            draw_arm(P, R, d, st, R["arms"][i], front=True)
    if prop and not far_prop and not st.get("prop_top") and ph not in high:
        draw_prop()

    # 5) Iconic Golden Adventurer head + silky curved gradient + face + hair + hat
    H = PU.Pen()
    hw, hh = R["hw"], R["hh"]
    skin = d.get("skin", "#fffaf0")
    rim_sh = mixc(skin, "#c99a78", 0.42)
    draw_hair_under(H, R, d)
    head = ring(0, 0, hw, hh, 72, sq=2.02)
    draw_out(H, head, skin, OUT * 1.14)
    H.fill(head, rim_sh, k=head, fl=[-hw * 0.96, -hh * 0.12, -hw * 0.28, hh * 0.16, 0.68, 0.0])
    H.fill(ring(hw * 0.34, hh * 0.44, hw * 0.32, hh * 0.18, 22), "#ffffff", a=0.42, k=head)

    if R["view"] == "front":
        draw_face(H, R, d, st, head)
    draw_hair_over(H, R, d, head)
    cx_w = st.get("gx", 0.0) * 0.018
    ey_w = st.get("gy", 0.0) * 0.018 + st.get("pitch", 0.0) * 0.04 - 0.006
    GW.draw_head_wear(H, R, d, head, cx_w, ey_w)
    draw_hat(H, R, d, head)

    PU._map(H.o, lambda q: rot(q, -R["hl"]) + R["hc"])
    P.o += H.o

    # 6) Raised high arms & high props over head
    for i in high:
        draw_arm(P, R, d, st, R["arms"][i], front=True)
    if prop and not far_prop and (st.get("prop_top") or ph in high):
        draw_prop()

    if st.get("spin"):
        c_ = np.array([0.0, leg * 0.9])
        PU._map(P.o, lambda q: rot(q, st["spin"], c_))
    if st.get("flip", 1) < 0:
        PU._map(P.o, lambda q: q * [-1, 1])
    return P.o


def relight(im, ppm, g):
    """Apply warm golden-hour key & plum-rose bounce over puppet.relight."""
    if not ENABLED:
        return _ORIG_RELIGHT(im, ppm, g)
    gg = dict(g)
    gg.setdefault("c", "#ffe4b5")
    gg.setdefault("shade", "#73536e")
    return _ORIG_RELIGHT(im, ppm, gg)


def _golden_held_hat(P, T):
    """Hold the character's exact native Golden Adventurer hat by its brim (falls back to straw hat)."""
    import holds as HD
    d = dict(HD.NOW.get("hat") or {})
    if not d.get("hat"):
        d.update(hat=d.get("hat_held", "straw"), hat_c=d.get("hat_held_c", "#f0c95a"), band_c="#c8352b")
    Q = PU.Pen()
    hw, hh = PU.HEAD[0] * 1.12, PU.HEAD[1] * 1.10
    head_ref = ring(0, 0, hw, hh, 36, sq=2.02)
    GW.draw_hat(Q, dict(hw=hw, hh=hh, deg=0.0, view="front"), d, head_ref)
    if not Q.o:
        return
    q = np.vstack([np.asarray(s["p"]) for s in Q.o])
    sd = 1 if not HD.NOW["st"].get("prop_hand", 0) else -1
    edge = float(np.percentile(q[:, 0], 95) if sd > 0 else np.percentile(q[:, 0], 5))
    low = q[np.abs(q[:, 0] - edge) < 0.08]
    o = np.array([edge * 0.90, float(low[:, 1].mean()) if len(low) else float(q[:, 1].mean())])
    PU._map(Q.o, lambda p: T(np.asarray(p) - o))
    P.o += Q.o


# Hook cleanly into puppet.py on import (matching bold.py's pattern!)
if ENABLED:
    PU.draw = draw
    PU.relight = relight
    PU.PROPS["hat"] = _golden_held_hat
    WR.OUTFITS = WR.OUTFITS + ("aviator_hoodie",) if "aviator_hoodie" not in WR.OUTFITS else WR.OUTFITS
    WR.HATS = WR.HATS + ("goggles_hero",) if "goggles_hero" not in WR.HATS else WR.HATS
    PU.HATS, PU.OUTFITS = WR.HATS, WR.OUTFITS
