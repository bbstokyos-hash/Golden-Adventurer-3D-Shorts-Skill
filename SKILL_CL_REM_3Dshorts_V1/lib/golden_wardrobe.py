"""Golden Adventurer Native Wardrobe — All 63 Outfits, 40 Hats & 34 Wear Accessories.

100% pure Python vector shapes styled in the Golden Adventurer (D04) cinematic aesthetic:
rich espresso-plum ink (#2b1714), structured collars/lapels/belts/buckles/badges,
crisp specular highlights, and full front + 3/4 + profile + back view support.
"""
import math
import numpy as np
import puppet as PU

ring, spl, curve, rot, shade, mixc = (
    PU.ring, PU.spl, PU.curve, PU.rot, PU.shade, PU.mixc
)

INK = "#2b1714"
OUT = 0.023


def _lum(hex_c):
    r, g, b = PU._rgb(hex_c)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def draw_out(P, poly, fill_c, out_w=OUT, seed=2, vary=0.09, ink=INK, **kw):
    if out_w > 0 and ink:
        P.fill(PU.grow(poly, out_w, seed, vary), ink, **({k: v for k, v in kw.items() if k == "k"}))
    P.fill(poly, fill_c, **kw)


def hwrap(q, deg, hw):
    """Smooth custom-width head projection (supports wide hats/brims without clamping)."""
    q = np.asarray(q, float)
    r = math.radians(deg)
    shift = math.sin(r) * hw * 0.28
    sq = 0.88 + 0.12 * math.cos(r)
    return np.stack([q[:, 0] * sq + shift, q[:, 1]], 1)


# ---------------------------------------------------------------------------
# Shared Garment Building Blocks
# ---------------------------------------------------------------------------
def _tie(Q, bW, bH, tie_c, top_y=0.92, bot_y=0.30, body=None):
    tp = np.array([
        [-0.032, bH * top_y], [0.032, bH * top_y], [0.022, bH * (top_y - 0.12)],
        [0.048, bH * (bot_y + 0.10)], [0.0, bH * bot_y], [-0.048, bH * (bot_y + 0.10)],
        [-0.022, bH * (top_y - 0.12)],
    ])
    draw_out(Q, tp, tie_c, 0.010, k=body)


def _bowtie(Q, y, col):
    for sd in (-1, 1):
        w = np.array([[sd * 0.074, y + 0.042], [sd * 0.008, y], [sd * 0.074, y - 0.042]])
        draw_out(Q, w, col, 0.009)
    draw_out(Q, ring(0, y, 0.024, 0.022, 12), shade(col, 0.82), 0.008)


def _belt(Q, bW, y, belt_c="#3d1e12", buckle_c="#eba934", body=None, front=True, h=0.052):
    Q.fill(np.array([[-bW * 1.18, y + h], [bW * 1.18, y + h], [bW * 1.18, y - h], [-bW * 1.18, y - h]]), belt_c, k=body)
    Q.line([[-bW * 1.15, y + h], [bW * 1.15, y + h]], 0.010, INK, k=body)
    Q.line([[-bW * 1.15, y - h], [bW * 1.15, y - h]], 0.010, INK, k=body)
    if front and buckle_c:
        draw_out(Q, ring(0, y, 0.046, h * 0.80, 14, sq=3.2), buckle_c, 0.010)
        Q.fill(ring(0, y, 0.022, h * 0.36, 10, sq=3.0), belt_c)


def _back_hood(Q, bW, bH, col, fur_c=None):
    hp = spl([(-bW * 0.78, bH * 1.00), (-bW * 0.68, bH * 0.66), (0.0, bH * 0.48), (bW * 0.68, bH * 0.66), (bW * 0.78, bH * 1.00)], 26)
    if fur_c:
        for pt in hp[::3]:
            draw_out(Q, ring(pt[0], pt[1], 0.066, 0.058, 14), fur_c, OUT * 0.66)
    draw_out(Q, hp, shade(col, 1.06), OUT * 0.80)
    Q.line([[0.0, bH * 0.98], [0.0, bH * 0.50]], 0.011, INK, a=0.75)


def _collar_points(Q, bW, bH, col, body=None, y_top=1.02, y_tip=0.76):
    for sd in (-1, 1):
        lap = np.array([[0, bH * (y_top - 0.14)], [sd * bW * 0.44, bH * y_top], [sd * bW * 0.54, bH * y_tip]])
        draw_out(Q, lap, col, 0.012, k=body)


def _epaulets(Q, bW, bH, col, body=None):
    for sd in (-1, 1):
        ep = np.array([
            [sd * bW * 0.46, bH * 0.96], [sd * bW * 0.96, bH * 0.90],
            [sd * bW * 0.92, bH * 0.80], [sd * bW * 0.44, bH * 0.86],
        ])
        draw_out(Q, ep, col, 0.010, k=body)


def _pocket(Q, cx, cy, pw, ph, col, flap=True, body=None):
    pk = ring(cx, cy, pw, ph, 14, sq=3.4)
    draw_out(Q, pk, col, 0.010, k=body)
    if flap:
        fl = np.array([[cx - pw, cy + ph * 0.85], [cx + pw, cy + ph * 0.85], [cx + pw * 0.92, cy + ph * 0.15], [cx, cy - ph * 0.08], [cx - pw * 0.92, cy + ph * 0.15]])
        draw_out(Q, fl, shade(col, 1.08), 0.008, k=body)
        Q.fill(ring(cx, cy + ph * 0.25, 0.010, 0.010, 8), "#eba934", k=body)


def _crew_neck(Q, bW, bH, col, body=None):
    cr = spl([(-bW * 0.54, bH * 1.00), (-bW * 0.28, bH * 0.84), (0, bH * 0.80), (bW * 0.28, bH * 0.84), (bW * 0.54, bH * 1.00)], 20)
    Q.line(cr, 0.068, INK, k=body)
    Q.line(cr, 0.040, col, k=body)


def _star(cx, cy, r_out, r_in, n=5):
    pts = []
    for k in range(n * 2):
        a = math.pi / 2 + k * math.pi / n
        r = r_out if k % 2 == 0 else r_in
        pts.append([cx + math.cos(a) * r, cy + math.sin(a) * r])
    return np.array(pts)


# ---------------------------------------------------------------------------
# ALL 63 OUTFITS (Front + Back Views)
# ---------------------------------------------------------------------------
def draw_outfit(Q, R, d, body):
    bW, bH = R["bW"], R["bH"]
    front = R["bview"] == "front"
    outfit = d.get("outfit", "plain")
    bc = d.get("body_c", "#8a4829")
    c2 = d.get("body_c2", "#f7edd7")
    tie_c = d.get("tie_c")
    apron_c = d.get("apron_c", "#f6efdf")
    stripe_c = d.get("stripe_c", c2)
    belt_c = d.get("belt_c", "#4a2517")
    btn_c = d.get("button_c", "#eba934")
    accent = d.get("trim_c") or d.get("band_c") or c2

    # --- 1. SIGNATURE GOLDEN ADVENTURER HERO ---
    if outfit == "aviator_hoodie":
        scarf_c = d.get("scarf_c", "#e05a2b")
        if front:
            draw_out(Q, np.array([[-bW * 0.42, bH * 1.04], [bW * 0.42, bH * 1.04], [bW * 0.36, -0.04], [-bW * 0.36, -0.04]]), c2, 0.015, k=body)
            _belt(Q, bW, 0.085, "#3d1e12", "#eba934", body=body, front=True)
            draw_out(Q, np.array([[bW * 0.24, bH * 0.80], [bW * 0.58, bH * 0.78], [bW * 0.70, bH * 0.24], [bW * 0.34, bH * 0.26]]), scarf_c, 0.015)
            hood_ring = spl([(-bW * 0.92, bH * 0.98), (-bW * 0.55, bH * 0.72), (0, bH * 0.66), (bW * 0.55, bH * 0.72), (bW * 0.92, bH * 0.98)], 24)
            for pt in hood_ring[::3]:
                draw_out(Q, ring(pt[0], pt[1] + 0.025, 0.080, 0.070, 14), c2, OUT * 0.70)
            Q.line(hood_ring, 0.160, INK); Q.line(hood_ring, 0.118, "#d9c8a9"); Q.line(hood_ring + [0, 0.022], 0.082, c2)
            for sd in (-1, 1):
                ds = spl([(sd * 0.072, bH * 0.74), (sd * 0.086, bH * 0.54), (sd * 0.112, bH * 0.34)], 14)
                Q.line(ds, 0.028, INK); Q.line(ds, 0.016, scarf_c)
                draw_out(Q, ring(ds[-1][0], ds[-1][1] - 0.012, 0.020, 0.028, 12, sq=3.0), "#eba934", 0.009)
        else:
            Q.line([[0, bH * 0.65], [0, 0.08]], 0.012, shade(bc, 0.70), k=body)
            _belt(Q, bW, 0.085, "#3d1e12", "#eba934", body=body, front=False)
            draw_out(Q, np.array([[-bW * 0.44, bH * 0.80], [-bW * 0.10, bH * 0.78], [-bW * 0.22, bH * 0.24], [-bW * 0.54, bH * 0.28]]), scarf_c, 0.014)
            _back_hood(Q, bW, bH, c2, fur_c=c2)
        return

    # --- BACK VIEW HANDLING FOR ALL OUTFITS ---
    if not front:
        if outfit in ("hoodie", "raincoat", "snowboarder", "dinokid"):
            Q.fill(np.array([[-bW * 1.15, 0.095], [bW * 1.15, 0.095], [bW * 1.15, -0.04], [-bW * 1.15, -0.04]]), shade(bc, 0.78), k=body)
            _back_hood(Q, bW, bH, bc)
            if outfit == "dinokid":
                for sy in (bH * 0.72, bH * 0.52, bH * 0.32, bH * 0.14):
                    draw_out(Q, np.array([[-0.036, sy + 0.045], [0.036, sy + 0.045], [0, sy - 0.045]]), "#eba934", 0.009)
        elif outfit in ("apron", "florist", "icecream"):
            ac = apron_c if outfit != "florist" else "#5c8a56"
            Q.line([[-bW * 1.08, bH * 0.36], [bW * 1.08, bH * 0.36]], 0.028, ac, k=body)
            Q.line([[-bW * 1.08, bH * 0.36], [bW * 1.08, bH * 0.36]], 0.009, INK, k=body)
            _bowtie(Q, bH * 0.36, ac)
        elif outfit == "seaman":
            flap = np.array([[-bW * 0.74, bH * 0.98], [bW * 0.74, bH * 0.98], [bW * 0.68, bH * 0.52], [-bW * 0.68, bH * 0.52]])
            draw_out(Q, flap, "#264673" if _lum(bc) > 0.5 else shade(bc, 0.85), 0.013, k=body)
            Q.line([[-bW * 0.60, bH * 0.58], [bW * 0.60, bH * 0.58]], 0.014, "#fffaf0", k=body)
            Q.line([[-bW * 0.62, bH * 0.64], [bW * 0.62, bH * 0.64]], 0.010, "#fffaf0", k=body)
        elif outfit in ("hivis", "firesuit"):
            sc = "#eef3f8" if outfit == "hivis" else "#e9cf44"
            for sy in (bH * 0.44, bH * 0.20):
                Q.fill(np.array([[-bW * 1.15, sy + 0.044], [bW * 1.15, sy + 0.044], [bW * 1.15, sy - 0.044], [-bW * 1.15, sy - 0.044]]), sc, k=body)
        elif outfit == "stripes":
            for sy in np.linspace(0.08, bH * 0.88, 6):
                Q.fill(np.array([[-bW * 1.18, sy + 0.036], [bW * 1.18, sy + 0.036], [bW * 1.18, sy - 0.036], [-bW * 1.18, sy - 0.036]]), stripe_c, k=body)
        elif outfit == "overalls":
            ov = d.get("overall_c") or bc
            Q.fill(np.array([[-bW * 1.18, bH * 0.36], [bW * 1.18, bH * 0.36], [bW * 1.18, -0.06], [-bW * 1.18, -0.06]]), shade(ov, 0.88), k=body)
            Q.line([[-bW * 0.52, bH * 1.00], [0, bH * 0.52], [bW * 0.52, bH * 1.00]], 0.064, INK, k=body)
            Q.line([[-bW * 0.52, bH * 1.00], [0, bH * 0.52], [bW * 0.52, bH * 1.00]], 0.042, ov, k=body)
        elif outfit in ("kimono", "hakama", "haori", "happi", "robe", "dress", "tunic", "pharaoh"):
            sash_c = d.get("obi_c") or d.get("sash_c") or c2
            _belt(Q, bW, bH * 0.28, sash_c, None, body=body, front=False, h=0.072 if outfit in ("kimono", "hakama") else 0.046)
            if outfit == "kimono":
                draw_out(Q, ring(0, bH * 0.28, bW * 0.42, 0.095, 16, sq=3.4), shade(sash_c, 1.08), 0.012)
            elif outfit == "happi":
                draw_out(Q, ring(0, bH * 0.62, 0.095, 0.095, 22), c2, 0.011)
                Q.fill(ring(0, bH * 0.62, 0.052, 0.052, 18), bc)
        elif outfit == "royal":
            cape = np.array([[-bW * 0.92, bH * 0.96], [bW * 0.92, bH * 0.96], [bW * 1.08, -0.08], [-bW * 1.08, -0.08]])
            draw_out(Q, cape, "#9e232f", 0.014, k=body)
            Q.fill(np.array([[-bW * 1.0, bH * 1.02], [bW * 1.0, bH * 1.02], [bW * 0.92, bH * 0.80], [-bW * 0.92, bH * 0.80]]), "#fffaf0", k=body)
        elif outfit == "astronaut":
            pack = ring(0, bH * 0.56, bW * 0.72, bH * 0.34, 20, sq=4.0)
            draw_out(Q, pack, "#e4e7ee", 0.015)
            Q.line([[-bW * 0.45, bH * 0.74], [bW * 0.45, bH * 0.74]], 0.014, "#d95b2b", k=pack)
        elif outfit == "poncho":
            Q.line([[-bW * 1.05, bH * 0.24], [bW * 1.05, bH * 0.24]], 0.036, accent, k=body)
        elif outfit == "mawashi":
            _belt(Q, bW, 0.11, d.get("sash_c") or "#2a3552", None, body=body, front=False, h=0.085)
        else:
            Q.line([[-bW * 0.78, bH * 0.84], [0, bH * 0.80], [bW * 0.78, bH * 0.84]], 0.011, shade(bc, 0.70), k=body)
            Q.line([[0, bH * 0.80], [0, 0.04]], 0.010, shade(bc, 0.70), k=body)
            if outfit in ("cardigan", "shirt", "waistcoat", "coat", "trench", "safari", "soldier", "uniform", "marine", "general", "jumpsuit", "biker", "viking", "armor"):
                _belt(Q, bW, 0.075, belt_c, None, body=body, front=False)
        return

    # -----------------------------------------------------------------------
    # FRONT VIEW — ALL 62 REMAINING OUTFITS IN NATIVE GOLDEN ADVENTURER STYLE
    # -----------------------------------------------------------------------
    if outfit == "plain":
        _crew_neck(Q, bW, bH, shade(bc, 0.84), body=body)
        Q.line([[-bW * 1.06, 0.045], [bW * 1.06, 0.045]], 0.012, shade(bc, 0.72), k=body)
        if d.get("belt_c"):
            _belt(Q, bW, 0.058, belt_c, btn_c, body=body)

    elif outfit == "cardigan":
        draw_out(Q, np.array([[-bW * 0.42, bH * 1.04], [bW * 0.42, bH * 1.04], [0.0, bH * 0.42]]), c2, 0.014, k=body)
        if tie_c:
            _tie(Q, bW, bH, tie_c, 0.94, 0.44, body=body)
        Q.line([[0, bH * 0.42], [0, 0.0]], 0.014, INK, k=body)
        for by in (bH * 0.34, bH * 0.20):
            draw_out(Q, ring(0.032, by, 0.020, 0.020, 12), "#5c2c18", 0.008, k=body)
        for sd in (-1, 1):
            draw_out(Q, ring(sd * bW * 0.56, bH * 0.26, 0.068, 0.062, 14, sq=3.2), shade(bc, 0.86), 0.011, k=body)
        _belt(Q, bW, 0.065, belt_c, btn_c, body=body)
        col = spl([(-bW * 0.72, bH * 0.98), (-bW * 0.40, bH * 0.76), (0, bH * 0.72), (bW * 0.40, bH * 0.76), (bW * 0.72, bH * 0.98)], 20)
        Q.line(col, 0.095, INK, k=body); Q.line(col, 0.062, shade(bc, 0.84), k=body)

    elif outfit == "shirt":
        Q.line([[0, bH * 0.90], [0, 0.08]], 0.011, shade(bc, 0.65), k=body)
        for by in (bH * 0.68, bH * 0.46, bH * 0.24):
            Q.fill(ring(0, by, 0.015, 0.015, 10), c2, k=body)
        draw_out(Q, ring(-bW * 0.50, bH * 0.60, 0.062, 0.058, 14, sq=3.0), shade(bc, 0.88), 0.010, k=body)
        if tie_c:
            _tie(Q, bW, bH, tie_c, 0.92, 0.24, body=body)
        _collar_points(Q, bW, bH, c2, body=body)
        _belt(Q, bW, 0.070, belt_c, btn_c, body=body)

    elif outfit == "polo":
        Q.fill(np.array([[-0.032, bH * 0.94], [0.032, bH * 0.94], [0.032, bH * 0.60], [-0.032, bH * 0.60]]), shade(bc, 0.88), k=body)
        Q.line([[-0.032, bH * 0.60], [0.032, bH * 0.60]], 0.010, INK, k=body)
        Q.line([[0, bH * 0.90], [0, bH * 0.60]], 0.010, INK, k=body)
        for by in (bH * 0.78, bH * 0.67):
            Q.fill(ring(0, by, 0.013, 0.013, 10), c2, k=body)
        _collar_points(Q, bW, bH, shade(bc, 0.84) if c2 == bc else c2, body=body, y_tip=0.78)
        draw_out(Q, ring(bW * 0.48, bH * 0.60, 0.044, 0.040, 12), c2, 0.008, k=body)
        Q.fill(np.array([[-bW * 1.15, 0.07], [bW * 1.15, 0.07], [bW * 1.15, -0.02], [-bW * 1.15, -0.02]]), shade(bc, 0.84), k=body)

    elif outfit == "apron":
        _crew_neck(Q, bW, bH, shade(bc, 1.12), body=body)
        ap = np.array([
            [-bW * 0.56, bH * 0.74], [bW * 0.56, bH * 0.74], [bW * 0.68, bH * 0.36],
            [bW * 0.92, -0.06], [-bW * 0.92, -0.06], [-bW * 0.68, bH * 0.36]
        ])
        draw_out(Q, ap, apron_c, 0.016, k=body)
        for sd in (-1, 1):
            Q.line([[sd * bW * 0.44, bH * 1.02], [sd * bW * 0.46, bH * 0.72]], 0.030, apron_c, k=body)
            Q.line([[sd * bW * 0.44, bH * 1.02], [sd * bW * 0.46, bH * 0.72]], 0.010, INK, k=body)
        Q.line([[-bW * 1.05, bH * 0.36], [bW * 1.05, bH * 0.36]], 0.026, shade(apron_c, 0.85), k=body)
        Q.line([[-bW * 1.05, bH * 0.36], [bW * 1.05, bH * 0.36]], 0.008, INK, k=body)
        draw_out(Q, ring(0, bH * 0.16, bW * 0.48, 0.080, 16, sq=3.2), shade(apron_c, 0.92), 0.011, k=body)

    elif outfit == "hoodie":
        draw_out(Q, np.array([[-bW * 0.62, bH * 0.42], [bW * 0.62, bH * 0.42], [bW * 0.72, 0.09], [-bW * 0.72, 0.09]]), shade(bc, 0.86), 0.013, k=body)
        Q.fill(np.array([[-bW * 1.15, 0.095], [bW * 1.15, 0.095], [bW * 1.15, -0.04], [-bW * 1.15, -0.04]]), shade(bc, 0.78), k=body)
        hood_ring = spl([(-bW * 0.92, bH * 0.98), (-bW * 0.55, bH * 0.72), (0, bH * 0.66), (bW * 0.55, bH * 0.72), (bW * 0.92, bH * 0.98)], 24)
        Q.line(hood_ring, 0.160, INK); Q.line(hood_ring, 0.118, shade(bc, 0.76)); Q.line(hood_ring + [0, 0.022], 0.080, bc)
        for sd in (-1, 1):
            ds = spl([(sd * 0.072, bH * 0.74), (sd * 0.086, bH * 0.54), (sd * 0.112, bH * 0.34)], 14)
            Q.line(ds, 0.028, INK); Q.line(ds, 0.016, "#f7edd7")
            draw_out(Q, ring(ds[-1][0], ds[-1][1] - 0.012, 0.020, 0.028, 12, sq=3.0), "#eba934", 0.009)

    elif outfit in ("suit", "tux"):
        draw_out(Q, np.array([[-bW * 0.44, bH * 1.04], [bW * 0.44, bH * 1.04], [0.0, bH * 0.34]]), c2, 0.014, k=body)
        if outfit == "tux":
            _bowtie(Q, bH * 0.80, tie_c or "#1f1822")
        elif tie_c:
            _tie(Q, bW, bH, tie_c, 0.94, 0.36, body=body)
        lap_c = shade(bc, 1.18) if _lum(bc) < 0.65 else "#2d2a3a"
        for sd in (-1, 1):
            lap = np.array([[sd * bW * 0.40, bH * 1.02], [sd * bW * 0.78, bH * 0.72], [sd * bW * 0.44, bH * 0.58], [0, bH * 0.34]])
            draw_out(Q, lap, lap_c, 0.013, k=body)
        Q.line([[0, bH * 0.34], [0, -0.04]], 0.013, INK, k=body)
        for by in (bH * 0.28, bH * 0.14):
            draw_out(Q, ring(0.032, by, 0.018, 0.018, 12), btn_c, 0.007, k=body)
        Q.fill(np.array([[bW * 0.42, bH * 0.56], [bW * 0.72, bH * 0.56], [bW * 0.64, bH * 0.66], [bW * 0.50, bH * 0.62]]), c2, k=body)

    elif outfit == "waistcoat":
        draw_out(Q, np.array([[-bW * 0.42, bH * 1.04], [bW * 0.42, bH * 1.04], [0.0, bH * 0.52]]), c2, 0.014, k=body)
        _collar_points(Q, bW, bH, c2, body=body, y_tip=0.78)
        if tie_c:
            _tie(Q, bW, bH, tie_c, 0.90, 0.50, body=body)
        Q.line([[0, bH * 0.52], [0, -0.02]], 0.014, INK, k=body)
        for by in (bH * 0.44, bH * 0.30, bH * 0.16):
            draw_out(Q, ring(-0.045, by, 0.018, 0.018, 12), "#4a2c18", 0.007, k=body)
            draw_out(Q, ring(0.045, by, 0.018, 0.018, 12), "#4a2c18", 0.007, k=body)
        _belt(Q, bW, 0.055, belt_c, btn_c, body=body)

    elif outfit in ("coat", "trench", "courier"):
        draw_out(Q, np.array([[-bW * 0.38, bH * 1.04], [bW * 0.38, bH * 1.04], [0.0, bH * 0.46]]), c2, 0.014, k=body)
        if tie_c:
            _tie(Q, bW, bH, tie_c, 0.94, 0.46, body=body)
        lap_c = shade(bc, 1.12)
        for sd in (-1, 1):
            lap = np.array([[sd * bW * 0.36, bH * 1.02], [sd * bW * 0.84, bH * 0.72], [sd * bW * 0.52, bH * 0.52], [0, bH * 0.44]])
            draw_out(Q, lap, lap_c, 0.013, k=body)
        Q.line([[0, bH * 0.44], [0, -0.40]], 0.014, INK, k=body)
        for by in (bH * 0.36, bH * 0.20, bH * 0.04):
            draw_out(Q, ring(-0.058, by, 0.019, 0.019, 12), "#4a2517", 0.008, k=body)
            draw_out(Q, ring(0.058, by, 0.019, 0.019, 12), "#4a2517", 0.008, k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.58, bH * 0.14, 0.068, 0.052, shade(bc, 0.88), flap=True, body=body)
        if outfit in ("trench", "courier"):
            _epaulets(Q, bW, bH, shade(bc, 0.86), body=body)
            _belt(Q, bW, bH * 0.26, shade(bc, 0.76), btn_c, body=body)
        if outfit == "courier":
            Q.line([[-bW * 0.82, bH * 0.94], [bW * 0.72, 0.04]], 0.054, INK, k=body)
            Q.line([[-bW * 0.82, bH * 0.94], [bW * 0.72, 0.04]], 0.036, "#5c341e", k=body)

    elif outfit == "tunic":
        # Classic adventure/folk laced V-neck tunic with leather belt
        Q.line([[0, bH * 0.86], [0, bH * 0.54]], 0.022, INK, k=body)
        for ly in (bH * 0.76, bH * 0.67, bH * 0.59):
            Q.line([[-0.034, ly], [0.034, ly]], 0.012, c2, k=body)
        _crew_neck(Q, bW, bH, shade(bc, 0.82), body=body)
        _belt(Q, bW, bH * 0.22, belt_c, btn_c, body=body, h=0.054)
        Q.line([[-bW * 1.15, -0.14], [bW * 1.15, -0.14]], 0.024, shade(bc, 0.74), k=body)

    elif outfit == "overalls":
        # Inner shirt base on upper chest + rugged denim bib & brass clasps
        Q.fill(np.array([[-bW * 1.18, bH * 1.06], [bW * 1.18, bH * 1.06], [bW * 1.18, bH * 0.54], [-bW * 1.18, bH * 0.54]]), c2, k=body)
        _crew_neck(Q, bW, bH, shade(c2, 0.84), body=body)
        bib = np.array([[-bW * 0.58, bH * 0.72], [bW * 0.58, bH * 0.72], [bW * 0.68, bH * 0.34], [bW * 1.15, bH * 0.34], [bW * 1.15, -0.06], [-bW * 1.15, -0.06], [-bW * 1.15, bH * 0.34], [-bW * 0.68, bH * 0.34]])
        draw_out(Q, bib, bc, 0.015, k=body)
        for sd in (-1, 1):
            st_p = np.array([[sd * bW * 0.36, bH * 1.02], [sd * bW * 0.58, bH * 1.02], [sd * bW * 0.56, bH * 0.70], [sd * bW * 0.34, bH * 0.70]])
            draw_out(Q, st_p, bc, 0.012, k=body)
            draw_out(Q, ring(sd * bW * 0.45, bH * 0.69, 0.024, 0.024, 12), "#eba934", 0.008, k=body)
        _pocket(Q, 0, bH * 0.50, bW * 0.34, 0.062, shade(bc, 0.88), flap=False, body=body)
        Q.line([[-bW * 0.88, bH * 0.32], [bW * 0.88, bH * 0.32]], 0.010, shade(bc, 0.70), k=body)

    elif outfit == "dress":
        # Clean tailored vintage Golden Adventurer dress (Peter-Pan collar, belted sash, pleated skirt)
        for sd in (-1, 1):
            pc = hwrap(ring(sd * bW * 0.30, bH * 0.90, bW * 0.30, 0.066, 18), 0, bW)
            draw_out(Q, pc, c2, 0.012, k=body)
        for by in (bH * 0.72, bH * 0.56, bH * 0.40):
            draw_out(Q, ring(0, by, 0.016, 0.016, 10), c2, 0.007, k=body)
        _belt(Q, bW, bH * 0.24, c2, btn_c, body=body, h=0.044)
        for px in (-bW * 0.66, -bW * 0.24, bW * 0.24, bW * 0.66):
            Q.line([[px * 0.80, bH * 0.16], [px * 1.18, -0.58]], 0.010, shade(bc, 0.74), a=0.72, k=body)
        Q.line([[-bW * 1.6, -0.44], [bW * 1.6, -0.44]], 0.022, c2, a=0.85, k=body)

    elif outfit == "robe":
        # Flowing ceremonial / wizard / scholar robe with contrast wrap trim & braided sash
        for sd in (-1, 1):
            tr = np.array([[sd * bW * 0.52, bH * 1.04], [sd * bW * 0.30, bH * 1.04], [0, bH * 0.48], [sd * 0.09, bH * 0.44]])
            draw_out(Q, tr, c2, 0.012, k=body)
        Q.line([[0, bH * 0.48], [0, -0.68]], 0.036, c2, k=body)
        Q.line([[0, bH * 0.48], [0, -0.68]], 0.011, INK, k=body)
        _belt(Q, bW, bH * 0.24, c2, None, body=body, front=False, h=0.052)
        for sd in (-1, 1):
            ts = spl([(sd * 0.04, bH * 0.20), (sd * 0.09, bH * 0.02), (sd * 0.14, -0.16)], 12)
            Q.line(ts, 0.026, INK); Q.line(ts, 0.015, c2)

    elif outfit in ("uniform", "marine", "general", "envoy"):
        _epaulets(Q, bW, bH, "#eba934" if outfit in ("general", "marine") else shade(bc, 0.82), body=body)
        if outfit in ("uniform", "marine"):
            draw_out(Q, np.array([[-bW * 0.32, bH * 1.04], [bW * 0.32, bH * 1.04], [0, bH * 0.62]]), c2, 0.012, k=body)
            _tie(Q, bW, bH, tie_c or "#1f2438", 0.94, 0.58, body=body)
        else:
            Q.fill(np.array([[-bW * 0.48, bH * 1.04], [bW * 0.48, bH * 1.04], [bW * 0.44, bH * 0.84], [-bW * 0.44, bH * 0.84]]), "#eba934", k=body)
        Q.line([[0, bH * 0.84], [0, 0.06]], 0.013, INK, k=body)
        cols = (-0.06, 0.06) if outfit in ("marine", "general") else (0.0,)
        for cx_ in cols:
            for by in (bH * 0.56, bH * 0.38, bH * 0.22):
                draw_out(Q, ring(cx_, by, 0.018, 0.018, 12), "#eba934", 0.007, k=body)
        _pocket(Q, -bW * 0.52, bH * 0.58, 0.058, 0.048, shade(bc, 0.88), flap=True, body=body)
        draw_out(Q, _star(bW * 0.52, bH * 0.62, 0.054, 0.024, 5), "#f2c144", 0.009, k=body)
        if outfit in ("general", "envoy"):
            sash_c = "#c9322c" if outfit == "general" else "#2f67a8"
            Q.line([[-bW * 0.72, bH * 0.96], [bW * 0.82, bH * 0.14]], 0.088, INK, k=body)
            Q.line([[-bW * 0.72, bH * 0.96], [bW * 0.82, bH * 0.14]], 0.064, sash_c, k=body)
        _belt(Q, bW, 0.082, "#2f1b15", "#eba934", body=body)

    elif outfit == "soldier":
        _epaulets(Q, bW, bH, shade(bc, 0.84), body=body)
        _collar_points(Q, bW, bH, shade(bc, 0.86), body=body, y_tip=0.82)
        Q.line([[0, bH * 0.86], [0, 0.08]], 0.012, INK, k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.52, bH * 0.58, 0.062, 0.054, shade(bc, 0.88), flap=True, body=body)
        Q.line([[-bW * 0.78, bH * 0.94], [bW * 0.76, 0.10]], 0.056, INK, k=body)
        Q.line([[-bW * 0.78, bH * 0.94], [bW * 0.76, 0.10]], 0.036, "#5a321e", k=body)
        _belt(Q, bW, 0.088, "#4a2517", "#eba934", body=body, h=0.056)

    elif outfit == "stripes":
        for sy in np.linspace(0.08, bH * 0.88, 6):
            Q.fill(np.array([[-bW * 1.18, sy + 0.036], [bW * 1.18, sy + 0.036], [bW * 1.18, sy - 0.036], [-bW * 1.18, sy - 0.036]]), stripe_c, k=body)
        _crew_neck(Q, bW, bH, shade(bc, 0.80), body=body)
        Q.fill(np.array([[-bW * 1.15, 0.065], [bW * 1.15, 0.065], [bW * 1.15, -0.02], [-bW * 1.15, -0.02]]), shade(bc, 0.82), k=body)

    elif outfit == "sweater":
        # Cozy chunky knit pullover with ribbed turtleneck/crew & diamond knit chest band
        Q.fill(np.array([[-bW * 1.18, bH * 0.68], [bW * 1.18, bH * 0.68], [bW * 1.18, bH * 0.44], [-bW * 1.18, bH * 0.44]]), shade(bc, 0.88), k=body)
        for dx in (-bW * 0.62, 0.0, bW * 0.62):
            dm = np.array([[dx, bH * 0.66], [dx + 0.068, bH * 0.56], [dx, bH * 0.46], [dx - 0.068, bH * 0.56]])
            draw_out(Q, dm, c2, 0.008, k=body)
        Q.fill(np.array([[-bW * 1.15, 0.095], [bW * 1.15, 0.095], [bW * 1.15, -0.04], [-bW * 1.15, -0.04]]), shade(bc, 0.80), k=body)
        for rx in np.linspace(-bW * 0.85, bW * 0.85, 8):
            Q.line([[rx, 0.09], [rx, -0.02]], 0.008, shade(bc, 0.62), k=body)
        col = ring(0, bH * 0.94, bW * 0.56, 0.088, 22, sq=2.8)
        draw_out(Q, col, shade(bc, 0.86), 0.014)

    elif outfit == "labcoat":
        draw_out(Q, np.array([[-bW * 0.36, bH * 1.04], [bW * 0.36, bH * 1.04], [bW * 0.24, -0.25], [-bW * 0.24, -0.25]]), c2 if c2 != bc else "#4a78a8", 0.014, k=body)
        _tie(Q, bW, bH, tie_c or "#c94238", 0.94, 0.36, body=body)
        for sd in (-1, 1):
            lap = np.array([[sd * bW * 0.34, bH * 1.02], [sd * bW * 0.72, bH * 0.70], [sd * bW * 0.36, bH * 0.50], [sd * bW * 0.20, bH * 0.42]])
            draw_out(Q, lap, "#fffdf8", 0.013, k=body)
        _pocket(Q, bW * 0.54, bH * 0.56, 0.062, 0.056, "#f2eee6", flap=False, body=body)
        Q.line([[bW * 0.48, bH * 0.62], [bW * 0.46, bH * 0.72]], 0.016, "#2d5ca8", k=body)
        Q.line([[bW * 0.58, bH * 0.62], [bW * 0.60, bH * 0.71]], 0.016, "#c9342c", k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.58, bH * 0.14, 0.072, 0.064, "#f2eee6", flap=False, body=body)

    elif outfit == "jumpsuit":
        _collar_points(Q, bW, bH, shade(bc, 0.86), body=body, y_tip=0.80)
        Q.line([[0, bH * 0.88], [0, 0.06]], 0.022, INK, k=body)
        Q.line([[0, bH * 0.88], [0, 0.06]], 0.010, "#d8dce6", k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.52, bH * 0.60, 0.062, 0.050, shade(bc, 0.86), flap=True, body=body)
        _belt(Q, bW, 0.088, belt_c, "#c9ced8", body=body)

    elif outfit == "safari":
        _epaulets(Q, bW, bH, shade(bc, 0.86), body=body)
        _collar_points(Q, bW, bH, shade(bc, 1.08), body=body, y_tip=0.78)
        Q.line([[0, bH * 0.86], [0, 0.02]], 0.013, INK, k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.52, bH * 0.60, 0.064, 0.054, shade(bc, 0.90), flap=True, body=body)
            _pocket(Q, sd * bW * 0.56, bH * 0.24, 0.068, 0.058, shade(bc, 0.88), flap=True, body=body)
        _belt(Q, bW, bH * 0.36, "#5a321e", "#eba934", body=body, h=0.050)

    elif outfit == "hivis":
        for sy in (bH * 0.44, bH * 0.20):
            Q.fill(np.array([[-bW * 1.18, sy + 0.046], [bW * 1.18, sy + 0.046], [bW * 1.18, sy - 0.046], [-bW * 1.18, sy - 0.046]]), "#eef4fa", k=body)
            Q.line([[-bW * 1.15, sy + 0.046], [bW * 1.15, sy + 0.046]], 0.008, INK, k=body)
            Q.line([[-bW * 1.15, sy - 0.046], [bW * 1.15, sy - 0.046]], 0.008, INK, k=body)
        for sd in (-1, 1):
            Q.fill(np.array([[sd * bW * 0.44, bH * 1.04], [sd * bW * 0.62, bH * 1.04], [sd * bW * 0.62, bH * 0.44], [sd * bW * 0.44, bH * 0.44]]), "#eef4fa", k=body)
        Q.line([[0, bH * 0.90], [0, -0.02]], 0.014, INK, k=body)
        _crew_neck(Q, bW, bH, "#2d2a34", body=body)

    elif outfit == "vest":
        # Quilted adventure gilet vest over long-sleeve c2 shirt
        draw_out(Q, np.array([[-bW * 0.36, bH * 1.04], [bW * 0.36, bH * 1.04], [0, bH * 0.66]]), c2, 0.012, k=body)
        for qy in (bH * 0.64, bH * 0.42, bH * 0.22):
            Q.line([[-bW * 1.10, qy], [bW * 1.10, qy]], 0.011, shade(bc, 0.72), k=body)
        Q.line([[0, bH * 0.70], [0, -0.02]], 0.020, INK, k=body)
        Q.line([[0, bH * 0.70], [0, -0.02]], 0.009, "#d8dce6", k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.56, bH * 0.22, 0.064, 0.056, shade(bc, 0.86), flap=False, body=body)

    elif outfit == "firesuit":
        Q.fill(np.array([[-bW * 0.44, bH * 1.04], [bW * 0.44, bH * 1.04], [bW * 0.44, bH * 0.82], [-bW * 0.44, bH * 0.82]]), shade(bc, 0.80), k=body)
        for sy in (bH * 0.42, bH * 0.14):
            Q.fill(np.array([[-bW * 1.18, sy + 0.052], [bW * 1.18, sy + 0.052], [bW * 1.18, sy - 0.052], [-bW * 1.18, sy - 0.052]]), "#f0d43c", k=body)
            Q.fill(np.array([[-bW * 1.18, sy + 0.018], [bW * 1.18, sy + 0.018], [bW * 1.18, sy - 0.018], [-bW * 1.18, sy - 0.018]]), "#eef4fa", k=body)
        Q.line([[0, bH * 0.86], [0, -0.04]], 0.018, INK, k=body)
        for cy in (bH * 0.68, bH * 0.52, bH * 0.28):
            draw_out(Q, ring(0, cy, 0.036, 0.016, 12, sq=3.2), "#c8d0dc", 0.008, k=body)

    elif outfit == "kimono":
        obi_c = d.get("obi_c") or c2
        # Layered wrap V-collar (left over right)
        draw_out(Q, np.array([[-bW * 0.42, bH * 1.04], [bW * 0.42, bH * 1.04], [0, bH * 0.52]]), "#fffaf0", 0.012, k=body)
        for sd, dx in ((1, 0.0), (-1, 0.03)):
            tr = np.array([[sd * bW * 0.54, bH * 1.04], [sd * bW * 0.32, bH * 1.04], [-sd * 0.06, bH * 0.42 + dx], [-sd * 0.16, bH * 0.48 + dx]])
            draw_out(Q, tr, shade(bc, 0.84), 0.011, k=body)
        _belt(Q, bW, bH * 0.26, obi_c, None, body=body, front=False, h=0.076)
        Q.line([[-bW * 1.12, bH * 0.26], [bW * 1.12, bH * 0.26]], 0.018, "#eba934", k=body)
        draw_out(Q, ring(0, bH * 0.26, 0.032, 0.026, 12), "#eba934", 0.008)

    elif outfit == "haori":
        # Open Japanese jacket over contrasting kimono + braided chest cord
        draw_out(Q, np.array([[-bW * 0.34, bH * 1.04], [bW * 0.34, bH * 1.04], [bW * 0.30, -0.20], [-bW * 0.30, -0.20]]), c2, 0.014, k=body)
        for sd in (-1, 1):
            Q.line([[sd * bW * 0.34, bH * 1.04], [sd * bW * 0.30, -0.20]], 0.028, shade(bc, 0.78), k=body)
        cord = curve((-bW * 0.32, bH * 0.54), (0, bH * 0.44), (bW * 0.32, bH * 0.54), 14)
        Q.line(cord, 0.024, INK); Q.line(cord, 0.013, "#eba934")
        draw_out(Q, ring(0, bH * 0.47, 0.028, 0.022, 12), "#eba934", 0.008)

    elif outfit == "hakama":
        obi_c = d.get("obi_c") or shade(bc, 0.78)
        draw_out(Q, np.array([[-bW * 0.40, bH * 1.04], [bW * 0.40, bH * 1.04], [0, bH * 0.54]]), c2, 0.012, k=body)
        _belt(Q, bW, bH * 0.30, obi_c, None, body=body, front=False, h=0.068)
        for px in (-bW * 0.65, -bW * 0.22, bW * 0.22, bW * 0.65):
            Q.line([[px * 0.85, bH * 0.22], [px * 1.15, -0.58]], 0.012, shade(bc, 0.65), k=body)

    elif outfit == "happi":
        # Japanese festival coat with contrasting lapel band + waist sash
        for sd in (-1, 1):
            band = np.array([[sd * bW * 0.36, bH * 1.04], [sd * bW * 0.14, bH * 1.04], [sd * 0.04, 0.0], [sd * 0.24, 0.0]])
            draw_out(Q, band, c2, 0.012, k=body)
        _belt(Q, bW, bH * 0.22, c2, None, body=body, front=False, h=0.048)
        for sd in (-1, 1):
            Q.line([[sd * bW * 0.60, bH * 0.12], [sd * bW * 0.86, bH * 0.12]], 0.020, c2, k=body)

    elif outfit == "mawashi":
        # Sumo/wrestler torso with clean pec/chest definition & heavy belt sash
        sash_c = d.get("sash_c") or "#2a3552"
        Q.line(curve((-bW * 0.56, bH * 0.62), (-bW * 0.28, bH * 0.54), (-0.04, bH * 0.60), 12), 0.010, shade(bc, 0.78), k=body)
        Q.line(curve((0.04, bH * 0.60), (bW * 0.28, bH * 0.54), (bW * 0.56, bH * 0.62), 12), 0.010, shade(bc, 0.78), k=body)
        _belt(Q, bW, 0.11, sash_c, None, body=body, front=False, h=0.088)
        for sx in (-0.09, -0.03, 0.03, 0.09):
            Q.line([[sx, 0.04], [sx * 1.15, -0.10]], 0.022, INK)
            Q.line([[sx, 0.04], [sx * 1.15, -0.10]], 0.012, "#f7edd7")

    elif outfit == "aloha":
        _collar_points(Q, bW, bH, shade(bc, 1.08), body=body, y_tip=0.76)
        Q.line([[0, bH * 0.86], [0, 0.02]], 0.011, INK, k=body)
        for fx, fy, col_ in [(-bW * 0.52, bH * 0.52, "#ffd95e"), (bW * 0.48, bH * 0.60, "#fff6df"), (bW * 0.42, bH * 0.24, "#ff8b6a"), (-bW * 0.46, bH * 0.22, "#76d688")]:
            draw_out(Q, _star(fx, fy, 0.056, 0.026, 5), col_, 0.007, k=body)

    elif outfit == "harness":
        _crew_neck(Q, bW, bH, shade(bc, 0.82), body=body)
        for sd in (-1, 1):
            Q.line([[sd * bW * 0.58, bH * 1.02], [sd * bW * 0.50, 0.02]], 0.052, INK, k=body)
            Q.line([[sd * bW * 0.58, bH * 1.02], [sd * bW * 0.50, 0.02]], 0.034, "#4a2c1d", k=body)
        Q.line([[-bW * 0.65, bH * 0.58], [bW * 0.65, bH * 0.58]], 0.044, INK, k=body)
        Q.line([[-bW * 0.65, bH * 0.58], [bW * 0.65, bH * 0.58]], 0.026, "#4a2c1d", k=body)
        draw_out(Q, ring(0, bH * 0.58, 0.044, 0.036, 14, sq=3.0), "#c8d0dc", 0.009)
        _belt(Q, bW, 0.09, "#4a2c1d", "#eba934", body=body)

    elif outfit == "armor":
        # Gleaming steel breastplate with specular chest sheen & riveted waist fauld
        Q.fill(np.array([[-bW * 0.72, bH * 0.86], [bW * 0.72, bH * 0.86], [bW * 0.54, bH * 0.34], [0, bH * 0.24], [-bW * 0.54, bH * 0.34]]), shade(bc, 1.14), k=body)
        Q.line([[-bW * 0.60, bH * 0.78], [0, bH * 0.28], [bW * 0.60, bH * 0.78]], 0.012, INK, k=body)
        Q.line([[0, bH * 0.84], [0, bH * 0.26]], 0.012, INK, k=body)
        Q.fill(ring(-bW * 0.30, bH * 0.68, 0.070, 0.038, 16), "#ffffff", a=0.45, k=body)
        for sd in (-1, 1):
            draw_out(Q, ring(sd * bW * 0.82, bH * 0.86, 0.088, 0.068, 18), shade(bc, 1.06), 0.013)
        _belt(Q, bW, bH * 0.20, "#4a2517", "#eba934", body=body)
        for fy in (bH * 0.09, -0.01):
            Q.line([[-bW * 1.10, fy], [bW * 1.10, fy]], 0.012, INK, k=body)

    elif outfit == "poncho":
        # Woven geometric adventure poncho with bold zigzag border & fringe
        pts = np.array([[-bW * 1.18, bH * 0.34]] + [[x_, bH * (0.28 if i % 2 == 0 else 0.16)] for i, x_ in enumerate(np.linspace(-bW * 1.05, bW * 1.05, 9))] + [[bW * 1.18, bH * 0.34]])
        Q.line(pts[1:-1], 0.036, accent, k=body)
        Q.line(pts[1:-1], 0.012, INK, k=body)
        _crew_neck(Q, bW, bH, accent, body=body)
        for fx in np.linspace(-bW * 0.90, bW * 0.90, 11):
            Q.line([[fx, -0.02], [fx, -0.11]], 0.014, accent)

    elif outfit == "seaman":
        # Classic sailor middy blouse with wide navy collar, white piping & neckerchief
        col_c = "#264673" if _lum(bc) > 0.5 else shade(bc, 0.82)
        draw_out(Q, np.array([[-bW * 0.72, bH * 0.98], [bW * 0.72, bH * 0.98], [0, bH * 0.48]]), col_c, 0.014, k=body)
        draw_out(Q, np.array([[-bW * 0.34, bH * 0.98], [bW * 0.34, bH * 0.98], [0, bH * 0.62]]), "#fffaf0", 0.010, k=body)
        Q.line([[-bW * 0.58, bH * 0.92], [0, bH * 0.54], [bW * 0.58, bH * 0.92]], 0.014, "#fffaf0", k=body)
        nk_c = tie_c or "#d63e34"
        draw_out(Q, np.array([[-0.06, bH * 0.64], [0.06, bH * 0.64], [0.09, bH * 0.34], [0, bH * 0.42], [-0.09, bH * 0.34]]), nk_c, 0.010)
        draw_out(Q, ring(0, bH * 0.62, 0.036, 0.028, 12), nk_c, 0.009)

    elif outfit == "royal":
        # Regal royal tunic with ermine fur collar, gold chain & crimson cape shoulders
        for sd in (-1, 1):
            sh = np.array([[sd * bW * 0.62, bH * 0.98], [sd * bW * 1.12, bH * 0.86], [sd * bW * 1.06, bH * 0.24], [sd * bW * 0.78, bH * 0.28]])
            draw_out(Q, sh, "#9e232f", 0.013, k=body)
        erm = spl([(-bW * 0.86, bH * 0.96), (-bW * 0.42, bH * 0.76), (0, bH * 0.72), (bW * 0.42, bH * 0.76), (bW * 0.86, bH * 0.96)], 20)
        Q.line(erm, 0.135, INK); Q.line(erm, 0.098, "#fffaf0")
        for ex in (-bW * 0.46, 0, bW * 0.46):
            Q.fill(ring(ex, bH * 0.78, 0.014, 0.022, 8), INK)
        ch = curve((-bW * 0.48, bH * 0.72), (0, bH * 0.46), (bW * 0.48, bH * 0.72), 16)
        Q.line(ch, 0.032, INK); Q.line(ch, 0.018, "#f2c144")
        draw_out(Q, ring(0, bH * 0.48, 0.038, 0.038, 14), "#d9363e", 0.010)
        _belt(Q, bW, bH * 0.20, "#eba934", "#d9363e", body=body)

    # --- BOLDCAST SPECIALTY OUTFITS (25 distinct character outfits) ---
    elif outfit == "biker":
        draw_out(Q, np.array([[-bW * 0.36, bH * 1.04], [bW * 0.36, bH * 1.04], [0, bH * 0.48]]), c2, 0.013, k=body)
        for sd in (-1, 1):
            lap = np.array([[sd * bW * 0.38, bH * 1.02], [sd * bW * 0.86, bH * 0.74], [sd * bW * 0.50, bH * 0.58], [0, bH * 0.46]])
            draw_out(Q, lap, shade(bc, 1.24), 0.013, k=body)
        Q.line([[0.05, bH * 0.48], [0.05, 0.04]], 0.018, "#d4dce8", k=body)
        _belt(Q, bW, 0.078, "#22181c", "#d4dce8", body=body)

    elif outfit == "tracktop":
        Q.line([[0, bH * 0.94], [0, -0.02]], 0.018, "#fffaf0", k=body)
        for sd in (-1, 1):
            Q.line([[sd * bW * 0.74, bH * 0.92], [sd * bW * 0.82, 0.04]], 0.030, c2, k=body)
        Q.fill(np.array([[-bW * 1.15, 0.08], [bW * 1.15, 0.08], [bW * 1.15, -0.03], [-bW * 1.15, -0.03]]), c2, k=body)
        _crew_neck(Q, bW, bH, c2, body=body)

    elif outfit == "raincoat":
        Q.line([[0, bH * 0.92], [0, -0.04]], 0.016, INK, k=body)
        for by in (bH * 0.68, bH * 0.46, bH * 0.24):
            draw_out(Q, ring(0, by, 0.028, 0.016, 12, sq=3.0), "#38241c", 0.008, k=body)
        hood_ring = spl([(-bW * 0.86, bH * 0.98), (0, bH * 0.72), (bW * 0.86, bH * 0.98)], 20)
        Q.line(hood_ring, 0.130, INK); Q.line(hood_ring, 0.086, shade(bc, 0.92))
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.56, bH * 0.20, 0.068, 0.056, shade(bc, 0.90), flap=True, body=body)

    elif outfit in ("florist", "icecream"):
        ac = "#5c8a56" if outfit == "florist" else "#f58da8"
        _crew_neck(Q, bW, bH, c2, body=body)
        ap = np.array([[-bW * 0.54, bH * 0.72], [bW * 0.54, bH * 0.72], [bW * 0.88, -0.06], [-bW * 0.88, -0.06]])
        draw_out(Q, ap, ac, 0.015, k=body)
        for sd in (-1, 1):
            Q.line([[sd * bW * 0.44, bH * 1.02], [sd * bW * 0.46, bH * 0.70]], 0.026, ac, k=body)
        _pocket(Q, 0, bH * 0.28, bW * 0.42, 0.072, shade(ac, 0.88), flap=False, body=body)

    elif outfit in ("skater", "rollerskater", "hippie", "striker", "lifeguard", "boxer"):
        _crew_neck(Q, bW, bH, c2, body=body)
        if outfit == "lifeguard":
            draw_out(Q, np.array([[-0.026, bH * 0.66], [0.026, bH * 0.66], [0.026, bH * 0.42], [-0.026, bH * 0.42]]), "#fffaf0", 0.008, k=body)
            draw_out(Q, np.array([[-0.074, bH * 0.58], [0.074, bH * 0.58], [0.074, bH * 0.50], [-0.074, bH * 0.50]]), "#fffaf0", 0.008, k=body)
        elif outfit == "striker":
            for sx in (-bW * 0.48, 0.0, bW * 0.48):
                Q.fill(np.array([[sx - 0.042, bH * 1.04], [sx + 0.042, bH * 1.04], [sx + 0.042, -0.04], [sx - 0.042, -0.04]]), c2, k=body)
        elif outfit == "boxer":
            _belt(Q, bW, 0.10, "#eba934", "#d9363e", body=body, h=0.076)
        elif outfit == "hippie":
            draw_out(Q, ring(0, bH * 0.54, 0.088, 0.088, 22), "#f2c144", 0.011, k=body)
            Q.line([[0, bH * 0.62], [0, bH * 0.46]], 0.012, INK)
            Q.line([[-0.056, bH * 0.49], [0, bH * 0.55], [0.056, bH * 0.49]], 0.012, INK)
        else:
            Q.fill(np.array([[-bW * 1.15, bH * 0.58], [bW * 1.15, bH * 0.58], [bW * 1.15, bH * 0.42], [-bW * 1.15, bH * 0.42]]), c2, k=body)
            draw_out(Q, _star(0, bH * 0.50, 0.064, 0.028, 5), "#eba934", 0.009, k=body)

    elif outfit == "astronaut":
        draw_out(Q, ring(0, bH * 0.94, bW * 0.68, 0.066, 22, sq=2.6), "#c8d0dc", 0.013)
        panel = ring(0, bH * 0.56, bW * 0.42, 0.095, 16, sq=3.4)
        draw_out(Q, panel, "#dfe5ef", 0.012, k=body)
        for bx, col_ in ((-0.05, "#e04638"), (0.0, "#eba934"), (0.05, "#36a868")):
            Q.fill(ring(bx, bH * 0.56, 0.018, 0.018, 10), col_, k=panel)
        _belt(Q, bW, 0.11, "#d95b2b", "#c8d0dc", body=body)

    elif outfit == "ballerina":
        _crew_neck(Q, bW, bH, "#fffaf0", body=body)
        tutu = np.array([[-bW * 1.05, bH * 0.18], [bW * 1.05, bH * 0.18], [bW * 1.38, -0.14], [0, -0.18], [-bW * 1.38, -0.14]])
        draw_out(Q, tutu, shade(bc, 1.16), 0.014)
        _belt(Q, bW, bH * 0.22, c2, None, body=body, front=False, h=0.036)

    elif outfit == "magician":
        draw_out(Q, np.array([[-bW * 0.42, bH * 1.04], [bW * 0.42, bH * 1.04], [0, bH * 0.36]]), "#fffaf0", 0.014, k=body)
        _bowtie(Q, bH * 0.80, "#d9363e")
        for sd in (-1, 1):
            lap = np.array([[sd * bW * 0.38, bH * 1.02], [sd * bW * 0.78, bH * 0.72], [sd * bW * 0.44, bH * 0.56], [0, bH * 0.36]])
            draw_out(Q, lap, "#3d2a4a", 0.013, k=body)
        draw_out(Q, _star(bW * 0.52, bH * 0.34, 0.046, 0.020, 5), "#f2c144", 0.008, k=body)

    elif outfit == "beekeeper":
        draw_out(Q, ring(0, bH * 0.94, bW * 0.74, 0.068, 22), "#d6cbb4", 0.013)
        Q.line([[0, bH * 0.88], [0, 0.06]], 0.014, INK, k=body)
        for sd in (-1, 1):
            _pocket(Q, sd * bW * 0.52, bH * 0.44, 0.064, 0.056, "#e8dec6", flap=True, body=body)
        _belt(Q, bW, 0.088, "#8a6842", "#eba934", body=body)

    elif outfit == "barber":
        for sx in np.linspace(-bW * 0.85, bW * 0.85, 7):
            Q.fill(np.array([[sx - 0.028, bH * 1.04], [sx + 0.028, bH * 1.04], [sx + 0.028, -0.04], [sx - 0.028, -0.04]]), "#d9363e", k=body)
        _bowtie(Q, bH * 0.84, "#243a6e")
        _belt(Q, bW, 0.072, "#2a1c18", "#eba934", body=body)

    elif outfit == "viking":
        fur = spl([(-bW * 0.94, bH * 0.96), (-bW * 0.50, bH * 0.76), (0, bH * 0.72), (bW * 0.50, bH * 0.76), (bW * 0.94, bH * 0.96)], 20)
        for pt in fur[::3]:
            draw_out(Q, ring(pt[0], pt[1], 0.076, 0.062, 14), "#d4c2a4", 0.012)
        Q.line([[-bW * 0.72, bH * 0.86], [bW * 0.72, 0.08]], 0.054, INK, k=body)
        Q.line([[-bW * 0.72, bH * 0.86], [bW * 0.72, 0.08]], 0.036, "#5a321e", k=body)
        _belt(Q, bW, 0.10, "#4a2517", "#eba934", body=body, h=0.064)

    elif outfit == "pharaoh":
        # Broad Egyptian jeweled usekh collar + golden waist sash
        for r_, col_ in ((bW * 0.96, "#eba934"), (bW * 0.74, "#287c9e"), (bW * 0.52, "#eba934")):
            col_arc = spl([(-r_, bH * 0.98), (-r_ * 0.65, bH * (0.98 - r_ * 1.1)), (0, bH * (0.98 - r_ * 1.3)), (r_ * 0.65, bH * (0.98 - r_ * 1.1)), (r_, bH * 0.98)], 22)
            Q.line(col_arc, 0.068, INK, k=body); Q.line(col_arc, 0.044, col_, k=body)
        _belt(Q, bW, bH * 0.24, "#eba934", "#287c9e", body=body, h=0.062)

    elif outfit == "snowboarder":
        Q.fill(np.array([[-bW * 1.18, bH * 0.58], [bW * 1.18, bH * 0.58], [bW * 1.18, bH * 0.34], [-bW * 1.18, bH * 0.34]]), c2, k=body)
        Q.line([[0, bH * 0.94], [0, -0.02]], 0.018, INK, k=body)
        hood_ring = spl([(-bW * 0.88, bH * 0.98), (0, bH * 0.72), (bW * 0.88, bH * 0.98)], 20)
        Q.line(hood_ring, 0.140, INK); Q.line(hood_ring, 0.098, shade(bc, 0.88))

    elif outfit == "judge":
        # Crisp white judicial jabot/bands over deep ceremonial robe
        for sd in (-1, 1):
            jb = np.array([[sd * 0.012, bH * 0.96], [sd * 0.072, bH * 0.96], [sd * 0.088, bH * 0.58], [sd * 0.018, bH * 0.60]])
            draw_out(Q, jb, "#fffaf0", 0.010, k=body)
        Q.line([[0, bH * 0.60], [0, -0.58]], 0.012, "#423a4a", k=body)

    elif outfit == "jester":
        # Split diamond harlequin motley + pointed jester collar
        Q.fill(np.array([[0, bH * 1.06], [bW * 1.18, bH * 1.06], [bW * 1.18, -0.06], [0, -0.06]]), c2, k=body)
        pts = [(-bW * 0.86, bH * 0.98), (-bW * 0.56, bH * 0.64), (-bW * 0.24, bH * 0.88), (0, bH * 0.58), (bW * 0.24, bH * 0.88), (bW * 0.56, bH * 0.64), (bW * 0.86, bH * 0.98)]
        draw_out(Q, np.array(pts + [(bW * 0.86, bH * 1.06), (-bW * 0.86, bH * 1.06)]), "#eba934", 0.012, k=body)
        for bx, by in ((-bW * 0.56, bH * 0.62), (0, bH * 0.56), (bW * 0.56, bH * 0.62)):
            draw_out(Q, ring(bx, by, 0.022, 0.022, 10), "#fffaf0", 0.008)

    elif outfit == "dinokid":
        draw_out(Q, ring(0, bH * 0.42, bW * 0.56, bH * 0.36, 22), "#f2e6a4", 0.012, k=body)
        for ly in (bH * 0.58, bH * 0.42, bH * 0.26):
            Q.line([[-bW * 0.40, ly], [bW * 0.40, ly]], 0.010, "#cbb868", k=body)

    elif outfit == "diva":
        # Glamorous sparkling gown with sweetheart collar & waist gem
        Q.fill(np.array([[-bW * 0.56, bH * 1.04], [bW * 0.56, bH * 1.04], [bW * 0.42, bH * 0.78], [0, bH * 0.68], [-bW * 0.42, bH * 0.78]]), d.get("skin", "#fffaf0"), k=body)
        _belt(Q, bW, bH * 0.24, "#eba934", "#fffaf0", body=body, h=0.044)
        for sx, sy in ((-bW * 0.42, bH * 0.52), (bW * 0.46, bH * 0.42), (-bW * 0.28, bH * 0.08), (bW * 0.34, -0.14)):
            Q.fill(_star(sx, sy, 0.032, 0.012, 4), "#fff8d6", k=body)

    else:
        # Clean tailored fallback for any custom user outfit name
        _crew_neck(Q, bW, bH, shade(bc, 0.84), body=body)
        _belt(Q, bW, 0.075, belt_c, btn_c, body=body)


# ---------------------------------------------------------------------------
# ALL 20 BODY WEAR ACCESSORIES
# ---------------------------------------------------------------------------
def draw_body_wear(Q, R, d, body):
    bW, bH = R["bW"], R["bH"]
    front = R["bview"] == "front"
    for item in (d.get("wear") or ()):
        name, _, col_ov = item.partition(":")
        if not front and name not in ("muffler", "belt", "toolbelt", "strap", "sash"):
            continue
        if name == "lanyard":
            lc = col_ov or "#2c4f9a"
            Q.line([[-bW * 0.28, bH * 0.96], [0, bH * 0.46], [bW * 0.28, bH * 0.96]], 0.022, INK, k=body)
            Q.line([[-bW * 0.28, bH * 0.96], [0, bH * 0.46], [bW * 0.28, bH * 0.96]], 0.012, lc, k=body)
            draw_out(Q, ring(0, bH * 0.38, 0.052, 0.068, 14, sq=3.4), "#fffaf0", 0.011)
            Q.fill(ring(0, bH * 0.40, 0.036, 0.016, 10), lc)
        elif name == "bowtie":
            _bowtie(Q, bH * 0.78, col_ov or "#8a2f3a")
        elif name == "tie":
            _tie(Q, bW, bH, col_ov or "#8a2f3a", 0.92, 0.28, body=body)
        elif name == "chain":
            ch = spl([(-bW * 0.56, bH * 0.26), (-bW * 0.12, bH * 0.16), (bW * 0.32, bH * 0.24), (bW * 0.62, bH * 0.18)], 18)
            Q.line(ch, 0.022, INK, k=body); Q.line(ch, 0.012, col_ov or "#f5c644", k=body)
        elif name == "nametag":
            draw_out(Q, ring(bW * 0.44, bH * 0.64, 0.062, 0.032, 12, sq=3.2), "#fffdf7", 0.010, k=body)
            Q.line([[bW * 0.30, bH * 0.64], [bW * 0.56, bH * 0.64]], 0.010, col_ov or "#2c4f9a", k=body)
        elif name == "kerchief":
            kc = col_ov or "#d8342b"
            draw_out(Q, np.array([[-bW * 0.56, bH * 0.98], [bW * 0.56, bH * 0.98], [0.02, bH * 0.58]]), kc, 0.013)
        elif name == "muffler":
            mc = col_ov or "#e05a2b"
            if front:
                draw_out(Q, np.array([[bW * 0.22, bH * 0.80], [bW * 0.54, bH * 0.78], [bW * 0.62, bH * 0.30], [bW * 0.28, bH * 0.32]]), mc, 0.013)
            else:
                draw_out(Q, np.array([[-bW * 0.54, bH * 0.80], [-bW * 0.22, bH * 0.78], [-bW * 0.28, bH * 0.30], [-bW * 0.62, bH * 0.32]]), mc, 0.013)
            draw_out(Q, ring(0, bH * 0.90, bW * 0.78, 0.074, 22, sq=2.4), mc, 0.014)
        elif name == "belt":
            _belt(Q, bW, 0.082, col_ov or "#4a2517", "#eba934", body=body, front=front)
        elif name == "toolbelt":
            _belt(Q, bW, 0.095, col_ov or "#6a3a1e", "#eba934", body=body, front=front, h=0.058)
            for sd in (-1, 1):
                draw_out(Q, ring(sd * bW * 0.62, 0.06, 0.068, 0.064, 14, sq=3.4), "#8c522c", 0.011)
        elif name == "pouches":
            for sx in (-bW * 0.58, 0.0, bW * 0.58):
                draw_out(Q, ring(sx, 0.10, 0.056, 0.058, 12, sq=3.4), col_ov or "#7a4a24", 0.010)
        elif name == "braces":
            bc_ = col_ov or "#8a2f3a"
            for sd in (-1, 1):
                Q.line([[sd * bW * 0.44, bH * 1.00], [sd * bW * 0.42, 0.06]], 0.044, INK, k=body)
                Q.line([[sd * bW * 0.44, bH * 1.00], [sd * bW * 0.42, 0.06]], 0.026, bc_, k=body)
        elif name in ("beads", "necklace"):
            nc = col_ov or ("#fffaf0" if name == "beads" else "#f2c144")
            pts = curve((-bW * 0.46, bH * 0.94), (0, bH * 0.62), (bW * 0.46, bH * 0.94), 11)
            if name == "beads":
                for pt in pts:
                    draw_out(Q, ring(pt[0], pt[1], 0.022, 0.022, 10), nc, 0.007)
            else:
                Q.line(pts, 0.020, INK); Q.line(pts, 0.010, nc)
                draw_out(Q, ring(0, bH * 0.64, 0.028, 0.032, 12), "#d9363e", 0.008)
        elif name == "camera":
            Q.line([[-bW * 0.42, bH * 0.96], [0, bH * 0.46], [bW * 0.42, bH * 0.96]], 0.020, INK, k=body)
            draw_out(Q, ring(0, bH * 0.42, 0.095, 0.064, 16, sq=3.8), "#2c2832", 0.012)
            draw_out(Q, ring(0, bH * 0.42, 0.042, 0.042, 16), "#5cd0e8", 0.010)
        elif name == "badge":
            draw_out(Q, _star(bW * 0.50, bH * 0.64, 0.052, 0.024, 5), col_ov or "#f2c144", 0.009, k=body)
        elif name == "medal":
            Q.fill(np.array([[bW * 0.40, bH * 0.72], [bW * 0.58, bH * 0.72], [bW * 0.58, bH * 0.58], [bW * 0.40, bH * 0.58]]), col_ov or "#c9322c", k=body)
            draw_out(Q, ring(bW * 0.49, bH * 0.54, 0.038, 0.038, 14), "#f2c144", 0.009, k=body)
        elif name == "pen":
            Q.line([[-bW * 0.46, bH * 0.60], [-bW * 0.42, bH * 0.74]], 0.022, INK, k=body)
            Q.line([[-bW * 0.46, bH * 0.60], [-bW * 0.42, bH * 0.74]], 0.012, col_ov or "#2c5ca8", k=body)
        elif name == "strap":
            Q.line([[-bW * 0.74, bH * 0.96], [bW * 0.74, 0.06]], 0.052, INK, k=body)
            Q.line([[-bW * 0.74, bH * 0.96], [bW * 0.74, 0.06]], 0.032, col_ov or "#5a321e", k=body)
        elif name == "sash":
            Q.line([[-bW * 0.76, bH * 0.96], [bW * 0.78, 0.10]], 0.078, INK, k=body)
            Q.line([[-bW * 0.76, bH * 0.96], [bW * 0.78, 0.10]], 0.054, col_ov or "#c9322c", k=body)
        elif name == "walkie":
            draw_out(Q, ring(bW * 0.64, 0.16, 0.044, 0.072, 14, sq=3.6), "#2e2c36", 0.010)
            Q.line([[bW * 0.67, 0.22], [bW * 0.69, 0.34]], 0.014, INK)


# ---------------------------------------------------------------------------
# ALL 40 HATS (Native Golden Adventurer Style — Front, 3/4, Profile & Back!)
# ---------------------------------------------------------------------------
def draw_hat(H, R, d, head):
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    hat = d.get("hat")
    if not hat:
        return
    hc = d.get("hat_c", "#4a3228")
    bc = d.get("band_c", "#eba934")
    front = R["view"] == "front"
    W = lambda q: hwrap(q, deg, hw)
    hi = mixc(hc, "#ffffff", 0.30)

    def dome_arc(rx, ry, y0=0.44, top=1.22, n=26):
        t = np.linspace(math.pi, 0, n)
        top_c = np.stack([np.cos(t) * hw * rx, hh * y0 + np.sin(t) * hh * (top - y0)], 1)
        bot_c = spl([(hw * rx, hh * y0), (0, hh * (y0 - ry)), (-hw * rx, hh * y0)], 12)
        return np.vstack([top_c, bot_c[1:-1]])

    # 1. Signature Golden Adventurer Hero Goggles
    if hat == "goggles_hero":
        H.line(W([[-hw * 0.98, hh * 0.56], [hw * 0.98, hh * 0.56]]), 0.044, "#4a2c1d", k=head)
        if front:
            for sd in (-1, 1):
                gx = sd * 0.125
                draw_out(H, W(ring(gx, hh * 0.58, 0.092, 0.072, 22)), "#c98b32", 0.014)
                H.fill(W(ring(gx, hh * 0.58, 0.064, 0.048, 18)), "#5cd0e8")
                H.fill(W(ring(gx - 0.020, hh * 0.61, 0.022, 0.014, 12)), "#ffffff", a=0.78)
        else:
            draw_out(H, ring(0, hh * 0.56, 0.048, 0.036, 12, sq=3.2), "#c98b32", 0.010)

    # 2. Aviator Pilot Helmet + Forehead Goggles
    elif hat == "aviator":
        for sd in (-1, 1):
            flap = W(spl([(sd * hw * 0.88, hh * 0.50), (sd * hw * 1.12, hh * 0.10), (sd * hw * 1.06, -hh * 0.54), (sd * hw * 0.86, -hh * 0.48), (sd * hw * 0.88, hh * 0.12)], 20))
            draw_out(H, flap, shade(hc, 0.86), OUT * 0.86)
        cap = W(dome_arc(1.06, 0.08, 0.36, 1.16)) if front else dome_arc(1.08, 0.65, 0.10, 1.16)
        draw_out(H, cap, hc, OUT * 0.96)
        H.line(W([[0, hh * 0.46], [0, hh * 1.14]]), 0.012, shade(hc, 0.68), k=cap)
        if front:
            for sd in (-1, 1):
                gx = sd * 0.122
                draw_out(H, W(ring(gx, hh * 0.56, 0.088, 0.068, 22)), "#c98b32", 0.013)
                H.fill(W(ring(gx, hh * 0.56, 0.060, 0.044, 16)), "#6ad4ea")
                H.fill(W(ring(gx - 0.018, hh * 0.59, 0.020, 0.013, 10)), "#ffffff", a=0.76)

    # 3. Chef Toque
    elif hat == "chef":
        band = W(ring(0, hh * 0.72, hw * 0.94, 0.115, 28, sq=3.2))
        for cx, cy, rx, ry in [(-0.23, hh * 1.28, 0.150, 0.155), (0.0, hh * 1.44, 0.175, 0.175), (0.23, hh * 1.28, 0.150, 0.155)]:
            draw_out(H, W(ring(cx, cy, rx, ry, 22)), hc, OUT * 0.94)
        H.fill(W(ring(0, hh * 1.16, hw * 0.86, 0.16, 24)), hc)
        draw_out(H, band, shade(hc, 0.94), OUT * 0.92)
        for u in (-0.16, 0.0, 0.16):
            H.line(W([[u, hh * 0.84], [u * 1.12, hh * 1.22]]), 0.009, "#d6ccb8")

    # 4. Top Hat
    elif hat == "tophat":
        draw_out(H, W(ring(0, hh * 0.62, hw * 1.34, 0.070, 30, sq=2.4)), shade(hc, 0.85), OUT * 0.95)
        crown = W(spl([(-hw * 0.84, hh * 0.64), (-hw * 0.96, hh * 1.66), (0, hh * 1.72), (hw * 0.96, hh * 1.66), (hw * 0.84, hh * 0.64)], 34))
        draw_out(H, crown, hc, OUT * 0.98)
        H.fill(W(np.array([[-hw * 1.0, hh * 0.86], [hw * 1.0, hh * 0.86], [hw * 1.0, hh * 0.64], [-hw * 1.0, hh * 0.64]])), bc, k=crown)
        H.line(W([[-hw * 0.42, hh * 1.56], [-hw * 0.36, hh * 0.92]]), 0.028, "#ffffff", a=0.26, k=crown)

    # 5. Bowler Hat
    elif hat == "bowler":
        brim = W(spl([(-hw * 1.28, hh * 0.68), (-hw * 0.72, hh * 0.56), (0, hh * 0.54), (hw * 0.72, hh * 0.56), (hw * 1.28, hh * 0.68), (hw * 0.86, hh * 0.46), (0, hh * 0.44), (-hw * 0.86, hh * 0.46)], 36))
        draw_out(H, brim, shade(hc, 0.82), OUT * 0.94)
        dome = W(dome_arc(0.94, 0.06, 0.56, 1.50))
        draw_out(H, dome, hc, OUT * 0.98)
        H.fill(W(np.array([[-hw * 1.0, hh * 0.78], [hw * 1.0, hh * 0.78], [hw * 1.0, hh * 0.54], [-hw * 1.0, hh * 0.54]])), bc, k=dome)
        H.fill(W(ring(-hw * 0.30, hh * 1.18, 0.11, 0.052, 16)), "#ffffff", a=0.28, k=dome)

    # 6. Cozy Ribbed Beanie
    elif hat == "beanie":
        draw_out(H, W(ring(0, hh * 1.28, 0.088, 0.082, 16)), shade(hc, 1.14), OUT * 0.82)
        dome = W(dome_arc(1.04, 0.08, 0.48, 1.26))
        draw_out(H, dome, hc, OUT * 0.96)
        for rx in (-hw * 0.52, 0.0, hw * 0.52):
            H.line(W(curve((rx * 1.12, hh * 0.56), (rx * 0.78, hh * 0.94), (0, hh * 1.24), 12)), 0.011, shade(hc, 0.74), k=dome)
        cuff = W(ring(0, hh * 0.50, hw * 1.08, 0.095, 28, sq=3.0))
        draw_out(H, cuff, shade(hc, 0.86), OUT * 0.90)
        for rx in np.linspace(-hw * 0.86, hw * 0.86, 9):
            H.line(W([[rx, hh * 0.59], [rx, hh * 0.41]]), 0.008, shade(hc, 0.66), k=cuff)

    # 7. Cap / Ballcap / Engine Cap
    elif hat in ("cap", "ballcap", "engine"):
        dome = W(dome_arc(1.04, 0.06, 0.48, 1.18 if hat != "engine" else 1.26))
        draw_out(H, dome, hc, OUT * 0.96)
        if hat == "engine":
            for sx in np.linspace(-hw * 0.80, hw * 0.80, 7):
                H.line(W([[sx, hh * 0.52], [sx * 0.5, hh * 1.22]]), 0.016, "#eef4fa", k=dome)
        elif hat == "ballcap":
            H.line(W([[0, hh * 0.54], [0, hh * 1.16]]), 0.010, shade(hc, 0.72), k=dome)
            draw_out(H, W(ring(0, hh * 1.19, 0.036, 0.024, 12)), bc, 0.009)
            if front:
                draw_out(H, W(ring(0, hh * 0.82, 0.072, 0.062, 16)), bc, 0.010, k=dome)
        if front:
            bill = W(spl([(-hw * 0.98, hh * 0.52), (-hw * 0.64, hh * 0.34), (0, hh * 0.28), (hw * 0.88, hh * 0.34), (hw * 1.28, hh * 0.48), (hw * 0.96, hh * 0.58), (0, hh * 0.54)], 28))
            draw_out(H, bill, shade(hc, 0.76) if hat != "engine" else "#23222c", OUT * 0.88)

    # 8. Police / Captain Peaked Officer Cap
    elif hat in ("police", "captain"):
        top = W(spl([(-hw * 0.96, hh * 0.68), (-hw * 1.14, hh * 1.10), (0, hh * 1.32), (hw * 1.14, hh * 1.10), (hw * 0.96, hh * 0.68)], 32))
        draw_out(H, top, hc, OUT * 0.96)
        band = W(ring(0, hh * 0.62, hw * 0.98, 0.090, 26, sq=3.4))
        draw_out(H, band, "#1f222e", OUT * 0.86)
        H.line(W([[-hw * 0.94, hh * 0.62], [hw * 0.94, hh * 0.62]]), 0.022, "#eba934", k=band)
        if front:
            visor = W(spl([(-hw * 0.98, hh * 0.54), (-hw * 0.52, hh * 0.32), (0, hh * 0.28), (hw * 0.52, hh * 0.32), (hw * 0.98, hh * 0.54), (0, hh * 0.50)], 26))
            draw_out(H, visor, "#1e1a24", OUT * 0.88)
            H.line(W([[-hw * 0.48, hh * 0.42], [hw * 0.30, hh * 0.38]]), 0.014, "#ffffff", a=0.45, k=visor)
            draw_out(H, W(_star(0, hh * 0.96, 0.088, 0.042, 5 if hat == "police" else 6)), "#f2c144", 0.011)

    # 9. Hardhat
    elif hat == "hardhat":
        dome = W(dome_arc(1.06, 0.04, 0.50, 1.26))
        draw_out(H, dome, hc, OUT * 0.96)
        draw_out(H, W(ring(0, hh * 0.96, 0.072, hh * 0.30, 18, sq=3.4)), shade(hc, 1.12), 0.011, k=dome)
        H.fill(W(ring(-hw * 0.42, hh * 0.98, 0.095, 0.045, 16)), "#ffffff", a=0.46, k=dome)
        brim = W(ring(0, hh * 0.48, hw * 1.24, 0.064, 28, sq=2.4))
        draw_out(H, brim, shade(hc, 0.88), OUT * 0.90)

    # 10. Firefighter Helmet
    elif hat == "fire":
        back_brim = W(spl([(-hw * 1.38, hh * 0.44), (-hw * 1.12, hh * 0.22), (0, hh * 0.16), (hw * 1.12, hh * 0.22), (hw * 1.38, hh * 0.44), (hw * 1.05, hh * 0.60), (-hw * 1.05, hh * 0.60)], 30))
        draw_out(H, back_brim, shade(hc, 0.84), OUT * 0.92)
        dome = W(dome_arc(1.04, 0.06, 0.50, 1.28))
        draw_out(H, dome, hc, OUT * 0.96)
        if front:
            shield = W(np.array([[-0.11, hh * 1.14], [0.11, hh * 1.14], [0.13, hh * 0.72], [0, hh * 0.56], [-0.13, hh * 0.72]]))
            draw_out(H, shield, "#f2c144", 0.012)
            H.fill(W(ring(0, hh * 0.86, 0.044, 0.048, 12)), "#c9322c", k=shield)

    # 11. Army Combat Helmet
    elif hat == "army":
        dome = W(dome_arc(1.12, 0.12, 0.36, 1.18))
        draw_out(H, dome, hc, OUT * 0.96)
        H.line(W([[-hw * 1.08, hh * 0.54], [hw * 1.08, hh * 0.54]]), 0.026, shade(hc, 0.76), k=dome)
        H.fill(W(ring(-hw * 0.38, hh * 0.92, 0.105, 0.048, 16)), "#ffffff", a=0.28, k=dome)

    # 12. Flatcap / Tweed Newsboy Cap
    elif hat == "flatcap":
        top = W(spl([(-hw * 1.10, hh * 0.56), (-hw * 1.04, hh * 0.98), (0, hh * 1.08), (hw * 1.06, hh * 0.96), (hw * 1.18, hh * 0.54), (0, hh * 0.44)], 30))
        draw_out(H, top, hc, OUT * 0.96)
        if front:
            bill = W(spl([(-hw * 0.88, hh * 0.50), (0, hh * 0.32), (hw * 1.04, hh * 0.46), (0, hh * 0.52)], 20))
            draw_out(H, bill, shade(hc, 0.74), OUT * 0.86)
        H.line(W([[-hw * 0.72, hh * 0.82], [0, hh * 0.88], [hw * 0.72, hh * 0.82]]), 0.012, hi, a=0.42, k=top)

    # 13. French Beret
    elif hat == "beret":
        draw_out(H, W(ring(hw * 0.08, hh * 1.18, 0.032, 0.048, 12)), shade(hc, 0.78), 0.010)
        ber = W(spl([(-hw * 1.14, hh * 0.60), (-hw * 1.24, hh * 0.98), (-hw * 0.34, hh * 1.18), (hw * 0.74, hh * 1.12), (hw * 1.16, hh * 0.76), (hw * 0.96, hh * 0.48), (0, hh * 0.44)], 32))
        draw_out(H, ber, hc, OUT * 0.96)
        H.line(W(curve((-hw * 0.72, hh * 0.92), (-hw * 0.08, hh * 1.04), (hw * 0.58, hh * 0.94), 14)), 0.020, hi, a=0.45, k=ber)

    # 14. Bandana
    elif hat == "bandana":
        if not front:
            for sd in (-1, 1):
                tl = spl([(0, hh * 0.42), (sd * 0.16, hh * 0.24), (sd * 0.24, -hh * 0.06), (sd * 0.12, -hh * 0.08), (0, hh * 0.32)], 16)
                draw_out(H, tl, shade(hc, 0.86), OUT * 0.78)
        else:
            tl = W(spl([(-hw * 0.96, hh * 0.54), (-hw * 1.24, hh * 0.34), (-hw * 1.30, hh * 0.10), (-hw * 1.04, hh * 0.22), (-hw * 0.86, hh * 0.44)], 16))
            draw_out(H, tl, shade(hc, 0.88), OUT * 0.78)
        cap = W(dome_arc(1.04, 0.06, 0.48, 1.12))
        draw_out(H, cap, hc, OUT * 0.94)
        H.line(W([[-hw * 1.02, hh * 0.52], [hw * 1.02, hh * 0.52]]), 0.044, shade(hc, 0.84), k=cap)
        H.line(W([[-hw * 1.02, hh * 0.52], [hw * 1.02, hh * 0.52]]), 0.014, "#fffaf0", a=0.55, k=cap)

    # 15. Wide Cowboy / Explorer Hat, Fedora & Ranger Campaign Hat
    elif hat in ("wide", "fedora", "ranger"):
        bw_ = 1.56 if hat == "wide" else (1.42 if hat == "ranger" else 1.34)
        brim = W(spl([(-hw * bw_, hh * (0.72 if hat == "wide" else 0.54)), (-hw * 0.80, hh * 0.48), (0, hh * 0.46), (hw * 0.80, hh * 0.48), (hw * bw_, hh * (0.72 if hat == "wide" else 0.54)), (hw * 0.95, hh * 0.38), (0, hh * 0.34), (-hw * 0.95, hh * 0.38)], 36))
        draw_out(H, brim, shade(hc, 0.84), OUT * 0.94)
        if hat == "ranger":
            crown = W(spl([(-hw * 0.94, hh * 0.52), (-hw * 0.62, hh * 1.14), (0, hh * 1.48), (hw * 0.62, hh * 1.14), (hw * 0.94, hh * 0.52)], 30))
        else:
            crown = W(spl([(-hw * 0.94, hh * 0.52), (-hw * 0.84, hh * 1.26), (-hw * 0.38, hh * 1.34), (0, hh * 1.20), (hw * 0.38, hh * 1.34), (hw * 0.84, hh * 1.26), (hw * 0.94, hh * 0.52)], 36))
        draw_out(H, crown, hc, OUT * 0.98)
        H.fill(W(np.array([[-hw * 1.0, hh * 0.72], [hw * 1.0, hh * 0.72], [hw * 1.0, hh * 0.50], [-hw * 1.0, hh * 0.50]])), bc, k=crown)
        H.line(W([[-hw * 0.92, hh * 0.72], [hw * 0.92, hh * 0.72]]), 0.010, INK, k=crown)

    # 16. Straw Sunhat & Boater
    elif hat in ("straw", "boater"):
        sc = hc if _lum(hc) > 0.45 else "#e8c474"
        bw_ = 1.56 if hat == "straw" else 1.38
        draw_out(H, W(ring(0, hh * 0.54, hw * bw_, 0.092 if hat == "straw" else 0.068, 32, sq=2.2)), shade(sc, 0.90), OUT * 0.94)
        if hat == "boater":
            crown = W(np.array([[-hw * 0.92, hh * 0.56], [-hw * 0.90, hh * 1.12], [hw * 0.90, hh * 1.12], [hw * 0.92, hh * 0.56]]))
        else:
            crown = W(dome_arc(0.94, 0.06, 0.56, 1.30))
        draw_out(H, crown, sc, OUT * 0.96)
        H.fill(W(np.array([[-hw * 1.0, hh * 0.78], [hw * 1.0, hh * 0.78], [hw * 1.0, hh * 0.56], [-hw * 1.0, hh * 0.56]])), bc, k=crown)
        for rx in np.linspace(-hw * 0.70, hw * 0.70, 5):
            H.line(W([[rx, hh * 0.84], [rx * 0.8, hh * 1.06]]), 0.008, shade(sc, 0.78), k=crown)

    # 17. Safari Pith Helmet
    elif hat == "pith":
        pc = hc if _lum(hc) > 0.45 else "#e6d8b4"
        brim = W(spl([(-hw * 1.44, hh * 0.46), (-hw * 0.76, hh * 0.40), (0, hh * 0.38), (hw * 0.76, hh * 0.40), (hw * 1.44, hh * 0.46), (hw * 0.98, hh * 0.64), (-hw * 0.98, hh * 0.64)], 32))
        draw_out(H, brim, shade(pc, 0.88), OUT * 0.92)
        dome = W(dome_arc(0.98, 0.06, 0.56, 1.36))
        draw_out(H, dome, pc, OUT * 0.96)
        H.fill(W(np.array([[-hw * 1.0, hh * 0.74], [hw * 1.0, hh * 0.74], [hw * 1.0, hh * 0.54], [-hw * 1.0, hh * 0.54]])), "#6a3a1e", k=dome)
        draw_out(H, W(ring(0, hh * 1.38, 0.044, 0.028, 12)), shade(pc, 0.82), 0.009)

    # 18. Cloche & Bucket Hat
    elif hat in ("cloche", "bucket"):
        brim = W(spl([(-hw * 1.28, hh * 0.36), (-hw * 0.82, hh * 0.44), (0, hh * 0.46), (hw * 0.82, hh * 0.44), (hw * 1.28, hh * 0.36), (hw * 1.02, hh * 0.66), (-hw * 1.02, hh * 0.66)], 32))
        draw_out(H, brim, shade(hc, 0.84), OUT * 0.92)
        dome = W(dome_arc(1.00, 0.04, 0.54, 1.22))
        draw_out(H, dome, hc, OUT * 0.96)
        H.fill(W(np.array([[-hw * 1.04, hh * 0.72], [hw * 1.04, hh * 0.72], [hw * 1.04, hh * 0.54], [-hw * 1.04, hh * 0.54]])), bc, k=dome)
        if hat == "cloche" and front:
            draw_out(H, W(ring(hw * 0.72, hh * 0.64, 0.072, 0.052, 16)), bc, 0.010)

    # 19. Royal Crown
    elif hat == "crown":
        cc = "#f2c144"
        base = W(np.array([
            [-hw * 0.88, hh * 0.68], [-hw * 0.98, hh * 1.34], [-hw * 0.52, hh * 1.00],
            [-hw * 0.24, hh * 1.44], [0, hh * 1.04], [hw * 0.24, hh * 1.44],
            [hw * 0.52, hh * 1.00], [hw * 0.98, hh * 1.34], [hw * 0.88, hh * 0.68]
        ]))
        draw_out(H, base, cc, OUT * 0.94)
        H.fill(W(np.array([[-hw * 0.92, hh * 0.88], [hw * 0.92, hh * 0.88], [hw * 0.92, hh * 0.68], [-hw * 0.92, hh * 0.68]])), "#b82834", k=base)
        for gx, col_ in ((-hw * 0.48, "#3aa8d8"), (0.0, "#d9363e"), (hw * 0.48, "#36a868")):
            draw_out(H, W(ring(gx, hh * 0.78, 0.044, 0.036, 12)), col_, 0.009)

    # 20. Wizard Pointed Hat
    elif hat == "wizard":
        draw_out(H, W(ring(0, hh * 0.58, hw * 1.56, 0.105, 34, sq=2.2)), shade(hc, 0.86), OUT * 0.96)
        cone = W(spl([(-hw * 0.96, hh * 0.60), (-hw * 0.62, hh * 1.38), (hw * 0.28, hh * 2.02), (hw * 0.62, hh * 1.72), (hw * 0.54, hh * 1.24), (hw * 0.96, hh * 0.60)], 36))
        draw_out(H, cone, hc, OUT * 0.98)
        H.fill(W(np.array([[-hw * 1.0, hh * 0.80], [hw * 1.0, hh * 0.80], [hw * 1.0, hh * 0.58], [-hw * 1.0, hh * 0.58]])), bc, k=cone)
        if front:
            draw_out(H, W(_star(-hw * 0.18, hh * 1.18, 0.072, 0.032, 5)), "#f5d04c", 0.008, k=cone)
            draw_out(H, W(_star(hw * 0.28, hh * 1.44, 0.052, 0.022, 5)), "#f5d04c", 0.007, k=cone)

    # 21. Pirate Captain Hat
    elif hat == "pirate":
        hat_p = W(spl([(-hw * 1.52, hh * 0.62), (-hw * 1.22, hh * 1.22), (0, hh * 1.48), (hw * 1.22, hh * 1.22), (hw * 1.52, hh * 0.62), (hw * 0.82, hh * 0.46), (0, hh * 0.50), (-hw * 0.82, hh * 0.46)], 38))
        draw_out(H, hat_p, hc, OUT * 0.98)
        H.line(W(spl([(-hw * 1.44, hh * 0.66), (-hw * 1.14, hh * 1.18), (0, hh * 1.40), (hw * 1.14, hh * 1.18), (hw * 1.44, hh * 0.66)], 28)), 0.026, "#eba934", k=hat_p)
        if front:
            draw_out(H, W(ring(0, hh * 0.94, 0.088, 0.074, 18)), "#fffaf0", 0.011)
            H.fill(W(ring(-0.030, hh * 0.95, 0.018, 0.020, 10)), INK)
            H.fill(W(ring(0.030, hh * 0.95, 0.018, 0.020, 10)), INK)

    # 22. Fez
    elif hat == "fez":
        fez = W(np.array([[-hw * 0.82, hh * 0.60], [-hw * 0.66, hh * 1.38], [hw * 0.66, hh * 1.38], [hw * 0.82, hh * 0.60]]))
        draw_out(H, fez, hc if _lum(hc) > 0.15 else "#b82834", OUT * 0.96)
        ts = W(spl([(0, hh * 1.38), (hw * 0.58, hh * 1.32), (hw * 0.84, hh * 0.90)], 14))
        H.line(ts, 0.028, INK); H.line(ts, 0.016, "#22181e")
        draw_out(H, W(ring(hw * 0.86, hh * 0.82, 0.040, 0.056, 12)), "#22181e", 0.009)

    # 23. Conical Kasa Hat
    elif hat == "kasa":
        kc = hc if _lum(hc) > 0.35 else "#d6b470"
        cone = W(np.array([[-hw * 1.72, hh * 0.44], [0, hh * 1.32], [hw * 1.72, hh * 0.44], [0, hh * 0.36]]))
        draw_out(H, cone, kc, OUT * 0.96)
        for rx in (-hw * 1.10, -hw * 0.52, 0.0, hw * 0.52, hw * 1.10):
            H.line(W([[0, hh * 1.28], [rx, hh * 0.44]]), 0.009, shade(kc, 0.72), k=cone)
        H.line(W([[-hw * 1.48, hh * 0.52], [hw * 1.48, hh * 0.52]]), 0.012, shade(kc, 0.76), k=cone)

    # 24. Crested Classical Bronze Helmet
    elif hat == "crested":
        plume = W(spl([(-hw * 0.72, hh * 0.92), (-hw * 0.82, hh * 1.62), (0, hh * 1.78), (hw * 0.82, hh * 1.62), (hw * 0.72, hh * 0.92)], 30))
        draw_out(H, plume, "#c9322c", OUT * 0.94)
        dome = W(dome_arc(1.08, 0.08, 0.44, 1.24))
        draw_out(H, dome, "#c9963e", OUT * 0.96)
        H.fill(W(ring(-hw * 0.36, hh * 0.92, 0.10, 0.048, 16)), "#fff8d6", a=0.45, k=dome)
        if front:
            for sd in (-1, 1):
                chk = W(np.array([[sd * hw * 0.86, hh * 0.48], [sd * hw * 1.08, hh * 0.48], [sd * hw * 1.00, -hh * 0.24], [sd * hw * 0.78, -hh * 0.16]]))
                draw_out(H, chk, "#b8822e", 0.012)

    # 25. Medieval Knight Steel Helm
    elif hat == "knight":
        sc = hc if _lum(hc) > 0.35 else "#9ba4b4"
        if not front:
            draw_out(H, dome_arc(1.12, 0.88, -0.10, 1.22), sc, OUT * 0.98)
        else:
            dome = W(dome_arc(1.10, 0.06, 0.36, 1.24))
            draw_out(H, dome, sc, OUT * 0.98)
            for sd in (-1, 1):
                cheek = W(np.array([[sd * hw * 0.74, hh * 0.42], [sd * hw * 1.12, hh * 0.42], [sd * hw * 1.06, -hh * 0.76], [sd * hw * 0.74, -hh * 0.68]]))
                draw_out(H, cheek, shade(sc, 0.90), 0.014)
            H.line(W([[0, hh * 0.46], [0, hh * 1.22]]), 0.016, "#586274", k=dome)
            H.fill(W(ring(-hw * 0.38, hh * 0.94, 0.11, 0.052, 16)), "#ffffff", a=0.52, k=dome)

    # 26. Bike Cycling Helmet
    elif hat == "bike":
        dome = W(spl([(-hw * 1.18, hh * 0.50), (-hw * 1.04, hh * 1.10), (0, hh * 1.24), (hw * 1.06, hh * 1.12), (hw * 1.26, hh * 0.50), (0, hh * 0.44)], 32))
        draw_out(H, dome, hc, OUT * 0.94)
        for vx in (-hw * 0.44, 0.0, hw * 0.44):
            draw_out(H, W(ring(vx, hh * 0.86, 0.044, 0.11, 12, sq=3.0)), "#26222c", 0.008, k=dome)

    # 27. Sport Visor
    elif hat == "visor":
        H.line(W([[-hw * 1.04, hh * 0.52], [hw * 1.04, hh * 0.52]]), 0.068, INK)
        H.line(W([[-hw * 1.02, hh * 0.52], [hw * 1.02, hh * 0.52]]), 0.044, hc)
        if front:
            bill = W(spl([(-hw * 1.02, hh * 0.48), (-hw * 0.54, hh * 0.28), (0, hh * 0.24), (hw * 0.54, hh * 0.28), (hw * 1.02, hh * 0.48), (0, hh * 0.46)], 24))
            draw_out(H, bill, shade(hc, 0.84), OUT * 0.86)

    # 28. Turban / Headwrap
    elif hat == "wrap":
        t1 = W(ring(0, hh * 0.84, hw * 1.16, hh * 0.46, 30))
        draw_out(H, t1, hc, OUT * 0.96)
        H.line(W(curve((-hw * 1.02, hh * 0.62), (0, hh * 0.92), (hw * 1.02, hh * 0.62), 18)), 0.016, shade(hc, 0.72), k=t1)
        H.line(W(curve((-hw * 0.96, hh * 0.92), (0, hh * 0.66), (hw * 0.96, hh * 0.92), 18)), 0.016, shade(hc, 0.72), k=t1)
        if front:
            draw_out(H, W(ring(0, hh * 0.82, 0.062, 0.072, 16)), "#eba934", 0.010)
            H.fill(W(ring(0, hh * 0.82, 0.036, 0.042, 12)), "#d9363e")

    # 29. Nightcap
    elif hat == "nightcap":
        tail = W(spl([(-hw * 0.96, hh * 0.54), (-hw * 0.72, hh * 1.24), (hw * 0.54, hh * 1.38), (hw * 1.34, hh * 0.88), (hw * 0.98, hh * 0.54)], 30))
        draw_out(H, tail, hc, OUT * 0.94)
        draw_out(H, W(ring(hw * 1.36, hh * 0.82, 0.092, 0.092, 16)), "#fffaf0", OUT * 0.82)
        draw_out(H, W(ring(0, hh * 0.52, hw * 1.06, 0.082, 26, sq=3.0)), "#fffaf0", OUT * 0.86)

    # 30. Headscarf, Hood, Cowl & Balaclava (Full Head-Framing Wraps!)
    elif hat in ("scarf", "hood", "cowl", "balaclava"):
        if not front:
            draw_out(H, dome_arc(1.12, 0.96, -0.14, 1.18), hc, OUT * 0.96)
            H.line(curve((-hw * 0.50, hh * 0.52), (0, hh * 0.68), (hw * 0.50, hh * 0.52), 14), 0.018, hi, a=0.45)
        else:
            # Outer framing hood/scarf around head perimeter without blocking face!
            t_out = np.linspace(math.pi * 1.26, -math.pi * 0.26, 36)
            outer = np.stack([np.cos(t_out) * hw * 1.16, np.sin(t_out) * hh * 1.16], 1)
            t_in = np.linspace(-math.pi * 0.18, math.pi * 1.18, 28)
            inner = np.stack([np.cos(t_in) * hw * 0.88, np.sin(t_in) * hh * 0.82 - hh * 0.04], 1)
            frame = W(np.vstack([outer, inner]))
            draw_out(H, frame, hc, OUT * 0.92)
            if hat == "balaclava":
                chin = W(spl([(-hw * 0.96, -hh * 0.16), (0, -hh * 0.24), (hw * 0.96, -hh * 0.16), (hw * 0.92, -hh * 1.02), (0, -hh * 1.12), (-hw * 0.92, -hh * 1.02)], 28))
                draw_out(H, chin, hc, OUT * 0.88, k=head)
            if hat in ("scarf", "cowl"):
                drape = W(ring(0, -hh * 0.98, hw * 0.92, 0.11, 22, sq=2.4))
                draw_out(H, drape, shade(hc, 0.90), OUT * 0.84)

    else:
        # Clean tailored cap fallback for any custom user hat name
        draw_out(H, W(dome_arc(1.04, 0.06, 0.48, 1.18)), hc, OUT * 0.94)


# ---------------------------------------------------------------------------
# ALL 14 HEAD & FACE WEAR ACCESSORIES
# ---------------------------------------------------------------------------
def draw_head_wear(H, R, d, head, cx, ey):
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    front = R["view"] == "front"
    W = lambda q: hwrap(q, deg, hw)

    for item in (d.get("wear") or ()):
        name, _, col_ov = item.partition(":")
        if name == "headband":
            hc_ = col_ov or "#e04638"
            H.line(W([[-hw * 1.02, hh * 0.50], [hw * 1.02, hh * 0.50]]), 0.064, INK, k=head)
            H.line(W([[-hw * 1.02, hh * 0.50], [hw * 1.02, hh * 0.50]]), 0.042, hc_, k=head)
            if not front:
                for sd in (-1, 1):
                    H.line([[0, hh * 0.50], [sd * 0.14, hh * 0.24]], 0.030, INK)
                    H.line([[0, hh * 0.50], [sd * 0.14, hh * 0.24]], 0.018, hc_)
        elif name == "topknot":
            tc = d.get("hair_c", "#241d22")
            draw_out(H, W(ring(0, hh * 1.16, 0.120, 0.105, 18)), tc, OUT * 0.86)
            draw_out(H, W(ring(0, hh * 1.02, 0.095, 0.030, 14, sq=2.6)), col_ov or "#eba934", 0.009)
        elif name == "flower" and front:
            fc = col_ov or "#e85d75"
            fx, fy = hw * 0.78, hh * 0.54
            for a_ in np.linspace(0, 2 * math.pi, 5, endpoint=False):
                draw_out(H, W(ring(fx + math.cos(a_) * 0.046, fy + math.sin(a_) * 0.046, 0.038, 0.038, 12)), fc, 0.008)
            draw_out(H, W(ring(fx, fy, 0.030, 0.030, 12)), "#f5d04c", 0.007)
        elif name == "earrings":
            ec = col_ov or "#f2c144"
            for sd in (-1, 1):
                draw_out(H, W(ring(sd * hw * 1.02, ey - 0.04, 0.036, 0.042, 14)), ec, 0.009)
        elif name == "headset":
            H.line(W(spl([(-hw * 1.04, ey), (-hw * 0.92, hh * 0.86), (0, hh * 1.12), (hw * 0.92, hh * 0.86), (hw * 1.04, ey)], 26)), 0.034, INK)
            for sd in (-1, 1):
                draw_out(H, W(ring(sd * hw * 1.04, ey, 0.056, 0.088, 16, sq=2.8)), "#2d2a34", 0.011)
            if front:
                H.line(W(curve((hw * 0.96, ey - 0.04), (hw * 0.54, ey - 0.14), (cx + 0.08, ey - 0.12), 14)), 0.016, INK)
        elif name == "goggles":
            H.line(W([[-hw * 0.98, hh * 0.54], [hw * 0.98, hh * 0.54]]), 0.040, "#4a2c1d", k=head)
            if front:
                for sd in (-1, 1):
                    gx = sd * 0.118
                    draw_out(H, W(ring(gx, hh * 0.56, 0.084, 0.064, 20)), "#c98b32", 0.013)
                    H.fill(W(ring(gx, hh * 0.56, 0.056, 0.042, 16)), "#5cd0e8")
                    H.fill(W(ring(gx - 0.018, hh * 0.59, 0.018, 0.012, 10)), "#ffffff", a=0.75)
        elif name == "headlamp":
            H.line(W([[-hw * 1.02, hh * 0.54], [hw * 1.02, hh * 0.54]]), 0.042, "#2e2c36", k=head)
            if front:
                draw_out(H, W(ring(0, hh * 0.56, 0.078, 0.058, 16, sq=3.0)), "#464a56", 0.011)
                H.fill(W(ring(0, hh * 0.56, 0.048, 0.036, 14)), "#fff39e")
        elif name == "pencil" and front:
            H.line(W([[hw * 0.78, ey + 0.02], [hw * 1.18, ey + 0.18]]), 0.026, INK)
            H.line(W([[hw * 0.78, ey + 0.02], [hw * 1.18, ey + 0.18]]), 0.014, "#f2c144")
        elif name == "grass" and front:
            H.line(W(curve((cx + 0.05, ey - 0.11), (cx + 0.18, ey - 0.09), (cx + 0.30, ey - 0.15), 12)), 0.018, INK)
            H.line(W(curve((cx + 0.05, ey - 0.11), (cx + 0.18, ey - 0.09), (cx + 0.30, ey - 0.15), 12)), 0.009, "#78b84c")
        elif name == "mask" and front:
            H.line(W([[-hw * 0.96, ey - 0.08], [hw * 0.96, ey - 0.08]]), 0.014, INK, k=head)
            draw_out(H, W(ring(cx, ey - 0.11, 0.145, 0.092, 22, sq=3.0)), col_ov or "#d8eef8", 0.012)
        elif name == "monocle" and front:
            gl = W(ring(cx + 0.112, ey + 0.004, 0.086, 0.082, 26))
            H.fill(gl, "#a8ecff", a=0.24)
            H.line(np.vstack([gl, gl[0]]), 0.018, "#eba934")
            H.line(W([[cx + 0.194, ey - 0.014], [cx + 0.225, ey - 0.175]]), 0.009, "#eba934")
        elif name in ("shades", "aviators") and front:
            for sd in (-1, 1):
                ex = cx + sd * 0.112
                gl = W(ring(ex, ey + 0.004, 0.088, 0.074, 24, sq=2.8))
                draw_out(H, gl, "#231926", 0.014)
                H.line(W([[ex - 0.042, ey + 0.048], [ex - 0.008, ey - 0.036]]), 0.016, "#ffffff", a=0.45, k=gl)
            H.line(W([[cx - 0.026, ey + 0.016], [cx + 0.026, ey + 0.016]]), 0.018, INK)
        elif name == "eyepatch" and front:
            ep = W(ring(cx + 0.112, ey + 0.004, 0.076, 0.072, 22))
            H.line(W([[-hw * 0.96, hh * 0.42], [hw * 0.96, ey - 0.04]]), 0.020, INK, k=head)
            draw_out(H, ep, "#24191e", 0.012)


# ---------------------------------------------------------------------------
# EXTRA 26 BOLDCAST HAIRSTYLES & HEADGEAR (in d["hair"])
# ---------------------------------------------------------------------------
EXTRA_HAIRS = {
    "afro", "backcap", "beehive", "braid", "bubble", "buns", "crop", "dino",
    "dreads", "flattop", "flow", "helm", "horns", "jester", "mohawk", "nemes",
    "paper", "pigtails", "pomp", "pompom", "pony", "swimcap", "topbun", "veil",
    "widowpeak", "wig",
}


def draw_extra_hair_under(H, R, d):
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    hair = d.get("hair")
    if hair not in EXTRA_HAIRS:
        return False
    hc = d.get("hair_c", "#4a2c1d")
    W = lambda q: hwrap(q, deg, hw)

    if hair == "afro":
        draw_out(H, W(ring(0, hh * 0.36, hw * 1.42, hh * 1.24, 34)), shade(hc, 0.90), OUT * 0.96)
    elif hair == "beehive":
        draw_out(H, W(ring(0, hh * 1.24, hw * 0.88, hh * 0.68, 28)), hc, OUT * 0.94)
    elif hair == "buns":
        for sd in (-1, 1):
            draw_out(H, W(ring(sd * hw * 0.96, hh * 0.98, 0.145, 0.135, 20)), hc, OUT * 0.90)
    elif hair == "topbun":
        draw_out(H, W(ring(0, hh * 1.28, 0.155, 0.140, 20)), hc, OUT * 0.92)
    elif hair == "pigtails":
        for sd in (-1, 1):
            pt = W(spl([(sd * hw * 0.94, hh * 0.44), (sd * hw * 1.32, hh * 0.08), (sd * hw * 1.26, -hh * 0.72), (sd * hw * 0.96, -hh * 0.64), (sd * hw * 0.94, hh * 0.10)], 22))
            draw_out(H, pt, shade(hc, 0.88), OUT * 0.86)
    elif hair == "pony":
        pt = W(spl([(hw * 0.78, hh * 0.56), (hw * 1.34, hh * 0.34), (hw * 1.44, -hh * 0.54), (hw * 1.06, -hh * 0.42), (hw * 0.94, hh * 0.24)], 22))
        draw_out(H, pt, shade(hc, 0.88), OUT * 0.88)
    elif hair == "braid":
        for k, (bx, by) in enumerate([(hw * 1.06, hh * 0.18), (hw * 1.12, -hh * 0.20), (hw * 1.06, -hh * 0.56), (hw * 0.96, -hh * 0.90)]):
            draw_out(H, W(ring(bx, by, 0.082, 0.072, 14)), shade(hc, 0.92 if k % 2 == 0 else 0.80), OUT * 0.78)
    elif hair in ("flow", "dreads"):
        back = W(spl([(-hw * 1.20, hh * 0.44), (-hw * 1.28, -hh * 0.55), (-hw * 0.96, -hh * 1.14), (0, -hh * 1.06), (hw * 0.96, -hh * 1.14), (hw * 1.28, -hh * 0.55), (hw * 1.20, hh * 0.44)], 34))
        draw_out(H, back, shade(hc, 0.86), OUT * 0.92)
    elif hair == "nemes":
        for sd in (-1, 1):
            flap = W(np.array([[sd * hw * 0.88, hh * 0.62], [sd * hw * 1.38, hh * 0.12], [sd * hw * 1.22, -hh * 1.10], [sd * hw * 0.84, -hh * 1.02], [sd * hw * 0.80, hh * 0.12]]))
            draw_out(H, flap, "#f2c144", OUT * 0.90)
            for sy in (-0.75, -0.45, -0.15, 0.15):
                H.line(W([[sd * hw * 0.84, hh * sy], [sd * hw * 1.28, hh * sy]]), 0.026, "#244e8a", k=flap)
    elif hair == "wig":
        for sd in (-1, 1):
            for wy in (hh * 0.34, -hh * 0.04, -hh * 0.42):
                draw_out(H, W(ring(sd * hw * 1.04, wy, 0.125, 0.112, 18)), "#f5f0e4", OUT * 0.82)
    return True


def draw_extra_hair_over(H, R, d, head):
    hw, hh, deg = R["hw"], R["hh"], R["deg"]
    hair = d.get("hair")
    if hair not in EXTRA_HAIRS:
        return False
    hc = d.get("hair_c", "#4a2c1d")
    hi = mixc(hc, "#ffffff", 0.28)
    front = R["view"] == "front"
    W = lambda q: hwrap(q, deg, hw)

    def _top_cap(col, y_low=0.34, top=1.14):
        t = np.linspace(math.pi, 0, 24)
        dome = np.stack([np.cos(t) * hw * 1.06, hh * y_low + np.sin(t) * hh * (top - y_low)], 1)
        bot = spl([(hw * 1.06, hh * y_low), (hw * 0.45, hh * (y_low + 0.18)), (0, hh * (y_low + 0.14)), (-hw * 0.45, hh * (y_low + 0.18)), (-hw * 1.06, hh * y_low)], 16)
        return W(np.vstack([dome, bot[1:-1]]))

    if hair == "bubble":
        # Astronaut transparent glass helmet dome + metallic neck collar + cyan sheen
        dome = ring(0, hh * 0.04, hw * 1.28, hh * 1.26, 48, sq=2.04)
        H.fill(dome, "#a8e6ff", a=0.22)
        H.line(np.vstack([dome, dome[0]]), 0.026, INK)
        H.line(np.vstack([dome, dome[0]]), 0.012, "#eef8ff")
        H.fill(ring(-hw * 0.44, hh * 0.56, hw * 0.28, hh * 0.14, 18), "#ffffff", a=0.62, k=dome)
        draw_out(H, ring(0, -hh * 0.96, hw * 0.88, 0.072, 24, sq=3.0), "#c8d0dc", 0.012)
    elif hair == "horns":
        # Viking iron dome + curved ivory horns!
        for sd in (-1, 1):
            horn = W(spl([(sd * hw * 0.84, hh * 0.72), (sd * hw * 1.38, hh * 0.96), (sd * hw * 1.52, hh * 1.54), (sd * hw * 1.20, hh * 1.22), (sd * hw * 0.78, hh * 0.96)], 24))
            draw_out(H, horn, "#f7edd7", OUT * 0.88)
        dome = W(_top_cap("#788090", 0.42, 1.22))
        draw_out(H, dome, "#788090", OUT * 0.96)
        H.fill(W(np.array([[-hw * 1.08, hh * 0.56], [hw * 1.08, hh * 0.56], [hw * 1.08, hh * 0.40], [-hw * 1.08, hh * 0.40]])), "#c9963e", k=dome)
        H.fill(W(ring(-hw * 0.34, hh * 0.92, 0.10, 0.048, 16)), "#ffffff", a=0.45, k=dome)
    elif hair == "nemes":
        top = W(spl([(-hw * 1.12, hh * 0.46), (-hw * 1.04, hh * 1.10), (0, hh * 1.24), (hw * 1.04, hh * 1.10), (hw * 1.12, hh * 0.46), (0, hh * 0.52)], 32))
        draw_out(H, top, "#f2c144", OUT * 0.94)
        for sy in (0.64, 0.84, 1.04):
            H.line(W([[-hw * 1.08, hh * sy], [hw * 1.08, hh * sy]]), 0.028, "#244e8a", k=top)
        if front:
            draw_out(H, W(ring(0, hh * 0.62, 0.048, 0.072, 14)), "#eba934", 0.010)
            H.fill(W(ring(0, hh * 0.62, 0.022, 0.028, 10)), "#d9363e")
    elif hair == "jester":
        c1, c2 = d.get("body_c", "#7c2e78"), d.get("body_c2", "#f2c144")
        for sd, col_ in ((-1, c1), (1, c2)):
            prong = W(spl([(0, hh * 0.86), (sd * hw * 0.72, hh * 1.46), (sd * hw * 1.42, hh * 1.08), (sd * hw * 1.02, hh * 0.92), (sd * hw * 0.78, hh * 0.52), (0, hh * 0.50)], 26))
            draw_out(H, prong, col_, OUT * 0.92)
            draw_out(H, W(ring(sd * hw * 1.44, hh * 1.04, 0.078, 0.078, 14)), "#f2c144", OUT * 0.78)
    elif hair == "wig":
        top = W(spl([(-hw * 1.10, hh * 0.46), (-hw * 0.98, hh * 1.12), (-hw * 0.22, hh * 1.24), (0, hh * 1.06), (hw * 0.22, hh * 1.24), (hw * 0.98, hh * 1.12), (hw * 1.10, hh * 0.46), (0, hh * 0.56)], 36))
        draw_out(H, top, "#f5f0e4", OUT * 0.94)
        for ry in (0.72, 0.92):
            H.line(W([[-hw * 0.86, hh * ry], [hw * 0.86, hh * ry]]), 0.012, "#ccc4b4", k=top)
    elif hair == "widowpeak":
        wp = W(spl([(-hw * 1.04, hh * 0.16), (-hw * 0.96, hh * 0.94), (0, hh * 1.16), (hw * 0.96, hh * 0.94), (hw * 1.04, hh * 0.16), (hw * 0.62, hh * 0.66), (0, hh * 0.34), (-hw * 0.62, hh * 0.66)], 34))
        draw_out(H, wp, hc, OUT * 0.90)
        H.line(W(curve((-hw * 0.46, hh * 0.86), (0, hh * 0.98), (hw * 0.46, hh * 0.86), 12)), 0.020, hi, a=0.58, k=wp)
    elif hair == "pomp":
        pm = W(spl([(-hw * 1.04, hh * 0.24), (-hw * 0.96, hh * 0.92), (-hw * 0.40, hh * 1.44), (hw * 0.68, hh * 1.38), (hw * 1.18, hh * 0.88), (hw * 1.02, hh * 0.24), (hw * 0.60, hh * 0.54), (-hw * 0.54, hh * 0.48)], 38))
        draw_out(H, pm, hc, OUT * 0.92)
        H.line(W(curve((-hw * 0.44, hh * 1.08), (hw * 0.18, hh * 1.24), (hw * 0.78, hh * 1.00), 14)), 0.024, hi, a=0.62, k=pm)
    elif hair == "beehive":
        cap = _top_cap(hc, 0.32, 1.16)
        draw_out(H, cap, hc, OUT * 0.90)
        H.line(W([[-hw * 0.96, hh * 0.62], [hw * 0.96, hh * 0.62]]), 0.036, "#eba934", k=cap)
        H.line(W(curve((-hw * 0.48, hh * 0.96), (0, hh * 1.10), (hw * 0.48, hh * 0.96), 14)), 0.022, hi, a=0.55, k=cap)
    elif hair == "dino":
        # Cute green dinosaur hood with dorsal spikes
        if not front:
            draw_out(H, ring(0, 0, hw * 1.14, hh * 1.16, 36), hc, OUT * 0.96)
        else:
            t_out = np.linspace(math.pi * 1.24, -math.pi * 0.24, 34)
            t_in = np.linspace(-math.pi * 0.16, math.pi * 1.16, 26)
            frame = W(np.vstack([np.stack([np.cos(t_out) * hw * 1.16, np.sin(t_out) * hh * 1.16], 1), np.stack([np.cos(t_in) * hw * 0.88, np.sin(t_in) * hh * 0.82], 1)]))
            draw_out(H, frame, hc, OUT * 0.92)
        for a_ in (math.pi * 0.68, math.pi * 0.50, math.pi * 0.32):
            bx, by = math.cos(a_) * hw * 1.12, math.sin(a_) * hh * 1.12
            tx, ty = math.cos(a_) * hw * 1.46, math.sin(a_) * hh * 1.46
            px, py = -math.sin(a_) * 0.065, math.cos(a_) * 0.065
            draw_out(H, W(np.array([[bx - px, by - py], [tx, ty], [bx + px, by + py]])), "#eba934", 0.011)
    elif hair == "veil":
        # Beekeeper wide hat + translucent mesh veil over face
        draw_out(H, W(ring(0, hh * 0.58, hw * 1.46, 0.088, 30, sq=2.2)), "#dfd2b4", OUT * 0.94)
        draw_out(H, _top_cap("#ebe0c6", 0.56, 1.24), "#ebe0c6", OUT * 0.94)
        veil = W(np.array([[-hw * 1.04, hh * 0.54], [hw * 1.04, hh * 0.54], [hw * 0.98, -hh * 1.02], [-hw * 0.98, -hh * 1.02]]))
        H.fill(veil, "#242228", a=0.22)
        H.line(np.vstack([veil, veil[0]]), 0.014, INK)
    elif hair == "mohawk":
        mk = W(np.array([[-hw * 0.24, hh * 0.58], [-hw * 0.28, hh * 1.46], [0, hh * 1.56], [hw * 0.28, hh * 1.46], [hw * 0.24, hh * 0.58]]))
        draw_out(H, mk, hc, OUT * 0.90)
    elif hair == "flattop":
        ft = W(np.array([[-hw * 1.00, hh * 0.36], [-hw * 0.98, hh * 1.20], [hw * 0.98, hh * 1.20], [hw * 1.00, hh * 0.36], [0, hh * 0.52]]))
        draw_out(H, ft, hc, OUT * 0.90)
    elif hair == "backcap":
        draw_out(H, _top_cap(hc, 0.44, 1.18), hc, OUT * 0.94)
        if not front:
            bill = spl([(-hw * 0.90, hh * 0.48), (0, hh * 0.26), (hw * 0.90, hh * 0.48), (0, hh * 0.52)], 20)
            draw_out(H, bill, shade(hc, 0.78), OUT * 0.86)
        else:
            draw_out(H, W(ring(0, hh * 0.56, 0.14, 0.064, 16)), shade(hc, 0.78), 0.010)
    elif hair == "paper":
        # Soda-jerk / ice cream folded paper cap
        cap = W(np.array([[-hw * 0.94, hh * 0.56], [-hw * 1.04, hh * 1.18], [0, hh * 1.04], [hw * 1.04, hh * 1.18], [hw * 0.94, hh * 0.56]]))
        draw_out(H, cap, "#fffaf0", OUT * 0.94)
        H.line(W([[-hw * 0.94, hh * 0.64], [hw * 0.94, hh * 0.64]]), 0.024, "#d9363e", k=cap)
    elif hair == "pompom":
        draw_out(H, W(ring(0, hh * 1.32, 0.115, 0.110, 16)), "#fffaf0", OUT * 0.84)
        draw_out(H, _top_cap(hc, 0.46, 1.24), hc, OUT * 0.94)
        draw_out(H, W(ring(0, hh * 0.48, hw * 1.08, 0.095, 26, sq=3.0)), shade(hc, 0.84), OUT * 0.88)
    elif hair in ("helm", "swimcap"):
        draw_out(H, _top_cap(hc, 0.34 if hair == "swimcap" else 0.44, 1.22 if hair == "helm" else 1.14), hc, OUT * 0.94)
        H.fill(W(ring(-hw * 0.36, hh * 0.90, 0.11, 0.052, 16)), "#ffffff", a=0.45)
    elif hair == "afro":
        cap = _top_cap(hc, 0.44, 1.28)
        draw_out(H, cap, hc, OUT * 0.92)
    else:
        # braid, buns, crop, dreads, flow, pigtails, pony, topbun
        cap = _top_cap(hc, 0.32 if hair != "crop" else 0.44, 1.16)
        draw_out(H, cap, hc, OUT * 0.90)
        H.line(W(curve((-hw * 0.48, hh * 0.82), (0, hh * 0.96), (hw * 0.48, hh * 0.82), 12)), 0.018, hi, a=0.52, k=cap)
    return True
