"""Golden Adventurer Cinema Architecture — Mixed Movie-Director 3D World Engine.

Combines the signature craft of all 4 movie-director architectural styles into ONE
cohesive, sunlit animated-feature world (100% pure Python code — ZERO AI images,
ZERO cross-shaped (+) window muntins):
  - M01 Sunlit Rivieraville   (Ghibli / Luca): terracotta barrel roofs, timber rafter
    tails, stone arches, angled open louvered shutters, bougainvillea & café canopies.
  - M02 Parisian Belle Epoque (Ratatouille): carved limestone ashlar, slate & copper
    Mansard roofs with brass-ringed clean-glass bullseye dormers, gilded shopfronts,
    carved-pediment French windows & scrolled iron balconies.
  - M03 Enchanted Storybook   (Tangled): jettied half-timber upper stories on carved
    walnut corbels, projecting 3D oriel bays, swooping bell-cast scalloped roofs &
    cylindrical stone corner turrets with pointed teal-copper spires.
  - M04 Pixar Coastal         (Up / Modern Feature): bold pastel clapboard with crisp
    beveled cream trim, projecting 3D bay windows with soft Roman shades, wide timber
    front porches & pitched V-gables with clean crescent-gleam attic oculus windows.

Toggle off anytime with environment variable: SHORT_WORLD_STYLE=classic
Preserves all animation hooks (<name>_door, <name>_step, <name>_porch, <name>_garden,
<name>_rocker, <name>_swing, and exact HO.STYLES return tuples).
"""
import math
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import kit as K
import tex as T
import houses as HO
import land as L
from kit import box, cyl, extrude, lathe, sphere, sheet, Mesh, trs

ENABLED = os.environ.get("SHORT_WORLD_STYLE", "golden").lower() != "classic"
FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "caption.ttf")

# Save original builders so SHORT_WORLD_STYLE=classic or Before/After renders work cleanly!
_ORIG_HO = {
    "house_yellow": HO.house_yellow,
    "house_cape": HO.house_cape,
    "house_white": HO.house_white,
    "house_blue": HO.house_blue,
    "house_old": HO.house_old,
}
_ORIG_LAND = {
    "shop": L.shop,
    "cottage": L.cottage,
    "tower": L.tower,
    "road_mat": L.road_mat,
}


# ===========================================================================
# 1. PAINTERLY PURE-PYTHON PROCEDURAL TEXTURES (ALL RETURN RGB uint8 FOR T.get)
# ===========================================================================
def _rgb(h):
    h = (h or "#ffffff").lstrip("#")
    if len(h) != 6:
        return np.array([235.0, 220.0, 195.0], np.float32)
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def _fbm(h, w, seed, octaves=(4, 9, 20, 44)):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for f in octaves:
        n = rng.uniform(0.0, 1.0, (f, f)).astype(np.float32)
        acc += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        tot += amp
        amp *= 0.52
    return acc / tot


def _t_stucco(base_hex, ao_hex="#885848", seed=1, courses=False, clapboard=False):
    """Hand-painted film stucco, Parisian carved limestone ashlar, or Pixar clapboard."""
    H, W = 512, 512
    c, ao = _rgb(base_hex), _rgb(ao_hex)
    n = _fbm(H, W, seed)
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    eave_ao = np.exp(-y * 12.0) * 0.24
    base_ao = np.exp(-(1.0 - y) * 10.0) * 0.18
    sun_wash = np.clip(1.0 - y * 0.24, 0.78, 1.05)

    img = np.zeros((H, W, 3), np.float32)
    for ch in range(3):
        img[..., ch] = c[ch] * (0.91 + 0.17 * n) * sun_wash

    rng = np.random.default_rng(seed + 99)
    for _ in range(85):
        px = int(rng.integers(0, W))
        py = int(rng.integers(0, H))
        rx = int(rng.integers(18, 64))
        ry = int(rng.integers(6, 20))
        val = float(rng.uniform(-9.5, 10.5))
        mask = np.zeros((H, W), np.float32)
        cv2.ellipse(mask, (px, py), (rx, ry), float(rng.uniform(-12, 12)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 7.0)
        img += mask[..., None] * val

    if courses:
        step = 64
        for row, ry in enumerate(range(0, H, step)):
            img[max(0, ry - 1):min(H, ry + 2), :] *= 0.87
            img[min(H - 1, ry + 2):min(H, ry + 4), :] *= 1.05
            off = (row % 2) * 85
            for rx in range(off, W, 170):
                img[ry:min(H, ry + step), max(0, rx - 1):min(W, rx + 1)] *= 0.91
    if clapboard:
        step = 32
        for ry in range(0, H, step):
            for dy in range(step):
                if ry + dy >= H:
                    break
                t = dy / float(step)
                shade = 1.04 - 0.12 * t
                if dy < 3:
                    shade = 0.80 + 0.06 * dy
                img[ry + dy, :] *= shade

    occ = np.clip(eave_ao + base_ao, 0.0, 0.38)[..., None]
    img = img * (1.0 - occ) + ao * occ
    return np.clip(img, 0, 255).astype(np.uint8)


def _t_roof_tiles(c1_hex, c2_hex, style="barrel", seed=1):
    """Painterly terracotta barrel S-tiles, Parisian slate, or storybook scalloped shingles."""
    H, W = 512, 512
    c1, c2 = _rgb(c1_hex), _rgb(c2_hex)
    rng = np.random.default_rng(seed)
    n = _fbm(H, W, seed + 5)
    img = np.zeros((H, W, 3), np.float32)
    for ch in range(3):
        img[..., ch] = c1[ch] * (0.90 + 0.18 * n)

    if style == "barrel":
        cols, rows = 14, 10
        cw, rh = W / cols, H / rows
        xs = np.arange(W, dtype=np.float32)
        wave = np.sin((xs / cw) * math.pi * 2.0)
        for ch in range(3):
            img[..., ch] = np.clip(img[..., ch] * (0.95 + 0.16 * wave[None, :]), 0, 255)
        for r in range(rows):
            y0, y1 = int(r * rh), int((r + 1) * rh)
            for col in range(cols):
                x0, x1 = int(col * cw), int((col + 1) * cw)
                tint = rng.uniform(0.88, 1.12)
                mix = rng.uniform(0.0, 0.45)
                tile_c = (c1 * (1.0 - mix) + c2 * mix) * tint
                wsub = (0.93 + 0.17 * wave[x0:x1])[None, :, None]
                img[y0:y1, x0:x1] = np.clip(img[y0:y1, x0:x1] * 0.35 + tile_c[None, None, :] * wsub * 0.65, 0, 255)
            img[max(0, y1 - 5):y1, :] *= 0.72
            img[y0:min(H, y0 + 3), :] *= 1.08
    elif style == "slate":
        rows, cols = 12, 10
        rh, cw = H // rows, W // cols
        for r in range(rows):
            y0, y1 = r * rh, min(H, (r + 1) * rh)
            off = (r % 2) * (cw // 2)
            for k in range(-1, cols + 1):
                x0, x1 = max(0, k * cw + off), min(W, (k + 1) * cw + off)
                if x1 <= x0:
                    continue
                mix = rng.uniform(0.0, 0.55)
                tc = (c1 * (1.0 - mix) + c2 * mix) * rng.uniform(0.92, 1.08)
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * 0.30 + tc * 0.70
                img[y0:y1, x0:min(W, x0 + 2)] *= 0.78
            img[max(0, y1 - 4):y1, :] *= 0.74
            img[y0:min(H, y0 + 2), :] *= 1.08
    elif style == "scallop":
        rows, cols = 11, 10
        rh, cw = H // rows, W // cols
        img[:] = c1 * 0.75
        for r in range(rows):
            yc = int((r + 0.55) * rh)
            off = (r % 2) * (cw // 2)
            for k in range(-1, cols + 2):
                xc = int((k + 0.5) * cw + off)
                mix = rng.uniform(0.0, 0.65)
                tc = (c1 * (1.0 - mix) + c2 * mix) * rng.uniform(0.90, 1.12)
                if rng.random() < 0.09:
                    tc = tc * 0.65 + _rgb("#688a52") * 0.35
                rad = int(cw * 0.56)
                cv2.circle(img, (xc, yc + 3), rad, tuple(float(v * 0.62) for v in tc), -1, cv2.LINE_AA)
                cv2.circle(img, (xc, yc), rad - 1, tuple(float(v) for v in tc), -1, cv2.LINE_AA)
                cv2.ellipse(img, (xc, yc - 4), (int(rad * 0.72), int(rad * 0.42)), 0, 190, 350,
                            tuple(float(min(255, v * 1.12)) for v in tc), 2, cv2.LINE_AA)

    return np.clip(img, 0, 255).astype(np.uint8)


def _t_cinema_window(style="warm_drape", curtain_hex="#cf6448", glow_hex="#ffdc94"):
    """Movie-director recessed window: UNLIT cool reflective glass by DAY, warm glowing interior by NIGHT (_g.png). ZERO CROSS (+)!!"""
    H, W = 384, 256
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

    g_col, c_col = _rgb(glow_hex), _rgb(curtain_hex)

    # --- 1. DAYTIME IMAGE (LIGHTS OFF!): deep cool shaded room + crisp sunlit sky glass reflection ---
    day_top = np.array([34.0, 50.0, 72.0], np.float32)     # cool deep interior slate-indigo
    day_bot = np.array([62.0, 88.0, 114.0], np.float32)    # soft sky-tinted glass lower reflection
    day_sky = np.array([150.0, 198.0, 232.0], np.float32)  # crisp sky blue reflection band
    t_v = np.clip(y * 1.05, 0.0, 1.0)[..., None]
    day = day_top * (1.0 - t_v) + day_bot * t_v

    # Soft sky-horizon reflection across upper glass
    sky_refl = np.exp(-(((y - 0.28) * 2.6) ** 2)) * 0.34
    day = day * (1.0 - sky_refl[..., None]) + day_sky * sky_refl[..., None]

    # --- 2. NIGHT GLOW MAP (_g.png — ONLY lit when look has lamps: sunset, evening, dusk, night!) ---
    lamp_d = ((x - 0.50) ** 2) * 2.2 + ((y - 0.56) ** 2) * 1.8
    lamp = np.exp(-lamp_d * 4.0)
    night_v = np.clip(0.24 + 0.56 * y + 0.60 * lamp, 0.0, 1.15)[..., None]
    night = np.array([44.0, 24.0, 20.0], np.float32) * (1.0 - np.clip(night_v, 0, 1)) + g_col * np.clip(night_v, 0, 1)
    bulb = np.exp(-(((x - 0.50) ** 2) * 22.0 + ((y - 0.44) ** 2) * 18.0))[..., None]
    night = np.clip(night + bulb * np.array([95.0, 75.0, 38.0], np.float32), 0, 255)

    # Curtains / Roman shade (cool shadowed behind glass by DAY; warmly backlit by NIGHT!)
    if style in ("warm_drape", "paris", "storybook"):
        pinch = 0.62
        curve = 0.29 - 0.14 * np.sin(np.clip(y / pinch, 0, 1) * math.pi * 0.88) + 0.06 * np.clip((y - pinch) / (1.0 - pinch), 0, 1)
        m_left = np.clip((curve - x) * 32.0, 0.0, 1.0)
        m_right = np.clip((curve - (1.0 - x)) * 32.0, 0.0, 1.0)
        folds_l = 0.86 + 0.16 * np.sin(x * 46.0 + y * 3.0)
        folds_r = 0.86 + 0.16 * np.sin((1.0 - x) * 46.0 + y * 3.0)
        cm = np.clip(m_left + m_right, 0.0, 1.0)[..., None]
        f_eff = np.where(x < 0.5, folds_l, folds_r)[..., None]

        # Day curtains: softly visible behind reflective glass in cool interior shadow (zero warm lamp glow!)
        day_curt_c = c_col * np.array([0.48, 0.52, 0.60], np.float32) + np.array([26.0, 36.0, 50.0], np.float32)
        day = day * (1.0 - cm * 0.62) + (day_curt_c[None, None, :] * f_eff) * (cm * 0.62)

        # Night curtains: warm translucent amber rim where interior lamp grazes curtain edge
        rim = (np.exp(-((x - curve) ** 2) * 520.0) + np.exp(-(((1.0 - x) - curve) ** 2) * 520.0)) * 0.45
        night_curt = c_col[None, None, :] * f_eff * 0.42 + g_col * rim[..., None]
        night = night * (1.0 - cm * 0.86) + night_curt * (cm * 0.86)
        if style == "paris":
            tie = np.exp(-((y - pinch) ** 2) * 1400.0) * (m_left + m_right)
            night = night * (1.0 - tie[..., None]) + np.array([220.0, 178.0, 86.0], np.float32) * tie[..., None]
    elif style == "pixar_shade":
        shade_y = 0.34 + 0.014 * np.sin(x * math.pi * 6.0)
        m_sh = np.clip((shade_y - y) * 50.0, 0.0, 1.0)
        pleats = 0.92 + 0.09 * np.sin(y * 55.0)
        # Day: clean cool-tinted sunlit linen shade behind glass
        day_sh_c = c_col * np.array([0.66, 0.72, 0.80], np.float32)
        day = day * (1.0 - m_sh[..., None] * 0.78) + (day_sh_c[None, None, :] * pleats[..., None]) * (m_sh[..., None] * 0.78)
        # Night: warm glow shines cleanly below the Roman shade, softly diffused through the shade itself
        night_sh = (c_col * 0.36 + g_col * 0.24)[None, None, :] * pleats[..., None]
        night = night * (1.0 - m_sh[..., None] * 0.82) + night_sh * (m_sh[..., None] * 0.82)
        cord = (np.abs(x - 0.72) < 0.012) & (y > 0.33) & (y < 0.56)
        day[cord] = np.array([175.0, 188.0, 200.0], np.float32)

    # Crisp diagonal sunlit glass reflection ribbons on DAY glass (signature Pixar/Ghibli window polish!)
    diag = x * 0.85 + y * 0.58
    sheen1 = np.exp(-((diag - 0.40) ** 2) * 145.0) * 0.46
    sheen2 = np.exp(-((diag - 0.53) ** 2) * 380.0) * 0.30
    sheen3 = np.exp(-((diag - 0.86) ** 2) * 240.0) * 0.16
    sh = np.clip(sheen1 + sheen2 + sheen3, 0.0, 0.58)[..., None]
    day = day * (1.0 - sh) + np.array([232.0, 245.0, 255.0], np.float32) * sh

    # Soft recessed inner-frame AO vignette around perimeter (NO cross inside!)
    edge_d = np.minimum(np.minimum(x, 1.0 - x) * 1.4, np.minimum(y, 1.0 - y))
    vig = np.clip(edge_d * 9.5, 0.46, 1.0)[..., None]
    day = np.clip(day * vig, 0, 255).astype(np.uint8)
    night = np.clip(night * np.clip(edge_d * 10.5, 0.0, 1.0)[..., None], 0, 255).astype(np.uint8)

    # Register night-only glow map so T.get() writes <name>_g.png automatically!
    T._lit["last"] = night
    return day


def _t_oculus_glass(sky_hex="#7ebae4", deep_hex="#2f4966", warm_hex="#ffd682"):
    """Clean gleaming circular oculus glass: cool sky reflection by DAY, soft amber glow at NIGHT (_g.png). ZERO CROSS!"""
    N = 256
    y = np.linspace(-1.0, 1.0, N, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, N, dtype=np.float32)[None, :]
    r = np.hypot(x, y)

    cs, cd, cw = _rgb(sky_hex), _rgb(deep_hex), _rgb(warm_hex)
    t = np.clip((y + 1.0) * 0.52, 0.0, 1.0)[..., None]
    day = cs * (1.0 - t) + cd * t
    rim = np.clip((r - 0.72) / 0.28, 0.0, 1.0)[..., None]
    day = day * (1.0 - rim * 0.52) + np.array([26.0, 34.0, 46.0], np.float32) * rim * 0.52
    cr = np.exp(-(((x + 0.26) ** 2) * 9.0 + ((y + 0.28) ** 2) * 11.0)) * 0.62
    cr2 = np.exp(-(((x - 0.28) ** 2) * 26.0 + ((y - 0.30) ** 2) * 26.0)) * 0.28
    day = np.clip(day + (cr + cr2)[..., None] * np.array([242.0, 250.0, 255.0], np.float32), 0, 255).astype(np.uint8)

    # Night glow map for oculus
    n_rad = np.clip(1.0 - r * 0.92, 0.0, 1.0)[..., None]
    night = np.clip(cw * (0.35 + 0.85 * n_rad) * (r < 0.95)[..., None], 0, 255).astype(np.uint8)
    T._lit["last"] = night
    return day


def _t_lamp_glass():
    """Lantern glass: crisp unlit frosted glass by DAY, warm glowing lantern bulb by NIGHT (_g.png)."""
    N = 128
    y = np.linspace(0.0, 1.0, N, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, N, dtype=np.float32)[None, :]
    day = np.zeros((N, N, 3), np.float32)
    day[..., 0] = 198.0 - 24.0 * y
    day[..., 1] = 210.0 - 20.0 * y
    day[..., 2] = 222.0 - 14.0 * y
    sheen = np.exp(-(((x - 0.32) ** 2) * 24.0)) * 32.0
    day = np.clip(day + sheen[..., None], 0, 255).astype(np.uint8)

    # Night glow map: bright warm amber lantern core
    d2 = ((x - 0.5) ** 2) * 2.0 + ((y - 0.5) ** 2) * 2.5
    core = np.clip(1.0 - d2 * 0.55, 0.45, 1.0)[..., None]
    night = np.clip(np.array([255.0, 214.0, 128.0], np.float32) * core, 0, 255).astype(np.uint8)
    T._lit["last"] = night
    return day


def _t_awning_stripes(c1_hex, c2_hex, stripes=8):
    H, W = 256, 512
    c1, c2 = _rgb(c1_hex), _rgb(c2_hex)
    n = _fbm(H, W, len(c1_hex) * 17 + stripes * 7, (8, 20, 48))
    xs = np.linspace(0, stripes, W, endpoint=False)
    is_c1 = (np.floor(xs).astype(int) % 2 == 0)[None, :, None]
    img = np.where(is_c1, c1, c2).astype(np.float32) * (0.93 + 0.12 * n[..., None])
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    return np.clip(img * (0.86 + 0.16 * (1.0 - y * 0.4)), 0, 255).astype(np.uint8)


def _t_cobble(c1_hex="#e2d2b8", c2_hex="#c2ab8c", grout_hex="#7b6856", style="europe", seed=11):
    H, W = 512, 512
    c1, c2, cg = _rgb(c1_hex), _rgb(c2_hex), _rgb(grout_hex)
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), cg, np.float32)
    rows = 12 if style == "europe" else (16 if style == "paris" else 8)
    cols = 10 if style == "europe" else (10 if style == "paris" else 7)
    rh, cw = H // rows, W // cols
    for r in range(rows):
        off = (r % 2) * (cw // 2)
        for k in range(-1, cols + 1):
            x0, y0 = k * cw + off + 3, r * rh + 3
            x1, y1 = (k + 1) * cw + off - 3, (r + 1) * rh - 3
            mix = rng.uniform(0.0, 1.0)
            sc = (c1 * (1.0 - mix) + c2 * mix) * rng.uniform(0.90, 1.10)
            cv2.rectangle(img, (max(0, x0), max(0, y0)), (min(W - 1, x1), min(H - 1, y1)), tuple(float(v) for v in sc), -1)
            cv2.line(img, (max(0, x0 + 2), max(0, y0 + 2)), (min(W - 1, x1 - 2), max(0, y0 + 2)),
                     tuple(float(min(255, v * 1.12)) for v in sc), 2)
    n = _fbm(H, W, seed + 33)
    return np.clip(img * (0.91 + 0.16 * n[..., None]), 0, 255).astype(np.uint8)


def _t_signboard(text, bg_hex="#183f37", gold_hex="#e8c068", txt_hex="#fff7e2"):
    """Crisp double-gold-filigree cinema boutique signboard (RGB uint8)."""
    W, H = 640, 160
    im = Image.new("RGB", (W, H), bg_hex)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, H // 3], fill=tuple(min(255, int(v * 1.10)) for v in _rgb(bg_hex)))
    d.rectangle([8, 8, W - 9, H - 9], outline=gold_hex, width=4)
    d.rectangle([18, 18, W - 19, H - 19], outline=gold_hex, width=2)
    for cx, cy in ((26, 26), (W - 26, 26), (26, H - 26), (W - 26, H - 26)):
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=gold_hex)
    size = 64
    f = ImageFont.load_default()
    while size > 22:
        f = ImageFont.truetype(FONT_PATH, size) if os.path.exists(FONT_PATH) else ImageFont.load_default()
        bb = d.textbbox((0, 0), text, font=f)
        if bb[2] - bb[0] <= W - 76:
            break
        size -= 4
    bb = d.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx, ty = (W - tw) // 2 - bb[0], (H - th) // 2 - bb[1]
    d.text((tx + 3, ty + 4), text, fill="#1a1110", font=f)
    d.text((tx, ty), text, fill=txt_hex, font=f)
    return np.array(im, dtype=np.uint8)


# ===========================================================================
# 2. MATERIAL REGISTRATION & CACHE HELPERS
# ===========================================================================
def _ensure_mats(S):
    if "gb_iron" in S.mats:
        return
    td = S.texdir
    # Core architectural solids
    S.mat("gb_iron", "#2a2328", rough=0.38, metal=0.45)
    S.mat("gb_brass", "#e0b458", rough=0.28, metal=0.65)
    S.mat("gb_walnut", "#5c3b28", rough=0.72)
    S.mat("gb_oak", "#8c5c3a", rough=0.70)
    S.mat("gb_cream", "#f7eedb", rough=0.65)
    S.mat("gb_stone", "#e8dcc4", rough=0.78)
    S.mat("gb_stone_cool", "#dfd8ce", rough=0.74)
    S.mat("gb_terra_pot", "#c96642", rough=0.75)
    S.mat("gb_foliage_hi", "#5fa04b", rough=0.78)
    S.mat("gb_foliage_lo", "#3c7238", rough=0.82)
    S.mat("gb_bloom_coral", "#ee645c", rough=0.62)
    S.mat("gb_bloom_gold", "#f5c24c", rough=0.60)
    S.mat("gb_bloom_rose", "#eb84a6", rough=0.62)
    S.mat("gb_bloom_blue", "#6ca4dc", rough=0.62)
    S.mat("gb_lamp_glow", "#ffffff", T.get(td, "gb3_lamp_glass", _t_lamp_glass), 1.0, 0.18, emit=0.0)
    S.mats["gb_lamp_glow"]["lit"] = "gb3_lamp_glass_g.png"
    S.mat("gb_ridge_terra", "#b84e32", rough=0.66)
    S.mat("gb_ridge_wood", "#5c3b28", rough=0.72)
    S.mat("gb_ridge_cream", "#f7eedb", rough=0.62)
    S.mat("gb_gable_warm", "#f4e4c8", rough=0.78)
    S.mat("gb_shut_teal", "#4b8c82", rough=0.68)
    S.mat("gb_shut_sea", "#5a96a6", rough=0.68)
    S.mat("gb_shut_sage", "#5c866c", rough=0.68)
    S.mat("gb_door_teal", "#3f8786", rough=0.62)
    S.mat("gb_shop_emerald", "#1d4a40", rough=0.42)
    S.mat("gb_shop_navy", "#223452", rough=0.42)
    S.mat("gb_shop_burgundy", "#692832", rough=0.42)
    S.mat("gb_shop_walnut", "#3e271e", rough=0.52)

    # Painterly roofs (M01 barrel, M02 slate & verdigris copper, M03 scalloped & moss, M04 coral & navy)
    S.mat("gb_roof_terra", "#ffffff", T.get(td, "gb2_roof_terra", _t_roof_tiles, "#cf5d3b", "#e3844f", "barrel", 21), 1.0, 0.65)
    S.mat("gb_roof_slate", "#ffffff", T.get(td, "gb2_roof_slate", _t_roof_tiles, "#48586e", "#60748e", "slate", 24), 1.0, 0.48)
    S.mat("gb_roof_copper", "#ffffff", T.get(td, "gb2_roof_copper", _t_roof_tiles, "#5b988b", "#77b4a4", "slate", 25), 1.0, 0.42)
    S.mat("gb_roof_scallop", "#ffffff", T.get(td, "gb2_roof_scallop", _t_roof_tiles, "#4d566c", "#6a647a", "scallop", 34), 1.0, 0.68)
    S.mat("gb_roof_moss", "#ffffff", T.get(td, "gb2_roof_moss", _t_roof_tiles, "#784c3e", "#986348", "scallop", 35), 1.0, 0.68)
    S.mat("gb_roof_spire", "#ffffff", T.get(td, "gb2_roof_spire", _t_roof_tiles, "#3c7c76", "#589c92", "scallop", 36), 1.0, 0.45)
    S.mat("gb_roof_coral", "#ffffff", T.get(td, "gb2_roof_coral", _t_roof_tiles, "#c44f42", "#dc6a54", "slate", 45), 1.0, 0.56)
    S.mat("gb_roof_navy", "#ffffff", T.get(td, "gb2_roof_navy", _t_roof_tiles, "#3d506e", "#526a8d", "slate", 44), 1.0, 0.56)

    # Cross-free windows & oculus: UNLIT reflective glass by DAY (emit=0), warm golden glow at NIGHT/DUSK/SUNSET (via ["lit"] = *_g.png!)
    S.mat("gb_win_med", "#ffffff", T.get(td, "gb3_win_med", _t_cinema_window, "warm_drape", "#cf6448", "#ffdc94"), 1.0, 0.16, emit=0.0)
    S.mats["gb_win_med"]["lit"] = "gb3_win_med_g.png"
    S.mat("gb_win_paris", "#ffffff", T.get(td, "gb3_win_paris", _t_cinema_window, "paris", "#d6c8b2", "#ffe3a2"), 1.0, 0.14, emit=0.0)
    S.mats["gb_win_paris"]["lit"] = "gb3_win_paris_g.png"
    S.mat("gb_win_story", "#ffffff", T.get(td, "gb3_win_story", _t_cinema_window, "storybook", "#b5483e", "#ffcf76"), 1.0, 0.16, emit=0.0)
    S.mats["gb_win_story"]["lit"] = "gb3_win_story_g.png"
    S.mat("gb_win_pixar", "#ffffff", T.get(td, "gb3_win_pixar", _t_cinema_window, "pixar_shade", "#f4e6cc", "#ffe29e"), 1.0, 0.14, emit=0.0)
    S.mats["gb_win_pixar"]["lit"] = "gb3_win_pixar_g.png"
    S.mat("gb_oculus", "#ffffff", T.get(td, "gb3_oculus", _t_oculus_glass, "#7ebae4", "#2f4966", "#ffd682"), 1.0, 0.12, emit=0.0)
    S.mats["gb_oculus"]["lit"] = "gb3_oculus_g.png"

    # Striped canopies
    S.mat("gb_awn_red", "#ffffff", T.get(td, "gb2_awn_red", _t_awning_stripes, "#d4553d", "#fbf2e2", 8), 1.0, 0.78)
    S.mat("gb_awn_sea", "#ffffff", T.get(td, "gb2_awn_sea", _t_awning_stripes, "#3a7d76", "#fbf2e2", 8), 1.0, 0.78)
    S.mat("gb_awn_navy", "#ffffff", T.get(td, "gb2_awn_navy", _t_awning_stripes, "#223452", "#f6ebd4", 9), 1.0, 0.76)
    S.mat("gb_awn_burg", "#ffffff", T.get(td, "gb2_awn_burg", _t_awning_stripes, "#782b36", "#f6ebd4", 8), 1.0, 0.76)
    S.mat("gb_awn_blue", "#ffffff", T.get(td, "gb2_awn_blue", _t_awning_stripes, "#3a78a8", "#fff7e8", 7), 1.0, 0.74)

    # Cobblestone & chunky storybook stone base
    S.mat("gb_cobble", "#ffffff", T.get(td, "gb2_cobble", _t_cobble, "#e2d2b8", "#c2ab8c", "#7c6856", "europe", 31), 5.2, 0.82)
    S.mat("gb_stone_base", "#ffffff", T.get(td, "gb2_stone_base", _t_cobble, "#cfc0a8", "#a89780", "#685a4c", "story", 33), 2.8, 0.86)


def _wall_mat(S, kind, col_hex, seed=1):
    col_clean = (col_hex or "#efe0c4").lstrip("#").lower()
    mname = f"gb2_w_{kind}_{col_clean}_{seed % 5}"
    if mname not in S.mats:
        courses = (kind == "limestone")
        clap = (kind == "clapboard")
        ao_hex = "#8e7b6e" if courses else ("#7c564a" if not clap else "#6e5a54")
        S.mat(mname, "#ffffff", T.get(S.texdir, mname, _t_stucco, "#" + col_clean, ao_hex, seed, courses, clap), 1.0, 0.78)
    return mname


def _sign_mat(S, text, bg_hex="#183f37"):
    safe = "".join(c.lower() for c in str(text) if c.isalnum())[:16] or "shop"
    mname = f"sign_gb2_{safe}_{bg_hex.lstrip('#')[:6]}"
    if mname not in S.mats:
        S.mat(mname, "#ffffff", T.get(S.texdir, mname, _t_signboard, str(text).upper(), bg_hex), 1.0, 0.38)
    return mname


def _solid_mat(S, col_hex, rough=0.68):
    col_clean = (col_hex or "#4b8c82").lstrip("#").lower()
    mname = f"gb2_s_{col_clean}"
    if mname not in S.mats:
        S.mat(mname, "#" + col_clean, rough=rough)
    return mname


# ===========================================================================
# 3. SCULPTED 3D ARCHITECTURAL COMPONENTS (ZERO CROSSES, SOLID AWNINGS!)
# ===========================================================================
def _frame(S, at, yaw):
    M = trs(at, (0, yaw, 0))
    def A(mesh, mat, loc=(0, 0, 0), rot=(0, 0, 0), sc=1.0, ink=0.024, node=None, shadow=True):
        m = mesh.move(loc, rot, sc)
        if node is None:
            S.add(m.move(at, (0, yaw, 0)), mat, ink=ink, shadow=shadow)
        else:
            S.add(m, mat, node=node, ink=ink, shadow=shadow)
    return A, M


def _arch_surround(w, h, depth=0.24, thick=0.16, seg=14):
    """True 3D sculpted stone/wood arch frame with open middle recess."""
    r_in = w * 0.5
    y_spring = max(0.25, h - r_in)
    meshes = [
        box(thick, y_spring, depth, 0.015).move((-r_in - thick * 0.5, 0.0, 0.0)),
        box(thick, y_spring, depth, 0.015).move((r_in + thick * 0.5, 0.0, 0.0)),
    ]
    for i in range(seg):
        a0 = math.pi - (math.pi * i / seg)
        a1 = math.pi - (math.pi * (i + 1) / seg)
        am = 0.5 * (a0 + a1)
        seg_len = (r_in + thick * 0.5) * (math.pi / seg) * 1.14
        cx = math.cos(am) * (r_in + thick * 0.5)
        cy = y_spring + math.sin(am) * (r_in + thick * 0.5)
        deg = math.degrees(am - math.pi * 0.5)
        meshes.append(box(seg_len, thick, depth, 0.012).move((0, -thick * 0.5, 0)).move((cx, cy, 0.0), (0, 0, deg)))
    vs, ns, uvs, idx, off = [], [], [], [], 0
    for m in meshes:
        vs.append(m.v); ns.append(m.n); uvs.append(m.uv); idx.append(m.i + off)
        off += len(m.v)
    return Mesh(np.vstack(vs), np.vstack(idx), np.vstack(ns), np.vstack(uvs))


def _arch_glass_mesh(w, h, seg=14):
    r = w * 0.5
    ys = max(0.2, h - r)
    pts = [(-r, 0.0), (r, 0.0)]
    for i in range(seg + 1):
        a = math.pi * i / seg
        pts.append((math.cos(a) * r, ys + math.sin(a) * r))
    v = np.array([[0.0, h * 0.45, 0.0]] + [[px, py, 0.0] for px, py in pts], np.float32)
    idx = [[0, i + 1, i + 2] for i in range(len(pts) - 1)] + [[0, len(pts), 1]]
    m = Mesh(v, idx)
    m.uv = np.stack([(v[:, 0] + r) / max(w, 1e-4), v[:, 1] / max(h, 1e-4)], 1)
    return m


def _recessed_window(A, x, y, z, w=1.18, h=1.68, arched=True, frame_mat="gb_stone", glass_mat="gb_win_med",
                     shut_mat=None, flowerbox=True, pediment=False, balcony_rail=False, bloom="gb_bloom_coral"):
    """Movie-director recessed 3D window with glowing curtained interior & ZERO CROSSES (+)!"""
    if arched:
        A(_arch_surround(w, h, depth=0.24, thick=0.14), frame_mat, (x, y, z + 0.06), ink=0.016)
        A(box(0.20, 0.24, 0.28, 0.015), frame_mat, (x, y + h - 0.02, z + 0.08), ink=0.014)
        A(_arch_glass_mesh(w + 0.02, h + 0.01), glass_mat, (x, y, z + 0.03), ink=0.0)
    else:
        A(box(0.14, h + 0.14, 0.22, 0.012), frame_mat, (x - w * 0.5 - 0.07, y, z + 0.06), ink=0.014)
        A(box(0.14, h + 0.14, 0.22, 0.012), frame_mat, (x + w * 0.5 + 0.07, y, z + 0.06), ink=0.014)
        A(box(w + 0.34, 0.16, 0.26, 0.015), frame_mat, (x, y + h, z + 0.08), ink=0.014)
        if pediment:
            A(box(w + 0.48, 0.14, 0.34, 0.018), frame_mat, (x, y + h + 0.15, z + 0.12), ink=0.014)
            for sx in (-w * 0.42, w * 0.42):
                A(box(0.12, 0.26, 0.24, 0.012), frame_mat, (x + sx, y + h - 0.14, z + 0.10), ink=0.012)
        gm = box(w, h, 0.04, 0.0)
        gm.uv = np.stack([(gm.v[:, 0] + w * 0.5) / w, gm.v[:, 1] / h], 1)
        A(gm, glass_mat, (x, y, z + 0.03), ink=0.0)

    # Projecting carved sill + corbels
    A(box(w + 0.36, 0.13, 0.30, 0.015), frame_mat, (x, y - 0.11, z + 0.10), ink=0.014)
    for sx in (-w * 0.34, w * 0.34):
        A(box(0.12, 0.16, 0.20, 0.012), frame_mat, (x + sx, y - 0.24, z + 0.07), ink=0.012)

    # Open 3D angled wooden louvered shutters
    if shut_mat:
        sw = w * 0.40
        sh = h * (0.78 if arched else 0.96)
        for side in (-1, 1):
            hx = x + side * (w * 0.5 + 0.12)
            sx_c = hx + side * sw * 0.48
            A(box(sw, sh, 0.06, 0.01), shut_mat, (sx_c, y + 0.02, z + 0.14), (0, -side * 18, 0), ink=0.014)
            for ly in np.linspace(y + 0.16, y + sh - 0.16, 4):
                A(box(sw * 0.78, 0.04, 0.08, 0.005), shut_mat, (sx_c, ly, z + 0.15), (0, -side * 18, 0), ink=0.0)

    if flowerbox:
        fw = w * 0.94
        A(box(fw, 0.24, 0.28, 0.02), "gb_terra_pot", (x, y - 0.08, z + 0.20), ink=0.012)
        A(box(fw + 0.06, 0.06, 0.32, 0.015), "gb_terra_pot", (x, y + 0.13, z + 0.20), ink=0.010)
        for i, fx in enumerate(np.linspace(-fw * 0.35, fw * 0.35, 5)):
            A(sphere(0.14 + (i % 2) * 0.025, 9, 7), "gb_foliage_hi" if i % 2 == 0 else "gb_foliage_lo",
              (x + fx, y + 0.21, z + 0.22), sc=(1.1, 0.85, 0.95), ink=0.0)
            if i in (0, 2, 4):
                A(sphere(0.08, 8, 6), bloom if i != 2 else "gb_bloom_gold",
                  (x + fx + 0.02, y + 0.30, z + 0.30), ink=0.0)

    if balcony_rail:
        rw = w + 0.34
        A(box(rw, 0.06, 0.06, 0.01), "gb_iron", (x, y + 0.54, z + 0.26), ink=0.010)
        A(box(rw, 0.05, 0.05, 0.01), "gb_iron", (x, y + 0.04, z + 0.26), ink=0.010)
        for rx in np.linspace(-rw * 0.45, rw * 0.45, 7):
            A(cyl(0.018, 0.52, seg=6), "gb_iron", (x + rx, y + 0.04, z + 0.26), ink=0.0)
        for sx in (-rw * 0.48, rw * 0.48):
            A(box(0.05, 0.05, 0.24, 0.008), "gb_iron", (x + sx, y + 0.54, z + 0.14), ink=0.0)


def _clean_oculus(A, x, y, z, r=0.52, ring_mat="gb_stone", glass_mat="gb_oculus"):
    """Sculpted circular oculus window with gleaming crescent glass — ZERO CROSS!"""
    seg = 16
    for i in range(seg):
        a = (2 * math.pi * i) / seg
        cx = x + math.cos(a) * (r + 0.07)
        cy = y + math.sin(a) * (r + 0.07)
        A(box(2 * math.pi * (r + 0.07) / seg * 1.18, 0.14, 0.22, 0.015), ring_mat,
          (cx, cy, z + 0.08), (0, 0, math.degrees(a) + 90), ink=0.010)
    pts = [[0.0, 0.0, 0.0]] + [[math.cos(2 * math.pi * i / seg) * r, math.sin(2 * math.pi * i / seg) * r, 0.0] for i in range(seg)]
    v = np.array(pts, np.float32)
    idx = [[0, i + 1, (i + 1) % seg + 1] for i in range(seg)]
    m = Mesh(v, idx)
    m.uv = np.stack([(v[:, 0] + r) / (2 * r), (v[:, 1] + r) / (2 * r)], 1)
    A(m, glass_mat, (x, y, z + 0.05), ink=0.0)


def _pixar_bay_window(A, x, y, z, w=2.3, h=1.80, depth=0.74, trim="gb_cream", roof_mat="gb_roof_navy",
                      glass_mat="gb_win_pixar", bloom="gb_bloom_blue"):
    """Bold tactile projecting 3D Pixar bay window with cozy shaded interior & flowerbox (ZERO CROSS!)."""
    A(box(w + 0.24, 0.20, depth + 0.24, 0.03), trim, (x, y - 0.15, z + depth * 0.48), ink=0.016)
    A(box(w, h, depth, 0.04), trim, (x, y, z + depth * 0.44), ink=0.018)
    gm = box(w - 0.34, h - 0.32, 0.06, 0.0)
    gm.uv = np.stack([(gm.v[:, 0] + (w - 0.34) * 0.5) / (w - 0.34), gm.v[:, 1] / (h - 0.32)], 1)
    A(gm, glass_mat, (x, y + 0.16, z + depth + 0.04), ink=0.0)
    A(box(w + 0.36, 0.24, depth + 0.40, 0.03), roof_mat, (x, y + h + 0.06, z + depth * 0.46), (14, 0, 0), ink=0.018)
    A(box(w * 0.86, 0.22, 0.28, 0.025), "gb_terra_pot", (x, y - 0.08, z + depth + 0.14), ink=0.012)
    for i, fx in enumerate(np.linspace(-w * 0.33, w * 0.33, 5)):
        A(sphere(0.15, 9, 7), "gb_foliage_hi" if i % 2 == 0 else "gb_foliage_lo", (x + fx, y + 0.16, z + depth + 0.18), ink=0.0)
        if i % 2 == 1:
            A(sphere(0.09, 8, 6), bloom if i == 1 else "gb_bloom_coral", (x + fx, y + 0.26, z + depth + 0.26), ink=0.0)


def _curved_awning(A, x, y, z, w, depth=1.35, drop=0.62, mat="gb_awn_red", fringe_mat="gb_cream"):
    """Solid double-sided curved striped café awning with scalloped front valance & iron arms."""
    steps = 7
    for i in range(steps):
        t0, t1 = i / steps, (i + 1) / steps
        z0, z1 = t0 * depth, t1 * depth
        y0, y1 = -drop * (t0 ** 1.42), -drop * (t1 ** 1.42)
        seg_l = math.hypot(z1 - z0, y1 - y0) + 0.03
        ang = math.degrees(math.atan2(y0 - y1, z1 - z0))
        zm, ym = 0.5 * (z0 + z1), 0.5 * (y0 + y1)
        m = box(w, 0.08, seg_l, 0.01)
        m.uv = np.stack([(m.v[:, 0] + w * 0.5) / w, np.clip((m.v[:, 2] + seg_l * 0.5) / max(seg_l, 0.01), 0, 1)], 1)
        A(m, mat, (x, y + ym, z + zm), (ang, 0, 0), ink=0.010)
    for sx in (-w * 0.495, w * 0.495):
        A(box(0.05, drop * 0.85, depth * 0.85, 0.01), mat, (x + sx, y - drop * 0.85, z + depth * 0.42), ink=0.010)
    n_sc = max(7, int(w * 2.2))
    sw = w / n_sc
    for i in range(n_sc):
        sx = x - w * 0.5 + (i + 0.5) * sw
        A(cyl(sw * 0.48, 0.06, seg=10).move((0, -0.03, 0)), mat if i % 2 == 0 else fringe_mat,
          (sx, y - drop - 0.03, z + depth), (90, 0, 0), ink=0.008)
    for sx in (-w * 0.45, w * 0.45):
        A(box(0.05, 0.05, depth * 0.92, 0.008), "gb_iron", (x + sx, y - drop * 0.88, z + depth * 0.48), (-16, 0, 0), ink=0.0)


def _rafter_eave_roof(A, w, d, y_base, rise=2.1, roof_mat="gb_roof_terra", over=0.58,
                      rafters=True, bell=False, ridge_mat="gb_ridge_terra", gable_mat="gb_gable_warm"):
    """Pitched or swooping bell-cast roof with rounded ridge beam & exposed timber rafter tails."""
    w2, d2 = w * 0.5 + over, d * 0.5 + over
    if bell:
        steps = 8
        for side in (-1, 1):
            rows = []
            for i in range(steps + 1):
                t = i / steps
                rows.append([[-w2, y_base + rise * ((1.0 - t) ** 1.48), side * d2 * t],
                             [w2, y_base + rise * ((1.0 - t) ** 1.48), side * d2 * t]])
            m = sheet(np.array(rows, np.float32), flip=(side < 0))
            m.uv = np.stack([(m.v[:, 0] + w2) / 3.2, np.abs(m.v[:, 2]) / 2.6], 1)
            A(m, roof_mat, ink=0.022)
        pts = [(-d * 0.5 * (1.0 - i / steps), rise * ((i / steps) ** 1.48)) for i in range(steps + 1)]
        pts += [(d * 0.5 * (i / steps), rise * ((1.0 - i / steps) ** 1.48)) for i in range(1, steps + 1)]
        g = extrude(pts, 0.24)
        for sx in (-w * 0.5, w * 0.5):
            A(g, gable_mat, (sx, y_base, 0), (0, 90, 0), ink=0.018)
    else:
        slope = math.hypot(d2, rise)
        ang = math.degrees(math.atan2(rise, d2))
        for side in (-1, 1):
            slab = box(w2 * 2, 0.20, slope + 0.14, 0.02)
            slab.uv = np.stack([(slab.v[:, 0] + w2) / 3.0, (slab.v[:, 2] + slope * 0.5) / 2.8], 1)
            A(slab, roof_mat, (0, y_base + rise * 0.5, side * d2 * 0.5), (side * ang, 0, 0), ink=0.022)
        g = extrude([(-d * 0.5, 0), (d * 0.5, 0), (0, rise)], 0.22)
        for sx in (-w * 0.5, w * 0.5):
            A(g, gable_mat, (sx, y_base, 0), (0, 90, 0), ink=0.018)

    r_len = w2 * 2 + 0.14
    A(cyl(0.15, r_len, seg=10).move((0, -r_len * 0.5, 0)), ridge_mat, (0, y_base + rise + 0.07, 0), (0, 0, 90), ink=0.014)
    if rafters:
        n_raf = max(6, int(w * 1.35))
        for rx in np.linspace(-w * 0.46, w * 0.46, n_raf):
            A(box(0.11, 0.14, 0.60, 0.012), "gb_walnut", (rx, y_base - 0.13, d * 0.5 + over * 0.44), (14, 0, 0), ink=0.010)


def _paris_mansard(A, W, D, y_top, h_m=2.3, roof_mat="gb_roof_slate", bullseye=True, chimney=True):
    """Parisian Haussmann sloped Mansard roof with brass cresting & clean-glass dormers (ZERO CROSS!)."""
    inset = min(0.85, D * 0.16)
    d2, w2 = D * 0.5 + 0.18, W * 0.5 + 0.18
    tilt = math.degrees(math.atan2(inset, h_m))  # inward tilt angle from vertical (~18-22 deg)
    slp = math.hypot(h_m, inset)
    for side in (-1, 1):
        m = box(w2 * 2, slp, 0.18, 0.015).move((0, -slp * 0.5, 0))
        m.uv = np.stack([(m.v[:, 0] + w2) / 3.0, (m.v[:, 1] + slp * 0.5) / 2.2], 1)
        A(m, roof_mat, (0, y_top + h_m * 0.5, side * (d2 - inset * 0.5)), (-side * tilt, 0, 0), ink=0.020)
    for sx in (-1, 1):
        m = box(0.18, slp, d2 * 2, 0.015).move((0, -slp * 0.5, 0))
        m.uv = np.stack([(m.v[:, 2] + d2) / 3.0, (m.v[:, 1] + slp * 0.5) / 2.2], 1)
        A(m, roof_mat, (sx * (w2 - inset * 0.5), y_top + h_m * 0.5, 0), (0, 0, sx * tilt), ink=0.020)
    A(box((w2 - inset) * 2 + 0.2, 0.16, (d2 - inset) * 2 + 0.2, 0.02), roof_mat, (0, y_top + h_m, 0), ink=0.016)
    A(box((w2 - inset) * 2, 0.06, 0.06, 0.01), "gb_brass", (0, y_top + h_m + 0.34, d2 - inset), ink=0.010)
    for bx in np.linspace(-(w2 - inset) * 0.90, (w2 - inset) * 0.90, max(6, int(W))):
        A(cyl(0.020, 0.34, seg=6), "gb_brass", (bx, y_top + h_m + 0.02, d2 - inset), ink=0.0)
    dx_list = (-W * 0.28, 0.0, W * 0.28) if W >= 8.5 else (-W * 0.24, W * 0.24)
    for dx in dx_list:
        if bullseye:
            A(box(1.32, 1.44, 1.02, 0.03), "gb_stone", (dx, y_top + 0.18, d2 - 0.50), ink=0.015)
            A(cyl(0.72, 1.08, seg=14).move((0, -0.54, 0)), roof_mat, (dx, y_top + 1.44, d2 - 0.50), (90, 0, 0), ink=0.015)
            _clean_oculus(A, dx, y_top + 0.98, d2 + 0.02, r=0.44, ring_mat="gb_brass", glass_mat="gb_oculus")
        else:
            A(box(1.38, 1.58, 1.08, 0.03), "gb_stone", (dx, y_top + 0.16, d2 - 0.48), ink=0.015)
            _recessed_window(A, dx, y_top + 0.28, d2 + 0.02, w=0.86, h=1.18, arched=True,
                             frame_mat="gb_cream", glass_mat="gb_win_paris", flowerbox=False)
    if chimney:
        for cx in (-W * 0.32, W * 0.32):
            A(box(0.95, 1.35, 0.68, 0.03), "gb_stone", (cx, y_top + h_m - 0.1, -0.4), ink=0.015)
            for px in (-0.24, 0.0, 0.24):
                A(cyl(0.10, 0.40, r2=0.085, seg=8), "gb_terra_pot", (cx + px, y_top + h_m + 1.24, -0.4), ink=0.010)


def _timber_frame(A, W, y0, h, zf, braces=True):
    """Sculpted 3D dark-walnut half-timber beams & diagonal knee-braces (M03)."""
    A(box(W + 0.14, 0.22, 0.20, 0.02), "gb_walnut", (0, y0, zf + 0.04), ink=0.014)
    A(box(W + 0.14, 0.20, 0.20, 0.02), "gb_walnut", (0, y0 + h - 0.10, zf + 0.04), ink=0.014)
    for px in np.linspace(-W * 0.48, W * 0.48, 4):
        A(box(0.20, h, 0.20, 0.02), "gb_walnut", (px, y0, zf + 0.04), ink=0.014)
    if braces:
        for side in (-1, 1):
            A(box(0.16, 1.25, 0.16, 0.015), "gb_walnut", (side * (W * 0.48 - 0.44), y0 + h - 1.10, zf + 0.04),
              (0, 0, side * 38), ink=0.012)


def _potted_plant(A, x, y, z, s=1.0, tall=False, bloom="gb_bloom_coral", node=None):
    A(cyl(0.22 * s, 0.44 * s, r2=0.31 * s, seg=12), "gb_terra_pot", (x, y, z), ink=0.012, node=node)
    A(cyl(0.33 * s, 0.08 * s, seg=12), "gb_terra_pot", (x, y + 0.41 * s, z), ink=0.010, node=node)
    if tall:
        A(cyl(0.055 * s, 0.62 * s, seg=8), "gb_walnut", (x, y + 0.42 * s, z), ink=0.008, node=node)
        cy = y + 1.10 * s
        for dx, dy, dz, r in ((0, 0.12, 0, 0.34), (-0.21, -0.05, 0.10, 0.26), (0.22, -0.02, 0.08, 0.25), (0.04, 0.26, -0.08, 0.24)):
            A(sphere(r * s, 10, 8), "gb_foliage_hi" if dy >= 0 else "gb_foliage_lo",
              (x + dx * s, cy + dy * s, z + dz * s), ink=0.0, node=node)
    else:
        for dx, dy, dz, r in ((0, 0.64, 0, 0.32), (-0.19, 0.56, 0.11, 0.24), (0.20, 0.58, 0.09, 0.23)):
            A(sphere(r * s, 10, 8), "gb_foliage_hi" if dx <= 0 else "gb_foliage_lo",
              (x + dx * s, y + dy * s, z + dz * s), ink=0.0, node=node)
        for dx, dy, dz in ((-0.15, 0.74, 0.20), (0.13, 0.78, 0.18), (0.0, 0.86, 0.10)):
            A(sphere(0.085 * s, 8, 6), bloom, (x + dx * s, y + dy * s, z + dz * s), ink=0.0, node=node)


def _wall_lantern(A, S, M, x, y, z, lamp=True):
    A(box(0.06, 0.06, 0.34, 0.008), "gb_iron", (x, y + 0.22, z + 0.16), ink=0.0)
    A(cyl(0.11, 0.26, r2=0.15, seg=8), "gb_lamp_glow", (x, y - 0.04, z + 0.28), ink=0.0)
    A(cyl(0.17, 0.10, r2=0.04, seg=8), "gb_iron", (x, y + 0.22, z + 0.28), ink=0.0)
    if lamp:
        S.lamp((M @ [x, y + 0.1, z + 0.7, 1])[:3], "#ffbf70", 2.8, 6.0, ("night", "dusk", "sunset", "firenight"))


def _door_with_hinge(A, S, M, at, yaw, x, y, z, name, w=1.24, h=2.24, arched=True,
                     frame_mat="gb_stone", door_mat="gb_oak", glass_upper=False, glass_mat="gb_win_pixar"):
    """Register exact <name>_door hinge node (left jamb, +80..100 rot y opens inwards)."""
    if arched:
        A(_arch_surround(w, h, depth=0.28, thick=0.16), frame_mat, (x, y, z + 0.07), ink=0.016)
    else:
        A(box(w + 0.28, h + 0.18, 0.22, 0.02), frame_mat, (x, y, z + 0.05), ink=0.016)
    hinge_w = (M @ [x - w * 0.5, y, z + 0.04, 1])[:3]
    dnode = f"{name}_door"
    S.node(dnode, at=tuple(float(v) for v in hinge_w), rot=(0, yaw, 0))
    # Leaf extends +x from hinge (0..w)
    leaf_h = h - (w * 0.25 if arched else 0.04)
    A(box(w - 0.04, leaf_h, 0.09, 0.012), door_mat, (w * 0.5, 0.0, 0.0), node=dnode, ink=0.014)
    if arched:
        A(cyl(w * 0.48, 0.09, seg=12).move((0, -0.045, 0)), door_mat, (w * 0.5, h - w * 0.5, 0.0), (90, 0, 0), node=dnode, ink=0.012)
    if glass_upper:
        gm = box(w * 0.64, h * 0.38, 0.04, 0.0)
        gm.uv = np.stack([(gm.v[:, 0] + w * 0.32) / (w * 0.64), gm.v[:, 1] / (h * 0.38)], 1)
        A(gm, glass_mat, (w * 0.5, h * 0.52, 0.05), node=dnode, ink=0.0)
    A(sphere(0.06, 8, 6), "gb_brass", (w - 0.18, h * 0.46, 0.07), node=dnode, ink=0.0)


def _register_house_spots(S, M, at, yaw, style, name, porch_xy=None, garden_items=()):
    sx, sz = HO.STEP[style]
    S.spot(f"{name}_step", (M @ [sx, 0.0, sz, 1])[:3], yaw)
    if porch_xy is not None:
        S.spot(f"{name}_porch", (M @ [porch_xy[0], porch_xy[1], porch_xy[2], 1])[:3], yaw)
    gnode = f"{name}_garden"
    S.node(gnode, at=tuple(float(v) for v in at), rot=(0, yaw, 0))
    return gnode


# ===========================================================================
# 4. ALL 8 RESIDENTIAL HOUSES (MIXED M01-M04 DIRECTOR LINEUP!)
# ===========================================================================

def house_yellow(S, at=(0, 0, 0), yaw=0, name="yellow", wall=None, lamp=True, garden=True,
                 roof=None, door=None, shut=None, seats=True, chimney=True):
    """M01 Sunlit Rivieraville — Honey-Apricot Mediterranean Villa with tiled porch & open teal shutters."""
    _ensure_mats(S)
    A, M = _frame(S, at, yaw)
    W, D, H = 9.6, 7.0, 4.4
    zf = D * 0.5
    wm = _wall_mat(S, "stucco", wall or "#eeb978", 11)
    sm = _solid_mat(S, shut) if shut else "gb_shut_teal"
    dm = _solid_mat(S, door) if door else "gb_oak"
    rm = _solid_mat(S, roof, 0.65) if roof else "gb_roof_terra"

    A(box(W + 0.36, 0.46, D + 0.36, 0.03), "gb_stone", (0, 0, 0))
    mb = box(W, H, D, 0.05)
    mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / H], 1)
    A(mb, wm, (0, 0.42, 0))
    for sx in (-W * 0.5, W * 0.5):
        for qy in np.linspace(0.75, H - 0.15, 6):
            A(box(0.36, 0.48, 0.36, 0.02), "gb_stone", (sx, qy, zf), ink=0.012)
    _rafter_eave_roof(A, W, D, H + 0.42, rise=2.30, roof_mat=rm, over=0.62, rafters=True, ridge_mat="gb_ridge_terra")
    if chimney:
        A(box(0.92, 2.0, 0.84, 0.03), "gb_stone", (3.1, H + 1.1, -0.5))
        A(box(1.14, 0.18, 1.04, 0.02), rm, (3.1, H + 3.1, -0.5))

    # Welcoming tiled front pergola porch (left-center) preserving yellow_porch & yellow_rocker
    A(box(5.4, 0.46, 2.25, 0.03), "gb_stone", (-1.1, 0, zf + 1.08))
    A(box(2.0, 0.24, 0.65, 0.02), "gb_stone", (0.55, 0, zf + 2.38))
    for px in (-3.55, -1.1, 1.35):
        A(box(0.30, 0.68, 0.30, 0.02), "gb_stone", (px, 0.44, zf + 2.02))
        A(cyl(0.11, 2.38, seg=10), "gb_walnut", (px, 1.10, zf + 2.02))
    p_roof = box(5.8, 0.18, 2.55, 0.02)
    p_roof.uv = np.stack([(p_roof.v[:, 0] + 2.9) / 2.6, (p_roof.v[:, 2] + 1.27) / 2.0], 1)
    A(p_roof, rm, (-1.1, 3.62, zf + 1.22), (14, 0, 0))
    _door_with_hinge(A, S, M, at, yaw, 0.55, 0.46, zf, name, w=1.22, h=2.25, arched=True, door_mat=dm)
    _recessed_window(A, -2.35, 1.20, zf, w=1.26, h=1.68, arched=True, frame_mat="gb_stone", glass_mat="gb_win_med", shut_mat=sm, flowerbox=True)
    _recessed_window(A, 3.05, 1.22, zf, w=1.32, h=1.74, arched=True, frame_mat="gb_stone", glass_mat="gb_win_med", shut_mat=sm, flowerbox=True)
    _curved_awning(A, 3.05, 3.38, zf + 0.10, 2.4, depth=1.15, drop=0.52, mat="gb_awn_red")
    _wall_lantern(A, S, M, -0.45, 2.55, zf, lamp)

    gnode = _register_house_spots(S, M, at, yaw, "yellow", name, porch_xy=(-1.1, 0.46, zf + 1.15))
    if garden:
        _potted_plant(A, -4.2, 0, zf + 1.5, s=1.1, tall=True, node=gnode)
        _potted_plant(A, 4.1, 0, zf + 1.1, s=1.05, tall=False, bloom="gb_bloom_coral", node=gnode)
        _potted_plant(A, 1.75, 0, zf + 2.1, s=0.85, tall=False, bloom="gb_bloom_gold", node=gnode)
    if seats:
        rnode = f"{name}_rocker"
        S.node(rnode, at=tuple(float(v) for v in (M @ [-2.35, 0.46, zf + 1.35, 1])[:3]), rot=(0, yaw, 0))
        A(box(0.62, 0.08, 0.56, 0.015), "gb_oak", (0, 0.42, 0), node=rnode)
        A(box(0.62, 0.62, 0.08, 0.015), "gb_oak", (0, 0.46, -0.24), node=rnode)
        for sx in (-0.26, 0.26):
            A(box(0.06, 0.42, 0.06, 0.01), "gb_walnut", (sx, 0.04, 0.20), node=rnode)
            A(box(0.06, 0.42, 0.06, 0.01), "gb_walnut", (sx, 0.04, -0.20), node=rnode)
    return HO.STYLES["yellow"]


def house_cape(S, at=(0, 0, 0), yaw=0, name="cape", wall=None, lamp=True, garden=True,
               roof=None, door=None, shut=None, seats=True, chimney=True):
    """M02 Parisian Belle Epoque — Blush-Limestone Mansard Manor with brass bullseye dormers."""
    _ensure_mats(S)
    A, M = _frame(S, at, yaw)
    W, D, H = 10.4, 6.6, 4.25
    zf = D * 0.5
    wm = _wall_mat(S, "limestone", wall or "#ebd0c2", 22)
    rm = _solid_mat(S, roof, 0.48) if roof else "gb_roof_slate"
    dm = _solid_mat(S, door) if door else "gb_shop_burgundy"

    A(box(W + 0.36, 0.48, D + 0.36, 0.03), "gb_stone_cool", (0, 0, 0))
    mb = box(W, H, D, 0.05)
    mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / H], 1)
    A(mb, wm, (0, 0.44, 0))
    A(box(W + 0.52, 0.26, D + 0.52, 0.025), "gb_stone", (0, H + 0.28, 0))
    for bx in np.linspace(-W * 0.46, W * 0.46, 12):
        A(box(0.15, 0.22, 0.24, 0.01), "gb_stone", (bx, H + 0.06, zf + 0.12), ink=0.010)
    _paris_mansard(A, W, D, H + 0.48, h_m=2.20, roof_mat=rm, bullseye=True, chimney=chimney)

    # Center grand stone doorway + steps
    A(box(2.3, 0.44, 1.05, 0.03), "gb_stone_cool", (0, 0, zf + 0.50))
    _door_with_hinge(A, S, M, at, yaw, 0.0, 0.44, zf, name, w=1.34, h=2.36, arched=True,
                     frame_mat="gb_stone", door_mat=dm, glass_upper=True, glass_mat="gb_win_paris")
    for wx in (-3.25, 3.25):
        _recessed_window(A, wx, 1.15, zf, w=1.38, h=2.05, arched=False, frame_mat="gb_stone",
                         glass_mat="gb_win_paris", flowerbox=True, pediment=True, balcony_rail=True, bloom="gb_bloom_rose")
    _wall_lantern(A, S, M, -1.10, 2.55, zf, lamp)
    _wall_lantern(A, S, M, 1.10, 2.55, zf, lamp)

    gnode = _register_house_spots(S, M, at, yaw, "cape", name)
    if garden:
        for px in (-1.55, 1.55):
            _potted_plant(A, px, 0, zf + 0.92, s=1.05, tall=True, node=gnode)
        for px in (-4.4, 4.4):
            _potted_plant(A, px, 0, zf + 0.75, s=0.95, tall=False, bloom="gb_bloom_rose", node=gnode)
    return HO.STYLES["cape"]


def house_white(S, at=(0, 0, 0), yaw=0, name="white", wall=None, lamp=True, garden=True,
                roof=None, door=None, shut=None, seats=True, chimney=True):
    """M04 Pixar Coastal Storybook — Warm Coral/Ivory Clapboard, 3D Bay Window & Wide Timber Porch."""
    _ensure_mats(S)
    A, M = _frame(S, at, yaw)
    W, D, H = 10.6, 6.6, 3.85
    zf = D * 0.5
    wm = _wall_mat(S, "clapboard", wall or "#eb9b80", 41)
    rm = _solid_mat(S, roof, 0.55) if roof else "gb_roof_navy"
    dm = _solid_mat(S, door) if door else "gb_door_teal"

    A(box(W + 0.44, 0.62, D + 0.44, 0.05), "gb_stone", (0, 0, 0))
    mb = box(W, H, D, 0.05)
    mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / H], 1)
    A(mb, wm, (0, 0.58, 0))
    for sx in (-W * 0.5, W * 0.5):
        A(box(0.30, H + 0.05, 0.30, 0.02), "gb_cream", (sx, 0.56, zf))
    _rafter_eave_roof(A, W, D, H + 0.56, rise=2.15, roof_mat=rm, over=0.72, rafters=True, ridge_mat="gb_ridge_cream")
    # Centered crisp Pixar front V-gable peak + clean round attic oculus (ZERO X, ZERO CROSS!)
    gw, gh = 2.65, 2.05
    A(extrude([(-gw, 0), (gw, 0), (0, gh)], 2.1), "gb_gable_warm", (0.0, H + 0.46, zf - 0.55))
    g_slp = math.hypot(gw + 0.32, gh + 0.22)
    g_ang = math.degrees(math.atan2(gh, gw))
    for side in (-1, 1):
        A(box(g_slp, 0.22, 2.55, 0.025).move((0, -0.11, 0)), rm,
          (side * (gw * 0.5 + 0.08), H + 0.46 + gh * 0.5 + 0.06, zf - 0.44), (0, 0, -side * g_ang))
        A(box(g_slp * 0.98, 0.11, 0.22, 0.015).move((0, -0.055, 0)), "gb_cream",
          (side * (gw * 0.5 + 0.04), H + 0.46 + gh * 0.5 - 0.10, zf + 0.72), (0, 0, -side * g_ang))
    _clean_oculus(A, 0.0, H + 1.24, zf + 0.48, r=0.48, ring_mat="gb_cream", glass_mat="gb_oculus")

    # Wide timber front porch (right-center for white_step x=1.5)
    A(box(5.6, 0.44, 2.15, 0.04), "gb_oak", (1.6, 0, zf + 1.02))
    for px in (-0.9, 1.6, 4.1):
        A(box(0.32, 0.58, 0.32, 0.02), "gb_stone", (px, 0.40, zf + 1.92))
        A(cyl(0.13, 2.35, r2=0.10, seg=12), "gb_cream", (px, 0.96, zf + 1.92))
    A(box(5.9, 0.20, 2.45, 0.03), rm, (1.6, 3.45, zf + 1.12), (11, 0, 0))
    _door_with_hinge(A, S, M, at, yaw, 1.50, 0.44, zf, name, w=1.28, h=2.34, arched=False,
                     frame_mat="gb_cream", door_mat=dm, glass_upper=True, glass_mat="gb_win_pixar")
    # Projecting 3D Pixar bay window on left side!
    _pixar_bay_window(A, -2.85, 1.02, zf, w=2.95, h=1.92, depth=0.74, trim="gb_cream", roof_mat=rm)
    _recessed_window(A, 3.55, 1.12, zf, w=1.28, h=1.62, arched=False, frame_mat="gb_cream",
                     glass_mat="gb_win_pixar", flowerbox=True, bloom="gb_bloom_blue")
    _wall_lantern(A, S, M, 2.55, 2.45, zf, lamp)

    gnode = _register_house_spots(S, M, at, yaw, "white", name, porch_xy=(1.5, 0.44, zf + 1.12))
    if garden:
        _potted_plant(A, -4.6, 0, zf + 1.05, s=1.12, tall=False, bloom="gb_bloom_blue", node=gnode)
        _potted_plant(A, 4.7, 0, zf + 1.05, s=1.08, tall=False, bloom="gb_bloom_coral", node=gnode)
    return HO.STYLES["white"]


def house_blue(S, at=(0, 0, 0), yaw=0, name="blue", wall=None, lamp=True, garden=True,
               roof=None, door=None, shut=None, seats=True, chimney=True):
    """M02 x M04 Powder-Blue Parisian-Coastal Townhouse with Copper Mansard, Bay Window & Porch Swing."""
    _ensure_mats(S)
    A, M = _frame(S, at, yaw)
    W, D, H = 6.9, 8.6, 7.2
    zf = D * 0.5
    wm = _wall_mat(S, "limestone", wall or "#8ab0c8", 23)
    rm = _solid_mat(S, roof, 0.44) if roof else "gb_roof_copper"
    dm = _solid_mat(S, door) if door else "gb_shop_navy"

    A(box(W + 0.36, 3.15, D + 0.36, 0.04), "gb_stone", (0, 0, 0))
    mb = box(W, H - 3.1, D, 0.05)
    mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / (H - 3.1)], 1)
    A(mb, wm, (0, 3.12, 0))
    A(box(W + 0.48, 0.24, D + 0.48, 0.025), "gb_stone", (0, H - 0.14, 0))
    _paris_mansard(A, W, D, H + 0.06, h_m=2.35, roof_mat=rm, bullseye=True, chimney=chimney)

    # Welcoming covered porch (blue_step x=-1.75) + swing node
    A(box(W + 0.1, 0.48, 2.2, 0.04), "gb_stone", (0, 0, zf + 1.08))
    for px in (-3.05, 0.0, 3.05):
        A(cyl(0.12, 2.75, r2=0.10, seg=12), "gb_cream", (px, 0.46, zf + 1.98))
    A(box(W + 0.4, 0.22, 2.55, 0.03), rm, (0, 3.24, zf + 1.18), (10, 0, 0))
    _door_with_hinge(A, S, M, at, yaw, -1.75, 0.48, zf, name, w=1.24, h=2.30, arched=True,
                     frame_mat="gb_stone", door_mat=dm, glass_upper=True, glass_mat="gb_win_paris")
    _recessed_window(A, 1.45, 1.10, zf, w=1.55, h=1.78, arched=False, frame_mat="gb_stone",
                     glass_mat="gb_win_paris", flowerbox=True, bloom="gb_bloom_blue")
    # Second floor signature projecting Pixar bay window + French balcony!
    _pixar_bay_window(A, 0.0, 4.10, zf, w=2.75, h=1.95, depth=0.72, trim="gb_cream", roof_mat=rm, glass_mat="gb_win_paris")
    _wall_lantern(A, S, M, -0.75, 2.55, zf, lamp)

    gnode = _register_house_spots(S, M, at, yaw, "blue", name, porch_xy=(-1.75, 0.48, zf + 1.15))
    if garden:
        _potted_plant(A, -3.1, 0, zf + 2.3, s=1.0, tall=True, node=gnode)
        _potted_plant(A, 3.1, 0, zf + 2.3, s=1.0, tall=False, bloom="gb_bloom_blue", node=gnode)
    if seats:
        snode = f"{name}_swing"
        S.node(snode, at=tuple(float(v) for v in (M @ [1.5, 3.15, zf + 1.25, 1])[:3]), rot=(0, yaw, 0))
        A(box(1.35, 0.09, 0.54, 0.015), "gb_oak", (0, -2.18, 0), node=snode)
        A(box(1.35, 0.56, 0.08, 0.015), "gb_oak", (0, -2.14, -0.24), node=snode)
        for sx in (-0.60, 0.60):
            A(cyl(0.016, 2.18, seg=6), "gb_iron", (sx, -2.18, 0), node=snode)
    return HO.STYLES["blue"]


def house_old(S, at=(0, 0, 0), yaw=0, kind=0, name=None, wall=None, lamp=True, garden=True,
              roof=None, door=None, shut=None, seats=True, chimney=True):
    """4 Diverse Storybook & Coastal Small Homes (old0..old3) mixing M03, M01, M03-Oriel, and M04!"""
    _ensure_mats(S)
    kind = int(kind) % 4
    style = f"old{kind}"
    name = name or style
    A, M = _frame(S, at, yaw)
    W, D, _ = HO.STYLES[style]
    zf = D * 0.5

    if kind == 0:
        # old0: M03 Enchanted Storybook Half-Timber + Mini Cylindrical Corner Turret!
        H1, H2 = 2.45, 2.25
        m1 = box(W, H1, D, 0.05)
        m1.uv = np.stack([(m1.v[:, 0] + W * 0.5) / 3.2, m1.v[:, 1] / 2.4], 1)
        A(m1, "gb_stone_base")
        W2, D2 = W + 0.55, D + 0.55
        for cx in np.linspace(-W * 0.42, W * 0.42, 4):
            A(box(0.22, 0.36, 0.58, 0.02), "gb_walnut", (cx, H1 - 0.28, zf + 0.18))
        wm = _wall_mat(S, "stucco", wall or "#f2e4c8", 31)
        m2 = box(W2, H2, D2, 0.05)
        m2.uv = np.stack([(m2.v[:, 0] + W2 * 0.5) / W2, m2.v[:, 1] / H2], 1)
        A(m2, wm, (0, H1, 0))
        _timber_frame(A, W2, H1, H2, D2 * 0.5, braces=True)
        rm = _solid_mat(S, roof, 0.68) if roof else "gb_roof_scallop"
        _rafter_eave_roof(A, W2, D2, H1 + H2, rise=2.15, roof_mat=rm, over=0.55, rafters=True, bell=True, ridge_mat="gb_ridge_wood")
        # Mini corner cylindrical turret with pointed teal-copper spire!
        tx, tz = W2 * 0.48, D2 * 0.36
        A(cyl(1.05, H1 + 0.2, seg=14), "gb_stone_base", (tx, 0.0, tz))
        A(cyl(1.16, H2 + 0.35, seg=14), wm, (tx, H1 + 0.18, tz))
        A(cyl(1.24, 0.18, seg=14), "gb_walnut", (tx, H1 + 0.14, tz))
        A(lathe([(1.42, 0.0), (0.98, 0.72), (0.56, 1.65), (0.04, 2.75)], 16), "gb_roof_spire", (tx, H1 + H2 + 0.52, tz))
        A(sphere(0.12, 8, 6), "gb_brass", (tx, H1 + H2 + 3.30, tz))
        _clean_oculus(A, tx, H1 + 1.28, tz + 1.12, r=0.36, ring_mat="gb_walnut", glass_mat="gb_win_story")

        _door_with_hinge(A, S, M, at, yaw, -0.45, 0.0, zf, name, w=1.18, h=2.15, arched=True,
                         frame_mat="gb_stone", door_mat=_solid_mat(S, door) if door else "gb_oak")
        _recessed_window(A, -0.55, H1 + 0.52, D2 * 0.5, w=1.35, h=1.40, arched=True, frame_mat="gb_walnut",
                         glass_mat="gb_win_story", flowerbox=True, bloom="gb_bloom_gold")
        _wall_lantern(A, S, M, 0.65, 1.95, zf, lamp)

    elif kind == 1:
        # old1: M01 Sunlit Rivieraville Cream & Terracotta Café-Cottage with Curved Sea-Teal Awning!
        H = 3.85
        wm = _wall_mat(S, "stucco", wall or "#f6e6cc", 12)
        rm = _solid_mat(S, roof, 0.65) if roof else "gb_roof_terra"
        sm = _solid_mat(S, shut) if shut else "gb_shut_sea"
        A(box(W + 0.30, 0.42, D + 0.30, 0.03), "gb_stone", (0, 0, 0))
        mb = box(W, H, D, 0.05)
        mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / H], 1)
        A(mb, wm, (0, 0.38, 0))
        _rafter_eave_roof(A, W, D, H + 0.38, rise=1.85, roof_mat=rm, over=0.55, rafters=True, ridge_mat="gb_ridge_terra")
        _door_with_hinge(A, S, M, at, yaw, -1.65, 0.38, zf, name, w=1.24, h=2.22, arched=True,
                         frame_mat="gb_stone", door_mat=_solid_mat(S, door) if door else "gb_shut_teal")
        _recessed_window(A, 1.55, 1.05, zf, w=1.55, h=1.72, arched=True, frame_mat="gb_stone",
                         glass_mat="gb_win_med", shut_mat=sm, flowerbox=True)
        _curved_awning(A, 1.55, 3.12, zf + 0.10, 2.75, depth=1.18, drop=0.54, mat="gb_awn_sea")
        _wall_lantern(A, S, M, -0.55, 2.35, zf, lamp)

    elif kind == 2:
        # old2: M03 Buttercup Half-Timber Oriel Bay House with Bell-Cast Moss-Shingle Roof!
        H = 4.45
        wm = _wall_mat(S, "stucco", wall or "#eed08c", 32)
        rm = _solid_mat(S, roof, 0.68) if roof else "gb_roof_moss"
        A(box(W + 0.32, 0.85, D + 0.32, 0.04), "gb_stone_base", (0, 0, 0))
        mb = box(W, H - 0.82, D, 0.05)
        mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / (H - 0.82)], 1)
        A(mb, wm, (0, 0.82, 0))
        _timber_frame(A, W, 0.82, H - 0.82, zf, braces=True)
        _rafter_eave_roof(A, W, D, H, rise=2.25, roof_mat=rm, over=0.60, rafters=True, bell=True, ridge_mat="gb_ridge_wood")
        _door_with_hinge(A, S, M, at, yaw, -1.65, 0.0, zf, name, w=1.22, h=2.20, arched=True,
                         frame_mat="gb_walnut", door_mat=_solid_mat(S, door) if door else "gb_oak")
        # Projecting wooden oriel bay window on right!
        _pixar_bay_window(A, 1.55, 1.15, zf, w=2.20, h=1.72, depth=0.68, trim="gb_walnut", roof_mat=rm,
                          glass_mat="gb_win_story", bloom="gb_bloom_gold")
        _wall_lantern(A, S, M, -0.55, 2.25, zf, lamp)
        if seats:
            rnode = f"{name}_rocker"
            S.node(rnode, at=tuple(float(v) for v in (M @ [1.55, 0.0, zf + 1.35, 1])[:3]), rot=(0, yaw, 0))
            A(box(0.60, 0.08, 0.52, 0.015), "gb_oak", (0, 0.42, 0), node=rnode)
            A(box(0.60, 0.58, 0.08, 0.015), "gb_oak", (0, 0.46, -0.22), node=rnode)

    else:
        # old3: M04 Pixar Coastal Buttercup & Coral Clapboard Cottage with Wide Bay Window!
        H = 3.85
        wm = _wall_mat(S, "clapboard", wall or "#f3ce74", 43)
        rm = _solid_mat(S, roof, 0.56) if roof else "gb_roof_coral"
        A(box(W + 0.40, 0.58, D + 0.40, 0.05), "gb_stone", (0, 0, 0))
        mb = box(W, H, D, 0.05)
        mb.uv = np.stack([(mb.v[:, 0] + W * 0.5) / W, mb.v[:, 1] / H], 1)
        A(mb, wm, (0, 0.54, 0))
        for sx in (-W * 0.5, W * 0.5):
            A(box(0.28, H + 0.04, 0.28, 0.02), "gb_cream", (sx, 0.52, zf))
        _rafter_eave_roof(A, W, D, H + 0.52, rise=2.05, roof_mat=rm, over=0.66, rafters=True, ridge_mat="gb_ridge_cream")
        _door_with_hinge(A, S, M, at, yaw, -1.95, 0.54, zf, name, w=1.22, h=2.24, arched=False,
                         frame_mat="gb_cream", door_mat=_solid_mat(S, door) if door else "gb_door_teal",
                         glass_upper=True, glass_mat="gb_win_pixar")
        A(box(1.85, 0.52, 0.95, 0.03), "gb_oak", (-1.95, 0, zf + 0.48))
        _pixar_bay_window(A, 1.55, 1.08, zf, w=2.75, h=1.82, depth=0.72, trim="gb_cream", roof_mat=rm,
                          glass_mat="gb_win_pixar", bloom="gb_bloom_blue")
        _wall_lantern(A, S, M, -0.85, 2.45, zf, lamp)

    gnode = _register_house_spots(S, M, at, yaw, style, name)
    if garden:
        _potted_plant(A, -W * 0.42, 0, zf + 0.72, s=0.95, tall=(kind == 1), bloom="gb_bloom_coral", node=gnode)
        _potted_plant(A, W * 0.42, 0, zf + 0.72, s=0.95, tall=False, bloom="gb_bloom_gold", node=gnode)
    return HO.STYLES[style]


# ===========================================================================
# 5. ALL URBAN BOUTIQUE SHOPS (land.shop) — CURATED MIX OF M01-M04!
# ===========================================================================
_SHOP_THEMES = {
    "BAKERY":   ("paris",  "#efe4ce", "gb_shop_emerald", "gb_roof_slate",   "gb_awn_burg", "#183f37", True),
    "HOTEL":    ("paris",  "#ebd2c6", "gb_shop_navy",    "gb_roof_copper",  "gb_awn_navy", "#20304e", True),
    "BOOKS":    ("paris",  "#c5d6e2", "gb_shop_navy",    "gb_roof_copper",  "gb_awn_blue", "#20304e", True),
    "BANK":     ("paris",  "#f0e4cc", "gb_shop_emerald", "gb_roof_slate",   "gb_awn_navy", "#183f37", False),
    "CAFE":     ("med",    "#f0ba86", "gb_shop_emerald", "gb_roof_terra",   "gb_awn_red",  "#2a645d", False),
    "POST":     ("med",    "#e8b45c", "gb_shop_navy",    "gb_roof_terra",   "gb_awn_sea",  "#264666", False),
    "HARDWARE": ("story",  "#f2e4c8", "gb_shop_walnut",  "gb_roof_scallop", "gb_awn_burg", "#4a291e", False),
    "TOYS":     ("pixar",  "#eb967a", "gb_shop_navy",    "gb_roof_navy",    "gb_awn_red",  "#264666", False),
}
_SHOP_FALLBACKS = list(_SHOP_THEMES.values())


def shop(S, at, yaw=0, w=8.0, d=6.0, floors=2, wall="#d08860", trim="#f4ebd6", front="#2c4e4a",
         title=None, awning="#c94b3b", seed=1, stucco=False, tank=False, goods=True):
    """Curated Movie-Director Boutique Shopfront (mixes M01 Rivieraville, M02 Parisian, M03 Storybook & M04 Pixar)."""
    _ensure_mats(S)
    A, M = _frame(S, at, yaw)
    key = (title or "").strip().upper()
    mode, w_hex, shop_m, roof_m, awn_m, sign_bg, bullseye = _SHOP_THEMES.get(key, _SHOP_FALLBACKS[seed % len(_SHOP_FALLBACKS)])

    g_h = 3.45
    up_h = max(1, int(floors) - 1) * 2.85
    H = g_h + up_h
    zf = d * 0.5

    # --- GROUND FLOOR BOUTIQUE SHOPFRONT ---
    if mode == "med":
        # M01 Rivieraville: Warm apricot/ochre stucco with 3-arch stone arcade loggia!
        wm = _wall_mat(S, "stucco", w_hex, seed + 10)
        mb = box(w, H, d, 0.05)
        mb.uv = np.stack([(mb.v[:, 0] + w * 0.5) / w, mb.v[:, 1] / H], 1)
        A(mb, wm)
        for sx in (-w * 0.5, w * 0.5):
            for qy in np.linspace(0.35, H - 0.55, max(5, int(H))):
                A(box(0.34, 0.48, 0.34, 0.02), "gb_stone", (sx, qy, zf), ink=0.012)
        A(box(w + 0.32, 0.20, d + 0.32, 0.025), "gb_stone", (0, g_h + 0.12, 0))
        n_ar = 3 if w >= 8.0 else 2
        ar_w = min(2.05, (w - 1.2) / n_ar - 0.35)
        for ax in np.linspace(-w * 0.32, w * 0.32, n_ar):
            A(_arch_surround(ar_w, 2.55, depth=0.32, thick=0.18), "gb_stone", (ax, 0.0, zf + 0.08))
            A(_arch_glass_mesh(ar_w - 0.02, 2.52), "gb_win_med", (ax, 0.0, zf + 0.04), ink=0.0)
    elif mode == "story":
        # M03 Enchanted Storybook: Chunky stone ground story + JETTIED half-timber upper floors!
        m1 = box(w, g_h, d, 0.05)
        m1.uv = np.stack([(m1.v[:, 0] + w * 0.5) / 4.0, m1.v[:, 1] / g_h], 1)
        A(m1, "gb_stone_base")
        for cx in np.linspace(-w * 0.44, w * 0.44, max(5, int(w * 0.7))):
            A(box(0.24, 0.44, 0.66, 0.02), "gb_walnut", (cx, g_h - 0.32, zf + 0.20))
        w_up, d_up = w + 0.52, d + 0.56
        wm = _wall_mat(S, "stucco", w_hex, seed + 30)
        m2 = box(w_up, up_h, d_up, 0.05)
        m2.uv = np.stack([(m2.v[:, 0] + w_up * 0.5) / w_up, m2.v[:, 1] / up_h], 1)
        A(m2, wm, (0, g_h, 0))
        _timber_frame(A, w_up, g_h, up_h, d_up * 0.5, braces=True)
        # Ground arched doorway & warm display arch
        A(_arch_surround(1.48, 2.48, depth=0.32, thick=0.20), "gb_stone", (-w * 0.24, 0.0, zf + 0.08))
        A(box(1.44, 2.40, 0.09, 0.015), "gb_oak", (-w * 0.24, 0.0, zf + 0.04))
        _recessed_window(A, w * 0.20, 0.68, zf, w=min(2.2, w * 0.34), h=1.82, arched=True,
                         frame_mat="gb_walnut", glass_mat="gb_win_story", flowerbox=True, bloom="gb_bloom_gold")
    elif mode == "pixar":
        # M04 Pixar Coastal: Chunky stone base + beveled pastel clapboard + cream corner trim!
        A(box(w + 0.36, 0.56, d + 0.36, 0.04), "gb_stone", (0, 0, 0))
        wm = _wall_mat(S, "clapboard", w_hex, seed + 40)
        mb = box(w, H - 0.52, d, 0.05)
        mb.uv = np.stack([(mb.v[:, 0] + w * 0.5) / w, mb.v[:, 1] / (H - 0.52)], 1)
        A(mb, wm, (0, 0.52, 0))
        for sx in (-w * 0.5, w * 0.5):
            A(box(0.30, H - 0.48, 0.30, 0.02), "gb_cream", (sx, 0.50, zf))
        A(box(w + 0.34, 0.20, d + 0.34, 0.02), "gb_cream", (0, g_h + 0.05, 0))
        _pixar_bay_window(A, w * 0.18, 0.85, zf, w=min(3.4, w * 0.44), h=1.95, depth=0.68,
                          trim="gb_cream", roof_mat=roof_m, glass_mat="gb_win_pixar")
        A(box(1.52, 2.50, 0.22, 0.025), "gb_cream", (-w * 0.26, 0.52, zf + 0.06))
        A(box(1.26, 2.34, 0.12, 0.015), "gb_door_teal", (-w * 0.26, 0.52, zf + 0.08))
    else:
        # M02 Parisian Belle Epoque: Deep emerald/navy gilded boutique base + carved limestone upper floors!
        A(box(w + 0.14, g_h, d + 0.14, 0.03), shop_m, (0, 0, 0))
        for px in (-w * 0.46, -1.55, 1.55, w * 0.46):
            if abs(px) <= w * 0.48:
                A(box(0.28, g_h, 0.34, 0.02), "gb_brass", (px, 0, zf + 0.08), ink=0.014)
        # Wide glowing pastry/bookshop display windows + recessed golden arched doorway
        win_w = max(1.5, w * 0.26)
        for sx in (-1, 1):
            wx = sx * (w * 0.30)
            gm = box(win_w, 2.22, 0.06, 0.0)
            gm.uv = np.stack([(gm.v[:, 0] + win_w * 0.5) / win_w, gm.v[:, 1] / 2.22], 1)
            A(gm, "gb_win_paris", (wx, 0.46, zf + 0.11), ink=0.0)
            A(box(win_w + 0.18, 0.12, 0.20, 0.01), "gb_brass", (wx, 0.36, zf + 0.15), ink=0.010)
        A(_arch_surround(1.38, 2.55, depth=0.26, thick=0.14), "gb_brass", (0, 0.0, zf + 0.11))
        A(_arch_glass_mesh(1.36, 2.52), "gb_win_paris", (0, 0.0, zf + 0.08), ink=0.0)
        wm = _wall_mat(S, "limestone", w_hex, seed + 20)
        m_up = box(w, up_h, d, 0.04)
        m_up.uv = np.stack([(m_up.v[:, 0] + w * 0.5) / w, m_up.v[:, 1] / up_h], 1)
        A(m_up, wm, (0, g_h, 0))
        # Continuous Parisian wrought-iron 2nd-floor balcony + dentil crown cornice
        A(box(w + 0.48, 0.22, 0.92, 0.02), "gb_stone", (0, g_h + 0.02, zf + 0.38))
        A(box(w + 0.48, 0.06, 0.06, 0.01), "gb_iron", (0, g_h + 0.92, zf + 0.78), ink=0.010)
        for rx in np.linspace(-w * 0.48, w * 0.48, max(12, int(w * 2.2))):
            A(cyl(0.018, 0.70, seg=6), "gb_iron", (rx, g_h + 0.22, zf + 0.78), ink=0.0)
        A(box(w + 0.50, 0.26, d + 0.50, 0.025), "gb_stone", (0, H - 0.16, 0))

    # --- SIGNBOARD & SOLID CURVED STRIPED AWNING (CLEANLY SEPARATED!) ---
    if title:
        sw = min(w - 1.2, max(3.6, len(str(title)) * 0.46 + 1.4))
        sm = box(sw, 0.72, 0.16, 0.015)
        sm.uv = np.stack([(sm.v[:, 0] + sw * 0.5) / sw, sm.v[:, 1] / 0.72], 1)
        sign_y = g_h - 0.62 if mode == "paris" else (g_h - 0.86 if mode == "story" else g_h - 0.45)
        sign_z = zf + (0.62 if mode == "story" else 0.22)
        A(sm, _sign_mat(S, title, sign_bg), (0.0, sign_y, sign_z), ink=0.014)
    if awning and mode != "story":
        awn_w = min(w - 0.8, w * 0.78)
        awn_y = (g_h - 0.68) if mode == "paris" else (g_h - 0.58)
        _curved_awning(A, 0.0, awn_y, zf + 0.15, awn_w, depth=1.35, drop=0.56, mat=awn_m)

    # --- UPPER FLOOR CROSS-FREE WINDOWS ---
    z_up = (d + 0.56) * 0.5 if mode == "story" else zf
    ncols = 3 if w >= 8.2 else 2
    xs_w = np.linspace(-w * 0.31, w * 0.31, ncols)
    for fl in range(max(1, int(floors) - 1)):
        fy = g_h + 0.45 + fl * 2.85
        if mode == "story" and fl == 0:
            # Signature projecting wooden oriel bay window on center-left + flanking arched window!
            _pixar_bay_window(A, -0.35, fy + 0.12, z_up, w=2.35, h=1.72, depth=0.68,
                              trim="gb_walnut", roof_mat="gb_roof_moss", glass_mat="gb_win_story", bloom="gb_bloom_gold")
            if w >= 8.0:
                _recessed_window(A, -w * 0.35, fy + 0.20, z_up, w=1.08, h=1.48, arched=True,
                                 frame_mat="gb_walnut", glass_mat="gb_win_story", shut_mat="gb_oak", flowerbox=True)
        elif mode == "pixar":
            for i, wx in enumerate(xs_w):
                if fl == 0 and i == 0:
                    _pixar_bay_window(A, wx, fy + 0.12, z_up, w=2.05, h=1.65, depth=0.62,
                                      trim="gb_cream", roof_mat=roof_m, glass_mat="gb_win_pixar")
                else:
                    _recessed_window(A, wx, fy + 0.18, z_up, w=1.30, h=1.58, arched=False,
                                     frame_mat="gb_cream", glass_mat="gb_win_pixar", flowerbox=True, bloom="gb_bloom_blue")
        elif mode == "med":
            for wx in xs_w:
                _recessed_window(A, wx, fy + 0.18, z_up, w=1.20, h=1.68, arched=True,
                                 frame_mat="gb_stone", glass_mat="gb_win_med", shut_mat="gb_shut_teal",
                                 flowerbox=True, balcony_rail=(abs(wx) < 0.5))
        else:
            for wx in xs_w:
                _recessed_window(A, wx, fy + 0.12, z_up, w=1.24, h=1.88 if fl == 0 else 1.68,
                                 arched=(fl > 0), frame_mat="gb_stone", glass_mat="gb_win_paris",
                                 flowerbox=(fl > 0), pediment=(fl == 0), balcony_rail=(fl > 0), bloom="gb_bloom_rose")

    # --- ROOFLINE & SIGNATURE MOVIE SILHOUETTES ---
    if mode == "med":
        _rafter_eave_roof(A, w, d, H, rise=2.15, roof_mat=roof_m, over=0.58, rafters=True, ridge_mat="gb_ridge_terra")
        if key == "POST":
            _clean_oculus(A, 0.0, H - 0.65, zf, r=0.46, ring_mat="gb_stone", glass_mat="gb_oculus")
    elif mode == "story":
        w_up, d_up = w + 0.52, d + 0.56
        _rafter_eave_roof(A, w_up, d_up, H, rise=2.75, roof_mat=roof_m, over=0.65, rafters=True, bell=True, ridge_mat="gb_ridge_wood")
        # Iconic cylindrical corner turret with pointed teal-copper spire!
        tx, tz = w_up * 0.44, d_up * 0.34
        A(cyl(1.22, g_h + 0.25, seg=14), "gb_stone_base", (tx, 0.0, tz))
        A(cyl(1.36, up_h + 0.45, seg=14), wm, (tx, g_h + 0.22, tz))
        A(cyl(1.44, 0.20, seg=14), "gb_walnut", (tx, g_h + 0.18, tz))
        A(lathe([(1.64, 0.0), (1.14, 0.78), (0.66, 1.82), (0.04, 3.10)], 16), "gb_roof_spire", (tx, H + 0.62, tz))
        A(sphere(0.14, 8, 6), "gb_brass", (tx, H + 3.74, tz))
        _clean_oculus(A, tx, g_h + up_h * 0.55, tz + 1.30, r=0.42, ring_mat="gb_walnut", glass_mat="gb_win_story")
    elif mode == "pixar":
        _rafter_eave_roof(A, w, d, H, rise=2.35, roof_mat=roof_m, over=0.68, rafters=True, ridge_mat="gb_ridge_cream")
        gw, gh = min(2.65, w * 0.32), 2.15
        A(extrude([(-gw, 0), (gw, 0), (0, gh)], 2.0), "gb_gable_warm", (0.0, H - 0.08, zf - 0.52))
        g_slp = math.hypot(gw + 0.30, gh + 0.20)
        g_ang = math.degrees(math.atan2(gh, gw))
        for side in (-1, 1):
            A(box(g_slp, 0.22, 2.50, 0.025).move((0, -0.11, 0)), roof_m,
              (side * (gw * 0.5 + 0.08), H + gh * 0.5 + 0.04, zf - 0.42), (0, 0, -side * g_ang))
            A(box(g_slp * 0.98, 0.11, 0.22, 0.015).move((0, -0.055, 0)), "gb_cream",
              (side * (gw * 0.5 + 0.04), H + gh * 0.5 - 0.12, zf + 0.68), (0, 0, -side * g_ang))
        _clean_oculus(A, 0.0, H + 0.85, zf + 0.48, r=0.48, ring_mat="gb_cream", glass_mat="gb_oculus")
    else:
        _paris_mansard(A, w, d, H + 0.06, h_m=2.30, roof_mat=roof_m, bullseye=bullseye, chimney=True)

    # Welcoming planters flanking the shopfront
    if goods:
        _potted_plant(A, -w * 0.44, 0, zf + 0.68, s=0.95, tall=(mode in ("med", "paris")),
                      bloom="gb_bloom_coral" if mode != "pixar" else "gb_bloom_blue")
        _potted_plant(A, w * 0.44, 0, zf + 0.68, s=0.95, tall=(mode == "paris"), bloom="gb_bloom_gold")

    S.lamp((M @ [0, 2.0, zf + 1.6, 1])[:3], "#ffbd6e", 3.5, 7.5, ("night", "dusk", "firenight"))


# ===========================================================================
# 6. COUNTRYSIDE COTTAGE, SKYLINE TOWERS & EUROPEAN COBBLESTONE STREETS
# ===========================================================================
def cottage(S, at, yaw=0, w=8.0, d=6.0, h=3.0, floors=1, wall="#f0e6cf", roof="roof_red",
            shutters="#3f7a8c", porch=True, trimmed="trim", doorm="wood_red", seed=1, chimney=True):
    """Storybook M01/M03 Countryside Cottage — warm stucco, stone plinth, rafter roof & cross-free windows."""
    _ensure_mats(S)
    A, M = _frame(S, at, yaw)
    H = h * floors
    wm = _wall_mat(S, "stucco", wall or "#f4e3c6", seed)
    sm = _solid_mat(S, shutters) if shutters else "gb_shut_teal"
    rm = "gb_roof_terra" if "red" in str(roof) else ("gb_roof_moss" if "green" in str(roof) else "gb_roof_scallop")
    zf = d * 0.5

    A(box(w + 0.34, 0.52, d + 0.34, 0.04), "gb_stone_base", (0, 0, 0))
    mb = box(w, H, d, 0.05)
    mb.uv = np.stack([(mb.v[:, 0] + w * 0.5) / w, mb.v[:, 1] / H], 1)
    A(mb, wm, (0, 0.48, 0))
    _rafter_eave_roof(A, w, d, 0.48 + H, rise=d * 0.40, roof_mat=rm, over=0.58, rafters=True,
                      bell=(seed % 2 == 0), ridge_mat="gb_ridge_terra" if rm == "gb_roof_terra" else "gb_ridge_wood")
    if chimney:
        A(box(0.86, 2.0, 0.80, 0.03), "gb_stone", (w * 0.30, 0.48 + H + 0.5, -0.4))
        A(cyl(0.12, 0.38, seg=8), "gb_terra_pot", (w * 0.30, 0.48 + H + 2.48, -0.4))
    _door_with_hinge(A, S, M, at, yaw, 0.0, 0.48, zf, f"cot_{seed}", w=1.20, h=2.18, arched=True,
                     frame_mat="gb_stone", door_mat="gb_oak")
    for wx in (-w * 0.30, w * 0.30):
        _recessed_window(A, wx, 1.15, zf, w=1.12, h=1.50, arched=True, frame_mat="gb_stone",
                         glass_mat="gb_win_med", shut_mat=sm, flowerbox=True)
        if floors >= 2:
            _recessed_window(A, wx, 1.15 + h, zf, w=1.06, h=1.42, arched=True, frame_mat="gb_stone",
                             glass_mat="gb_win_med", shut_mat=sm, flowerbox=True)
    if floors >= 2:
        _recessed_window(A, 0.0, 0.65 + h, zf, w=1.12, h=1.58, arched=True, frame_mat="gb_stone",
                         glass_mat="gb_win_med", flowerbox=False, balcony_rail=True)
    _potted_plant(A, -1.35, 0, zf + 0.65, s=0.95, tall=False, bloom="gb_bloom_coral")
    _potted_plant(A, 1.35, 0, zf + 0.65, s=0.95, tall=False, bloom="gb_bloom_gold")


def tower(S, at, w=14, d=14, h=40, glass="#5b86b4", line="#dfe6ee", yaw=0, kind="glass", seed=1):
    """Grand Belle Epoque / Golden-Age Stepped Limestone & Copper-Cupola Skyline Tower (ZERO CROSS WINDOWS!)."""
    _ensure_mats(S)
    A, _ = _frame(S, at, yaw)
    pal = ("#efe2c8", "#e8d6be", "#e2ccb0", "#ebdac2")
    wm = _wall_mat(S, "limestone", pal[seed % len(pal)], seed + 20)
    roof_m = "gb_roof_copper" if kind == "glass" else "gb_roof_slate"

    h1 = h * 0.72
    m1 = box(w, h1, d, 0.05)
    m1.uv = np.stack([(m1.v[:, 0] + w * 0.5) / 8.0, m1.v[:, 1] / 10.0], 1)
    A(m1, wm, (0, 0, 0), ink=0.035)
    A(box(w + 1.0, 0.85, d + 1.0, 0.04), "gb_stone", (0, h1 - 0.1, 0), ink=0.025)
    w2, d2, h2 = w * 0.76, d * 0.76, h * 0.18
    A(box(w2, h2, d2, 0.04), wm, (0, h1 + 0.55, 0), ink=0.030)
    _paris_mansard(A, w2, d2, h1 + 0.55 + h2, h_m=h * 0.11, roof_mat=roof_m, bullseye=True, chimney=False)
    top_y = h1 + 0.55 + h2 + h * 0.11
    A(sphere(w2 * 0.24, 12, 8), roof_m, (0, top_y + 0.15, 0), ink=0.020)
    A(cyl(0.16, h * 0.14, seg=8), "gb_brass", (0, top_y + w2 * 0.18, 0), ink=0.014)

    zf = d * 0.5
    rows = max(4, min(8, int(h1 / 4.0)))
    cols = max(3, min(5, int(w / 3.2)))
    for ry in np.linspace(3.6, h1 - 3.0, rows):
        for rx in np.linspace(-w * 0.34, w * 0.34, cols):
            A(_arch_glass_mesh(1.38, 2.05), "gb_win_paris", (rx, ry, zf + 0.05), ink=0.010)


def road_mat(S, kind="town"):
    """Warm sunlit European cobblestone paving for Golden Adventurer towns."""
    _ensure_mats(S)
    if kind == "town":
        return "gb_cobble"
    return _ORIG_LAND["road_mat"](S, kind)


# ===========================================================================
# 7. CLEAN HOOK / UNHOOK API (Matches golden_adventurer.py!)
# ===========================================================================
def install():
    HO.house_yellow = house_yellow
    HO.house_cape = house_cape
    HO.house_white = house_white
    HO.house_blue = house_blue
    HO.house_old = house_old
    L.shop = shop
    L.cottage = cottage
    L.tower = tower
    L.road_mat = road_mat


def uninstall():
    for k, fn in _ORIG_HO.items():
        setattr(HO, k, fn)
    for k, fn in _ORIG_LAND.items():
        setattr(L, k, fn)


if ENABLED:
    install()
