"""Lighting looks. Angles in degrees: sun = (azimuth, height); azimuth 0 is straight ahead (-z), 90 is right (+x), 180 is behind the camera.

key / fill: light strengths.  haze: colour and density per metre.  figure: colour the drawn characters are multiplied by.
shade: the colour fill light adds in shadow.  grade: contrast, saturation, warmth, vignette, bloom; clarity = local contrast, sharp = fine detail,
gamma above 1 deepens the darks and keeps the whites.
lo / hi = colour leaned towards in the darks and the lights, tone = how far.  glare: how much light spills in from the sun's side.
"""
import math
import numpy as np
import tex as T
from kit import sheet, Mesh
from style import STYLE, INK

WANT = set()
LAMPS = dict(night=1.5, sunset=.75, firenight=1.6, tent=1.0, indoor=0, underwater=0)       # how strongly lit windows shine
LOOKS = {
    "day": dict(sun=(140, 44), sunc="#fff4dc", key=3.5, fill=.92, shade="#8fb2f6", haze=("#b4d9f6", .0026), figure="#ffffff", glare=.30,
                sky=dict(top="#0c4fc8", mid="#3796f2", low="#c4e8fb", shade="#8fabf0", cover=.40), grade=dict(contrast=1.07, sat=1.16, warm=.010, vignette=0.34, bloom=.34, clarity=.26, sharp=.50, lo="#10234f", hi="#ffedc4", tone=.10)),
    "morning": dict(sun=(138, 31), sunc="#ffeacb", key=3.6, fill=1.0, shade="#86a6f6", haze=("#f3dcc4", .0030), figure="#fff8ee", glare=.30,
                    sky=dict(top="#1a63cc", mid="#5faaf0", low="#ffe3bd", shade="#a3a6ea", cover=.40, glow="#ffe2a8"), grade=dict(contrast=1.07, sat=1.16, warm=.014, vignette=0.4, bloom=.44, clarity=.26, sharp=.50, lo="#232a5c", hi="#ffe0a6", tone=.12)),
    "sunset": dict(sun=(52, 13), sunc="#ffcb92", key=3.6, fill=1.0, boost=1.7, shade="#9a86dc", haze=("#f3a27c", .0036), figure="#ffe9d6", glare=.52,
                   sky=dict(top="#2f3f9e", mid="#e87f63", low="#ffcf7e", cloud="#ffc493", shade="#9a5f9c", cover=.46, glow="#ffe9a8"), grade=dict(contrast=1.08, sat=1.18, warm=.02, vignette=0.46, bloom=.58, clarity=.28, sharp=.50, lo="#2a1a5c", hi="#ffcf86", tone=.15)),
    "grey": dict(sun=(150, 40), sunc="#fff2da", key=2.6, fill=1.10, shade="#a9bee0", haze=("#c3d2e0", .0050), figure="#fbfbff", glare=.18,
                 sky=dict(top="#5f86b8", mid="#9dbbd6", low="#e4ecef", cloud="#f6f8f9", shade="#8196b4", cover=.72), grade=dict(contrast=1.08, sat=1.14, warm=.004, vignette=0.4, bloom=.30, clarity=.30, sharp=.55, lo="#15294a", hi="#fff0d2", tone=.10)),
    "night": dict(sun=(140, 52), sunc="#a3c0ff", key=1.35, fill=.56, shade="#4758bc", haze=("#22347a", .0062), figure="#a6b4e6", glare=.16,
                  sky=dict(top="#0a1236", mid="#1b3076", low="#4560a0", cloud="#5f74b4", shade="#232f66", cover=.40, glow="#dfe8ff"), grade=dict(contrast=1.08, sat=1.14, warm=-.03, vignette=0.52, bloom=.66, clarity=.26, sharp=.50, lo="#0c1450", hi="#cfe0ff", tone=.12)),
    "indoor": dict(sun=(112, 36), sunc="#ffecca", key=3.9, fill=1.75, shade="#cdb9d8", haze=("#f0cb98", .005), figure="#fff7ea", glare=.46,
                   sky=dict(top="#3d86d8", mid="#9ccdf2", low="#f3f2e4", cover=.45), grade=dict(contrast=1.07, sat=1.14, warm=.03, vignette=0.46, bloom=.46, clarity=.28, sharp=.50, lo="#2a1a4c", hi="#ffe0a0", tone=.13)),
    "underwater": dict(sun=(165, 66), sunc="#d0fff4", key=3.8, fill=1.65, shade="#4fb4ea", haze=("#1780b0", .019), figure="#d8f5f8", glare=.55,
                       sky=dict(top="#86ebee", mid="#1c8fbd", low="#1780b0", cover=0), grade=dict(contrast=1.08, sat=1.14, warm=-.045, vignette=0.48, bloom=.55, clarity=.28, sharp=.50, lo="#06285c", hi="#d8fff0", tone=.13)),
}

LOOKS["desert"] = dict(sun=(128, 50), sunc="#fff0cf", key=4.1, fill=.80, shade="#7f9df2", pshade="#8c8fe0", people=(.16, .34), haze=("#f3d9a8", .0022), figure="#ffffff", glare=.34,
                       sky=dict(top="#0a47c4", mid="#2f8ff0", low="#ffe9bf", shade="#93a6ee", cover=.26), grade=dict(contrast=1.10, sat=1.20, warm=.012, vignette=.30, bloom=.34, clarity=.26, sharp=.50, lo="#1a1d62", hi="#ffe3a8", tone=.12))
LOOKS["dusk"] = dict(sun=(-58, 9), sunc="#ff9f5a", key=3.4, fill=.95, boost=1.6, shade="#7a6ee0", pshade="#5f58c4", people=(.55, .46), haze=("#e0727a", .0034), figure="#f4e2f0", glare=.46,
                     sky=dict(top="#1a1f78", mid="#b8489a", low="#ffab5a", cloud="#ff9d7a", shade="#5a3a96", cover=.50, glow="#ffdf90"), grade=dict(contrast=1.10, sat=1.20, warm=.012, vignette=.42, bloom=.60, clarity=.26, sharp=.50, lo="#1c1260", hi="#ffc478", tone=.16))
LOOKS["firenight"] = dict(sun=(10, 24), sunc="#ff9a4e", key=2.5, fill=.86, shade="#3a58e0", pshade="#3a3fa8", people=(.80, .62), haze=("#262a78", .0046), figure="#d2d4fa", glare=.30,
                          sky=dict(top="#060a30", mid="#141c6a", low="#3c2f86", cloud="#4a4a9a", shade="#171a56", cover=.40, glow="#6a4a9a"), grade=dict(contrast=1.10, sat=1.18, warm=.0, vignette=.46, bloom=.80, clarity=.24, sharp=.50, lo="#0a1058", hi="#ffd08a", tone=.14))
LOOKS["tent"] = dict(sun=(70, 46), sunc="#ffe2b0", key=2.6, fill=1.15, shade="#b48ab8", pshade="#7f6ab8", people=(.60, .46), haze=("#e8a868", .004), figure="#fff0e0", glare=.20,
                     sky=dict(top="#0a47c4", mid="#2f8ff0", low="#ffe9bf", cover=.2), grade=dict(contrast=1.10, sat=1.18, warm=.022, vignette=.48, bloom=.54, clarity=.26, sharp=.50, lo="#2a1458", hi="#ffd890", tone=.15))
LOOKS["shop"] = dict(sun=(-38, 40), sunc="#ffd9a0", key=3.3, fill=1.25, shade="#b08a98", pshade="#9a7a9c", people=(.3, .4), haze=("#e8b878", .010), figure="#fff6e8", glare=.42,
                     sky=dict(top="#3d86d8", mid="#9ccdf2", low="#f3f2e4", cover=.45), grade=dict(contrast=1.06, sat=1.10, warm=.02, vignette=.44, bloom=.42, clarity=.14, sharp=.3, lo="#2a1a3c", hi="#ffe0a0", tone=.12))
LOOKS["line"] = dict(sun=(146, 40), sunc="#fff0d0", key=3.5, fill=.95, shade="#8fb2f6", pshade="#8fbdf2", people=(.3, .4), haze=("#cfe6f6", .0036), figure="#ffffff", glare=.30,
                     sky=dict(top="#0d4db4", mid="#2f88e2", low="#b4dcf2", shade="#8aa4e4", cover=.48), grade=dict(contrast=1.06, sat=1.10, warm=.006, vignette=.34, bloom=.32, clarity=.14, sharp=.3, lo="#10234f", hi="#ffedc4", tone=.10))
LOOKS["snowy"] = dict(sun=(140, 30), sunc="#ffe9d0", key=2.5, fill=.95, shade="#8ea6f0", pshade="#93a9ee", people=(.3, .4), haze=("#d3def2", .0075), figure="#f6f8ff", glare=.22,
                      sky=dict(top="#3f78c4", mid="#8fb9e6", low="#eaf0f6", cloud="#f6f4f4", shade="#93a3c8", cover=.62), grade=dict(contrast=1.06, sat=1.04, warm=-.004, vignette=.40, bloom=.30, clarity=.14, sharp=.3, lo="#15294a", hi="#fff0d8", tone=.10))
LOOKS["stormy"] = dict(sun=(142, 38), sunc="#ffedc8", key=3.1, fill=.95, shade="#7fa0d8", pshade="#86a8dc", people=(.3, .4), haze=("#a9c6cc", .0050), figure="#fbfcff", glare=.24,
                       sky=dict(top="#1d3c64", mid="#486f92", low="#d8c290", cloud="#c3ccd2", shade="#465a7a", cover=.70), grade=dict(contrast=1.10, sat=1.10, warm=.002, vignette=.46, bloom=.34, clarity=.18, sharp=.3, lo="#0f2440", hi="#fff0cc", tone=.12))
LOOKS["salt"] = dict(sun=(120, 48), sunc="#ffd9a0", key=2.1, fill=1.0, shade="#6f78c8", pshade="#6f6fc0", people=(.45, .46), haze=("#6a5f94", .020), figure="#fff0dc", glare=.16,
                     sky=dict(top="#3d86d8", mid="#9ccdf2", low="#f3f2e4", cover=.4), grade=dict(contrast=1.10, sat=1.14, warm=.012, vignette=.52, bloom=.54, clarity=.16, sharp=.3, lo="#1a1450", hi="#ffd890", tone=.14))
def finish(name, v):
    """the house finishing for one look, in this skill's drawing style; called once per look"""
    _k, _v = name, v
    _g = _v["grade"]
    if INK:                                                       # bright, clean, poster-like
        _g.update(sat=_g["sat"] + .06, bloom=_g["bloom"] * .55, clarity=.10, sharp=.25, vignette=_g["vignette"] * .55)
        _v["glare"] *= .45
    else:                                                         # soft light but a clean, bright, readable picture: natural colour, little glow, light corners
        _g.update(sat=_g["sat"] - .04, bloom=_g["bloom"] * .6, clarity=.10, sharp=.05, contrast=_g["contrast"] + .02, gamma=1.11, vignette=_g["vignette"] * .45, tone=_g["tone"] * 1.3)
        _v["glare"] *= .6
    # measured on successful Shorts: shadows lean blue-violet and the darkest tenth never goes black
    _g.setdefault("lift", .09 if _k not in ("night", "firenight", "underwater") else .11)   # tuned on test stills: black level 26 and blue shadows, inside the measured range
    _v.setdefault("rays", {"indoor": .9, "underwater": 1.1, "sunset": .8, "dusk": .8, "morning": .7, "grey": .2, "stormy": .25}.get(_k, .5))


for _k, _v in LOOKS.items():
    finish(_k, _v)


def add(name, look, lamps=0.0):
    """adds a Short's own look (copy an entry above and change it) with the same finishing as the built-in ones.
    lamps = how brightly lit windows shine (0 by day, 1 at night)"""
    finish(name, look)
    LOOKS[name] = look
    LAMPS[name] = lamps


def glare(look, cam, tgt):
    """where light spills into the picture: (across, up, strength); 0..1 is inside the frame"""
    s, f = np.array(sun_dir(look)), np.array(tgt, float) - np.array(cam, float)
    f /= np.linalg.norm(f) + 1e-9
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r) + 1e-9
    u = np.cross(r, f)
    a, b, c = float(s @ r), float(s @ u), float(s @ f)
    if c > .25:
        return [.5 + a / c * 1.3, .5 + b / c * .75, look["glare"]]
    k = max(.35, math.hypot(a, b))
    return [.5 + a / k * .62, .5 + max(b / k, .35) * .62, look["glare"] * (.62 + .3 * max(c, -.6))]


def sun_dir(look):
    a, h = (math.radians(q) for q in look["sun"])
    return [math.sin(a) * math.cos(h), math.sin(h), -math.cos(a) * math.cos(h)]


def dome(S, name, R=420.0):
    """adds the sky for a look; only the sky of the active look is shown"""
    if name not in ("indoor", "underwater", "tent", "shop"):
        S.outdoor = True                                          # such a place takes every other outdoor look too, see sets.build
    if WANT and name not in WANT:                                 # skies this Short never shows are not painted
        return
    L = LOOKS[name]
    sun = (L["sun"][0], L["sun"][1]) if name not in ("indoor", "underwater", "tent") else None
    f = T.get(S.texdir, "sky_" + name, (lambda **k: T.stars(T.sky(**k))) if "night" in name else T.sky, sun=sun, **L["sky"])
    S.mat("sky_" + name, "#ffffff", f, 1.0, kind="sky")
    el, az = np.linspace(-.6, math.pi / 2, 26), np.linspace(0, 2 * math.pi, 65)
    E, A = np.meshgrid(el, az, indexing="ij")
    V = np.stack([np.sin(A) * np.cos(E), np.sin(E), -np.cos(A) * np.cos(E)], 2) * R
    m = sheet(V)
    S.add(Mesh(m.v, m.i, m.n, np.stack([A / (2 * math.pi), E / math.pi + .5], 2).reshape(-1, 2)), "sky_" + name, shadow=False)


def derive(name, base, sky=None, grade=None, lamps=0.0, **o):
    """a new look from an existing one: only what is different is given. derive("frosty", "day", sky=dict(low="#f2ecea"), sun=(140, 28))"""
    b = LOOKS[base]
    LOOKS[name] = {**b, **o, "sky": {**b["sky"], **(sky or {})}, "grade": {**b["grade"], **(grade or {})}}
    LAMPS[name] = lamps


def index():
    """the light index files of the bigger modules (index_*.py): their places, looks and lists, without loading the modules themselves"""
    import glob
    import importlib
    import os
    return [importlib.import_module(os.path.basename(f)[:-3]) for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index_*.py")))]


for _m in index():
    if hasattr(_m, "looks"):
        _m.looks(add, derive)
