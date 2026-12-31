"""Details on people: clothes, hats, hair, hands and feet, switched on per person. Nobody who does not ask is drawn differently.

In a person's entry (cast.json of a Short, or cast.py):
    "detail": ["volume", "furcollar", "plaits:#d8243b"]         name, or name:#colour
DETAILS lists every item with what it draws and what its colour means; usage() gives the same as text for the catalogue.
The people themselves stay as they are: faces, heads, bodies, limbs and the ink line are the rig's own.

State `snowed` (0..1, from a keyed movement in the plan): lumps of thrown snow stick to hat, face and clothes of anybody.

An item of your own, in places.py of the Short (or a module it imports):
    import detail
    def stripe(C, col):                                          # C: wardrobe.Cloth, col: the colour after the colon, or None
        for sd in (-1, 1):
            C.line([(sd * .78, 1.05), (sd * .80, .5), (sd * .86, -.02)], .030, col or "#d8342b")
    detail.add("stripe", "a stripe down each side; colour = the stripe", clothes=stripe)
Each part is named after a place of the drawing (the list stands above puppet.Fig) and is called like that place, with the
colour as one more argument at the end. Items are drawn in the order of DETAILS, not in the order of the person's own list.
The file of your item joins puppet.LAYERS, so a change in it draws the people again.

This module is a layer: puppet and wardrobe call HOOKS at fixed places, nothing of them is replaced.
"""
import math
import os
import types

import numpy as np

import puppet as PU
import wardrobe as WR

INK = PU.INK
sh, mix, ring, spl, grow, rot = PU.shade, PU.mixc, PU.ring, PU.spl, PU.grow, PU.rot
PLACES = ("before", "animal", "under", "limb", "foot", "hand", "prop", "clothes", "trim", "body", "head_under", "face", "head", "hair", "hat", "top", "over")
ITEMS = {}                                                        # name -> {place: function}, in drawing order
DETAILS = {}                                                      # name -> one line: what it draws and what the colour means
_same = lambda a, b: os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def add(name, about, **parts):
    """a new item. about: one line for the catalogue (what it draws; what the colour means). parts: place=function, for each place it draws at"""
    bad = [k for k in parts if k not in PLACES]
    if bad or not parts or not about:
        raise SystemExit(f"detail '{name}' needs one line about it and at least one place; " + (f"no place called {' '.join(bad)}; " if bad else "") + "the places are: " + " ".join(PLACES))
    ITEMS[name] = dict(parts)
    DETAILS[name] = about
    for f in parts.values():                                      # an item written outside this file: its file counts as a layer too
        p = getattr(getattr(f, "__code__", None), "co_filename", None)
        if p and os.path.exists(p) and not _same(p, __file__) and not any(_same(p, getattr(m, "__file__", None) or __file__) for m in PU.LAYERS):
            m = types.ModuleType("detail_from_" + os.path.splitext(os.path.basename(p))[0])
            m.__file__ = p
            PU.LAYERS.append(m)


def usage():
    """the text for the catalogue"""
    w = max(len(k) for k in DETAILS)
    return "\n".join(['DETAILS     on a person in cast.json: "detail": ["name", "name:#colour", ...]; without the list a person is drawn as always']
                     + [f"  {k:{w}s}  {v}" for k, v in DETAILS.items()]
                     + ["  snowed 0..1 in a keyed movement (not in the list): lumps of thrown snow stick to hat, face and clothes of anybody"])


def items(d, st=None):
    """the items of a design as [(name, colour or None)], in drawing order; a name that does not exist stops with the list of those that do"""
    out = []
    for q in _list(d):
        n, _, c = str(q).partition(":")
        if n not in DETAILS:
            raise SystemExit(f"no detail called {n}; there are: " + " ".join(DETAILS))
        out.append((n, c or None))
    if st and st.get("snowed"):
        out += [("snow on head and hat", None), ("snow on clothes", None)]
    order = list(ITEMS)
    return sorted(out, key=lambda q: order.index(q[0]))


def has(d, name):
    return any(str(q).partition(":")[0] == name for q in _list(d))


def _list(d):
    q = d.get("detail") or ()
    return [q] if isinstance(q, str) else q                       # "detail": "boots" is read as one item


# ---------------------------------------------------------------- the layer
def _wants(d, st):
    return bool(d.get("detail") or st.get("snowed"))


def _before(d, st):
    for n, col in items(d, st):
        f = ITEMS[n].get("before")
        if f:
            d, st = f(d, st, col)
    return d, st


def _animal(d, st, shapes):
    for n, col in items(d, st):
        f = ITEMS[n].get("animal")
        if f:
            shapes = f(d, st, shapes, col)
    return shapes


def _place(name):
    def run(*a):
        G = a[0].G if isinstance(a[0], WR.Cloth) else a[1]
        if "items_" not in G.__dict__:
            G.items_ = items(G.d, G.st)
        if name == "hat":
            G.hat_end = len(a[0].o)                               # P.o[first:hat_end] is the hat itself, whatever the items put on it
        for n, col in G.items_:
            f = ITEMS[n].get(name)
            if f:
                f(*a, col)
    return run


HOOKS = dict(wants=_wants, before=_before, animal=_animal, **{k: _place(k) for k in PLACES[2:]})


# ---------------------------------------------------------------- small helpers
def _tufts(u0, u1, v, n, deep, seed):
    """the ragged lower edge of a strip of fur"""
    r = np.random.default_rng(seed)
    q = []
    us = np.linspace(u0, u1, n + 1)
    for a, b in zip(us[:-1], us[1:]):
        d = deep * r.uniform(.7, 1.25)
        q += [(a, v), (a + (b - a) * .30, v - d * .8), (a + (b - a) * .62, v - d), (a + (b - a) * .86, v - d * .45)]
    return q + [(u1, v)]


def clump(P, x, y, w, h, seed, **k):
    """a lump of packed snow stuck on: a flat dented heap, blue on its shade side"""
    r = np.random.default_rng(int(seed))
    a = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    f = 1 + .13 * np.sin(a * 3 + r.uniform(0, 6)) + .09 * np.sin(a * 5 + r.uniform(0, 6)) + .05 * np.sin(a * 9 + r.uniform(0, 6))
    q = np.stack([x + np.cos(a) * w * f, y + np.sin(a) * h * f], 1)
    P.fill(grow(q, .007, 0, 0), "#6f86b4", **k)
    P.fill(q, "#f6f9ff", l=[float(x - w * .4), float(y + h * .8), float(x + w * .5), float(y - h), "#bccdea"], **k)


def _stuck(P, spots, amount, seed, **k):
    for i, (x, y, w, h) in enumerate(spots[:int(math.ceil(amount * len(spots)))]):
        clump(P, x, y, w, h, seed * 31 + i, **k)


def bow(P, x, y, s, c, sq=1.0, a=0.0):
    """a ribbon bow, s = its size; sq < 1 when it is seen from the side, a = its turn"""
    f = lambda p: rot(np.asarray(p, float) * [s * sq, s], a) + [x, y]
    for sd in (-1, 1):                                            # tails first
        P.inked(f(np.vstack([spl([(0, 0), (sd * .30, -.40), (sd * .42, -.95)], 10), [(sd * .66, -.78), (sd * .86, -.92)], spl([(sd * .86, -.92), (sd * .60, -.30), (sd * .16, .10)], 10)])), sh(c, .82), .012, 1)
    for sd in (-1, 1):
        q = f(spl([(0, .10), (sd * .46, .60), (sd * 1.02, .62), (sd * 1.12, .05), (sd * .98, -.44), (sd * .44, -.38), (0, -.10)], 34))
        P.inked(q, c, .015, 1)
        P.line(f(spl([(sd * .20, .08), (sd * .52, .22), (sd * .84, .16)], 10)), .014 * min(1, s / .1), sh(c, .62), .004, k=q)
        P.line(f(spl([(sd * .50, .46), (sd * .82, .48), (sd * .98, .28)], 10)), .012 * min(1, s / .1), sh(c, 1.45), .004, k=q)
    P.inked(f(ring(0, 0, .22, .26, 22, 2.8)), sh(c, .92), .012, 1)


# ---------------------------------------------------------------- patterns and cuts (under the wardrobe's soft shine)
def _check(C, col):
    col = col or sh(C.c, .66)
    u = np.linspace(-1.3, 1.3, 24)
    low = -.1 if not C.hang else -1.1
    for v in np.arange(low, 1.05, .135):
        C.P.line(C.M0(np.stack([u, u * 0 + v], 1)), .013, col, k=C.b, a=.55)
    for x in np.arange(-1.0, 1.01, .25):
        if abs(x) > .2 or not C.front:                            # the shirt and tie in the middle stay plain
            C.P.line(C.M([(x, low), (x, .30), (x * .98, .72 if C.front else 1.1)]), .013, col, k=C.b, a=.55)


def _long(d, st, col):
    return (d if d.get("skirt") else dict(d, skirt=(.56, .26))), st


def _coat(C, col, cut=False):
    """coat skirts: a waist seam, the opening in front (or the cut-away over breeches), the split and two buttons behind"""
    if not cut and has(C.d, "cutaway"):
        return
    lo = sh(C.c, .55)
    C.line([(-1.2, .035), (0, .02), (1.2, .035)], .012, lo, turn=False)
    if C.front:
        if cut:
            C.piece([(-.02, .03), (.02, .03), (.20, -.14), (.42, -.60), (-.42, -.60), (-.20, -.14)], col or "#f1e6c8", .016, n=8)
            C.line([(0, -.06), (0, -.58)], .014)
        else:
            C.line([(0, .0), (0, -.60)], .012)
            for sd in (-1, 1):
                C.line([(sd * .52, -.03), (sd * .62, -.10), (sd * .86, -.08)], .012, lo)
    else:
        C.line([(0, .02), (0, -.60)], .018)
        for x in (-.16, .16):
            x_, y_ = C.at(x, .06, False)
            C.P.fill(ring(x_, y_, .024, .024, 16), INK, k=C.b)
            C.P.fill(ring(x_, y_, .016, .016, 16), C.d.get("trim_c", "#e2b23c"), k=C.b)


def _pinafore(C, col):
    a, P = col or "#fff6e6", C.P
    if C.front:
        for sd in (-1, 1):
            C.line([(sd * .36, .74), (sd * .44, .94), (sd * .52, 1.12)], .058)
            C.line([(sd * .36, .74), (sd * .44, .94), (sd * .52, 1.12)], .036, a)
        C.piece([(-.42, .76), (.42, .76), (.46, .32), (-.46, .32)], a, .012, n=8)
        m = C.piece([(-.80, .30), (.80, .30), (.86, .0), (.88, -.36), (.0, -.405), (-.88, -.36), (-.86, .0)], a, .012, n=8)
        for sd in (-1, 1):
            C.piece([(sd * .24, .10), (sd * .66, .10), (sd * .64, -.06), (sd * .26, -.06)], sh(a, .93), .009, n=8)
        for x in (-.62, -.2, .2, .62):
            P.line(C.M([(x, .22), (x * 1.04, .13)]), .008, sh(a, .72), .003, k=m)
        for x in np.linspace(-.78, .78, 9):                       # scalloped hem
            P.line(C.M(PU.curve((x - .08, -.335), (x, -.365), (x + .08, -.335), 6)), .007, sh(a, .70), k=m)
    q = [(-1.3, .29), (0, .275), (1.3, .29)]
    C.line(q, .078, INK, turn=False)
    C.line(q, .054, sh(a, .95), turn=False)
    if not C.front:                                               # tied behind
        x, y = C.at(0, .28, False)
        bow(P, x, y, .10, a)


def _daubs(C, col):
    if C.front:
        for x, y, r in ((-.52, .30, .020), (.30, .08, .024), (.62, .62, .015), (-.30, .10, .013), (.12, .32, .011)):
            C.P.fill(ring(*C.at(x, y), r, r * 1.15, 12), col or "#fffdf6", k=C.b)


add("check", "a woven check all over the clothes; colour = its lines (left out: a darker body colour)", clothes=_check)
add("longcoat", "the coat hangs to the knees: skirts, a waist seam, a split and two buttons behind (for outfits without a skirt)", before=_long, clothes=_coat)
add("cutaway", "a long coat cut away in front, a tail coat; colour = the breeches that show", before=_long, clothes=lambda C, col: _coat(C, col, True))
add("pinafore", "a bib apron over the clothes, tied in a bow behind; colour = the apron", clothes=_pinafore)
add("daubs", "drops of paint on working clothes; colour = the paint", clothes=_daubs)


# ---------------------------------------------------------------- sewn on (over the soft shine)
def _stitch(C, col):
    col = col or sh(C.c, 1.5)
    C.dashes([(-1.3, .075), (1.3, .075)], col, n=64, turn=False)
    if C.front:
        for sd in (-1, 1):
            C.dashes([(sd * .78, .14), (sd * .80, .5), (sd * .74, .82)], col, n=30)


def _flaps(C, col):
    if not C.front:
        return
    for sd in (-1, 1):
        C.piece([(sd * .30, .40), (sd * .76, .40), (sd * .76, .30), (sd * .53, .25), (sd * .30, .30)], sh(C.c, 1.14), .009, lift=True)
        x, y = C.at(sd * .53, .31)
        C.P.fill(ring(x, y, .017, .017, 14), INK, k=C.b)
        C.P.fill(ring(x, y, .011, .011, 14), col or C.d.get("trim_c", "#e2b23c"), k=C.b)
        C.P.fill(ring(x - .003, y + .003, .004, .004, 8), "#fff8e0", k=C.b)
        C.dashes([(sd * .34, .385), (sd * .72, .385)], sh(C.c, 1.5), .004, 16)


def _patch(C, col):
    if not C.front:
        return
    m = C.piece([(.34, .20), (.70, .22), (.68, .02), (.36, .0)], col or sh(C.c, .78), .009, lift=True)
    for a, e in zip(m[::6], np.roll(m[::6], -1, 0)):              # a few white stitches hold it
        C.P.line([a * .8 + e * .2, a * .65 + e * .35], .005, "#f4ecdc", k=C.b)


def _toggles(C, col):
    if not C.front:
        return
    P, b = C.P, C.b
    for v in (.66, .50, .34):
        P.line(C.M([(-.30, v), (.30, v)]), .020, INK, k=b)
        P.line(C.M([(-.30, v), (.30, v)]), .010, "#3c2a1e", k=b)
        m = C.M([(-.10, v + .035), (.12, v + .020), (.12, v - .030), (-.10, v - .020)])
        P.fill(grow(m, .008, 0, 0), INK, k=b)
        P.fill(m, col or "#f1e6cf", k=b)
        P.line([m[0] * .7 + m[3] * .3, m[1] * .7 + m[2] * .3], .004, "#ffffff", k=b)


def _knit(C, col):
    col = col or "#f4ecdc"
    u = np.linspace(-1.3, 1.3, 30)
    for v0, v1 in ((.50, .53), (.71, .74)):
        C.fill(np.vstack([np.stack([u, u * 0 + v0], 1), np.stack([u[::-1], u * 0 + v1], 1)]), col, False)
    for i, x in enumerate(np.arange(-1.26, 1.3, .21)):
        xx = 1.12 * math.sin(math.radians(float(np.clip(WR._lon(x / 1.3, C.phi), -90, 90)))) if C.front else x
        C.fill([(xx, .57), (xx + .07, .62), (xx, .67), (xx - .07, .62)], col if i % 2 else sh(col, .7), False)
    for v in np.arange(.12, .46, .085):
        C.dashes([(-1.3, v), (1.3, v)], sh(C.c, .78), .004, 50, False)


def _epaulettes(C, col):
    col = col or "#e8c24a"
    for sd in (-1, 1):
        m = C.M0([(sd * .56, .985), (sd * 1.20, .90), (sd * 1.24, .775), (sd * .60, .875)])      # low enough to show under the head
        C.P.fill(grow(m, .008, 0, 0), INK, k=C.b)
        C.P.fill(m, col, k=C.b)
        for q in np.linspace(.15, .85, 4):
            C.P.line([m[1] * q + m[0] * (1 - q), m[2] * q + m[3] * (1 - q) + [0, -.022]], .005, sh(col, .7), k=C.b)


def _furhem(C, col):
    col = col or "#e8dcc6"
    top = .15
    q = C.M0(np.vstack([_tufts(-1.34, 1.34, .04, 13, .075, int(C.d.get("seed", 1))), [(1.34, top), (-1.34, top)]]))
    C.P.fill(grow(q, .012, 0, 0), INK, k=C.b)
    C.P.fill(q, col, k=C.b)
    for x in np.linspace(-1.1, 1.1, 9):
        C.P.line(C.M0([(x, top - .02), (x + .03, .07)]), .004, sh(col, .74), k=C.b)


add("furhem", "a ragged edge of fur along the hem; colour = the fur", trim=_furhem)
add("toggles", "three toggle fastenings down the front of a coat; colour = the toggles", trim=_toggles)
add("flaps", "two pocket flaps with a button; colour = the buttons (left out: the trim colour)", trim=_flaps)
add("patch", "a sewn-on patch low on the front; colour = the patch", trim=_patch)
add("knit", "a knitted pattern: two bands, a row of diamonds, ribbing below; colour = the pattern", trim=_knit)
add("epaulettes", "boards on both shoulders; colour = the boards", trim=_epaulettes)
add("stitch", "stitched seams along the hem and down both sides; colour = the thread (left out: a lighter body colour)", trim=_stitch)


# ---------------------------------------------------------------- hat: its shape first, then what lies on it
def _fedora(P, G, first, col):
    b = G.mark.get("hat_badge")
    if G.d.get("hat") == "ranger" and b:
        del P.o[b[0]:b[1]]                                        # the badge
        G.hat_end = len(P.o)
    k = PU.HEAD[0] * .86
    PU._map(P.o[first:], lambda q: np.stack([np.where(np.abs(q[:, 0]) > k, np.sign(q[:, 0]) * (k + (np.abs(q[:, 0]) - k) * .62), q[:, 0]), q[:, 1]], 1))


def _snow_hat(P, G, first, col):
    """a heap along the top of the hat, wherever its outline runs"""
    V = [np.asarray(q["p"], float) for q in P.o[first:G.hat_end] if len(q["p"]) >= 12]
    if not V:
        return
    xs = np.linspace(-.24, .24, 25)
    top = np.full(len(xs), -9.0)
    for v in V:
        w = np.vstack([v, v[:1]])
        for a_, b_ in zip(w[:-1], w[1:]):
            lo, hi = min(a_[0], b_[0]), max(a_[0], b_[0])
            for i in np.where((xs >= lo) & (xs <= hi))[0]:
                top[i] = max(top[i], a_[1] + (b_[1] - a_[1]) * (xs[i] - a_[0]) / (b_[0] - a_[0] + 1e-9))
    r = np.random.default_rng(int(G.seed) + 9)
    spots = [(float(xs[i]), float(top[i]) - .004, float(r.uniform(.045, .085)), float(r.uniform(.022, .040))) for i in (5, 14, 20, 9, 2, 17) if top[i] > 0]
    _stuck(P, spots, G.st["snowed"], int(G.seed))


def _snow_head(P, G, col):
    """on the cheeks, the brow and the lip; the eyes stay free"""
    if G.head is None:
        return
    s = 1 if int(G.seed) % 2 else -1
    _stuck(P, [(.205 * s, -.115, .050, .036), (-.10 * s, -.235, .058, .030), (-.222 * s, .055, .036, .030), (.05 * s, -.262, .044, .022)], max(0, G.st["snowed"] - .25) / .75, int(G.seed) + 3, k=G.head)


add("fedora", "a soft felt hat: narrows the brim of the hat; the ranger hat also loses its badge", hat=_fedora)
ITEMS["snow on head and hat"] = dict(hat=_snow_hat, head=_snow_head)      # not in DETAILS: the state `snowed` switches it on


# ---------------------------------------------------------------- painted roundness, and what stands out over it
def _volume_body(C, col):
    G, P, b, W, H, c = C.G, C.P, C.b, C.W, C.H, C.c
    sx, m = G.sx, G.mark
    if "body_strip" in m:                                         # the rig's flat shade and white strip give way to the painted volume
        m["body_strip"]["fl"] = m["body_strip"]["fl"][:4] + [m["body_strip"]["fl"][4] * .35, 0.0]
        m["body_shade"]["fl"] = m["body_shade"]["fl"][:5] + [m["body_shade"]["fl"][5] * .30]
    lowv = -C.hang * C.LEG - .1
    big = [(-1.9 * W, lowv), (1.9 * W, lowv), (1.9 * W, 1.3 * H), (-1.9 * W, 1.3 * H)]
    bw = W * (1.0 + C.flare * .5)
    core = mix(sh(c, .36), "#2a1a55", .30)                                                            # shade keeps the cloth's own colour: dark and rich, never grey
    P.fill(big, core, k=b, fl=[-sx * .10 * bw, 0., -sx * .64 * bw, 0., 0., .46])                       # core shadow, deepest before the edge
    P.fill(big, mix(sh(c, 1.25), mix(G.tone, "#ffffff", .5), .45), k=b, fl=[-sx * .80 * bw, 0., -sx * 1.04 * bw, 0., 0., .40])   # light thrown back from the ground
    P.fill(big, sh(c, .40), k=b, fl=[0., .30 * H, 0., -.06 * H, 0., .36])                             # darker towards the hem
    P.fill(big, mix(sh(c, 1.5), G.lit, .5), k=b, fl=[sx * .95 * bw, .95 * H, sx * .10 * bw, .45 * H, .30, 0.])   # warm light on the lit shoulder
    for v, r, a in ((.78, .060, .62), (.66, .052, .50), (.54, .044, .34), (.42, .034, .20)):          # a long soft shine down the lit side
        x = sx * (.50 + .05 * (1 - v)) * W * PU._prof(v)
        P.fill(ring(x, v * H, r * 1.5, r * 1.5, 20), "#ffffff", k=b, fr=[float(x), float(v * H), 0., float(r), float(a), 0.])


def _volume_head(P, G, col):
    """shine, a deeper shade, the hat's shadow on the forehead"""
    head = G.head
    if head is None:
        return
    gl = np.asarray(G.sun, float)
    ax = -gl + [0, -.35]
    ax = ax / (np.hypot(*ax) + 1e-9)
    blk = ring(0, 0, PU.HEAD[0] * 1.02, PU.HEAD[1] * 1.02, 60)
    P.fill(blk, mix(G.tone, "#5b3fae", .40), k=head, fl=[*(ax * .115), *(ax * .255), 0., .30])        # the shade side goes deeper and bluer near the edge
    P.fill(blk, mix(G.tone, "#ffffff", .70), k=head, fl=[*(ax * .262), *(ax * .305), 0., .55])        # a thin light edge at the very rim
    P.fill(blk, G.lit, k=head, fl=[*(-ax * .30), *(-ax * .17), .30, 0.])                               # warm light on the lit rim
    c0 = gl * .205 + np.array([0, .02])
    P.fill(ring(c0[0], c0[1], .085, .085, 24), "#ffffff", k=head, fr=[float(c0[0]), float(c0[1]), .008, .062, .85, 0.])   # the shine
    if G.d.get("hat") and G.d["hat"] not in PU.WINDOW:                                                 # the hat throws a soft shadow on the forehead
        P.fill(blk, mix(G.tone, "#2a1a4a", .55), k=head, fl=[0., .105, 0., .215, 0., .34])


def _volume_limb(P, G, kind, i, line, w0, w1, col):
    """a sheen along the side of an arm or leg that the light comes from"""
    c = np.asarray(line, float)
    if float(np.hypot(*(c[-1] - c[0]))) <= .12:
        return
    t = np.gradient(c, axis=0)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1) / (np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9)
    side = np.sign(nrm @ np.asarray(G.sun, float))[:, None]
    side[side == 0] = 1
    q = (c + nrm * side * w0 * .20)[2:-2]
    P.fill(PU.stroke(q, w0 * .20, w0 * .16), mix(G.d.get("leg_c", INK) if kind == "leg" else INK, "#b9aee6", .46), a=.9)


def _furcollar(C, col):
    col = col or "#e8dcc6"
    P, H = C.P, C.H
    dip = .10 if C.front else .02
    lo_ = np.array(_tufts(-1.22, 1.22, .93, 11, .075, int(C.d.get("seed", 1)) + 3), float)
    lo_[:, 1] -= dip * (1 - np.minimum(1, np.abs(lo_[:, 0]) / .7)) ** 1.2
    q = C.M0(np.vstack([lo_, [(1.20, 1.10), (.6, 1.16), (-.6, 1.16), (-1.20, 1.10)]]))
    q[:, 0] *= 1.10                                               # it stands out beyond the shoulders
    P.fill(grow(q, .014, 0, 0), INK)
    P.fill(q, col, l=[0., float(H * 1.16), 0., float(H * .80), sh(col, .80)])
    for x in np.linspace(-1.0, 1.0, 9):
        p0, p1 = C.M0([(x * 1.08, 1.06), (x * 1.14 + .03, .90 - dip * max(0, 1 - abs(x) / .7))])
        P.line([p0, p1], .004, sh(col, .68))
    if C.front:
        P.line(C.M0([(0, 1.12), (.02, .93 - dip)]) * [1.1, 1], .009, INK)


def _snow_body(C, col):
    W, H = C.W, C.H
    _stuck(C.P, [(x * W, y * H, w, h) for x, y, w, h in ((.62, .86, .062, .034), (-.58, .88, .056, .032), (.18, .52, .056, .044), (-.42, .34, .050, .040), (.55, .22, .046, .036), (-.10, .74, .036, .028), (.02, .10, .050, .034))],
           C.st["snowed"], int(C.d.get("seed", 1)) + 5, k=C.b)


add("volume", "painted roundness: deep shade, light from the ground and a shine on body and head, a sheen along arms and legs (no colour)", body=_volume_body, head=_volume_head, limb=_volume_limb)
add("furcollar", "a thick fur collar round the neck, wider than the shoulders; colour = the fur", body=_furcollar)
ITEMS["snow on clothes"] = dict(body=_snow_body)


# ---------------------------------------------------------------- on the hat
def _hat_R(G):
    tl = math.radians(G.d.get("hat_tilt", -5)) * math.cos(math.radians(G.deg))
    S, o = np.array(PU.HEAD), (0, PU.HEAD[1] * .7)
    return lambda q: rot(np.asarray(q, float) * S, tl, o)


def _furband(P, G, first, col):
    col, seed, R = col or "#e8dcc6", int(G.seed), _hat_R(G)
    lo_ = np.array(_tufts(-1.20, 1.20, .40, 10, .10, seed + 5), float)
    lo_[:, 1] += .16 * (1 - (lo_[:, 0] / 1.2) ** 2)
    up = np.array(_tufts(-1.22, 1.22, .0, 10, .08, seed + 6), float)[::-1]
    up[:, 1] = .74 + .14 * (1 - (up[:, 0] / 1.22) ** 2) - up[:, 1]
    q = R(np.vstack([lo_, up]))
    P.fill(grow(q, .016, 0, 0), INK)
    P.fill(q, col, l=[*(float(v) for v in R([(-.6, .9)])[0]), *(float(v) for v in R([(.8, .3)])[0]), sh(col, .74)])
    for x in np.linspace(-1.0, 1.0, 9):
        P.line(R([(x, .80 + .12 * (1 - x * x)), (x * 1.04 + .03, .50 + .15 * (1 - x * x))]), .005, sh(col, .66))


def _pompom(P, G, first, col):
    col, seed = col or "#f4ecdc", int(G.seed)
    top = max((float(np.max(np.asarray(q["p"])[:, 1])) for q in P.o[first:G.hat_end] if q["c"] != INK and len(q["p"]) >= 24 and abs(float(np.mean(np.asarray(q["p"])[:, 0]))) < .12), default=None)
    c0 = _hat_R(G)([(-.10, 1.58)])[0]
    if top is not None:                                           # it sits on the top of this hat, whatever its height (a beanie keeps the place above)
        c0[1] = min(max(c0[1], top + .010), top + .075)
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rr = .062 * (1 + .12 * np.sin(a * 9 + seed))
    q = np.stack([c0[0] + np.cos(a) * rr, c0[1] + np.sin(a) * rr], 1)
    P.fill(grow(q, .014, 0, 0), INK)
    P.fill(q, col, l=[float(c0[0] - .04), float(c0[1] + .05), float(c0[0] + .06), float(c0[1] - .06), sh(col, .72)])
    for k in range(5):
        t = k * 1.26 + seed
        P.line([(c0[0] + math.cos(t) * .012, c0[1] + math.sin(t) * .012), (c0[0] + math.cos(t) * .046, c0[1] + math.sin(t) * .046)], .004, sh(col, .64))


def _hatflower(P, G, col):
    if not G.d.get("hat"):
        return
    v = math.radians(-38 + G.deg)                                 # on one side of the crown; it goes round with the head
    if math.cos(v) <= -.15:
        return
    c, k = col or "#f3b0c4", .45 + .55 * max(0, math.cos(v))
    x, y = PU.HEAD[0] * .92 * math.sin(v), PU.HEAD[1] * .99
    for a in (2.7, 5.9):
        P.inked(rot(ring(x + .080, y, .062, .028, 18), a, (x, y)), "#4f9a3f", .010, 1)
    for i in range(5):
        a = i * 1.2566 + .3
        P.inked(ring(x + math.cos(a) * .044 * k, y + math.sin(a) * .044, .036 * k, .036, 18), c, .010, i)
    for i in range(5):
        a = i * 1.2566 + .3
        P.fill(ring(x + math.cos(a) * .038 * k, y + math.sin(a) * .038, .032 * k, .032, 16), c)
    P.inked(ring(x, y, .024 * k, .024, 16), "#f3c23c", .007, 1)


add("furband", "a band of fur round the hat; colour = the fur", hat=_furband)
add("pompom", "a bobble on top of the hat; colour = the bobble", hat=_pompom)
add("hatflower", "a flower on the side of the hat; colour = its petals", top=_hatflower)


# ---------------------------------------------------------------- hair and face
def _plaits(P, G, over, c2):
    """two plaits from behind the ears, tied with ribbon; the one on the far side of a turned head is drawn behind it"""
    d, deg = G.d, (G.deg + 180) % 360 - 180
    c = d.get("hair_c", "#4a3326")
    lo, hi = sh(c, .60), sh(c, 1.35)
    t = G.st.get("t", 0)
    for sd in (-1, 1):
        v = math.radians(sd * 103 + deg)
        if (math.cos(v) > .05) != over:
            continue
        x0, w = PU.HEAD[0] * .96 * math.sin(v), .016 * math.sin(t * 2.1 + sd + d.get("seed", 1))
        out = math.sin(v) * .085
        n = 5
        for i in range(n):
            u = i / (n - 1)
            x, y, r = x0 + out * math.sin(u * 2.0) + w * u, -.095 - .245 * u, .064 - .014 * u
            b = rot(ring(0, 0, r, r * .74, 26, 2.2), sd * (.42 if i % 2 else -.42)) + [x, y]
            P.inked(b, c, .017, i)
            P.line(rot(PU.curve((-r * .6, r * .1), (0, r * .36), (r * .6, r * .1), 8), sd * (.42 if i % 2 else -.42)) + [x, y], .009, hi, .003, k=b)
            P.line(rot(PU.curve((-r * .5, -r * .3), (0, -r * .12), (r * .6, -r * .34), 8), sd * (.42 if i % 2 else -.42)) + [x, y], .008, lo, .003, k=b)
        q = np.array([[-.030, .02], [.030, .02], [.046, -.075], [.012, -.060], [-.010, -.085], [-.026, -.058], [-.046, -.070]]) + [x, y - .045]
        P.inked(q, c, .014, 3)
        bow(P, x, y - .040, .066, c2, 1.0, sd * .15)


def _bow(P, G, col):
    if not G.d.get("hat"):
        v = math.radians(24 + (G.deg + 180) % 360 - 180)          # a little to one side of the crown
        bow(P, PU.HEAD[0] * .62 * math.sin(v), PU.HEAD[1] * (1.08 + .02 * math.cos(v)), .125, col or "#d8243b", .80 + .20 * abs(math.cos(v)), -.20 * math.sin(v))


def _backhair(d, st, col):
    n = {"bowl": -.96, "bun": -.86}.get(d.get("hair"))
    return (d if n is None or "nape" in d else dict(d, nape=n)), st


def _thinmo(P, G, col):
    d, st = G.d, G.st
    c = col or d.get("hair_c", "#2c2430")
    y = (-.052 if d.get("hat") else -.036) + st.get("pitch", 0) * .06 + st.get("gy", 0) * .026 + .030 - .066
    x = st.get("gx", 0) * .014 + .006 * math.sin(G.seed)
    for sd in (-1, 1):
        P.line(spl([(x + sd * .008, y + .006), (x + sd * .040, y + .004), (x + sd * .086, y - .016)], 14), .022, mix(c, INK, .6), .009)


def _warmskin(P, G, col):
    skin = G.d.get("skin")
    if skin:
        for key, k in (("face_shade", .80), ("face_bounce", 1.02)):
            s = G.mark.get(key)
            if s:
                s["c"] = mix(s["c"], sh(skin, k), .72)


def _shadesup(d, st, col):
    return d, (st if "goggles" in st else dict(st, goggles=0))


add("plaits", "two plaits behind the ears with ribbon bows; colour = the ribbons", head_under=lambda P, G, col: _plaits(P, G, False, col or "#d8243b"), hair=lambda P, G, col: _plaits(P, G, True, col or "#d8243b"))
add("bow", "a big ribbon bow on the hair (not under a hat); colour = the ribbon", hair=_bow)
add("backhair", "seen from behind, bowl or bun hair covers the head down to the neck", before=_backhair)
add("thinmoustache", "a pencil line of a moustache; colour = the hair of it (left out: the hair colour)", face=_thinmo)
add("warmskin", "for a person with a \"skin\" colour: shade and ground light on the face keep the skin's own hue instead of going pale blue", head=_warmskin)
add("shadesup", "sunglasses or goggles (\"wear\") rest on the hair; they come down in a shot that gives the person \"goggles\": 0.99", before=_shadesup)


# ---------------------------------------------------------------- hands and feet
def _mittens(P, G, i, at, r, col):
    q = np.round(ring(at[0], at[1], r, r * .96, 24, 2.0, (.04, G.seed + i)), 4)      # the dark ball of the hand
    c0, r = q.mean(0), float(np.ptp(q[:, 0])) / 2
    col, gd = col or "#c8352b", np.asarray(G.sun, float)
    m = c0 + (q - c0) * .74
    P.fill(m, col)
    P.fill(m, sh(col, .62), fr=[float(c0[0] - gd[0] * r * .2), float(c0[1] - gd[1] * r * .2), float(r * .2), float(r * .8), 0., .55])
    P.fill(ring(c0[0] + gd[0] * r * .30, c0[1] + gd[1] * r * .30, r * .20, r * .16, 10), "#ffffff", a=.75)


def _boots(P, G, i, ank, toe, col):
    sg, col = (1 if toe >= 0 else -1), col or "#5a3a22"
    a0 = np.asarray(ank, float) + [-sg * .012, 0]
    B = np.array([(-.050, .070), (-.058, -.016), (.118, -.016), (.134, .004), (.128, .030), (.085, .052), (.040, .062), (.030, .085)]) * [sg, 1] + a0 + [0, -.002]
    B = spl(np.vstack([B, B[:1]]), 40)
    P.fill(grow(B, .011, 0, 0), INK)
    P.fill(B, col)
    P.fill(np.array([(-.058, -.016), (.118, -.016), (.134, .004), (-.056, .004)]) * [sg, 1] + a0 + [0, -.002], sh(col, .55))       # the sole
    P.line(np.array([(-.02, .058), (.05, .040), (.10, .022)]) * [sg, 1] + a0, .010, sh(col, 1.45), .006, a=.8)


add("mittens", "mittens over the hands; colour = the mittens", hand=_mittens)
add("boots", "boots with a sole on both feet; colour = the leather", foot=_boots)


# ---------------------------------------------------------------- how the body goes down and sits
def _kneel(d, st, col):
    """crouch 1.45 or more is one knee on the ground (the change starts at 1.25)"""
    k = PU._ease((st.get("crouch", 0) - 1.25) / .20)
    if k <= 0 or st.get("sit") or st.get("feet") or st.get("spin"):
        return d, st
    leg, so = PU.LEG * d.get("legs", 1), st.get("stance", 0)
    a, z = ((.105 + .24 * so, 0), (-.105 - .20 * so, 0)), ((.46 * leg, 0), (-.56 * leg, .012))
    st = dict(st, feet=[tuple(p + (q - p) * k for p, q in zip(m, n)) for m, n in zip(a, z)], knee=(1, 1), toe=(1, 1))
    st["crouch"] = st["crouch"] * (1 - k) + (.46 * leg / .26) * k   # the hips stay half a thigh above the ground
    return d, st


def _hem(P, G, col):
    """a long hem lies on the ground, it never sinks in"""
    if G.st.get("crouch", 0) > .15 and WR.skirt(G.d)[0] and not G.__dict__.get("hem_"):
        G.hem_ = True
        PU._map(P.o, lambda q: np.stack([np.asarray(q)[:, 0], np.maximum(np.asarray(q)[:, 1], -.022)], 1))


def _seated(d, st, col):
    return d, (dict(st, no_legs=True) if st.get("sit", 0) > .5 else st)


# ---------------------------------------------------------------- clothes of an old desert kingdom (use bare, pleats and clothbelt with outfit "tunic": its skirt becomes the kilt)
WAIST_ = .27


def _bare(C, col):
    """skin above the waist, with a chest and a navel"""
    col = col or "#e0b48a"
    u = np.linspace(-1.3, 1.3, 24)
    C.fill(np.vstack([np.stack([u, u * 0 + WAIST_], 1), np.stack([u[::-1], u * 0 + 1.2], 1)]), col, False)
    if C.front:
        dk = sh(col, .68)
        for sd in (-1, 1):
            C.line([(sd * .10, .70), (sd * .42, .61), (sd * .80, .73)], .013, dk)
        x, y = C.at(0, .40)
        C.P.fill(ring(x, y, .010, .013, 12), sh(col, .55), k=C.b)
        C.line([(-.40, .92), (0, .86), (.40, .92)], .009, dk)
    C.P.line(C.M0(np.stack([u, u * 0 + WAIST_], 1)), .012, INK, k=C.b)


def _pleats(C, col):
    """folds in the kilt and the flap that hangs in front"""
    dk, hang = sh(C.c, .74), C.hang
    for x in np.linspace(-1.05, 1.05, 9):
        C.P.line(C.M0([(x, WAIST_ - .05), (x * 1.04, -hang * .92)]), .005, dk, k=C.b)
    if C.front:
        q = C.M([(-.22, WAIST_ - .02), (.22, WAIST_ - .02), (.14, -hang * .86), (0, -hang * 1.0), (-.14, -hang * .86)])
        C.P.fill(grow(q, .009, 0, 0), INK, k=C.b)
        C.P.fill(q, sh(C.c, 1.08), k=C.b)
        C.P.line(C.M([(0, WAIST_ - .04), (0, -hang * .9)]), .005, dk, k=C.b)


def _clothbelt(C, col):
    """a cloth belt with a hanging end"""
    col, hang = col or "#c4302b", C.hang
    C.band(WAIST_ - .07, WAIST_ + .02, col)
    if C.front:
        q = C.M([(.20, WAIST_ - .05), (.36, WAIST_ - .05), (.38, -hang * .55), (.24, -hang * .62)])
        C.P.fill(grow(q, .008, 0, 0), INK, k=C.b)
        C.P.fill(q, col, k=C.b)
        C.P.line(C.M([(.26, -hang * .40), (.37, -hang * .36)]), .006, sh(col, 1.5), k=C.b)


def _beadcollar(C, col):
    """a broad collar of bead rings lying on the shoulders"""
    cols = (col or "#2f7fb8", "#e2b23c", "#c4442e", "#e2b23c")
    u = np.linspace(-1.25, 1.25, 30)
    deep, top, lo = (.15 if C.front else .03), 1.14, .80
    dip = lambda v: v - deep * (1 - np.minimum(1, u ** 2))
    C.fill(np.vstack([np.stack([u, dip(lo) - .014], 1), np.stack([u[::-1], u * 0 + top], 1)]), INK, False)
    for i, cc in enumerate(cols):
        C.fill(np.vstack([np.stack([u, dip(lo + (top - lo) * i / len(cols))], 1), np.stack([u[::-1], u * 0 + top], 1)]), cc, False)
    for x in np.linspace(-1.0, 1.0, 11):                           # hanging beads along the lower edge
        p = C.at(float(x), lo - deep * (1 - min(1, float(x) ** 2)) + .03, False)
        C.P.fill(ring(p[0], p[1], .008, .010, 8), "#fff3c8", k=C.b)


def _hembands(C, col):
    C.band(-C.hang + .10, -C.hang + .15, col or "#2f7fb8", False)
    C.band(-C.hang + .18, -C.hang + .20, "#e2b23c", False)


def _headstripes(P, G, first, col):
    """a striped headcloth with a gold band over the brow (hat scarf)"""
    if G.d.get("hat") != "scarf":
        return
    S, back = np.array(PU.HEAD), G.bview == "back"
    col = col or "#2a4fa0"
    for sd in (-1, 1):
        for i in range(5):
            y = .55 - i * .36
            P.line(spl(np.multiply([(sd * .86, y + .10), (sd * 1.02, y), (sd * 1.20, y + .06)], S), 8), .016, col)
    for i in range(5 if back else 0):
        y = .9 - i * .42
        P.line(spl(np.multiply([(-.95, y), (0, y - .08), (.95, y)], S), 12), .016, col)
    e = spl(np.multiply([(-1.08, .56), (-.55, .82), (0, .89), (.55, .82), (1.08, .56)], S), 40)
    P.line(e, .060, INK)
    P.line(e, .040, "#e2b23c")


add("headstripes", "on the hat scarf: stripes down both sides and a gold band over the brow, for a great lord; colour = the stripes", hat=_headstripes)
add("bare", "a bare chest above the waist (with outfit tunic: the skirt becomes a kilt); colour = the skin", clothes=_bare)
add("pleats", "fine folds and a front flap on a kilt", clothes=_pleats)
add("clothbelt", "a cloth belt with a hanging end; colour = the belt", clothes=_clothbelt)
add("beadcollar", "a broad collar of bead rings; colour = the outer ring", clothes=_beadcollar)
add("hembands", "two bands near the hem of a long robe; colour = the lower band", clothes=_hembands)


add("kneels", "crouch above 1.25 goes down on one knee (1.45 and more: the knee is on the ground); a long hem then lies on the ground", before=_kneel, over=_hem)
add("seated", "for a driver or rider: while \"sit\" is above 0.5 the legs are not drawn (they are behind the door or under the dashboard)", before=_seated)
for n_ in ("longcoat", "cutaway"):
    ITEMS[n_]["over"] = _hem


# ---------------------------------------------------------------- animals
def _mule(d, st, o, col):
    """on a horse: long ears and a pale muzzle instead of the white blaze and socks"""
    if d.get("kind") != "horse":
        return o
    c = d.get("body_c", "#a8623a")
    pale = mix(c, "#f3e6d0", .55)
    for s in o:
        if s["c"] == "#fbf3e2":
            s["c"] = sh(c, .82) if len(s["p"]) < 12 else mix(c, "#f3e6d0", .12)
        elif s["c"] == sh(c, .52):
            s["c"] = pale
    ears = []
    for i, s in enumerate(o):                                     # an ear is the only four-point shape near the top of the head
        p = np.asarray(s["p"], float)
        if len(p) == 4 and s["c"] != INK and p[:, 1].mean() > 1.98:
            m, tip = (p[0] + p[1]) / 2, (p[2] + p[3]) / 2
            ax = (tip - m) / np.hypot(*(tip - m))
            sx = np.array([ax[1], -ax[0]])
            L = lambda a, h: m + sx * a + ax * h
            q = np.vstack([spl([L(-.036, -.02), L(-.066, .13), L(-.044, .27), L(-.004, .35)], 14), spl([L(-.004, .35), L(.050, .26), L(.062, .12), L(.036, -.02)], 14)])
            o[i - 1] = dict(p=grow(q, PU.OUT * .75).round(4).tolist(), c=INK)
            o[i] = dict(p=q.round(4).tolist(), c=s["c"])
            ears.append((i, np.vstack([spl([L(-.012, .05), L(-.034, .16), L(-.012, .28)], 10), spl([L(-.012, .28), L(.030, .18), L(.022, .05)], 10)])))
    for i, q in reversed(ears):
        o.insert(i + 1, dict(p=q.round(4).tolist(), c=mix(c, "#e8b0a0", .45)))
    return o


add("mule", "on a horse (kind horse): long ears and a pale muzzle instead of the white blaze and socks", animal=_mule)
