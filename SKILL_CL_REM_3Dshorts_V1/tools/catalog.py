"""Lists everything the engine offers, read from the code itself, so the list is never out of date.

  python catalog.py                 prints the list (people, faces, poses, hand props, places, objects, effects with their settings, sounds, looks)
  python catalog.py worlds          every ready place in one line each, with its looks, settings and standing points
  python catalog.py things [WORD]   the building blocks of the bigger worlds (houses, trees, vehicles, snow, ice, water ...), with their settings
  python catalog.py moves [NAME]    the ready movements of people with their settings; with a NAME the whole explanation
  python catalog.py holds           everything a hand can hold, and where the hands go
  python catalog.py details         things painted onto a person's clothes and head ("detail" in cast.json)
  python catalog.py plans           helpers for a script that writes plan.json: cameras, driving, riding, towing
  python catalog.py places SHORT     the standing points and moving parts of your own places (places.py of the Short or its channel)
  python catalog.py surfaces PLACE  the surfaces of a ready place, biggest first: the names for "recolor" in the plan's setup
  python catalog.py people OUT.jpg  a picture of the built-in people, all faces and all poses
  python catalog.py clothes OUT.jpg a picture of every hat, outfit and small accessory
  python catalog.py cast CAST.json OUT.jpg   a picture of your own people, front, side and back
  python catalog.py short SHORT              the cast sheet of one Short -> SHORT/out/cast.jpg: every person in the plan,
                                             front, side and back, with their part in the story (plan setup "roles") and shot count
"""
import inspect
import re
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import land                                                      # noqa: E402
import rides                                                     # noqa: E402
import sails                                                     # noqa: E402
import wings                                                     # noqa: E402
import fx                                                        # noqa: E402
import looks                                                     # noqa: E402
import props                                                     # noqa: E402
import puppet                                                    # noqa: E402
import sets                                                      # noqa: E402
import tex                                                       # noqa: E402
import synth                                                     # noqa: E402
from cast import CAST                                            # noqa: E402
import compile as CM                                             # noqa: E402  (brings the held things and the painted details)
import actions                                                   # noqa: E402
import detail                                                    # noqa: E402
import holds                                                     # noqa: E402


def show():
    print("PEOPLE      ", ", ".join(CAST), "  (name~3 = a recoloured extra)")
    print("FACES       ", ", ".join(puppet.FACES))
    print("POSES       ", ", ".join(puppet.POSES), "  or [[x, y], [x, y]] for the right and left hand")
    print("HAND PROPS  ", ", ".join(puppet.PROPS))
    print("MOVEMENTS   ", ", ".join(actions.MOVES), "  (python catalog.py moves)")
    print("LOOKS       ", ", ".join(looks.LOOKS))
    print("SOUNDS      ", ", ".join(synth.SFX))
    print("MUSIC MOODS ", ", ".join(synth.MODES))
    print("\nEFFECTS")
    for k, f in fx.KINDS.items():
        print(f"  {k:10s} {' '.join((f.__doc__ or '').split())}")
        src = inspect.getsource(f)
        need = sorted(set(re.findall(r'q\["(\w+)"\]', src)) - {"t0", "t1"})
        opt = {}
        for n, d in re.findall(r'q\.get\("(\w+)",\s*([^)]*?)\)', src):
            opt.setdefault(n, d.strip())
        line = ("needs: " + ", ".join(need) + "   " if need else "") + "optional: " + ", ".join(f"{n}={d}" for n, d in opt.items() if n not in need and n not in ("seed",))
        print(f"  {'':10s} {line}")
    print("\nPLACES (standing points, moving parts)")
    tex.get = lambda folder, name, *a, **k: name + ".png"         # only the list is wanted, so nothing is painted
    tex.relief = lambda folder, name, *a: (name, name)
    for k in sets.BUILT:
        place(k, {})
    with tempfile.TemporaryDirectory() as t:                     # the shared materials every place can use by name
        Sx = sets.Scene("m", t)
        props.mats(Sx)
        land.mats(Sx)
        rides.mats(Sx)
    print("\nMATERIALS after P.mats(S), L.mats(S), V.mats(S):", ", ".join(sorted(Sx.mats)))
    print("\nOBJECTS for your own places")
    import rigs
    import machines
    import outdoors
    for m, what in ((props, "things, plants, street and harbour"), (rides, "cars, lorries, trains, track"), (wings, "aircraft"), (land, "houses, shops, roads, trees, rock"), (sails, "sailing ship"), (rigs, "rigs and drilling gear"), (machines, "machines, dials, engines"), (outdoors, "whole outdoor places and their pieces (_base starts your own)")):
        print(f"\n {m.__name__}.py: {what}")
        for n, f in inspect.getmembers(m, inspect.isfunction):
            if f.__module__ == m.__name__ and next(iter(inspect.signature(f).parameters), "") == "S" and not n.startswith("_"):
                print(f"  {n}{inspect.signature(f)}  {' '.join((f.__doc__ or '').split())}")


def index(what):
    """one list out of the light index files of the bigger worlds"""
    out = {}
    for m in looks.index():
        out.update(getattr(m, what, {}))
    return out


def lines(rows, w=None):
    import textwrap
    rows = list(rows)
    w = w or min(26, max(len(k) for k, _ in rows))
    for k, v in rows:
        t = textwrap.wrap(" ".join(str(v).split()), 150 - w) or [""]
        print(f"  {k:{w}s}  {t[0]}" if len(k) <= w else f"  {k}\n  {'':{w}s}  {t[0]}")
        for q in t[1:]:
            print(f"  {'':{w}s}  {q}")


def worlds():
    about = index("ABOUT")
    print("READY PLACES (\"set\" of a shot; settings go into the plan's \"setup\": {place: {...}}; look at one with peek.py)")
    lines((k, about.get(k) or (f.__doc__ or "")) for k, f in sorted(sets.BUILT.items()))


def moves(name=None):
    if name:
        if name not in actions.MOVES:
            raise SystemExit(f"no movement called {name}; there are: {', '.join(actions.MOVES)}")
        f = actions.MOVES[name]
        print(f"{name}: {f.text}\n  settings: {actions.usage(name)}\n" + (inspect.getdoc(getattr(f, 'fn', f)) or ""))
        return
    print('MOVEMENTS   on a person of a shot: "move": [{"do": NAME, "at": cue or seconds, settings ...}, ...]')
    lines((k, f"{f.text}   [{actions.usage(k)}]") for k, f in actions.MOVES.items())


def place(k, extra):
    with tempfile.TemporaryDirectory() as t:
        _, S = sets.build(k, t, t + "/tex", extra)
    print(f"  {k:10s} spots: " + ", ".join(f"{n} {tuple(round(v, 1) for v in q['at'])}" for n, q in S.spots.items()))
    print(f"  {'':10s} parts: " + ", ".join(f"{k} {tuple(round(float(v), 1) for v in q['at'])}" for k, q in S.nodes.items()))


def surfaces(name):
    """name, share of the place's surface and present colour of everything that "recolor" can change"""
    import numpy as np
    import kit
    hue = {}

    def get(folder, n, fn, *a, **k):
        c = [q for q in [*a, *k.values()] if isinstance(q, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", q)]
        hue[n + ".png"] = c[0] if c else "painted"
        return n + ".png"
    if name not in sets.BUILT:
        raise SystemExit(f"no ready place called {name}; there are: {', '.join(sorted(sets.BUILT))}")
    tex.get, tex.relief = get, lambda folder, n, *a: (n, n)
    S = kit.Scene(name, tempfile.mkdtemp())
    S.opt = {}
    sets.BUILT[name](S)
    area = {}

    def size(v, i):
        a, b, c = (v[i[:, j]] for j in (0, 1, 2))
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
    for (_, m, _), ms in S.parts.items():
        area[m] = area.get(m, 0) + sum(size(np.asarray(q.v, float), np.asarray(q.i)) for q in ms)
    for q in getattr(S, "inst", []):
        area[q["mat"]] = area.get(q["mat"], 0) + size(np.asarray(q["mesh"].v, float), np.asarray(q["mesh"].i)) * len(q["m"]) * .1
    print(f'SURFACES of {name}, biggest first   "setup": {{"{name}": {{"recolor": {{"NAME or NA*": "#hex"}}}}}}')
    for m in sorted(area, key=area.get, reverse=True):
        q = S.mats[m]
        if q["kind"] != "sky" and m != "ink":
            c = hue.get(q["tex"], "painted") if q["tex"] else q["color"]
            print(f"  {m:24s} {area[m]:9.0f} m2   {c}")


def picture(cells, out, cols=8, w=230, h=350):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    F = ImageFont.truetype(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "caption.ttf"), 17)
    rows = -(-len(cells) // cols)
    im = Image.new("RGB", (cols * w, rows * h), "#d9cfb9")
    d = ImageDraw.Draw(im)
    for i, (name, des, st) in enumerate(cells):
        sh = puppet.draw(des, dict(t=1.0, **st))
        a = puppet.raster(sh, [-.86, -.06, .86, 2.36], 130, 3)
        x, y = i % cols * w, i // cols * h
        q = Image.fromarray(np.asarray(a))
        im.paste(q, (x + 2, y + 6), q)
        d.text((x + w / 2, y + h - 16), name, font=F, fill="#2a1b2c", anchor="mm")
    im.save(out, quality=92)
    print(out)


if __name__ == "__main__":
    A = sys.argv[1:]
    st = lambda face="calm", pose="rest", **k: dict(face=puppet.face(face), hands=puppet.POSES[pose], **k)
    if not A:
        show()
    elif A[0] == "worlds":
        worlds()
    elif A[0] == "things":
        T_ = {k: v for k, v in index("THINGS").items() if len(A) < 2 or A[1].lower() in (k + v).lower()}
        if not T_:
            raise SystemExit(f"nothing with '{A[1]}' in the building blocks; the older ones are in the plain `catalog.py`")
        print("BUILDING BLOCKS for your own places (import the module, call its mats(S) first)")
        for k, v in T_.items():
            print(f"  {k}\n      {v}")
    elif A[0] == "moves":
        moves(*A[1:2])
    elif A[0] == "holds":
        print('HELD THINGS   "prop": NAME on a person or in a movement; "a+b" = one in each hand')
        lines(holds.ABOUT.items())
        rest = [k for k in {**puppet.PROPS, **puppet.TOOLS} if k not in holds.ABOUT]
        print("  the older ones:", ", ".join(rest))
        print("  places for two hands:", ", ".join(holds.POSES))
    elif A[0] == "details":
        print(detail.usage())
    elif A[0] == "plans":
        import plans
        print(plans.__doc__)
    elif A[0] == "places":                                         # python catalog.py places SHORT: the spots and moving parts of your own places
        import compile as Cm
        tex.get = lambda folder, name, *a, **k: name + ".png"
        tex.relief = lambda folder, name, *a: (name, name)
        S_ = os.path.abspath(A[1])
        own = {}
        home = Cm.channel(S_)
        for f in ([home] if home else []) + [S_]:
            own.update(Cm.extras(f))
        if not own:
            raise SystemExit("no places.py with PLACES found for this Short or its channel")
        for k in own:
            place(k, own)
    elif A[0] == "surfaces":
        surfaces(A[1] if len(A) > 1 else "")
    elif A[0] == "people":
        B = CAST["docker2"]
        C = [(k, v, st()) for k, v in CAST.items()] + [(f"face: {k}", CAST["master"] if i % 2 else B, st(k)) for i, k in enumerate(puppet.FACES)] + [(f"pose: {k}", CAST["inventor"], st(pose=k)) for k in puppet.POSES]
        C += [(f"holds: {k}", CAST["clerk"], st(pose="offer", prop=k)) for k in puppet.PROPS]
        picture(C, A[1])
    elif A[0] == "clothes":
        import wardrobe
        b = dict(seed=5, hair="short", hair_c="#6b3a24", outfit="plain", body_c="#3f86b5", body_c2="#fff6e6")
        C = [(f"hat: {k}", {**b, "hat": k}, st()) for k in wardrobe.HATS] + [(f"outfit: {k}", {**b, "outfit": k}, st()) for k in wardrobe.OUTFITS]
        C += [(f"wear: {k}", {**b, "wear": [k]}, st()) for k in wardrobe.WEAR_BODY + wardrobe.WEAR_HEAD]
        picture(C, A[1])
    elif A[0] == "cast":
        import json
        D = {**CAST, **json.load(open(A[1], encoding="utf8"))}
        own = json.load(open(A[1], encoding="utf8"))
        if not own:
            raise SystemExit(A[1] + " has nobody in it yet; see references/people.md")
        C = []
        for k in own:
            C += [(k, D[k], st()), (k + " side", D[k], st("smug", "point", yaw=.8, gx=.8)), (k + " back", D[k], st(view="back")), (k + " shout", D[k], st("shout", "up"))]
        picture(C, A[2])
    elif A[0] == "short":
        import compile as K
        S = K.load_short(os.path.abspath(A[1]))
        roles = S["plan"].get("setup", {}).get("roles", {})
        seen = {}
        for sh in S["plan"]["shots"]:
            for c in sh.get("cast", []):
                if c.get("who"):
                    seen.setdefault(c["who"], set()).add(sh.get("id"))
        if not seen:
            raise SystemExit("this plan has nobody in it yet")
        main_ = sorted((w for w in seen if "~" not in w), key=lambda w: -len(seen[w]))
        extra = sorted(w for w in seen if "~" in w)
        C = []
        for w in main_:
            d = K.design(w, S["cast"])
            tag = f"{roles.get(w, w)} ({len(seen[w])} shots)"
            C += [(tag, d, st()), ("side", d, st("smug", "point", yaw=.8, gx=.8)), ("back", d, st(view="back")), ("speaking", d, st("shout", "up"))]
        C += [(f"extra {w} ({len(seen[w])})", K.design(w, S["cast"]), st()) for w in extra]
        os.makedirs(A[1] + "/out", exist_ok=True)
        picture(C, A[2] if len(A) > 2 else A[1] + "/out/cast.jpg", cols=4 if len(C) <= 24 else 8)
    else:
        raise SystemExit(__doc__)
