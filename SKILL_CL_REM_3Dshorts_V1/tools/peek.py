"""Quick look at a place without a plan: builds it and draws a few camera views with the real engine.

  python peek.py PLACE out.jpg --view "x,y,z, tx,ty,tz, fov" [--view ...] [--look day] [--file my/places.py]
                 [--hide a,b] [--node "gate:r=0,70,0;p=1,0,2;s=.4"] [--paint grass=#c9a94a] [--man "x,z"] [--t 1.5] [--opt '{"season":"autumn"}'] [--w 540]

PLACE is a built-in place (python catalog.py lists them) or one of PLACES in the file given with --file.
A view is the camera's position, the point it looks at and its angle (34 is the usual lens). Each view is one picture; they are laid side by side.
--man puts a red figure as tall as a person at x, z (on the ground of the place), so sizes can be judged.  --node moves, turns (degrees) or scales a moving part.
The built place is kept in a folder `.peek` next to the picture, so a second look at an unchanged place takes seconds.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import numpy as np                                               # noqa: E402
import compile as C                                              # noqa: E402
import fx as FX                                                  # noqa: E402
import looks as LK                                               # noqa: E402
import render as RN                                              # noqa: E402
import sets as ST                                                # noqa: E402
import tex as T                                                  # noqa: E402


def job(place, base, views, look="day", hide=(), nodes=None, mat=None, t=0.0, opt=None, men=(), extra=None, own=(), blur=0.0):
    """builds the place and writes a job folder; returns (folder, info, place)"""
    out = f"{base}/{place}"
    for d in ("/scene", "/spr", "/tex"):
        os.makedirs(out + d, exist_ok=True)
    if look not in LK.LOOKS:
        raise SystemExit(f"no look called {look}; there are: {', '.join(LK.LOOKS)}")
    if place not in ST.BUILT and place not in (extra or {}):
        raise SystemExit(f"no place called {place}; there are: {', '.join(sorted({**ST.BUILT, **(extra or {})}))}")
    info, S = ST.kept(place, out + "/scene", out + "/tex", extra, opt, base + "/places", list(own), want={look})
    if "sky_" + look not in S.mats:
        raise SystemExit(f"place '{place}' has no '{look}' sky")
    T.get(out + "/tex", "blob", T.blob)
    shutil.copy(os.path.join(HERE, "..", "assets", "bangers.woff2"), out + "/caption.woff2")
    land = C.landing(S)
    fxs, blob = [], []
    for x, z in men:                                              # a red figure: 1.3 m of body and a head, 1.75 m in all
        y = float(land(x, z)) if land else 0.0
        p = [(x, y + .16 + .22 * i, z, .15, 0) for i in range(6)] + [(x, y + 1.50, z, .25, 0)]
        g = FX.grp(None, "ball", "#e8452c", True, .25, 1.0)
        g.pop("pts")
        a = np.asarray(p, "<f4")
        g.update(n=len(a), off=sum(len(b) for b in blob) // 4)
        blob.append(a.tobytes())
        fxs.append(g)
    open(out + "/fx.bin", "wb").write(b"".join(blob) or b"\0" * 20)
    v = LK.LOOKS[look]
    v["grade"].setdefault("lift", .09)
    v.setdefault("rays", .5)
    L = {look: {**v, "sundir": [round(q, 5) for q in LK.sun_dir(v)], "bounce": C._mix(v["shade"], "#d8a878", .45), "lamps": LK.LAMPS.get(look, 0)}}
    N = {}
    for k, q in (nodes or {}).items():
        if k not in S.nodes:
            raise SystemExit(f"'{place}' has no moving part called '{k}' (it has: {', '.join(S.nodes)})")
        b = S.nodes[k]
        N[k] = [*q.get("p", b["at"]), *q.get("r", b["rot"]), *([q["s"]] * 3 if isinstance(q.get("s"), (int, float)) else q.get("s", b.get("scale", [1, 1, 1])))]
    plates = []
    for q in views:
        if len(q) != 7:
            raise SystemExit('a view needs seven numbers: "x,y,z, tx,ty,tz, fov"')
        d = sum((a - b) ** 2 for a, b in zip(q[:3], q[3:6])) ** .5
        lights = [[*k["at"], k["color"], k["k"], k["range"]] for k in (getattr(S, "lamps", None) or []) if look in k["looks"]][:6]
        plates.append(dict(set=place, look=look, cam=[*q, 0], nodes=N, mat=mat or {}, hide=list(hide), figs=[], fx=fxs, t=t, lights=lights, focus=d, blur=blur, glare=LK.glare(LK.LOOKS[look], q[:3], q[3:6])))
    C.dump(dict(style=LK.STYLE, fps=30, w=1080, h=1920, sets=[place], looks=L, plates=plates, frames=[dict(p=[[k, 1]], cap="") for k in range(len(plates))],
                caption=dict(size=72, baseline=1290, ascent=.9, outline=6), shots=[], only=list(range(len(plates)))), out + "/job.json")
    return out, info, S


def draw(folder, dest, w=540, gl="angle"):
    """draws every frame of a job folder and lays them side by side"""
    from PIL import Image
    tmp = folder + "/stills"
    shutil.rmtree(tmp, ignore_errors=True)
    RN.node(["render", "src/index.jsx", "short", tmp, "--sequence", "--image-format=jpeg", "--jpeg-quality=95", "--public-dir=" + folder, *RN.opts(gl, 1)])
    ims = [Image.open(f).convert("RGB") for f in sorted(glob.glob(tmp + "/*.jp*g"))]
    h, n = int(w * 16 / 9), len(ims)
    cols = n if n <= 4 else 4
    sheet = Image.new("RGB", (cols * w + (cols - 1) * 6, -(-n // cols) * (h + 6) - 6), "#101010")
    for i, im in enumerate(ims):
        sheet.paste(im.resize((w, h), Image.LANCZOS), (i % cols * (w + 6), i // cols * (h + 6)))
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    sheet.save(dest, quality=92)


def nums(s):
    return [float(q) for q in s.replace(" ", "").split(",")]


def main():
    A = argparse.ArgumentParser()
    A.add_argument("place")
    A.add_argument("out")
    A.add_argument("--view", action="append", required=True)
    A.add_argument("--look", default="day")
    A.add_argument("--file", help="a places.py with PLACES = {name: function(S)}")
    A.add_argument("--hide", default="")
    A.add_argument("--node", action="append", default=[])
    A.add_argument("--paint", action="append", default=[], help="material=#hex")
    A.add_argument("--man", action="append", default=[])
    A.add_argument("--t", type=float, default=0)
    A.add_argument("--opt", default="{}")
    A.add_argument("--w", type=int, default=540)
    A.add_argument("--gl", default="angle")
    a = A.parse_args()
    t0 = time.time()
    extra, own = None, []
    if a.file:
        f = os.path.abspath(a.file)
        own = [os.path.dirname(f)]
        sys.path.insert(0, own[0])
        sp = importlib.util.spec_from_file_location("pk_" + hashlib.md5(f.encode()).hexdigest()[:6], f)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        extra = m.PLACES
    nodes = {}
    for q in a.node:
        k, v = q.split(":")
        nodes[k] = {}
        for e in v.split(";"):
            c, x = e.split("=")
            x = nums(x)
            nodes[k][c] = x[0] if c == "s" and len(x) == 1 else x
    base = os.path.join(os.path.dirname(os.path.abspath(a.out)), ".peek")
    f, info, S = job(a.place, base, [nums(q) for q in a.view], a.look, [q for q in a.hide.split(",") if q], nodes, dict(q.split("=") for q in a.paint), a.t, json.loads(a.opt),
                     [nums(q) for q in a.man], extra, own)
    t1 = time.time()
    draw(f, a.out, a.w, a.gl)
    print(f"{a.out}: {info['parts']} parts" + (f", {info['triangles']:,} triangles" if info["triangles"] else " (kept from an earlier look)") + f"; built in {t1 - t0:.0f} s, drawn in {time.time() - t1:.0f} s")
    print("moving parts:", ", ".join(S.nodes) or "none")
    print("standing points:", ", ".join(f"{k} {[round(v, 2) for v in q['at']]}" for k, q in S.spots.items()) or "none")


if __name__ == "__main__":
    main()
