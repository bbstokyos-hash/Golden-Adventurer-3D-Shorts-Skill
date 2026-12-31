"""Contact sheets of a finished (or half finished) film, to look for faults that no measurement finds.

  python review.py SHORT                  the whole film, 5 pictures a second, 24 on a sheet -> SHORT/out/review/film_01.jpg ...
  python review.py SHORT --shot s07       every single frame of a shot, larger -> review/s07_1.jpg ...   (--every 2 = every second frame)
  python review.py SHORT --at 12.4 13.6   every frame between two times
  python review.py SHORT --seams          the 3 last and 3 first frames of every join -> review/seams_1.jpg ...
  python review.py SHORT --before         after a redraw: what changed, old film left, new film right -> review/before_1.jpg ...
  --zoom 40,30,35   only a part of the picture: left edge, top edge, width in %, for hands and faces
  --film FILE       another file than out/final.mp4 or out/picture.mp4 (for example a clip)

HOW TO REVIEW. A film that passed check_plan.py, motion.py and qa.py can still hold a dozen clear faults. What finds them:
 1. Look at ALL sheets of the film, then at every frame (--shot) of each shot with a hand on a thing, a vehicle, something that breaks, or a camera flight.
 2. Ask the same questions of every picture: Is every hand on the thing it works with? Do both feet stand on the ground, and stay there? Does each elbow stay on its side?
    Does anybody or anything pop up, vanish or change colour from one frame to the next? Does a moving vehicle have a driver, and does it drive through something?
    Is the thing the sentence names fully in the picture at its word? Does anything cover a face or a mouth? Does somebody stand still at the edge?
 3. Write down time, shot and fault. Then look at the frames again with the aim to disprove each fault, and repair only what is left.
 4. After a repair look at the changed shots again (--before): moving a camera or a hand shows new faults. Two or three rounds are normal. Stop when only trifles are left
    that nobody sees at full speed.
 Whoever made the film sees what they meant. If helpers are available, give the sheets to one who does not know the plan; otherwise begin with the last shot and go backwards.
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
FONT = os.path.join(HERE, "..", "assets", "caption.ttf")
FPS = 30


def frames(film, a=0, b=None, every=1, w=360, zoom=None):
    """pictures of a film from frame a to b (b not included): yields (frame number, picture)"""
    vf = f"select='between(n,{a},{(b or 10 ** 9) - 1})*not(mod(n-{a},{every}))'"
    if zoom:
        x, y, q = zoom
        vf += f",crop=iw*{q / 100:.4f}:ih*{min(q, 100 - y) / 100:.4f}:iw*{x / 100:.4f}:ih*{y / 100:.4f}"
        h = int(round(w * 16 / 9 * min(q, 100 - y) / q / 2)) * 2
    else:
        h = int(round(w * 16 / 9 / 2)) * 2
    vf += f",scale={w}:{h}:flags=area"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", film, "-an", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    k = a
    while True:
        q = p.stdout.read(w * h * 3)
        if len(q) < w * h * 3:
            break
        yield k, Image.fromarray(np.frombuffer(q, np.uint8).reshape(h, w, 3))
        k += every
    p.wait()


def sheets(cells, out, cols, rows, log=print):
    """cells = [(label, second line, picture)] on as many sheets as needed"""
    if not cells:
        return []
    f, g = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 13)
    w, h = cells[0][2].size
    n, made = cols * rows, []
    for i in range(0, len(cells), n):
        C = cells[i:i + n]
        im = Image.new("RGB", (cols * (w + 6) + 6, -(-len(C) // cols) * (h + 42) + 6), "#f3efe6")
        d = ImageDraw.Draw(im)
        for j, (a, b, q) in enumerate(C):
            x, y = 6 + j % cols * (w + 6), 6 + j // cols * (h + 42)
            im.paste(q, (x, y))
            d.text((x, y + h + 2), a, font=f, fill="#1d1320")
            d.text((x, y + h + 22), b[:int(w / 7)], font=g, fill="#66546c")
        p = f"{out}_{i // n + 1:02d}.jpg"
        im.save(p, quality=90)
        made.append(p)
        log(p)
    return made


def main():
    A = argparse.ArgumentParser()
    A.add_argument("short")
    A.add_argument("--shot", nargs="+", default=[])
    A.add_argument("--at", nargs=2, type=float)
    A.add_argument("--seams", action="store_true")
    A.add_argument("--before", action="store_true")
    A.add_argument("--every", type=int)
    A.add_argument("--zoom")
    A.add_argument("--film")
    a = A.parse_args()
    import compile as C
    S = os.path.abspath(a.short).replace("\\", "/")
    clock, shots, end = C.timeline(C.load_short(S))
    film = a.film or next((f for f in (S + "/out/final.mp4", S + "/out/picture.mp4") if os.path.exists(f)), None)
    if a.before or (film and film.endswith("final.mp4") and os.path.exists(S + "/out/picture.mp4") and os.path.getmtime(S + "/out/picture.mp4") > os.path.getmtime(film)):
        film = a.film or S + "/out/picture.mp4"                    # a newer picture without sound yet
    if not film or not os.path.exists(film):
        raise SystemExit("no film yet: run render.py first")
    O = S + "/out/review"
    os.makedirs(O, exist_ok=True)
    zoom = [float(q) for q in a.zoom.split(",")] if a.zoom else None
    first = [int(s["t0"] * FPS + .999) for s in shots] + [int(end * FPS + .999)]

    def label(f):
        i = max(j for j in range(len(shots)) if first[j] <= f) if f >= first[0] else 0
        t = f / FPS
        said = " ".join(q["w"] for q in clock.words if q["s"] <= t + .12 and q["e"] >= t - .12)
        return f"{shots[i]['id']}  {t:.2f}s  #{f}", said
    clear = lambda name: [os.remove(q) for q in glob.glob(f"{O}/{name}_[0-9][0-9].jpg")]
    if a.before:
        old = S + "/out/picture_before.mp4"
        if not os.path.exists(old):
            raise SystemExit("there is no film from before (render.py keeps one when it redraws)")
        import guard
        x, y = guard.thumbs(old), guard.thumbs(film)
        n = min(len(x), len(y))
        d = np.abs(x[:n] - y[:n]).reshape(n, -1).max(1)
        ch = [int(i) for i in np.flatnonzero(d > 14)]
        print(f"{len(ch)} of {n} frames look different" + (f"; the films are {len(x)} and {len(y)} frames long" if len(x) != len(y) else ""))
        keep = ch[::max(1, a.every or len(ch) // 48 or 1)]
        if keep:
            P = {f: q for f, q in frames(old, keep[0], keep[-1] + 1, 1, 260, zoom) if f in set(keep)}
            Q = {f: q for f, q in frames(film, keep[0], keep[-1] + 1, 1, 260, zoom) if f in set(keep)}
            cells = []
            for f in keep:
                im = Image.new("RGB", (P[f].width * 2 + 4, P[f].height), "#d43b2a")
                im.paste(P[f], (0, 0))
                im.paste(Q[f], (P[f].width + 4, 0))
                cells.append((label(f)[0] + "  before | now", label(f)[1], im))
            clear("before")
            sheets(cells, O + "/before", 4, 3)
        return
    if a.seams:
        cells = []
        want = {f: i for i in range(1, len(shots)) for f in range(first[i] - 3, first[i] + 3)}
        for f, q in frames(film, 0, None, 1, 260, zoom):
            if f in want:
                cells.append((label(f)[0], f"{shots[want[f] - 1]['id']} > {shots[want[f]]['id']}  {shots[want[f]]['in']}", q))
        clear("seams")
        sheets(cells, O + "/seams", 6, 4)
        return
    todo = []
    for s in a.shot:
        i = next((j for j, q in enumerate(shots) if q["id"] == s), None)
        if i is None:
            raise SystemExit(f"no shot called {s}")
        todo.append((s, first[i], first[i + 1]))
    if a.at:
        todo.append((f"t{a.at[0]:05.2f}", int(a.at[0] * FPS), int(a.at[1] * FPS) + 1))
    for name, x, y in todo:
        clear(name)
        sheets([(*label(f), q) for f, q in frames(film, x, y, a.every or 1, 360, zoom)], f"{O}/{name}", 6, 3)
    if not todo:
        clear("film")
        sheets([(*label(f), q) for f, q in frames(film, 0, None, a.every or 6, 300, zoom)], O + "/film", 8, 3)


if __name__ == "__main__":
    main()
