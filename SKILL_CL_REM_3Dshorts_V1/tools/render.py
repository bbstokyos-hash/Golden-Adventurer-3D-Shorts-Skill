"""Draws a Short with Remotion + three.js.

  python render.py SHORT --stills            one picture from every shot, plus storyboard.jpg (about a minute)
  python render.py SHORT --stills 2.5 14     pictures at these seconds
  python render.py SHORT --hook              only the first 10 s, with voice, music and effects -> SHORT/out/hook.mp4 (--hook 12 for more)
                                             the full render later reuses these parts, so nothing is drawn twice
  python render.py SHORT --clip s07          one shot as a moving clip with sound -> SHORT/out/clip_s07.mp4; also --clip s07 s09 (from the first to the last),
                                             --clip 12.4 15 (seconds). Look at a movement this way before the full render: a still cannot show it
  python render.py SHORT                     the whole video without sound -> SHORT/out/picture.mp4

The full render is made in parts. If it is stopped, run the same command again and finished parts are kept.
After a change in the plan run the same command again: only the frames whose picture changed are drawn, everything else is taken from the finished
film (the film before the change stays as out/picture_before.mp4, for `review.py --before`). --fresh draws everything new.
Every frame waits until its picture is fully drawn; afterwards each part is decoded and counted before it is accepted.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
ENGINE = os.path.join(ROOT, "engine")
PART = 240


def node(args, soft=False):
    exe = shutil.which("node")
    cli = os.path.join(ENGINE, "node_modules", "@remotion", "cli", "remotion-cli.js")
    if not os.path.exists(cli):
        raise SystemExit("the engine is not installed yet: run python tools/setup.py")
    r = subprocess.run([exe, cli, *args], cwd=ENGINE, capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode and soft and any(q in r.stdout + r.stderr for q in ("GRAPHICS MEMORY LOST", "TimeoutError", "timeout ")):
        return None
    if r.returncode:
        raise SystemExit("render failed:\n" + (r.stdout + r.stderr)[-2500:])
    return r.stdout


def frames_in(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", p], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split("\n")[0])
    except ValueError:
        return 0


def opts(gl, tabs):
    return [f"--gl={gl}", f"--concurrency={tabs}", "--log=error", "--timeout=240000"]


def recipes(job):
    """what each frame is made of, as one short code per frame, and the names of the shared things (looks, engine): equal codes = equal pictures"""
    J = json.load(open(job + "/job.json", encoding="utf8"))
    F = open(job + "/fx.bin", "rb").read()
    md = lambda b: hashlib.md5(b).hexdigest()
    seen, place = {}, {}

    def pic(f):
        if f not in seen:
            seen[f] = md(open(f"{job}/tex/{f}", "rb").read()) if os.path.exists(f"{job}/tex/{f}") else ""
        return seen[f]
    for k in J["sets"]:                                            # a place = its shapes, its colours and every picture it uses
        t = open(f"{job}/scene/{k}.json", encoding="utf8").read()
        place[k] = md((t + "".join(pic(f) for f in sorted(set(re.findall(r'"([^"/\\\\]+\.png)"', t))))).encode() + open(f"{job}/scene/{k}.bin", "rb").read())
    looks = {k: md(json.dumps(v, sort_keys=True).encode()) for k, v in J["looks"].items()}
    H = []
    for p in J["plates"]:
        p = json.loads(json.dumps(p))
        for f in p["fx"]:
            o = f.pop("off")
            f["data"] = md(F[o * 4:(o + f["n"] * 5) * 4])
        H.append(md(json.dumps([p, place[p["set"]], looks.get(p["look"])], sort_keys=True).encode()))
    head = {k: J[k] for k in ("style", "fps", "w", "h", "caption")}
    engine = [md(open(f, "rb").read()) for f in sorted(glob.glob(ENGINE + "/src/*"))]
    return dict(shared=md(json.dumps([head, engine], sort_keys=True).encode()), frames=[md(json.dumps([[(H[i], w) for i, w in f["p"]], f["cap"]]).encode()) for f in J["frames"]])


def draw(a, bundle, p, k, e, crf=12):
    """frames k to e of the job as one piece of film; every piece is decoded, counted and looked through for stray pictures"""
    import guard
    for attempt in (1, 2, 3):
        ok = node(["render", bundle, "short", p, f"--frames={k}-{e - 1}", "--muted", "--codec=h264", f"--crf={crf}", "--x264-preset=fast", "--color-space=bt709",
                   "--image-format=jpeg", "--jpeg-quality=96", *opts(a.gl, a.tabs)], soft=a.tabs > 1)
        if ok is None:
            a.tabs = 1
            print(f"frames {k}-{e}: the graphics chip was too busy, going on with one browser tab", flush=True)
            continue
        bad = [k + q for q in guard.jumps(guard.thumbs(p))]
        if frames_in(p) == e - k and not bad:
            return
        print(f"frames {k}-{e} had stray or missing pictures {bad[:8]}, drawing them again", flush=True)
        os.replace(p, p + ".bad")
    raise SystemExit(f"frames {k}-{e} failed the frame check; stopped")


def bundled(folder, job):
    b = folder + "/bundle"
    if not os.path.exists(b + "/done"):
        node(["bundle", "src/index.jsx", "--out-dir=" + b, "--public-dir=" + job, "--log=error"])
        open(b + "/done", "w").write("ok")
    return b


def runs(diff, k, e, near=8):
    """changed frames as a few stretches [from, to): neighbours are joined, one frame more on both sides"""
    out = []
    for f in diff:
        if out and f <= out[-1][1] + near:
            out[-1][1] = f + 1
        else:
            out.append([f, f + 1])
    return [(max(k, x - 1), min(e, y + 1)) for x, y in out]


def renew(a, bundle, old, p, k, e, diff):
    """a part of which only some frames changed: those are drawn, the others come out of the finished part"""
    R = runs(diff, k, e)
    ins, fl, order, at = ["-i", old], [], "", k
    for i, (x, y) in enumerate(R):
        q = f"{p[:-4]}_{x:05d}.piece.mp4"
        if not (os.path.exists(q) and frames_in(q) == y - x):
            draw(a, bundle, q, x, y, crf=8)
        ins += ["-i", q]
        if x > at:
            fl.append(f"[0:v]trim=start_frame={at - k}:end_frame={x - k},setpts=PTS-STARTPTS[o{i}]")
            order += f"[o{i}]"
        fl.append(f"[{i + 1}:v]setpts=PTS-STARTPTS[n{i}]")
        order += f"[n{i}]"
        at = y
    if at < e:
        fl.append(f"[0:v]trim=start_frame={at - k}:end_frame={e - k},setpts=PTS-STARTPTS[z]")
        order += "[z]"
    fl.append(f"{order}concat=n={order.count('[')}:v=1:a=0,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(fl), "-map", "[v]", "-r", "30", "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-video_track_timescale", "90000",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", p], check=True)
    if frames_in(p) != e - k:
        raise SystemExit(f"{p} has {frames_in(p)} frames, expected {e - k}")
    for q in glob.glob(p[:-4] + "_*.piece.mp4"):
        os.remove(q)
    return sum(y - x for x, y in R)


def main():
    A = argparse.ArgumentParser()
    A.add_argument("short")
    A.add_argument("--stills", nargs="*", type=float)
    A.add_argument("--gl", default="angle", help="angle (graphics chip) or swangle (no graphics chip, about 4 times slower)")
    A.add_argument("--tabs", type=int, default=2)
    A.add_argument("--hook", nargs="?", const=10.0, type=float, help="draw only the opening seconds, with sound, for a first look")
    A.add_argument("--clip", nargs="+", help="one shot (s07), shots from-to (s07 s09) or seconds (12.4 15) as a moving clip with sound")
    A.add_argument("--fresh", action="store_true", help="draw every frame new")
    a = A.parse_args()
    import compile as C
    S = os.path.abspath(a.short).replace("\\", "/")
    t0 = time.time()
    if a.stills is not None:
        clock, shots, _ = C.timeline(C.load_short(S))
        fr = [int(s * 30) for s in a.stills] or [int((s["t0"] + (s["t1"] - s["t0"]) * .6) * 30) for s in shots]
        job = C.compile_short(S, fr)
        tmp = S + "/out/stills"
        shutil.rmtree(tmp, ignore_errors=True)
        node(["render", "src/index.jsx", "short", tmp, "--sequence", "--image-format=jpeg", "--jpeg-quality=94", "--public-dir=" + job, *opts(a.gl, 1)])
        for k, f in enumerate(sorted(glob.glob(tmp + "/*.jp*g"))):
            os.replace(f, f"{tmp}/{k + 1:02d}_{fr[k] / 30:05.2f}s.jpg")
        import board
        print(board.sheet(S, fr), f"{time.time() - t0:.0f} s")
        return
    if a.clip:
        return clip(S, a, t0)
    job = C.compile_short(S)
    now = recipes(job)
    n = len(now["frames"])
    parts = f"{S}/out/parts_{hashlib.md5(json.dumps(now).encode()).hexdigest()[:10]}"
    olds = sorted((q.replace("\\", "/") for q in glob.glob(S + "/out/parts_*") if os.path.abspath(q) != os.path.abspath(parts)), key=os.path.getmtime)
    before, src = None, None
    if not a.fresh:                                               # the newest earlier render that has something to give
        for q in reversed(olds):
            if os.path.exists(q + "/recipe.json"):
                before = json.load(open(q + "/recipe.json"))
                src = q
                break
        if before and before["shared"] != now["shared"]:
            before = None
    os.makedirs(parts, exist_ok=True)
    json.dump(now, open(parts + "/recipe.json", "w"))
    files, drawn, bundle = [], 0, None
    for k in range(0, n, PART):
        if a.hook and k >= a.hook * 30:
            break
        e = min(n, k + PART)
        p = f"{parts}/{k:05d}.mp4"
        files.append(p)
        if os.path.exists(p) and frames_in(p) == e - k:
            continue
        old = f"{src}/{k:05d}.mp4"
        diff = [f for f in range(k, e) if f >= len(before["frames"]) or before["frames"][f] != now["frames"][f]] if before and os.path.exists(old) and frames_in(old) == e - k else None
        if diff == []:
            shutil.copyfile(old, p)
            continue
        t = time.time()
        bundle = bundle or bundled(parts, job)
        tmp = p[:-4] + ".new.mp4"
        if diff is not None and len(diff) < .7 * (e - k):
            m = renew(a, bundle, old, p, k, e, diff)
        else:
            draw(a, bundle, tmp, k, e)
            os.replace(tmp, p)
            m = e - k
        drawn += m
        print(f"frames {k}-{e} of {n}: {m} drawn, {(time.time() - t) / m:.2f} s a frame", flush=True)
    if a.hook:
        return hook(S, files, a.hook, t0)
    open(parts + "/list.txt", "w").write("".join(f"file '{os.path.basename(f)}'\n" for f in files))
    out = S + "/out/picture.mp4"
    new = S + "/out/picture_new.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", parts + "/list.txt", "-c", "copy", new], check=True)
    got = frames_in(new)
    if got != n:
        raise SystemExit(f"{new} has {got} frames, expected {n}")
    if os.path.exists(out) and drawn:
        os.replace(out, S + "/out/picture_before.mp4")
    os.replace(new, out)
    for q in olds:                                                # only now is the earlier render of no more use
        shutil.rmtree(q, ignore_errors=True)
    json.dump(dict(engine="Remotion + three.js", seconds=round(time.time() - t0), frames=n, drawn=drawn), open(S + "/out/render_time.json", "w"))
    print(f"{out}: {n} frames, {drawn} of them drawn now, {(time.time() - t0) / 60:.1f} minutes")


def clip(S, a, t0):
    """a few seconds of the film, moving and with sound, without touching the finished render"""
    import compile as C
    _, shots, end = C.timeline(C.load_short(S))
    ids = {s["id"]: s for s in shots}
    if a.clip[0] in ids:
        bad = [q for q in a.clip if q not in ids]
        if bad:
            raise SystemExit(f"no shot called {', '.join(bad)}")
        x, y = ids[a.clip[0]]["t0"], ids[a.clip[-1]]["t1"]
        name = "_".join(dict.fromkeys((a.clip[0], a.clip[-1])))
    else:
        try:
            x, y = float(a.clip[0]), float(a.clip[1])
        except (ValueError, IndexError):
            raise SystemExit(f"--clip takes a shot ({', '.join(list(ids)[:3])} ...), two shots, or two times in seconds")
        name = f"{x:05.2f}"
    fr = list(range(int(x * 30 + .999), min(int(end * 30 + .999), int(y * 30 + .999))))
    if not fr:
        raise SystemExit("that stretch has no frames")
    job = C.compile_short(S, fr)
    d = S + "/out/clip"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    draw(a, bundled(d, job), d + "/clip.mp4", 0, len(fr))
    out = f"{S}/out/clip_{name}.mp4"
    voiced(S, d + "/clip.mp4", fr[0] / 30, len(fr) / 30, out)
    shutil.rmtree(d, ignore_errors=True)
    print(f"{out}: {len(fr) / 30:.1f} s, made in {time.time() - t0:.0f} s")


def voiced(S, pic, at, sec, out):
    """joins a silent piece of film with its stretch of the sound mix (silent when there is no voice yet)"""
    import compile as C
    import sound
    snd = []
    if os.path.exists(S + "/voice/voice.wav"):
        snd = ["-ss", f"{at:.3f}", "-i", sound.mix(C.load_short(S), S, log=lambda *q: None)]
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", pic, *snd, "-t", f"{sec:.3f}", "-map", "0:v", *(["-map", "1:a", "-c:a", "aac", "-b:a", "256k"] if snd else []),
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("ffmpeg: " + r.stderr[-400:])


def hook(S, files, sec, t0):
    """the opening seconds with the full sound mix, for the user's first look"""
    open(S + "/out/hook.txt", "w").write("".join(f"file '{f}'\n" for f in files))
    pic = S + "/out/hook_picture.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", S + "/out/hook.txt", "-c", "copy", pic], check=True)
    out = S + "/out/hook.mp4"
    voiced(S, pic, 0, sec, out)
    os.remove(pic)
    os.remove(S + "/out/hook.txt")
    print(f"{out}: the first {sec:g} s with sound, {(time.time() - t0) / 60:.1f} minutes. The full render keeps these parts.")


if __name__ == "__main__":
    main()
