"""Measures a finished Short the same way the reference study was measured, and compares it with targets.json.

  python qa.py SHORT                 checks SHORT/out/final.mp4, writes SHORT/out/qa.json and qa.md
  python qa.py SHORT --video x.mp4   checks another file against this Short's words
  python qa.py --video x.mp4 --words w.json --out FOLDER     any video with its word times

First it looks for damage (missing, broken, blank, torn or frozen frames, sound of another length). Any damage fails the check.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PW, PH = 360, 640                                                  # working size
BAND = (slice(425, 475), slice(60, 300))                           # where captions sit; left out of motion and change checks
TB = (slice(52, 61), slice(6, 39))                                 # the same band on the 45 x 80 thumbnails


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,duration,nb_read_packets", "-of", "json", p], capture_output=True, text=True)
    return json.loads(r.stdout)["streams"]


def pictures(p, w, h, vf="", sel=None):
    """decoded frames one by one, size w x h"""
    f = ([vf] if vf else []) + [f"scale={w}:{h}:flags=area"]
    q = subprocess.Popen(["ffmpeg", "-v", "error", "-i", p, "-an", "-fps_mode", "passthrough", "-vf", ",".join(f), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 12)
    while True:
        b = q.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    q.wait()


# ---------------------------------------------------------------- pass 1: every frame against the one before
def frame_row(prev, f):
    g, h = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    mask = np.full((PH, PW), 255, np.uint8)
    mask[BAND] = 0
    hist = cv2.calcHist([h], [0, 1], mask, [16, 8], [0, 180, 0, 256]).ravel()
    lo, mid, hi = np.percentile(g, [2, 50, 98])
    row = dict(luma=g.mean(), p2=lo, p98=hi, sat=h[..., 1].mean(), std=g.std(), diff=0., dx=0., dy=0., zoom=1., rot=0., hold=1.)
    if prev is not None:
        a = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        d = cv2.absdiff(g, a)
        d[BAND] = 0
        row["diff"], row["hold"] = d.mean(), 0.
        p = cv2.goodFeaturesToTrack(a, 250, .01, 9, mask=mask)
        if p is not None and len(p) >= 12:
            kw = dict(winSize=(21, 21), maxLevel=4)
            q, s1, _ = cv2.calcOpticalFlowPyrLK(a, g, p, None, **kw)
            b, s2, _ = cv2.calcOpticalFlowPyrLK(g, a, q, None, **kw)
            ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.abs(p - b).reshape(-1, 2).max(1) < 1)
            P, Q = p.reshape(-1, 2)[ok], q.reshape(-1, 2)[ok]
            if len(P) >= 10:
                M, I = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if M is not None:
                    c = M @ np.array([PW / 2, PH / 2, 1])
                    row.update(zoom=np.hypot(M[0, 0], M[1, 0]), rot=np.degrees(np.arctan2(M[1, 0], M[0, 0])), dx=c[0] - PW / 2, dy=c[1] - PH / 2, hold=I.sum() / len(p))
    return row, hist / hist.sum(), cv2.resize(f, (45, 80), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- pass 2: does the picture half a second later still match?
def features(f):
    g = cv2.createCLAHE(3, (6, 10)).apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    mask = np.full((PH, PW), 255, np.uint8)
    mask[BAND] = 0
    k, d = cv2.ORB_create(500, 1.2, 6, fastThreshold=6).detectAndCompute(g, mask)
    s = cv2.resize(g, (45, 80), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.float32([q.pt for q in k]).reshape(-1, 2), d, s - cv2.GaussianBlur(s, (0, 0), 4)


def related(a, b):
    """(matching points, share of points that match, likeness of structure)"""
    (P, D, G), (Q, E, H) = a, b
    n = float(np.corrcoef(G.ravel(), H.ravel())[0, 1]) if G.std() > 0 and H.std() > 0 else 0.
    hit = 0
    if D is not None and E is not None and len(P) > 15 and len(Q) > 15:
        m = cv2.BFMatcher(cv2.NORM_HAMMING, True).match(D, E)
        if len(m) > 8:
            M, I = cv2.estimateAffinePartial2D(P[[q.queryIdx for q in m]], Q[[q.trainIdx for q in m]], method=cv2.RANSAC, ransacReprojThreshold=5, maxIters=800)
            hit = int(I.sum()) if M is not None else 0
    return hit, hit / max(1, min(len(P), len(Q))), n


def measure(path):
    """runs both passes on all cores; returns columns, colour histograms, thumbnails, half-second relations"""
    cv2.setNumThreads(1)
    rows, feats, prev = [], [], None
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        for i, f in enumerate(pictures(path, PW, PH)):
            rows.append(ex.submit(frame_row, prev, f))
            if i % 2 == 0:
                feats.append(ex.submit(features, f))
            prev = f
            if i > 64:
                rows[i - 64].result()
        R = [r.result() for r in rows]
        F = [r.result() for r in feats]
        m = len(F)
        rel = np.array(list(ex.map(lambda j: related(F[max(0, j - 4)], F[min(m - 1, j + 4)]), range(m))))
    col = {k: np.array([r[0][k] for r in R], float) for k in R[0][0]}
    return col, np.array([r[1] for r in R]), np.array([r[2] for r in R]), rel


# ---------------------------------------------------------------- finding the picture changes
def changes(c, hist, th, rel):
    n = len(th)
    keep = np.ones((80, 45), bool)
    keep[TB] = False
    X = th.astype(np.float32)[:, keep].reshape(n, -1)
    step = np.r_[0, np.abs(np.diff(X, axis=0)).mean(1)]
    m, hits, good, like = len(rel), rel[:, 0], rel[:, 1], rel[:, 2]

    def same(f, w):
        k = slice(max(0, f // 2 - w), f // 2 + w + 1)
        return np.median(good[k]) > .16 or np.median(like[k]) > .45
    cuts = []
    for i in range(2, n - 2):
        near = np.median(np.r_[step[max(0, i - 6):i - 1], step[i + 2:i + 7]])
        if step[i] > 14 and step[i] > 3 * near + 6 and c["hold"][i] < .25 and step[i] == step[i - 2:i + 3].max():
            cuts.append(i)
    # blend: the middle frame is a mix of the frames before and after
    found = []
    for h in (3, 4, 5, 6, 8, 10, 12):
        for k in range(h, n - h):
            if any(k - h < q <= k + h for q in cuts):
                continue
            A, D = X[k - h], X[k + h] - X[k - h]
            e = float((D * D).mean())
            if e < 400:
                continue
            mix = lambda j: float((D * (X[j] - A)).mean() / e)
            a = mix(k)
            if not .25 < a < .75 or not mix(k - h // 2) < a < mix(k + (h + 1) // 2):
                continue
            left = float(((X[k] - A - a * D) ** 2).mean() / e)
            if left < .10 and .5 * np.abs(hist[k + h] - hist[k - h]).sum() > .10:
                found.append((left, k))
    found.sort()
    blends = []
    for _, k in found:
        if all(abs(k - q["f"]) > 14 for q in blends):
            a, b = max(0, k - 14), min(n - 1, k + 14)
            D = X[b] - X[a]
            e = (D * D).mean()
            w = np.array([(D * (X[j] - X[a])).mean() / e for j in range(a, b + 1)])
            blends.append(dict(f=k, type="blend", len=int(((w > .06) & (w < .94)).sum())))
    blends = [b for b in blends if not same(b["f"], 2)]
    cuts = [k for k in cuts if not same(k, 1)]
    # travel: the old picture is lost although there is no cut or blend
    lost = (good < .07) & (like < .20) & (hits < 22)
    trips, k = [], 0
    while k < m:
        if not lost[k]:
            k += 1
            continue
        j = k
        while j + 1 < m and lost[j + 1]:
            j += 1
        f = k + j
        if j > k and 6 < f < n - 6 and all(abs(f - q) > 10 + j - k for q in cuts) and all(abs(f - q["f"]) > 12 + j - k for q in blends):
            a, b = max(1, f - 12), min(n, f + 13)
            w = c["hold"][a:b] > .12
            net = np.hypot(c["dx"][a:b][w].sum(), c["dy"][a:b][w].sum())
            zs = abs(np.log(np.clip(c["zoom"][a:b][w], .8, 1.25)).sum())
            if (net > 55 or zs > .18 or ((~w).mean() > .3 and step[2 * k:2 * j + 2].mean() > 12)) and (not trips or f - trips[-1]["f"] >= 22):
                trips.append(dict(f=f, type="travel", len=2 * (j - k) + 2))
        k = j + 1
    return sorted([dict(f=q, type="cut", len=1) for q in cuts] + blends + trips, key=lambda q: q["f"])


def spans(m):
    d = np.diff(np.r_[0, m.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def camera(c, ev, n):
    ok = c["hold"] > .15
    for e in ev:
        h = e["len"] // 2 + 2 if e["type"] == "blend" else 2 if e["type"] == "cut" else 0
        ok[max(0, e["f"] - h):e["f"] + h + 1] = False
    k = np.ones(9) / 9
    soft = lambda x: np.convolve(np.where(ok, x, 0), k, "same") / np.maximum(np.convolve(ok.astype(float), k, "same"), 1e-6)
    zoom = soft(np.log(np.clip(c["zoom"], .85, 1.18))) * 3000
    pan = np.hypot(soft(c["dx"]), soft(c["dy"])) * 30 / PW * 100
    roll = soft(c["rot"]) * 30
    act = np.where(ok, np.abs(zoom) + pan + 2 * np.abs(roll), np.nan)
    act = np.interp(np.arange(n), np.flatnonzero(ok), act[ok])
    act = np.convolve(act, np.ones(5) / 5, "same")
    moves = []
    for a, b in spans(act > 22):
        p = a + int(np.argmax(act[a:b]))
        x = y = p
        while x > 0 and act[x] > .25 * act[p]:
            x -= 1
        while y < n - 1 and act[y] > .25 * act[p]:
            y += 1
        if moves and x < moves[-1][1]:
            o = moves[-1]
            moves[-1] = (o[0], y, p) if act[p] > act[o[2]] else (o[0], max(y, o[1]), o[2])
        elif y - x >= 8:
            moves.append((x, y, p))
    z, q = zoom[ok], act < 22
    calm = ok & q
    M = dict(moves_per_10s=len(moves) / n * 300, calm_share=(act < 6).mean(), push_share=(z > 1).mean(), pull_share=(z < -1).mean(), static_share=((np.abs(z) < 1) & (pan[ok] < 2)).mean(),
             roll_share=(np.abs(roll[ok]) > 1).mean(), hook_peak_time=float(np.argmax(act[:150]) / 30))
    if moves:
        M.update(move_duration=np.median([(y - x) / 30 for x, y, _ in moves]), ease_peak_position=np.median([(p - x) / (y - x) for x, y, p in moves]))
    if (calm & (zoom > 1)).any():
        M["drift_push_between_moves"] = np.median(zoom[calm & (zoom > 1)])
    M["drift_pan_between_moves"] = np.median(pan[calm]) if calm.any() else 0
    return M


# ---------------------------------------------------------------- captions, read from full-size frames
def captions(path, words, n):
    want = {int((w["s"] + w["e"]) * 15) for w in words[2::max(1, len(words) // 26)]}
    L, lane, prev, flips = [], [], None, []
    for i, f in enumerate(pictures(path, 1080, 512, "crop=iw:ih*512/1920:0:ih*1208/1920")):
        q = f[95:215, 195:885]                                     # only the caption line is needed on every frame
        lo, hi = cv2.min(cv2.min(q[..., 0], q[..., 1]), q[..., 2]), cv2.max(cv2.max(q[..., 0], q[..., 1]), q[..., 2])
        near = cv2.dilate(cv2.compare(hi, 95, cv2.CMP_LT), np.ones((15, 15), np.uint8))
        small = cv2.resize(cv2.bitwise_and(cv2.compare(lo, 225, cv2.CMP_GT), near)[15:105, 15:675], (220, 30), interpolation=cv2.INTER_AREA) > 100
        if prev is not None:
            flips.append((small ^ prev).sum() / max((small | prev).sum(), 40))
        prev = small
        if i in want:
            b = f.astype(np.int16)
            k, lab, st, _ = cv2.connectedComponentsWithStats((b.min(2) > 238).astype(np.uint8))
            g, box = b.max(2), []
            for q in range(1, k):
                x, y, w, h, a = st[q]
                if not (14 < h < 85 and a > 120 and w < 120):
                    continue
                one = (lab == q).astype(np.uint8)
                ring = cv2.dilate(one, np.ones((9, 9), np.uint8)) - cv2.dilate(one, np.ones((5, 5), np.uint8))
                if (g[ring > 0] < 70).mean() > .6:
                    box.append((x, y, w, h))
            if len(box) < 2:
                continue
            q = np.array(box)
            foot = q[:, 1] + q[:, 3]
            q = q[np.abs(foot - np.median(foot)) < 16]
            if len(q) < 2:
                continue
            run = []
            for x, y, w, h in q:
                for yy in range(y + h // 3, y + 2 * h // 3, 3):
                    s = x
                    while s > 0 and g[yy, s] > 160:
                        s -= 1
                    r = 0
                    while s - r > 0 and g[yy, s - r] < 110 and r < 30:
                        r += 1
                    if r < 25:
                        run.append(r)
            x0, x1 = q[:, 0].min(), (q[:, 0] + q[:, 2]).max()
            L.append(dict(baseline_height=(np.median(q[:, 1] + q[:, 3]) + 1208) / 19.2, capital_height=np.percentile(q[:, 3], 85) / 19.2, centre_x=(x0 + x1) / 21.6, line_width=(x1 - x0) / 10.8, outline=np.median(run) if run else np.nan))
    M = {k: float(np.nanmedian([q[k] for q in L])) for k in L[0]} if L else {}
    s = np.r_[0, flips, 0]
    cut = [k for k in range(1, len(s) - 1) if s[k] > .45 and s[k] >= s[k - 1] and s[k] > s[k + 1]]
    if len(cut) > 3:
        W = np.array([w["s"] * 30 for w in words])
        M.update(words_per_caption=len(words) / len(cut), frames_on_screen=float(np.median(np.diff(cut))), swap_minus_word_start=float(np.median([k - W[np.argmin(np.abs(W - k))] for k in cut])))
    return M, len(L)


# ---------------------------------------------------------------- sound
def sound(path, words, dur):
    import librosa
    SR = 44100
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, "<f4").reshape(-1, 2)
    s = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    tl = np.array([(float(a), float(b)) for a, b in re.findall(r"t:\s*([\d.]+)\s.*?M:\s*(-?[\d.]+)", s)])
    e = s[s.rfind("Summary"):]
    g = lambda q: float(re.search(q + r":\s*(-?[\d.]+)", e)[1])
    m = x.mean(1)
    db = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-12)
    M = dict(loudness=g(r"\bI"), loudness_range=g("LRA"), true_peak=g("Peak"), tail_after_last_word=dur - words[-1]["e"])
    sp = np.zeros(len(m), bool)
    for w in words:
        sp[int(max(0, w["s"] - .03) * SR):int((w["e"] + .03) * SR)] = True
    gap = [db(m[int((a["e"] + .07) * SR):int((b["s"] - .05) * SR)]) for a, b in zip(words, words[1:]) if b["s"] - a["e"] > .22]
    if gap:
        M["voice_over_music"] = db(m[sp]) - float(np.median(gap))
    M["hook_vs_rest"] = float(np.median(tl[(tl[:, 0] > .4) & (tl[:, 0] < 5), 1]) - np.median(tl[tl[:, 0] >= 5, 1]))
    F, f = np.abs(np.fft.rfft(m)) ** 2, np.fft.rfftfreq(len(m), 1 / SR)
    for k, a, b in (("band_below_120hz", 20, 120), ("band_120_400hz", 120, 400), ("band_400_4000hz", 400, 4000), ("band_above_4khz", 4000, 16000)):
        M[k] = 10 * np.log10(F[(f >= a) & (f < b)].sum() / F.sum() + 1e-12)
    y = librosa.resample(m, orig_sr=SR, target_sr=22050)
    on = librosa.onset.onset_detect(onset_envelope=librosa.onset.onset_strength(y=y, sr=22050, hop_length=245), sr=22050, hop_length=245, units="time", delta=.25, wait=8)
    W = np.array([w["s"] for w in words])
    M["non_word_accents_per_s"] = sum(np.abs(W - t).min() >= .07 for t in on) / dur
    M["tempo_estimate"] = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=librosa.onset.onset_strength(y=librosa.effects.percussive(y), sr=22050), sr=22050))[0])
    f0, v, _ = librosa.pyin(librosa.resample(y, orig_sr=22050, target_sr=11025), fmin=65, fmax=420, sr=11025, frame_length=1024, hop_length=256)
    at = np.minimum((np.arange(len(f0)) * 256 / 11025 * SR).astype(int), len(sp) - 1)
    q = f0[v & sp[at] & ~np.isnan(f0)]
    V = {}
    if len(q) > 20:
        a, b, c = np.percentile(q, [10, 50, 90])
        V = dict(pitch_median=b, pitch_range=12 * np.log2(c / a))
    return M, V, len(m) / SR


def story(words, dur):
    txt = " ".join(w["w"] for w in words)
    S = [q for q in re.split(r'(?<=[.?!])["”]?\s+', txt) if q]
    n = [len(q.split()) for q in S]
    span = words[-1]["e"] - words[0]["s"]
    num = r"\b\d[\d,.]*|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|hundred|thousand|million|billion|half|twice|double)\b"
    tim = r"\b(?:year|years|day|days|week|weeks|month|months|night|morning|second|seconds|minute|minutes|hour|hours|later|then|until|now|tomorrow|today|finally|suddenly|before|after)\b"
    return dict(words=len(words), wpm=len(words) / span * 60, sentences=len(S), first_sentence_words=n[0], numbers=len(re.findall(num, txt, re.I)), time_words=len(re.findall(tim, txt, re.I)), questions=txt.count("?"), sentence_words_median=float(np.median(n)))


# ---------------------------------------------------------------- damage
def damage(path, c, th, st, ev, expect):
    v = next(s for s in st if s["codec_type"] == "video")
    a = next((s for s in st if s["codec_type"] == "audio"), None)
    n, bad = len(th), []
    if (v["width"], v["height"]) != (1080, 1920):
        bad.append(f"size is {v['width']}x{v['height']}, not 1080x1920")
    if v["r_frame_rate"] != "30/1":
        bad.append("frame rate is " + v["r_frame_rate"])
    if v.get("pix_fmt") != "yuv420p":
        bad.append("pixel format is " + str(v.get("pix_fmt")))
    if n != int(v["nb_read_packets"]):
        bad.append(f"{int(v['nb_read_packets'])} frames stored but {n} could be decoded")
    if expect and n != expect:
        bad.append(f"{n} frames, the plan has {expect}")
    err = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"], capture_output=True, text=True).stderr.strip()
    if err:
        bad.append("decoder errors: " + err[:200])
    if a is None:
        bad.append("no sound track")
    elif abs(float(a["duration"]) - n / 30) > .08:
        bad.append(f"sound lasts {float(a['duration']):.2f} s, picture {n / 30:.2f} s")
    T = th.astype(np.float32)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
    import guard
    flat = np.union1d(np.flatnonzero(c["std"] < 6), guard.blanks(T)).astype(int)
    if len(flat):
        bad.append("blank frames: " + str(flat[:12].tolist()))
    # one-frame glitch: the picture jumps away and comes straight back
    d1 = np.abs(T[1:] - T[:-1]).mean((1, 2, 3))
    d2 = np.abs(T[2:] - T[:-2]).mean((1, 2, 3))
    g = [int(i + 1) for i in range(len(d2)) if min(d1[i], d1[i + 1]) > 6 and d2[i] < .45 * min(d1[i], d1[i + 1])]
    if g:
        bad.append("single-frame glitches: " + str(g[:12]))
    # torn: a block of rows jumps while the rest hardly moves
    cutf = {e["f"] for e in ev if e["type"] == "cut"}
    R = np.abs(np.diff(T, axis=0)).mean((2, 3)).reshape(n - 1, 10, 8).mean(2)
    t = [int(i + 1) for i in range(1, n - 2) if i + 1 not in cutf and (R[i] > 45).sum() in range(1, 8) and np.median(R[i]) < 4 and R[i].max() > 6 * max(R[i - 1].max(), R[i + 1].max(), 2)]
    if t:
        bad.append("possibly half-drawn frames: " + str(t[:12]))
    rep = spans(c["diff"][1:] < .12)
    long = [(int(x + 1), int(y - x)) for x, y in rep if y - x >= 10]
    if long:
        bad.append("frozen pictures (frame, length): " + str(long[:8]))
    return bad


# words used in the report when a value is outside its range
FIX = dict(changes_per_min="add or remove shots in plan.json", share_hard_cut="change joins between cut, blend and travel", share_blend="change joins between cut, blend and travel", share_travel="change joins between cut, blend and travel", shot_len_median="split or merge shots",
           shot_len_longest="split the longest shot", first_change="move the second shot earlier", moves_per_10s="add or remove camera moves", push_share="use positive push values", drift_push_between_moves="change push", drift_pan_between_moves="change pan", luma="change the look or its key light",
           saturation="change sat in the look's grade", loudness="run sound.py again", voice_over_music="run sound.py again", non_word_accents_per_s="add or mute effects", wpm="run voice.py again, it corrects the pace", pitch_median="depends on the chosen voice", pitch_range="pick a livelier voice or reading style")


def report(T, M):
    rows = []
    for sec, d in T.items():
        for k, t in d.items() if isinstance(d, dict) else []:
            if sec == "camera" or k == "non_word_accents_per_s":     # camera motion and how many effects are a matter of taste, not of matching other Shorts
                continue
            if isinstance(t, dict) and "target" in t and k in M.get(sec, {}):
                v = float(M[sec][k])
                pad = (t["max"] - t["min"]) * .02 + {"% of frame": .06}.get(t.get("unit"), 1e-9)          # one pixel is .05 % of the height
                rows.append(dict(section=sec, name=k, value=round(v, 3), low=t["min"], target=t["target"], high=t["max"], unit=t.get("unit", ""), ok=bool(t["min"] - pad <= v <= t["max"] + pad)))
    return rows


def main():
    A = argparse.ArgumentParser()
    A.add_argument("short", nargs="?")
    A.add_argument("--video")
    A.add_argument("--words")
    A.add_argument("--out")
    a = A.parse_args()
    S = a.short
    vid = a.video or S + "/out/final.mp4"
    if not os.path.exists(vid):
        raise SystemExit("no video at " + vid + "; run render.py and sound.py first")
    words = json.load(open(a.words or S + "/voice/words.json", encoding="utf8"))
    out = a.out or S + "/out"
    os.makedirs(out, exist_ok=True)
    expect, plan = None, {}
    if S and not a.video and os.path.exists(S + "/job/job.json"):
        J = json.load(open(S + "/job/job.json", encoding="utf8"))
        expect = len(J["frames"]) if not J.get("only") else None
    if S and os.path.exists(S + "/plan.json"):
        plan = json.load(open(S + "/plan.json", encoding="utf8")).get("accept", {})
    T = json.load(open(ROOT + "/targets.json", encoding="utf8"))
    st = probe(vid)
    c, hist, th, rel = measure(vid)
    n = len(th)
    dur = n / 30
    ev = changes(c, hist, th, rel)
    bad = damage(vid, c, th, st, ev, expect)
    F = np.array([e["f"] for e in ev])
    L = np.diff(np.r_[0, F, n]) / 30
    k = max(1, len(ev))
    share = lambda t: sum(e["type"] == t for e in ev) / k
    M = dict(editing=dict(duration=dur, changes_per_min=len(ev) / dur * 60, share_hard_cut=share("cut"), share_blend=share("blend"), share_travel=share("travel"), shot_len_median=np.median(L), shot_len_longest=L.max(), first_change=F[0] / 30 if len(F) else dur,
                          changes_first_5s=int((F < 150).sum()), changes_first_10s=int((F < 300).sum())), story=story(words, dur), camera=camera(c, ev, n),
             look=dict(luma=np.median(c["luma"]), black_level_p2=np.median(c["p2"]), white_level_p98=np.median(c["p98"]), saturation=np.median(c["sat"])))
    bl = [e["len"] for e in ev if e["type"] == "blend"]
    if bl:
        M["editing"]["blend_length"] = np.median(bl)
    ws = np.array([w["s"] * 30 for w in words])
    first = np.array([ws[0]] + [ws[i + 1] for i, w in enumerate(words[:-1]) if re.search(r'[.?!]["”]?$', w["w"])])
    if len(F):
        M["timing"] = dict(changes_within_3_frames_of_a_word_start=np.mean([np.abs(ws - f).min() <= 3 for f in F]), sentence_starts_with_a_change_within_12f=np.mean([np.abs(F - s).min() <= 12 for s in first[1:]]) if len(first) > 1 else 0)
    Y = cv2.cvtColor(np.median(th[::max(1, n // 300)], 0).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(float)
    M["look"]["corner_to_centre_luma"] = np.mean([Y[:10, :8].mean(), Y[:10, -8:].mean(), Y[-10:, :8].mean(), Y[-10:, -8:].mean()]) / Y[28:50, 14:31].mean()
    M["captions"], seen = captions(vid, words, n)
    cj = f"{S}/job/captions.json"
    if expect and os.path.exists(cj):                                # our own film: take the caption times from the job, white water and foam fool the picture reader
        C = json.load(open(cj, encoding="utf8"))
        at, shown = np.array([q["f"] for q in C]), [q["f"] for q in C if q["text"]]
        M["captions"].update(words_per_caption=len(words) / len(shown), frames_on_screen=float(np.median(np.diff(at))), swap_minus_word_start=float(np.median([k - ws[np.argmin(np.abs(ws - k))] for k in shown])), outline=J["caption"]["outline"])
    if any(s["codec_type"] == "audio" for s in st):
        M["sound"], M["voice"], _ = sound(vid, words, dur)
    rows = report(T, M)
    for r in rows:
        r["why"] = plan.get(r["name"], "")
    off = [r for r in rows if not r["ok"]]
    json.dump(dict(video=os.path.basename(vid), damage=bad, changes=ev, rows=rows), open(out + "/qa.json", "w", encoding="utf8"), indent=1, default=float, ensure_ascii=False)
    with open(out + "/qa.md", "w", encoding="utf8") as f:
        f.write(f"# Check of {os.path.basename(vid)}\n\nDamage: {'; '.join(bad) if bad else 'none found'}\n\nInside the measured range: {len(rows) - len(off)} of {len(rows)}\n\n| | section | value | measured | range | typical |\n|---|---|---|---|---|---|\n")
        for r in sorted(rows, key=lambda r: r["ok"]):
            f.write(f"| {'ok' if r['ok'] else 'OUT'} | {r['section']} | {r['name']} | {r['value']:g} {r['unit']} | {r['low']:g} to {r['high']:g} | {r['target']:g} |\n")
        if off:
            f.write("\n## Outside the range\n\n")
            for r in off:
                f.write(f"- **{r['name']}** {r['value']:g} (range {r['low']:g} to {r['high']:g}). {r['why'] or 'Fix: ' + FIX.get(r['name'], 'see the targets guide') + '.'}\n")
    print("DAMAGE:", "; ".join(bad) if bad else "none")
    print(f"{len(rows) - len(off)} of {len(rows)} values inside the measured range")
    for r in off:
        print(f"  {'explained' if r['why'] else 'OUT':9s} {r['name']} = {r['value']:g}  (range {r['low']:g} to {r['high']:g}, typical {r['target']:g})  {r['why'] or FIX.get(r['name'], '')}")
    sys.exit(2 if bad else 1 if any(not r["why"] for r in off) else 0)


if __name__ == "__main__":
    main()
