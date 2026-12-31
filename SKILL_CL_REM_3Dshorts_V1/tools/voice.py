"""Voice for a Short: one clean file (voice/voice.wav) plus word times (voice/words.json), from any of three sources.

  python voice.py SHORT --source own                     uses SHORT/voice/raw.wav (or .mp3 .m4a .flac .ogg)
  python voice.py SHORT --source gemini                  prints the cost and stops
  python voice.py SHORT --source elevenlabs              prints the cost and stops
      add --approved once the user has said yes to that exact cost
      add --lines 1 to buy only a short sample (first line); add --voice NAME_OR_ID

Keys come from GEMINI_API_KEY / ELEVENLABS_API_KEY or from a keys.env saved once with keys.py (project or home folder). They are never printed.
Gemini also needs GEMINI_USER_APPROVED=yes set for the one command the user approved.
Every paid request is written to requests.log, is sent once, and is never retried.
"""
import argparse
import base64
import difflib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
from compile import tokens                                       # noqa: E402
import keys                                                      # noqa: E402

SR = 48000
WPM = 221
USD_INR = float(os.environ.get("USD_INR", "90"))
GEMINI_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
# US$ per million tokens, text in and audio out (price page, December 2026; it announces the higher price for 2027)
GEMINI_IN, GEMINI_OUT = (0.50, 9.0) if time.strftime("%Y") < "2027" else (1.0, 18.0)
if os.environ.get("GEMINI_USD_PER_MILLION_AUDIO"):
    GEMINI_OUT = float(os.environ["GEMINI_USD_PER_MILLION_AUDIO"])
ELEVEN_PER_1000 = float(os.environ.get("ELEVENLABS_USD_PER_1000", "0.10"))     # US$ per 1000 characters; depends on the plan
STYLE = "Read as an energetic, dry documentary storyteller, fast and clear, with short pauses and a wide pitch range:"


def ff(*a):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *a], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("ffmpeg: " + r.stderr[-400:])


def estimate(source, text):
    secs = len(tokens(text)) / WPM * 60
    if source == "gemini":
        return (len(text) / 4 * GEMINI_IN + secs * 25 * GEMINI_OUT) / 1e6, f"about {secs:.0f} s of speech from {GEMINI_MODEL}"
    return len(text) / 1000 * ELEVEN_PER_1000, f"{len(text)} characters (the same number of credits on most plans)"


def log(folder, row):
    with open(os.path.join(folder, "requests.log"), "a", encoding="utf8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}) + "\n")


def send(folder, source, url, headers, body, cost):
    log(folder, dict(service=source, state="sent", est_usd=round(cost, 4)))
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers}), timeout=300) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        log(folder, dict(service=source, state="error", http=e.code))
        why = {401: "the key was refused", 402: "the balance is used up", 403: "the key may not use this", 429: "the quota or balance is used up"}.get(e.code, "the service returned an error")
        try:                                                      # the service's own reason, without anything secret
            b = json.loads(e.read().decode("utf8", "replace"))
            q = b.get("error", b.get("detail", b))
            said = " ".join(str(q.get("message", q) if isinstance(q, dict) else q).split())[:600]
            for v in headers.values():
                said = said.replace(str(v), "<hidden>")
        except Exception:
            said = "no reason given"
        log(folder, dict(service=source, state="reason", text=said))
        raise SystemExit(f"{source}: HTTP {e.code}, {why}. Stopped; nothing was retried. Tell the user.\nThe service says: {said}")
    log(folder, dict(service=source, state="ok"))
    return d


def gemini(folder, text, voice, cost):
    key = keys.load("GEMINI_API_KEY", folder)
    if not key:
        raise SystemExit("no Gemini key yet: ask the user to run, once, in their own terminal:  python SKILL/tools/keys.py set gemini")
    if os.environ.get("GEMINI_USER_APPROVED") != "yes":
        raise SystemExit("not sent: set GEMINI_USER_APPROVED=yes for this one command, after the user has agreed to the cost")
    d = send(folder, "gemini", f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent", {"x-goog-api-key": key},
             {"contents": [{"parts": [{"text": STYLE + "\n" + text}]}], "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice or "Puck"}}}}}, cost)
    return gemini_file(folder, d), None


def gemini_file(folder, d):
    p = d["candidates"][0]["content"]["parts"][0]["inlineData"]
    rate = int((re.search(r"rate=(\d+)", p.get("mimeType", "")) or [0, 24000])[1])
    wavfile.write(folder + "/voice/raw.wav", rate, np.frombuffer(base64.b64decode(p["data"]), np.int16))
    return folder + "/voice/raw.wav"


def elevenlabs(folder, text, voice, cost):
    key = keys.load("ELEVENLABS_API_KEY", folder)
    if not key:
        raise SystemExit("no ElevenLabs key yet: ask the user to run, once, in their own terminal:  python SKILL/tools/keys.py set elevenlabs")
    if not voice:
        raise SystemExit("give the voice id with --voice")
    d = send(folder, "elevenlabs", f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps?output_format=mp3_44100_128", {"xi-api-key": key},
             {"text": text, "model_id": os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2"), "voice_settings": {"stability": .42, "similarity_boost": .8, "style": .35, "speed": 1.15}}, cost)
    return eleven_file(folder, text, d)


def eleven_file(folder, text, d):
    p = folder + "/voice/raw.mp3"
    open(p, "wb").write(base64.b64decode(d["audio_base64"]))
    return p, letters_to_words(text, d["alignment"])


def letters_to_words(text, al):
    """letter times to word times"""
    ch, a, b = al["characters"], al["character_start_times_seconds"], al["character_end_times_seconds"]
    out, k = [], 0
    for m in re.finditer(r"\S+", "".join(ch).replace("—", " ")):
        w = m.group(0)
        if re.search(r"\w", w):
            hit = [i for i in range(m.start(), m.end()) if re.match(r"\w", ch[i])]
            out.append(dict(w=w, s=a[hit[0]], e=b[hit[-1]]))
    return out


def clean(src, dst, denoise, tempo):
    """rumble out, hiss down, even level, soft top; ends at -16 LUFS so the mixer has a known start"""
    f = ["highpass=f=70"]
    if denoise:
        f += ["afftdn=nr=14:nf=-42:tn=1", "agate=threshold=0.012:ratio=2:attack=5:release=180"]
    if abs(tempo - 1) > .01:
        f += [f"atempo={tempo:.4f}"]
    f += ["equalizer=f=250:t=q:w=1:g=-1.5", "equalizer=f=3500:t=q:w=1:g=2", "acompressor=threshold=-20dB:ratio=3:attack=6:release=90:makeup=3", "deesser=i=0.25", "loudnorm=I=-16:TP=-2:LRA=5"]
    ff("-i", src, "-af", ",".join(f), "-ac", "1", "-ar", str(SR), dst)


def trim(path, keep=.04, longest=.50):
    """cut silence at the ends and shorten pauses longer than the references use; returns nothing, rewrites the file"""
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / 32768
    h = sr // 100
    e = np.sqrt(np.array([np.mean(x[k:k + h] ** 2) for k in range(0, len(x) - h, h)]) + 1e-12)
    on = e > max(.006, np.percentile(e, 95) * .035)
    i = np.flatnonzero(on)
    a, b = i[0], i[-1] + 1
    out, k = [x[max(0, int(a * h - keep * sr)):a * h]], a
    while k < b:
        j = k
        while j < b and on[j] == on[k]:
            j += 1
        seg = x[k * h:j * h]
        if not on[k] and len(seg) > longest * sr:
            q = int(longest * sr / 2)
            f = np.linspace(1, 0, min(480, q))
            p, r = seg[:q].copy(), seg[-q:].copy()
            p[-len(f):] *= f
            r[:len(f)] *= f[::-1]
            seg = np.r_[p, r]
        out.append(seg)
        k = j
    out.append(x[b * h:b * h + int(.12 * sr)])
    wavfile.write(path, sr, (np.concatenate(out) * 32767).clip(-32768, 32767).astype(np.int16))


NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def _key(w):
    import unicodedata
    w = unicodedata.normalize("NFKD", w.lower().replace("ø", "o").replace("æ", "ae").replace("ß", "ss"))
    return re.sub(r"[^a-z0-9]", "", w)


def align(wav, text, model="small.en"):
    """time every script word with a free speech model running on this computer"""
    from faster_whisper import WhisperModel
    sr, x = wavfile.read(wav)
    from scipy.signal import resample_poly
    y = resample_poly(x.astype(np.float32) / 32768, 1, 3).astype(np.float32)
    W = tokens(text)
    segs, _ = WhisperModel(model, device="cpu", compute_type="int8").transcribe(y, word_timestamps=True, beam_size=5, condition_on_previous_text=False, vad_filter=False)
    H = [(w.word.strip(), w.start, w.end) for s in segs for w in s.words if re.search(r"\w", w.word)]
    a, b = [_key(w) for w in W], [_key(h[0]) for h in H]
    T = [None] * len(W)
    hit = 0
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i1 - i0):
                T[i0 + k] = [H[j0 + k][1], H[j0 + k][2]]
            hit += i1 - i0
        elif op == "replace":                                     # different spelling: share the time by word length
            s, e = H[j0][1], H[j1 - 1][2]
            L = np.cumsum([0] + [len(W[q]) + 1 for q in range(i0, i1)]) / sum(len(W[q]) + 1 for q in range(i0, i1))
            for k in range(i1 - i0):
                T[i0 + k] = [s + (e - s) * L[k], s + (e - s) * L[k + 1]]
    dur = len(x) / sr
    for i, t in enumerate(T):                                     # words the model skipped: squeeze between neighbours
        if t is None:
            j = i
            while j < len(T) and T[j] is None:
                j += 1
            s, e = (T[i - 1][1] if i else 0), (T[j][0] if j < len(T) else dur)
            for k in range(i, j):
                T[k] = [s + (e - s) * (k - i) / (j - i), s + (e - s) * (k - i + 1) / (j - i)]
    snap(x.astype(np.float32) / 32768, sr, T)
    return [dict(w=w, s=round(float(t[0]), 3), e=round(float(t[1]), 3)) for w, t in zip(W, T)], hit / len(W)


def snap(x, sr, T):
    """move each word start to the sharpest rise in level within 70 ms, keeping the order"""
    h = sr // 200
    e = np.sqrt(np.convolve(x ** 2, np.ones(h * 2) / (h * 2), "same")[::h] + 1e-9)
    d = np.maximum(np.gradient(np.log(e + .004)), 0)
    for i, t in enumerate(T):
        k = int(t[0] * 200)
        lo, hi = max(0, k - 14), min(len(d) - 1, k + 15)
        if hi > lo:
            q = d[lo:hi] * np.exp(-((np.arange(lo, hi) - k) / 11.0) ** 2)
            if q.max() > .10:
                t[0] = (lo + int(q.argmax())) / 200
        if i:
            t[0] = max(t[0], T[i - 1][0] + .05)
            T[i - 1][1] = min(T[i - 1][1], t[0]) if T[i - 1][1] > t[0] else T[i - 1][1]
        t[1] = max(t[1], t[0] + .05)


def main():
    A = argparse.ArgumentParser()
    A.add_argument("short")
    A.add_argument("--source", choices=("own", "gemini", "elevenlabs"), required=True)
    A.add_argument("--approved", action="store_true")
    A.add_argument("--voice")
    A.add_argument("--lines", type=int, default=0)
    A.add_argument("--no-denoise", action="store_true")
    A.add_argument("--keep-speed", action="store_true")
    A.add_argument("--model", default="small.en")
    a = A.parse_args()
    f = a.short
    os.makedirs(f + "/voice", exist_ok=True)
    L = json.load(open(f + "/script.json", encoding="utf8"))["lines"]
    if a.lines:
        L = L[:a.lines]
    text = " ".join(q["text"] for q in L)
    spoken = text.replace('"', "")
    times = None
    if a.source == "own":
        src = next((f"{f}/voice/raw{e}" for e in (".wav", ".mp3", ".m4a", ".flac", ".ogg") if os.path.exists(f"{f}/voice/raw{e}")), None)
        if not src:
            raise SystemExit(f"put the recording at {f}/voice/raw.wav (or .mp3 .m4a .flac .ogg)")
    else:
        usd, what = estimate(a.source, spoken)
        print(f"COST  {a.source}: 1 request, {what}, about US${usd:.4f} (Rs {usd * USD_INR:.2f})")
        if not a.approved:
            print("Nothing was sent. Show this to the user; after a clear yes run the same command with --approved.")
            return
        src, times = (gemini if a.source == "gemini" else elevenlabs)(f, spoken, a.voice, usd)
    name = "sample" if a.lines else "voice"
    wav = f"{f}/voice/{name}.wav"
    n = len(tokens(text))
    clean(src, wav, a.source == "own" and not a.no_denoise, 1.0)
    if times is None:
        trim(wav)
    sr, x = wavfile.read(wav)
    wpm = n / (len(x) / sr) * 60
    if not a.keep_speed and not 209 <= wpm <= 235:                # bring the pace into the measured range
        k = min(1.35, max(.80, WPM / wpm))
        clean(wav, wav + ".tmp.wav", False, k)
        os.replace(wav + ".tmp.wav", wav)
        if times:
            times = [dict(w=t["w"], s=t["s"] / k, e=t["e"] / k) for t in times]
        print(f"pace {wpm:.0f} words a minute changed by x{k:.2f}")
    if times is None and a.source == "gemini":                    # it sometimes reads the instruction aloud first: cut that off
        w0 = align(wav, text, a.model)[0][0]["s"]
        if w0 > .8:
            sr, x = wavfile.read(wav)
            e = np.array([np.abs(x[i:i + sr // 50].astype(float)).mean() for i in range(int((w0 - .5) * sr), int((w0 + .05) * sr), sr // 100)])
            cut = int((w0 - .5) * sr) + int(np.argmin(e)) * (sr // 100)
            wavfile.write(wav, sr, x[cut:])
            k = min(1.35, max(.80, WPM / (n / ((len(x) - cut) / sr) * 60)))
            if not a.keep_speed and abs(k - 1) > .04:
                clean(wav, wav + ".tmp.wav", False, k)
                os.replace(wav + ".tmp.wav", wav)
            print(f"cut {cut / sr:.1f} s of spoken instruction before the first word; listen to the start")
    if times is None:
        words, hit = align(wav, text, a.model)
        print(f"aligner heard {hit:.0%} of the script words")
        if hit < .85:
            print("WARNING: the recording does not match the script well; listen to it and check the script")
    else:
        W = tokens(text)
        if len(W) != len(times):
            words, _ = align(wav, text, a.model)
        else:
            words = [dict(w=w, s=round(t["s"], 3), e=round(t["e"], 3)) for w, t in zip(W, times)]
    json.dump(words, open(f"{f}/voice/{'sample_words' if a.lines else 'words'}.json", "w", encoding="utf8"), ensure_ascii=False, indent=0)
    sr, x = wavfile.read(wav)
    print(f"{wav}: {len(x) / sr:.1f} s, {n} words, {n / (words[-1]['e'] - words[0]['s']) * 60:.0f} words a minute")


if __name__ == "__main__":
    main()
