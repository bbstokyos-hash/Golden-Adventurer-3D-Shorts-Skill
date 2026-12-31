"""Checks SHORT/script.json before any voice is made.

  python check_script.py SHORT

script.json: {"title": "...", "sources": ["https://..."], "dramatised": ["what was invented"], "lines": [{"id": "L1", "text": "..."}, {"id": "L2", "by": "character", "text": "\\"...\\""}]}
Exit code 0 = ready, 1 = fix the lines marked FIX. Lines marked LOOK need a judgement, not always a change.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
from compile import tokens                                       # noqa: E402

WARM_UP = r"^(did you know|have you ever|in this video|today we|let me tell|imagine if|welcome|hey guys|so basically)"
TURN = r"\b(but|except|until|instead|then|yet|turns out|because|so)\b"
LONG_WORDS = 13


def main(S):
    T = json.load(open(ROOT + "/targets.json", encoding="utf8"))["story"]
    D = json.load(open(S + "/script.json", encoding="utf8"))
    L, out = D["lines"], []
    say = lambda kind, msg: out.append((kind, msg))
    text = " ".join(q["text"] for q in L)
    W = tokens(text)
    n, wpm = len(W), T["wpm"]["target"]
    sec = n / wpm * 60
    sent = [q for q in re.split(r'(?<=[.?!])["”]?\s+', text) if q.strip()]
    print(f"{n} words, about {sec:.0f} s at {wpm:.0f} words a minute, {len(sent)} sentences")
    ids = [q["id"] for q in L]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"L\d+", i) for i in ids):
        say("FIX", "line ids must be unique and look like L1, L2, ...")
    if not T["words"]["min"] - 3 <= n <= T["words"]["max"] + 3:
        say("FIX", f"{n} words; the measured range is {T['words']['min']:.0f} to {T['words']['max']:.0f}")
    if not D.get("sources"):
        say("FIX", "no sources: a story told as true needs at least two links that support it")
    elif len(D["sources"]) < 2:
        say("LOOK", "only one source; look for a second that agrees")
    f = len(tokens(sent[0]))
    if not T["first_sentence_words"]["min"] - 1 <= f <= T["first_sentence_words"]["max"] + 1:
        say("FIX", f"the first sentence has {f} words; the measured range is {T['first_sentence_words']['min']:.0f} to {T['first_sentence_words']['max']:.0f}")
    if re.match(WARM_UP, text.strip('"“ '), re.I):
        say("FIX", "the first sentence warms up; open on the strange thing itself")
    med = sorted(len(tokens(q)) for q in sent)[len(sent) // 2]
    if med > T["sentence_words_median"]["max"]:
        say("FIX", f"typical sentence has {med} words; split some")
    for q in sent:
        k = len(tokens(q))
        if k > 24:
            say("FIX", f"{k} words in one breath: {q[:70]}...")
    for w in W:
        if len(re.sub(r"\W", "", w)) >= LONG_WORDS and "-" not in w:
            say("LOOK", f"long word for a fast voice: {w}")
    for q in L:
        if re.search(r"\d{2,}", q["text"]) and not re.search(r"\b1[5-9]\d\d\b|\b20\d\d\b", q["text"]):
            say("LOOK", f"{q['id']}: write numbers as they are spoken")
        if re.search(r"[()\[\]/*#]|\.\.\.", q["text"]):
            say("FIX", f"{q['id']}: brackets, slashes and dots are not speakable")
        if q.get("by") and not q["text"].strip().startswith(('"', "“")):
            say("LOOK", f"{q['id']}: a spoken line should be in quotation marks")
    num = len(re.findall(r"\b\d[\d,.]*|\b(?:hundred|thousand|million|billion|half|twice|double|dozen)\b", text, re.I))
    if num < T["numbers"]["min"]:
        say("LOOK", "hardly any numbers; one exact figure makes a story believable")
    part = [" ".join(W[int(n * a):int(n * b)]) for a, b in ((.15, .45), (.45, .8), (.8, 1))]
    if not re.search(TURN, part[0], re.I):
        say("LOOK", "no turn between 15 % and 45 % of the story")
    if not re.search(TURN, part[1], re.I):
        say("LOOK", "no turn between 45 % and 80 % of the story")
    last = sent[-1]
    if re.search(r"\b(subscribe|follow|like and|comment below)\b", text, re.I):
        say("FIX", "calls to subscribe or like are not part of this format")
    if len(tokens(last)) > 18:
        say("LOOK", "the last line is long; end on the punch")
    if D.get("sources") and any(q.get("by") for q in L) and not D.get("dramatised"):
        say("LOOK", 'characters speak: list invented speech under "dramatised"; it goes in the private notes, not in the description')
    seen = {}
    for i in range(n - 3):
        k = " ".join(W[i:i + 4]).lower()
        if k in seen:
            say("LOOK", f"said twice: {k}")
        seen[k] = 1
    for k, m in out:
        print(f"  {k:4s} {m}")
    bad = sum(k == "FIX" for k, _ in out)
    print("ready for the voice" if not bad else f"{bad} to fix")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
