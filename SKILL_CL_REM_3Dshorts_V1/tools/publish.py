"""Makes the upload package: SHORT/out/publish.md (title, description, checks) and cover.jpg.

  python publish.py SHORT --cover 12.4      second to take the cover from; needs out/final.mp4 and out/qa.json
Nothing is uploaded; that stays with the user.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import compile as C                                              # noqa: E402

A = argparse.ArgumentParser()
A.add_argument("short")
A.add_argument("--cover", type=float, default=1.0)
a = A.parse_args()
S = a.short
D = C.read(S + "/script.json")
Q = C.read(S + "/out/qa.json")
home = C.channel(S)
ch = C.read(home + "/channel.json") if home else {}
if Q["damage"]:
    raise SystemExit("the last check found damage; fix it first: " + "; ".join(Q["damage"]))
open_ = [r["name"] for r in Q["rows"] if not r["ok"] and not r.get("why")]
if open_:
    raise SystemExit("values outside the range without a reason: " + ", ".join(open_))
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(a.cover), "-i", S + "/out/final.mp4", "-frames:v", "1", "-q:v", "2", S + "/out/cover.jpg"], check=True)
t = D["title"]
notes = []
if D.get("sources"):
    notes.append("Sources:\n" + "\n".join(D["sources"]))
private = "\n\n## Private notes (not part of the description)\n\nMade up for the story:\n" + "\n".join("- " + q for q in D["dramatised"]) + "\n" if D.get("dramatised") else ""
v = ch.get("voice", {}).get("source")
tick = [f"title is {len(t)} characters" + (" (shorten: the app cuts after about 60)" if len(t) > 60 else ""), "every claim in the title happens in the video", "declare synthetic or altered content on upload if the app asks" + (" (the voice is computer-made)" if v in ("gemini", "elevenlabs") else ""), "read the description once as a stranger would"]
with open(S + "/out/publish.md", "w", encoding="utf8") as f:
    f.write(f"# {t}\n\nChannel: {ch.get('brand', '')}\nVideo: final.mp4   Cover: cover.jpg\n\n## Description\n\n{D.get('description', '')}\n\n" + "\n\n".join(notes) + "\n\n## Before uploading\n\n" + "\n".join("- [ ] " + q for q in tick) + "\n" + private)
if home and t not in [m.get("title") for m in ch.get("made", [])]:
    ch.setdefault("made", []).append(dict(title=t, folder=os.path.relpath(S, home).replace("\\", "/"), people=sorted({c["who"] for s in C.read(S + "/plan.json")["shots"] for c in s.get("cast", [])})))
    json.dump(ch, open(home + "/channel.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
print(S + "/out/publish.md")
