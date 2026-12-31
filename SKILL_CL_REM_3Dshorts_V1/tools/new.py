"""Starts a channel or a Short.

  python new.py channel FOLDER --brand "Name" --voice own|gemini|elevenlabs [--voice-id ID]
  python new.py short FOLDER/shorts/my-short

channel.json holds the settings; cast.json and places.py next to it are shared by every Short of the channel.
"""
import argparse
import json
import os


def write(p, d):
    if os.path.exists(p):
        print("kept", p)
        return
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf8") as f:
        f.write(d if isinstance(d, str) else json.dumps(d, indent=1, ensure_ascii=False))
    print("made", p)


A = argparse.ArgumentParser()
A.add_argument("what", choices=("channel", "short"))
A.add_argument("folder")
A.add_argument("--brand")
A.add_argument("--voice", choices=("own", "gemini", "elevenlabs"), default="own")
A.add_argument("--voice-id", default="")
a = A.parse_args()
F = a.folder.rstrip("/\\")
if a.what == "channel":
    if not a.brand:
        raise SystemExit("give the brand name with --brand")
    write(F + "/channel.json", dict(brand=a.brand, voice=dict(source=a.voice, id=a.voice_id), music_mood="curious", made=[]))
    write(F + "/cast.json", {})
    write(F + "/places.py", '"""Places and hand props shared by every Short of this channel; see references/world.md"""\nPLACES = {}\nPROPS = {}\n')
else:
    write(F + "/script.json", dict(title="", sources=[], dramatised=[], lines=[dict(id="L1", text="")]))
    write(F + "/plan.json", dict(setup={}, music=dict(mood="curious", bpm=129, energy=[["L1", .9]]), accept={}, shots=[]))
    os.makedirs(F + "/voice", exist_ok=True)
    print("own recordings go to", F + "/voice/raw.wav")
