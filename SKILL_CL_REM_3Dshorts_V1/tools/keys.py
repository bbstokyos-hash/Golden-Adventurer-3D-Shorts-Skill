"""Voice keys, saved once so no session has to ask again.

  python keys.py set gemini          asks for the Gemini key (typing is hidden) and saves it
  python keys.py set elevenlabs      the same for ElevenLabs
  python keys.py set gemini --here   saves it in keys.env in the current folder (your project) instead
  python keys.py status              says which keys are saved and where; never shows a key
  python keys.py remove gemini       deletes a saved key

Run `set` yourself in a terminal: the key goes straight from your keyboard to the file and never into a chat.
Where a key is looked for, first match wins:
  1. the environment variable (GEMINI_API_KEY, ELEVENLABS_API_KEY)
  2. keys.env (or .env, .env.txt) in the Short's folder or any folder above it (your project)
  3. keys.env in .3dshorts in your home folder (this computer, every project)
Keep keys.env out of anything you share or upload; `set --here` also adds it to a .gitignore beside it.
"""
import getpass
import os
import sys

NAMES = {"gemini": "GEMINI_API_KEY", "elevenlabs": "ELEVENLABS_API_KEY"}
HOME = os.path.join(os.path.expanduser("~"), ".3dshorts", "keys.env")


def _read(p):
    d = {}
    if os.path.isfile(p):
        for line in open(p, encoding="utf8"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip().strip('"').strip("'")
    return d


def _files(start=None):
    out, d = [], os.path.abspath(start or os.getcwd())
    while True:
        out += [os.path.join(d, n) for n in ("keys.env", ".env", ".env.txt")]
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    return out + [HOME]


def find(var, start=None):
    """(key, where) or (None, None); `where` is a short description, never the key"""
    if os.environ.get(var):
        return os.environ[var], "environment variable " + var
    for p in _files(start):
        v = _read(p).get(var)
        if v:
            return v, p
    return None, None


def load(var, start=None):
    """the key itself, for the voice tool only"""
    return find(var, start)[0]


def _write(p, var, value):
    d = _read(p)
    if value is None:
        d.pop(var, None)
    else:
        d[var] = value
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf8") as f:
        f.write("# voice keys for the 3D Shorts skills; never share this file\n")
        for k, v in d.items():
            f.write(f"{k}={v}\n")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def main(a):
    if not a or a[0] not in ("set", "status", "remove") or (a[0] != "status" and (len(a) < 2 or a[1] not in NAMES)):
        raise SystemExit(__doc__)
    if a[0] == "status":
        for n, var in NAMES.items():
            _, where = find(var)
            print(f"  {n:<11} {'saved (' + where + ')' if where else 'not saved'}")
        return
    var = NAMES[a[1]]
    p = os.path.join(os.getcwd(), "keys.env") if "--here" in a else HOME
    if a[0] == "remove":
        _write(p, var, None)
        print(f"removed {a[1]} from {p}")
        return
    if not sys.stdin.isatty():
        raise SystemExit("run this yourself in a terminal, so the key never passes through a chat or a log")
    v = getpass.getpass(f"paste your {a[1]} key (hidden), then Enter: ").strip()
    if len(v) < 16:
        raise SystemExit("that does not look like a key; nothing saved")
    _write(p, var, v)
    if "--here" in a:
        g = os.path.join(os.getcwd(), ".gitignore")
        if "keys.env" not in (open(g, encoding="utf8").read() if os.path.exists(g) else ""):
            open(g, "a", encoding="utf8").write("\nkeys.env\n")
    print(f"saved. Every Short on this computer{' in this project' if '--here' in a else ''} will use it; you will not be asked again.")


if __name__ == "__main__":
    main(sys.argv[1:])
