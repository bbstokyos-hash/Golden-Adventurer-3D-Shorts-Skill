"""Checks this computer and installs what is missing.

  python setup.py            check only; ends with the list of what --install would add and its size
  python setup.py --install  installs everything missing in one go: ffmpeg, Node.js or Blender (Windows: winget, Mac: Homebrew),
                             the private Python environment (.venv) and its packages, the engine packages, the speech model
  python setup.py --test     also draws two pictures of a throwaway test scene, the real proof that everything works
"""
import json
import os
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import system  # noqa: E402
import keys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIN = os.name == "nt"
PY = os.path.join(ROOT, ".venv", "Scripts" if WIN else "bin", "python.exe" if WIN else "python")
NEED = ["numpy", "scipy", "cv2", "PIL", "soundfile", "librosa", "faster_whisper", "numba"]
bad = []


def line(ok, what, info="", fix=""):
    print(f"  {'ok  ' if ok else 'MISS'} {what}{': ' + info if info else ''}{'  ->  ' + fix if not ok else ''}", flush=True)
    if not ok:
        bad.append(what)
    return ok


def out(*a, **k):
    try:
        r = subprocess.run(a, capture_output=True, text=True, encoding="utf8", errors="replace", timeout=120, **k)
        return (r.stdout + r.stderr).strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


WILL = []                                                         # what --install would add


def need(name, fix):
    """a missing program: installed now with --install, otherwise listed for the one question to the user"""
    if INSTALL:
        return system.install(name)
    cmd, size = system.how(name)
    WILL.append(f"{name} (about {size})")
    return False


def common(install):
    if sys.version_info < (3, 10) and need("Python 3.10+", ""):
        raise SystemExit("Python 3.12 is installed now: run this again with it (open a new terminal, then: python setup.py --install)")
    line(sys.version_info >= (3, 10), "Python 3.10 or newer", platform.python_version(), "run setup.py --install")
    if not out("ffmpeg", "-version"):
        need("ffmpeg", "")
    ff = out("ffmpeg", "-version")
    line(bool(ff) and bool(out("ffprobe", "-version")), "ffmpeg and ffprobe", ff.split("\n")[0][:60], "run setup.py --install")
    enc = out("ffmpeg", "-hide_banner", "-encoders")
    line("libx264" in enc, "ffmpeg can write H.264", "", "install a full ffmpeg build")
    free = shutil.disk_usage(ROOT).free / 1e9
    line(free > 8, "free disk space", f"{free:.0f} GB", "free at least 8 GB")
    if install and not os.path.exists(PY):
        print("  making .venv ...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", os.path.join(ROOT, ".venv")], check=True)
    if install:
        print("  installing Python packages ...", flush=True)
        subprocess.run([PY, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", os.path.join(ROOT, "requirements.txt")], check=True)
        print("  fetching the free speech model that times every word (about 480 MB, once) ...", flush=True)
        subprocess.run([PY, "-c", "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8')"])
    elif not os.path.exists(PY):
        WILL.append("private Python environment and packages (about 600 MB with the speech model)")
    code = "import importlib.util as u,sys;print(','.join(m for m in sys.argv[1:] if not u.find_spec(m)))"
    if os.path.exists(PY):
        r = subprocess.run([PY, "-c", code, *NEED], capture_output=True, text=True)
        miss = r.stdout.strip() or r.stderr.strip()[-200:]
        line(not miss, "Python packages in .venv", "", "missing " + miss + "; run setup.py --install")
    else:
        line(False, "Python packages", "", "run setup.py --install")
    for k, n, w in (("GEMINI_API_KEY", "Gemini voice", "gemini"), ("ELEVENLABS_API_KEY", "ElevenLabs voice", "elevenlabs")):
        _, where = keys.find(k)
        print(f"  info {n}: {'key saved (' + where + ')' if where else 'no key; to use it, the user runs once in their own terminal: python tools/keys.py set ' + w}")


def test():
    """draws two pictures of a throwaway two-shot scene (a street by day, a room inside) in a temporary folder,
    checks them and deletes everything again: no story is shipped or kept"""
    import tempfile
    print("  drawing two test pictures ...", flush=True)
    tmp = tempfile.mkdtemp(prefix="shorts_test_")
    try:
        ex = os.path.join(tmp, "test")
        os.makedirs(ex + "/voice")
        lines = [dict(id="L1", text="This is a quick test of the drawing engine on this computer."),
                 dict(id="L2", text="If you can see two pictures, everything works.")]
        json.dump(dict(title="Setup test", description="", sources=[], dramatised=[], lines=lines), open(ex + "/script.json", "w"))
        words, t = [], .1
        for q in lines:
            for w in q["text"].split():
                words.append(dict(w=w, s=round(t, 3), e=round(t + .24, 3)))
                t += .29
            t += .25
        json.dump(words, open(ex + "/voice/words.json", "w"))
        shots = [dict(id="s01", at="L1", set="street", look="day", cam=dict(on="clerk", size="med", az=-20, el=4, push=10),
                      cast=[dict(who="clerk", at=[0, 0, 0], pose="point", face="happy", look="camera")]),
                 dict(id="s02", at="L2", set="room", look="indoor", cam=dict(on="inventor", size="med", az=15, el=3, push=10),
                      cast=[dict(who="inventor", at=[0, 0, 0], pose="rest", face="calm", look="camera")])]
        json.dump(dict(shots=shots), open(ex + "/plan.json", "w"))
        r = subprocess.run([PY, os.path.join(HERE, "render.py"), ex, "--stills", "1.0", f"{t - .6:.1f}"], capture_output=True, text=True, encoding="utf8", errors="replace")
        ok = r.returncode == 0
        if ok:
            chk = "import cv2,glob,sys;L=[cv2.imread(f) for f in sorted(glob.glob(sys.argv[1]+'/out/stills/*.jpg'))];print(len(L),all(i.shape==(1920,1080,3) and i.std()>25 for i in L),abs(L[0].astype(float)-L[1]).mean()>15)"
            ok = subprocess.run([PY, "-c", chk, ex], capture_output=True, text=True).stdout.strip() == "2 True True"
        line(ok, "two test pictures", "drawn and checked" if ok else "", (r.stdout + r.stderr)[-700:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def finish():
    if bad:
        print(f"setup: {len(bad)} thing(s) missing")
        if WILL and not INSTALL:
            print("setup --install would add: " + "; ".join(WILL) + ". Installing accepts each program's own licence. Ask the user once, then run python setup.py --install")
        sys.exit(1)
    print("setup: all good. Run every tool with this Python:\n" + PY)


def engine(install):
    if not out("node", "-v"):
        need("Node.js 18+", "")
    v = out("node", "-v")
    line(bool(v) and int(v.lstrip("v").split(".")[0]) >= 18, "Node.js 18 or newer", v, "run setup.py --install")
    E = os.path.join(ROOT, "engine")
    npm = shutil.which("npm")
    cli = os.path.join(E, "node_modules", "@remotion", "cli", "remotion-cli.js")
    if install and npm:
        print("  installing Remotion, React and three.js ...", flush=True)
        subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=E, check=True)
        if not out("node", os.path.join("node_modules", "esbuild", "bin", "esbuild"), "--version", cwd=E):
            subprocess.run(["node", os.path.join("node_modules", "esbuild", "install.js")], cwd=E)       # newer npm versions skip this step
    if not os.path.exists(cli) and not install:
        WILL.append("Remotion, React and three.js engine packages (about 350 MB)")
    line(os.path.exists(cli), "Remotion", json.load(open(E + "/node_modules/remotion/package.json"))["version"] if os.path.exists(cli) else "", "run setup.py --install")
    if install and os.path.exists(cli):
        print("  fetching the small browser Remotion draws with ...", flush=True)
        subprocess.run(["node", cli, "browser", "ensure"], cwd=E)


INSTALL = "--install" in sys.argv

if __name__ == "__main__":
    I = INSTALL
    common(I)
    engine(I)
    if "--test" in sys.argv and not bad:
        test()
    finish()
