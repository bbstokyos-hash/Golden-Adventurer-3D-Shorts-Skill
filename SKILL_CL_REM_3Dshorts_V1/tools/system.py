"""The programs a Short needs from the computer itself, and how to install each one on Windows, Mac and Linux.
setup.py lists what is missing; with --install it installs it (Windows: winget, Mac: Homebrew; Linux: prints the apt command)."""
import os
import platform
import shutil
import subprocess

WIN, MAC = os.name == "nt", platform.system() == "Darwin"
# name -> (command that proves it is there, winget id, brew name, apt name, rough download size)
TOOLS = {
    "Python 3.10+": ("python", "Python.Python.3.12", "python@3.12", "python3 python3-venv", "30 MB"),
    "Node.js 18+": ("node", "OpenJS.NodeJS.LTS", "node", "nodejs npm", "30 MB"),
    "ffmpeg": ("ffmpeg", "Gyan.FFmpeg", "ffmpeg", "ffmpeg", "90 MB"),
    "Blender 5": ("blender", "BlenderFoundation.Blender", "--cask blender", "", "380 MB"),
}


def refresh_path():
    """Windows: read PATH again after an install, so the new program works without a new terminal"""
    if not WIN:
        return
    import winreg
    parts = []
    for root, key in ((winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"), (winreg.HKEY_CURRENT_USER, "Environment")):
        try:
            with winreg.OpenKey(root, key) as k:
                parts.append(os.path.expandvars(winreg.QueryValueEx(k, "Path")[0]))
        except OSError:
            pass
    if parts:
        os.environ["PATH"] = ";".join(parts + [os.environ.get("PATH", "")])


def how(name):
    _, wg, br, apt, size = TOOLS[name]
    if WIN:
        return f"winget install -e --id {wg} --accept-source-agreements --accept-package-agreements", size
    if MAC:
        return f"brew install {br}", size
    return (f"sudo apt install -y {apt}" if apt else "download it from blender.org"), size


def install(name, log=print):
    """installs one program; True when it worked. Installing accepts that program's own licence."""
    cmd, size = how(name)
    if not (WIN and shutil.which("winget")) and not (MAC and shutil.which("brew")):
        log(f"  please install {name} yourself: {cmd}")
        return False
    log(f"  installing {name} (about {size}) ...")
    r = subprocess.run(cmd.split(), capture_output=True, text=True, encoding="utf8", errors="replace")
    refresh_path()
    ok = r.returncode == 0 or "already installed" in (r.stdout + r.stderr).lower()
    if not ok:
        log(f"  could not install {name}: {(r.stdout + r.stderr).strip()[-300:]}")
    return ok
