"""Looks for pictures that do not belong where they are: frames that jump away for one moment and come straight back."""
import subprocess
import numpy as np


def thumbs(path):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", "scale=45:80:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, 80, 45, 3).astype(np.float32)


def jumps(T):
    """frame numbers that look like strays, and blank frames"""
    if len(T) < 4:
        return []
    step = lambda a, b: np.abs(a - b).mean((1, 2, 3))
    d1, d2 = step(T[1:], T[:-1]), step(T[2:], T[:-2])
    low = np.minimum(d1[:-1], d1[1:])
    return sorted({int(i + 1) for i in np.flatnonzero((low > 4) & (d2 < .5 * low))} | set(blanks(T)))


def blanks(T):
    """pictures that are one flat colour almost everywhere (a caption may still be on them)"""
    mid = np.median(T.reshape(len(T), -1, 3), axis=1)[:, None, None]
    flat = (np.abs(T - mid).max(3) < 3).mean((1, 2))
    return [int(i) for i in np.flatnonzero((flat > .80) | (T.std((1, 2, 3)) < 3))]
