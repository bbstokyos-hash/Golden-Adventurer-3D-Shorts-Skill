"""Storyboard picture: one labelled still per shot."""
import glob
import json
import os
import textwrap
from PIL import Image, ImageDraw, ImageFont

FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "caption.ttf")


def sheet(S, frames, w=300, cols=7):
    import compile as C
    clock, shots, _ = C.timeline(C.load_short(S))
    files = sorted(glob.glob(S + "/out/stills/*.jpg"))
    h, cap = w * 16 // 9, 92
    rows = -(-len(files) // cols)
    im = Image.new("RGB", (cols * (w + 10) + 10, rows * (h + cap + 10) + 10), "#f3efe6")
    d, f, g = ImageDraw.Draw(im), ImageFont.truetype(FONT, 19), ImageFont.truetype(FONT, 15)
    for k, (p, fr) in enumerate(zip(files, frames)):
        x, y = 10 + k % cols * (w + 10), 10 + k // cols * (h + cap + 10)
        im.paste(Image.open(p).resize((w, h), Image.LANCZOS), (x, y))
        s = next(q for q in reversed(shots) if fr / 30 >= q["t0"] - 1e-6)
        d.text((x, y + h + 4), f"{s['id']}  {s['t0']:.1f}-{s['t1']:.1f}s  {s['in']}", font=f, fill="#1d1320")
        said = " ".join(q["w"] for q in clock.words if s["t0"] - .05 <= q["s"] < s["t1"] - .05)
        for i, line in enumerate(textwrap.wrap(said, 36)[:3]):
            d.text((x, y + h + 28 + i * 19), line, font=g, fill="#55455a")
    out = S + "/out/storyboard.jpg"
    im.save(out, quality=90)
    return out
