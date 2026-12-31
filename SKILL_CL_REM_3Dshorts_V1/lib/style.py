"""Which of the two looks is drawn.

ink  flat, crisp cartoon: light in clear steps, dark lines on the world, painted flat surfaces, hard-edged clouds and flames
lit  soft and deep: no lines on the world, real light with bounce and soft shadows, detailed surfaces, soft clouds, glowing fire
The skill's own look is written in lib/style.txt; the environment variable SHORT_STYLE overrides it for one run.
"""
import os

_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.txt")
STYLE = os.environ.get("SHORT_STYLE") or (open(_f).read().strip() if os.path.exists(_f) else "ink")
if STYLE not in ("ink", "lit"):
    raise SystemExit(f"style must be ink or lit, not '{STYLE}'")
INK = STYLE == "ink"
