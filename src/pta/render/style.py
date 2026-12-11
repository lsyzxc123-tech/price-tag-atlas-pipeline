"""Channel style preset. This is the fixed look of Price Tag Atlas (owner-approved sample v2):
paper-textured editorial layout, Inter Display, ink + one red accent, 2-3 word pop captions.

Bump PRESET_VERSION on any visual change: it is part of every render's idempotency key.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core import config

PRESET = "paper_editorial"
# Motion variants for the first style experiment (exp001-short-style). A is the approved look and the default.
# B keeps colours, type and layout and only moves more: a zoom-out on the opening line, harder cuts, faster drift.
VARIANTS = {"A": {"punch": 0.06, "drift": 0.035, "open": 0.0}, "B": {"punch": 0.11, "drift": 0.06, "open": 0.12}}
PRESET_VERSION = "12"  # 12: the opening scoreboard shows only the round its own line plays (one chip, score 1-0), not the whole script's rounds and final score; the reviewer's picture check turned back 6 videos for a board that already showed rounds not yet played. 11: a short whose first scene compares two places on one measure (a two-bar chart) opens on a VS scoreboard instead: both values on side-by-side cards from frame one, the better-off side marked when the plan says which direction is better (or the title is about money left), the title's question under the cards unless the title band already shows it, round chips and a score only when the script has two or more such comparisons that say which side is better. Same for every experiment arm; other shorts and long-form unchanged. A shake no longer pulls the camera window past the picture's edge (opening frames had a black strip at one edge). 10: hook and phone legibility, same for every experiment arm: the opening line plays its entrance animations at 0.45x time (result on screen in about 1 s), an opening big number shows its true value from frame one (no count-up); chart titles and kickers in ink and larger, notes and subs 36-52 px (were 30-40), captions 100 px (were 88) and never end on a dangling "a/the/of"; source line 26 px. 9: dot-grid paper, ink badge for the big-number sub line; depth polish, no layout change (paper vignette, paper-cut shadows under bill/squares/bars, bar tracks, area under the line, red rule under the title band). 8: shorts can carry a fixed title band at the top (plan["title_bar"]); nothing else moves. 7: captions come up on the measured start of their first word. 6: captions timed on the voice's own clock (silences taken out), so none starts or sits in a silence. 5: the source line wraps inside its column. 4: captions never start inside a breath, the bill keeps the lost amount marked. 3: mobile legibility (larger type, darker labels, captions nearer the chart), numbers settle before the cut

FPS = 30
SS = 2  # supersampling factor
FORMATS = {"short": (1080, 1920), "long": (1920, 1080)}

# Long-form (landscape) layout: a text column on the left, the scene "stage" on the right.
# Scenes are authored once in portrait coordinates; the stage shows the window that
# is STAGE_W x STAGE_H starting at STAGE_OY, so the same scene library serves both formats.
STAGE_W, STAGE_H = 1080, 1140   # virtual window of the portrait scene space shown on the stage
STAGE_OY = 225
STAGE_OUT = (1024, 1080)         # its size on the 1920x1080 frame
LONG_STAGE_X = 840
LONG_MARGIN = 90
LONG_TEXT_W = 670
LONG_CAPTION_Y, LONG_CAPTION_SIZE = 770, 62
LONG_SOURCE_Y = 1012

CREAM = (243, 238, 228)
INK = (22, 22, 26)
RED = (226, 65, 46)
GREEN = (31, 157, 99)
DKGREEN = (18, 110, 68)
MUTED = (122, 116, 104)
SOFT = (84, 79, 70)  # titles and kickers: darker than MUTED so they hold up on a phone (about 7:1 on the paper)
GRID = (222, 215, 202)
SHADOW = (205, 198, 186)
COLORS = {"ink": INK, "accent": RED, "green": GREEN, "muted": MUTED, "cream": CREAM}

CAPTION_Y = 1340  # close under the chart: one glance covers the number and the words
CAPTION_SIZE = 100
CAPTION_MAX_W = 940
CAPTION_MAX_WORDS = 3   # English values; the active bundle's are lang.get()["caption"]
CAPTION_MAX_CHARS = 32
SOURCE_Y = 1580  # inside the 15% mobile safe zone (288..1632)
SAFE_TOP, SAFE_BOTTOM = 288, 1632
# Fixed title band for shorts (exp007-short-title-bar): an ink band at the top with the video's own title in two rows,
# on screen for the whole video. The picture below it is the usual frame from TITLE_CROP_TOP down (nothing is drawn
# above that line), made smaller towards SAFE_BOTTOM, so everything stays above that line. The rows sit under the player's top icons; the band above them is left empty on purpose.
TITLE_BAR_H = 360
TITLE_CROP_TOP = 200
TITLE_ROWS_Y = (238, 310)
TITLE_SIZE, TITLE_SIZE_FLOOR, TITLE_MAX_W = 62, 44, 960
FONT_ASSET_IDS = ["font:inter-display"]  # English; the active bundle's list is lang.get()["font_asset_ids"]


@lru_cache(maxsize=256)
def font(size: int, weight: str = "Black") -> ImageFont.FreeTypeFont:
    from .. import lang  # the active language bundle names the font files (English: Inter Display)
    return ImageFont.truetype(str(config.FONT_DIR / lang.get()["fonts"][weight]), max(int(size), 1))


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def back(x: float) -> float:
    """Ease-out with a small overshoot, used for pops."""
    x = min(max(x, 0.0), 1.0)
    c = 1.7
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def lerp(a: float, b: float, p: float) -> float:
    return a + (b - a) * p


def mix(c1: tuple, c2: tuple, p: float) -> tuple:
    return tuple(int(lerp(a, b, p)) for a, b in zip(c1, c2))


@lru_cache(maxsize=2)
def _paper(w: int, h: int) -> Image.Image:
    rng = np.random.default_rng(7)  # fixed seed: the paper grain is part of the preset
    n = rng.normal(0, 4, (h * SS // 4, w * SS // 4))
    hh, ww = n.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    r2 = ((xx / ww - 0.5) ** 2 + (yy / hh - 0.46) ** 2) / 0.5  # 0 centre .. ~1 corner
    vig = 1 - 0.075 * np.clip(r2, 0, 1) ** 1.3  # soft edge falloff: the page looks lit, not flat
    base = np.array(CREAM)[None, None, :] * vig[..., None]
    arr = np.clip(base + n[..., None], 0, 255).astype("uint8")
    im = np.asarray(Image.fromarray(arr).resize((w * SS, h * SS), Image.BILINEAR)).astype(np.int16)
    P = 60 * SS  # faint dot grid, like graph paper: says "data" without competing with the chart
    yy, xx = np.mgrid[0:h * SS, 0:w * SS]
    dot = ((xx % P - P / 2) ** 2 + (yy % P - P / 2) ** 2) < (2.2 * SS) ** 2
    im[dot] -= 16
    return Image.fromarray(np.clip(im, 0, 255).astype("uint8"))


# Reviewer switch: when on, Canvas.text records any string drawn partly outside its canvas.
TRACK_OVERFLOW = False
OVERFLOW: set[str] = set()
TEXT_BOXES: list[tuple[str, float, float]] = []  # (text, top, bottom) in virtual px, also recorded while tracking
# Screen check switch (agents/screencheck.py): when a list, Canvas.text appends (text, size, weight, bbox in virtual px).
TRACK_BOXES: list | None = None


class Canvas:
    """Drawing surface in virtual pixels (1080x1920 for shorts), supersampled by SS."""

    def __init__(self, w: int, h: int, inverted: bool = False, oy: float = 0):
        self.w, self.h, self.inverted, self.oy = w, h, inverted, oy  # oy: virtual y of the top edge
        self.im = Image.new("RGB", (w * SS, h * SS), INK) if inverted else _paper(w, h).copy()
        self.d = ImageDraw.Draw(self.im)
        self.cx = w / 2

    def text(self, x, y, s, size, fill=INK, weight="Black", anchor="mm"):
        f = font(int(size * SS), weight)
        self.d.text((x * SS, (y - self.oy) * SS), s, font=f, fill=fill, anchor=anchor)
        if TRACK_OVERFLOW and s and size >= 8:
            x0, y0, x1, y1 = self.d.textbbox((x * SS, (y - self.oy) * SS), s, font=f, anchor=anchor)
            if x0 < -2 or y0 < -2 or x1 > self.w * SS + 2 or y1 > self.h * SS + 2:
                OVERFLOW.add(s)
            TEXT_BOXES.append((s, y0 / SS + self.oy, y1 / SS + self.oy))
        if TRACK_BOXES is not None and s and size >= 8:
            x0, y0, x1, y1 = self.d.textbbox((x * SS, (y - self.oy) * SS), s, font=f, anchor=anchor)
            TRACK_BOXES.append((s, size, weight, (x0 / SS, y0 / SS + self.oy, x1 / SS, y1 / SS + self.oy)))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=0, rad=0):
        if x1 <= x0 or y1 <= y0:
            return
        y0, y1 = y0 - self.oy, y1 - self.oy
        self.d.rounded_rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), radius=rad * SS, fill=fill,
                                 outline=outline, width=int(width * SS))

    def poly(self, pts, fill):
        if len(pts) > 2:
            self.d.polygon([(x * SS, (y - self.oy) * SS) for x, y in pts], fill=fill)

    def line(self, pts, fill, width):
        self.d.line([(x * SS, (y - self.oy) * SS) for x, y in pts], fill=fill, width=int(width * SS), joint="curve")

    def dot(self, x, y, r, fill):
        y -= self.oy
        if r > 0:
            self.d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=fill)

    def ring(self, x, y, r, outline, width):
        y -= self.oy
        self.d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), outline=outline, width=int(width * SS))
