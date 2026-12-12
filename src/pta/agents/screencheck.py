"""Screen check: the picture problems a viewer or the editor pass would turn a video back for, found by code before any
paid look at the frames. No API call, no randomness: the same plan and timeline always give the same findings.

The editor pass (editor.py) turned back 5 of 9 videos on the picture (pta-korea study, 2026-12-10). Several of those are
geometry, which code can measure exactly: text off the frame, text outside the phone's safe zone, two pieces of text on
top of each other (a caption over a chart label), type too small to read on a phone, a caption squeezed to fit, and
letters the font does not have (boxes instead of Hangul). Each moment of every line is drawn with box tracking on
(style.TRACK_BOXES) and the boxes are checked; captions are measured with the same font and fit rule the renderer uses.

Findings are "kind: evidence" strings. Prototype (2026-12-10): not wired into review(); thresholds are first drafts.
"""
from __future__ import annotations

from functools import lru_cache

from .. import lang
from ..render import frames, style, subtitles

FRACS = (0.35, 0.7, 0.97)   # moments of each line that are drawn (0.7 and 0.97: everything has landed)
MIN_TYPE = 30               # virtual px (1080-wide frame): smaller is hard to read on a phone
CAPTION_MIN_SCALE = 0.75    # a caption chunk shrunk below this share of the caption size is too long
OVERLAP_SHARE = 0.12        # two text boxes sharing this much of the smaller one's area are drawn over each other


@lru_cache(maxsize=4096)
def _missing(ch: str, weight: str, code: str) -> bool:
    """True if the active font has no glyph for `ch` (it would draw the empty box, .notdef)."""
    if ch.isspace():
        return False
    f = style.font(64, weight)
    def ink(s: str) -> bytes:
        m = f.getmask(s)
        return bytes(m) + bytes(str(m.size), "ascii")
    return ink(ch) == ink("\U000FFFFD")


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def caption_box(cap: str, lt: float, dur: float, gaps=None, say=None, words=None) -> tuple[str, float, tuple] | None:
    """(chunk, scale, box) of the caption on screen at lt, measured the way subtitles.draw lays it out (settled size)."""
    times = subtitles.chunk_times(cap, dur, gaps, say, words)
    j = next((k for k, (s, e, _) in enumerate(times) if lt < e), len(times) - 1)
    text = times[j][2]
    if subtitles.MODE:  # meaning-unit captions: 1-2 rows at the unit size
        f = style.font(subtitles.SEM_SIZE)
        lay = subtitles.rows(text.split()) or [text.split()]
        tw = max(f.getlength(" ".join(r)) for r in lay)
        scale = min(1.0, style.CAPTION_MAX_W / tw) if tw else 1.0
        tw, h, pitch = tw * scale, subtitles.SEM_SIZE * scale, subtitles.SEM_SIZE * subtitles.SEM_ROW_GAP * scale
        y0 = style.CAPTION_Y - pitch * (len(lay) - 1) / 2
        return text, scale, (540 - tw / 2, y0 - h * 0.62 * 1.25, 540 + tw / 2, y0 + pitch * (len(lay) - 1) + h * 0.45 * 1.25)
    size, max_w = style.CAPTION_SIZE, style.CAPTION_MAX_W
    tw = style.font(size).getlength(text)
    scale = min(1.0, max_w / tw) if tw else 1.0
    tw *= scale
    h = size * scale
    return text, scale, (540 - tw / 2, style.CAPTION_Y - h * 0.62, 540 + tw / 2, style.CAPTION_Y + h * 0.45)


def check(plan: dict, tl: dict, load) -> dict[str, list[str]]:
    w, h = style.FORMATS[plan["format"]]
    found: dict[str, set] = {k: set() for k in ("off_frame", "unsafe", "overlap", "small_type", "caption_squeezed", "missing_glyph")}
    code = lang.get()["code"]
    style.TRACK_BOXES = []
    try:
        for i, start in enumerate(tl["starts"]):
            span = tl["ends"][i] - start
            line = plan["script"][i]
            for frac in FRACS:
                style.TRACK_BOXES.clear()
                lt = span * frac
                frames.render_frame(plan, tl, int((start + lt) * style.FPS), load)
                boxes = list(style.TRACK_BOXES)
                settled = frac >= 0.7
                cap = None
                if plan["format"] == "short" and lt < tl["durs"][i] + 0.12:
                    cap = caption_box(line["cap"], lt, tl["durs"][i], tl["pauses"][i], line.get("say"), tl["words"][i])
                    if cap[1] < CAPTION_MIN_SCALE:
                        found["caption_squeezed"].add(f"line {i} {cap[0]!r} at {cap[1]:.0%} of caption size")
                    boxes.append((cap[0], style.CAPTION_SIZE * cap[1], "Black", cap[2]))
                for s, size, weight, b in boxes:
                    if any(_missing(ch, weight, code) for ch in s):
                        found["missing_glyph"].add(f"{s!r} ({weight})")
                    if b[0] < -2 or b[1] < -2 or b[2] > w + 2 or b[3] > h + 2:
                        found["off_frame"].add(f"line {i} {s!r}")
                    elif plan["format"] == "short" and settled and (b[1] < style.SAFE_TOP or b[3] > style.SAFE_BOTTOM):
                        found["unsafe"].add(f"line {i} {s!r} y {b[1]:.0f}-{b[3]:.0f} outside {style.SAFE_TOP}-{style.SAFE_BOTTOM}")
                    if settled and size < MIN_TYPE:
                        found["small_type"].add(f"line {i} {s!r} {size:.0f}px")
                if settled:
                    for a in range(len(boxes)):
                        for b in range(a + 1, len(boxes)):
                            (sa, _, _, ba), (sb, _, _, bb) = boxes[a], boxes[b]
                            if sa == sb:
                                continue  # the same text drawn twice (a shadow) or two equal labels
                            small = min(_area(ba), _area(bb)) or 1
                            if _inter(ba, bb) / small >= OVERLAP_SHARE:
                                found["overlap"].add(f"line {i} {sa!r} over {sb!r}")
    finally:
        style.TRACK_BOXES = None
    return {k: sorted(v) for k, v in found.items()}


def problems(plan: dict, tl: dict, load) -> list[str]:
    return [f"{k}: {v}" for k, vs in check(plan, tl, load).items() for v in vs]
