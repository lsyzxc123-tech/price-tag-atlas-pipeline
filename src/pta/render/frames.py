"""Timeline and frame rendering. Pure function of (resolved plan, durations, datasets):
the same inputs always give byte-identical frames."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

from PIL import Image, ImageDraw

from .. import lang
from . import scenes, style, subtitles
from .style import FPS, MUTED, SS, Canvas, font

START_PAD, END_PAD = 0.12, 0.70
# Silence between narration lines. The voice already pauses 0.3-0.6 s between sentences inside one line and
# about 0.15 s at commas, but lines used to be butted together 0.08 s apart, so every new line sounded like an
# interruption (owner feedback on s003, 2026-12-01). A plan may ask for more with "gap", never for less.
LINE_GAP = {"short": 0.34, "long": 0.42}
BREAK_GAP = 0.55  # before a rehook card or a new chapter: a breath that marks the turn


def line_gap(plan: dict, i: int) -> float:
    line = plan["script"][i]
    base = BREAK_GAP if line["scene"]["type"] == "rehook" or line.get("chapter") else LINE_GAP[plan["format"]]
    return max(float(line.get("gap", 0)), base)


def timeline(plan: dict, durs: list[float], pauses: list | None = None, words: list | None = None) -> dict:
    """`pauses`: per line, the silences inside its narration clip. `words`: per line, when each spoken word starts
    (None for a line the voice engine gave no timings for). Captions follow both."""
    starts, t = [], START_PAD
    for i, (line, d) in enumerate(zip(plan["script"], durs)):
        if i:
            t += line_gap(plan, i)
        starts.append(round(t, 4))
        t += d
    total = round(t + END_PAD, 4)
    ends = starts[1:] + [total]
    ev = []
    for i, line in enumerate(plan["script"]):
        for e in scenes.events(scenes.staged(line["scene"], i, plan), ends[i] - starts[i]):
            ev.append({**e, "line": i, "at": round(starts[i] + e["t"], 4)})
    return {"starts": starts, "ends": ends, "durs": [round(d, 4) for d in durs], "total": total,
            "frames": int(total * FPS), "events": ev, "pauses": pauses or [[] for _ in durs],
            "words": words or [None for _ in durs]}


def _camera(im: Image.Image, i: int, lt: float, dur: float, shakes: list[tuple[float, float]], size,
            punch: float = 0.06, out: tuple[int, int] | None = None, drift: float = 0.035, opening: float = 0.0) -> Image.Image:
    w, h = size
    z = 1 + drift * (lt / max(dur, 1e-6))
    if i > 0 and lt < 0.18:
        z += punch * (1 - lt / 0.18)  # punch-in on every cut
    if i == 0 and opening and lt < 0.5:
        z += opening * (1 - lt / 0.5) ** 2  # variant B: the first frame starts close and settles
    sx = sy = 0.0
    for t0, amp in shakes:
        if t0 <= lt < t0 + 0.3:
            k = 1 - (lt - t0) / 0.3
            sx += amp * k * math.sin(lt * 90)
            sy += amp * k * math.cos(lt * 77)
    cw, ch = w * SS / z, h * SS / z
    cx, cy = w * SS / 2 + sx * SS, h * SS / 2 + sy * SS
    # a shake never pulls the window past the picture's edge: unzoomed opening frames showed a black strip (preset 11)
    cx, cy = min(max(cx, cw / 2), w * SS - cw / 2), min(max(cy, ch / 2), h * SS - ch / 2)
    return im.crop((int(cx - cw / 2), int(cy - ch / 2), int(cx + cw / 2), int(cy + ch / 2))).resize(out or (w, h), Image.LANCZOS)


def _line_at(tl: dict, t: float) -> int:
    return max((k for k, s in enumerate(tl["starts"]) if t >= s - 0.05), default=0)


def chapters(plan: dict) -> list[tuple[int, str]]:
    """(first line index, title) for every chapter of a long-form plan."""
    return [(i, line["chapter"]) for i, line in enumerate(plan["script"]) if line.get("chapter")]


def _wrap(text: str, f, max_w: float) -> list[str]:
    out, cur = [], ""
    for w in text.split():
        if cur and f.getlength(f"{cur} {w}") > max_w:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + [cur] if cur else out


@lru_cache(maxsize=2)
def _long_bg(inverted: bool) -> Image.Image:
    w, h = style.FORMATS["long"]
    return Image.new("RGB", (w, h), style.INK) if inverted else style._paper(w, h).resize((w, h), Image.LANCZOS)


def _render_long(plan: dict, tl: dict, n: int, load: Callable) -> Image.Image:
    """Landscape: text column (chapter, caption, progress, source) + the scene stage on the right."""
    t = n / FPS
    i = _line_at(tl, t)
    lt = max(0.0, t - tl["starts"][i])
    dur = tl["ends"][i] - tl["starts"][i]
    line = plan["script"][i]
    spec = scenes.staged(line["scene"], i, plan)
    inverted = spec["type"] in scenes.INVERTED
    stage = Canvas(style.STAGE_W, style.STAGE_H, inverted, oy=style.STAGE_OY)
    scenes.SCENES[spec["type"]](stage, spec, lt, dur, {"load": load})
    shakes = [(e["t"], e["shake"]) for e in tl["events"] if e["line"] == i and e.get("shake")]
    im = _long_bg(inverted).copy()
    ow, oh = style.STAGE_OUT
    im.paste(_camera(stage.im, i, lt, dur, shakes, (style.STAGE_W, style.STAGE_H), punch=0.03, out=(ow, oh)),
             (style.LONG_STAGE_X + (im.width - style.LONG_STAGE_X - ow) // 2, 0))
    d = ImageDraw.Draw(im)
    fg, soft, rule = (style.CREAM, (150, 150, 150), (60, 60, 66)) if inverted else (style.INK, MUTED, style.GRID)
    x = style.LONG_MARGIN
    if not inverted:
        d.line([(style.LONG_STAGE_X, 0), (style.LONG_STAGE_X, im.height)], fill=rule, width=2)
    d.text((x, 92), lang.get()["text"]["brand"], font=font(24, "Bold"), fill=soft, anchor="lm")
    chs = chapters(plan)
    k = max((j for j, (first, _) in enumerate(chs) if first <= i), default=None)
    if k is not None:
        first, title = chs[k]
        a = style.ease((t - tl["starts"][first]) / 0.35)  # slide in when the chapter starts
        dx = (1 - a) * -40
        d.text((x + dx, 190), lang.get()["text"]["part"].format(k=k + 1, n=len(chs)), font=font(28, "Bold"), fill=style.mix(im.getpixel((5, 5)), style.RED, a), anchor="lm")
        f = font(68, "Black")
        for r, row in enumerate(_wrap(title, f, style.LONG_TEXT_W)):
            d.text((x + dx, 270 + r * 76), row, font=f, fill=style.mix(im.getpixel((5, 5)), fg, a), anchor="lm")
    if lt < tl["durs"][i] + 0.12:
        subtitles.draw(im, line["cap"], lt, tl["durs"][i], inverted, left=x, y=style.LONG_CAPTION_Y,
                       size=style.LONG_CAPTION_SIZE, max_w=style.LONG_TEXT_W, gaps=tl.get("pauses", [None] * (i + 1))[i],
                       say=line.get("say"), words=tl.get("words", [None] * (i + 1))[i])
    y, x1 = 940, x + style.LONG_TEXT_W
    d.rounded_rectangle((x, y - 3, x1, y + 3), radius=3, fill=rule)
    d.rounded_rectangle((x, y - 3, x + max(6, (x1 - x) * min(t / tl["total"], 1.0)), y + 3), radius=3, fill=fg)
    for first, _ in chs[1:]:  # chapter ticks
        cx = x + (x1 - x) * tl["starts"][first] / tl["total"]
        d.line([(cx, y - 9), (cx, y + 9)], fill=soft, width=2)
    for k, (part, size) in enumerate(source_rows(plan["source_line"], style.LONG_TEXT_W, 22)):
        d.text((x, style.LONG_SOURCE_Y + 28 * k), part, font=font(size, "Medium"), fill=soft, anchor="lm")
    return im


def source_rows(text: str, max_w: float, size: int) -> list[tuple[str, int]]:
    """The source line as one or two rows that fit `max_w`. A long-form source line ran out of the text column and
    under the chart (l005, 2026-12-01). It breaks at the " · " nearest the middle, else between words; a row that is
    still too wide gets a smaller size."""
    def width(t: str, sz: int) -> float:
        return font(sz, "Medium").getlength(t)

    def shrink(t: str) -> tuple[str, int]:
        sz = size
        while sz > 12 and width(t, sz) > max_w:
            sz -= 1
        return t, sz

    if width(text, size) <= max_w:
        return [(text, size)]
    cuts = [i for i in range(len(text)) if text.startswith(" · ", i)] or [i for i, ch in enumerate(text) if ch == " "]
    if not cuts:
        return [shrink(text)]
    i = min(cuts, key=lambda j: abs(j - len(text) / 2))
    a, b = text[:i].rstrip(), text[i:].lstrip(" ·")
    return [shrink(a), shrink(b)]


def title_rows(title: str) -> tuple[list[str], int]:
    """The video's title as the one or two rows of the title band, and the type size that fits both.
    It breaks after a colon, dash or question mark when the title has one, else where the two rows are most even.
    A size under style.TITLE_SIZE_FLOOR means the title is too long for the band (the layout check rejects it)."""
    words = title.split()

    def width(rows: list[str]) -> float:
        return max(font(100, "Black").getlength(r) for r in rows)

    cuts = [k for k in range(1, len(words)) if words[k - 1][-1] in ":?!" or words[k - 1] in ("-", "–", "—", "|")]
    cuts = cuts or list(range(1, len(words)))
    rows = min(([" ".join(words[:k]), " ".join(words[k:])] for k in cuts), key=width, default=[title])
    rows = [r.rstrip(" -–—|") if k == 0 else r for k, r in enumerate(rows)]
    return rows, min(style.TITLE_SIZE, int(style.TITLE_MAX_W / width(rows) * 100))


def _title_bar(im: Image.Image, plan: dict, inverted: bool) -> Image.Image:
    """Put the fixed title band on a finished short frame: the frame moves down and shrinks, the band goes on top."""
    w, h = im.size
    k = (style.SAFE_BOTTOM - style.TITLE_BAR_H) / (style.SAFE_BOTTOM - style.TITLE_CROP_TOP)
    part = im.crop((0, style.TITLE_CROP_TOP, w, h))
    part = part.resize((round(w * k), round(part.height * k)), Image.LANCZOS)
    out = Image.new("RGB", (w, h), style.INK) if inverted else style._paper(w, h).resize((w, h), Image.LANCZOS)
    out.paste(part, ((w - part.width) // 2, style.TITLE_BAR_H))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, w, style.TITLE_BAR_H - 1), fill=style.INK)
    d.rectangle((0, style.TITLE_BAR_H - 8, w, style.TITLE_BAR_H - 1), fill=style.RED)  # accent rule: the band reads as a header
    if inverted:  # an ink scene under an ink band: a hairline keeps the band a band
        d.line([(0, style.TITLE_BAR_H), (w, style.TITLE_BAR_H)], fill=(60, 60, 66), width=2)
    rows, size = title_rows(plan["titles"][0])
    f = font(max(size, style.TITLE_SIZE_FLOOR), "Black")
    ys = style.TITLE_ROWS_Y if len(rows) > 1 else (sum(style.TITLE_ROWS_Y) / 2,)
    for k, (row, y) in enumerate(zip(rows, ys)):
        d.text((w / 2, y), row, font=f, fill=style.RED if k == len(rows) - 1 and len(rows) > 1 else style.CREAM, anchor="mm")
    return out


# Dynamic layer L2 (opt-in, plan["motion"] == "dynamic"): every cut is covered by a slanted ink band with a red edge
# that sweeps across the frame, WIPE seconds either side of the cut; the sound mix puts a swish on it. Plans without
# "motion" are drawn exactly as before.
WIPE, WIPE_SLANT = 0.14, 260


def wipe_phase(tl: dict, t: float) -> float | None:
    """0..1 position of the band at time t (0.5: covering the frame at the cut), or None away from a cut."""
    for s in tl["starts"][1:]:
        if s - WIPE <= t < s + WIPE:
            return (t - (s - WIPE)) / (2 * WIPE)
    return None


def _wipe(im: Image.Image, p: float) -> None:
    w, h = im.size
    span = w + 2 * WIPE_SLANT
    left = (2 * p - 1) * span - WIPE_SLANT
    right = left + span
    d = ImageDraw.Draw(im)
    d.polygon([(left + WIPE_SLANT, 0), (right + WIPE_SLANT, 0), (right, h), (left, h)], fill=style.INK)
    edge = 26
    d.polygon([(right + WIPE_SLANT, 0), (right + WIPE_SLANT + edge, 0), (right + edge, h), (right, h)], fill=style.RED)


def render_frame(plan: dict, tl: dict, n: int, load: Callable) -> Image.Image:
    if plan["format"] == "long":
        return _render_long(plan, tl, n, load)
    w, h = style.FORMATS[plan["format"]]
    t = n / FPS
    starts = tl["starts"]
    i = _line_at(tl, t)
    lt = max(0.0, t - starts[i])
    dur = tl["ends"][i] - starts[i]
    line = plan["script"][i]
    spec = scenes.staged(line["scene"], i, plan)
    inverted = spec["type"] in scenes.INVERTED
    c = Canvas(w, h, inverted)
    scenes.SCENES[spec["type"]](c, spec, lt, dur, {"load": load})
    shakes = [(e["t"], e["shake"]) for e in tl["events"] if e["line"] == i and e.get("shake")]
    v = style.VARIANTS[plan.get("style_variant", "A")]
    im = _camera(c.im, i, lt, dur, shakes, (w, h), punch=v["punch"], drift=v["drift"], opening=v["open"])
    if lt < tl["durs"][i] + 0.12:
        subtitles.draw(im, line["cap"], lt, tl["durs"][i], inverted, gaps=tl.get("pauses", [None] * (i + 1))[i],
                       say=line.get("say"), words=tl.get("words", [None] * (i + 1))[i])
    for k, (part, size) in enumerate(source_rows(plan["source_line"], w - 80, 26)):
        ImageDraw.Draw(im).text((w / 2, style.SOURCE_Y + 32 * k), part, font=font(size, "Medium"),
                                fill=(150, 150, 150) if inverted else MUTED, anchor="mm")
    if plan.get("motion") == "dynamic":
        p = wipe_phase(tl, t)
        if p is not None:
            _wipe(im, p)
    return _title_bar(im, plan, inverted) if plan.get("title_bar") else im
