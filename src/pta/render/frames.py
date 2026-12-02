"""Timeline and frame rendering. Pure function of (resolved plan, durations, datasets):
the same inputs always give byte-identical frames."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

from PIL import Image, ImageDraw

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
        for e in scenes.events(line["scene"], ends[i] - starts[i]):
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
    spec = line["scene"]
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
    d.text((x, 92), "PRICE TAG ATLAS", font=font(24, "Bold"), fill=soft, anchor="lm")
    chs = chapters(plan)
    k = max((j for j, (first, _) in enumerate(chs) if first <= i), default=None)
    if k is not None:
        first, title = chs[k]
        a = style.ease((t - tl["starts"][first]) / 0.35)  # slide in when the chapter starts
        dx = (1 - a) * -40
        d.text((x + dx, 190), f"PART {k + 1} OF {len(chs)}", font=font(28, "Bold"), fill=style.mix(im.getpixel((5, 5)), style.RED, a), anchor="lm")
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
    spec = line["scene"]
    inverted = spec["type"] in scenes.INVERTED
    c = Canvas(w, h, inverted)
    scenes.SCENES[spec["type"]](c, spec, lt, dur, {"load": load})
    shakes = [(e["t"], e["shake"]) for e in tl["events"] if e["line"] == i and e.get("shake")]
    v = style.VARIANTS[plan.get("style_variant", "A")]
    im = _camera(c.im, i, lt, dur, shakes, (w, h), punch=v["punch"], drift=v["drift"], opening=v["open"])
    if lt < tl["durs"][i] + 0.12:
        subtitles.draw(im, line["cap"], lt, tl["durs"][i], inverted, gaps=tl.get("pauses", [None] * (i + 1))[i],
                       say=line.get("say"), words=tl.get("words", [None] * (i + 1))[i])
    for k, (part, size) in enumerate(source_rows(plan["source_line"], w - 80, 24)):
        ImageDraw.Draw(im).text((w / 2, style.SOURCE_Y + 30 * k), part, font=font(size, "Medium"),
                                fill=(150, 150, 150) if inverted else MUTED, anchor="mm")
    return im
