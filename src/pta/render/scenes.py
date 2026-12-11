"""Scene library. Each scene type is a reusable *tool*; what makes a video unique is the
data, the question and the conclusion in its plan (CLAUDE.md 6).

A scene function draws one frame: fn(canvas, spec, lt, dur, ctx) where lt is seconds since
the scene started. `events(spec, dur)` lists the moments that deserve a sound or a shake.
"""
from __future__ import annotations

import re
from typing import Callable

from PIL import Image, ImageDraw

from .. import lang
from ..calc import pct_change, shift_month
from .style import (COLORS, SHADOW, CREAM, DKGREEN, GREEN, GRID, INK, MUTED, RED, SOFT, SS, Canvas, back, ease,
                    font, lerp, mix)

Ctx = dict  # {"load": Callable[[str], Series]}


def _col(name: str | None, default=INK):
    return COLORS.get(name, default) if name else default


NOTE_SIZE = 40  # notes and subs were 30-32 px: unreadable on a phone (preset 10)
TITLE_FLOOR = 42  # titles shrink to fit, but never below a size a phone can show; longer ones fail the layout check


def _fit(text: str, size: float, weight: str = "Black", max_w: float = 940, floor: float = 0) -> float:
    """Largest size up to `size` at which the text fits the frame width (never below `floor`)."""
    return max(floor, min(size, size * max_w / max(font(size * SS, weight).getlength(text) / SS, 1)))


def _fmt(fmt: str, v: float) -> str:
    return fmt.format(v)


# Opening tempo (preset 10). The first line of a video plays its entrance animations faster, so the result is on
# screen within about a second instead of three to eight. Shorts-feed data (s004, 2026-12-05): 90.5% swiped away,
# and the first picture stood still with no answer on it for 4-8 s. Only timing changes; what is drawn does not.
OPEN_TEMPO = 0.45


def staged(spec: dict, i: int, plan: dict | None = None) -> dict:
    """The scene spec as it is drawn on line `i`: the opening line gets the opening tempo, and the opening of a
    two-place comparison short is drawn as the VS scoreboard (preset 11, `vs_opening`)."""
    if i != 0:
        return spec
    return {**(vs_opening(plan, spec) if plan is not None else spec), "_open": True}


def _tempo(sp: dict) -> float:
    return OPEN_TEMPO if sp.get("_open") else 1.0


def _note(c: Canvas, y: float, text: str, colour=SOFT) -> None:
    """A context note (base year, unit, 'for illustration'): readable on a phone, shrinks to fit, never clipped."""
    c.text(c.cx, y, text, _fit(text, NOTE_SIZE, "SemiBold", max_w=940, floor=24), colour, "SemiBold")


# ---------------------------------------------------------------- bill
def bill(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    val = str(sp.get("value", "100"))
    bite = float(sp.get("bite_pct", 0)) / 100
    at = float(sp.get("bite_at", 0.55)) * _tempo(sp)
    sc = lerp(0.7, 1, back(lt / 0.35)) if sp.get("pop") and not sp.get("_open") else 1.0
    w, h = 820 * sc, 370 * sc
    cx, cy = c.cx, 800
    x0, y0 = cx - w / 2, cy - h / 2
    torn = bite > 0 and lt >= at  # the bill is whole until the moment the lost part tears off
    cut = x0 + w * (1 - bite) if torn else x0 + w
    c.rect(x0, y0 + 14, cut, y0 + h + 14, fill=SHADOW, rad=22)  # paper-cut shadow
    c.rect(x0, y0, cut, y0 + h, fill=GREEN, rad=22)
    for k in range(1, 8):  # fine engraved lines, like a real note
        yy = y0 + 16 + k * (h - 32) / 8
        c.line([(x0 + 150 * sc, yy), (min(cut - 30, x0 + w - 150 * sc), yy)], mix(GREEN, DKGREEN, 0.28), 2)
    c.rect(x0 + 16, y0 + 16, cut - 16, y0 + h - 16, outline=DKGREEN, width=4, rad=14)
    if cx - w * 0.12 + 110 * sc < cut - 16:  # the seal, if that part of the bill is still there
        c.ring(cx - w * 0.12, cy, 110 * sc, DKGREEN, 6)
        c.text(cx - w * 0.12, cy, val, 110 * sc, CREAM)
    if x0 + 140 < cut:
        corner = lang.get()["money"]["bill_corner"].format(val)  # "$100" / "₩10000"
        c.text(x0 + 70, y0 + 60, corner, 40 * sc, CREAM)
        c.text(x0 + 70, y0 + h - 60, corner, 40 * sc, CREAM)
    if torn:
        fall = ease((lt - at) / 1.1)
        cw = w * bite
        label = sp.get("bite_label", "")
        # What was lost stays marked where it was once the piece has dropped away: an outline with the amount in it.
        # Without it the settled frame showed a shorter bill and no number (l004 visual review, 2026-12-01).
        if fall > 0.35:
            c.rect(cut + 12, y0, x0 + w, y0 + h, outline=RED, width=4, rad=22)
            c.text((cut + 12 + x0 + w) / 2, cy, label, _fit(label, 64, max_w=cw - 42), RED)
        piece = Image.new("RGBA", (int(cw * SS), int(h * SS)), (0, 0, 0, 0))
        pd = ImageDraw.Draw(piece)
        pd.rounded_rectangle((0, 0, cw * SS - 1, h * SS - 1), radius=22 * SS, fill=RED + (255,))
        pd.text((cw * SS / 2, h * SS / 2), label, font=font(_fit(label, 64, max_w=cw - 30) * SS), fill=CREAM + (255,), anchor="mm")
        piece = piece.rotate(-25 * fall, expand=True, resample=Image.BICUBIC)
        c.im.paste(piece, (int((cut + 12 + 40 * fall) * SS), int((y0 - c.oy + 1500 * fall ** 2) * SS)), piece)
    note = sp.get("note")
    note_at = float(sp.get("note_at", 0.0)) * _tempo(sp)
    if note and lt > note_at:
        _note(c, 1110, note, mix(CREAM, SOFT, ease((lt - note_at) / 0.25)))


def bill_events(sp: dict, dur: float) -> list[dict]:
    if not sp.get("bite_pct"):
        return []
    at = float(sp.get("bite_at", 0.55)) * _tempo(sp)
    return [{"t": at, "sfx": "rip"}, {"t": at, "sfx": "thump", "gain": 0.5, "shake": 14}]


# ---------------------------------------------------------------- unit grid
GRID_ADD_SECS, GRID_FADE_SECS = 1.1, 1.6


def unit_grid(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    base, add, fade = int(sp.get("base", 100)), int(sp.get("add", 0)), int(sp.get("fade", 0))
    k = _tempo(sp)
    rp = ease(lt / (GRID_ADD_SECS * k)) if add else 0.0
    fp = ease((lt - float(sp.get("fade_delay", 0)) * k) / (GRID_FADE_SECS * k)) if fade else 0.0
    appear = ease(lt / (1.2 * k)) if sp.get("appear") else 1.0
    size, pitch = 47, 54
    x0, y0 = c.cx - (10 * pitch - 7) / 2, 390
    if sp.get("label"):
        c.text(c.cx, 280, sp["label"], _fit(sp["label"], 60, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    if sp.get("note") and lt > 1.0 * k:
        c.text(c.cx, 340, sp["note"], _fit(sp["note"], 36, "SemiBold", floor=24), SOFT, "SemiBold")
    total = base + add
    for k in range(total):
        row, col = divmod(k, 10)
        x, y = x0 + col * pitch, y0 + row * pitch
        if k < base:
            a = ease((appear * (base + 6) - k) / 6)
            if a <= 0:
                continue
            g = size * a
            o = (size - g) / 2
            if fade and k >= base - fade and fp > 0:
                p = ease(fp * 1.6 - (base - 1 - k) / fade * 0.6)
                c.rect(x + o, y + o, x + o + g, y + o + g, fill=mix(GREEN, CREAM, p), outline=mix(GREEN, MUTED, p), width=3, rad=8)
            else:
                c.rect(x + o, y + o + 4, x + o + g, y + o + g + 4, fill=SHADOW, rad=8)
                c.rect(x + o, y + o, x + o + g, y + o + g, fill=GREEN, rad=8)
        else:
            a = back((rp * add - (k - base)) / 2.5) if rp > 0 else 0
            if a <= 0:
                continue
            g = size * min(a, 1.15)
            o = (size - g) / 2
            c.rect(x + o, y + o + 4, x + o + g, y + o + g + 4, fill=SHADOW, rad=8)
            c.rect(x + o, y + o, x + o + g, y + o + g, fill=RED, rad=8)
    bottom = y0 + ((total - 1) // 10 + 1) * pitch
    ctr = sp.get("counter")
    if ctr:
        p = rp if add else fp
        v = lerp(float(ctr["from"]), float(ctr["to"]), p)
        colr = RED if add and rp > 0.05 else GREEN
        c.text(c.cx, bottom + 90, f"{ctr.get('prefix', '')}{v:.0f}{ctr.get('suffix', '')}", 120, colr)
    if sp.get("sub") and (fp > 0.6 or not fade):
        c.text(c.cx, bottom + 180, sp["sub"], _fit(sp["sub"], 52, "Bold", floor=30), SOFT, "Bold")


def unit_grid_events(sp: dict, dur: float) -> list[dict]:
    ev: list[dict] = []
    k = _tempo(sp)
    if sp.get("add"):
        ev.append({"t": 0.0, "sfx": "thump", "gain": 0.6, "shake": 10})
        ev.append({"t": 0.0, "sfx": "blips", "n": int(sp["add"]), "secs": GRID_ADD_SECS * k, "f0": 900, "df": 25})
    if sp.get("fade"):
        ev.append({"t": float(sp.get("fade_delay", 0)) * k, "sfx": "blips", "n": int(sp["fade"]), "secs": GRID_FADE_SECS * k, "f0": 700, "df": -12})
    return ev


# ---------------------------------------------------------------- bars
BAR_GROW = 1.4      # seconds a bar takes to reach its value when the line is long enough
BAR_SETTLE = 0.55   # every bar has landed by this share of the line, so the final number is held on screen


def bar_timing(sp: dict, dur: float) -> tuple[list[float], float]:
    """(delay per bar, grow seconds), squeezed so the last bar lands by BAR_SETTLE of the line.

    The first real short (s003) cut away while a bar was still counting, so a wrong number was on screen.
    """
    t = _tempo(sp)
    delays = [float(b.get("delay", 0)) * t for b in sp["bars"]]
    grow = BAR_GROW * t
    k = min(1.0, dur * BAR_SETTLE / (max(delays) + grow))
    return [d * k for d in delays], grow * k


def bar_layout(sp: dict) -> dict:
    """Where bar_compare puts everything, in virtual canvas pixels, with every bar fully grown. The drawing code below and the
    graph-integrity check (agents/graph_check.py) both read this, so the check can never drift from what is drawn."""
    bars = sp["bars"]
    vmax = float(sp.get("max") or max(float(b["value"]) for b in bars))
    full = 840.0  # px for vmax
    n = len(bars)
    step = min(340, 900 / n) if n <= 3 else 800 / n
    top = (560 if n <= 2 else 500) if n <= 3 else 440
    bh = (150 if n <= 2 else 130) if n <= 3 else step * 0.45  # bar thickness
    by = 62 if n <= 3 else 34                                  # bar offset below its label
    lab, num = (58, 96 if n <= 2 else 84) if n <= 3 else (40, 60)
    rows = []
    for k, b in enumerate(bars):
        y = top + k * step
        v = float(b["value"])
        rows.append({"label": b["label"], "value": v, "color": b.get("color"), "y": y, "bar_y0": y + by, "bar_y1": y + by + bh,
                     "x0": 120.0, "track_x1": 120 + full, "full_len": full * v / vmax})
    return {"vmax": vmax, "full": full, "x0": 120.0, "fmt": sp.get("fmt", "{:.0f}"), "step": step, "bh": bh, "by": by,
            "label_size": lab, "num_size": num, "rows": rows}


def bar_compare(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    title = sp.get("title", "")
    c.text(c.cx, 390, title, _fit(title, 62, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    g = bar_layout(sp)
    full, fmt, by, bh, lab, num = g["full"], g["fmt"], g["by"], g["bh"], g["label_size"], g["num_size"]
    delays, grow = bar_timing(sp, dur)
    for k, (b, r) in enumerate(zip(sp["bars"], g["rows"])):
        y = r["y"]
        p = ease((lt - delays[k]) / grow)
        v = r["value"]
        length = r["full_len"] * p
        colr = _col(b.get("color"))
        c.text(120, y, b["label"], lab, INK, "Bold", "lm")
        c.rect(120, y + by, 120 + full, y + by + bh, fill=mix(CREAM, GRID, 0.7), rad=16)  # track: shows how far the bar could go
        c.rect(120, y + by + 8, 120 + max(length, 1), y + by + bh + 8, fill=SHADOW, rad=16)
        c.rect(120, y + by, 120 + max(length, 1), y + by + bh, fill=colr, rad=16)
        if p > 0.05:
            label = _fmt(fmt, v * p)
            size = _fit(label, num, "Black", 800)
            if 120 + length + 24 + font(size * SS).getlength(label) / SS > c.w - 40:  # keep inside the frame
                c.text(120 + length - 24, y + by + bh / 2, label, size, CREAM, "Black", "rm")
            else:
                c.text(120 + length + 24, y + by + bh / 2, label, size, colr, "Black", "lm")


def bar_compare_events(sp: dict, dur: float) -> list[dict]:
    """A tick as each bar starts to grow and a chime when its number lands."""
    delays, grow = bar_timing(sp, dur)
    ev = []
    for k, d in enumerate(delays):
        ev.append({"t": d, "sfx": "rise", "secs": grow, "gain": 0.5})
        ev.append({"t": d + grow, "sfx": "chime", "gain": 0.8, "step": k})
    return ev


# ---------------------------------------------------------------- line chart
def _series(sp: dict, ctx: Ctx) -> list[tuple[str, float]]:
    raw = ctx["load"](sp["dataset"])
    out, ym = [], sp["from"]
    tr = sp.get("transform", "level")
    while ym <= sp["to"]:
        try:
            if tr == "yoy":
                out.append((ym, pct_change(raw, ym, 12)))
            elif tr == "index":
                out.append((ym, raw[ym] / raw[sp["base"]] * 100))
            else:
                out.append((ym, raw[ym]))
        except KeyError:
            pass  # missing month (e.g. 2025-10): leave a gap rather than interpolate
        ym = shift_month(ym, 1)
    return out


def _months(a: str, b: str) -> int:
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


def line_axes(sp: dict) -> tuple:
    """(x0, x1, y0, y1, X(month) -> x, Y(value) -> y) of line_chart in virtual canvas pixels. Shared by the drawing and agents/graph_check.py."""
    x0, x1, y0, y1 = 170, 940, 420, 1150
    ymin, ymax = sp["y"]
    span = _months(sp["from"], sp["to"])
    X: Callable[[str], float] = lambda ym: lerp(x0, x1, _months(sp["from"], ym) / span)
    Y: Callable[[float], float] = lambda v: lerp(y1, y0, (v - ymin) / (ymax - ymin))
    return x0, x1, y0, y1, X, Y


def line_chart(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    c.text(c.cx, 300, sp.get("title", ""), _fit(sp.get("title", ""), 58, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    ser = _series(sp, ctx)
    k = _tempo(sp)
    x0, x1, y0, y1, X, Y = line_axes(sp)
    ymin, ymax = sp["y"]
    fmt = sp.get("fmt", "{:.0f}")
    for v in sp["ticks"]:
        c.line([(x0, Y(v)), (x1, Y(v))], GRID, 3)
        c.text(x0 - 18, Y(v), _fmt(fmt, v), 34, SOFT, "SemiBold", "rm")
    for yr in sp.get("xticks", []):
        c.text(X(f"{yr}-01"), y1 + 42, f"'{str(yr)[2:]}", 34, SOFT, "SemiBold")
    start = float(sp.get("draw_from", 0.0))
    p = start + (1 - start) * ease(lt / (float(sp.get("draw_secs", 3.0)) * k))
    n = max(2, int(len(ser) * p))
    shown = ser[:n]
    pts = [(X(ym), Y(v)) for ym, v in shown]
    hl = sp.get("hl_from")
    c.poly(pts + [(pts[-1][0], y1), (pts[0][0], y1)], mix(CREAM, RED if hl else INK, 0.07))  # soft area under the line
    if hl:
        a = [q for q, (ym, _) in zip(pts, shown) if ym <= hl]
        b = [q for q, (ym, _) in zip(pts, shown) if ym >= hl]
        if len(a) > 1:
            c.line(a, INK, 9)
        if len(b) > 1:
            c.line(b, RED, 12)
    else:
        c.line(pts, INK, 9)
    c.dot(*pts[-1], 12, RED if hl else INK)
    mark = sp.get("mark")
    if mark and shown[-1][0] >= mark["date"]:
        mv = dict(ser)[mark["date"]]
        a = back((lt - float(mark["at"]) * k) / 0.4)
        c.dot(X(mark["date"]), Y(mv), 18 * max(a, 0), RED)
        if a > 0:
            c.text(X(mark["date"]) + float(mark.get("dx", 0)), Y(mv) - 75 + float(mark.get("dy", 0)), mark["label"], 84 * min(a, 1.1), RED)
        if mark.get("caption") and lt > float(mark["at"]) * k + 1.2:
            c.text(c.cx, 1260, mark["caption"], 44, INK, "Black")
    call = sp.get("callout")
    if call and lt > float(call["at"]) * k:
        a = back((lt - float(call["at"]) * k) / 0.35)
        size = 46 * min(a, 1.1)
        tw = font(46 * SS).getlength(call["text"]) / SS
        bx = float(call.get("x", 420))
        c.rect(bx - tw / 2 - 30, 470, bx + tw / 2 + 30, 600, fill=INK, rad=16)
        c.text(bx, 535, call["text"], size, CREAM)


def line_chart_events(sp: dict, dur: float) -> list[dict]:
    m = sp.get("mark")
    return [{"t": float(m["at"]) * _tempo(sp), "sfx": "thump", "gain": 0.7, "shake": 16}] if m else []


# ---------------------------------------------------------------- big number
def big_number(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    if sp.get("kicker"):
        c.text(c.cx, 600, sp["kicker"], _fit(sp["kicker"], 66, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    count = _count_secs(sp, dur)  # the number has stopped moving well before the cut
    counts = sp.get("count", True) and count > 0  # count=false: years, labels; the opening number does not count
    v = float(sp["value"]) * (ease(lt / count) if counts else 1.0)  # (a "+$0" first frame says nothing, or worse)
    label = _fmt(sp.get("fmt", "{:.0f}"), v)
    final = _fmt(sp.get("fmt", "{:.0f}"), float(sp["value"]))
    size = min(290, 290 * 940 / max(font(290 * SS).getlength(final) / SS, 1))
    pop = lerp(0.8, 1, back(lt / 0.2)) if sp.get("_open") else back(lt / 0.3)  # opening: the number is there from frame one
    c.text(c.cx, 820, label, size * pop, _col(sp.get("color"), RED))
    sub_at = min(1.0, dur * 0.35) * _tempo(sp)
    if sp.get("sub") and lt > sub_at:
        a = ease((lt - sub_at) / 0.3)
        size = _fit(sp["sub"], 58, "Bold", max_w=840)
        tw = font(size * SS, "Bold").getlength(sp["sub"]) / SS
        px, py = 44, 20 + size * 0.5
        c.rect(c.cx - tw / 2 - px + 4, 1070 - py + 8, c.cx + tw / 2 + px + 4, 1070 + py + 8, fill=SHADOW, rad=26)
        c.rect(c.cx - tw / 2 - px, 1070 - py, c.cx + tw / 2 + px, 1070 + py, fill=INK, rad=26)  # badge: the takeaway in a pill
        c.text(c.cx, 1070, sp["sub"], size, mix(INK, CREAM, a), "Bold")
    ul = ease((lt - 0.25) / 0.45)  # a stroke under the number, drawn left to right
    if ul > 0 and label:
        half = min(470, font(size * SS).getlength(label) / SS / 2)
        c.line([(c.cx - half, 972), (c.cx - half + 2 * half * ul, 972)], INK, 8)


def _count_secs(sp: dict, dur: float) -> float:
    """Seconds the number counts up for. The opening line shows its true number from frame one (0)."""
    return 0.0 if sp.get("_open") else min(0.9, dur * 0.4)


def big_number_events(sp: dict, dur: float) -> list[dict]:
    ev = [{"t": 0.0, "sfx": "thump", "gain": 0.7, "shake": 16}]
    if sp.get("count", True):  # chime when the count-up stops on the real value
        ev.append({"t": _count_secs(sp, dur), "sfx": "chime", "gain": 0.9, "step": 2})
    return ev


# ---------------------------------------------------------------- rehook (inverted card)
def rehook(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    a = back(lt / 0.3)
    lines = sp["lines"]
    for k, s in enumerate(lines):
        y = 860 - 76 * (len(lines) - 1) + 152 * k
        c.text(c.cx, y, s, _fit(s, 132) * a, RED if k == len(lines) - 1 else CREAM)


def rehook_events(sp: dict, dur: float) -> list[dict]:
    return [{"t": 0.0, "sfx": "thump", "gain": 1.0, "shake": 20}]


# ---------------------------------------------------------------- stack bar (paycheck split)
def stack_layout(sp: dict) -> dict:
    """Final (fully grown) geometry of stack_bar in virtual canvas pixels; shared by the drawing and agents/graph_check.py."""
    total = float(sp["total"]["value"])
    x0, x1, y0, y1 = 120, 960, 520, 660
    parts, x = [], float(x0)
    for k, part in enumerate(sp["parts"]):
        v = float(part["value"])
        w = (x1 - x0) * v / total
        parts.append({"label": part["label"], "value": v, "color": part.get("color"), "default_color": "accent" if k == 0 else "ink",
                      "x0": x, "x1": x + w, "legend_y": 770 + k * 150})
        x += w
    return {"total": total, "fmt": sp.get("fmt", lang.get()["money"]["fmt"]), "x0": x0, "x1": x1, "y0": y0, "y1": y1, "parts": parts}


def stack_bar(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    c.text(c.cx, 300, sp.get("title", ""), _fit(sp.get("title", ""), 60, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    fmt = sp.get("fmt", lang.get()["money"]["fmt"])
    total = float(sp["total"]["value"])
    x0, x1, y0, y1 = 120, 960, 520, 660
    c.text(x0, 440, sp["total"]["label"], 46, INK, "Bold", "lm")
    c.text(x1, 440, _fmt(fmt, total), 56, INK, "Black", "rm")
    c.rect(x0, y0, x1, y1, fill=GRID, rad=18)
    g = stack_layout(sp)
    for k, (part, gp) in enumerate(zip(sp["parts"], g["parts"])):
        p = ease((lt - _part_delay(sp, part, k)) / (0.8 * _tempo(sp)))
        v = float(part["value"])
        x, w = gp["x0"], gp["x1"] - gp["x0"]
        colr = _col(part.get("color"), RED if k == 0 else INK)
        if p > 0:
            c.rect(x, y0, x + w * p, y1, fill=colr, rad=18 if k == 0 else 0)
            ry = 770 + k * 150
            a = back(p)
            c.rect(x0, ry - 22, x0 + 44, ry + 22, fill=colr, rad=8)
            c.text(x0 + 66, ry, part["label"], 46, INK, "Bold", "lm")
            c.text(x1, ry, _fmt(fmt, v * p), 64 * min(a, 1.08), colr, "Black", "rm")
            if part.get("share"):
                c.text(x1, ry + 60, lang.get()["text"]["share_of_pay"].format(v / total * 100 * p), 36, SOFT, "SemiBold", "rm")
    if sp.get("note") and lt > float(sp.get("note_at", 2.5)) * _tempo(sp):
        _note(c, 1250, sp["note"])


def _part_delay(sp: dict, part: dict, k: int) -> float:
    return float(part.get("delay", 0.4 + 0.9 * k)) * _tempo(sp)


def stack_bar_events(sp: dict, dur: float) -> list[dict]:
    return [{"t": _part_delay(sp, p, k), "sfx": "thump", "gain": 0.5}
            for k, p in enumerate(sp["parts"])]


# ---------------------------------------------------------------- VS scoreboard (opening of a two-place short)
# Preset 11 (owner, 2026-12-06 KST). A short whose first line compares two places on one measure opens on both at once: two cards side by side, the true values from frame one, the winner marked and
# the title's question under them. Same numbers as the bar chart it replaces; nothing new is stated.
HIGHER_WINS = re.compile(r"\b(left|leftover|keeps?|kept|remains?|remaining|saves?|saved|spare)\b", re.I)
WIN_AT = 0.5  # seconds (before the opening tempo) until the winner is marked


def _sides(sp: dict) -> list[dict] | None:
    bars = sp.get("bars") or []
    if sp.get("type") != "bar_compare" or len(bars) != 2 or bars[0]["label"].strip().lower() == bars[1]["label"].strip().lower():
        return None
    return bars


def better_of(sp: dict) -> str | None:
    """"higher" or "lower" when the scene says which side is better off, else None (then no winner is marked).
    A plan can say so with "better"; without it only titles about money left over count (higher is better there)."""
    b = sp.get("better")
    if b in ("higher", "lower"):
        return b
    return "higher" if HIGHER_WINS.search(sp.get("title", "")) else None


def winner(sp: dict) -> int | None:
    """Index of the side that is better off, or None (direction unknown, values not numbers yet, or a tie)."""
    bars, b = _sides(sp) or sp.get("sides"), better_of(sp)
    try:
        a, c = float(bars[0]["value"]), float(bars[1]["value"])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if b is None or a == c:
        return None
    return (0 if a > c else 1) if b == "higher" else (0 if a < c else 1)


def question_of(title: str) -> str | None:
    """The question the title asks (its last sentence ending in '?'), or None."""
    parts = re.findall(r"[^.?!]*\?", title or "")
    q = parts[-1].strip() if parts else ""
    return q or None


def rounds_of(plan: dict, labels: list[str]) -> list[dict]:
    """Every two-bar comparison in the script between the same two places that says which side is better, in script
    order, as rounds of the scoreboard. Only drawn when there are two or more (one round is the opening itself)."""
    key = [x.strip().lower() for x in labels]
    out, seen = [], set()
    for line in plan["script"]:
        sp = line["scene"]
        sides = _sides(sp)
        if not sides or [b["label"].strip().lower() for b in sides] != key or sp.get("better") not in ("higher", "lower"):
            continue
        w, label = winner(sp), sp.get("round") or sp.get("title", "")
        vals = tuple(float(b["value"]) for b in sides) if w is not None else None
        if w is not None and label.strip().lower() not in seen and vals not in seen:  # a comparison shown twice is one round
            seen |= {label.strip().lower(), vals}
            out.append({"label": label, "winner": w})
    return out if len(out) >= 2 else []


def vs_opening(plan: dict | None, spec: dict) -> dict:
    """The opening scene as drawn: a VS scoreboard when the plan is a short whose first scene compares two places,
    else the scene unchanged. The plan file keeps its own scene; only the picture changes (preset 11)."""
    sides = _sides(spec)
    if not plan or plan.get("format") != "short" or not sides:
        return spec
    q = None if plan.get("title_bar") else question_of((plan.get("titles") or [""])[0])  # the band already asks it
    return {"type": "vs_board", "title": spec.get("title", ""), "fmt": spec.get("fmt", "{:.0f}"), "sides": sides,
            "better": better_of(spec), "winner": winner(spec), "question": q,
            "rounds": rounds_of(plan, [b["label"] for b in sides])[:1]}  # only the round this line plays: later rounds are not decided on screen yet


def _vs_win_at(sp: dict) -> float:
    return WIN_AT * _tempo(sp)


def vs_board(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    title = sp.get("title", "")
    if title:
        c.text(c.cx, 380, title, _fit(title, 56, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    sides, fmt, win, rounds = sp["sides"], sp.get("fmt", "{:.0f}"), sp.get("winner"), sp.get("rounds") or []
    pop = lerp(0.85, 1, back(lt / 0.2)) if sp.get("_open") else back(lt / 0.3)
    marked = win is not None and lt >= _vs_win_at(sp)
    a = back((lt - _vs_win_at(sp)) / 0.3) if marked else 0.0
    score = [sum(r["winner"] == k for r in rounds) for k in (0, 1)] if rounds else None
    y0, y1, gap = 460, 900, 36
    cw = (c.w - 2 * 60 - gap) / 2
    values = [_fmt(fmt, float(b["value"])) for b in sides]
    inner = cw - 120  # clear of the VS seal that sits on the cards' inner edges
    num = min(_fit(v, 120, "Black", max_w=inner) for v in values)  # one size for both: neither looks bigger by type
    for k, b in enumerate(sides):
        x0 = 60 + k * (cw + gap)
        x1, mid = x0 + cw, x0 + cw / 2
        won, lost = marked and win == k, marked and win != k
        ink = RED if won else (mix(INK, MUTED, 0.5) if lost else INK)
        c.rect(x0, y0 + 12, x1, y1 + 12, fill=SHADOW, rad=28)
        c.rect(x0, y0, x1, y1, fill=CREAM, outline=RED if won else INK, width=10 if won else 5, rad=28)
        c.text(mid, y0 + 80, b["label"], _fit(b["label"], 60, "Bold", max_w=inner, floor=30), INK, "Bold")
        if score is not None:
            c.text(mid, y0 + 190, str(score[k]), 110 * pop, ink, "Black")
            c.text(mid, y0 + 300, values[k], min(72, num) * pop, ink, "Black")
        else:
            c.text(mid, y0 + 240, values[k], num * pop, ink, "Black")
        if won:  # the winner's ribbon drops onto its card
            tag = lang.get()["text"]["wins"]
            c.rect(mid - 110, y1 - 30 - 40 * min(a, 1.1), mid + 110, y1 + 50 - 40 * min(a, 1.1), fill=RED, rad=20)
            c.text(mid, y1 + 10 - 40 * min(a, 1.1), tag, 52, CREAM, "Black")
    c.dot(c.cx, (y0 + y1) / 2, 62, INK)  # VS seal where the two cards meet
    c.text(c.cx, (y0 + y1) / 2, lang.get()["text"]["vs"], 54, CREAM, "Black")
    y = y1 + 90
    for r in rounds[:3]:  # round chips: the measure, a dot on the side that came out ahead
        c.text(c.cx, y, r["label"], _fit(r["label"], 36, "SemiBold", max_w=640, floor=22), SOFT, "SemiBold")
        for k, x in enumerate((140, c.w - 140)):
            c.dot(x, y, 16, RED if r["winner"] == k else GRID)
        y += 58
    q = sp.get("question")
    if q:
        size = _fit(q, 64, "Black", max_w=960, floor=TITLE_FLOOR)
        c.text(c.cx, max(y + 30, 1060), q, size, INK, "Black")


def vs_board_events(sp: dict, dur: float) -> list[dict]:
    ev = [{"t": 0.0, "sfx": "thump", "gain": 0.7, "shake": 12}]
    if sp.get("winner") is not None:
        ev.append({"t": _vs_win_at(sp), "sfx": "chime", "gain": 0.9, "step": 2})
    return ev


# ---------------------------------------------------------------- text card (steps, closing lines)
def text_card(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    lines = sp["lines"]
    if sp.get("kicker"):
        c.text(c.cx, 420, sp["kicker"], _fit(sp["kicker"], 56, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    step = float(sp.get("step", 0.9)) * _tempo(sp)
    size = float(sp.get("size", 84))
    for k, s in enumerate(lines):
        a = back((lt - k * step) / 0.3)
        if a <= 0:
            continue
        fit = min(size, size * 900 / max(font(size * SS).getlength(s) / SS, 1))
        y = 790 - (size * 1.35) * (len(lines) - 1) / 2 + size * 1.35 * k
        c.text(c.cx, y, s, fit * min(a, 1.08), RED if k == len(lines) - 1 else INK)


def text_card_events(sp: dict, dur: float) -> list[dict]:
    step = float(sp.get("step", 0.9)) * _tempo(sp)
    return [{"t": k * step, "sfx": "thump", "gain": 0.45} for k in range(len(sp["lines"]))]


# ---------------------------------------------------------------- kinetic type (dynamic layer L1, opt-in)
# Words arrive one after another (slide up, settle) and the key phrase gets a marker sweep behind it. Pure drawing on
# the same paper and type as every other scene, so it works in any language bundle; nothing existing changes.
KINETIC_STEP = 0.16     # seconds between words
KINETIC_IN = 0.28       # seconds a word takes to land


def kinetic_layout(sp: dict) -> dict:
    """Rows, type size and where each word sits once every word has landed (virtual px). Shared with the screen check.
    Rows are balanced (the widest row as narrow as it can be) and never break inside the key phrase when another break
    fits, so a key phrase is not split over two rows and no row is a lone word."""
    from itertools import combinations
    words = sp["text"].split()
    n = len(words)
    max_w = 920.0
    key = set(range(int(sp.get("key_from", -1)), int(sp.get("key_to", -1)) + 1)) if "key_from" in sp else set()
    size = float(sp.get("size", 104))
    while True:
        f = font(size * SS)
        sp_w = f.getlength(" ") / SS
        ww = [f.getlength(w) / SS for w in words]

        def width(a: int, b: int) -> float:
            return sum(ww[a:b]) + sp_w * (b - a - 1)

        best = None
        for r in range(1, min(int(sp.get("max_rows", 3)), n) + 1):
            for cuts in combinations(range(1, n), r - 1):
                edges = (0, *cuts, n)
                widest = max(width(a, b) for a, b in zip(edges, edges[1:]))
                if widest > max_w:
                    continue
                split_key = sum(1 for c in cuts if c - 1 in key and c in key)
                lone = sum(1 for a, b in zip(edges, edges[1:]) if b - a == 1 and n > 2)
                cost = (1,) if r == 1 else (2, split_key, lone, r, widest)
                if best is None or cost < best[0]:
                    best = (cost, edges)
            if best is not None and best[0][0] == 1:
                break
        if best is not None or size <= 56:
            break
        size -= 4
    edges = best[1] if best else (0, n)
    rows = [(list(range(a, b)), width(a, b)) for a, b in zip(edges, edges[1:])]
    lh = size * 1.28
    y0 = float(sp.get("y", 820)) - lh * (len(rows) - 1) / 2
    placed = []
    for r, (idx, w) in enumerate(rows):
        x = 540 - w / 2
        for k in idx:
            placed.append({"k": k, "word": words[k], "x": x, "w": ww[k], "y": y0 + r * lh, "key": k in key})
            x += ww[k] + sp_w
    return {"size": size, "lh": lh, "words": placed, "rows": len(rows)}


def kinetic(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    g = kinetic_layout(sp)
    size, step = g["size"], KINETIC_STEP * _tempo(sp)
    if sp.get("kicker"):
        c.text(c.cx, g["words"][0]["y"] - g["lh"] - 10, sp["kicker"], _fit(sp["kicker"], 56, "Bold", floor=TITLE_FLOOR), SOFT, "Bold")
    keys = [w for w in g["words"] if w["key"]]
    if keys:  # marker sweep behind the key words, once they have all landed
        at = (max(w["k"] for w in keys) + 1) * step + 0.1
        p = ease((lt - at) / 0.35)
        if p > 0:
            for row_y in sorted({w["y"] for w in keys}):
                row = [w for w in keys if w["y"] == row_y]
                x0, x1 = row[0]["x"] - 14, row[-1]["x"] + row[-1]["w"] + 14
                c.rect(x0, row_y - size * 0.42, x0 + (x1 - x0) * p, row_y + size * 0.48, fill=mix(CREAM, RED, 0.22), rad=10)
    for w in g["words"]:
        a = ease((lt - w["k"] * step) / KINETIC_IN)
        if a <= 0:
            continue
        dy = (1 - a) * 46
        colr = RED if w["key"] else INK
        c.text(w["x"], w["y"] + dy, w["word"], size * lerp(0.9, 1.0, a), mix(CREAM, colr, a), "Black", "lm")


def kinetic_events(sp: dict, dur: float) -> list[dict]:
    step = KINETIC_STEP * _tempo(sp)
    n = len(sp["text"].split())
    ev = [{"t": k * step, "sfx": "tick", "f": 760 + 18 * k, "gain": 0.7} for k in range(n)]
    if "key_from" in sp:
        ev.append({"t": (int(sp["key_to"]) + 1) * step + 0.1, "sfx": "swish", "secs": 0.3, "gain": 0.5})
    return ev


# ---------------------------------------------------------------- rolling number (dynamic layer L1, opt-in)
ROLL_SECS = 1.1   # the last digit lands by then (the opening line: at OPEN_TEMPO of it)


def _roll_at(sp: dict, k: int, n: int) -> float:
    return (0.25 + (ROLL_SECS - 0.25) * (k + 1) / max(n, 1)) * _tempo(sp)


def roll_number(c: Canvas, sp: dict, lt: float, dur: float, ctx: Ctx) -> None:
    """Each digit spins like a counter wheel and stops in turn, left to right; signs and separators stand still."""
    final = _fmt(sp.get("fmt", "{:.0f}"), float(sp["value"]))
    if sp.get("kicker"):
        c.text(c.cx, 600, sp["kicker"], _fit(sp["kicker"], 66, "Bold", floor=TITLE_FLOOR), INK, "Bold")
    size = min(260, 260 * 920 / max(font(260 * SS).getlength(final) / SS, 1))
    f = font(size * SS)
    x = c.cx - f.getlength(final) / SS / 2
    digits = [i for i, ch in enumerate(final) if ch.isdigit()]
    colr = _col(sp.get("color"), RED)
    for i, ch in enumerate(final):
        cw = f.getlength(ch) / SS
        if ch.isdigit():
            k = digits.index(i)
            stop = _roll_at(sp, k, len(digits))
            if lt < stop:  # spinning: the digit scrolls through the wheel, slowing into its value
                p = ease(lt / stop)
                pos = int(ch) + 10 * (3 - 3 * p)
                d0 = int(pos) % 10
                frac = pos - int(pos)
                c.text(x + cw / 2, 820 - frac * size * 0.9, str(d0), size, mix(CREAM, colr, 0.55))
                c.text(x + cw / 2, 820 - frac * size * 0.9 + size * 0.9, str((d0 - 1) % 10), size, mix(CREAM, colr, 0.35))
            else:
                bump = lerp(1.12, 1.0, ease((lt - stop) / 0.18))
                c.text(x + cw / 2, 820, ch, size * bump, colr)
        else:
            c.text(x + cw / 2, 820, ch, size, colr)
        x += cw
    if sp.get("sub") and lt > _roll_at(sp, len(digits) - 1, len(digits)):
        a = ease((lt - _roll_at(sp, len(digits) - 1, len(digits))) / 0.3)
        c.text(c.cx, 1070, sp["sub"], _fit(sp["sub"], 58, "Bold", max_w=900), mix(CREAM, SOFT, a), "Bold")


def roll_number_events(sp: dict, dur: float) -> list[dict]:
    final = _fmt(sp.get("fmt", "{:.0f}"), float(sp["value"]))
    n = sum(ch.isdigit() for ch in final)
    ev = [{"t": _roll_at(sp, k, n), "sfx": "tick", "f": 980 + 40 * k, "gain": 0.9} for k in range(n)]
    ev.append({"t": _roll_at(sp, n - 1, n), "sfx": "chime", "gain": 0.9, "step": 2})
    return ev


SCENES: dict[str, Callable] = {
    "bill": bill, "unit_grid": unit_grid, "bar_compare": bar_compare, "line_chart": line_chart,
    "big_number": big_number, "rehook": rehook, "stack_bar": stack_bar, "text_card": text_card, "vs_board": vs_board,
    "kinetic": kinetic, "roll_number": roll_number,
}
EVENTS: dict[str, Callable] = {
    "bill": bill_events, "unit_grid": unit_grid_events, "bar_compare": bar_compare_events, "line_chart": line_chart_events,
    "big_number": big_number_events, "rehook": rehook_events, "stack_bar": stack_bar_events,
    "text_card": text_card_events, "vs_board": vs_board_events,
    "kinetic": kinetic_events, "roll_number": roll_number_events,
}
INVERTED = {"rehook"}


def settle_time(spec: dict, dur: float) -> float | None:
    """Seconds into the line at which every animated number shows its true value. None: nothing counts up."""
    ty = spec["type"]
    if ty == "bar_compare":
        delays, grow = bar_timing(spec, dur)
        return max(delays) + grow
    if ty == "big_number":
        return _count_secs(spec, dur) if spec.get("count", True) else None
    if ty == "vs_board":  # the winner's mark is the one thing that arrives late; it must hold like a number
        return _vs_win_at(spec) + 0.3 if spec.get("winner") is not None else None
    if ty == "roll_number":
        final = _fmt(spec.get("fmt", "{:.0f}"), float(spec["value"]))
        n = sum(ch.isdigit() for ch in final)
        return _roll_at(spec, n - 1, n) + 0.18
    if ty == "stack_bar":
        return max(_part_delay(spec, part, k) for k, part in enumerate(spec["parts"])) + 0.8 * _tempo(spec)
    if ty == "unit_grid":
        return _grid_settle(spec)
    return None


def _grid_settle(sp: dict) -> float | None:
    """When the unit grid's counter shows its last value. The counter follows the squares that arrive (add) or fade
    (fade); with neither it never moves, so a counter whose two ends differ would stand on its first value for the
    whole line (s006, 2026-12-04: the counter read 1 where the scene meant 28). That case returns infinity."""
    ctr = sp.get("counter")
    if not ctr or float(ctr["from"]) == float(ctr["to"]):
        return None
    k = _tempo(sp)
    # the counter prints a whole number, so it reads its last value once the eased share passes 1 - 0.5/span
    need = max(0.0, 1 - 0.5 / abs(float(ctr["to"]) - float(ctr["from"])))
    x = 1 - (1 - need) ** (1 / 3)  # inverse of style.ease
    if int(sp.get("add", 0)):
        return x * GRID_ADD_SECS * k
    if int(sp.get("fade", 0)):
        return (float(sp.get("fade_delay", 0)) + x * GRID_FADE_SECS) * k
    return float("inf")


def events(spec: dict, dur: float) -> list[dict]:
    fn = EVENTS.get(spec["type"])
    return fn(spec, dur) if fn else []
