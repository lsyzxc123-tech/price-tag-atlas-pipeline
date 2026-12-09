"""Graph integrity check (shadow). Do the bars on screen say what the plan says? Two separate questions, two separate items:

  source "plan"  the layout the renderer was told to draw (scenes.bar_layout / stack_layout, the same numbers the drawing code
                 uses) against the resolved plan values: displayed number, bar length ratio, zero-based axis, unit, rounding,
                 negative / zero / extreme values, clipping and overlap, palette, animation end state.
  source "file"  the decoded frame of the real mp4 at a settled moment: bar and segment lengths measured from pixels
                 (colour runs along a row), compared with the same plan values. Nothing here trusts the renderer's own record.

A manifest of the first kind is NOT proof about the video; only the second kind looks at the video. Digits in the frame are
not read (no OCR dependency), so the printed number is checked from the plan side only and says so.

Covered scenes: bar_compare, stack_bar. line_chart and vs_board are listed as not checked (graph_unchecked_scenes).
Shadow only: nothing here changes a verdict, a render or an upload. Cost: 0 (FFmpeg, numpy, Pillow already in use).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from ..render import frames as rframes
from ..render import scenes, style
from .analysis import _item, _na

CHART_TYPES = ("bar_compare", "stack_bar")
UNCHECKED_TYPES = ("line_chart", "vs_board")

# thresholds: "design" hypotheses, not enforceable
REL_TOL = 0.015            # relative length error allowed on top of ABS_TOL_PX
ABS_TOL_PX = 3.0
SCALE_TOL = 0.02           # ratio tolerance (bar k / longest bar) in the frame
MIN_MEASURABLE_PX = 12.0   # a bar shorter than this has no measurable edge
TINY_BAR_PX = 8.0          # virtual px: a bar this short is invisible on a phone
MIN_HOLD_S = 0.5           # the final numbers should stay on screen at least this long before the cut
COLOUR_TOL = 40.0          # RGB distance (video codec shifts colours by a few levels)
SUM_TOL = 0.005            # stack parts may differ from the total by this share
EDGE_WINDOW_PX = 90

PALETTE = {n: tuple(getattr(style, n)) for n in ("CREAM", "INK", "RED", "GREEN", "DKGREEN", "MUTED", "SOFT", "GRID", "SHADOW")}
TRACK = tuple(style.mix(style.CREAM, style.GRID, 0.7))


# ---------------------------------------------------------------- what the plan says should be drawn

def _decimals(fmt: str) -> int:
    m = re.search(r"\{[^{}]*?\.(\d+)f", fmt)
    return int(m.group(1)) if m else 0


def _num(text: str) -> float | None:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", text)
    return float(m.group(0).replace(",", "")) if m else None


def charts(plan: dict, tl: dict) -> list[dict]:
    """Every bar chart scene as it is drawn (opening tempo and VS opening applied), with its fully grown geometry."""
    out = []
    for i, line in enumerate(plan["script"]):
        sp = scenes.staged(line["scene"], i, plan)
        ty = sp["type"]
        if ty not in CHART_TYPES:
            continue
        dur = tl["ends"][i] - tl["starts"][i]
        ch = {"line": i, "type": ty, "t": round(tl["starts"][i], 2), "t_end": round(tl["ends"][i], 2), "dur": dur, "spec": sp,
              "settle": scenes.settle_time(sp, dur)}
        ch["layout"] = scenes.bar_layout(sp) if ty == "bar_compare" else scenes.stack_layout(sp)
        out.append(ch)
    return out


def unchecked(plan: dict, tl: dict) -> list[dict]:
    return [{"t": round(tl["starts"][i], 2), "t_end": round(tl["ends"][i], 2), "line": i, "type": scenes.staged(l["scene"], i, plan)["type"]}
            for i, l in enumerate(plan["script"]) if scenes.staged(l["scene"], i, plan)["type"] in UNCHECKED_TYPES]


def manifest(plan: dict, tl: dict) -> list[dict]:
    """What the renderer meant to draw on each bar chart: written next to the render so a later reader can see the intent.
    A record of intent only: the file check below is what looks at the video."""
    res = []
    for ch in charts(plan, tl):
        L, ty = ch["layout"], ch["type"]
        base = {"line": ch["line"], "type": ty, "t": ch["t"], "t_end": ch["t_end"], "settle_s": None if ch["settle"] is None else round(ch["settle"], 3)}
        if ty == "bar_compare":
            base.update({"vmax": L["vmax"], "fmt": L["fmt"], "x0": L["x0"], "track_len": L["full"],
                         "bars": [{"label": r["label"], "value": r["value"], "text": scenes._fmt(L["fmt"], r["value"]), "color": r["color"],
                                   "len": round(r["full_len"], 3), "y0": round(r["bar_y0"], 2), "y1": round(r["bar_y1"], 2)} for r in L["rows"]]})
        else:
            base.update({"total": L["total"], "fmt": L["fmt"], "x0": L["x0"], "x1": L["x1"], "y0": L["y0"], "y1": L["y1"],
                         "parts": [{"label": p["label"], "value": p["value"], "text": scenes._fmt(L["fmt"], p["value"]), "color": p["color"],
                                    "x0": round(p["x0"], 3), "x1": round(p["x1"], 3)} for p in L["parts"]]})
        res.append(base)
    return res


def _rgb(name: str | None, default) -> tuple:
    return tuple(scenes._col(name, default))


def _label_inside(L: dict, r: dict) -> bool:
    """Same test the renderer makes: the number goes inside the bar when it would run out of the frame beside it."""
    label = scenes._fmt(L["fmt"], r["value"])
    size = scenes._fit(label, L["num_size"], "Black", 800)
    return 120 + r["full_len"] + 24 + style.font(size * style.SS).getlength(label) / style.SS > style.STAGE_W - 40


def plan_findings(plan: dict, tl: dict, canvas_w: float | None = None) -> dict[str, list[dict]]:
    """Per question, the list of problems (each with t / t_end / line and what is wrong). Empty list = nothing found."""
    f: dict[str, list[dict]] = {"values": [], "scale": [], "layout": [], "palette": [], "settle": []}
    canvas_w = canvas_w or style.STAGE_W

    def bad(q, ch, what, **kw):
        f[q].append({"t": ch["t"], "t_end": ch["t_end"], "line": ch["line"], "scene": ch["type"], "problem": what, **kw})

    for ch in charts(plan, tl):
        sp, L, ty = ch["spec"], ch["layout"], ch["type"]
        fmt = L["fmt"]
        dec = _decimals(fmt)
        if not re.search(r"[$%€£]|x\}|x$|\}\s*[A-Za-z]", fmt) and not re.search(r"[$%€£]", fmt):
            bad("values", ch, "number has no unit or currency sign in its format", fmt=fmt)
        rows = L["rows"] if ty == "bar_compare" else L["parts"]
        texts = []
        for r in rows:
            v = r["value"]
            txt = scenes._fmt(fmt, v)
            texts.append(txt)
            shown = _num(txt)
            if v != v or v in (float("inf"), float("-inf")):
                bad("values", ch, "value is not a finite number", label=r["label"])
                continue
            if v < 0:
                bad("values", ch, "negative value: a bar cannot show it (drawn as a 1 px sliver)", label=r["label"], value=v)
            if shown is None or abs(abs(shown) - abs(v)) > 0.5 * 10 ** -dec + 1e-9:
                bad("values", ch, "displayed text does not match the value", label=r["label"], value=v, shown=txt)
        if len(set(texts)) < len(texts):
            vals = [r["value"] for r in rows]
            for a in range(len(rows)):
                for b in range(a + 1, len(rows)):
                    if texts[a] == texts[b] and vals[a] != vals[b]:
                        bad("values", ch, "rounding hides a real difference: two values print the same", labels=[rows[a]["label"], rows[b]["label"]], shown=texts[a])
        if ty == "bar_compare":
            vmax = L["vmax"]
            top = max(r["value"] for r in rows)
            if vmax < top - 1e-12:
                bad("scale", ch, "axis maximum is below the largest value: the bar runs past its track", vmax=vmax, largest=top)
            if vmax <= 0:
                bad("scale", ch, "axis maximum is not positive")
            for r in rows:
                if r["value"] > 0 and 0 < r["full_len"] < TINY_BAR_PX:
                    bad("scale", ch, "bar is too short to see (extreme value against the axis)", label=r["label"], length_px=round(r["full_len"], 1))
                if abs(r["x0"] - L["x0"]) > 1e-9:
                    bad("scale", ch, "bar does not start at the axis origin", label=r["label"])
                if vmax > 0 and abs(r["full_len"] - L["full"] * r["value"] / vmax) > 0.5:
                    bad("scale", ch, "bar length is not proportional to its value", label=r["label"])
            # layout: label spill, row overlap, caption zone, frame edge
            for k, r in enumerate(rows):
                label = scenes._fmt(fmt, r["value"])
                size = scenes._fit(label, L["num_size"], "Black", 800)
                wtxt = style.font(size * style.SS).getlength(label) / style.SS
                end = 120 + r["full_len"]
                if end + 24 + wtxt > canvas_w - 40:  # the renderer puts it inside the bar
                    if r["full_len"] < wtxt + 48:
                        bad("layout", ch, "number does not fit inside its bar or beside it (spills out of the bar / frame)", label=r["label"], text_px=round(wtxt), bar_px=round(r["full_len"]))
                if k + 1 < len(rows) and r["bar_y1"] + 8 > rows[k + 1]["y"] - L["label_size"] / 2:
                    bad("layout", ch, "bar (with its shadow) touches the next row's label", label=r["label"])
            last = rows[-1]
            if plan["format"] == "short" and last["bar_y1"] + 8 > style.CAPTION_Y - 60:
                bad("layout", ch, "last bar reaches the caption zone", bottom=round(last["bar_y1"] + 8))
            # palette
            for r, b in zip(rows, sp["bars"]):
                name = b.get("color")
                if name and name not in style.COLORS:
                    bad("palette", ch, "unknown colour name silently drawn as ink", label=r["label"], colour=name)
        else:
            total = L["total"]
            ssum = sum(p["value"] for p in rows)
            if total <= 0 or abs(ssum - total) > SUM_TOL * abs(total):
                bad("scale", ch, "parts do not add up to the total: the bar does not fill (or overflows) its track", total=total, parts_sum=ssum)
            for p in rows:
                if p["value"] < 0:
                    bad("scale", ch, "negative part cannot be drawn", label=p["label"], value=p["value"])
                elif p["value"] > 0 and (p["x1"] - p["x0"]) < TINY_BAR_PX:
                    bad("scale", ch, "part is too narrow to see", label=p["label"], width_px=round(p["x1"] - p["x0"], 1))
            res = [_rgb(p["color"], PALETTE["RED"] if k == 0 else PALETTE["INK"]) for k, p in enumerate(rows)]
            for k, p in enumerate(rows):
                if p["color"] and p["color"] not in style.COLORS:
                    bad("palette", ch, "unknown colour name silently drawn as ink", label=p["label"], colour=p["color"])
                if k and res[k] == res[k - 1]:
                    bad("palette", ch, "two neighbouring parts share a colour: the boundary cannot be seen", labels=[rows[k - 1]["label"], p["label"]])
        for rgb_name in ([b.get("color") for b in sp["bars"]] if ty == "bar_compare" else [p.get("color") for p in sp["parts"]]):
            rgb = _rgb(rgb_name, PALETTE["INK"])  # an unknown name falls back to ink and is reported above
            if rgb not in PALETTE.values() and rgb not in (TRACK,):
                bad("palette", ch, "colour is not in the channel palette", colour=rgb_name)
        # animation end state: every number must sit on its true value for a while before the cut
        if ch["settle"] is not None:
            hold = ch["dur"] - ch["settle"]
            if hold < MIN_HOLD_S:
                bad("settle", ch, "final numbers are on screen for under %.1f s before the cut" % MIN_HOLD_S, hold_s=round(hold, 2), settle_s=round(ch["settle"], 2))
    return f


def plan_items(plan: dict, tl: dict) -> list[dict]:
    cs = charts(plan, tl)
    un = unchecked(plan, tl)
    items = []
    if not cs:
        for q in ("values", "scale", "layout", "palette", "settle"):
            items.append(_na(f"graph_{q}_plan", "plan", "no bar_compare / stack_bar scene in this video"))
    else:
        f = plan_findings(plan, tl)
        meth = {
            "values": "displayed text vs value (fmt rounding), unit sign, negative / non-finite values, rounding collisions",
            "scale": "axis from zero, axis max >= largest value, bar length proportional to value (scenes.bar_layout), tiny bars, stack parts sum to total",
            "layout": "number inside/beside bar fits the frame, rows do not touch, last bar clear of the caption zone",
            "palette": "colour names known to the preset, colours inside the channel palette, neighbouring stack parts distinguishable",
            "settle": "time the final numbers stay on screen after the last bar lands",
        }
        for q in ("values", "scale", "layout", "palette", "settle"):
            probs = f[q]
            ev = probs[:10] or [{"t": cs[0]["t"], "t_end": cs[0]["t_end"], "note": f"{len(cs)} chart scene(s), no problem found"}]
            items.append(_item(f"graph_{q}_plan", "plan", "WARN" if probs else "PASS", measured=len(probs), unit="problems", threshold=0,
                               method="planned geometry (what the renderer was told to draw), NOT the video: " + meth[q], evidence=ev))
    if un:
        types = sorted({u["type"] for u in un})
        items.append(_item("graph_unchecked_scenes", "plan", "WARN", measured=len(un), unit="scenes not covered by the graph check (UNVERIFIED): " + ", ".join(types),
                           threshold=0, method="line_chart and vs_board have no geometry check yet; this item says they were skipped, not that they are right", evidence=un[:10]))
    return items


# ---------------------------------------------------------------- what the video actually shows

def _transform(plan: dict, tl: dict, line: int, lt: float, spec: dict):
    """Virtual canvas (x, y) -> frame pixel (x, y), mirroring frames._camera / _title_bar / the long-form stage paste. None when a
    shake is running at `lt` (position not predictable)."""
    long_ = plan["format"] == "long"
    shakes = [(e["t"], e["shake"]) for e in tl["events"] if e["line"] == line and e.get("shake")]
    if any(t0 <= lt < t0 + 0.3 for t0, _ in shakes):
        return None
    dur = tl["ends"][line] - tl["starts"][line]
    if long_:
        w, h, punch, drift, opening, oy = style.STAGE_W, style.STAGE_H, 0.03, 0.035, 0.0, style.STAGE_OY
    else:
        v = style.VARIANTS[plan.get("style_variant", "A")]
        (w, h), punch, drift, opening, oy = style.FORMATS[plan["format"]], v["punch"], v["drift"], v["open"], 0
    z = 1 + drift * (lt / max(dur, 1e-6))
    if line > 0 and lt < 0.18:
        z += punch * (1 - lt / 0.18)
    if line == 0 and opening and lt < 0.5:
        z += opening * (1 - lt / 0.5) ** 2
    cw, ch = w * style.SS / z, h * style.SS / z
    left, top = int(w * style.SS / 2 - cw / 2), int(h * style.SS / 2 - ch / 2)
    cw_i, ch_i = int(w * style.SS / 2 + cw / 2) - left, int(h * style.SS / 2 + ch / 2) - top

    if long_:
        ow, oh = style.STAGE_OUT
        ox = style.LONG_STAGE_X + (style.FORMATS["long"][0] - style.LONG_STAGE_X - ow) // 2
        return (lambda x: ox + (x * style.SS - left) / cw_i * ow), (lambda y: ((y - oy) * style.SS - top) / ch_i * oh)

    def fx(x):
        return (x * style.SS - left) / cw_i * w

    def fy(y):
        return ((y - oy) * style.SS - top) / ch_i * h

    if plan.get("title_bar"):
        k = (style.SAFE_BOTTOM - style.TITLE_BAR_H) / (style.SAFE_BOTTOM - style.TITLE_CROP_TOP)
        pw = round(w * k)
        ox = (w - pw) // 2
        return (lambda x: ox + fx(x) * pw / w), (lambda y: style.TITLE_BAR_H + (fy(y) - style.TITLE_CROP_TOP) * (k))
    return fx, fy


def sample_time(plan: dict, tl: dict, ch: dict) -> tuple[int, float] | None:
    """(frame number, seconds into the line) of a frame where this chart is settled, no cut punch, no shake. None when there is none."""
    settle = ch["settle"] if ch["settle"] is not None else 0.0
    start, dur = tl["starts"][ch["line"]], ch["dur"]
    lt = max(settle + 0.1, 0.55)
    while lt <= dur - 0.12:
        n = int(round((start + lt) * style.FPS))
        lt_n = n / style.FPS - start
        if rframes._line_at(tl, n / style.FPS) == ch["line"] and lt_n <= dur - 0.12 and _transform(plan, tl, ch["line"], lt_n, ch["spec"]) is not None:
            return n, lt_n
        lt += 0.1
    return None


def video_frame_loader(video: Path, size: tuple[int, int]) -> Callable[[int], np.ndarray | None]:
    w, h = size

    def load(n: int) -> np.ndarray | None:
        t = (n - 0.5) / style.FPS  # -ss lands on the first frame at or after t, so half a frame before frame n
        p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error", "-ss", f"{t:.4f}", "-i", str(video), "-frames:v", "1",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        if p.returncode or len(p.stdout) != w * h * 3:
            return None
        return np.frombuffer(p.stdout, np.uint8).reshape(h, w, 3)
    return load


def _near(px: np.ndarray, rgb) -> np.ndarray:
    return np.sqrt(((px.astype(float) - np.array(rgb, float)) ** 2).sum(-1)) <= COLOUR_TOL


def _run(mask: np.ndarray, x_start: int) -> tuple[int, int] | None:
    """(left, right) pixel of the run of True containing x_start; the run may have 1-px antialias holes."""
    n = len(mask)
    if not (0 <= x_start < n) or not mask[x_start]:
        return None
    a = x_start
    while a > 0 and (mask[a - 1] or (a > 1 and mask[a - 2])):
        a -= 1
    b = x_start
    while b < n - 1 and (mask[b + 1] or (b < n - 2 and mask[b + 2])):
        b += 1
    return a, b


def _boundaries(left_ok: np.ndarray, right_ok: np.ndarray, lo: int, hi: int) -> list[float]:
    """x positions in [lo, hi) where the row leaves the left colour and enters the right one (up to 3 antialiased pixels between)."""
    n, out = len(left_ok), []
    for x in range(lo, hi):
        if x + 1 < n and left_ok[x] and not left_ok[x + 1]:
            for xr in range(x + 1, min(x + 5, n - 1)):
                if right_ok[xr] and right_ok[xr + 1]:
                    out.append((x + 1 + xr) / 2)
                    break
    return out


def measure_bar(im: np.ndarray, fx, fy, row: dict, colour, inside: bool = False) -> dict:
    """Pixel length of one bar along several rows across its thickness; the longest run wins, because a number printed inside the
    bar cuts some rows and the rounded corners shave the outermost ones."""
    h, w, _ = im.shape
    best = None
    for q in (0.12, 0.2, 0.8, 0.88):
        y = int(round(fy(row["bar_y0"] + q * (row["bar_y1"] - row["bar_y0"]))))
        if not 0 <= y < h:
            continue
        mask = _near(im[y], colour)
        xs = int(round(fx(row["x0"] + min(30.0, row["full_len"] / 2))))
        r = _run(mask, xs)
        if r and inside:  # the number is printed inside the bar and cuts the run: the bar's end is the last bar-coloured pixel before the track
            far = min(w - 1, int(fx(row["x0"] + row["full_len"]) + EDGE_WINDOW_PX))
            hit = [x for x in range(far, r[0], -1) if mask[x]]
            r = (r[0], hit[0]) if hit else r
        if r and (best is None or r[1] - r[0] > best[1] - best[0]):
            best = r
    exp_l, exp_r = fx(row["x0"]), fx(row["x0"] + row["full_len"])
    return {"found": best is not None, "left": best[0] if best else None, "right": best[1] + 1 if best else None,
            "expected_left": exp_l, "expected_right": exp_r, "len_px": (best[1] + 1 - best[0]) if best else None, "expected_len_px": exp_r - exp_l}


def file_findings(plan: dict, tl: dict, load: Callable[[int], np.ndarray | None]) -> dict:
    """Measure every covered chart in the frames `load(n)` returns. Returns {"problems": [...], "measured": [...], "skipped": [...]}."""
    problems, measured, skipped = [], [], []
    for ch in charts(plan, tl):
        base = {"t": ch["t"], "t_end": ch["t_end"], "line": ch["line"], "scene": ch["type"]}
        st = sample_time(plan, tl, ch)
        if st is None:
            skipped.append({**base, "why": "no settled frame without cut punch / shake in this line"})
            continue
        n, lt = st
        im = load(n)
        if im is None:
            skipped.append({**base, "why": "frame could not be decoded"})
            continue
        fx, fy = _transform(plan, tl, ch["line"], lt, ch["spec"])
        ev = {**base, "frame": n, "sampled_t": round(n / style.FPS, 2)}
        L = ch["layout"]
        if ch["type"] == "bar_compare":
            ms = []
            for r, b in zip(L["rows"], ch["spec"]["bars"]):
                colour = _rgb(b.get("color"), PALETTE["INK"])
                if r["full_len"] * (fx(1) - fx(0)) < MIN_MEASURABLE_PX:
                    skipped.append({**ev, "label": r["label"], "why": "bar shorter than %d px: edge not measurable" % MIN_MEASURABLE_PX})
                    ms.append(None)
                    continue
                m = measure_bar(im, fx, fy, r, colour, inside=_label_inside(L, r))
                m["label"], m["value"] = r["label"], r["value"]
                ms.append(m)
                if not m["found"]:
                    problems.append({**ev, "label": r["label"], "problem": "no bar of the expected colour at its start: bar missing, wrong colour or moved"})
                    continue
                tol = ABS_TOL_PX + REL_TOL * m["expected_len_px"]
                if abs(m["len_px"] - m["expected_len_px"]) > tol or abs(m["left"] - m["expected_left"]) > ABS_TOL_PX + 2:
                    problems.append({**ev, "label": r["label"], "problem": "bar length/position differs from the plan value",
                                     "measured_px": m["len_px"], "expected_px": round(m["expected_len_px"], 1)})
            ok = [m for m in ms if m and m["found"] and m["value"] > 0]
            if len(ok) >= 2:
                ref = max(ok, key=lambda m: m["value"])
                for m in ok:
                    want, got = m["value"] / ref["value"], m["len_px"] / ref["len_px"]
                    if abs(got - want) > SCALE_TOL + 0.02 * want:
                        problems.append({**ev, "label": m["label"], "problem": "bar ratio to the largest bar differs from the value ratio",
                                         "measured_ratio": round(got, 3), "expected_ratio": round(want, 3)})
            measured.append({**ev, "bars": len(ok)})
        else:
            y = int(round(fy((L["y0"] + L["y1"]) / 2)))
            row = im[y]
            parts = list(zip(ch["spec"]["parts"], L["parts"]))
            cols = [_rgb(p.get("color"), PALETTE["RED"] if k == 0 else PALETTE["INK"]) for k, (p, _) in enumerate(parts)]
            nb = 0
            for k, (p, g) in enumerate(parts):
                right_col = cols[k + 1] if k + 1 < len(parts) else None
                if right_col is not None and right_col == cols[k]:
                    skipped.append({**ev, "label": p["label"], "why": "next part has the same colour: boundary not visible"})
                    continue
                xe = int(round(fx(g["x1"])))
                lo, hi = max(1, xe - EDGE_WINDOW_PX), min(row.shape[0] - 1, xe + EDGE_WINDOW_PX)
                left_ok, right_ok = _near(row, cols[k]), (_near(row, right_col) if right_col is not None else ~_near(row, cols[k]))
                found = _boundaries(left_ok, right_ok, lo, hi)
                nb += 1
                if not found:
                    problems.append({**ev, "label": p["label"], "problem": "no colour boundary near the planned end of this part"})
                elif abs(found[0] - fx(g["x1"])) > ABS_TOL_PX + REL_TOL * (fx(L["x1"]) - fx(L["x0"])):
                    problems.append({**ev, "label": p["label"], "problem": "part boundary differs from the plan value", "measured_x": found[0], "expected_x": round(fx(g["x1"]), 1)})
            measured.append({**ev, "bars": nb})
    return {"problems": problems, "measured": measured, "skipped": skipped}


def file_items(plan: dict, tl: dict, video: Path) -> list[dict]:
    cs = charts(plan, tl)
    if not cs:
        return [_na("graph_bars_file", "file", "no bar_compare / stack_bar scene in this video"),
                _na("graph_text_file", "file", "digits printed in the frame are not read (no OCR): the printed number is checked from the plan side only")]
    size = style.FORMATS[plan["format"]]
    r = file_findings(plan, tl, video_frame_loader(video, size))
    items = []
    if not r["measured"]:
        why = "; ".join(sorted({s["why"] for s in r["skipped"]})) or "nothing measurable"
        items.append(_na("graph_bars_file", "file", f"no chart could be measured ({why})"))
    else:
        probs = r["problems"]
        ev = probs[:10] or r["measured"][:3]
        items.append(_item("graph_bars_file", "file", "WARN" if probs else "PASS", measured=len(probs), unit=f"problems over {len(r['measured'])} measured chart(s); {len(r['skipped'])} item(s) skipped",
                           threshold=0, method="decoded frame of the real mp4 at a settled moment; colour-run length along four rows per bar vs plan value (absolute and ratio to largest bar); stack boundaries vs part values",
                           evidence=ev))
    items.append(_na("graph_text_file", "file", "digits printed in the frame are not read (no OCR): the printed number is checked from the plan side only"))
    return items
