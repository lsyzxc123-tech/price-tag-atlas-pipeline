"""Render soak: seeded random variants of the sample plans, drawn frame by frame with the production renderer.

No voice model, no video encode, no network, no paid call. Each variant keeps the opening and closing line of a sample
plan and replaces the lines between with scenes whose values, labels, titles and source line are drawn at random from
a fixed seed, so a run is repeatable. Every sampled frame is drawn with a text probe that records where each string
landed in the finished frame (scene text through the camera and the title band, plus the text drawn straight onto the
frame: captions, source line, title band, long-form chapter column). It reports:

  crash      the renderer raised on a plan the schema accepts
  blank      a frame with (almost) no picture in it
  offframe   text that ends partly outside the finished frame
  small      text drawn smaller than style.MIN_TEXT_PX in the finished frame
  overlap    two different strings drawn on top of each other

and, for each variant, whether the free checks (layout, graph check, line-chart axis, settle, title question) would have
turned the plan back before the render. A fault on a variant those checks pass is a gap: the paid picture review or a
viewer would be the first to see it. The run measures; it changes nothing and gates nothing.

    python scripts/render_soak.py --variants 60 --seed 1221 [--format short|long|both] [--json out.json] [--shots DIR]
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pta import plan as planmod  # noqa: E402
from pta.adapters.tts_kokoro import SR, FakeTTS  # noqa: E402
from pta.agents import graph_check, planner, reviewer  # noqa: E402
from pta.render import frames, scenes, style  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
PLANS = ROOT / "ops.sample" / "plans"
BLANK_STD = 3.0       # a frame whose pixels vary less than this has no picture in it
OVERLAP_SHARE = 0.15  # two strings overlap when the shared box is at least this share of the smaller one
EDGE_PX = 2           # same slack as Canvas.text's own overflow test
SAMPLES = (0.55, 0.985)
# Smallest type allowed in the finished frame. Shorts: the pre-registered phone floor (style.MIN_TEXT_PX). Long-form has no
# registered floor; its own layout's smallest type (the 22 px source line, frames._render_long) is used, so only text
# squeezed below what the layout itself draws counts.
SMALL_PX = {"short": style.MIN_TEXT_PX, "long": 22}  # moments of each line, after entrance animations, punch-ins and shakes have settled


# ------------------------------------------------------------------ data
def cpi() -> dict:
    return json.loads((FIX / "cpi_u.json").read_text())["series"]


def base(fmt: str) -> dict:
    name = "s001-cpi-100-dollars" if fmt == "short" else "l001-cpi-100-dollars-by-decade"
    return planmod.resolve(json.loads((PLANS / f"{name}.json").read_text()))


# ------------------------------------------------------------------ text probe
class Probe:
    """Records every ImageDraw.text call while active: which image it drew on, its box and its pixel size."""

    def __init__(self):
        self.calls: list[dict] = []
        self.keep: list = []  # every image drawn on stays alive until the frame is judged, so no id() is reused

    @contextmanager
    def on(self):
        orig = ImageDraw.ImageDraw.text
        probe = self

        def text(d, xy, s, fill=None, font=None, anchor=None, *a, **kw):
            if s and font is not None and isinstance(s, str):
                try:
                    box = d.textbbox(xy, s, font=font, anchor=anchor)
                except (ValueError, TypeError):
                    box = None
                img = getattr(d, "_image", None)
                probe.keep.append(img if img is not None else d.im)
                size = img.size if img is not None else d.im.size
                probe.calls.append({"img": id(img) if img is not None else id(d.im), "size": size, "s": s, "box": box,
                                    "px": float(getattr(font, "size", 0)), "xy": tuple(xy)})
            return orig(d, xy, s, fill, font, anchor, *a, **kw)

        ImageDraw.ImageDraw.text = text
        try:
            yield self
        finally:
            ImageDraw.ImageDraw.text = orig


def _zoom(plan: dict, i: int, lt: float, dur: float) -> float:
    """The camera zoom of frames._camera at a settled moment (no punch, no opening, no shake)."""
    if plan["format"] == "long":
        return 1 + 0.035 * (lt / max(dur, 1e-6))
    v = style.VARIANTS[plan.get("style_variant", "A")]
    return 1 + v["drift"] * (lt / max(dur, 1e-6))


def placed(plan: dict, calls: list[dict], final_id: int, z: float) -> list[dict]:
    """Every recorded string as a box in finished-frame pixels with its finished pixel size. Scene text is carried
    through the camera crop (and, for long-form, the stage scaling; for a short with a title band, the band's shrink)."""
    W, H = style.FORMATS[plan["format"]]
    out = []
    band = plan["format"] == "short" and plan.get("title_bar")
    k = (style.SAFE_BOTTOM - style.TITLE_BAR_H) / (style.SAFE_BOTTOM - style.TITLE_CROP_TOP) if band else 1.0
    bx = (W - round(W * k)) // 2

    def to_band(x, y):  # the short frame under the title band
        return bx + x * k, style.TITLE_BAR_H + (y - style.TITLE_CROP_TOP) * k

    for c in calls:
        if c["box"] is None:
            continue
        x0, y0, x1, y1 = c["box"]
        w, h = c["size"]
        if c["img"] == final_id:
            out.append({**c, "where": "frame", "fbox": (x0, y0, x1, y1), "fpx": c["px"]})
        elif plan["format"] == "short" and (w, h) == (W * style.SS, H * style.SS):
            f = lambda x, y: ((x / style.SS - W / 2) * z + W / 2, (y / style.SS - H / 2) * z + H / 2)  # noqa: E731
            (a, b), (cc, dd) = f(x0, y0), f(x1, y1)
            if band:
                (a, b), (cc, dd) = to_band(a, b), to_band(cc, dd)
            out.append({**c, "where": "scene", "fbox": (a, b, cc, dd), "fpx": c["px"] / style.SS * z * k})
        elif plan["format"] == "short" and band and (w, h) == (W, H):  # captions and source line, before the band
            (a, b), (cc, dd) = to_band(x0, y0), to_band(x1, y1)
            out.append({**c, "where": "frame", "fbox": (a, b, cc, dd), "fpx": c["px"] * k})
        elif plan["format"] == "long" and (w, h) == (style.STAGE_W * style.SS, style.STAGE_H * style.SS):
            ow, oh = style.STAGE_OUT
            sx = style.LONG_STAGE_X + (W - style.LONG_STAGE_X - ow) // 2
            s = ow / style.STAGE_W
            f = lambda x, y: (sx + ((x / style.SS - style.STAGE_W / 2) * z + style.STAGE_W / 2) * s,  # noqa: E731
                              ((y / style.SS - style.STAGE_H / 2) * z + style.STAGE_H / 2) * oh / style.STAGE_H)
            (a, b), (cc, dd) = f(x0, y0), f(x1, y1)
            out.append({**c, "where": "scene", "fbox": (a, b, cc, dd), "fpx": c["px"] / style.SS * z * s})
        # anything else (the torn piece of a bill, drawn on its own small image) is skipped
    return out


def faults_in(plan: dict, boxes: list[dict], im: np.ndarray, settled: bool = True) -> list[dict]:
    W, H = style.FORMATS[plan["format"]]
    out = []
    if float(im.std()) < BLANK_STD:
        out.append({"kind": "blank", "what": f"pixel spread {float(im.std()):.2f}"})
    seen = set()
    for b in boxes:
        x0, y0, x1, y1 = b["fbox"]
        key = (b["s"], b["where"])
        if key in seen:
            continue
        if b["fpx"] >= 8 and (x0 < -EDGE_PX or y0 < -EDGE_PX or x1 > W + EDGE_PX or y1 > H + EDGE_PX):
            seen.add(key)
            out.append({"kind": "offframe", "where": b["where"], "s": b["s"],
                        "what": f"box {round(x0)},{round(y0)},{round(x1)},{round(y1)} in {W}x{H}"})
        elif settled and 0 < b["fpx"] < SMALL_PX[plan["format"]] - 0.05:  # entrance pops pass through small sizes; judge the held frame
            seen.add(key)
            out.append({"kind": "small", "where": b["where"], "s": b["s"], "what": f"{b['fpx']:.1f} px"})
    real = [b for b in boxes if b["fpx"] >= style.MIN_TEXT_PX * 0.5]
    for i in range(len(real)):
        for j in range(i + 1, len(real)):
            a, c = real[i], real[j]
            if a["s"] == c["s"]:
                continue  # the shadow under a caption word, or the same label drawn twice
            if a["s"] in c["s"].split() or c["s"] in a["s"].split():
                continue
            ax0, ay0, ax1, ay1 = a["fbox"]
            cx0, cy0, cx1, cy1 = c["fbox"]
            iw, ih = min(ax1, cx1) - max(ax0, cx0), min(ay1, cy1) - max(ay0, cy0)
            if iw <= 0 or ih <= 0:
                continue
            small = min((ax1 - ax0) * (ay1 - ay0), (cx1 - cx0) * (cy1 - cy0))
            if small > 0 and iw * ih / small >= OVERLAP_SHARE:
                out.append({"kind": "overlap", "where": f"{a['where']}/{c['where']}", "s": f"{a['s']!r} x {c['s']!r}",
                            "what": f"{iw * ih / small:.0%} of the smaller box"})
    return out


# ------------------------------------------------------------------ variants
WORDS = ("rent", "price", "wage", "the", "bill", "groceries", "inflation", "dollar", "year", "a", "city", "home", "food",
         "gas", "insurance", "paycheck", "childcare", "electricity", "county", "median", "household", "everything", "lost")
FMTS = ("${:,.0f}", "{:.1f}%", "+{:.0f}%", "${:,.2f}", "{:,.0f} hrs", "${:.0f}")


def words(r: random.Random, lo: int, hi: int, upper: bool = False) -> str:
    s = " ".join(r.choice(WORDS) for _ in range(r.randint(lo, hi)))
    return s.upper() if upper else s


def magnitude(r: random.Random) -> float:
    return round(10 ** r.uniform(-1, 6.5), r.choice((0, 1, 2)))


def scene(r: random.Random, ser: dict, keys: list[str]) -> dict:
    ty = r.choice(("bar_compare", "line_chart", "big_number", "text_card", "rehook", "unit_grid", "stack_bar", "bill"))
    if ty == "bar_compare":
        n = r.randint(1, 6)
        vals = [magnitude(r) for _ in range(n)]
        sp = {"type": ty, "title": words(r, 1, 7, True), "fmt": r.choice(FMTS),
              "bars": [{"label": words(r, 1, 4).title(), "value": v, "color": r.choice(("ink", "accent", "green", "muted")),
                        "delay": round(0.4 * k, 2)} for k, v in enumerate(vals)]}
        if r.random() < 0.3:
            sp["max"] = round(max(vals) * r.uniform(0.8, 1.6), 2)
        return sp
    if ty == "line_chart":
        a = r.randrange(len(keys) - 24)
        b = r.randrange(a + 12, min(len(keys), a + 12 + r.randint(12, 240)))
        frm, to = keys[a], keys[b]
        vals = [ser[k] for k in keys[a:b + 1]]
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * r.uniform(0.02, 0.3) + 0.5
        ylo, yhi = (round(lo - pad), round(hi + pad)) if r.random() < 0.8 else (round(lo + (hi - lo) * 0.3), round(hi))
        sp = {"type": ty, "title": words(r, 1, 7, True), "dataset": "cpi_u", "from": frm, "to": to, "y": [ylo, yhi],
              "ticks": [round(ylo + (yhi - ylo) * q) for q in (0.25, 0.75)], "fmt": r.choice(("{:.0f}", "${:.0f}", "{:,.0f}")),
              "draw_secs": round(r.uniform(1.0, 3.0), 2)}
        if r.random() < 0.5:
            m = keys[r.randrange(a, b + 1)]
            sp["mark"] = {"date": m, "label": sp["fmt"].format(ser[m]), "at": round(r.uniform(0.5, 2.0), 2),
                          "dx": r.choice((0, -120, 120)), "dy": r.choice((0, 40))}
            if r.random() < 0.4:
                sp["mark"]["caption"] = words(r, 2, 8)
        if r.random() < 0.3:
            sp["callout"] = {"text": words(r, 1, 5), "at": 1.0, "x": r.choice((300, 420, 600))}
        return sp
    if ty == "big_number":
        sp = {"type": ty, "value": magnitude(r) * r.choice((1, 1, -1)), "fmt": r.choice(FMTS)}
        if r.random() < 0.7:
            sp["kicker"] = words(r, 1, 6, True)
        if r.random() < 0.7:
            sp["sub"] = words(r, 1, 8)
        return sp
    if ty == "text_card":
        sp = {"type": ty, "lines": [words(r, 1, 5) for _ in range(r.randint(1, 7))]}
        if r.random() < 0.5:
            sp["kicker"] = words(r, 1, 5, True)
        return sp
    if ty == "rehook":
        return {"type": ty, "lines": [words(r, 1, 3) for _ in range(r.randint(1, 5))]}
    if ty == "unit_grid":
        b = r.choice((10, 40, 100, 100, 120))
        sp = {"type": ty, "base": b, "label": words(r, 1, 5, True)}
        if r.random() < 0.5:
            sp["add"] = r.randint(1, 40)
            sp["counter"] = {"from": b, "to": b + sp["add"], "prefix": "$"}
        elif r.random() < 0.5:
            sp["fade"] = r.randint(1, b)
            sp["counter"] = {"from": b, "to": b - sp["fade"], "prefix": "$"}
        if r.random() < 0.5:
            sp["note"] = words(r, 2, 9)
        if r.random() < 0.4:
            sp["sub"] = words(r, 2, 7)
        return sp
    if ty == "stack_bar":
        n = r.randint(2, 4)
        parts = [round(r.uniform(1, 3000), 0) for _ in range(n)]
        cols = [None, "green", "accent", "muted"]
        sp = {"type": ty, "title": words(r, 1, 6, True), "fmt": "${:,.0f}", "total": {"label": words(r, 1, 2).title(), "value": sum(parts)},
              "parts": [{"label": words(r, 1, 3).title(), "value": v, "color": cols[k], "share": k == 0} for k, v in enumerate(parts)]}
        if r.random() < 0.5:
            sp["note"] = words(r, 2, 9)
        return sp
    sp = {"type": "bill", "value": str(r.choice((1, 5, 20, 100))), "bite_pct": r.choice((0, 10, 23, 50, 80)),
          "bite_label": "-$" + str(r.randint(1, 99))}
    if r.random() < 0.5:
        sp["note"] = words(r, 2, 9)
        sp["note_at"] = 0.4
    return sp


def variant(seed: int, fmt: str) -> dict:
    r = random.Random(seed)
    p = base(fmt)
    ser = cpi()
    keys = sorted(ser)
    first, last = copy.deepcopy(p["script"][0]), copy.deepcopy(p["script"][-1])
    mid = []
    for k in range(3):
        cap = words(r, 3, 12).capitalize() + "."
        line = {"id": f"v{k}", "say": cap, "cap": cap, "scene": scene(r, ser, keys)}
        if fmt == "long" and (k == 0 or r.random() < 0.4):
            line["chapter"] = words(r, 1, 7).title()[:40]
        mid.append(line)
    p["script"] = [first, *mid, last]
    p["titles"] = [words(r, 3, 16).capitalize()[:100], p["titles"][1]]
    if r.random() < 0.5:
        p["source_line"] = "Source: " + " · ".join(words(r, 1, 6).upper() for _ in range(r.randint(1, 4)))
    if fmt == "short":
        p["title_bar"] = r.random() < 0.5
        p["style_variant"] = r.choice(("A", "B"))
    p["video_id"] = f"soak-{fmt}-{seed}"
    return p


# ------------------------------------------------------------------ one variant
def timeline(plan: dict) -> dict:
    clips = [FakeTTS().synth(line["say"], line.get("speed", 1.0)) for line in plan["script"]]
    return frames.timeline(plan, [len(c) / SR for c in clips])


def free_checks(plan: dict, tl: dict, load) -> list[str]:
    """What the code-only gates would say before the render: the same functions preflight and the planner call."""
    out = [f"layout_overflow: {x}" for x in reviewer.check_layout(plan, tl, load)]
    out += [f"numbers_settled: {x}" for x in reviewer.check_settled(plan, tl)]
    out += [f"graph_{q}: {f['problem']}" for q, fs in graph_check.plan_findings(plan, tl, load=load).items() for f in fs]
    out += [f"axis: {x}" for x in planner.axis_problems(plan, tl, load)]
    tq = scenes.title_draw_problem(plan["titles"][0])
    if tq:
        out.append(f"title: {tq}")
    return out


def own_frame(tl: dict, i: int, frac: float) -> int:
    """The frame at `frac` of line i, moved back until the renderer draws line i on it: the next line takes over 0.05 s
    before its start (frames._line_at), so a late sample of a short line would show the next scene's first frame."""
    n = int((tl["starts"][i] + (tl["ends"][i] - tl["starts"][i]) * frac) * style.FPS)
    while n > 0 and frames._line_at(tl, n / style.FPS) > i:
        n -= 1
    return n


def soak_one(plan: dict, lines: list[int] | None = None, shots: Path | None = None, checks: bool = True) -> dict:
    ser = cpi()
    load = {"cpi_u": ser}.__getitem__
    res = {"video_id": plan["video_id"], "format": plan["format"], "scenes": [l["scene"]["type"] for l in plan["script"]],
           "faults": [], "checks": []}
    try:
        tl = timeline(plan)
        res["checks"] = free_checks(plan, tl, load) if checks else []
    except Exception as e:  # noqa: BLE001 - a crash is the finding
        res["faults"].append({"kind": "crash", "line": None, "what": f"before the frames (timeline or a free check) {type(e).__name__}: {e}"[:300]})
        res["faults"][-1]["covered"] = False
        res["gap"] = True
        return res
    for i in (range(len(plan["script"])) if lines is None else lines):
        dur = tl["ends"][i] - tl["starts"][i]
        for frac in SAMPLES:
            n = own_frame(tl, i, frac)
            lt = n / style.FPS - tl["starts"][i]
            probe = Probe()
            try:
                with probe.on():
                    im = frames.render_frame(plan, tl, n, load)
            except Exception as e:  # noqa: BLE001
                res["faults"].append({"kind": "crash", "line": i, "what": f"{type(e).__name__}: {e}"[:300]})
                break
            arr = np.asarray(im)
            boxes = placed(plan, probe.calls, id(im), _zoom(plan, i, lt, dur))
            for f in faults_in(plan, boxes, arr, settled=frac == SAMPLES[-1]):
                res["faults"].append({**f, "line": i, "scene": plan["script"][i]["scene"]["type"], "frame": n})
            if shots is not None and frac == SAMPLES[-1]:
                shots.mkdir(parents=True, exist_ok=True)
                im.resize((im.width // 4, im.height // 4)).save(shots / f"{plan['video_id']}-l{i}.jpg", quality=70)
    # one entry per (kind, string): the same fault on both samples of a line is one fault
    uniq, seen = [], set()
    for f in res["faults"]:
        key = (f["kind"], f.get("s"), f.get("line"))
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    for f in uniq:
        f["covered"] = covered(f, res["checks"])
    res["faults"] = uniq
    res["gap"] = any(not f["covered"] for f in uniq)
    return res


def covered(f: dict, checks: list[str]) -> bool:
    """A fault is covered when a free check already names it: the layout check quotes the string it found off the frame
    or too small, the title-band check quotes the rows. Overlaps, blank frames and crashes have no free check."""
    if f["kind"] in ("offframe", "small") and f.get("s"):
        return any(f["s"] in m or repr(f["s"]) in m for m in checks)
    return False


def run(n: int, seed: int, fmts: list[str], shots: Path | None = None) -> dict:
    out, t0 = [], time.time()
    for k in range(n):
        fmt = fmts[k % len(fmts)]
        p = variant(seed * 1000 + k, fmt)
        out.append(soak_one(p, lines=[1, 2, 3], shots=shots))
    kinds: dict[str, int] = {}
    gap_kinds: dict[str, int] = {}
    for r in out:
        for f in r["faults"]:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
            if not f["covered"]:
                gap_kinds[f["kind"]] = gap_kinds.get(f["kind"], 0) + 1
    return {"seed": seed, "variants": n, "formats": fmts, "secs": round(time.time() - t0, 1),
            "with_faults": sum(1 for r in out if r["faults"]), "turned_back_by_checks": sum(1 for r in out if r["checks"]),
            "gaps": sum(1 for r in out if r["gap"]), "fault_kinds": kinds, "gap_fault_kinds": gap_kinds, "results": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variants", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1221)
    ap.add_argument("--format", choices=("short", "long", "both"), default="both")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--shots", type=Path, help="save a small jpg of the last sample of every soaked line")
    a = ap.parse_args(argv)
    fmts = ["short", "long"] if a.format == "both" else [a.format]
    rep = run(a.variants, a.seed, fmts, a.shots)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"{rep['variants']} variants (seed {rep['seed']}, {'+'.join(fmts)}) in {rep['secs']} s: "
          f"{rep['with_faults']} with faults, {rep['turned_back_by_checks']} turned back by the free checks, "
          f"{rep['gaps']} with a fault no free check names")
    print("fault kinds:", rep["fault_kinds"], " not named by a free check:", rep["gap_fault_kinds"])
    for r in rep["results"]:
        for f in r["faults"]:
            if not f["covered"]:
                print(f"  GAP {r['video_id']} line {f.get('line')} {f.get('scene', '')} {f['kind']}: {f.get('s', '')} {f['what']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
