"""Render regressions: past picture faults pinned at the pixel level, the render soak's text probe checked against known
frames, and faults the soak found that are not fixed yet (strict xfail: the test fails the day the fault is fixed, so it
gets turned into a plain test then). No voice model, no encode, no network."""
import copy
import importlib.util
import pathlib

import numpy as np
import pytest

import graphharness as H
from pta.agents import graph_check, reviewer
from pta.render import frames, scenes, style

spec = importlib.util.spec_from_file_location("render_soak", pathlib.Path(__file__).parents[1] / "scripts" / "render_soak.py")
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)

DL = H.data_load()


def _ink_rows(sp: dict, ym: str) -> int:
    """Pixels of the line's ink stroke in the canvas column of month `ym`, inside the chart box, on the settled frame."""
    c = style.Canvas(1080, 1920)
    scenes.line_chart(c, sp, 30.0, 31.0, {"load": DL})
    x0, x1, y0, y1, X, Y = scenes.line_axes(sp)
    col = np.asarray(c.im)[int(y0 * style.SS):int(y1 * style.SS), int(X(ym) * style.SS)].astype(int)
    return int((np.abs(col - np.array(style.INK)).sum(axis=1) < 40).sum())


# ------------------------------------------------------------------ past faults, pinned in pixels
def test_the_missing_month_leaves_a_hole_in_the_drawn_line():
    """12-20: the line was drawn straight across 2025-10 (no data). #75 split the series; this checks the pixels."""
    sp = H.line(frm="2025-01", to="2026-09", y=(310, 345), ticks=(320, 335))
    assert _ink_rows(sp, "2025-10") == 0
    assert _ink_rows(sp, "2025-08") > 0 and _ink_rows(sp, "2026-01") > 0  # the line itself is there on both sides


def test_a_line_chart_whose_axis_holds_the_data_keeps_every_point_in_the_box():
    """12-20: a y range too small for the data drew the line over the title and caption. #75 turns it back at plan time;
    here the drawn points of a passing chart are checked to sit inside the box."""
    sp = H.line(frm="2015-01", to="2019-12", y=(225, 265), ticks=(230, 250))
    p = H.with_scene(H.base_plan("short"), sp)
    tl = H.timeline(p)
    ch = next(c for c in graph_check.charts(p, tl, DL) if c["type"] == "line_chart" and c["spec"]["title"] == "TEST LINE")
    x0, x1, y0, y1 = ch["layout"]["box"]
    assert ch["layout"]["points"] and all(y0 <= q["y"] <= y1 and x0 <= q["x"] <= x1 for q in ch["layout"]["points"])


def test_every_title_band_row_the_check_passes_is_drawn_inside_the_frame():
    """12-12 (#64): a title band row ran off the frame. Rows the band check passes must land inside the frame."""
    for title in ("Your $100 bill quietly lost $23", "Rent ate the raise: what a median paycheck keeps in 2026",
                  "Which city keeps more of a $60,000 salary after rent, taxes and groceries?"):
        p = dict(H.base_plan("short"), title_bar=True, titles=[title, "x"])
        if reviewer.check_title_bar(p):
            continue
        tl = H.timeline(p)
        probe = soak.Probe()
        with probe.on():
            im = frames.render_frame(p, tl, int(tl["starts"][3] * style.FPS) + 15, DL)
        rows = frames.title_rows(title)[0]
        got = [b for b in soak.placed(p, probe.calls, id(im), 1.0) if b["s"] in rows and b["where"] == "frame"]
        assert len(got) == len(rows)
        assert all(-2 <= b["fbox"][0] and b["fbox"][2] <= im.width + 2 for b in got), title


def test_the_long_form_source_line_stays_clear_of_the_chart_stage():
    """12-01 (l005): a tall bar chart covered the end of the source line. The source line now lives in the text column."""
    p = H.with_scene(H.base_plan("long"), H.bars([900, 700, 500, 300, 200, 100]), line=17)
    p["source_line"] = "Sources: a long first dataset name with its table code · a second survey, its year and its table (X00000)"
    r = soak.soak_one(p, lines=[17], checks=False)
    assert not [f for f in r["faults"] if f["kind"] in ("overlap", "offframe")]
    probe = soak.Probe()
    tl = H.timeline(p)
    with probe.on():
        im = frames.render_frame(p, tl, soak.own_frame(tl, 17, 0.985), DL)
    src = [b for b in soak.placed(p, probe.calls, id(im), 1.0) if b["where"] == "frame" and b["fbox"][1] > style.LONG_SOURCE_Y - 30]
    assert src and all(b["fbox"][2] <= style.LONG_STAGE_X for b in src)


# ------------------------------------------------------------------ the soak's probe and sampling
def test_the_probe_places_scene_and_caption_text_where_the_frame_shows_it():
    p = H.base_plan("short")
    tl = H.timeline(p)
    i = next(k for k, line in enumerate(p["script"]) if line["scene"]["type"] == "bar_compare")
    n = int((tl["starts"][i] + tl["durs"][i] * 0.6) * style.FPS)  # settled bars, caption still up
    probe = soak.Probe()
    with probe.on():
        im = frames.render_frame(p, tl, n, DL)
    lt = n / style.FPS - tl["starts"][i]
    boxes = soak.placed(p, probe.calls, id(im), soak._zoom(p, i, lt, tl["ends"][i] - tl["starts"][i]))
    title = next(b for b in boxes if b["s"] == p["script"][i]["scene"]["title"])
    assert title["where"] == "scene" and abs((title["fbox"][0] + title["fbox"][2]) / 2 - 540) < 3  # centred title
    cap = [b for b in boxes if b["where"] == "frame" and abs((b["fbox"][1] + b["fbox"][3]) / 2 - style.CAPTION_Y) < 60]
    assert cap, "caption words sit on the caption row"
    # the probe's box is where the ink is: the title's box holds dark pixels, the band just above it does not
    arr = np.asarray(im).astype(int)
    x0, y0, x1, y1 = (int(v) for v in title["fbox"])
    assert (np.abs(arr[y0:y1, x0:x1] - np.array(style.INK)).sum(axis=2) < 60).any()


def test_a_late_sample_of_a_short_line_stays_on_that_line():
    p = copy.deepcopy(H.base_plan("short"))
    p["script"][8]["say"] = p["script"][8]["cap"] = "Then."
    tl = H.timeline(p)
    assert tl["ends"][8] - tl["starts"][8] < 1.2
    assert frames._line_at(tl, soak.own_frame(tl, 8, 0.985) / style.FPS) == 8


@pytest.mark.slow
def test_the_approved_sample_short_has_no_picture_fault():
    """The sample short as approved: no crash, blank frame, text off the frame, text too small or text on text."""
    r = soak.soak_one(H.base_plan("short"), lines=[0, 2, 5, 6, 7, 9])
    assert r["faults"] == [] and r["checks"] == []


def test_the_soak_is_repeatable():
    assert soak.variant(7, "short") == soak.variant(7, "short")
    assert soak.variant(7, "long") != soak.variant(8, "long")


# ------------------------------------------------------------------ found by the soak, fixed (review gate change)
def test_layout_check_judges_a_short_line_by_its_own_frame():
    # was a false FAIL: the settled sample (0.97 of the line) of a line shorter than about 1.7 s landed in the next line's
    # first 0.05 s and reported the next scene's entrance (a big number popping from 0 px) as too small to read
    p = copy.deepcopy(H.base_plan("short"))
    p["script"][8]["say"] = p["script"][8]["cap"] = "Then."  # a one-word line before the big number
    tl = H.timeline(p)
    assert reviewer.check_layout(p, tl, DL) == []


def test_layout_check_still_flags_a_short_lines_own_text():
    """The other way: pulling the sample back onto the short line must not hide that line's own faults."""
    p = copy.deepcopy(H.base_plan("short"))
    p["script"][8]["say"] = p["script"][8]["cap"] = "Then."
    p["script"][8]["scene"]["title"] = "A TITLE THAT IS MUCH TOO LONG TO FIT ON A PHONE SCREEN AT THIS SIZE"
    tl = H.timeline(p)
    assert any("TOO LONG" in e for e in reviewer.check_layout(p, tl, DL))


def test_an_empty_y_range_is_named_as_such():
    # was: y=[v, v] (flat data, rounded range) raised ZeroDivisionError in scenes.line_axes, graph_check dropped the chart
    # as 'dataset not readable' and its own 'axis range is empty' finding never fired
    p = H.with_scene(H.base_plan("short"), H.line(frm="2015-01", to="2015-06", y=(237, 237), ticks=(237, 237)))
    tl = H.timeline(p)
    found = graph_check.plan_findings(p, tl, load=DL)["scale"]
    assert any("empty or reversed" in f["problem"] for f in found)


def test_a_reversed_y_range_is_still_named_and_a_normal_one_is_not():
    """The other way: the empty-range guard does not hide a reversed range or invent a finding for a normal one."""
    def scale(y, ticks):
        p = H.with_scene(H.base_plan("short"), H.line(frm="2015-01", to="2015-06", y=y, ticks=ticks))
        return graph_check.plan_findings(p, H.timeline(p), load=DL)["scale"]
    assert any("empty or reversed" in f["problem"] for f in scale((240, 230), (235, 235)))
    assert not any("empty or reversed" in f["problem"] for f in scale((230, 245), (235, 240)))


# ------------------------------------------------------------------ found by the soak, not fixed yet (approval needed)
@pytest.mark.xfail(strict=True, reason="gap: the source line is drawn straight onto the frame, outside the layout check; "
                   "in a title-band short it is 26 px shrunk by the band to about 23 px, under style.MIN_TEXT_PX. "
                   "Fix changes the look (PRESET_VERSION): approval")
def test_the_source_line_of_a_title_band_short_is_readable():
    p = dict(H.base_plan("short"), title_bar=True)
    r = soak.soak_one(p, lines=[5], checks=False)
    assert not [f for f in r["faults"] if f["kind"] == "small"]


def _tall_grid(add: int, sub: str | None = None) -> dict:
    p = copy.deepcopy(H.base_plan("short"))
    sp = {"type": "unit_grid", "label": "SEP 2026", "base": 100, "add": add, "counter": {"from": 100, "to": 100 + add, "prefix": "$"}}
    if sub:
        sp["sub"] = sub
    p["script"][4]["scene"] = sp
    p["script"][4]["say"] = p["script"][4]["cap"] = "And the rest?"
    return p


@pytest.mark.slow
@pytest.mark.parametrize("add, sub", [(60, None), (37, "and the rest cost more")])
@pytest.mark.xfail(strict=True, reason="gap (12-05 s009 class, still open): a tall unit grid pushes its counter or sub line onto "
                   "the caption row. No free check gates it (open draft #57 adds a shadow-only caption check); only the paid "
                   "picture review sees it. Fix is a layout change (preset bump): approval")
def test_a_tall_grid_keeps_its_counter_and_sub_off_the_caption(add, sub):
    r = soak.soak_one(_tall_grid(add, sub), lines=[4])
    assert r["checks"] == []  # every free check passes this plan today
    assert not [f for f in r["faults"] if f["kind"] == "overlap"]


@pytest.mark.slow
def test_a_grid_that_fits_keeps_clear_of_the_caption():
    r = soak.soak_one(_tall_grid(20, "up from last year"), lines=[4])
    assert r["faults"] == [] and r["checks"] == []


# ------------------------------------------------------------------ a short seeded soak
@pytest.mark.slow
def test_a_seeded_soak_raises_nothing_and_draws_no_blank_frame():
    rep = soak.run(6, 1221, ["short", "long"])
    bad = [(r["video_id"], f) for r in rep["results"] for f in r["faults"] if f["kind"] in ("crash", "blank")]
    known = [(v, f) for v, f in bad if "ZeroDivisionError" in f["what"]]  # the empty y range above
    assert bad == known
