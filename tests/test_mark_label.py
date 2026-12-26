"""The marked number of a line chart must not sit on the line, a grid line or the dot (seen: a negative number cut by the zero line, a
number on a steep slope run through by the curve). Checked in pixels, on the settled frame, with the real renderer and a public CPI
series (new vehicles, year on year). No model call, no voice, no encode."""
import json

import numpy as np
import pytest

from pta.render import scenes, style

FIX = __import__("pathlib").Path(__file__).parent / "fixtures"
SERIES = json.loads((FIX / "cpi_new_vehicles.json").read_text())["series"]
LOAD = {"cpi_new_vehicles": SERIES}.__getitem__
BLANK = np.asarray(style.Canvas(1080, 1920).im).astype(int)


def chart(date, label, **kw):
    sp = {"type": "line_chart", "title": "New car prices vs a year earlier", "dataset": "cpi_new_vehicles", "transform": "yoy", "from": "2021-01",
          "to": "2026-11", "y": [-4, 12], "ticks": [0, 5, 10], "fmt": "{:+.0f}%", "draw_secs": 2.0, "mark": {"date": date, "label": label, "at": 2.5, **kw}}
    return sp


def settled(sp):
    c = style.Canvas(1080, 1920)
    scenes.line_chart(c, sp, 30.0, 31.0, {"load": LOAD})
    return np.asarray(c.im).astype(int)


def under_the_label(sp):
    """Dark line, dot or grid pixels inside the box of the marked number, measured on the same chart drawn with a blank label."""
    blank_label = {**sp, "mark": {**sp["mark"], "label": " "}}
    im = settled(blank_label)
    ser = scenes._series(sp, {"load": LOAD})
    lx, ly = scenes.mark_label_pos(sp, ser) if hasattr(scenes, "mark_label_pos") else _legacy(sp, ser)  # before the fix only the old spot exists
    l, t, r, b = style.font(84 * style.SS).getbbox(sp["mark"]["label"], anchor="mm")
    box = im[int((ly + t / style.SS) * style.SS):int((ly + b / style.SS) * style.SS), int((lx + l / style.SS) * style.SS):int((lx + r / style.SS) * style.SS)]
    dark = (box.sum(axis=2) < 300).sum()
    grid = (np.abs(box - np.array(style.GRID)).max(axis=2) <= 3).sum()
    return int(dark + (grid if grid > 30 else 0))  # a few grid-coloured pixels are the dot's anti-aliased rim, a crossing grid line is hundreds


def _legacy(sp, ser):
    x0, x1, y0, y1, X, Y = scenes.line_axes(sp)
    m = sp["mark"]
    return X(m["date"]) + float(m.get("dx", 0)), Y(dict(ser)[m["date"]]) - 75 + float(m.get("dy", 0))


def test_negative_number_next_to_the_zero_line_is_not_cut_by_it():
    assert under_the_label(chart("2024-11", "-0.7%")) == 0


def test_number_on_a_steep_slope_is_not_run_through_by_the_curve():
    assert under_the_label(chart("2022-11", "+7.2%")) == 0


@pytest.mark.parametrize("date,label", [("2022-11", "+7.2%"), ("2024-11", "-0.7%"), ("2023-05", "+3.9%"), ("2026-11", "+0.9%"), ("2021-06", "+9.0%")])
def test_the_number_stays_inside_the_frame_and_clear_of_title_and_year_labels(date, label):
    sp = chart(date, label)
    x, y = scenes.mark_label_pos(sp, scenes._series(sp, {"load": LOAD}))
    half = style.font(scenes.MARK_SIZE * style.SS).getlength(label) / style.SS / 2
    assert x - half >= scenes.MARK_X_MIN and x + half <= style.STAGE_W - scenes.MARK_X_MIN
    assert scenes.MARK_Y_MIN <= y <= scenes.MARK_Y_MAX


def test_a_clear_spot_chosen_by_the_plan_is_kept_exactly():
    """Charts that were fine are drawn the same as before: the plan's own dx/dy wins whenever that spot is clear."""
    sp = chart("2024-11", "-0.7%", dy=160)  # the plan puts it under the dot, which is clear
    ser = scenes._series(sp, {"load": LOAD})
    assert scenes.mark_label_pos(sp, ser) == pytest.approx(_legacy(sp, ser))


def test_the_marked_number_keeps_off_the_callout_box():
    sp = chart("2022-11", "+7.2%")
    sp["callout"] = {"text": "A CALLOUT THAT IS LONG", "at": 1.0, "x": 540}
    ser = scenes._series(sp, {"load": LOAD})
    x, y = scenes.mark_label_pos(sp, ser)
    half = style.font(scenes.MARK_SIZE * style.SS).getlength("+7.2%") / style.SS / 2
    assert not (x + half > 540 - 200 and x - half < 540 + 200 and y - 30 < 600 and y + 30 > 470)
