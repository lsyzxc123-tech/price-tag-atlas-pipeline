"""Independent coordinates for the graph check.

graph_check and the renderer share scenes.bar_layout / stack_layout / line_axes. If one of those were wrong, drawing and check would
agree on the wrong picture. So here the expected coordinates are written by hand (from the layout rules, not by calling the shared
functions), and the raw canvas the scene functions paint is measured with plain numpy. Layer B (coordinates) and layer C (pixels)
are each compared with the hand numbers."""
import json

import numpy as np
import pytest

import graphharness as H
from pta.render import scenes, style
from pta.render.style import Canvas, SS


def canvas(sp, lt=6.0, dur=6.0, fmt="short"):
    w, h, oy = (1080, 1920, 0) if fmt == "short" else (style.STAGE_W, style.STAGE_H, style.STAGE_OY)
    c = Canvas(w, h, False, oy=oy)
    scenes.SCENES[sp["type"]](c, sp, lt, dur, {"load": H.data_load()})
    return np.asarray(c.im)


def near(px, rgb, tol=30):
    return np.sqrt(((px.astype(float) - np.array(rgb, float)) ** 2).sum(-1)) <= tol


def run_end(mask_row, x_start):
    x = x_start
    while x + 1 < len(mask_row) and mask_row[x + 1]:
        x += 1
    return x


# -- hand-computed numbers: 2 bars, n<=2: step 340, top 560, thickness 150, offset 62, track 840 px from x=120
GOLD_BARS = [{"y": 560, "bar_y0": 622, "bar_y1": 772, "len": 84000 / 246}, {"y": 900, "bar_y0": 962, "bar_y1": 1112, "len": 840.0}]


def test_bar_layout_matches_hand_numbers():
    L = scenes.bar_layout(H.bars([100, 246]))
    assert (L["full"], L["x0"], L["vmax"]) == (840.0, 120.0, 246.0)
    for r, g in zip(L["rows"], GOLD_BARS):
        assert (r["y"], r["bar_y0"], r["bar_y1"]) == (g["y"], g["bar_y0"], g["bar_y1"]) and r["full_len"] == pytest.approx(g["len"])


def test_bar_canvas_pixels_match_hand_numbers():
    im = canvas(H.bars([100, 246]))
    for g, name, rgb in zip(GOLD_BARS, ("ink", "accent"), (style.INK, style.RED)):
        y = int((g["bar_y0"] + 0.12 * (g["bar_y1"] - g["bar_y0"])) * SS)  # a row above the printed number
        row = near(im[y], rgb)
        end = run_end(row, int(150 * SS)) / SS
        assert end == pytest.approx(120 + g["len"], abs=1.5), (name, end)
        assert not row[int(100 * SS)]  # nothing painted left of the axis origin


def test_stack_layout_and_pixels_match_hand_numbers():
    sp = H.stack([2000, 1000, 2000], 5000)
    L = scenes.stack_layout(sp)
    assert [(p["x0"], p["x1"]) for p in L["parts"]] == [(120, 456), (456, 624), (624, 960)] and (L["y0"], L["y1"]) == (520, 660)
    im = canvas(sp)
    row = im[int(590 * SS)]
    cols = [style.RED, style.GREEN, style.RED]  # part 0 default accent, part 1 "green", part 2 "accent"
    for k, (x0, x1) in enumerate([(120, 456), (456, 624), (624, 960)]):
        mid = near(row[int((x0 + 4) * SS):int((x1 - 4) * SS)], cols[k])
        assert mid.all(), k  # the whole part is its colour
    assert near(row[int(457 * SS)], style.GREEN) and near(row[int(455 * SS)], style.RED)  # boundary within 1 px of 456


def test_line_axes_and_pixels_match_hand_numbers():
    sp = H.line("2015-01", "2019-12", y=(220, 270), ticks=(230, 250))
    x0, x1, y0, y1, X, Y = scenes.line_axes(sp)
    assert (x0, x1, y0, y1) == (170, 940, 420, 1150)
    assert X("2015-01") == 170 and X("2019-12") == 940 and X("2017-06") == pytest.approx(170 + 770 * 29 / 59)  # 59 months span
    assert Y(220) == 1150 and Y(270) == 420 and Y(245) == pytest.approx(785)
    raw = json.loads((H.FIX / "cpi_u.json").read_text())["series"]
    im = canvas(sp)
    hit = near(im, style.INK, 40)
    miss = 0
    for m in range(0, 60, 5):
        ym = f"{2015 + m // 12}-{m % 12 + 1:02d}"
        hx = 170 + 770 * m / 59                                   # by hand
        hy = 1150 - (raw[ym] - 220) / 50 * 730                    # by hand, from the raw series (not scenes._series)
        miss += not hit[int(hy * SS) - 2:int(hy * SS) + 3, int(hx * SS) - 2:int(hx * SS) + 3].any()
    assert miss == 0


def test_a_wrong_shared_function_would_be_caught_here(monkeypatch):
    """Seeded common-cause fault: bar_layout answers with a track 10% too long. Drawing and graph_check would both follow it; the
    hand numbers above do not."""
    real = scenes.bar_layout

    def wrong(sp):
        L = real(sp)
        for r in L["rows"]:
            r["full_len"] *= 1.10
        return L
    monkeypatch.setattr(scenes, "bar_layout", wrong)
    L = scenes.bar_layout(H.bars([100, 246]))
    assert L["rows"][1]["full_len"] != pytest.approx(GOLD_BARS[1]["len"])
    im = canvas(H.bars([100, 246]))
    y = int((GOLD_BARS[1]["bar_y0"] + 18) * SS)
    end = run_end(near(im[y], style.RED), int(150 * SS)) / SS
    assert abs(end - (120 + GOLD_BARS[1]["len"])) > 10  # the raw canvas disagrees with the hand number by 84 px
