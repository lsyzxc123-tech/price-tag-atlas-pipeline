"""Question too long for one row: the VS board breaks it into two rows (2026-12-13), and the layout check rejects text
drawn too small to read. Both come from the s015/s016 title-width rejections (no API, no audio). Titles here are made up; the real ones stay in the private repo."""
import copy

from pta.agents import reviewer
from pta.render import frames, scenes, style
from pta.render.style import SS, font

# synthetic questions as long as the ones the daily runs turned back on 2026-12-11/12 (the real titles are private)
FAILED = ["Working retail in Denver, how far behind a nurse are you after paying rent each month?",
          "Your next used truck: how much more does it cost now than it did a few years ago?",
          "Dallas or Phoenix: which warehouse paycheck goes further after rent and tax?"]


def _width(text, size):
    return font(size * SS, "Black").getlength(text) / SS


def test_short_question_stays_one_row_exactly_as_before():
    q = "Who has more left after rent?"
    rows, size = scenes.fit_rows(q, 64, "Black", max_w=960, floor=scenes.TITLE_FLOOR)
    assert rows == [q] and size == scenes._fit(q, 64, "Black", max_w=960, floor=scenes.TITLE_FLOOR)


def test_long_question_breaks_into_two_even_rows_that_fit():
    for q in FAILED:
        assert _width(q, scenes.TITLE_FLOOR) > 960  # one row cannot hold it: the old failure
        rows, size = scenes.fit_rows(q, 64, "Black", max_w=960, floor=scenes.TITLE_FLOOR)
        assert len(rows) == 2 and " ".join(rows) == q
        assert size >= scenes.TITLE_FLOOR and max(_width(r, size) for r in rows) <= 960 + 1
        assert scenes.title_draw_problem(q) is None


def test_question_nothing_can_hold_is_a_problem_before_the_script_is_written():
    q = " ".join(["Whichofthesemetropolitanretailpaychecksgoesfurtherafterrent"] * 3) + "?"
    assert "too long to draw" in scenes.title_draw_problem(q)
    assert scenes.title_draw_problem("No question here") is None


def _vs_plan(title):
    bars = {"type": "bar_compare", "title": "LEFT AFTER RENT", "fmt": "${:,.0f}",
            "bars": [{"label": "Houston", "value": 16064.0, "color": "accent", "delay": 0.0},
                     {"label": "Miami", "value": 13174.0, "color": "ink", "delay": 1.6}]}
    lines = [{"id": "l0", "say": "A Houston salesperson ends the year with more.", "cap": "x", "scene": bars},
             {"id": "end", "say": "End.", "cap": "x", "scene": {"type": "rehook", "lines": ["a", "b"]}}]
    return {"video_id": "s999", "format": "short", "titles": [title, "B"], "source_line": "Sources: test", "script": lines}


def test_vs_board_draws_a_long_question_inside_the_frame_at_readable_size():
    for q in FAILED:
        plan = _vs_plan(q)
        tl = frames.timeline(plan, [3.0] * len(plan["script"]))
        assert reviewer.check_layout(plan, tl, lambda _: None) == []


def test_small_text_is_reported_and_normal_text_is_not():
    plan = _vs_plan("Who has more left after rent?")
    plan["script"][1]["scene"] = {"type": "bill", "value": "100", "bite_pct": 3, "bite_label": "-3%", "bite_at": 0.1}
    tl = frames.timeline(plan, [3.0] * len(plan["script"]))
    found = reviewer.check_layout(plan, tl, lambda _: None)
    assert any("too small" in f and "-3%" in f for f in found), found
    plan["script"][1]["scene"]["bite_pct"] = 35
    assert reviewer.check_layout(plan, tl, lambda _: None) == []
    assert not style.SMALL or style.TRACK_OVERFLOW is False
