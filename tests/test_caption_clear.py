"""Picture faults that the frame review (editor visual pass) used to find only after a render, caught by code before it:
a unit-grid counter that cannot reach its value, and scene text that sits on the caption row. No picture, no API call."""
import pytest

from pta.agents import reviewer
from pta.render import frames, scenes, style


def _grid(**kw):
    return {"type": "unit_grid", "label": "GRID", **kw}


def _short(scenes_, cap="Words."):
    return {"format": "short", "source_line": "Source: test", "titles": ["T"],
            "script": [{"id": f"l{i}", "say": "Some words here.", "cap": cap, "scene": sp} for i, sp in enumerate(scenes_)]}


def test_counter_with_nothing_to_move_it_never_settles():
    plan = {"script": [{"id": "hook", "scene": _grid(base=40, counter={"from": 1, "to": 28})}]}
    errs = reviewer.check_settled(plan, {"starts": [0.0], "ends": [3.0]})
    assert len(errs) == 1 and "hook" in errs[0] and "nothing on screen moves it" in errs[0]


def test_counter_driven_by_squares_settles_or_is_flagged_by_timing():
    ok = _grid(base=40, fade=12, counter={"from": 40, "to": 28})
    late = _grid(base=40, fade=12, fade_delay=2.5, counter={"from": 40, "to": 28})
    plan = {"script": [{"id": "x", "scene": {"type": "big_number", "value": 1}}, {"id": "ok", "scene": ok}, {"id": "late", "scene": late}]}
    errs = reviewer.check_settled(plan, {"starts": [0.0, 1.0, 5.0], "ends": [1.0, 5.0, 9.0]})
    assert len(errs) == 1 and "late" in errs[0]  # 2.5 s delay + most of the 1.6 s fade leaves under 0.5 s of a 4 s line


def test_counter_settles_when_its_printed_number_does():
    """The counter prints whole numbers: 100 -> 77 reads 77 once 97.8% of the eased fade is done, not at 100%."""
    sp = _grid(base=100, fade=23, fade_delay=3.6, counter={"from": 100, "to": 77})
    at = scenes.settle_time(sp, 5.63)
    assert 4.6 < at < 4.9
    assert round(100 + (77 - 100) * style.ease((at + 0.01 - 3.6) / scenes.GRID_FADE_SECS)) == 77


def test_still_counter_needs_nothing():
    assert scenes.settle_time(_grid(base=40, fade=12, counter={"from": 28, "to": 28}), 3.0) is None
    assert scenes.settle_time(_grid(base=100), 3.0) is None


def test_caption_band_covers_the_caption_letters():
    top, bottom = reviewer.caption_band()
    assert top < style.CAPTION_Y < bottom and bottom - top < 2 * style.CAPTION_SIZE


@pytest.mark.slow
def test_tall_grid_counter_on_the_caption_row_is_flagged():
    """s009 (2026-12-05): 137 squares pushed the counter down onto the caption. 100 squares leave room."""
    def run(p):
        tl = frames.timeline(p, [2.5] * len(p["script"]))
        return reviewer.caption_clear(p, tl, {}.__getitem__)
    tall = _grid(base=100, add=37, counter={"from": 100, "to": 137, "prefix": "$"})
    hits = run(_short([_grid(base=100, counter={"from": 100, "to": 100, "prefix": "$"}), tall]))
    assert hits and all(h["line"] == "l1" and h["px"] > 0 for h in hits) and any(h["text"] == "$137" for h in hits)
    assert run(_short([_grid(base=100, add=8, counter={"from": 100, "to": 108})])) == []



@pytest.mark.slow
def test_caption_clear_is_a_shadow_item_and_the_layout_gate_is_unchanged():
    from pta.agents import analysis
    tall = _grid(base=100, add=37, counter={"from": 100, "to": 137, "prefix": "$"})
    p = _short([tall])
    tl = frames.timeline(p, [2.5])
    item = analysis.caption_clear_item(p, tl, {}.__getitem__)
    assert item["result"] == "WARN" and item["measured"] >= 1 and item["evidence"][0]["t"] > 0
    assert reviewer.check_layout(p, tl, {}.__getitem__) == []  # the gate does not see it (shadow only)
    assert analysis.caption_clear_item({**p, "format": "long"}, tl, {}.__getitem__)["result"] == "NA"
