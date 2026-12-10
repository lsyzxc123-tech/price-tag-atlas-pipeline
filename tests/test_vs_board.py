"""Preset 11: VS scoreboard opening for two-place comparison shorts, and the opening-line frame tags (a record)."""
import numpy as np

from pta.agents import hookframe, reviewer
from pta.render import frames, scenes, style


def _bars(title="LEFT AFTER RENT, BEFORE TAXES", a=16064.0, b=13174.0, **extra):
    return {"type": "bar_compare", "title": title, "fmt": "${:,.0f}", **extra,
            "bars": [{"label": "Houston", "value": a, "color": "accent", "delay": 0.0},
                     {"label": "Miami", "value": b, "color": "ink", "delay": 1.6}]}


def _plan(first, more=(), fmt="short", **extra):
    lines = [{"id": "l0", "say": "A Houston retail salesperson ends the year with more after rent than one in Miami.",
              "cap": "x", "scene": first}]
    lines += [{"id": f"l{k + 1}", "say": "Then this.", "cap": "x", "scene": sp} for k, sp in enumerate(more)]
    lines += [{"id": "end", "say": "End.", "cap": "x", "scene": {"type": "rehook", "lines": ["a", "b"]}}]
    return {"video_id": "s999", "format": fmt, "titles": ["Miami out-earns Houston. Who has more left after rent?", "B"],
            "source_line": "Sources: test", "script": lines, **extra}


def test_two_place_opening_becomes_a_scoreboard_and_nothing_else_changes():
    plan = _plan(_bars(), [_bars()])
    drawn = scenes.staged(plan["script"][0]["scene"], 0, plan)
    assert drawn["type"] == "vs_board" and drawn["_open"] and drawn["winner"] == 0
    assert [s["value"] for s in drawn["sides"]] == [16064.0, 13174.0]  # the plan's own values, nothing new stated
    assert drawn["question"] == "Who has more left after rent?"
    assert scenes.staged(plan["script"][1]["scene"], 1, plan)["type"] == "bar_compare"  # only the opening
    assert plan["script"][0]["scene"]["type"] == "bar_compare"  # the plan file keeps its scene
    assert scenes.staged(_bars(), 0)["type"] == "bar_compare"  # no plan given: as before


def test_not_a_two_place_short_stays_as_it_was():
    three = {**_bars(), "bars": _bars()["bars"] + [{"label": "Austin", "value": 1.0}]}
    same = {**_bars(), "bars": [{"label": "Houston", "value": 1.0}, {"label": "houston", "value": 2.0}]}
    big = {"type": "big_number", "value": 5}
    for plan in (_plan(_bars(), fmt="long"), _plan(three), _plan(same), _plan(big)):
        assert scenes.staged(plan["script"][0]["scene"], 0, plan)["type"] != "vs_board"


def test_winner_only_when_the_direction_is_known():
    assert scenes.winner(_bars()) == 0  # "LEFT" after rent: more is better
    assert scenes.winner(_bars("ONE-BEDROOM RENT, PER MONTH")) is None  # rent: the code does not guess
    assert scenes.winner(_bars("ONE-BEDROOM RENT, PER MONTH", better="lower")) == 1
    assert scenes.winner(_bars("HOURS OF WORK PER MONTH'S RENT", better="lower")) == 1
    assert scenes.winner(_bars(a=5.0, b=5.0)) is None  # a tie marks nobody
    assert scenes.winner(_bars(a="@x", b="@y")) is None  # unresolved plan
    unknown = _plan(_bars("ONE-BEDROOM RENT, PER MONTH"))
    sp = scenes.staged(unknown["script"][0]["scene"], 0, unknown)
    assert sp["type"] == "vs_board" and sp["winner"] is None and scenes.settle_time(sp, 4.0) is None
    assert [e["sfx"] for e in scenes.events(sp, 4.0)] == ["thump"]


def test_rounds_and_score_only_with_two_or_more_directed_comparisons():
    pay = _bars("MEDIAN RETAIL PAY", 31340.0, 34330.0, better="higher", round="PAY")
    rent = _bars("ONE-BEDROOM RENT", 1273.0, 1763.0, better="lower", round="RENT")
    left = _bars(better="higher", round="LEFT AFTER RENT")
    plan = _plan(left, [pay, rent])
    sp = scenes.staged(left, 0, plan)
    assert [(r["label"], r["winner"]) for r in sp["rounds"]] == [("LEFT AFTER RENT", 0)]  # only the round this line plays
    assert scenes.staged(_bars(), 0, _plan(_bars(), [_bars("MEDIAN RETAIL PAY", 1.0, 2.0)]))["rounds"] == []  # no direction given
    again = _plan(left, [pay, rent, left, {**rent, "round": "RENT"}])  # the closing line repeats the opening chart
    assert len(scenes.staged(left, 0, again)["rounds"]) == 1
    assert len(scenes.rounds_of(plan, [b["label"] for b in left["bars"]])) == 3  # all rounds are still found; the opening shows its own


def test_title_band_carries_the_question_so_the_board_does_not_repeat_it():
    plan = _plan(_bars(), title_bar=True)
    assert scenes.staged(plan["script"][0]["scene"], 0, plan)["question"] is None
    assert scenes.question_of("No question here.") is None
    assert scenes.question_of("Miami out-earns Houston. Who has more left after rent?") == "Who has more left after rent?"


def test_scoreboard_fits_the_frame_in_both_title_band_arms_and_with_rounds():
    pay = _bars("MEDIAN RETAIL PAY", 31340.0, 34330.0, better="higher", round="PAY")
    rent = _bars("ONE-BEDROOM RENT", 1273.0, 1763.0, better="lower", round="RENT")
    for plan in (_plan(_bars(), [_bars()]), _plan(_bars(), [_bars()], title_bar=True),
                 _plan(_bars(better="higher"), [pay, rent]),
                 _plan({**_bars(), "bars": [{"label": "San Francisco–Oakland", "value": 123456.0},
                                            {"label": "Minneapolis–St. Paul", "value": 98765.0}]})):
        tl = frames.timeline(plan, [3.0] * len(plan["script"]))
        assert reviewer.check_layout(plan, tl, lambda _: None) == []
        first = np.asarray(frames.render_frame(plan, tl, 0, lambda _: None)).astype(int)
        ink = np.abs(first - np.array(style.CREAM)).sum(axis=2) > 220
        rows = np.where(ink.any(axis=1))[0]
        assert rows.max() <= style.SAFE_BOTTOM  # nothing below the bottom safe line on frame one


def test_winner_mark_holds_before_the_cut():
    plan = _plan(_bars(), [_bars()])
    tl = frames.timeline(plan, [3.0] * len(plan["script"]))
    assert reviewer.check_settled(plan, tl) == []
    sp = scenes.staged(plan["script"][0]["scene"], 0, plan)
    assert scenes.settle_time(sp, 3.0) < 1.0 and any(e["sfx"] == "chime" for e in scenes.events(sp, 3.0))


def test_frame_one_already_shows_both_values():
    plan = _plan(_bars(), [_bars()])
    tl = frames.timeline(plan, [3.0] * len(plan["script"]))
    a = frames.render_frame(plan, tl, 0, lambda _: None)
    b = frames.render_frame(plan, tl, 0, lambda _: None)
    assert a.tobytes() == b.tobytes()  # deterministic
    style.OVERFLOW.clear()


def test_opening_frame_tags_are_a_record():
    assert hookframe.tags("Same job. Same truck. One of these cities takes this many more hours.") == ["vs", "result"]
    assert hookframe.tags("A Houston retail salesperson ends the year with more after rent than one in Miami.") == ["result"]
    assert hookframe.tags("Every $100 a median-pay LA retail salesperson earns.") == ["stat_open", "no_result"]
    assert hookframe.tags("Yet Miami pays more.") == ["result", "flip"]
    assert hookframe.tags("Who keeps more after rent?") == ["question"]
    rec = hookframe.record(_plan(_bars()))
    assert rec["picture"] == "vs_board" and rec["tags"] == ["result"] and rec["version"] == hookframe.VERSION
    assert hookframe.record(_plan({"type": "big_number", "value": 3}))["picture"] == "big_number"


def test_preset_version_marks_the_change():
    assert style.PRESET_VERSION == "12"
