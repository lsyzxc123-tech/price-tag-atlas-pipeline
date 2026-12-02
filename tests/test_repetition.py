"""Repetition guard: every video needs its own finding, data, title shape, scene order and music."""
import copy
import datetime as dt
import json

import pytest

from pta.agents import daily, packager, planner, publisher, reviewer
from test_planner import META, FakeClient, _ctx, new_plan  # noqa: F401  (fixtures)


def remember(con, plan, vid, days_ago=0, **over):
    """Store a plan's signature the way the packager does after a video passes review."""
    sig = {**reviewer.signature(plan), **over}
    con.execute("INSERT INTO scripts(video_id, format, hook, text, occupation, region, plan_sha256, title, datasets, key_expr, conclusion, "
                "insight, scenes, music, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now', ?))",
                (vid, plan["format"], over.get("hook", "An unrelated opening line about wages."), over.get("text", "unrelated words only"),
                 None, "US", "x", sig["title"], sig["datasets"], sig["key_expr"], sig["conclusion"], sig["insight"], sig["scenes"],
                 sig["music"], f"-{days_ago} days"))
    con.commit()


DIFFERENT = dict(title="Rent in Austin on a teacher's pay", key_expr="other", conclusion="Wages in Texas trail rents.",
                 insight="A median teacher in Austin keeps a third of pay after rent.", scenes='["text_card", "stack_bar"]', music="110/3")


def test_insight_is_required_and_must_rest_on_computed_data(sample_plan):
    assert reviewer.check_insight(sample_plan) == []
    p = copy.deepcopy(sample_plan)
    del p["insight"]
    assert "no `insight`" in reviewer.check_insight(p)[0]
    p["insight"] = {"text": "A $100 bill is a piece of paper from 2020.", "facts": ["bill", "y2020"]}
    assert any("computed from a dataset" in e for e in reviewer.check_insight(p))
    p["insight"] = {"text": "Prices rose 31% while the bill lost $40.", "facts": ["rise", "lost"]}
    assert reviewer.check_insight(p) == ["insight number 40 is not backed by its facts"]
    p["insight"] = {"text": "Prices rose in the prior decade too, by 19%.", "facts": ["prior_decade"]}
    for line in p["script"]:
        line["facts"] = [f for f in line.get("facts", []) if f != "prior_decade"]
    assert any("never appears in the script" in e for e in reviewer.check_insight(p))


def test_a_fresh_plan_passes_next_to_different_earlier_videos(con, sample_plan):
    remember(con, sample_plan, "s090", **DIFFERENT)
    assert reviewer.check_originality(sample_plan, con) == []


@pytest.mark.parametrize("over, days, expect", [
    ({**DIFFERENT, "key_expr": None}, 3, "same data and same key number"),          # stored as-is: same expr, same datasets
    ({**DIFFERENT, "conclusion": None}, 3, "same data and same conclusion"),
    ({**DIFFERENT, "title": None}, 20, "title structure repeats"),
    ({**DIFFERENT, "insight": None}, 20, "insight repeats"),
    ({**DIFFERENT, "scenes": None}, 20, "same scene sequence"),
    ({**DIFFERENT, "music": None}, 20, "same music"),
])
def test_each_kind_of_repeat_is_caught(con, sample_plan, over, days, expect):
    p = copy.deepcopy(sample_plan)
    p["packaging"] = {"title": p["titles"][0], "promise": "p", "key": "lost"}
    kept = {k: v for k, v in over.items() if v is not None}  # the None field keeps this plan's own value: that is the repeat
    remember(con, p, "s090", days_ago=days, **kept)
    errs = reviewer.check_originality(p, con)
    assert any(expect in e for e in errs), errs
    assert len(errs) == 1


def test_duplicate_window_is_14_days_and_titles_differ_only_by_numbers_count_as_repeats(con, sample_plan):
    p = copy.deepcopy(sample_plan)
    p["packaging"] = {"title": p["titles"][0], "promise": "p", "key": "lost"}
    remember(con, p, "s090", days_ago=15, **{k: v for k, v in DIFFERENT.items() if k != "key_expr"})
    assert reviewer.check_originality(p, con) == []  # same data and key number, but outside the window
    remember(con, p, "s091", days_ago=40, **{**DIFFERENT, "title": "Your $500 bill quietly lost $61"})
    assert any("title structure repeats s091" in e for e in reviewer.check_originality(p, con))


def test_near_identical_frame_and_third_same_opening_are_caught(con, sample_plan):
    seq = [line["scene"]["type"] for line in sample_plan["script"]]
    near = seq[:-1] + ["text_card"]
    remember(con, sample_plan, "s090", **{**DIFFERENT, "scenes": json.dumps(near)})
    assert any("nearly the same as s090" in e for e in reviewer.check_originality(sample_plan, con))
    con.execute("DELETE FROM scripts")
    for i in (1, 2):
        remember(con, sample_plan, f"s09{i}", **{**DIFFERENT, "scenes": json.dumps([seq[0], "stack_bar", "text_card"]), "music": f"10{i}/3"})
    assert any("also opened on a bill scene" in e for e in reviewer.check_originality(sample_plan, con))


@pytest.mark.slow
def test_dataset_rotation_only_when_another_dataset_exists(con, cpi, sample_plan):
    for i in (1, 2):
        remember(con, sample_plan, f"s09{i}", **{**DIFFERENT, "music": f"10{i}/3", "scenes": json.dumps(["text_card", f"x{i}"])})
    p = new_plan(sample_plan)
    one, _ = planner.problems(copy.deepcopy(p), con, {"cpi_u": (cpi, META)})
    assert not any("different dataset" in e for e in one)
    two, _ = planner.problems(copy.deepcopy(p), con, {"cpi_u": (cpi, META), "other": (cpi, META)})
    assert any("build this one on a different dataset" in e for e in two)


def test_planner_is_told_what_was_already_made(con, sample_plan):
    remember(con, sample_plan, "s090")
    b = planner.brief(con, "short", "s099", None)
    assert sample_plan["insight"]["text"] in b and '"bill", "bill", "unit_grid"' in b and "Write `insight`" in b


def test_long_day_makes_two_videos_and_limits_are_seven_shorts(con, monkeypatch):
    pol = publisher.load_policy()
    sunday = dt.datetime(2026, 12, 6, 0, 0, tzinfo=dt.timezone.utc)  # Sunday 09:00 KST
    assert daily.pick_format(con, pol, sunday) == "long" and daily.pick_format(con, pol, sunday - dt.timedelta(days=1)) == "short"
    made, n = [], iter(range(100))

    def fake_run(c, **kw):
        fmt = daily.pick_format(c, pol, kw["now"])
        made.append(fmt)
        c.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, created_at) VALUES(?,?,?,?,?,?)",
                  (f"k{next(n)}", f"v{len(made)}", "fake", "SCHEDULED", fmt, kw["now"].strftime("%Y-%m-%d %H:%M:%S")))
        return {"result": "OK"}
    monkeypatch.setattr(daily, "run", fake_run)
    assert len(daily.run_day(con, now=sunday)) == 2 and made == ["long", "short"]
    made.clear()
    monday = sunday + dt.timedelta(days=1)
    assert len(daily.run_day(con, now=monday)) == 1 and made == ["short"]
    for d in range(2, 7):
        daily.run_day(con, now=sunday + dt.timedelta(days=d))
    assert con.execute("SELECT COUNT(*) FROM publications WHERE format='short'").fetchone()[0] == 7
    assert daily.pick_format(con, pol, sunday + dt.timedelta(days=6, hours=1)) is None


def test_forced_format_ignores_the_weekday_but_not_the_limits_or_prod(con, monkeypatch):
    pol = publisher.load_policy()
    tuesday = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.timezone.utc)
    assert daily.pick_format(con, pol, tuesday) == "short" and daily.pick_format(con, pol, tuesday, "long") == "long"
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, created_at) VALUES('k','l001','fake','PRIVATE','long',?)",
                (tuesday.strftime("%Y-%m-%d %H:%M:%S"),))
    assert daily.pick_format(con, pol, tuesday, "long") is None
    monkeypatch.setattr(daily, "_save", lambda out: None)
    out = daily.run(con, now=tuesday, env="prod", uploader=object(), fmt="long")
    assert out["result"] == "HOLD"
    calls = []
    monkeypatch.setattr(daily, "run", lambda c, **kw: calls.append(kw) or {"result": "OK"})
    assert len(daily.run_day(con, now=tuesday, fmt="long")) == 1


def series_plan(sample_plan, title="Paycheck vs Rent: nurse, New York"):
    p = copy.deepcopy(sample_plan)
    p["titles"][0] = title
    p["packaging"] = {"title": title, "promise": "p", "key": "lost"}
    return p


def test_fixed_series_may_repeat_its_title_frame_but_nothing_else(con, sample_plan):
    assert reviewer.series_of("Paycheck vs Rent: teacher, Austin") == "paycheck-vs-rent"
    assert reviewer.series_of("Paycheck vs Rent:") is None and reviewer.series_of("Rent vs Paycheck: teacher, Austin") is None
    p = series_plan(sample_plan)
    remember(con, p, "s090", days_ago=10, **{**DIFFERENT, "title": "Paycheck vs Rent: teacher, Austin"})
    assert reviewer.check_originality(p, con) == []  # same frame, different key number, finding, scenes and music
    remember(con, p, "s091", days_ago=40, **{**DIFFERENT, "title": "Paycheck vs Rent: cook, Miami", "music": "90/1",
                                             "scenes": '["text_card"]', "insight": "Cooks in Miami.", "key_expr": reviewer.signature(p)["key_expr"]})
    assert reviewer.check_originality(p, con) == ["series episode rests on the same key number as s091"]  # even after 14 days
    con.execute("DELETE FROM scripts")
    remember(con, p, "s092", **{**DIFFERENT, "title": "Paycheck vs Rent: teacher, Austin", "insight": p["insight"]["text"]})
    assert reviewer.check_originality(p, con) == ["insight repeats s092"]


def test_fixed_series_is_capped_at_two_a_week(con, sample_plan):
    p = series_plan(sample_plan)
    for i, (job, days) in enumerate([("teacher, Austin", 1), ("cook, Miami", 5), ("driver, Chicago", 9)]):
        remember(con, p, f"s09{i}", days_ago=days, **{**DIFFERENT, "title": f"Paycheck vs Rent: {job}", "key_expr": f"k{i}",
                                                      "insight": f"Finding number {i} about {job}.", "music": f"10{i}/3",
                                                      "scenes": json.dumps(["text_card", f"x{i}"])})
    assert reviewer.series_closed(con, "paycheck-vs-rent", p["video_id"])
    assert reviewer.check_originality(p, con) == ["series paycheck-vs-rent already has 2 episodes in the last 7 days"]
    con.execute("DELETE FROM scripts WHERE video_id='s090'")
    assert reviewer.check_originality(p, con) == []  # one this week, one nine days ago
    other = series_plan(sample_plan, "Your $100 bill quietly lost $23")
    remember(con, other, "s095", days_ago=20, **{**DIFFERENT, "title": "Your $500 bill quietly lost $61", "music": "77/2",
                                                 "scenes": '["bill"]', "insight": "Bills."})
    assert any("title structure repeats s095" in e for e in reviewer.check_originality(other, con))  # outside the series nothing changed


def test_packaging_lets_the_series_frame_repeat_until_the_weekly_cap(con, cpi, sample_plan):
    expr = "100 - 100 / (s('cpi_u','2026-09') / s('cpi_u','2020-01'))"
    reply = json.dumps({"candidates": [{"title": "Paycheck vs Rent: nurse, New York", "promise": "p",
                                        "key": {"name": "lost", "expr": expr, "decimals": 0},
                                        "thumbnail": {"prefix": "-$", "suffix": "", "label": "Left after rent", "kicker": ""}}],
                        "pick": 0, "why": "w"})
    data = {"cpi_u": (cpi, META)}
    remember(con, sample_plan, "s090", days_ago=1, **{**DIFFERENT, "title": "Paycheck vs Rent: teacher, Austin"})
    assert planner.decide_packaging(con, "short", "s009", None, data, FakeClient([reply]))["title"].startswith("Paycheck vs Rent")
    remember(con, sample_plan, "s091", days_ago=2, **{**DIFFERENT, "title": "Paycheck vs Rent: cook, Miami"})
    assert planner.decide_packaging(con, "short", "s009", None, data, FakeClient([reply])) is None
