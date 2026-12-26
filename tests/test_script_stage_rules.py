"""The title step must not choose a promise the script step is bound to refuse: the same region as the previous video, or a third
video in a row on the same datasets. (In one run the script dropped the promised number to get past those rules and the video
number was lost.) Replayed answers and synthetic series only: no model call."""
import json

import pytest

from pta.agents import planner
from test_planner import META, FakeClient, _ctx  # noqa: F401  (fixture)

OEWS = {"29-1141@16980": 90000.0, "41-2031@16980": 30000.0, "29-1141@26420": 80000.0, "41-2031@26420": 35000.0}
RENT = {"16980:br1": 1500.0, "26420:br1": 1200.0}
CPI = {"2017-01": 100.0, "2026-09": 130.0}
DATA = {"oews_metro_median": (OEWS, META), "acs_metro_rent": (RENT, META), "cpi_u": (CPI, META)}
CHI = "s('oews_metro_median','29-1141@16980') / s('oews_metro_median','41-2031@16980')"        # 3.0: Chicago-like code
HOU = "s('oews_metro_median','29-1141@26420') / s('oews_metro_median','41-2031@26420')"        # 2.29: another metro
CPI_EXPR = "s('cpi_u','2026-09') / s('cpi_u','2017-01') * 10"                                  # 13


def cand(title, expr, name):
    return {"title": title, "promise": "p", "key": {"name": name, "expr": expr, "decimals": 1},
            "surprise": {"kind": "gap", "naive": {"expr": "1", "says": "x"}},
            "thumbnail": {"prefix": "", "suffix": "", "label": "A long enough label", "kicker": "k"}}


def reply(*cs):
    return json.dumps({"candidates": list(cs), "pick": 0, "why": "w"})


def put(con, vid, fmt, datasets, key_expr, region="Chicago metro area", occupation="Nurses and retail"):
    con.execute("INSERT INTO scripts(video_id, format, hook, text, occupation, region, plan_sha256, datasets, key_expr) VALUES(?,?,?,?,?,?,?,?,?)",
                (vid, fmt, "h" + vid, "t" + vid, occupation, region, "x", json.dumps(sorted(datasets)), key_expr))
    con.commit()


def decide(con, client):
    return planner.decide_packaging(con, "short", "s050", None, DATA, client)


def test_a_promise_in_the_region_of_the_previous_video_is_dropped_and_another_one_is_made(con):
    put(con, "s049", "short", {"oews_metro_median", "acs_metro_rent"}, CHI)
    c = FakeClient([reply(cand("Do Chicago nurses out-earn retail workers?", CHI, "chi_x"), cand("Do Memphis nurses out-earn retail workers?", HOU, "mem_x"))])
    pk = decide(con, c)
    assert pk is not None and pk["title"].startswith("Do Memphis") and pk["rejected_titles"] == []
    sent = c.requests[0]["messages"][0]["content"]
    assert "do not choose the same region" in sent and "Chicago metro area" in sent and "choose a different occupation" in sent


def test_when_every_candidate_would_be_turned_back_nothing_is_written_and_no_script_is_paid(con, monkeypatch):
    monkeypatch.setattr(planner.packscore, "gate", lambda *a, **k: {"mode": "enforce", "pass_score": 60, "candidates": 5, "studio_titles": 0})
    put(con, "s049", "short", {"oews_metro_median"}, CHI)
    c = FakeClient([reply(cand("Do Chicago nurses out-earn retail workers?", CHI, "chi_x"))])
    with pytest.raises(planner.PlanRejected, match="same region"):
        decide(con, c)
    assert len(c.requests) == 1  # only the title call was made


def test_a_third_short_in_a_row_on_the_same_datasets_needs_a_key_on_another_dataset(con):
    for v in ("s047", "s048"):
        put(con, v, "short", {"oews_metro_median", "acs_metro_rent"}, "s('x','y')", region="Elsewhere")
    c = FakeClient([reply(cand("Do Memphis nurses out-earn retail workers?", HOU, "mem_x"), cand("Did prices rise 13x since 2017?", CPI_EXPR, "cpi_x"))])
    pk = decide(con, c)
    assert pk["title"].startswith("Did prices")
    assert "oews_metro_median" in c.requests[0]["messages"][0]["content"] and "at least one other dataset" in c.requests[0]["messages"][0]["content"]


def test_nothing_is_added_when_the_previous_videos_leave_no_constraint(con):
    put(con, "s049", "short", {"cpi_u"}, CPI_EXPR, region="US", occupation=None)
    c = FakeClient([reply(cand("Do Chicago nurses out-earn retail workers?", CHI, "chi_x"))])
    assert decide(con, c) is not None
    assert "turns these back later" not in c.requests[0]["messages"][0]["content"]


def test_the_check_itself():
    ctx = {"metros": {"16980"}, "rotated": {"a", "b"}, "region": None, "occupation": None}
    assert "same region" in planner.script_stage_problem("s('oews_metro_median','29-1141@16980')", ctx, 3)
    assert "same region" in planner.script_stage_problem("s('acs_metro_rent','16980:br1')", ctx, 3)
    assert planner.script_stage_problem("s('oews_metro_median','29-1141@26420')", ctx, 3) is None
    assert planner.script_stage_problem("s('a','k') + s('b','k')", ctx, 3) and planner.script_stage_problem("s('a','k') + s('c','k')", ctx, 3) is None
    assert planner.script_stage_problem("s('a','k')", ctx, 1) is None  # one dataset on hand: no rotation is possible
