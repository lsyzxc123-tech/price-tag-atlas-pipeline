"""Curiosity rules: surprising finding checked in code, question title, plain first line, pre-tax wording."""
import datetime as dt
import json

import pytest

from pta.agents import curiosity, planner, reviewer
from test_planner import META, FakeClient, _ctx, plans_dir  # noqa: F401  (fixtures)

UTC = dt.timezone.utc
ON = {"mode": "on", "version": "c1", "from": "2026-12-05T00:00:00+09:00", "min_gap_ratio": 1.5}


@pytest.fixture()
def rules_on(tmp_path, monkeypatch):
    f = tmp_path / "curiosity.json"
    f.write_text(json.dumps({**ON, "from": None}))
    monkeypatch.setattr(curiosity, "PATH", f)
    return f


def test_rules_switch_on_at_their_start_and_sample_is_off(tmp_path):
    assert curiosity.settings()["active"] is False  # ops.sample keeps them off, so older tests run unchanged
    f = tmp_path / "c.json"
    f.write_text(json.dumps(ON))
    assert curiosity.settings(dt.datetime(2026, 12, 4, 14, 59, tzinfo=UTC), f)["active"] is False
    assert curiosity.settings(dt.datetime(2026, 12, 4, 15, 0, tzinfo=UTC), f)["active"] is True
    f.write_text(json.dumps({**ON, "mode": "off"}))
    assert curiosity.settings(dt.datetime(2027, 1, 1, tzinfo=UTC), f)["active"] is False


def test_surprise_is_arithmetic():
    assert curiosity.surprise_problem(9000, -1200, "flip", 1.5) is None          # pays more, keeps less
    assert "no flip" in curiosity.surprise_problem(9000, 1200, "flip", 1.5)
    assert curiosity.surprise_problem(3.0, 6.3, "gap", 1.5) is None              # twice the overall rise
    assert curiosity.surprise_problem(30, 10, "gap", 1.5) is None                # a third
    assert "gap too small" in curiosity.surprise_problem(30, 36, "gap", 1.5)
    assert "unknown" in curiosity.surprise_problem(1, 2, "wow", 1.5)


def test_title_is_a_question_that_keeps_the_answer():
    assert curiosity.title_problem("Which city leaves a nurse more after rent?", 3214.6) is None
    assert "not a question" in curiosity.title_problem("Nurse pay minus rent in two cities", 3214.6)
    assert "gives away" in curiosity.title_problem("Does New York leave a nurse $3,215 less?", 3214.6)
    assert curiosity.title_problem("Did 2024 rent eat a nurse's raise?", 3214.6) is None  # years are fine


# ---------- packaging step
def cands(pick=0):
    def c(title, kind, naive, key):
        return {"title": title, "promise": "p", "key": {"name": "gap", "expr": key, "decimals": 0},
                "surprise": {"kind": kind, "naive": {"expr": naive, "says": "obvious"}},
                "thumbnail": {"prefix": "$", "suffix": "", "label": "What $100 buys since 2020", "kicker": "2020 to 2026"}}
    up = "s('cpi_u','2026-09') - s('cpi_u','2020-01')"
    return json.dumps({"candidates": [
        c("How much more does $100 of groceries cost now?", "gap", "1", up),          # 30x: passes
        c("Prices rose a lot since 2020", "gap", "1", up),                            # not a question
        c("Did prices rise since 2020?", "flip", "1", up),                            # both positive: no flip
        c("Did prices rise since 2020 at all?", "gap", up + " - 1", up),              # ratio near 1
    ], "pick": pick, "why": "w"})


def test_packaging_keeps_only_surprising_question_titles(con, cpi, rules_on):
    pk = planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient([cands(pick=2)]))
    assert pk["title"] == "How much more does $100 of groceries cost now?" and pk["curiosity"] == "c1"
    assert pk["surprise"]["kind"] == "gap" and pk["surprise"]["naive_value"] == 1
    assert pk["rejected_titles"] == []
    user = FakeClient([cands()])
    planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, user)
    assert "Curiosity rules" in user.requests[0]["messages"][0]["content"]
    none = json.loads(cands())
    none["candidates"] = none["candidates"][1:]
    with pytest.raises(planner.PlanRejected):
        planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient([json.dumps(none)]))
    with pytest.raises(planner.PlanRejected):
        planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient(["no json", "no json"]))


def test_packaging_without_rules_is_unchanged(con, cpi):
    pk = planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient([cands()]))
    assert "curiosity" not in pk and len(pk["rejected_titles"]) == 3


def test_apply_packaging_stamps_the_version_and_the_obvious_measure():
    plan = {"format": "long", "titles": ["a", "b"], "data_points": {}}
    planner.apply_packaging(plan, {"title": "T?", "promise": "P", "name": "k", "expr": "1+1", "decimals": 0, "rejected_titles": [],
                                   "curiosity": "c1", "surprise": {"kind": "flip", "naive_expr": "2-3", "naive_value": -1, "naive_says": "s"},
                                   "thumbnail": {"prefix": "$", "suffix": "", "label": "L", "kicker": ""}})
    assert plan["curiosity"] == "c1" and plan["data_points"][curiosity.NAIVE]["expr"] == "2-3"
    assert plan["packaging"]["surprise"] == {"kind": "flip", "naive": curiosity.NAIVE}
    assert plan["thumbnail"]["number"] == "@k|0"


# ---------- script checks
def line(i, cap, facts=None, scene=None):
    return {"id": f"l{i}", "say": cap, "cap": cap, "facts": facts or [], "scene": scene or {"type": "text_card"}}


def plan_c1():
    """HOOK on the result, then the obvious measure against it, then the why (owner's default flow, 2026-12-05)."""
    script = [line(0, "Chicago leaves a nurse $3,215 more a year after rent.", ["gap"]),
              line(1, "Even though New York pays her $9,000 more. How?", ["surprise_naive"]),
              *[line(i, f"Step {i}.") for i in range(2, 9)],
              line(9, "Before taxes, that is the gap.")]
    return {"format": "short", "curiosity": "c1", "titles": ["Which city leaves a nurse more after rent?", "Pay more, keep more?"],
            "packaging": {"title": "Which city leaves a nurse more after rent?", "promise": "p", "key": "gap",
                          "surprise": {"kind": "flip", "naive": "surprise_naive"}},
            "data_points": {"surprise_naive": {"literal": 9000, "why": "t"}, "gap": {"literal": -3214.6, "why": "t"}},
            "script": script}


TL = {"starts": [i * 4.0 for i in range(10)], "durs": [3.8] * 10, "total": 40.5}


def test_a_plan_made_under_the_rules_passes_them():
    assert curiosity.check(plan_c1(), TL) == []
    assert reviewer.check_promise(plan_c1()) == []  # the result still opens the video
    assert reviewer.check_intro(plan_c1(), TL) == []


def test_each_rule_catches_its_own_break():
    stat = plan_c1()
    stat["script"][0]["say"] = "In 2024 the median-pay nurse in Chicago kept more."
    assert any("statistics wording" in e for e in curiosity.check(stat, TL))
    title = plan_c1()
    title["titles"][0] = "Chicago leaves a nurse $3,215 more"
    assert any("title A: title is not a question" in e for e in curiosity.check(title, TL))
    title["titles"][0] = "Does Chicago leave a nurse $3,215 more?"
    assert any("gives away" in e for e in curiosity.check(title, TL))
    dull = plan_c1()
    dull["data_points"]["gap"]["literal"] = 3214.6
    assert any("not surprising" in e for e in curiosity.check(dull, TL))
    unseen = plan_c1()
    unseen["script"][1]["facts"] = []
    assert any("never shown" in e for e in curiosity.check(unseen, TL))
    missing = plan_c1()
    del missing["data_points"]["surprise_naive"]
    assert any("is missing" in e for e in curiosity.check(missing, TL))


def test_pay_minus_rent_is_not_take_home():
    p = plan_c1()
    p["script"][9] = line(9, "That is her take-home pay after rent.")
    assert any("take-home" in e for e in curiosity.check(p, TL))
    p["description"] = "What is left to spend in Chicago?"
    assert sum("no tax is computed" in e for e in curiosity.check(p, TL)) == 2
    p["data_points"]["tax_est"] = {"literal": 1, "why": "t"}  # a plan that computes taxes may say it
    assert curiosity.check(p, TL) == []


def test_older_plans_keep_older_checks(sample_plan):
    assert curiosity.check(sample_plan, TL) == []  # no stamp: made before the rules
    late = plan_c1()
    late["script"][0]["facts"], late["script"][1]["facts"] = [], ["surprise_naive"]
    late["script"][5]["facts"] = ["gap"]
    assert any("not stated in the first 2 lines" in e for e in reviewer.check_promise(late))


@pytest.mark.slow
def test_generate_makes_a_plan_under_the_rules(con, cpi, sample_plan, plans_dir, monkeypatch, rules_on):
    from test_planner import new_plan
    monkeypatch.setattr(planner, "PACKAGING", True)
    lost = "100 - 100 / (s('cpi_u','2026-09') / s('cpi_u','2020-01'))"
    pack = json.dumps({"candidates": [{"title": "Did your $100 bill lose anything since 2020?", "promise": "p",
                                       "key": {"name": "lost", "expr": lost, "decimals": 0},
                                       "surprise": {"kind": "gap", "naive": {"expr": "100", "says": "the bill still says 100"}},
                                       "thumbnail": {"prefix": "-$", "suffix": "", "label": "What $100 lost since 2020", "kicker": ""}}],
                       "pick": 0, "why": "w"})
    p = new_plan(sample_plan)
    p["titles"][1] = "What is your $100 bill worth now?"
    p["script"][0]["facts"] = ["bill", "surprise_naive"]
    c = FakeClient([pack, json.dumps(p)])
    out = json.loads(planner.generate(con, client=c, data={"cpi_u": (cpi, META)}).read_text())
    assert out["curiosity"] == "c1" and out["packaging"]["surprise"] == {"kind": "gap", "naive": "surprise_naive"}
    assert out["data_points"]["surprise_naive"]["expr"] == "100"
    assert "HOOK the unexpected result first" in c.requests[1]["messages"][0]["content"]
