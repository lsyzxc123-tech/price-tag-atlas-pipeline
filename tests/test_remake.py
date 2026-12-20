"""A run whose video fails the review is made again (up to four plans), never uploaded as it is."""
import json

import pytest

from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import daily, planner, producer, publisher, reviewer

PASS = {"verdict": "PASS", "checks": []}
FAIL = {"verdict": "REVISE", "checks": [{"name": "fact_check", "result": "FAIL", "evidence": "x"}]}


@pytest.fixture()
def flow(con, env, monkeypatch, tmp_path):
    seen = {"topics": [], "reviews": [], "published": []}
    monkeypatch.setattr(daily.store, "load", lambda ds: ({"2020-01": 1.0, "2020-03": 2.0}, {}) if ds == "gappy" else ({"2020-01": 1.0, "2020-02": 2.0}, {}))

    def generate(con, **kw):
        seen["topics"].append(kw["topic"])
        p = tmp_path / f"s{900 + len(seen['topics'])}.json"
        p.write_text(json.dumps({"video_id": p.stem}))
        return p
    monkeypatch.setattr(planner, "generate", generate)
    monkeypatch.setattr(planner, "revise", lambda con, path, bad, **kw: path)
    monkeypatch.setattr(producer, "prepare", lambda path, con, tts=None: {})
    monkeypatch.setattr(producer, "produce", lambda *a, **k: {"duration": 40.0, "version": 1})
    monkeypatch.setattr(reviewer, "preflight", lambda prep: [])
    results = []

    def review(vid, con, env=None, client=None):
        seen["reviews"].append(vid)
        return results.pop(0)
    monkeypatch.setattr(reviewer, "review", review)
    monkeypatch.setattr(publisher, "publish", lambda vid, *a, **k: seen["published"].append(vid) or {"status": "SCHEDULED"})

    def run():
        return daily.run(con, env="dev", client=object(), tts=FakeTTS(), fetch=lambda ds, con: {"is_primary_source": True, "last": "x"})
    return seen, results, run


def test_second_plan_passes_and_is_the_one_published(flow):
    seen, results, run = flow
    results += [FAIL, FAIL, PASS]  # plan 1 and its rewrite fail, the fresh plan passes
    out = run()
    assert out["result"] == "OK" and out["attempts"] == 2
    assert seen["published"] == ["s902"] and seen["topics"][0] == seen["topics"][1]


def test_all_four_plans_failing_holds_and_publishes_nothing(flow, con):
    seen, results, run = flow
    results += [FAIL] * 8
    out = run()
    assert out["result"] == "HOLD" and out["attempts"] == 4 and not seen["published"]
    assert len(seen["topics"]) == 4
    assert "Safe mode" in seen["topics"][3] and "Choose a different question" in seen["topics"][2]
    assert "재제작 4회" in daily.stop_line(out)


def test_safe_topic_takes_the_dataset_without_a_missing_month(flow):
    seen, results, run = flow
    data = {"gappy": ({"2020-01": 1.0, "2020-03": 2.0}, {}), "full": ({"2020-01": 1.0, "2020-02": 2.0}, {})}
    assert "dataset full" in daily.safe_topic(data)


def test_safe_topic_uses_a_listed_question_when_its_data_has_no_hole(flow):
    full = {"cpi_u": ({"2020-01": 1.0, "2020-02": 2.0}, {}), "cpi_new_vehicles": ({"2020-01": 1.0, "2020-02": 2.0}, {})}
    assert "Use only" in daily.safe_topic(full) and ("cpi_u" in daily.safe_topic(full) or "cpi_new_vehicles" in daily.safe_topic(full))
    gappy = {"cpi_u": ({"2020-01": 1.0, "2020-03": 2.0}, {}), "cpi_new_vehicles": ({"2020-01": 1.0, "2020-03": 2.0}, {})}
    assert "use only the dataset" in daily.safe_topic(gappy)  # no listed question is eligible: generic ask


def test_fourth_plan_can_pass(flow):
    seen, results, run = flow
    results += [FAIL] * 6 + [PASS]
    out = run()
    assert out["result"] == "OK" and out["attempts"] == 4 and seen["published"] == ["s904"]


def test_a_day_with_six_failed_attempts_stops_early(flow, con, monkeypatch):
    seen, results, run = flow
    results += [FAIL] * 8
    monkeypatch.setattr(daily, "fails_today", lambda con, day: 4)
    out = run()
    assert out["result"] == "HOLD" and out["attempts"] == 2


def test_budget_stops_the_loop(flow, monkeypatch):
    seen, results, run = flow
    results += [FAIL] * 8

    def gen(con, **kw):
        if seen["topics"]:
            raise daily.claude_api.budget.BudgetExceeded("daily cap: 6.00+1.00 > 6.0")
        seen["topics"].append(kw["topic"])
        return planner_path
    import pathlib, tempfile
    d = pathlib.Path(tempfile.mkdtemp()); planner_path = d / "s901.json"; planner_path.write_text('{"video_id": "s901"}')
    monkeypatch.setattr(planner, "generate", gen)
    out = run()
    assert out["result"] == "HOLD" and "daily cap" in out["reason"] and not seen["published"]


VISUAL = {"verdict": "REVISE", "checks": [{"name": "visual_qa", "result": "FAIL", "evidence": "frame 3: line leaves the chart"}]}


def test_the_same_picture_fault_twice_stops_the_run_before_another_number(flow):
    seen, results, run = flow
    results += [VISUAL] * 8
    out = run()
    assert out["result"] == "HOLD" and out["attempts"] == 2 and not seen["published"]
    assert out["reason"].startswith("same fault twice (visual_qa)")


def test_a_picture_fault_then_a_script_fault_keeps_going(flow):
    seen, results, run = flow
    results += [VISUAL, VISUAL, FAIL, FAIL, PASS]
    out = run()
    assert out["result"] == "OK" and out["attempts"] == 3
