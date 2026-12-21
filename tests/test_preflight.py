"""Preflight: the review checks that need no picture run before the frames are drawn, so a video that
would fail them is never rendered."""
import json
from pathlib import Path

import pytest

from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import daily, planner, producer, reviewer

# Anchored to the repository, so the file passes from any working directory (pytest run inside tests/ too).
ROOT_PLAN = str(Path(__file__).resolve().parents[1] / "ops.sample" / "plans" / "s001-cpi-100-dollars.json")


def test_prepare_gives_the_review_what_it_needs_without_a_video(con, env, sample_plan):
    prep = producer.prepare(ROOT_PLAN, con, tts=FakeTTS())
    assert prep["tl"]["frames"] > 0 and prep["srt"].startswith("1\n") and len(prep["tracks"]["voice"]) > 0
    assert reviewer.preflight(prep) == []
    assert not (env / "artifacts").exists()  # nothing rendered, nothing written


def test_preflight_names_the_same_checks_as_the_review(con, env):
    prep = producer.prepare(ROOT_PLAN, con, tts=FakeTTS())
    prep["tl"]["total"] = 500.0                      # far over a short's length
    prep["raw"]["script"][0]["say"] += " You should invest in this stock now."
    prep["plan"]["script"][0]["say"] += " You should invest in this stock now."
    names = [line.split(":", 1)[0] for line in reviewer.preflight(prep)]
    assert "container" in names and "advice_language" in names
    assert all(n in daily.CHECK_KO for n in names)


@pytest.fixture()
def flow(con, env, monkeypatch, tmp_path):
    """daily.run with the writer, the renderer and the reviewer replaced by counters."""
    monkeypatch.setattr(daily, "MAX_ATTEMPTS", 1)  # the remake loop has its own tests (test_remake.py)
    calls = {"prepare": 0, "produce": 0, "review": 0, "revise": 0, "preflight": []}
    plan = tmp_path / "s900-test.json"
    plan.write_text(json.dumps({"video_id": "s900"}))
    monkeypatch.setattr(daily.store, "load", lambda ds: ({}, {}))
    monkeypatch.setattr(planner, "generate", lambda con, **kw: plan)

    def revise(con, path, bad, **kw):
        calls["revise"] += 1
        return path
    monkeypatch.setattr(planner, "revise", revise)

    def prepare(path, con, tts=None):
        calls["prepare"] += 1
        return {"plan_path": str(path)}
    monkeypatch.setattr(producer, "prepare", prepare)

    def produce(path, con, tts=None, workers=4, prepared=None):
        calls["produce"] += 1
        return {"duration": 40.0, "version": calls["produce"]}
    monkeypatch.setattr(producer, "produce", produce)
    monkeypatch.setattr(reviewer, "preflight", lambda prep: calls["preflight"].pop(0))

    def review(vid, con, env=None, client=None):
        calls["review"] += 1
        return {"verdict": "REVISE", "checks": [{"name": "visual_qa", "result": "FAIL", "evidence": "frame 5 covered"}]}
    monkeypatch.setattr(reviewer, "review", review)

    def run():
        return daily.run(con, env="dev", client=object(), tts=FakeTTS(), fetch=lambda ds, con: {"is_primary_source": True, "last": "x"})
    return calls, run


def test_a_video_that_fails_preflight_twice_is_never_rendered(flow, con):
    calls, run = flow
    calls["preflight"] = [["caption_sync: caption 'it.' at 22.54s"], ["caption_sync: caption 'it.' at 22.54s"]]
    out = run()
    assert out["result"] == "HOLD" and out["reason"] == "review verdict REVISE"
    assert calls["produce"] == 0 and calls["review"] == 0 and calls["revise"] == 1 and calls["prepare"] == 2
    kinds = [(s["step"], s.get("preflight", False)) for s in out["steps"] if s["step"] in ("review", "revise", "produce")]
    assert kinds == [("review", True), ("revise", False), ("review", True)]
    assert con.execute("SELECT COUNT(*) FROM lessons WHERE kind='review_fail'").fetchone()[0] == 2
    assert "자막 싱크" in daily.stop_line(out) and "자동 수정 1회 후에도 걸림" in daily.stop_line(out)


def test_the_rewrite_after_a_failed_review_is_checked_before_its_render(flow):
    calls, run = flow
    calls["preflight"] = [[], ["container: duration 328.3s outside 360.0-540.0s"]]
    out = run()
    assert out["result"] == "HOLD"
    assert calls["produce"] == 1 and calls["review"] == 1 and calls["revise"] == 1  # one render saved, still one rewrite


def test_one_rewrite_only(flow):
    calls, run = flow
    calls["preflight"] = [[], []]
    out = run()
    assert out["result"] == "HOLD" and calls["produce"] == 2 and calls["review"] == 2 and calls["revise"] == 1
