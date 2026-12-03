"""The day's production runs once, whichever of the 06:17 schedule, the 06:50 stand-in or a manual run starts first."""
import datetime as dt

from pta import cli
from pta.agents import daily

UTC = dt.timezone.utc


def test_production_day_is_claimed_once_per_local_day(con):
    morning = dt.datetime(2026, 12, 3, 21, 17, tzinfo=UTC)  # 12-04 06:17 KST
    assert daily.claim_production_day(con, morning) == "2026-12-04"
    assert daily.claim_production_day(con, morning + dt.timedelta(minutes=33)) is None  # the 06:50 stand-in
    assert daily.claim_production_day(con, morning + dt.timedelta(hours=2)) is None  # a schedule GitHub started late
    assert daily.claim_production_day(con, morning + dt.timedelta(days=1)) == "2026-12-05"


def test_run_daily_once_a_day_skips_without_calling_anything(con, monkeypatch, capsys):
    daily.claim_production_day(con)
    monkeypatch.setattr(daily, "run_day", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    monkeypatch.setattr(daily, "notify", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not notify")))
    assert cli.main(["run-daily", "--once-a-day", "--standin"]) == 0
    assert "already started" in capsys.readouterr().out


def test_run_daily_without_the_flag_still_runs(con, monkeypatch):
    daily.claim_production_day(con)
    seen = []
    monkeypatch.setattr(daily, "run_day", lambda *a, **k: seen.append(k) or [{"result": "OK", "env": "test", "steps": []}])
    monkeypatch.setattr(daily, "notify", lambda *a, **k: "off")
    assert cli.main(["run-daily"]) == 0 and seen


def test_stand_in_says_so_in_the_owner_summary(con, monkeypatch):
    monkeypatch.setattr(daily, "run_day", lambda *a, **k: [{"result": "HOLD", "reason": "x", "env": "prod", "steps": []}])
    sent = {}
    monkeypatch.setattr(daily, "notify", lambda c, outs, **k: sent.setdefault("text", daily.message(outs)) and "sent")
    cli.main(["run-daily", "--once-a-day", "--standin"])
    assert sent["text"].splitlines()[1] == daily.STANDIN_LINE
    assert daily.STANDIN_LINE not in daily.message([{"result": "HOLD", "reason": "x", "env": "prod", "steps": []}])


HELD_PLAN = {"result": "HOLD", "reason": "plan rejected after 2 revisions", "env": "prod", "steps": [{"step": "plan"}]}
HELD_REVIEW = {"result": "HOLD", "reason": "review", "env": "prod", "steps": [{"step": "produce"}, {"step": "review"}]}


def _run(monkeypatch, outs, calls):
    monkeypatch.setattr(daily, "run_day", lambda *a, **k: calls.append(1) or [dict(o) for o in outs])
    monkeypatch.setattr(daily, "notify", lambda *a, **k: "off")
    return cli.main(["run-daily", "--once-a-day"])


def test_a_day_with_no_video_made_gets_exactly_one_more_try(con, monkeypatch):
    calls = []
    _run(monkeypatch, [HELD_PLAN], calls)
    _run(monkeypatch, [HELD_PLAN], calls)  # the retry runs and fails the same way
    _run(monkeypatch, [HELD_PLAN], calls)  # no third run
    assert len(calls) == 2


def test_a_rendered_or_uploaded_video_closes_the_day(con, monkeypatch):
    for outs in ([HELD_REVIEW], [{"result": "OK", "env": "prod", "steps": []}]):
        con.execute("DELETE FROM settings"); con.commit()
        calls = []
        _run(monkeypatch, outs, calls)
        _run(monkeypatch, outs, calls)
        assert len(calls) == 1
