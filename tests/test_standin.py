"""The day's production runs once, whichever of the 06:17 schedule, the 06:50 stand-in or a manual run starts first."""
import datetime as dt

from pta import cli
from pta.agents import daily

UTC = dt.timezone.utc


def test_production_day_is_claimed_once_per_local_day(con):
    morning = dt.datetime(2026, 12, 3, 21, 17, tzinfo=UTC)  # 12-04 06:17 KST
    assert daily.claim_production_day(con, morning) == "2026-12-04"
    _uploaded(con, morning + dt.timedelta(minutes=20))  # the 06:17 production uploaded its video
    assert daily.claim_production_day(con, morning + dt.timedelta(minutes=33)) is None  # the 06:50 stand-in
    assert daily.claim_production_day(con, morning + dt.timedelta(hours=2)) is None  # a schedule GitHub started late
    assert daily.claim_production_day(con, morning + dt.timedelta(days=1)) == "2026-12-05"


def test_run_daily_once_a_day_skips_without_calling_anything(con, monkeypatch, capsys):
    daily.claim_production_day(con)
    _uploaded(con, dt.datetime.now(UTC))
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


def _uploaded(con, now):
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, created_at) VALUES('k','s1','youtube','SCHEDULED',?)",
                (now.strftime("%Y-%m-%d %H:%M:%S"),))
    con.commit()


def test_a_day_without_an_uploaded_video_stays_open(con, monkeypatch):
    calls = []
    for _ in range(3):
        _run(monkeypatch, [HELD_REVIEW], calls)  # a rendered video that failed its review does not close the day
    assert len(calls) == 3


def test_an_uploaded_video_closes_the_day(con, monkeypatch):
    calls = []
    _run(monkeypatch, [HELD_PLAN], calls)
    _uploaded(con, dt.datetime.now(UTC))
    _run(monkeypatch, [HELD_PLAN], calls)
    assert len(calls) == 1


def test_failed_attempt_cap_closes_the_day(con, monkeypatch):
    calls = []
    _run(monkeypatch, [HELD_PLAN], calls)
    for _ in range(daily.MAX_FAILS_PER_DAY):
        daily.bump_fails(con, dt.datetime.now(UTC).astimezone(daily.publisher.ZoneInfo("Asia/Seoul")).date().isoformat())
    _run(monkeypatch, [HELD_PLAN], calls)
    assert len(calls) == 1


def test_stand_in_after_a_started_day_says_retry_not_missed(con, monkeypatch):
    daily.claim_production_day(con)  # the 06:17 run started the day and ended without a video
    monkeypatch.setattr(daily, "run_day", lambda *a, **k: [{"result": "HOLD", "reason": "x", "env": "prod", "steps": []}])
    sent = {}
    monkeypatch.setattr(daily, "notify", lambda c, outs, **k: sent.setdefault("text", daily.message(outs)) and "sent")
    cli.main(["run-daily", "--once-a-day", "--standin"])
    assert sent["text"].splitlines()[1] == daily.RETRY_LINE and daily.STANDIN_LINE not in sent["text"]


def test_same_kind_of_fault_twice_is_detected():
    a = ["visual_qa: frame 19: line above the axis"]
    b = ["visual_qa: frame 7: no gap drawn", "captions: too long"]
    assert daily.repeated_faults(daily.fault_kinds(a), b) == {"visual_qa"}
    assert daily.repeated_faults(daily.fault_kinds(a), ["captions: too long"]) == set()
    assert daily.repeated_faults(daily.fault_kinds(["fact_check: x"]), ["fact_check: y"]) == set()  # script faults keep four attempts
    assert daily.repeated_faults(set(), b) == set()
