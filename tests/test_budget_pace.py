"""Daily pace line (one approved month at a time): a bad day cannot eat the month; a started video is never stopped half way."""
from datetime import datetime, timedelta, timezone

import pytest

from pta.core import budget, config

NOW = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)  # 21 days left including today
CONFIGURED_PACE_MONTH = config.PACE_MONTH  # the real setting, read before any test patches it


@pytest.fixture(autouse=True)
def _month_budget_50(monkeypatch):
    """These tests pin the pace mechanism on a $50 month. At the $70 cap (owner, 2026-12-15) the daily cap binds before the pace line does."""
    monkeypatch.setattr(config, "CAP_LLM_MONTH", 50.0)
    monkeypatch.setattr(config, "CAP_PER_MONTH", 50.0)
    monkeypatch.setattr(config, "PACE_MONTH", "2026-12")  # the mechanism tests run on December dates; the real month is pinned in its own test below


def _old(con, video_id, usd=1.0, days=3):
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, ts) VALUES('anthropic',?,?,datetime('now',?))", (video_id, usd, f"-{days} day"))
    con.commit()


def test_pace_stops_a_new_video_not_one_in_progress(con):
    budget.record(con, "anthropic", 2.5, video_id="v0")
    budget.record(con, "anthropic", 2.5, video_id="v1")  # a bad day
    share = config.PACE_DAY_MULT * (config.CAP_LLM_MONTH - config.PACE_MARGIN) / 21  # budget at the start of today, margin kept back
    assert budget.day_allowance(con, NOW) == pytest.approx(share)
    budget.check(con, 0.3, "v1", now=NOW)  # the same video goes on (review, rewrite)
    with pytest.raises(budget.BudgetExceeded, match="pace"):
        budget.check(con, 0.3, "v2", now=NOW)  # another video on a day already over its share


def test_progress_is_production_state_not_a_bare_job_row(con):
    budget.record(con, "anthropic", 5.0, video_id="v0")
    for vid, status in (("run1", "RUNNING"), ("fail1", "FAILED"), ("cancel1", "CANCELLED"), ("orphan1", "RUNNING")):  # rows made before any work
        con.execute("INSERT INTO jobs(video_id, stage, idempotency_key, status) VALUES(?,?,?,?)", (vid, "render", "k-" + vid, status))
    budget.record(con, "youtube", 0.0, video_id="free1")  # a free record
    budget.record(con, "anthropic", 0.0, video_id="free2")
    con.commit()
    for vid in ("run1", "fail1", "cancel1", "orphan1", "free1", "free2", "fresh"):
        with pytest.raises(budget.BudgetExceeded, match="pace"):
            budget.check(con, 0.3, vid, now=NOW)
    con.execute("INSERT INTO artifacts(video_id, stage, version, name, sha256, path) VALUES('made1','render',1,'v.mp4','x','p')")
    con.commit()
    budget.check(con, 0.3, "made1", now=NOW)  # a produced artifact today: really in progress


def test_through_run_once_and_the_real_api_adapter(con, monkeypatch):
    """Production entry: a new video's first paid call runs inside jobs.run_once (RUNNING row already written) on a day over its share."""
    from types import SimpleNamespace as NS

    from pta.adapters import claude_api
    from pta.core import jobs
    class FixedNow(datetime):  # the pace line depends on the date: on some days of the month it equals the $5 day below
        @classmethod
        def now(cls, tz=None):
            return NOW if tz is None else NOW.astimezone(tz)
    monkeypatch.setattr(budget, "datetime", FixedNow)
    monkeypatch.setattr(config, "PACE_MONTH", "2026-12")
    budget.record(con, "anthropic", 2.5, video_id="v0")
    budget.record(con, "anthropic", 2.5, video_id="v1")  # a bad day

    class Fake:
        def __init__(self): self.calls = 0; self.messages = self.beta = self
        def stream(self, **kw):
            self.calls += 1
            msg = NS(content=[NS(type="text", text="{}")], stop_reason="end_turn", usage=NS(input_tokens=1000, output_tokens=500))
            class Ctx:
                def __enter__(self): return NS(get_final_message=lambda: msg)
                def __exit__(self, *a): return False
            return Ctx()

    c = Fake()
    ask = lambda vid: claude_api.complete(con, "sys", [{"role": "user", "content": "x"}], client=c, video_id=vid)  # noqa: E731
    ran = []
    with pytest.raises(budget.BudgetExceeded, match="pace"):
        jobs.run_once(con, "new1", "script", ["h"], lambda: ran.append(ask("new1")))
    assert c.calls == 0 and not ran  # blocked before any request, although the RUNNING job row existed
    assert con.execute("SELECT status FROM jobs WHERE video_id='new1'").fetchone()["status"] == "FAILED"
    ask("v1")  # a video really in progress goes on
    assert c.calls == 1


def test_reused_old_video_id_is_not_a_bypass(con):
    budget.record(con, "anthropic", 5.0, video_id="v0")
    _old(con, "s001", 1.5)  # an old video that cost money earlier
    with pytest.raises(budget.BudgetExceeded, match="pace"):
        budget.check(con, 0.3, "s001", now=NOW)
    budget.record(con, "anthropic", 0.1, video_id="pub")
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status) VALUES('u','pub','youtube','done')")
    con.commit()
    with pytest.raises(budget.BudgetExceeded, match="pace"):
        budget.check(con, 0.3, "pub", now=NOW)  # published: finished, so not in progress


def test_pace_only_tightens_and_is_off_outside_its_month(con):
    assert budget.day_allowance(con, datetime(2026, 12, 1, tzinfo=timezone.utc)) <= config.CAP_PER_DAY
    assert budget.day_allowance(con, datetime(2026, 12, 31, tzinfo=timezone.utc)) <= config.CAP_PER_DAY
    assert budget.day_allowance(con, datetime(2027, 1, 5, tzinfo=timezone.utc)) == config.CAP_PER_DAY  # not its month: only the hard caps remain
    budget.record(con, "anthropic", 5.5, video_id="v0")
    budget.check(con, 0.3, "v1", now=datetime(2027, 1, 5, tzinfo=timezone.utc))


def test_configured_pace_month_is_january_2027(con, monkeypatch):
    """Owner 2027-01-01: the pace line is on for January 2027 only (same $6 day, $70 month, same multiplier). February is off until re-approved."""
    monkeypatch.setattr(config, "PACE_MONTH", CONFIGURED_PACE_MONTH)
    assert CONFIGURED_PACE_MONTH == "2027-01"
    assert config.CAP_PER_DAY == 6.00 and config.PACE_DAY_MULT == 2.0
    assert budget.day_allowance(con, datetime(2027, 1, 1, tzinfo=timezone.utc)) <= config.CAP_PER_DAY
    assert budget.day_allowance(con, datetime(2027, 1, 31, tzinfo=timezone.utc)) <= config.CAP_PER_DAY
    assert budget.day_allowance(con, datetime(2026, 12, 31, tzinfo=timezone.utc)) == config.CAP_PER_DAY
    assert budget.day_allowance(con, datetime(2027, 2, 1, tzinfo=timezone.utc)) == config.CAP_PER_DAY


def test_utc_day_boundary(con):
    kst_morning = datetime(2026, 12, 1, 6, tzinfo=timezone(timedelta(hours=9)))  # 2026-11-30 21:00 UTC: still November
    assert budget.day_allowance(con, kst_morning) == config.CAP_PER_DAY


def test_first_video_of_the_day_still_meets_the_hard_caps(con):
    with pytest.raises(budget.BudgetExceeded, match="per-video cap"):
        budget.check(con, config.CAP_PER_DAY + 0.01, "first", now=NOW)
    # a row that is in this UTC month but before today's Korean day (it is not "spent today", it counts for the month)
    ts = con.execute("SELECT datetime(datetime(date('now','+9 hours'),'-9 hours'),'-1 minute')").fetchone()[0]
    if ts[:7] != con.execute("SELECT strftime('%Y-%m','now')").fetchone()[0]:
        pytest.skip("no UTC-month instant lies before today's Korean day (first day of the month)")
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, ts) VALUES('anthropic','old',49.5,?)", (ts,))
    con.commit()
    budget.check(con, 0.3, "first", now=NOW)  # nothing spent today: pace is not applied, the hard caps still are
    with pytest.raises(budget.BudgetExceeded, match="monthly cap"):
        budget.check(con, 0.6, "first", now=NOW)


def test_daily_cap_counts_the_korean_day_not_the_utc_day(con):
    """12-20: spend made 09:00 KST (00:00 UTC) was counted into the 06:17 KST run of the next morning."""
    from pta.core import budget
    start = "datetime(date('now', '+9 hours'), '-9 hours')"  # 00:00 KST of the current Korean day, as a UTC timestamp
    for off, usd in (("-1 minutes", 5.0), ("+1 minutes", 1.0)):
        con.execute(f"INSERT INTO cost_ledger(ts, provider, usd) VALUES(datetime({start}, '{off}'), 'anthropic', ?)", (usd,))
    assert budget.spent(con)["day"] == 1.0  # the row from the Korean day before is not counted
