"""Daily pace line: a bad day cannot eat the month; a started video is never stopped half way."""
from datetime import datetime, timezone

import pytest

from pta.core import budget, config

NOW = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)  # 21 days left including today


def test_pace_stops_a_new_video_not_one_in_progress(con):
    budget.record(con, "anthropic", 2.5, video_id="v0")
    budget.record(con, "anthropic", 2.5, video_id="v1")  # a bad day
    share = config.PACE_DAY_MULT * config.CAP_LLM_MONTH / 21  # based on the budget at the start of today, not what is left now
    assert budget.day_allowance(con, NOW) == pytest.approx(share)
    budget.check(con, 0.3, "v1", now=NOW)  # the same video goes on (review, rewrite)
    with pytest.raises(budget.BudgetExceeded, match="pace"):
        budget.check(con, 0.3, "v2", now=NOW)  # another video on a day already over its share


def test_pace_only_tightens(con):
    assert budget.day_allowance(con, datetime(2026, 12, 1, tzinfo=timezone.utc)) <= config.CAP_PER_DAY
    assert budget.day_allowance(con, datetime(2026, 12, 31, tzinfo=timezone.utc)) <= config.CAP_PER_DAY


def test_first_call_of_the_day_is_never_paced(con):
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, ts) VALUES('anthropic','old',49.5,datetime('now','-1 day'))")
    con.commit()
    budget.check(con, 0.3, "v1", now=datetime(2026, 12, 31, tzinfo=timezone.utc))  # nothing spent today: the month cap decides, not pace
