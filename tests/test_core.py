import logging

import pytest

from pta import calc
from pta.core import budget, config, jobs
from pta.core.hashing import idempotency_key
from pta.core.log import mask


def test_cost_ledger_records_and_caps(con):
    assert budget.spent(con)["month"] == config.RESERVED_MONTHLY  # subscription is reserved up front
    budget.record(con, "tts:kokoro", 0.0, units=40, video_id="v1")
    budget.record(con, "llm", 0.40, video_id="v1")
    assert budget.spent(con, "v1")["video"] == pytest.approx(0.40)
    budget.check(con, 0.50, "v1")
    with pytest.raises(budget.BudgetExceeded, match="per-video"):
        budget.check(con, config.CAP_PER_VIDEO - 0.40 + 0.01, "v1")
    with pytest.raises(budget.BudgetExceeded, match="daily"):
        budget.check(con, config.CAP_PER_DAY - 0.40 + 0.01)
    budget.record(con, "llm", 2.0)
    with pytest.raises(ValueError):
        budget.record(con, "refund", -1)


def test_monthly_cap_includes_reserved(con, monkeypatch):
    monkeypatch.setattr(config, "CAP_PER_DAY", 1000)
    room = config.CAP_PER_MONTH - config.RESERVED_MONTHLY
    budget.check(con, room - 0.01)
    with pytest.raises(budget.BudgetExceeded, match="monthly"):
        budget.check(con, room + 0.01)


def test_run_once_is_idempotent_and_retries_failures(con):
    calls = []
    assert jobs.run_once(con, "v1", "produce", ["a"], lambda: calls.append(1) or "x") == (True, "x")
    assert jobs.run_once(con, "v1", "produce", ["a"], lambda: calls.append(1)) == (False, None)
    assert jobs.run_once(con, "v1", "produce", ["b"], lambda: "y") == (True, "y")
    assert len(calls) == 1

    def boom():
        raise RuntimeError("nope")
    with pytest.raises(RuntimeError):
        jobs.run_once(con, "v1", "review", ["a"], boom)
    assert jobs.run_once(con, "v1", "review", ["a"], lambda: 1) == (True, 1)
    assert con.execute("SELECT attempts FROM jobs WHERE stage='review'").fetchone()[0] == 2
    assert idempotency_key("s", "a", "b") != idempotency_key("s", "ab")


def test_log_masks_secrets(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456789:AAExampleExampleExampleExampleExample")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "s3cr3t-value")
    out = mask("token 123456789:AAExampleExampleExampleExampleExample secret s3cr3t-value key sk-ant-abcdefghijklmnopqrstu "
               "Authorization: Bearer abcdefghijklmnop.qrstuv refresh 1//0abcdefghijklmnopqrstuvwx")
    for leaked in ("AAExample", "s3cr3t", "abcdefghijklmnop"):
        assert leaked not in out
    assert logging.getLogger("pta") is not None


def test_expressions(cpi):
    load = {"cpi_u": cpi}.__getitem__
    assert calc.evaluate("s('cpi_u','2026-09') / s('cpi_u','2020-01') * 100", load) == pytest.approx(130.6116, abs=1e-3)
    assert calc.evaluate("yoy('cpi_u','2022-06')", load) == pytest.approx(9.06, abs=0.01)
    for bad in ("__import__('os').system('true')", "s.__class__", "open('x')", "[1,2]", "s('cpi_u','1800-01')", "1/0", "'a'"):
        with pytest.raises(calc.ExprError):
            calc.evaluate(bad, load)


def test_year_over_year_matches_by_date_not_row(cpi):
    assert "2025-10" not in cpi  # shutdown gap
    with pytest.raises(KeyError):
        calc.pct_change(cpi, "2026-10")
    with pytest.raises(KeyError):
        calc.pct_change(cpi, "2025-10")
    assert calc.shift_month("2026-01", -1) == "2025-12" and calc.shift_month("2025-12", 13) == "2027-01"


def test_paycheck_vs_rent():
    r = calc.paycheck_vs_rent(78000, 2600, tax_rate=0.22)
    assert r["monthly_gross"] == 6500 and r["rent_share_gross_pct"] == pytest.approx(40.0)
    assert r["left_after_rent_gross"] == 3900 and r["rent_burdened"] is True
    assert r["work_hours_for_rent"] == pytest.approx(2600 / 37.5)
    assert r["left_after_rent_net_est"] == pytest.approx(6500 * 0.78 - 2600)
    assert "monthly_net_est" not in calc.paycheck_vs_rent(78000, 1500)
    with pytest.raises(ValueError):
        calc.paycheck_vs_rent(0, 1000)


def test_budget_warning_line(con):
    assert budget.warning(con) is None
    budget.record(con, "llm", config.WARN_PER_MONTH - config.RESERVED_MONTHLY - 0.01)
    assert budget.warning(con) is None
    budget.record(con, "llm", 0.02)
    w = budget.warning(con)
    assert w and f"${config.WARN_PER_MONTH:.0f}" in w and f"${config.CAP_PER_MONTH:.0f}" in w
