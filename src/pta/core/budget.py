"""Cost ledger and budget caps (SYSTEM_SPEC 9.2).

Every adapter records its cost here, including free calls (usd=0), so the
ledger doubles as a usage log. Paid calls must call `check` first.
"""
from __future__ import annotations

import calendar
import sqlite3
from datetime import datetime, timezone

from . import config


class BudgetExceeded(RuntimeError):
    pass


def record(con: sqlite3.Connection, provider: str, usd: float = 0.0, *, units: float = 0.0,
           job_id: str | None = None, video_id: str | None = None, reserved: bool = False,
           note: str | None = None) -> None:
    if usd < 0:
        raise ValueError("usd must be >= 0")
    con.execute(
        "INSERT INTO cost_ledger(provider, job_id, video_id, units, usd, reserved, note) VALUES(?,?,?,?,?,?,?)",
        (provider, job_id, video_id, units, usd, int(reserved), note))
    con.commit()


def _sum(con: sqlite3.Connection, where: str, args: tuple = ()) -> float:
    return float(con.execute(f"SELECT COALESCE(SUM(usd),0) FROM cost_ledger WHERE {where}", args).fetchone()[0])


def spent(con: sqlite3.Connection, video_id: str | None = None) -> dict:
    out = {
        "day": _sum(con, "date(ts)=date('now')"),
        "month": _sum(con, "strftime('%Y-%m',ts)=strftime('%Y-%m','now')") + config.RESERVED_MONTHLY,
    }
    if video_id:
        out["video"] = _sum(con, "video_id=?", (video_id,))
    return out


def remaining(con: sqlite3.Connection) -> dict:
    s = spent(con)
    return {"day": config.CAP_PER_DAY - s["day"], "month": config.CAP_PER_MONTH - s["month"]}


def day_allowance(con: sqlite3.Connection, now: datetime | None = None) -> float:
    """Pace line for today: PACE_DAY_MULT times the even share of the month's remaining budget over the days left
    (UTC, today included). A few bad days cannot eat the month; it only ever tightens CAP_PER_DAY."""
    now = now or datetime.now(timezone.utc)
    days_left = calendar.monthrange(now.year, now.month)[1] - now.day + 1
    left = max(config.CAP_LLM_MONTH - spent(con)["month"] + _sum(con, "date(ts)=date('now')"), 0.0)  # budget at the start of today
    return min(config.CAP_PER_DAY, config.PACE_DAY_MULT * left / days_left)


def check(con: sqlite3.Connection, estimate_usd: float, video_id: str | None = None, now: datetime | None = None) -> None:
    """Raise BudgetExceeded if estimate would cross any cap. No paid fallback is ever automatic."""
    s = spent(con, video_id)
    if video_id and s["video"] + estimate_usd > config.CAP_PER_VIDEO:
        raise BudgetExceeded(f"per-video cap: {s['video']:.2f}+{estimate_usd:.2f} > {config.CAP_PER_VIDEO}")
    if s["day"] + estimate_usd > config.CAP_PER_DAY:
        raise BudgetExceeded(f"daily cap: {s['day']:.2f}+{estimate_usd:.2f} > {config.CAP_PER_DAY}")
    if video_id and s["video"] == 0 and s["day"] > 0:  # only the start of another video today: never stops one half way, the day's first always goes ahead
        pace = day_allowance(con, now)
        if s["day"] + estimate_usd > pace:
            raise BudgetExceeded(f"daily pace: {s['day']:.2f}+{estimate_usd:.2f} > {pace:.2f}")
    if s["month"] + estimate_usd > config.CAP_PER_MONTH:
        raise BudgetExceeded(f"monthly cap: {s['month']:.2f}+{estimate_usd:.2f} > {config.CAP_PER_MONTH}")


def warning(con: sqlite3.Connection) -> str | None:
    """A line for the run report once this month's spend reaches the warning line. It never stops anything."""
    m = spent(con)["month"]
    if m < config.WARN_PER_MONTH:
        return None
    return (f"이번 달 비용 ${m:.2f}: 경고선 ${config.WARN_PER_MONTH:.0f}를 넘었다. "
            f"상한 ${config.CAP_PER_MONTH:.0f}까지 ${max(config.CAP_PER_MONTH - m, 0):.2f} 남았고, 닿으면 제작이 멈춘다.")
