"""Write-ahead cost reservation in claude_api.complete: a failed or interrupted call is never counted as $0.

Stand-in clients only; nothing touches a network.
"""
import sqlite3
from types import SimpleNamespace as NS

import pytest

from pta.adapters import claude_api
from pta.core import budget, db

SYS, MSG = "s" * 300, [{"role": "user", "content": "q" * 300}]
MODEL = "claude-sonnet-5-5"


class Ctx:
    def __init__(self, msg, drop=None):
        self.msg, self.drop = msg, drop

    def __enter__(self):
        def final():
            if self.drop:  # the reply was generated (and billed), then the stream broke
                raise self.drop
            return self.msg
        return NS(get_final_message=final)

    def __exit__(self, *a):
        return False


class Client:
    def __init__(self, usage=(200, 1000), stop="end_turn", drop=None):
        self.usage, self.stop, self.drop, self.calls = usage, stop, drop, 0
        self.messages = self.beta = self

    def stream(self, **kw):
        self.calls += 1
        msg = NS(content=[NS(type="text", text="{}")], stop_reason=self.stop, model=None,
                 usage=NS(input_tokens=self.usage[0], output_tokens=self.usage[1]))
        return Ctx(msg, self.drop)


def rows(con):
    return [dict(r) for r in con.execute("SELECT usd, reserved, note FROM cost_ledger ORDER BY id")]


def call(con, client, max_tokens=1000):
    return claude_api.complete(con, SYS, MSG, client=client, max_tokens=max_tokens, model_id=MODEL)


def test_reply_settles_the_reservation_to_its_real_cost(con):
    call(con, Client())
    (r,) = rows(con)
    assert r["reserved"] == 0
    assert r["usd"] == pytest.approx((200 * 2.0 + 1000 * 10.0) / 1e6)
    assert r["note"].endswith(" script")  # stage stays last for the LIKE '% <stage>' readers


def test_dropped_stream_keeps_the_estimate_counted(con):
    with pytest.raises(ConnectionResetError):
        call(con, Client(drop=ConnectionResetError("dropped after output")))
    (r,) = rows(con)
    est = claude_api.estimate(MODEL, SYS, MSG, 1000)
    assert r["reserved"] == 1 and r["usd"] == pytest.approx(est) and r["note"].endswith(" script")
    assert claude_api.month_spent(con) == pytest.approx(est)  # the monthly cap sees it
    assert budget.spent(con)["day"] == pytest.approx(est)     # and so does the daily cap


def test_repeated_drops_reach_the_cap_instead_of_staying_at_zero(con, monkeypatch):
    est = claude_api.estimate(MODEL, SYS, MSG, 1000)
    monkeypatch.setattr(claude_api.config, "CAP_LLM_MONTH", est * 3.5)
    c = Client(drop=ConnectionResetError("dropped"))
    for _ in range(3):
        with pytest.raises(ConnectionResetError):
            call(con, c)
    with pytest.raises(budget.BudgetExceeded):
        call(con, c)
    assert c.calls == 3  # the fourth was stopped before it was sent


def test_a_ledger_that_cannot_be_written_stops_the_call_before_it_is_sent(env):
    path = env / "data" / "app.sqlite"
    con = db.connect(path)
    con.execute("PRAGMA busy_timeout=50")
    holder = sqlite3.connect(str(path), timeout=0)
    holder.execute("BEGIN IMMEDIATE")
    c = Client()
    try:
        with pytest.raises(sqlite3.OperationalError):
            call(con, c)
    finally:
        holder.rollback()
        holder.close()
    assert c.calls == 0 and rows(con) == []


def test_refusal_is_settled_then_raised(con):
    with pytest.raises(claude_api.Refused):
        call(con, Client(stop="refusal"))
    (r,) = rows(con)
    assert r["reserved"] == 0 and r["usd"] > 0


def test_settle_only_touches_an_open_reservation(con):
    call(con, Client())
    before = rows(con)
    claude_api.settle(con, 1, 99.0, units=0, note="late write")
    assert rows(con) == before


class Status(Exception):
    def __init__(self, code):
        super().__init__(f"http {code}")
        self.status_code = code


class RejectingClient(Client):
    """The request was answered with an error status (429, 5xx) before any content."""

    def __init__(self, code):
        super().__init__()
        self.code = code

    def stream(self, **kw):
        self.calls += 1
        raise Status(self.code)


def test_error_status_keeps_the_reservation_and_names_the_status(con):
    for code in (429, 529):
        with pytest.raises(Status):
            call(con, RejectingClient(code))
    got = rows(con)
    assert [r["reserved"] for r in got] == [1, 1]
    assert "http=429" in got[0]["note"] and "http=529" in got[1]["note"]
    assert all(r["note"].endswith(" script") for r in got)
