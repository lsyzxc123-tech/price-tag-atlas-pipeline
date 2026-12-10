import threading
from types import SimpleNamespace as NS

import pytest

from pta.adapters import claude_api
from pta.core import budget, db, trialcap

SYS, MSG = "s" * 300, [{"role": "user", "content": "q" * 300}]
MODEL = "claude-sonnet-5-5"


class Ctx:
    def __init__(self, msg): self.msg = msg
    def __enter__(self): return NS(get_final_message=lambda: self.msg)
    def __exit__(self, *a): return False


class Client:
    """A stand-in for the SDK's stream shape. Counts what it was asked; never touches a network."""

    def __init__(self, usage=(200, 1000),  # as much as the estimate allows for: 600 chars in, the whole 1000-token output
                  stop="end_turn", boom=None):
        self.usage, self.stop, self.boom, self.calls, self._lock = usage, stop, boom, 0, threading.Lock()
        self.messages = self.beta = self

    def stream(self, **kw):
        with self._lock:
            self.calls += 1
        if self.boom:
            raise self.boom
        msg = NS(content=[NS(type="text", text="{}")], stop_reason=self.stop, model=None,
                 usage=NS(input_tokens=self.usage[0], output_tokens=self.usage[1]))
        return Ctx(msg)


def est(max_tokens):
    return claude_api.estimate(MODEL, SYS, MSG, max_tokens)


def call(cap, con, client, max_tokens=1000):
    return trialcap.complete(cap, con, SYS, MSG, client=client, max_tokens=max_tokens, model_id=MODEL)


def test_total_never_passes_the_cap_and_stops_before_the_call(con):
    cap = trialcap.TrialCap(est(1000) * 2.5)
    c = Client()
    call(cap, con, c); call(cap, con, c)
    with pytest.raises(trialcap.TrialCapExceeded):
        call(cap, con, c)
    assert c.calls == 2 and cap.total <= cap.cap and not cap._reserved


def test_parallel_calls_cannot_pass_the_cap_together(con):
    cap = trialcap.TrialCap(est(1000) * 3.5)
    c, ok, blocked = Client(), [], []

    def run():
        try:
            call(cap, db.connect(), c); ok.append(1)  # one connection per thread, as sqlite needs
        except trialcap.TrialCapExceeded:
            blocked.append(1)

    ts = [threading.Thread(target=run) for _ in range(12)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(ok) == 3 and len(blocked) == 9 and c.calls == 3  # reserved under the lock, so exactly three fit
    assert cap.total <= cap.cap


def test_failed_call_stays_counted_as_pending_and_a_retry_reserves_again(con):
    cap = trialcap.TrialCap(est(1000) * 2.5)
    bad = Client(boom=RuntimeError("connection dropped"))
    with pytest.raises(RuntimeError):
        call(cap, con, bad)
    assert cap.pending == pytest.approx(est(1000)) and cap.committed == 0
    call(cap, con, Client())  # the retry is a second call with its own reservation
    with pytest.raises(trialcap.TrialCapExceeded):  # the dropped one still counts, so a third does not fit
        call(cap, con, Client())
    assert cap.total <= cap.cap


def test_refused_before_sending_is_released(con, monkeypatch):
    cap = trialcap.TrialCap(1.0)
    monkeypatch.setattr(budget, "check", lambda *a, **k: (_ for _ in ()).throw(budget.BudgetExceeded("day")))
    with pytest.raises(budget.BudgetExceeded):
        call(cap, con, Client())
    assert cap.total == 0 and cap.pending == 0


def test_refusal_reply_is_charged_not_released(con):
    cap = trialcap.TrialCap(1.0)
    with pytest.raises(claude_api.Refused):
        call(cap, con, Client(stop="refusal"))
    assert cap.pending > 0 and cap.committed == 0  # the cost was recorded in the ledger; the reservation stays counted


def test_real_cost_over_its_reservation_blocks_the_next_call(con):
    cap = trialcap.TrialCap(est(100) * 1.2)
    call(cap, con, Client(usage=(900_000, 500)), max_tokens=100)  # far above the estimate of a tiny call
    assert cap.overrun and cap.total > cap.cap
    with pytest.raises(trialcap.TrialCapExceeded):
        call(cap, con, Client(), max_tokens=100)


def test_monthly_cap_counts_what_the_pipeline_already_spent(con):
    cap = trialcap.TrialCap(2.5, ops_month_spent=49.99, month_cap=50.0)
    c = Client()
    with pytest.raises(trialcap.TrialCapExceeded):
        call(cap, con, c)
    assert c.calls == 0


def test_settles_to_real_cost_and_needs_its_own_client(con):
    cap = trialcap.TrialCap(2.5)
    call(cap, con, Client(usage=(1000, 500)))
    assert cap.committed == pytest.approx((1000 * 2.0 + 500 * 10.0) / 1e6) and not cap._reserved
    with pytest.raises(ValueError):
        trialcap.complete(cap, con, SYS, MSG, client=None, model_id=MODEL)
    with pytest.raises(ValueError):
        trialcap.TrialCap(0)
