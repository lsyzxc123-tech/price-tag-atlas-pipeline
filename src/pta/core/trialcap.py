"""A spending cap for one off-pipeline trial, held in front of `claude_api.complete`.

The monthly cap in `config.CAP_LLM_MONTH` is read from the ledger after the fact, so a burst of parallel calls can pass it
together. A trial gets its own hard cap with reservations, as the headquarters budget rules ask:

    RESERVED   the call's worst-case estimate, taken before anything is sent (under a lock)
    COMMITTED  the real cost from the reply's usage
    PENDING    a call that failed after it may have been sent: its whole reservation stays counted (uncertain charge,
               never released by this code)
    RELEASED   a call that was refused before it left (no key, a cap, a price missing): its reservation goes back

The trial also counts the spend the real pipeline already made this month, so the trial plus the month so far can never pass the
monthly cap. The caller passes the client and builds it with `max_retries=0`: a retry hidden in the SDK would be a charge nobody
reserved; a retry the trial wants is a new call here and reserves again.
"""
from __future__ import annotations

import sqlite3
import threading

from ..adapters import claude_api
from . import budget, config

DEFAULT_CAP = 2.5


class TrialCapExceeded(budget.BudgetExceeded):
    pass


class TrialCap:
    def __init__(self, cap_usd: float = DEFAULT_CAP, *, ops_month_spent: float = 0.0, month_cap: float | None = None):
        if cap_usd <= 0:
            raise ValueError("cap_usd must be > 0")
        self.cap, self.ops, self.month_cap = cap_usd, ops_month_spent, month_cap if month_cap is not None else config.CAP_LLM_MONTH
        self.committed = self.pending = 0.0
        self._reserved: dict[int, float] = {}
        self._next = 0
        self._lock = threading.Lock()
        self.overrun = False  # a real cost came in above its reservation

    @property
    def total(self) -> float:
        return self.committed + self.pending + sum(self._reserved.values())

    def reserve(self, est: float) -> int:
        with self._lock:
            t = self.total
            if t + est > self.cap:
                raise TrialCapExceeded(f"trial cap: {t:.4f}+{est:.4f} > {self.cap}")
            if self.ops + t + est > self.month_cap:
                raise TrialCapExceeded(f"monthly cap with the trial: {self.ops:.2f}+{t:.4f}+{est:.4f} > {self.month_cap}")
            self._next += 1
            self._reserved[self._next] = est
            return self._next

    def commit(self, token: int, actual: float) -> None:
        with self._lock:
            held = self._reserved.pop(token)
            self.committed += actual
            if actual > held:
                self.overrun = True

    def hold(self, token: int) -> None:
        """Uncertain charge: the whole reservation turns into PENDING and stays counted."""
        with self._lock:
            self.pending += self._reserved.pop(token)

    def release(self, token: int) -> None:
        with self._lock:
            self._reserved.pop(token)


def complete(cap: TrialCap, con: sqlite3.Connection, system: str, messages: list[dict], *, client, max_tokens: int = 16000,
             **kw):
    """`claude_api.complete` behind the trial cap. `con` is the trial's own ledger, never the pipeline's."""
    if client is None:
        raise ValueError("a trial passes its own client (built with max_retries=0)")
    model_id = kw.get("model_id") or claude_api.model(kw.get("stage", "script"))
    if model_id not in claude_api.PRICES:
        raise claude_api.Disabled(f"no price on file for model {model_id}")
    token = cap.reserve(claude_api.estimate(model_id, system, messages, max_tokens))
    try:
        msg = claude_api.complete(con, system, messages, max_tokens=max_tokens, client=client, **kw)
    except (claude_api.Disabled, budget.BudgetExceeded):  # raised before anything was sent
        cap.release(token)
        raise
    except BaseException:  # sent or maybe sent: the charge is unknown
        cap.hold(token)
        raise
    served = getattr(msg, "model", None)
    cap.commit(token, claude_api.cost(served if served in claude_api.PRICES else model_id, msg.usage))
    return msg
