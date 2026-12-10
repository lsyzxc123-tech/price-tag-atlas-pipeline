"""Claude API adapter (official `anthropic` SDK). Disabled when ANTHROPIC_API_KEY is absent.

Every call is checked against the budget caps before it is sent. Its worst-case estimate is written to the cost ledger
as a reservation before the request leaves, and settled to the real cost from the response usage afterwards; a call
that fails after it may have been sent keeps its reservation counted (uncertain charge, never released by this code).
"""
from __future__ import annotations

import os
import sqlite3

from ..core import budget, config, secrets
from ..core.log import get_logger

log = get_logger("claude_api")
PROVIDER = "anthropic"
# USD per million tokens (input, output). Source: SYSTEM_SPEC 9.1, checked 2026-11.
PRICES = {"claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.00, 20.00)}
# One model per kind of work (owner decision 2026-12-01, API cap raised to $50/month):
# the title decision and the script get the strongest Opus, plain summarising gets Haiku.
STAGE_MODELS = {"packaging": "claude-opus-5-5", "script": "claude-opus-5-5", "summary": "claude-haiku-5-5",
                "review": "claude-opus-5-5"}  # review: the editor pass that gates every upload
# Cache price multipliers on the input price: a 5-minute write costs 1.25x; a read costs 0.05x on Opus 5.5 / Sonnet 5.5, 0.1x otherwise.
CACHE_WRITE_X = 1.25
CACHE_READ_X = {"claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05}
CACHE_READ_X_DEFAULT = 0.1
IMAGE_TOKENS = 1600  # upper bound for one frame at the sizes the editor pass sends
FALLBACK_BETA = "server-side-fallback-2026-07-01"
NO_SERVER_FALLBACK = ("claude-haiku-5-5",)  # Haiku 5.5 refusals have no server-side fallback


class Disabled(RuntimeError):
    pass


class Refused(RuntimeError):
    pass


def model(stage: str = "script") -> str:
    """Model for a stage. Override per stage with PTA_MODEL_PACKAGING / PTA_MODEL_SCRIPT / PTA_MODEL_SUMMARY / PTA_MODEL_REVIEW."""
    if stage not in STAGE_MODELS:
        raise ValueError(f"unknown stage {stage!r}")
    return os.environ.get(f"PTA_MODEL_{stage.upper()}") or STAGE_MODELS[stage]


def available() -> bool:
    if not secrets.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def month_spent(con: sqlite3.Connection) -> float:
    return float(con.execute("SELECT COALESCE(SUM(usd),0) FROM cost_ledger WHERE provider=? AND "
                             "strftime('%Y-%m',ts)=strftime('%Y-%m','now')", (PROVIDER,)).fetchone()[0])


def cost(model_id: str, usage) -> float:
    pin, pout = PRICES[model_id]
    g = lambda k: float(getattr(usage, k, 0) or 0)  # noqa: E731
    read_x = CACHE_READ_X.get(model_id, CACHE_READ_X_DEFAULT)
    tokens_in = g("input_tokens") + CACHE_WRITE_X * g("cache_creation_input_tokens") + read_x * g("cache_read_input_tokens")
    return (tokens_in * pin + g("output_tokens") * pout) / 1e6


def estimate(model_id: str, system: str, messages: list[dict], max_tokens: int) -> float:
    """Upper bound: about 3 characters per token for the input, and the whole output allowance."""
    pin, pout = PRICES[model_id]
    chars, images = len(system), 0
    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": str(m["content"])}]
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "image":
                images += 1
            else:  # text blocks, and SDK blocks of an earlier assistant turn sent back as they came
                chars += len(str(b.get("text", b) if isinstance(b, dict) else b))
    return ((chars / 3 + images * IMAGE_TOKENS) * pin + max_tokens * pout) / 1e6


def with_cache(system: str, messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Prompt caching: mark the system prompt and, in a revision loop (2+ messages), the last plain-dict content block of the last message as cache breakpoints
    (2 of the 4 allowed). The caller's messages are not changed. A prefix under the model's minimum is simply not cached."""
    sys_blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    if len(messages) < 2 or not isinstance(messages[-1], dict):  # a lone first message is not re-sent, so only the system prompt is marked
        return sys_blocks, messages
    last = messages[-1]
    content = last["content"]
    if isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    else:
        blocks = list(content)
    if not blocks or not isinstance(blocks[-1], dict) or blocks[-1].get("type") not in ("text", "image", "tool_result"):
        return sys_blocks, messages
    blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
    return sys_blocks, messages[:-1] + [{**last, "content": blocks}]


def reserve(con: sqlite3.Connection, est: float, *, video_id: str | None, model_id: str, stage: str) -> int:
    """One ledger row holding the call's worst-case estimate (reserved=1), written before the request leaves."""
    cur = con.execute("INSERT INTO cost_ledger(provider, video_id, units, usd, reserved, note) VALUES(?,?,?,?,1,?)",
                      (PROVIDER, video_id, 0.0, est, f"{model_id} PENDING est {stage}"))
    con.commit()
    return int(cur.lastrowid)


def settle(con: sqlite3.Connection, row: int, usd: float, *, units: float, note: str) -> None:
    """The reply came back: the reserved row becomes the real cost (reserved=0)."""
    if usd < 0:
        raise ValueError("usd must be >= 0")
    con.execute("UPDATE cost_ledger SET usd=?, units=?, reserved=0, note=? WHERE id=? AND reserved=1", (usd, units, note, row))
    con.commit()


def mark_pending(con: sqlite3.Connection, row: int, err: BaseException, *, model_id: str, stage: str) -> None:
    """The call failed after its reservation: keep the amount, record the error kind (and HTTP status when there is one).
    An error reply may still follow an earlier attempt the SDK retried, so nothing is released here."""
    status = getattr(err, "status_code", None)
    why = type(err).__name__ + (f" http={status}" if isinstance(status, int) else "")
    try:
        con.execute("UPDATE cost_ledger SET note=? WHERE id=? AND reserved=1", (f"{model_id} PENDING {why} {stage}", row))
        con.commit()
    except sqlite3.Error:
        pass  # the reservation row is already there; a failed note must not hide the original error


def complete(con: sqlite3.Connection, system: str, messages: list[dict], *, max_tokens: int = 16000,
             effort: str = "medium", video_id: str | None = None, client=None, model_id: str | None = None,
             stage: str = "script", schema: dict | None = None):
    """Send one request and return the final Message. Raises Disabled, BudgetExceeded or Refused.
    `schema`: a JSON schema the reply must follow (structured outputs); the text block is then valid JSON."""
    if reason := config.prod_blocked_reason():
        raise Disabled(reason)  # before anything is estimated or paid
    model_id = model_id or model(stage)
    if model_id not in PRICES:
        raise Disabled(f"no price on file for model {model_id}; add it to PRICES before use")
    if client is None:
        if not available():
            raise Disabled("ANTHROPIC_API_KEY is not set (or the `anthropic` package is missing); Planner calls are off")
        import anthropic
        client = anthropic.Anthropic(max_retries=2)  # 3 attempts in total, SDK backoff; key read from the environment
    est = estimate(model_id, system, messages, max_tokens)
    budget.check(con, est, video_id)
    if month_spent(con) + est > config.CAP_LLM_MONTH:
        raise budget.BudgetExceeded(f"Claude API monthly cap: {month_spent(con):.2f}+{est:.2f} > {config.CAP_LLM_MONTH}")
    sys_blocks, msgs = with_cache(system, messages)
    kw = dict(model=model_id, max_tokens=max_tokens, system=sys_blocks, messages=msgs,
              thinking={"type": "adaptive"}, output_config={"effort": effort})
    if schema:
        kw["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    # Write-ahead: the worst-case estimate goes into the ledger (reserved=1) before anything is sent. A reply settles that
    # row to its real cost; a call that fails after it may have been sent (dropped stream, timeout, killed process) leaves
    # the reservation counted as an uncertain charge, so the caps never see it as $0. If this write fails, nothing is sent.
    row = reserve(con, est, video_id=video_id, model_id=model_id, stage=stage)
    try:
        if model_id in NO_SERVER_FALLBACK:
            ctx = client.messages.stream(**kw)
        else:  # a policy decline is re-run once by the API on its default fallback model instead of stopping the day
            ctx = client.beta.messages.stream(**kw, betas=[FALLBACK_BETA], fallbacks="default")
        with ctx as stream:
            msg = stream.get_final_message()
    except BaseException as e:  # the reservation stays counted; the note says why, for reconciling against the bill
        mark_pending(con, row, e, model_id=model_id, stage=stage)
        raise
    served = getattr(msg, "model", None)
    usd = cost(served if served in PRICES else model_id, msg.usage)  # a fallback model bills at its own rate
    settle(con, row, usd, units=float(getattr(msg.usage, "output_tokens", 0) or 0),
           note=f"{served or model_id} in={int(getattr(msg.usage, 'input_tokens', 0) or 0)} "
                f"out={int(getattr(msg.usage, 'output_tokens', 0) or 0)} {stage}")  # stage last: notes are matched with LIKE '% <stage>'
    if msg.stop_reason == "refusal":
        raise Refused("the model declined this request")
    return msg


def text_of(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text")
