"""Claude API adapter (official `anthropic` SDK). Disabled when ANTHROPIC_API_KEY is absent.

Every call is checked against the budget caps before it is sent and its real cost,
taken from the response usage, is written to the cost ledger afterwards.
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
    tokens_in = g("input_tokens") + 1.25 * g("cache_creation_input_tokens") + 0.1 * g("cache_read_input_tokens")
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


def complete(con: sqlite3.Connection, system: str, messages: list[dict], *, max_tokens: int = 16000,
             effort: str = "medium", video_id: str | None = None, client=None, model_id: str | None = None,
             stage: str = "script", schema: dict | None = None):
    """Send one request and return the final Message. Raises Disabled, BudgetExceeded or Refused.
    `schema`: a JSON schema the reply must follow (structured outputs); the text block is then valid JSON."""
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
    kw = dict(model=model_id, max_tokens=max_tokens, system=system, messages=messages,
              thinking={"type": "adaptive"}, output_config={"effort": effort})
    if schema:
        kw["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    if model_id in NO_SERVER_FALLBACK:
        ctx = client.messages.stream(**kw)
    else:  # a policy decline is re-run once by the API on its default fallback model instead of stopping the day
        ctx = client.beta.messages.stream(**kw, betas=[FALLBACK_BETA], fallbacks="default")
    with ctx as stream:
        msg = stream.get_final_message()
    served = getattr(msg, "model", None)
    usd = cost(served if served in PRICES else model_id, msg.usage)  # a fallback model bills at its own rate
    budget.record(con, PROVIDER, usd, units=float(getattr(msg.usage, "output_tokens", 0) or 0), video_id=video_id,
                  note=f"{served or model_id} {stage}")
    if msg.stop_reason == "refusal":
        raise Refused("the model declined this request")
    return msg


def text_of(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text")
