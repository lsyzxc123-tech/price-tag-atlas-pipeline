"""Paths and environment. Secrets are read only by the adapters that use them (core/secrets.py loads .env)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Operating data lives outside the engine: prompts, publishing policy, targets, experiments and plans. Production
# points PTA_OPS_DIR at a private checkout; without it the small sample in ops.sample/ is used (tests, first run).
OPS = Path(os.environ.get("PTA_OPS_DIR") or ROOT / "ops.sample")
if not OPS.is_absolute():
    OPS = ROOT / OPS


def sample_config(name: str) -> dict:
    """Fallback settings from ops.sample/config/<name>.json (no `_comment`). Real values live in the ops checkout."""
    import json
    d = json.loads((ROOT / "ops.sample" / "config" / f"{name}.json").read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def prompt(name: str, **values: str) -> str:
    """Text of OPS/prompts/<name>.md with {{key}} placeholders filled in."""
    text = (OPS / "prompts" / f"{name}.md").read_text().rstrip("\n")
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def _dir(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else ROOT / p


APP_ENV = os.environ.get("APP_ENV", "dev")


def destructive_blocked_reason(environ=None) -> str | None:
    """Why deleting an upload may not happen now, or None. In the daily workflow (PTA_REQUIRE_AUTORUN=true) a deletion needs the
    owner switch PTA_AUTORUN=true in every environment, whatever input led to it (retire, release, or redo's replace-then-delete).
    Checked at the deletion itself, where the side effect is, not only at the input names."""
    environ = os.environ if environ is None else environ
    if environ.get("PTA_REQUIRE_AUTORUN") != "true":
        return None
    return None if environ.get("AUTORUN") == "true" else "deleting an upload needs the owner switch PTA_AUTORUN=true"


def prod_blocked_reason(env: str | None = None, environ=None) -> str | None:
    """Why prod may not run now, or None. In the daily workflow (PTA_REQUIRE_AUTORUN=true) prod needs the owner switch
    PTA_AUTORUN=true, whatever put the run into prod (a PTA_ENV value, a schedule, a manual input). Checked again at the paid
    call and at the upload, so one wrong variable cannot spend or publish. Outside the workflow nothing changes.
    AUTORUN is the value the job started with; it is not a live kill switch (that is the database switch, publisher.pause)."""
    environ = os.environ if environ is None else environ
    if (env or APP_ENV) != "prod" or environ.get("PTA_REQUIRE_AUTORUN") != "true":
        return None
    return None if environ.get("AUTORUN") == "true" else "prod needs the owner switch PTA_AUTORUN=true"
DATA_DIR = _dir("PTA_DATA_DIR", "data")
ARTIFACT_DIR = _dir("PTA_ARTIFACT_DIR", "artifacts")
MODEL_DIR = _dir("PTA_MODEL_DIR", "models")
FONT_DIR = ROOT / "assets" / "fonts"
DB_PATH = DATA_DIR / "app.sqlite"

# Budget caps in USD (SYSTEM_SPEC 9.2). Changing these needs owner approval.
# Owner decision 2026-12-01: Claude API may use up to $50 a month; raised to $70 a month and $5 a video by the owner on 2026-12-15. The per-video and per-day caps were sized
# for the worst case of an Opus long-form plan with two revisions (about $0.9 per call before the call is made).
CAP_PER_VIDEO = 5.00
CAP_PER_DAY = 6.00
# Least a number must still have under CAP_PER_VIDEO to start another attempt (packaging call + plan call, with margin).
# Under it the attempt could only pay for the packaging call and then be stopped by the cap. Owner approval to change.
MIN_ATTEMPT_USD = {"short": 0.50, "long": 1.00}
CAP_PER_MONTH = 70.00  # the whole budget is the Claude API; the Claude subscription is not counted (owner, 2026-12-01)
RESERVED_MONTHLY = 0.00  # nothing is reserved up front
CAP_LLM_MONTH = 70.00  # Claude API share of the monthly cap
PACE_MONTH = "2027-01"  # the pace line is a one-month measure: December was approved 2026-12-11, January by the owner 2027-01-01 (switched on after the 01-07 verdict). From the first day of the next month it is off until re-approved
PACE_MARGIN = 1.00  # kept out of the pace budget: the Console bill ran about this much above the ledger and the cause is unknown
PACE_DAY_MULT = 2.0  # a day may spend up to this many times its even share of what is left of the month (tightens CAP_PER_DAY, never loosens it)
WARN_PER_MONTH = 40.00  # from here every run reports a warning; nothing stops until the cap
POLICY_PATH = OPS / "config" / "autopublish.json"
