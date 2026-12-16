"""A cap on how many paid Claude calls one video may make in each stage, held in front of `claude_api.complete`.

The money caps (per video, per day, per month) stop spending only when a sum is reached. They do not see a stage that is
called again and again on the same video: the plan written, turned back, written again, the review run again after each
rewrite, the title step asked again when the same number comes back the next day. This module counts those calls.

    count     ledger rows of this provider whose video is the video and whose note ends with the stage name. The ledger
              is the count, so the cap holds across runs and days with no new table, and a call whose cost is still a
              reservation (written before the request leaves) counts as a call.
    check     before a call is sent: if the stage has already made its allowed number of calls on this video, the call is
              refused with StageCapReached (a BudgetExceeded, so every caller that stops on a budget stop stops here too)
              and the video is HELD.
    HELD      the number is closed in the stalled-number record with a "stage cap" reason, so it is never drawn again
              and its spend and record stay. Every later paid call for that video is refused. The run that hit the cap
              stops with the reason in its report; nothing is skipped silently.

Settings come from OPS/config/stage_caps.json (operating repository); the engine ships only a sample with mode "off".
    mode   "off"     nothing is counted or refused (default; also when the file is missing or unreadable)
           "shadow"  counted and logged as "would hold", never refused, nothing written
           "enforce" refused and held as above
    caps   {stage: allowed calls per video}. A stage that is not listed has no cap. A video_id of None has no cap.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import budget, config
from .log import get_logger

log = get_logger("stagecap")
PATH = config.OPS / "config" / "stage_caps.json"
MODES = ("off", "shadow", "enforce")
REASON_PREFIX = "stage cap"


class StageCapReached(budget.BudgetExceeded):
    pass


def settings(path: Path | None = None) -> dict:
    """{"mode": ..., "caps": {stage: int}}. Missing or broken settings mean off: the cap can only ever be switched on on purpose."""
    try:
        raw = json.loads((path or PATH).read_text())
    except (OSError, ValueError):
        return {"mode": "off", "caps": {}}
    mode = raw.get("mode") if raw.get("mode") in MODES else "off"
    caps = {}
    for stage, n in (raw.get("caps") or {}).items():
        if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
            caps[str(stage)] = n
        else:
            log.warning(f"stage cap for {stage!r} ignored: needs a whole number of calls, 1 or more")
    return {"mode": mode, "caps": caps}


def count(con: sqlite3.Connection, video_id: str, stage: str, provider: str = "anthropic") -> int:
    """Calls this stage has made on this video, read from the ledger (settled rows and reservations alike)."""
    return int(con.execute("SELECT COUNT(*) FROM cost_ledger WHERE provider=? AND video_id=? AND note LIKE ?",
                           (provider, video_id, f"% {stage}")).fetchone()[0])


def held_reason(con: sqlite3.Connection, video_id: str) -> str | None:
    """Why this video is held by a stage cap, or None."""
    from ..agents import stalled  # the stalled-number record is where closed numbers live; imported here to keep core light
    st = stalled.load(con).get(video_id)
    if st and st.closed and str(st.reason).startswith(REASON_PREFIX):
        return st.reason
    return None


def hold(con: sqlite3.Connection, video_id: str, reason: str) -> None:
    """Close the number with the stage-cap reason. A number already closed (for any reason) keeps its first reason."""
    from ..agents import stalled
    states = stalled.load(con)
    st = states.setdefault(video_id, stalled.VideoState())
    if st.closed:
        return
    st.questions += [q for q in stalled.known_questions(con, video_id) if q not in st.questions]
    st.closed, st.reason = True, reason
    stalled.save(con, states)


def check(con: sqlite3.Connection, video_id: str | None, stage: str, *, provider: str = "anthropic",
          cfg: dict | None = None) -> None:
    """Raise StageCapReached if this call would be one more than the stage allows on this video. Sends nothing, costs nothing."""
    cfg = cfg if cfg is not None else settings()
    if cfg["mode"] == "off" or not video_id:
        return
    if cfg["mode"] == "enforce" and (why := held_reason(con, video_id)):
        raise StageCapReached(f"{REASON_PREFIX}: {video_id} is held ({why})")
    cap = cfg["caps"].get(stage)
    if cap is None:
        return
    n = count(con, video_id, stage, provider)
    if n < cap:
        return
    reason = f"{REASON_PREFIX}: {stage} has made {n} of {cap} allowed calls on {video_id}"
    if cfg["mode"] == "shadow":
        log.warning(f"would hold: {reason}", extra={"video_id": video_id})
        return
    hold(con, video_id, reason)
    log.warning(f"held: {reason}", extra={"video_id": video_id})
    raise StageCapReached(reason)
