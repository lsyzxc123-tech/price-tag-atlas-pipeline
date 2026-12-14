"""Design draft (not wired into the daily run): when a video number that keeps failing is closed and the next one starts.

Today a plan that is turned back before it is saved gives its number back, so the next run uses the same number and its
Claude spend adds up on it until the per-video cap stops every later try. Closing the number lets a different question
start under a new one. This module is only the decision rule, pure and free of I/O, so it can be tested without any call:

* A number is closed after real failures on two different UTC days. Several tries on one day, missed runs and budget
  stops never add a day.
* Only failures that point at the content count. A failure of the system (API, data, render, voice, a check that cannot
  say) holds the production instead of changing the topic.
* A closed number is never reused and its cost and failure record stay. The next number must be a different content,
  never the closed one under a new number, so the per-video cap cannot be gone around.
* None of the existing caps (per video, per day, month, pace, company gate) is touched; they decide before any paid call.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DAYS_TO_CLOSE = 2
SAME_QUESTION = 0.6  # share of shared words that makes two questions the same content

PROCEED, CLOSE_AND_ADVANCE, HOLD_SYSTEM, NO_PAID_RETRY = "PROCEED", "CLOSE_AND_ADVANCE", "HOLD_SYSTEM", "NO_PAID_RETRY"

# Plan-stage problems that are the system's or the renderer's, not the script's. Anything not recognised counts as the
# system's too: a doubtful failure never closes a video.
_SYSTEM_WORDS = re.compile(r"runs off the frame|too small|cannot be drawn|too long to draw|\bapi\b|connection|timeout|"
                           r"unavailable|key is not set|\bbudget\b|\bcap\b|rate limit|not valid json|reply was cut off|no dataset", re.I)
_CONTENT_WORDS = re.compile(r"not backed by its facts|has no data point|caption_mismatch|spoken words, expected|"
                            r"same datasets|insight number|banned|advice|anecdote|claims? .*sourced|title", re.I)


def kind_of_problems(problems: list[str]) -> str:
    """'content' only when every problem is a script problem; else 'system' (hold, no day counted)."""
    if not problems:
        return "system"
    for p in problems:
        if _SYSTEM_WORDS.search(p) or not _CONTENT_WORDS.search(p):
            return "system"
    return "content"


@dataclass
class VideoState:
    fail_days: list[str] = field(default_factory=list)  # UTC dates 'YYYY-MM-DD' with a content failure, sorted, unique
    closed: bool = False
    reason: str = ""
    question: str = ""  # the question of the last failed plan, for the same-content check


def record_failure(states: dict[str, VideoState], vid: str, utc_day: str, kind: str, question: str = "", reason: str = "") -> VideoState:
    """Add one failure. Idempotent for the same day; only a 'content' failure adds a day. Never reopens a closed number."""
    st = states.setdefault(vid, VideoState())
    if question:
        st.question = question
    if st.closed or kind != "content":
        return st
    if utc_day not in st.fail_days:
        st.fail_days = sorted([*st.fail_days, utc_day])
    if len(st.fail_days) >= DAYS_TO_CLOSE:
        st.closed, st.reason = True, reason or f"content failures on {len(st.fail_days)} different UTC days"
    return st


def decide(states: dict[str, VideoState], vid: str, last_kind: str | None, spent_on_video: float, cap: float, min_next_call: float) -> str:
    """What the next scheduled run does with this number.
    NO_PAID_RETRY: the number is closed or its cap cannot hold one more call; HOLD_SYSTEM: the last failure was the system's;
    CLOSE_AND_ADVANCE: this failure closed it, start another content under the next number at the next scheduled run."""
    st = states.get(vid)
    if st and st.closed:
        return CLOSE_AND_ADVANCE if last_kind == "content" and st.fail_days else NO_PAID_RETRY
    if spent_on_video + min_next_call > cap:
        return NO_PAID_RETRY
    if last_kind == "system":
        return HOLD_SYSTEM
    return PROCEED


def _words(q: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (q or "").lower()) if len(w) > 2}


def same_content(a: str, b: str) -> bool:
    """True when two questions are the same content worded differently (shared words over the shorter one)."""
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= SAME_QUESTION


def next_content_allowed(states: dict[str, VideoState], question: str) -> bool:
    """A new number must not carry the content of a closed one."""
    return not any(st.closed and same_content(st.question, question) for st in states.values())
