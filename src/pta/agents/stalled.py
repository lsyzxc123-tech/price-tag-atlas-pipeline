"""When a video number that keeps failing is closed, so the next scheduled run starts a different content under a new one.

A plan turned back before it is saved gives its number back, so the next run used the same number and its Claude spend
added up on it across days until the per-video cap stopped every later try (2026-12-11..15: a short and a long-form, no upload for
four days). The rule:

* A number is closed after content failures on two different UTC days. Several tries on one day, missed runs and budget
  stops never add a day.
* Only failures that point at the content count. A failure of the system (API, data, render, layout, voice, a check
  that cannot say) adds no day.
* A number whose own spend has reached the per-video cap is closed too: no later try could spend on it, so keeping it
  open stops production for good. The cap is not raised or reset; the number keeps everything it spent.
* A closed number is never reused or reopened, and its cost and failure record stay. The next number must be a
  different content: a candidate title that is the same question as a closed one is dropped, so a new number cannot go
  round the per-video cap with the same topic.
* None of the caps (per video, per day, month, pace, company gate) is touched; they decide before any paid call. Closing
  starts no extra run or attempt: the run's attempt count and the day's failure count stay as they are.

The decision rule is pure; load/save/known_questions are the only functions that touch the database.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field

DAYS_TO_CLOSE = 2
MIN_SHARED = 3  # two questions are the same content when their content words are the same, or when every content word
# of the shorter one (at least this many) is in the longer one: a reworded or reordered question matches, another job,
# city or item does not
SETTING = "stalled_videos"
CAP_REASON = "per-video cap cannot hold the next call"

PROCEED, CLOSE_AND_ADVANCE, HOLD_SYSTEM, NO_PAID_RETRY = "PROCEED", "CLOSE_AND_ADVANCE", "HOLD_SYSTEM", "NO_PAID_RETRY"

# Plan-stage problems that are the system's or the renderer's, not the script's. Anything not recognised counts as the
# system's too: a doubtful failure never adds a day.
_SYSTEM_WORDS = re.compile(r"runs off the frame|too small|cannot be drawn|too long to draw|\bapi\b|connection|timeout|"
                           r"unavailable|key is not set|\bbudget\b|\bcap\b|rate limit|not valid json|reply was cut off|no dataset", re.I)
_CONTENT_WORDS = re.compile(r"not backed by its facts|has no data point|caption_mismatch|spoken words, expected|"
                            r"same datasets|insight number|banned|advice|anecdote|claims? .*sourced|title", re.I)

# Words that carry no topic: they must not make two different questions look the same, nor two same ones look different.
_STOP = frozenset("""a an the and or of in on at to for from by with vs versus is are was were be been do does did
how what which who whom whose why when where much many more less most least than then that this these those your you
yours our we it its their they them his her has have had can could will would should may might after before since over
under into out up down per each every any all some just only same still really one two left keep keeps kept get gets
after year years""".split())
# Numbers (years, amounts) are dropped too, and the fixed series prefix ("Paycheck vs Rent: <job>, <city>") is taken off
# before the words are read: what every episode shares says nothing about which episode it is. Items such as rent,
# groceries or a car stay content words.
_SERIES = re.compile(r"\bpaycheck\s+(?:vs\.?|versus)\s+rent\b", re.I)


def kind_of_problems(problems: list[str]) -> str:
    """'content' only when every problem is a script problem; else 'system' (no day counted)."""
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
    questions: list[str] = field(default_factory=list)  # titles/questions tried under this number, for the same-content check
    trend_id: str = ""  # exp008 rising topic this number was made on, if any: a closed one is not handed out again


def _add_questions(st: VideoState, questions) -> None:
    for q in questions or ():
        q = str(q).strip()
        if q and q not in st.questions:
            st.questions.append(q)


def record_failure(states: dict[str, VideoState], vid: str, utc_day: str, kind: str, questions=(), reason: str = "",
                   trend_id: str = "") -> VideoState:
    """Add one failure. Idempotent for the same day; only a 'content' failure adds a day. A closed number is left
    exactly as it was closed: no day, question or reason is added or overwritten, and it never reopens."""
    st = states.setdefault(vid, VideoState())
    if st.closed:
        return st
    _add_questions(st, questions)
    st.trend_id = trend_id or st.trend_id
    if kind != "content":
        return st
    if utc_day not in st.fail_days:
        st.fail_days = sorted([*st.fail_days, utc_day])
    if len(st.fail_days) >= DAYS_TO_CLOSE:
        st.closed, st.reason = True, reason or f"content failures on {len(st.fail_days)} different UTC days"
    return st


def close_for_cap(states: dict[str, VideoState], vid: str, questions=(), trend_id: str = "") -> VideoState:
    """The number's own spend cannot take another call. Closed without adding a failure day; a closed one is untouched."""
    st = states.setdefault(vid, VideoState())
    if st.closed:
        return st
    _add_questions(st, questions)
    st.trend_id = trend_id or st.trend_id
    st.closed, st.reason = True, CAP_REASON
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


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _words(q: str) -> set[str]:
    """Content words: lower case, plurals folded, 2-letter place codes (LA, NY) kept, filler words dropped."""
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", _SERIES.sub(" ", q or "").lower())
            if len(w) >= 2 and not w.isdigit() and w not in _STOP and _stem(w) not in _STOP}


def same_content(a: str, b: str) -> bool:
    """True when two questions are the same content worded differently: the shorter one's content words (at least
    MIN_SHARED) all appear in the longer one. One different job, city or item makes them different."""
    wa, wb = _words(a), _words(b)
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    if short and short == long_:
        return True  # an exact repeat, however few words it has (a series episode keeps only its job and city)
    return len(short) >= MIN_SHARED and short <= long_


def closed_questions(states: dict[str, VideoState]) -> list[str]:
    return [q for st in states.values() if st.closed for q in st.questions]


def next_content_allowed(states: dict[str, VideoState], question: str) -> bool:
    """A new number must not carry the content of a closed one."""
    return not any(same_content(q, question) for q in closed_questions(states))


def closed_ids(states: dict[str, VideoState]) -> set[str]:
    return {v for v, st in states.items() if st.closed}


def closed_trend_ids(states: dict[str, VideoState]) -> set[str]:
    return {st.trend_id for st in states.values() if st.closed and st.trend_id}


# ---- storage (settings table, one JSON value) ---------------------------------------------------------------------

def load(con: sqlite3.Connection) -> dict[str, VideoState]:
    row = con.execute("SELECT value FROM settings WHERE key=?", (SETTING,)).fetchone()
    if not row:
        return {}
    try:
        raw = json.loads(row[0])
        if not isinstance(raw, dict):
            raise ValueError("not an object")
    except ValueError:  # an unreadable value must not crash every run; the caps still guard the money
        return {}
    out = {}
    for vid, d in raw.items():
        try:
            qs = d.get("questions") or ([d["question"]] if d.get("question") else [])
            out[vid] = VideoState(fail_days=[str(x) for x in (d.get("fail_days") or [])], closed=bool(d.get("closed")),
                                  reason=str(d.get("reason", "")), questions=[str(q) for q in qs],
                                  trend_id=str(d.get("trend_id") or ""))
        except (TypeError, AttributeError, KeyError):  # a damaged entry is skipped, never a crash of the run
            continue
    return out


def save(con: sqlite3.Connection, states: dict[str, VideoState]) -> None:
    """Write the state. A stored value that cannot be read is first kept under another key, never just overwritten."""
    row = con.execute("SELECT value FROM settings WHERE key=?", (SETTING,)).fetchone()
    if row:
        try:
            ok = isinstance(json.loads(row[0]), dict)
        except ValueError:
            ok = False
        if not ok:
            n = con.execute("SELECT COUNT(*) FROM settings WHERE key LIKE ?", (SETTING + "_unreadable%",)).fetchone()[0]
            con.execute("INSERT INTO settings(key, value) VALUES(?,?)", (f"{SETTING}_unreadable{'_' + str(n) if n else ''}", row[0]))
    con.execute("INSERT INTO settings(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
                "updated_at=datetime('now')", (SETTING, json.dumps({v: asdict(s) for v, s in sorted(states.items())}, ensure_ascii=False)))
    con.commit()


# a quote opens after a space, colon or bracket and closes before a space, punctuation or the end: apostrophes inside
# the title ("What's left") neither open nor close it
_QUOTED = re.compile(r"(?:^|(?<=[\s:(]))'(.{8,160}?)'(?=$|[\s;,.)|])")


def known_questions(con: sqlite3.Connection, vid: str) -> list[str]:
    """Titles tried under this number: the packaging pick (packaging_scores, chosen) and titles quoted in its plan
    rejections (lessons). Read only; nothing is deleted."""
    out: list[str] = []
    for r in con.execute("SELECT title FROM packaging_scores WHERE video_id=? AND chosen=1 ORDER BY created_at", (vid,)):
        out.append(r[0])
    for r in con.execute("SELECT text FROM lessons WHERE video_id=? AND kind='planner_reject' ORDER BY id", (vid,)):
        for m in _QUOTED.finditer(r[0] or ""):
            if "?" in m.group(1) or ":" in m.group(1):
                out.append(m.group(1))
    seen: list[str] = []
    for q in out:
        if q and q not in seen:
            seen.append(q)
    return seen
