"""Which review checks turn videos back, counted across runs.

Every failed review already leaves a `review_fail` lesson (daily.py) that the Planner reads. This
counts those lessons by check name so a check that keeps failing shows up as a pattern instead of
five separate incidents. Read-only; no API calls.
"""
from __future__ import annotations

import datetime as dt
import re
import sqlite3

from ..core import config, db
from ..core.log import mask

_CHECK = re.compile(r"(?:^|; )([a-z][a-z0-9_]+): ")
REPEAT = 2  # a check that failed on this many different videos is a pattern


def tally(con: sqlite3.Connection, since: str | None = None) -> list[dict]:
    """One row per check, most videos first: {check, videos: [...], fails, last, example}.
    `since`: only lessons made at or after this UTC 'YYYY-MM-DD HH:MM:SS' (the column's own format)."""
    rows: dict[str, dict] = {}
    for r in con.execute("SELECT video_id, text, created_at FROM lessons WHERE kind='review_fail' AND created_at >= ? ORDER BY id",
                         (since or "",)):
        video_id, text, when = r[0], r[1], r[2]
        marks = list(_CHECK.finditer(text))
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            row = rows.setdefault(m.group(1), {"check": m.group(1), "videos": [], "fails": 0})
            row["fails"] += 1
            if video_id not in row["videos"]:
                row["videos"].append(video_id)
            row["last"] = when
            row["example"] = text[m.end():end].split("; ")[0][:160]
    return sorted(rows.values(), key=lambda x: (-len(x["videos"]), -x["fails"], x["check"]))


def report(con: sqlite3.Connection, since: str | None = None) -> str:
    rows = tally(con, since)
    title = "# Review fails" + (f" since {since} UTC" if since else "")
    if not rows:
        return f"{title}\n\nNo failed review recorded.\n"
    out = [title, "",
           f"A check marked REPEAT failed on {REPEAT} or more different videos: fix the cause, not the video.", "",
           "| check | videos | fails | last (UTC) | latest example |", "|---|---|---|---|---|"]
    for x in rows:
        name = x["check"] + (" **REPEAT**" if len(x["videos"]) >= REPEAT else "")
        example = mask(x["example"]).replace("|", "/").replace("\n", " ")
        out.append(f"| {name} | {', '.join(x['videos'])} | {x['fails']} | {x['last']} | {example} |")
    return "\n".join(out) + "\n"


def write(con: sqlite3.Connection) -> str:
    path = config.DATA_DIR / "review_fails.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(con))
    return str(path)


WEEKLY_KEY, WEEK_DAYS = "failstats_last", 7


def weekly(con: sqlite3.Connection, now: dt.datetime | None = None, force: bool = False) -> dict:
    """Once a week: the last seven days of failed checks, written to data/review_fails_weekly.md. Returns
    {"skipped": ...} when not due, else {"since", "checks": [{check, videos, fails}], "repeats": [check, ...]}.
    A repeat (REPEAT videos or more in one week) is a cause to fix in the planner prompt or the code, not per video.
    Read-only apart from the report file and one setting; no API call."""
    now = now or dt.datetime.now(dt.timezone.utc)
    last = db.get_setting(con, WEEKLY_KEY)
    if last and not force and (now - dt.datetime.fromisoformat(last)).days < WEEK_DAYS:
        return {"skipped": "not due yet"}
    since = (now - dt.timedelta(days=WEEK_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    rows = tally(con, since)
    path = config.DATA_DIR / "review_fails_weekly.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(con, since))
    db.set_setting(con, WEEKLY_KEY, now.isoformat(timespec="seconds"))
    return {"since": since, "checks": [{"check": x["check"], "videos": len(x["videos"]), "fails": x["fails"]} for x in rows[:6]],
            "repeats": [x["check"] for x in rows if len(x["videos"]) >= REPEAT]}
