"""Which review checks turn videos back, counted across runs.

Every failed review already leaves a `review_fail` lesson (daily.py) that the Planner reads. This
counts those lessons by check name so a check that keeps failing shows up as a pattern instead of
five separate incidents. Read-only; no API calls.
"""
from __future__ import annotations

import re
import sqlite3

from ..core import config
from ..core.log import mask

_CHECK = re.compile(r"(?:^|; )([a-z][a-z0-9_]+): ")
REPEAT = 2  # a check that failed on this many different videos is a pattern


def tally(con: sqlite3.Connection) -> list[dict]:
    """One row per check, most videos first: {check, videos: [...], fails, last, example}."""
    rows: dict[str, dict] = {}
    for r in con.execute("SELECT video_id, text, created_at FROM lessons WHERE kind='review_fail' ORDER BY id"):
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


def report(con: sqlite3.Connection) -> str:
    rows = tally(con)
    if not rows:
        return "# Review fails\n\nNo failed review recorded.\n"
    out = ["# Review fails", "",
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
