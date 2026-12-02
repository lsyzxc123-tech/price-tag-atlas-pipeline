"""Analyst, collection part (AUTONOMY_PLAN A1-A2): pull per-video totals at fixed ages into `metrics`."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3

from ..core import config
from ..core.log import get_logger

log = get_logger("analyst")
AGES_HOURS = (48, 168, 672)  # 2, 7 and 28 days after going public
# Pre-registered experiments (one variable, fixed metric, sample and stop rule, written before any data). The
# definitions are operating data: OPS/config/experiments.json. The ids are fixed because code assigns their variants.
EXPERIMENTS: list[dict] = json.loads((config.OPS / "config" / "experiments.json").read_text())


def queued(con: sqlite3.Connection) -> list[str]:
    """Experiments that are registered but wait for another one to be judged first."""
    out = []
    for e in EXPERIMENTS:
        if e.get("after"):
            r = con.execute("SELECT result FROM experiments WHERE id=?", (e["after"],)).fetchone()
            if not (r and r["result"]):
                out.append(e["id"])
    return out


def register_experiments(con: sqlite3.Connection) -> None:
    """Write the definitions. One that has no result yet follows the code, so a definition corrected before it is
    judged reaches the database; once a result is recorded the row is never touched again."""
    for e in EXPERIMENTS:
        con.execute("INSERT INTO experiments(id, hypothesis, variable, metric, sample_min, window_days, stop_rule) "
                    "VALUES(:id,:hypothesis,:variable,:metric,:sample_min,:window_days,:stop_rule) "
                    "ON CONFLICT(id) DO UPDATE SET hypothesis=excluded.hypothesis, variable=excluded.variable, "
                    "metric=excluded.metric, sample_min=excluded.sample_min, window_days=excluded.window_days, "
                    "stop_rule=excluded.stop_rule WHERE experiments.result IS NULL", e)
    con.commit()


def next_variant(con: sqlite3.Connection, fmt: str) -> str:
    """Alternate A and B over uploaded shorts while exp001 has no result. Long-form stays on A."""
    if fmt != "short" or con.execute("SELECT result FROM experiments WHERE id='exp001-short-style'").fetchone()["result"]:
        return "A"
    n = con.execute("SELECT COUNT(*) FROM publications WHERE format='short' AND variant IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    return "AB"[n % 2]


def next_title_variant(con: sqlite3.Connection, fmt: str) -> str:
    """N, N, T, T over uploaded shorts while exp007 has no result: 'T' puts the fixed title band on the short.
    In pairs so it stays balanced against the alternating style of exp001 (four shorts cover every pair) and, over
    twelve, against the three publish times of exp004. Not registered: N. Afterwards T only when the result starts
    with 'T' (e.g. 'T adopted ...'). Long-form is always N."""
    if fmt != "short":
        return "N"
    r = con.execute("SELECT result FROM experiments WHERE id='exp007-short-title-bar'").fetchone()
    if r is None:
        return "N"
    if r["result"]:
        return "T" if r["result"].startswith("T") else "N"
    n = con.execute("SELECT COUNT(*) FROM publications WHERE format='short' AND title_variant IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    return "NNTT"[n % 4]


def next_publish_slot(con: sqlite3.Connection, fmt: str, times: list[str]) -> str | None:
    """Rotate the publish times over uploaded shorts while exp004 has no result. Afterwards: the adopted time when the
    result starts with one (e.g. '18:00 adopted ...'), otherwise the earliest. Long-form gets no slot."""
    if fmt != "short" or not times:
        return None
    r = con.execute("SELECT result FROM experiments WHERE id='exp004-publish-time'").fetchone()
    if r and r["result"]:
        return next((t for t in times if r["result"].startswith(t)), min(times))
    n = con.execute("SELECT COUNT(*) FROM publications WHERE format='short' AND publish_slot IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    return times[n % len(times)]


def next_thumb_variant(con: sqlite3.Connection) -> str:
    """Alternate thumbnail layouts A and B over long-form uploads while exp002 has no result."""
    r = con.execute("SELECT result FROM experiments WHERE id='exp002-long-thumbnail'").fetchone()
    if r and r["result"]:
        return "A"
    n = con.execute("SELECT COUNT(*) FROM publications WHERE thumb_variant IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    return "AB"[n % 2]


def next_length_variant(con: sqlite3.Connection, fmt: str) -> str:
    """S, S, L, L over uploaded long-form videos while exp005 has no result. Afterwards L only when the result starts with
    'L' (e.g. 'L adopted ...'). Shorts are always S."""
    if fmt != "long":
        return "S"
    r = con.execute("SELECT result FROM experiments WHERE id='exp005-long-length'").fetchone()
    if r is None:
        return "S"
    if r["result"]:
        return "L" if r["result"].startswith("L") else "S"
    n = con.execute("SELECT COUNT(*) FROM publications WHERE format='long' AND length_variant IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    return "SSLL"[n % 4]


LATE_AFTER_S = 15 * 60  # a scheduled video still not public this long after its publish time is reported


def collect(con: sqlite3.Connection, uploader, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    out = {"went_public": 0, "snapshots": 0}
    for r in con.execute("SELECT * FROM publications WHERE status='SCHEDULED' AND publish_at IS NOT NULL").fetchall():
        if dt.datetime.fromisoformat(r["publish_at"].replace("Z", "+00:00")) <= now:
            seen = uploader.find_video(r["platform_video_id"])
            if seen and seen["privacy"] == "public":
                con.execute("UPDATE publications SET status='PUBLIC', privacy='public' WHERE upload_key=?", (r["upload_key"],))
                out["went_public"] += 1
                out.setdefault("public", []).append([r["video_id"], r["platform_video_id"]])  # confirmed on YouTube itself
            elif not seen:
                con.execute("UPDATE publications SET status='REMOVED' WHERE upload_key=?", (r["upload_key"],))
            elif (now - dt.datetime.fromisoformat(r["publish_at"].replace("Z", "+00:00"))).total_seconds() > LATE_AFTER_S:
                out.setdefault("late", []).append([r["video_id"], r["platform_video_id"], str(seen.get("privacy"))])
    # a private upload the owner deleted in Studio (a replaced test render): stop treating it as a live video
    for r in con.execute("SELECT * FROM publications WHERE status='PRIVATE' AND platform_video_id IS NOT NULL").fetchall():
        if not uploader.find_video(r["platform_video_id"]):
            con.execute("UPDATE publications SET status='REMOVED' WHERE upload_key=?", (r["upload_key"],))
            out["removed"] = out.get("removed", 0) + 1
    con.commit()
    for r in con.execute("SELECT * FROM publications WHERE status='PUBLIC'").fetchall():
        pub = dt.datetime.fromisoformat(r["publish_at"].replace("Z", "+00:00"))
        age = (now - pub).total_seconds() / 3600
        have = {x["age_hours"] for x in con.execute("SELECT DISTINCT age_hours FROM metrics WHERE video_id=?", (r["video_id"],))}
        due = [a for a in AGES_HOURS if a <= age and a not in have]
        if not due:
            continue
        m = uploader.analytics(r["platform_video_id"], pub.date().isoformat(), now.date().isoformat())
        if not m:
            continue  # Analytics lags by a few days; try again on the next run
        for name, value in m.items():
            con.execute("INSERT OR REPLACE INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                        (r["video_id"], max(due), name, float(value)))
        out["snapshots"] += 1
    con.commit()
    return out
