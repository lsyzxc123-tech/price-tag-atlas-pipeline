"""Analyst, collection part (AUTONOMY_PLAN A1-A2): pull per-video totals at fixed ages into `metrics`."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import statistics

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


TREND_TOPICS_PATH = config.OPS / "config" / "trend_topics.json"


def next_topic_slot(con: sqlite3.Connection, fmt: str) -> str | None:
    """T, B, B, T over uploaded long-form videos while exp008 has no result: 'T' makes the video on a rising topic from
    OPS/config/trend_topics.json, 'B' leaves the choice to the planner as before. This order crosses the alternating
    thumbnail of exp002 and the S, S, L, L lengths of exp005 (four videos cover every pair once). Not registered or
    shorts: None. Afterwards T or B for every long-form video by the result's first letter."""
    if fmt != "long":
        return None
    r = con.execute("SELECT result FROM experiments WHERE id='exp008-long-topic-slot'").fetchone()
    if r is None:
        return None
    if r["result"]:
        return "T" if r["result"].startswith("T") else "B"
    n = con.execute("SELECT COUNT(*) FROM publications WHERE format='long' AND topic_slot IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    return "TBBT"[n % 4]


def next_trend_topic(con: sqlite3.Connection, data: dict, path=None) -> dict | None:
    """The first rising topic, in file order, that has not been uploaded yet and whose datasets are all on hand today.
    None when the file is missing or nothing fits: the video is then made as before and not counted in exp008."""
    path = path or TREND_TOPICS_PATH
    try:
        topics = json.loads(path.read_text()).get("topics", [])
    except FileNotFoundError:
        return None
    used = {r[0] for r in con.execute("SELECT trend_id FROM publications WHERE trend_id IS NOT NULL "
                                      "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')")}
    for t in topics:
        if t.get("id") and t.get("topic") and t["id"] not in used and set(t.get("datasets", [])) <= set(data):
            return t
    return None


def topic_slot(con: sqlite3.Connection, fmt: str, topic: str | None, data: dict) -> tuple:
    """(slot, trend, topic for the planner, fallback note) for today's video. A topic given by hand is used as it is
    and not counted; a T turn with no usable rising topic is made as before and not counted either."""
    slot = next_topic_slot(con, fmt) if topic is None else None
    trend = next_trend_topic(con, data) if slot == "T" else None
    if slot == "T" and trend is None:
        return None, None, topic, "no rising topic with its data on hand; made as before and not counted"
    if trend:
        topic = f"{trend['topic']} Build it on these datasets: {', '.join(trend['datasets'])}."
    return slot, trend, topic, None


def mark_topic_slot(path, slot: str | None, trend: dict | None) -> None:
    """exp008: written by code into the accepted plan, so the model can never set it."""
    if not slot:
        return
    p = json.loads(path.read_text())
    p["topic_slot"] = slot
    if trend:
        p["trend_id"] = trend["id"]
    path.write_text(json.dumps(p, indent=2, ensure_ascii=False) + "\n")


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


def breakout_context(con: sqlite3.Connection, fmt: str, *, ratio: float = 3.0, min_videos: int = 3) -> str | None:
    """Our own videos of this format whose latest views (2, 7 or 28 days) are at least `ratio` times the format's median.
    The 28-day reading counts too: competitor long-forms broke out about four weeks after publishing."""
    rows = con.execute(
        "SELECT p.video_id, s.title, m.views, m.age_hours FROM publications p "
        "JOIN (SELECT video_id, value views, age_hours FROM metrics m1 WHERE name='views' AND age_hours="
        "(SELECT MAX(age_hours) FROM metrics m2 WHERE m2.video_id=m1.video_id AND m2.name='views')) m ON m.video_id=p.video_id "
        "LEFT JOIN scripts s ON s.video_id=p.video_id WHERE p.status='PUBLIC' AND p.format=?", (fmt,)).fetchall()
    if len(rows) < min_videos:
        return None
    med = statistics.median(r["views"] for r in rows)
    hits = [r for r in rows if med > 0 and r["views"] >= ratio * med]
    if not hits:
        return None
    return ("Our breakout videos (views at least %.0fx our %s median of %d). Prefer a follow-up that asks the same question "
            "for another occupation, city or year, with a different number, finding and title structure:\n" % (ratio, fmt, med)
            + "\n".join(f"- {r['title'] or r['video_id']}: {int(r['views'])} views at day {r['age_hours'] // 24}" for r in hits[:3]))
