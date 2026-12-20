"""Analyst, collection part (AUTONOMY_PLAN A1-A2): pull per-video totals at fixed ages into `metrics`."""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import statistics
import time

from ..core import config
from ..core.log import get_logger
from . import stalled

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


BALANCE_FROM = 18  # shorts from this number on are the exp001 baseline: topic follows the number (even = price data)


def _short_no(video_id: str) -> int | None:
    m = re.fullmatch(r"s(\d{3})", str(video_id))
    return int(m.group(1)) if m else None


def next_variant(con: sqlite3.Connection, fmt: str, number: str | None = None, title: str | None = None) -> str:
    """Style A or B of the next short while exp001 has no result. Long-form stays on A.

    Without `number` and `title`: alternate over uploaded shorts. With them (the number the plan will carry and its title
    variant): balance A and B inside the (topic, title) cell of the baseline shorts (s018 on), so eight shorts fill the
    eight topic x title x style cells once. A tie goes to the opposite of the last uploaded style. A skipped number
    does not matter: the cell is read from the number itself."""
    if fmt != "short" or con.execute("SELECT result FROM experiments WHERE id='exp001-short-style'").fetchone()["result"]:
        return "A"
    n = con.execute("SELECT COUNT(*) FROM publications WHERE format='short' AND variant IS NOT NULL "
                    "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchone()[0]
    no = _short_no(number) if number else None
    if no is None or title not in ("N", "T"):
        return "AB"[n % 2]
    rows = con.execute("SELECT video_id, variant, title_variant FROM publications WHERE format='short' AND variant IN ('A','B') "
                       "AND status IN ('SCHEDULED','PRIVATE','PUBLIC') ORDER BY created_at, rowid").fetchall()
    base = [r for r in rows if (_short_no(r["video_id"]) or 0) >= BALANCE_FROM]
    cell = [r["variant"] for r in base if r["title_variant"] == title and (_short_no(r["video_id"]) or 0) % 2 == no % 2]
    a, b = cell.count("A"), cell.count("B")
    if a != b:
        return "A" if a < b else "B"
    last = rows[-1]["variant"] if rows else "B"
    return "A" if last == "B" else "B"


def next_title_variant(con: sqlite3.Connection, fmt: str, number: str | None = None) -> str:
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
    no = _short_no(number) if number else None
    if no is None:
        return "NNTT"[n % 4]
    # With the number: balance N and T inside the number's topic (even = price data) among the baseline shorts, so the
    # style balance of next_variant can fill every topic x title x style cell once. A tie goes to the opposite of the last.
    rows = con.execute("SELECT video_id, title_variant FROM publications WHERE format='short' AND title_variant IN ('N','T') "
                       "AND status IN ('SCHEDULED','PRIVATE','PUBLIC') ORDER BY created_at, rowid").fetchall()
    base = [r for r in rows if (_short_no(r["video_id"]) or 0) >= BALANCE_FROM]
    same = [r["title_variant"] for r in base if (_short_no(r["video_id"]) or 0) % 2 == no % 2]
    a, b = same.count("N"), same.count("T")
    if a != b:
        return "N" if a < b else "T"
    last = rows[-1]["title_variant"] if rows else "T"
    return "N" if last == "T" else "T"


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
    used |= stalled.closed_trend_ids(stalled.load(con))  # a rising topic whose video number was given up is not handed out again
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


SETTLE_HOURS = 96  # a snapshot is re-read this long after its age, so late Analytics data lands in it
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
    traffic: list = []  # reference reads, done after all required metrics are committed
    for r in con.execute("SELECT * FROM publications WHERE status='PUBLIC'").fetchall():
        pub = dt.datetime.fromisoformat(r["publish_at"].replace("Z", "+00:00"))
        age = (now - pub).total_seconds() / 3600
        have = {x["age_hours"] for x in con.execute("SELECT DISTINCT age_hours FROM metrics WHERE video_id=? AND age_hours>0", (r["video_id"],))}
        due = [a for a in AGES_HOURS if a <= age and a not in have]
        # Analytics lags by days: a snapshot taken at age a holds only part of its window (s004: 6 views read at 2 days
        # against 49 in Studio). Re-read the same window until it has had SETTLE_HOURS to fill in, then freeze it.
        open_ = [a for a in AGES_HOURS if a in have and age < a + SETTLE_HOURS]
        _reference_views(con, uploader, r, now)
        for a in sorted(set(due) | set(open_)):
            end = min(now.date(), pub.date() + dt.timedelta(days=a // 24))
            m = uploader.analytics(r["platform_video_id"], pub.date().isoformat(), end.isoformat())
            if not m:
                continue  # nothing yet; try again on the next run
            for name, value in m.items():
                con.execute("INSERT OR REPLACE INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                            (r["video_id"], a, name, float(value)))
            if a in due:
                out["snapshots"] += 1
            else:
                out["refreshed"] = out.get("refreshed", 0) + 1
            traffic.append((r, pub, a, end, False))
        traffic += [(r, pub, a, pub.date() + dt.timedelta(days=a // 24), True) for a in AGES_HOURS
                    if a in have and a not in set(due) | set(open_)]
        _settled_views(con, uploader, r, pub, age, have, out)
    con.commit()  # everything required is saved before the first reference read is attempted
    _traffic_phase(con, uploader, traffic, out)
    return out


TRAFFIC_BACKFILL_MAX = 30  # old windows read at most this many times per run, so a first run cannot make a long burst of calls
TRAFFIC_MAX_CONSECUTIVE_ERRORS = 2  # a failing endpoint is given up for the run after this many failed reads in a row
TRAFFIC_BUDGET_S = 300  # no new reference read starts after this many seconds of reference reading in one run
_DB_WIDE = ("disk", "full", "locked", "busy", "malformed", "corrupt", "readonly", "read-only", "unable to open", "i/o", "not a database")


def _traffic_phase(con: sqlite3.Connection, uploader, jobs: list, out: dict) -> None:
    """Reference only, never read by a verdict: views by traffic source for each window, kept in `traffic_reads` apart
    from `metrics`. `shorts_views` is views that began by swiping from the previous Short, not feed impressions.
    Runs after every required metric of this run is committed, so nothing here can roll back or delay them.
    Reads stop for the run after TRAFFIC_MAX_CONSECUTIVE_ERRORS failed calls in a row or TRAFFIC_BUDGET_S seconds.
    A database error here is told apart: one that only touches this table is counted as `db_error` and the phase
    stops; one that looks database-wide (disk full, locked, corrupt, or `metrics` unreadable) is put in `out["error"]`,
    where the daily run log and the health check report it, and never passed off as a reference-only failure."""
    if getattr(uploader, "traffic_sources", None) is None or not jobs:
        return
    t0, errors, backfilled = time.monotonic(), 0, 0
    for r, pub, a, end, is_backfill in jobs:
        if errors >= TRAFFIC_MAX_CONSECUTIVE_ERRORS:
            out.setdefault("traffic", {})["gave_up"] = True
            return
        if time.monotonic() - t0 > TRAFFIC_BUDGET_S:
            out.setdefault("traffic", {})["budget_stop"] = True
            return
        try:
            if is_backfill:
                if backfilled >= TRAFFIC_BACKFILL_MAX:
                    continue
                prior = con.execute("SELECT status FROM traffic_reads WHERE video_id=? AND age_hours=?", (r["video_id"], a)).fetchone()
                if prior and prior["status"] != "ERROR":
                    continue  # read EMPTY or NO_ROW on a closed window is final
                backfilled += 1
            failed = _traffic_read(con, uploader, r, pub, a, end, out)
            con.commit()
        except sqlite3.Error as e:
            con.rollback()  # only this reference write: required metrics were committed above
            if _db_wide(con, e):
                out["error"] = f"traffic_reads: database failure {type(e).__name__}: {str(e)[:100]}"
                out.setdefault("traffic", {})["db_failure"] = True
            else:
                out.setdefault("traffic", {})["db_error"] = out.get("traffic", {}).get("db_error", 0) + 1
                log.warning("traffic_reads failed: %s", type(e).__name__)
            return
        errors = errors + 1 if failed else 0


def _db_wide(con: sqlite3.Connection, e: sqlite3.Error) -> bool:
    if any(k in str(e).lower() for k in _DB_WIDE):
        return True
    try:
        con.execute("SELECT 1 FROM metrics LIMIT 1").fetchone()
        con.execute("SELECT 1 FROM publications LIMIT 1").fetchone()
    except sqlite3.Error:
        return True
    return False


def _traffic_read(con: sqlite3.Connection, uploader, r, pub: dt.datetime, a: int, end: dt.date, out: dict) -> bool:
    """One window. Four states are kept apart: OK (a SHORTS row came back; 0 stays a real 0), NO_ROW (other sources came
    back, no SHORTS row; value stays NULL, not assumed 0), EMPTY (no rows at all: no data yet or no views; NULL) and ERROR
    (the call failed; NULL, retried next run). A worse answer never replaces an earlier OK, and a failed call never
    replaces any earlier answer. Returns True when the call failed. Database errors are left to the caller."""
    status, got, err = "ERROR", {}, None
    try:
        got = uploader.traffic_sources(r["platform_video_id"], pub.date().isoformat(), end.isoformat())
        status = "EMPTY" if not got else ("OK" if "SHORTS" in got else "NO_ROW")
    except Exception as e:  # noqa: BLE001  a reference number must never stop collection
        err = type(e).__name__
        log.warning("traffic source read failed: %s", err)
    prior = con.execute("SELECT status FROM traffic_reads WHERE video_id=? AND age_hours=?", (r["video_id"], a)).fetchone()
    tr = out.setdefault("traffic", {})
    if prior and (prior["status"] == "OK" and status != "OK" or prior["status"] != "ERROR" and status == "ERROR"):
        tr["kept"] = tr.get("kept", 0) + 1
        return status == "ERROR"
    s = got.get("SHORTS") or {}
    con.execute("INSERT OR REPLACE INTO traffic_reads(video_id, age_hours, status, shorts_views, shorts_engaged, total_views, sources, error) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (r["video_id"], a, status, s.get("views"), s.get("engagedViews"),
                 sum(v["views"] for v in got.values()) if got else None,
                 json.dumps({k: v["views"] for k, v in sorted(got.items())}) if got else None, err))
    tr[status.lower()] = tr.get(status.lower(), 0) + 1
    return status == "ERROR"


def _settled_views(con, uploader, r, pub, age, have, out) -> None:
    """Reference only, never read by a verdict: `views_settled` is the same window re-read once after it closed
    (age >= a + SETTLE_HOURS), stored beside the frozen `views`. Fills in snapshots frozen before the 96 h re-read existed."""
    for a in AGES_HOURS:
        if a not in have or age < a + SETTLE_HOURS:
            continue
        if con.execute("SELECT 1 FROM metrics WHERE video_id=? AND age_hours=? AND name='views_settled'", (r["video_id"], a)).fetchone():
            continue
        end = pub.date() + dt.timedelta(days=a // 24)  # same window end as the snapshot; age >= a + 96 h so it is already past
        m = uploader.analytics(r["platform_video_id"], pub.date().isoformat(), end.isoformat())
        if m and "views" in m:
            con.execute("INSERT OR REPLACE INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                        (r["video_id"], a, "views_settled", float(m["views"])))
            out["settled"] = out.get("settled", 0) + 1


def _reference_views(con: sqlite3.Connection, uploader, r, now: dt.datetime | None = None) -> None:
    """Public Data API `viewCount` (videos.list), stored under age 0 as `apiViews`. Reference only: it counts every start
    like Studio's Views, so it is the number to set beside Studio. Never used for a verdict."""
    stats = getattr(uploader, "video_stats", None)
    if stats is None:
        return
    try:
        got = stats([r["platform_video_id"]])
    except Exception as e:  # noqa: BLE001  a reference number must never stop collection
        log.warning("apiViews read failed: %s", type(e).__name__)
        return
    if got:
        con.execute("INSERT OR REPLACE INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                    (r["video_id"], 0, "apiViews", float(got[0]["views"])))
        from . import health  # day-by-day reference history, so a stuck or shrinking count can be seen (health, shadow)
        health.record_read(con, r["video_id"], "apiViews", float(got[0]["views"]), now or dt.datetime.now(dt.timezone.utc))


def breakouts(con: sqlite3.Connection, fmt: str, *, ratio: float = 3.0, min_videos: int = 3) -> list[dict]:
    """Our own videos of this format whose views at an age (7 or 28 days) are at least `ratio` times the median of the
    same format at the same age. Ages are never mixed: a 28-day reading is only compared with other 28-day readings,
    and an age with fewer than `min_videos` readings is skipped. The 28-day reading counts because competitor
    long-forms broke out about four weeks after publishing."""
    out: dict[str, dict] = {}
    for age in (672, 168):
        rows = con.execute(
            "SELECT p.video_id, s.title, s.occupation, s.region, s.datasets, m.value views FROM publications p "
            "JOIN metrics m ON m.video_id=p.video_id AND m.name='views' AND m.age_hours=? "
            "LEFT JOIN scripts s ON s.video_id=p.video_id WHERE p.status='PUBLIC' AND p.format=?", (age, fmt)).fetchall()
        if len(rows) < min_videos:
            continue
        med = statistics.median(r["views"] for r in rows)
        for r in rows:
            if med > 0 and r["views"] >= ratio * med and r["video_id"] not in out:
                out[r["video_id"]] = {**dict(r), "age_days": age // 24, "median": med, "times": r["views"] / med}
    return sorted(out.values(), key=lambda b: -b["times"])


FOLLOWUP_MAX = 2  # follow-up topics proposed per breakout


def followups(con: sqlite3.Connection, hit: dict, limit: int = FOLLOWUP_MAX) -> list[str]:
    """Concrete follow-up questions for a breakout, checked in code against what was already made: the same question
    for another occupation or city that no earlier video used. Empty when the breakout has no occupation and city
    (the planner then gets the general follow-up rule only). Never the same pair twice, never the breakout's own."""
    from ..adapters.datasets import registry
    occ, reg = hit.get("occupation"), hit.get("region")
    if not occ or not reg:
        return []
    made = {(str(r["occupation"]).lower(), str(r["region"]).lower())
            for r in con.execute("SELECT occupation, region FROM scripts WHERE occupation IS NOT NULL AND region IS NOT NULL")}
    occs = list(dict.fromkeys([occ, *registry.OEWS_OCCUPATIONS.values()]))
    regs = list(dict.fromkeys([reg, *registry.METROS.values()]))
    pairs = [(occ, r) for r in regs[1:]] + [(o, reg) for o in occs[1:]]  # one thing changes at a time: city, then occupation
    out = []
    for o, r in pairs:
        if (o.lower(), r.lower()) in made or (o, r) == (occ, reg):
            continue
        out.append(f"{o} in {r}")
        if len(out) >= limit:
            break
    return out


def breakout_context(con: sqlite3.Connection, fmt: str, *, ratio: float = 3.0, min_videos: int = 3) -> str | None:
    """The planner's note on our breakouts, with code-checked follow-up questions when the breakout has an occupation
    and a city. A follow-up asks the same question again; it is never a re-titled copy (the repetition checks of the
    packaging step and the reviewer still apply)."""
    hits = breakouts(con, fmt, ratio=ratio, min_videos=min_videos)
    if not hits:
        return None
    lines = []
    for h in hits[:3]:
        lines.append(f"- {h['title'] or h['video_id']}: {int(h['views'])} views at day {h['age_days']} "
                     f"({h['times']:.1f}x the day-{h['age_days']} median of {int(h['median'])})")
        lines += [f"  follow-up not made yet: the same question for {f}" for f in followups(con, h)]
    return ("Our breakout videos (views at least %.0fx our %s median at the same age). Prefer a follow-up that asks the same "
            "question for another occupation, city or year, with a different number, finding and title structure:\n" % (ratio, fmt)
            + "\n".join(lines))


# Champion / challenger view of the running experiments (owner, 2026-12-04). The champion is what the channel does
# when nothing is being tested; the challenger is the arm under test. Code only; it changes no assignment.
# experiment id -> (publications column, champion arm, challenger arms). exp004 rotates equals: its champion is the
# earliest slot, which its stop rule keeps when no slot wins.
ARMS = {
    "exp001-short-style": ("variant", "A", ("B",)),
    "exp002-long-thumbnail": ("thumb_variant", "A", ("B",)),
    "exp004-publish-time": ("publish_slot", "earliest", ("later slots",)),
    "exp005-long-length": ("length_variant", "S", ("L",)),
    "exp007-short-title-bar": ("title_variant", "N", ("T",)),
    "exp008-long-topic-slot": ("topic_slot", "B", ("T",)),
}
CHALLENGER_SHARE = 0.30  # target share of uploads that carry any challenger arm; a guide for starting new tests, not a rule
LIVE = "status IN ('SCHEDULED','PRIVATE','PUBLIC')"


def _challenger(exp_id: str, value: str | None, earliest: str | None) -> bool:
    if value is None:
        return False
    if exp_id == "exp004-publish-time":
        return earliest is not None and value != earliest
    return value in ARMS[exp_id][2]


def champion_board(con: sqlite3.Connection, last: int = 20) -> dict:
    """Per experiment: status (running, queued, decided), champion and challenger. Per format: the share of the last
    `last` uploads that carried at least one challenger arm of a running experiment, against CHALLENGER_SHARE."""
    waiting = set(queued(con))
    exps = []
    for e in EXPERIMENTS:
        r = con.execute("SELECT result FROM experiments WHERE id=?", (e["id"],)).fetchone()
        result = r["result"] if r else None
        status = "decided" if result else "queued" if e["id"] in waiting else "running"
        col, champ, chall = ARMS.get(e["id"], (None, "current", ("under test",)))
        exps.append({"id": e["id"], "status": status, "champion": champ, "challenger": "/".join(chall), "result": result,
                     "tracked": col is not None})
    running = [x["id"] for x in exps if x["status"] == "running" and x["tracked"]]
    slots = [r[0] for r in con.execute(f"SELECT DISTINCT publish_slot FROM publications WHERE publish_slot IS NOT NULL AND {LIVE}")]
    earliest = min(slots) if slots else None
    share = {}
    for fmt in ("short", "long"):
        cols = ", ".join(sorted({ARMS[x][0] for x in running}) or ["NULL"])
        rows = con.execute(f"SELECT {cols} FROM publications WHERE format=? AND {LIVE} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                           (fmt, last)).fetchall() if running else []
        hit = sum(1 for r in rows if any(_challenger(x, r[ARMS[x][0]], earliest) for x in running))
        n = len(rows)
        share[fmt] = {"uploads": n, "with_challenger": hit, "share": round(hit / n, 2) if n else None,
                      "over_target": bool(n) and hit / n > CHALLENGER_SHARE}
    return {"experiments": exps, "share": share, "target": CHALLENGER_SHARE}
