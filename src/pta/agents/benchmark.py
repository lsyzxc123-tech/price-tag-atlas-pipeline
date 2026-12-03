"""Weekly niche benchmark (Trend Researcher, SYSTEM_SPEC 6.1): what the most viewed recent videos on our
topics have in common, as patterns only.

Collected through the official YouTube Data API (search.list + videos.list): public title, channel name,
view count and length. No transcripts, no downloads, no thumbnails. The Claude API turns the list into
abstract title patterns; lines that repeat a collected title or name a channel are dropped by code, and a
plan whose title is close to a collected title is rejected. Rows are deleted after `keep_days`.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re
import sqlite3
import statistics

from ..adapters import claude_api, youtube
from ..core import budget, config, db
from ..core.log import get_logger

log = get_logger("benchmark")
CONFIG_PATH = config.OPS / "config" / "benchmark.json"
LAST, SUMMARY = "benchmark_last", "benchmark_summary"
TITLE_LIMIT = 0.85  # a title this close to a collected one counts as copying
MAX_TOKENS = 2000

def system() -> str:
    return config.prompt("benchmark")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def due(con: sqlite3.Connection, now: dt.datetime, interval_days: int) -> bool:
    last = db.get_setting(con, LAST)
    return not last or (now - dt.datetime.fromisoformat(last)).days >= interval_days


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9$% ]+", " ", title.lower()).strip()


def too_close(title: str, con: sqlite3.Connection) -> str | None:
    """A collected title this one nearly repeats, if any."""
    t = _norm(title)
    for r in con.execute("SELECT title FROM benchmarks"):
        if difflib.SequenceMatcher(None, t, _norm(r["title"])).ratio() >= TITLE_LIMIT:
            return r["title"]
    return None


YOUNG_DAYS = 365


def _young(r: dict, now: dt.datetime) -> bool:
    p = r.get("channel_published_at")
    return bool(p) and (now - dt.datetime.fromisoformat(p.replace("Z", "+00:00"))).days < YOUNG_DAYS


def stats(rows: list[dict], now: dt.datetime | None = None) -> dict:
    """Plain counts over the collected titles. Computed here, not by the model."""
    if not rows:
        return {"videos": 0}
    now = now or dt.datetime.now(dt.timezone.utc)
    young = [r for r in rows if _young(r, now)]
    share = lambda f: round(100 * sum(1 for r in rows if f(r)) / len(rows))  # noqa: E731
    longs = [r["duration_s"] for r in rows if r["duration_s"] > 180]
    return {
        "videos": len(rows),
        "median_views": int(statistics.median(r["views"] for r in rows)),
        "median_title_chars": int(statistics.median(len(r["title"]) for r in rows)),
        "pct_titles_with_a_number": share(lambda r: re.search(r"\d", r["title"])),
        "pct_titles_with_a_dollar_amount": share(lambda r: "$" in r["title"]),
        "pct_titles_that_are_questions": share(lambda r: "?" in r["title"]),
        "pct_3_minutes_or_shorter": share(lambda r: 0 < r["duration_s"] <= 180),
        "median_minutes_of_longer_videos": round(statistics.median(longs) / 60, 1) if longs else None,
        # channels under a year old: can a new channel get in here at all? (None when channel ages were not read)
        "channels_under_1y": len({r["channel_id"] for r in young}) if any(r.get("channel_published_at") for r in rows) else None,
        "pct_videos_from_channels_under_1y": share(lambda r: _young(r, now)) if any(r.get("channel_published_at") for r in rows) else None,
        "median_views_channels_under_1y": int(statistics.median(r["views"] for r in young)) if young else None,
    }


def clean(patterns: dict, rows: list[dict]) -> dict:
    """Keep only short pattern lines that neither repeat a collected title nor name a channel."""
    titles = [_norm(r["title"]) for r in rows if len(_norm(r["title"])) >= 12]
    channels = [r["channel"].lower() for r in rows if len(r.get("channel") or "") >= 4]
    out = {}
    for key, limit in (("title_patterns", 6), ("opening_promises", 4), ("length_notes", 2), ("gaps", 3)):
        kept = []
        for line in patterns.get(key) or []:
            if not isinstance(line, str):
                continue
            low, n = line.lower(), _norm(line)
            if any(t in n for t in titles) or any(c in low for c in channels):
                continue
            if any(difflib.SequenceMatcher(None, n, t).ratio() >= TITLE_LIMIT for t in titles):
                continue
            kept.append(line.strip()[:160])
        out[key] = kept[:limit]
    return out


def summarize(con: sqlite3.Connection, rows: list[dict], client=None) -> dict | None:
    """One small Claude API call. Returns None when the API is off, over budget, or the reply is unusable."""
    if not rows or (client is None and not claude_api.available()):
        return None
    top = sorted(rows, key=lambda r: -r["views"])[:40]
    listing = "\n".join(f"- {json.dumps(r['title'])} | {r['views']} views | {r['duration_s']} s" for r in top)
    try:
        msg = claude_api.complete(con, system(), [{"role": "user", "content": listing}], max_tokens=MAX_TOKENS, effort="low",
                                  client=client, stage="summary")
        m = re.search(r"\{.*\}", claude_api.text_of(msg), re.S)
        return clean(json.loads(m.group(0)), rows) if m else None
    except (claude_api.Disabled, claude_api.Refused, budget.BudgetExceeded, ValueError) as e:
        log.warning(f"benchmark summary skipped: {e}")
        return None


def run(con: sqlite3.Connection, uploader, now: dt.datetime | None = None, *, client=None, force: bool = False,
        cfg: dict | None = None) -> dict:
    """Collect once per interval. Never raises for a failed query: the daily run must go on."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    if not hasattr(uploader, "search"):
        return {"skipped": "no YouTube API in this environment"}
    if not force and not due(con, now, cfg["interval_days"]):
        return {"skipped": "not due yet"}
    own = getattr(getattr(uploader, "creds", None), "channel_id", None)
    after = (now - dt.timedelta(days=cfg["lookback_days"])).strftime("%Y-%m-%dT%H:%M:%SZ")
    found: dict[str, str] = {}
    errors = []
    queries = cfg["queries"][:cfg["max_queries"]]
    for q in queries:
        budget.record(con, "youtube", 0.0, units=youtube.SEARCH_QUOTA_UNITS, note="search.list quota units (benchmark)")
        try:
            for vid in uploader.search(q, after, cfg["per_query"]):
                found.setdefault(vid, q)
        except youtube.AuthExpired:
            return {"skipped": "YouTube login expired"}
        except youtube.YouTubeError as e:
            errors.append(str(e)[:120])
    rows = []
    ids = list(found)
    for i in range(0, len(ids), 50):
        budget.record(con, "youtube", 0.0, units=youtube.LIST_QUOTA_UNITS, note="videos.list quota units (benchmark)")
        try:
            rows += [r for r in uploader.video_stats(ids[i:i + 50]) if r["channel_id"] != own and r["title"]]
        except youtube.YouTubeError as e:
            errors.append(str(e)[:120])
    # how old each channel is, so videos from channels under a year old can be counted apart (and the tracker can follow them)
    cids = sorted({r["channel_id"] for r in rows if r.get("channel_id")})
    chans: dict[str, dict] = {}
    ch_units = 0
    if hasattr(uploader, "channel_info"):
        for i in range(0, len(cids), 50):
            budget.record(con, "youtube", 0.0, units=youtube.LIST_QUOTA_UNITS, note="channels.list quota units (benchmark)")
            ch_units += youtube.LIST_QUOTA_UNITS
            try:
                chans.update({c["id"]: c for c in uploader.channel_info(cids[i:i + 50])})
            except youtube.YouTubeError as e:
                errors.append(str(e)[:120])
    for r in rows:
        c = chans.get(r.get("channel_id"), {})
        r["channel_published_at"], r["channel_subs"] = c.get("published_at") or None, c.get("subs")
    cutoff = (now - dt.timedelta(days=cfg["keep_days"])).strftime("%Y-%m-%d %H:%M:%S")
    con.execute("DELETE FROM benchmarks WHERE collected_at < ?", (cutoff,))
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    for r in rows:
        con.execute("INSERT OR REPLACE INTO benchmarks(video_id, query, title, channel, views, duration_s, published_at, collected_at, "
                    "channel_id, channel_published_at, channel_subs) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (r["id"], found[r["id"]], r["title"], r["channel"], r["views"], r["duration_s"], r["published_at"], stamp,
                     r.get("channel_id"), r["channel_published_at"], r["channel_subs"]))
    con.commit()
    out = {"queries": len(queries), "videos": len(rows), "quota_units": len(queries) * youtube.SEARCH_QUOTA_UNITS
           + -(-len(ids) // 50) * youtube.LIST_QUOTA_UNITS + ch_units}
    if errors:
        out["errors"] = errors[:3]
    if not rows:
        return out  # nothing collected: keep the previous summary and try again on the next run
    patterns = summarize(con, rows, client)
    db.set_setting(con, SUMMARY, json.dumps({"date": now.date().isoformat(), "stats": stats(rows, now), "patterns": patterns}))
    db.set_setting(con, LAST, now.isoformat(timespec="seconds"))
    out["summarized"] = patterns is not None
    return out


def planner_context(con: sqlite3.Connection, now: dt.datetime | None = None, max_age_days: int = 30) -> str | None:
    """Text for the Planner: counts and abstract patterns from the latest benchmark, or None when there is none or it is old."""
    raw = db.get_setting(con, SUMMARY)
    if not raw:
        return None
    s = json.loads(raw)
    now = now or dt.datetime.now(dt.timezone.utc)
    if (now.date() - dt.date.fromisoformat(s["date"])).days > max_age_days:
        return None
    lines = [f"Niche benchmark of {s['date']} ({s['stats'].get('videos', 0)} most viewed recent videos on our topics). "
             "Use it to judge what viewers click on. These are patterns: never reuse another video's title, wording or structure "
             "line by line, and never use a pattern our data cannot back.",
             "Counts: " + ", ".join(f"{k}={v}" for k, v in s["stats"].items() if v is not None)]
    for key, label in (("title_patterns", "Title patterns"), ("opening_promises", "What titles promise first"),
                       ("length_notes", "Length"), ("gaps", "Uncovered angles")):
        for line in (s.get("patterns") or {}).get(key, []):
            lines.append(f"- {label}: {line}")
    return "\n".join(lines)
