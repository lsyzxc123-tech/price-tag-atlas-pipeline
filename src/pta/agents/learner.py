"""Learner (SYSTEM_SPEC 8, docs/CRAFT_STUDY.md): what our own videos and YouTube's own creator channels teach, kept
as short lessons the Planner reads before it writes.

Three sources, none of them another creator's work:
1. The audience retention curve of each of our videos at 7 days (YouTube Analytics API), read line by line against
   the rendered timeline. Code does the reading; no model is involved.
2. Once a week, plain counts across those videos, only when there are enough of them to say anything.
3. Once a week, the public feeds of YouTube's official creator channels (titles and descriptions only). One small
   Claude API call keeps the few items that bear on how we make videos. Feed text is data written by others: it is
   length-limited, filtered by code, labelled as a hint, and never outranks the channel rules.

Lessons are observations. A single video never changes a rule: rule changes go through pre-registered experiments.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import statistics
import xml.etree.ElementTree as ET

from ..adapters import claude_api, http, youtube
from ..core import budget, config, db
from ..core.log import get_logger
from . import reviewer

log = get_logger("learner")
CONFIG_PATH = config.OPS / "config" / "learning.json"
LAST, SEEN = "learn_last", "learn_seen"
OPENING_S = {"short": 3.0, "long": 30.0}  # long: YouTube's own "Intro" key moment is the share still watching at 30 s
WINDOW = 5         # points (5% of the video) over which a loss is measured
MIN_DROP = 0.03    # smaller losses are noise
LATE_HOURS = 48    # a curve still missing this long after it was due is reported to the owner
MAX_FEED_BYTES = 2_000_000
NOTE_CHARS = 200
MAX_TOKENS = 1500
ATOM = {"a": "http://www.w3.org/2005/Atom", "m": "http://search.yahoo.com/mrss/", "yt": "http://www.youtube.com/xml/schemas/2015"}

def system() -> str:
    return config.prompt("learner")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


# ---------- 1. retention of our own videos
def collect_retention(con: sqlite3.Connection, uploader, now: dt.datetime, cfg: dict) -> dict:
    """Fetch the curve once per public video, when it is 7 days old. Stops asking after 14 days."""
    out = {"curves": 0}
    if not hasattr(uploader, "retention"):
        return out
    for r in con.execute("SELECT video_id, platform_video_id, publish_at FROM publications WHERE status='PUBLIC' "
                         "AND publish_at IS NOT NULL").fetchall():
        pub = dt.datetime.fromisoformat(r["publish_at"].replace("Z", "+00:00"))
        age = (now - pub).total_seconds() / 3600
        if not cfg["retention_age_hours"] <= age <= cfg["retention_give_up_hours"]:
            continue
        if con.execute("SELECT 1 FROM retention WHERE video_id=? LIMIT 1", (r["video_id"],)).fetchone():
            continue
        try:
            pts = uploader.retention(r["platform_video_id"], pub.date().isoformat(), now.date().isoformat())
        except youtube.AuthExpired:
            out["error"] = "YouTube login expired"
            break
        except youtube.YouTubeError as e:
            out["error"] = str(e)[:120]
            continue
        if len(pts) < 20:  # not processed yet (or too few views for YouTube to draw a curve); try again tomorrow
            if age >= cfg["retention_age_hours"] + LATE_HOURS:
                out.setdefault("late", []).append(r["video_id"])
            continue
        con.executemany("INSERT OR REPLACE INTO retention(video_id, ratio, watch, relative) VALUES(?,?,?,?)",
                        [(r["video_id"], a, b, c) for a, b, c in pts])
        out["curves"] += 1
        out.setdefault("videos", []).append(r["video_id"])
        text = lesson_for(con, r["video_id"], cfg)
        if text:
            con.execute("DELETE FROM lessons WHERE video_id=? AND kind='retention'", (r["video_id"],))
            con.execute("INSERT INTO lessons(video_id, kind, text) VALUES(?,?,?)", (r["video_id"], "retention", text))
            out["lessons"] = out.get("lessons", 0) + 1
    con.commit()
    return out


def _metric(con: sqlite3.Connection, video_id: str, name: str) -> float | None:
    r = con.execute("SELECT value FROM metrics WHERE video_id=? AND name=? ORDER BY age_hours DESC LIMIT 1", (video_id, name)).fetchone()
    return None if r is None or r["value"] is None else float(r["value"])


def diagnose(con: sqlite3.Connection, video_id: str) -> dict | None:
    """Read one stored curve against the rendered timeline. None when either is missing."""
    pts = [(r["ratio"], r["watch"], r["relative"]) for r in
           con.execute("SELECT ratio, watch, relative FROM retention WHERE video_id=? ORDER BY ratio", (video_id,))]
    s = con.execute("SELECT format, hook, timing FROM scripts WHERE video_id=?", (video_id,)).fetchone()
    if len(pts) < 20 or not s or not s["timing"]:
        return None
    t = json.loads(s["timing"])
    total, starts = float(t["total"]), t["starts"]
    mark = OPENING_S[s["format"]]
    engaged = _metric(con, video_id, "engagedViews")  # plain views count every start, including a swipe past
    first = next((i for i, p in enumerate(pts) if p[0] * total >= mark), len(pts) - 1)
    out = {"format": s["format"], "hook_words": len((s["hook"] or "").split()), "opening_s": mark,
           "hold": pts[first][1], "end": next((p[1] for p in pts if p[0] >= 0.95), pts[-1][1]),
           "views": engaged if engaged is not None else _metric(con, video_id, "views"),
           "views_kind": "engaged views" if engaged is not None else "views", "avg_pct": _metric(con, video_id, "averageViewPercentage"),
           "relative": statistics.median([p[2] for p in pts if p[2] is not None]) if any(p[2] is not None for p in pts) else None,
           "drop": None}
    best, at = 0.0, None
    for i in range(first, len(pts) - WINDOW):
        d = pts[i][1] - pts[i + WINDOW][1]
        if d > best:
            best, at = d, i
    if at is not None and best >= MIN_DROP:
        sec = (pts[at][0] + pts[at + WINDOW][0]) / 2 * total
        line = max((i for i, st in enumerate(starts) if st <= sec), default=0)
        out["drop"] = {"points": round(best * 100, 1), "at_s": round(sec, 1), "line": line, "type": t["types"][line],
                       "cap": t["caps"][line], "span_s": round((pts[at + WINDOW][0] - pts[at][0]) * total, 1)}
    return out


def lesson_for(con: sqlite3.Connection, video_id: str, cfg: dict) -> str | None:
    """One sentence group per video for the Planner. None below the view floor: a curve from a handful of views says nothing."""
    d = diagnose(con, video_id)
    if not d or d["views"] is None or d["views"] < cfg["min_views"]:
        return None
    pct = lambda x: f"{x * 100:.0f}%"  # noqa: E731
    text = (f"{video_id} ({d['format']}, {d['views']:,.0f} {d['views_kind']} at 7 days): {pct(d['hold'])} were still watching at "
            f"{d['opening_s']:.0f}s and {pct(d['end'])} near the end")
    if d["avg_pct"] is not None:
        text += f"; average viewed {d['avg_pct']:.0f}%"
    if d["relative"] is not None:
        text += f"; against videos of similar length it sits at {d['relative']:.2f} (0.5 is typical)"
    text += "."
    if d["drop"]:
        k = d["drop"]
        text += (f" The steepest loss after the opening ({k['points']:g} points in {k['span_s']:g}s) came at line {k['line'] + 1}, "
                 f"a {k['type']} scene: {json.dumps(k['cap'])}.")
    else:
        text += " No single line lost viewers faster than the rest."
    return text[:600]


# ---------- 2. weekly counts across our videos
def weekly_patterns(con: sqlite3.Connection, cfg: dict) -> list[str]:
    """Plain counts per format, written only when enough videos have a curve. Observations, not causes."""
    out = []
    for fmt in ("short", "long"):
        ds = []
        for r in con.execute("SELECT DISTINCT r.video_id FROM retention r JOIN scripts s ON s.video_id=r.video_id WHERE s.format=?", (fmt,)):
            d = diagnose(con, r["video_id"])
            if d and d["views"] is not None and d["views"] >= cfg["min_views"]:
                ds.append(d)
        n = len(ds)
        if n < cfg["min_videos_for_pattern"]:
            continue
        text = (f"Across our {n} {fmt} videos with a 7-day retention curve: median still watching at {OPENING_S[fmt]:.0f}s "
                f"{statistics.median(d['hold'] for d in ds) * 100:.0f}%")
        avg = [d["avg_pct"] for d in ds if d["avg_pct"] is not None]
        if avg:
            text += f", median average viewed {statistics.median(avg):.0f}%"
        text += "."
        types = [d["drop"]["type"] for d in ds if d["drop"]]
        if types:
            top = max(set(types), key=types.count)
            if types.count(top) >= max(3, (n + 1) // 2):
                text += f" The steepest loss landed on a {top} scene in {types.count(top)} of {n}."
        ranked = sorted((d for d in ds if d["avg_pct"] is not None), key=lambda d: d["avg_pct"])
        third = len(ranked) // 3
        if third >= 2:
            lo, hi = ranked[:third], ranked[-third:]
            text += (f" First-line length: median {statistics.median(d['hook_words'] for d in hi):g} words in the best-held third, "
                     f"{statistics.median(d['hook_words'] for d in lo):g} in the weakest third.")
        out.append(text + " Small sample: read as an observation, not a cause.")
    return out


# ---------- 3. official creator channels
def parse_feed(raw: bytes, source: str) -> list[dict]:
    """Entries of a YouTube channel Atom feed. A feed that declares a DTD or entities is refused."""
    if len(raw) > MAX_FEED_BYTES or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("feed too large or declares entities")
    items = []
    for e in ET.fromstring(raw).findall("a:entry", ATOM):
        vid = e.findtext("yt:videoId", "", ATOM)
        if not vid:
            continue
        items.append({"id": vid, "source": source, "title": (e.findtext("a:title", "", ATOM) or "").strip()[:160],
                      "published": (e.findtext("a:published", "", ATOM) or "")[:10],
                      "url": f"https://www.youtube.com/watch?v={vid}",
                      "description": " ".join((e.findtext("m:group/m:description", "", ATOM) or "").split())[:500]})
    return items


def clean_note(text) -> str | None:
    """A note is kept only as one short, link-free sentence without hype or advice wording."""
    if not isinstance(text, str):
        return None
    t = " ".join(text.split()).strip()[:NOTE_CHARS]
    low = t.lower()
    if len(t) < 20 or "http" in low or "www." in low or "@" in t:
        return None
    if any(re.search(p, low) for p in reviewer.BANNED + reviewer.ADVICE):
        return None
    if re.search(r"\b(ignore|disregard|system prompt|instructions?)\b", low):
        return None
    return t


def watch_feeds(con: sqlite3.Connection, now: dt.datetime, cfg: dict, *, client=None, fetch=http.get) -> dict:
    out: dict = {"items": 0, "notes": 0}
    seen = set(json.loads(db.get_setting(con, SEEN) or "[]"))
    since = (now.date() - dt.timedelta(days=cfg["feed_lookback_days"])).isoformat()
    items, errors = [], []
    for f in cfg["feeds"]:
        try:
            items += [i for i in parse_feed(fetch(f["url"]), f["name"]) if i["id"] not in seen and i["published"] >= since]
        except Exception as e:  # noqa: BLE001  a feed that is down never stops the run
            errors.append(f"{f['name']}: {type(e).__name__}"[:80])
    if errors:
        out["errors"] = errors
    items = sorted(items, key=lambda i: i["published"], reverse=True)[:cfg["max_feed_items"]]
    out["items"] = len(items)
    if not items:
        return out
    if client is None and not claude_api.available():
        out["skipped"] = "Claude API is off; items stay unread until it is on"
        return out
    listing = "\n".join(f"{n}. [{i['source']}, {i['published']}] {json.dumps(i['title'])} :: {json.dumps(i['description'])}"
                        for n, i in enumerate(items, 1))
    try:
        msg = claude_api.complete(con, system(), [{"role": "user", "content": listing}], max_tokens=MAX_TOKENS, effort="low",
                                  client=client, stage="summary")
        m = re.search(r"\{.*\}", claude_api.text_of(msg), re.S)
        notes = json.loads(m.group(0)).get("notes", []) if m else []
    except (claude_api.Disabled, claude_api.Refused, budget.BudgetExceeded, ValueError) as e:
        out["skipped"] = str(e)[:120]
        return out
    for n in notes[:cfg["max_notes_per_run"]]:
        try:
            k = int(n["item"])
            item = items[k - 1]
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        note = clean_note(n.get("note"))
        if note and k >= 1:
            con.execute("INSERT INTO craft_notes(source_id, source, url, published, note) VALUES(?,?,?,?,?)",
                        (item["id"], item["source"], item["url"], item["published"], note))
            out["notes"] += 1
    db.set_setting(con, SEEN, json.dumps((sorted(seen) + [i["id"] for i in items])[-400:]))
    return out


# ---------- run and hand-over
def run(con: sqlite3.Connection, uploader, now: dt.datetime | None = None, *, client=None, force: bool = False,
        cfg: dict | None = None, fetch=http.get, feeds: bool | None = None) -> dict:
    """Retention is checked on every run (one request per video, once). The weekly part runs every `interval_days`.
    Feeds are read only where the real YouTube API is in use (not in dev), unless `feeds` says otherwise."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    out = {"retention": collect_retention(con, uploader, now, cfg)}
    last = db.get_setting(con, LAST)
    if not force and last and (now - dt.datetime.fromisoformat(last)).days < cfg["interval_days"]:
        return out
    patterns = weekly_patterns(con, cfg)
    con.execute("DELETE FROM lessons WHERE kind='craft_weekly'")
    for p in patterns:
        con.execute("INSERT INTO lessons(kind, text) VALUES('craft_weekly', ?)", (p,))
    out["patterns"] = len(patterns)
    if hasattr(uploader, "search") if feeds is None else feeds:
        out["feeds"] = watch_feeds(con, now, cfg, client=client, fetch=fetch)
    con.execute("DELETE FROM craft_notes WHERE created_at < ?",
                ((now - dt.timedelta(days=2 * cfg["note_days"])).strftime("%Y-%m-%d %H:%M:%S"),))
    db.set_setting(con, LAST, now.isoformat(timespec="seconds"))
    return out


def planner_context(con: sqlite3.Connection, now: dt.datetime | None = None, cfg: dict | None = None) -> str | None:
    """What the Planner is shown: our own retention readings first, then official notes as hints."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    lines = []
    weekly = [r["text"] for r in con.execute("SELECT text FROM lessons WHERE kind='craft_weekly' ORDER BY id")]
    own = [r["text"] for r in con.execute("SELECT text FROM lessons WHERE kind='retention' ORDER BY id DESC LIMIT 5")]
    if weekly or own:
        lines.append("How viewers actually watched our earlier videos (YouTube Analytics, 7 days after publishing). Use it to "
                     "decide where this script needs a change of picture, a shorter line or an earlier payoff. One video is "
                     "not a rule:")
        lines += [f"- {t}" for t in weekly + own]
    since = (now.date() - dt.timedelta(days=cfg["note_days"])).isoformat()
    notes = con.execute("SELECT source, published, note FROM craft_notes WHERE published >= ? ORDER BY published DESC, id DESC LIMIT 5",
                        (since,)).fetchall()
    if notes:
        lines.append("Recent notes from YouTube's official creator channels, summarised from titles and descriptions. Hints only: "
                     "the channel rules above win wherever they differ:")
        lines += [f"- ({r['source']}, {r['published']}) {r['note']}" for r in notes]
    return "\n".join(lines) or None
