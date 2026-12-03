"""Competitor tracker (data lab, stage 1): daily public snapshots of a fixed panel of channels and their videos.

Why: the 7/30/90/365-day view curve of a video, a channel's daily subscriber growth and the share of views that come
from old uploads cannot be read from any public page afterwards. They exist only if someone writes them down every day.

What: the official YouTube Data API only (channels.list, playlistItems.list, videos.list, search.list for discovery),
public numbers only: subscriber count (rounded by YouTube), views, likes, comments, title, length, dates. No downloads,
no thumbnails, no transcripts, no Claude API. About 110-210 quota units a day plus ~600 a week for discovery
(10,000 a day are free).

Panel: seed handles from OPS/config/tracker.json, then discovery fills the panel toward a fixed mix of successful,
middling, low-performing and stopped channels, so the numbers are not drawn from survivors only. Channels under a year
old are taken first. Tiers are set by rule from public numbers, never by hand.

Storage: one row per channel per day, and one row per video per age bucket (day 0-7, 14, 21, 30, 45, 60, 90, 120, 180,
270, 365), so a year of curves stays small. Every number in the report carries a label: measured, estimated, assumed
or missing.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import statistics

from ..adapters import youtube
from ..core import budget, config, db
from ..core.log import get_logger

log = get_logger("tracker")
CONFIG_PATH = config.OPS / "config" / "tracker.json"
LAST, LAST_DISCOVER = "tracker_last", "tracker_discover_last"
SHORT_MAX_S = 180  # YouTube does not expose whether a video is a Short; up to 3 minutes counts as one (an estimate)
LABELS = ("measured", "estimated", "assumed", "missing")
DEFAULTS = {
    "seeds": [], "max_channels": 100, "tier_quota": {"success": 30, "mid": 30, "low": 30, "stopped": 10},
    "tier_rules": {"success_subs": 100000, "mid_subs": 10000, "stopped_days": 180, "young_days": 365},
    "track_days": 400, "milestones_days": [0, 1, 2, 3, 4, 5, 6, 7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365],
    "interval_hours": 20,
    "discover": {"interval_days": 7, "max_new": 15, "per_query": 50, "old_before_days": 540, "queries_new": [], "queries_old": []},
}


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG_PATH.exists():
        got = json.loads(CONFIG_PATH.read_text())
        for k, v in got.items():
            cfg[k] = {**cfg[k], **v} if isinstance(cfg.get(k), dict) and isinstance(v, dict) else v
    return cfg


def _ts(s: str | None) -> dt.datetime | None:
    """API times ('...Z') and SQLite times ('YYYY-MM-DD HH:MM:SS', UTC) as aware datetimes."""
    if not s:
        return None
    d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


def bucket(age_days: float, milestones: list[int]) -> int:
    """The largest milestone the age has reached."""
    return max(m for m in milestones if m <= max(age_days, 0))


def tier(subs: int | None, last_upload: dt.datetime | None, now: dt.datetime, rules: dict) -> str:
    if last_upload is None or (now - last_upload).days > rules["stopped_days"]:
        return "stopped"
    if subs is not None and subs >= rules["success_subs"]:
        return "success"
    if subs is not None and subs >= rules["mid_subs"]:
        return "mid"
    return "low"


def _latest_snap(con, cid):
    return con.execute("SELECT subs FROM channel_snaps WHERE channel_id=? ORDER BY day DESC LIMIT 1", (cid,)).fetchone()


def channel_tier(con, row, now, rules) -> str:
    snap = _latest_snap(con, row["channel_id"])
    return tier(snap["subs"] if snap else None, _ts(row["last_upload_at"]), now, rules)


def _add(con, info: dict, source: str, last_upload: str | None) -> None:
    con.execute("INSERT OR IGNORE INTO tracked_channels(channel_id, handle, title, source, published_at, country, uploads, last_upload_at) "
                "VALUES(?,?,?,?,?,?,?,?)", (info["id"], (info.get("handle") or "").lower(), info["title"], source,
                                            info["published_at"], info.get("country", ""), info["uploads"], last_upload))


def _units(con, n: int, what: str) -> None:
    if n:
        budget.record(con, "youtube", 0.0, units=n, note=f"{what} quota units (tracker)")


def resolve_seeds(con, yt, cfg) -> tuple[int, int, list[str]]:
    """Seed handles become tracked channels once. Returns (added, quota units, handles not found)."""
    have = {r["handle"] for r in con.execute("SELECT handle FROM tracked_channels WHERE source='seed'")}
    added = units = 0
    missing = []
    for h in cfg["seeds"]:
        h = h.lower() if h.startswith("@") else "@" + h.lower()
        if h in have:
            continue
        units += 1
        got = yt.channel_info(handle=h)
        if not got:
            missing.append(h)
            continue
        info = {**got[0], "handle": h}
        units += 1
        items = yt.playlist_items(info["uploads"], 1) if info["uploads"] else []
        _add(con, info, "seed", items[0]["published_at"] if items else None)
        added += 1
    return added, units, missing


def discover(con, yt, cfg, now: dt.datetime, own: str | None) -> dict:
    """Weekly: candidates from the benchmark's channels and from searches for new and for old videos; adds the ones whose
    tier is still under its quota, channels under a year old first."""
    d, rules = cfg["discover"], cfg["tier_rules"]
    total = con.execute("SELECT COUNT(*) FROM tracked_channels").fetchone()[0]
    if total >= cfg["max_channels"]:
        return {"added": 0, "units": 0, "full": True}
    units = 0
    cands: set[str] = {r["channel_id"] for r in con.execute("SELECT DISTINCT channel_id FROM benchmarks WHERE channel_id IS NOT NULL")}
    video_ids: list[str] = []
    month = (now - dt.timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    old_before = (now - dt.timedelta(days=d["old_before_days"])).strftime("%Y-%m-%dT%H:%M:%SZ")
    old_after = (now - dt.timedelta(days=d["old_before_days"] + 730)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for q in d["queries_new"]:  # newest uploads: mostly small and new channels, the ones a top list never shows
        units += youtube.SEARCH_QUOTA_UNITS
        try:
            video_ids += yt.search(q, month, d["per_query"], order="date")
        except youtube.YouTubeError as e:
            log.warning(f"discover search failed: {str(e)[:120]}")
    for q in d["queries_old"]:  # uploads 1.5-3.5 years old: finds channels that have since stopped
        units += youtube.SEARCH_QUOTA_UNITS
        try:
            video_ids += yt.search(q, old_after, d["per_query"], order="relevance", published_before=old_before)
        except youtube.YouTubeError as e:
            log.warning(f"discover search failed: {str(e)[:120]}")
    for i in range(0, len(video_ids), 50):
        units += youtube.LIST_QUOTA_UNITS
        cands |= {v["channel_id"] for v in yt.video_stats(video_ids[i:i + 50]) if v.get("channel_id")}
    tracked = {r["channel_id"] for r in con.execute("SELECT channel_id FROM tracked_channels")}
    cands -= tracked | {own}
    infos = []
    ids = sorted(cands)
    for i in range(0, len(ids), 50):
        units += youtube.LIST_QUOTA_UNITS
        infos += [c for c in yt.channel_info(ids[i:i + 50]) if c["subs"] is not None and c["uploads"] and c["videos"] > 0]
    young = lambda c: (now - _ts(c["published_at"])).days < rules["young_days"] if c["published_at"] else False  # noqa: E731
    infos.sort(key=lambda c: (not young(c), c["id"]))
    counts = {t: 0 for t in cfg["tier_quota"]}
    for r in con.execute("SELECT * FROM tracked_channels"):
        t = channel_tier(con, r, now, rules)
        counts[t] = counts.get(t, 0) + 1
    added = 0
    for c in infos:
        if added >= d["max_new"] or total + added >= cfg["max_channels"]:
            break
        units += youtube.LIST_QUOTA_UNITS
        items = yt.playlist_items(c["uploads"], 1)
        last = items[0]["published_at"] if items else None
        t = tier(c["subs"], _ts(last), now, rules)
        if counts.get(t, 0) >= cfg["tier_quota"].get(t, 0):
            continue
        _add(con, c, "discover-young" if young(c) else "discover", last)
        counts[t] = counts.get(t, 0) + 1
        added += 1
    return {"added": added, "units": units, "candidates": len(infos)}


def run(con: sqlite3.Connection, uploader, now: dt.datetime | None = None, *, force: bool = False, cfg: dict | None = None) -> dict:
    """Once a day. Never raises for a failed call: the daily run must go on."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    if not hasattr(uploader, "channel_info"):
        return {"skipped": "no YouTube API in this environment"}
    last = db.get_setting(con, LAST)
    if not force and last and (now - dt.datetime.fromisoformat(last)).total_seconds() < cfg["interval_hours"] * 3600:
        return {"skipped": "not due yet"}
    own = getattr(getattr(uploader, "creds", None), "channel_id", None)
    out: dict = {}
    try:
        added, units, missing = resolve_seeds(con, uploader, cfg)
        out["seeds_added"], out["quota_units"] = added, units
        if missing:
            out["seeds_missing"] = missing[:5]
        dlast = db.get_setting(con, LAST_DISCOVER)
        if force or not dlast or (now - dt.datetime.fromisoformat(dlast)).days >= cfg["discover"]["interval_days"]:
            got = discover(con, uploader, cfg, now, own)
            out["discovered"], out["quota_units"] = got["added"], out["quota_units"] + got["units"]
            db.set_setting(con, LAST_DISCOVER, now.isoformat(timespec="seconds"))
        con.commit()
        out["quota_units"] += snapshot(con, uploader, cfg, now, out)
    except youtube.AuthExpired:
        return {"skipped": "YouTube login expired"}
    except youtube.YouTubeError as e:
        out["error"] = str(e)[:160]
    _units(con, out.get("quota_units", 0), "channels/playlistItems/videos/search")
    con.commit()
    if "error" not in out:
        db.set_setting(con, LAST, now.isoformat(timespec="seconds"))
    return out


def snapshot(con, yt, cfg, now: dt.datetime, out: dict) -> int:
    day, units = now.strftime("%Y-%m-%d"), 0
    chans = list(con.execute("SELECT * FROM tracked_channels"))
    ids = [c["channel_id"] for c in chans]
    for i in range(0, len(ids), 50):
        units += youtube.LIST_QUOTA_UNITS
        for c in yt.channel_info(ids[i:i + 50]):
            con.execute("INSERT OR REPLACE INTO channel_snaps(channel_id, day, subs, views, videos) VALUES(?,?,?,?,?)",
                        (c["id"], day, c["subs"], c["views"], c["videos"]))
            con.execute("UPDATE tracked_channels SET title=?, uploads=COALESCE(NULLIF(?,''), uploads) WHERE channel_id=?",
                        (c["title"], c["uploads"], c["id"]))
    out["channels"] = len(ids)
    horizon = now - dt.timedelta(days=cfg["track_days"])
    known = {r["video_id"] for r in con.execute("SELECT video_id FROM tracked_videos")}
    new: dict[str, str] = {}
    for c in chans:
        if not c["uploads"]:
            continue
        units += youtube.LIST_QUOTA_UNITS
        try:
            items = yt.playlist_items(c["uploads"], 50)
        except youtube.YouTubeError as e:
            log.warning(f"uploads of {c['channel_id']}: {str(e)[:100]}")
            continue
        if items:
            newest = max(x["published_at"] for x in items if x["published_at"]) if any(x["published_at"] for x in items) else None
            if newest:
                con.execute("UPDATE tracked_channels SET last_upload_at=? WHERE channel_id=?", (newest, c["channel_id"]))
        for x in items:
            p = _ts(x["published_at"])
            if x["id"] not in known and p and p >= horizon:
                new[x["id"]] = c["channel_id"]
    ms = cfg["milestones_days"]
    due = []
    for r in con.execute("SELECT v.video_id, v.published_at, (SELECT MAX(bucket) FROM video_snaps s WHERE s.video_id=v.video_id) b "
                         "FROM tracked_videos v"):
        age = (now - _ts(r["published_at"])).total_seconds() / 86400
        if age <= cfg["track_days"] and (r["b"] is None or bucket(age, ms) > r["b"]):
            due.append(r["video_id"])
    todo = list(new) + due
    snaps = 0
    for i in range(0, len(todo), 50):
        units += youtube.LIST_QUOTA_UNITS
        for v in yt.video_stats(todo[i:i + 50]):
            if v["id"] in new:
                con.execute("INSERT OR IGNORE INTO tracked_videos(video_id, channel_id, title, published_at, duration_s) VALUES(?,?,?,?,?)",
                            (v["id"], v["channel_id"] or new[v["id"]], v["title"], v["published_at"], v["duration_s"]))
            age_h = (now - _ts(v["published_at"])).total_seconds() / 3600
            con.execute("INSERT OR IGNORE INTO video_snaps(video_id, bucket, age_hours, views, likes, comments) VALUES(?,?,?,?,?,?)",
                        (v["id"], bucket(age_h / 24, ms), int(age_h), v["views"], v.get("likes"), v.get("comments")))
            snaps += 1
    out["new_videos"], out["video_snaps"] = len(new), snaps
    return units


# ---------------------------------------------------------------- report (no API calls)
def _m(values, label="measured"):
    values = [x for x in values if x is not None]
    if not values:
        return {"value": None, "n": 0, "label": "missing"}
    return {"value": round(statistics.median(values), 3), "n": len(values), "label": label}


def _tol(m: int) -> float:
    """How far past a milestone (hours) a snapshot may be taken and still count as that day's value."""
    return max(36.0, 0.1 * m * 24)


def at_milestone(con, m: int) -> dict[str, int]:
    return {r["video_id"]: r["views"] for r in con.execute(
        "SELECT video_id, views FROM video_snaps WHERE bucket=? AND age_hours <= ?", (m, m * 24 + _tol(m)))}


DIST = [(0, 1000), (1000, 10000), (10000, 50000), (50000, 100000), (100000, 1000000), (1000000, None)]


def report(con: sqlite3.Connection, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """Plain numbers over the panel. Every value says whether it is measured, estimated, assumed or missing."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    rules = cfg["tier_rules"]
    chans = {r["channel_id"]: dict(r) for r in con.execute("SELECT * FROM tracked_channels")}
    for cid, c in chans.items():
        c["tier"] = channel_tier(con, c, now, rules)
    vids = {r["video_id"]: dict(r) for r in con.execute("SELECT * FROM tracked_videos")}
    for v in vids.values():
        v["format"] = "short" if 0 < v["duration_s"] <= SHORT_MAX_S else "long"
    curves = {m: at_milestone(con, m) for m in (1, 7, 30, 90, 365)}
    latest = {r["video_id"]: dict(r) for r in con.execute(
        "SELECT s.* FROM video_snaps s JOIN (SELECT video_id, MAX(bucket) b FROM video_snaps GROUP BY video_id) l "
        "ON s.video_id=l.video_id AND s.bucket=l.b")}

    def group(pred):
        ids = [k for k, v in vids.items() if pred(v)]
        g = {f"views_day_{m}": _m([curves[m][i] for i in ids if i in curves[m]]) for m in curves}
        g["ratio_30_to_7"] = _m([curves[30][i] / curves[7][i] for i in ids if i in curves[30] and curves[7].get(i)])
        g["ratio_90_to_30"] = _m([curves[90][i] / curves[30][i] for i in ids if i in curves[90] and curves[30].get(i)])
        at30 = [curves[30][i] for i in ids if i in curves[30]]
        g["distribution_day_30"] = {"label": "measured" if at30 else "missing", "n": len(at30), "share": {
            f"{lo}-{hi or 'up'}": round(sum(1 for x in at30 if x >= lo and (hi is None or x < hi)) / len(at30), 3) if at30 else None
            for lo, hi in DIST}}
        g["likes_per_1k_views"] = _m([1000 * latest[i]["likes"] / latest[i]["views"] for i in ids
                                      if i in latest and latest[i]["views"] and latest[i]["likes"] is not None])
        g["comments_per_1k_views"] = _m([1000 * latest[i]["comments"] / latest[i]["views"] for i in ids
                                         if i in latest and latest[i]["views"] and latest[i]["comments"] is not None])
        return g

    out = {"date": now.date().isoformat(), "channels": len(chans), "videos": len(vids),
           "note": "short = up to 3 minutes (estimated: YouTube does not expose the format); subscriber counts are rounded by YouTube",
           "tiers": {t: sum(1 for c in chans.values() if c["tier"] == t) for t in cfg["tier_quota"]}, "groups": {}, "channel_rows": []}
    for fmt in ("long", "short"):
        out["groups"][f"all/{fmt}"] = group(lambda v, f=fmt: v["format"] == f)
        for t in cfg["tier_quota"]:
            out["groups"][f"{t}/{fmt}"] = group(lambda v, f=fmt, t=t: v["format"] == f and chans.get(v["channel_id"], {}).get("tier") == t)
    for cid, c in chans.items():
        snaps = list(con.execute("SELECT * FROM channel_snaps WHERE channel_id=? ORDER BY day", (cid,)))
        row = {"channel_id": cid, "tier": c["tier"], "source": c["source"],
               "age_days": (now - _ts(c["published_at"])).days if c["published_at"] else None,
               "subs": snaps[-1]["subs"] if snaps else None}
        win = [s for s in snaps if (now.date() - dt.date.fromisoformat(s["day"])).days <= 28]
        if len(win) >= 2 and (dt.date.fromisoformat(win[-1]["day"]) - dt.date.fromisoformat(win[0]["day"])).days >= 7 \
                and win[-1]["subs"] is not None and win[0]["subs"] is not None:
            days = (dt.date.fromisoformat(win[-1]["day"]) - dt.date.fromisoformat(win[0]["day"])).days
            per_day = (win[-1]["subs"] - win[0]["subs"]) / days
            row["subs_per_day"] = {"value": round(per_day, 1), "label": "measured", "n": days}
            if row["subs"] is not None and row["subs"] < 10000:
                row["days_to_10k"] = {"value": round((10000 - row["subs"]) / per_day) if per_day > 0 else None,
                                      "label": "estimated" if per_day > 0 else "missing"}
            new_views = sum(latest[v]["views"] for v, x in vids.items() if x["channel_id"] == cid and v in latest
                            and _ts(x["published_at"]).date() >= dt.date.fromisoformat(win[0]["day"]))
            gained = win[-1]["views"] - win[0]["views"]
            if gained > 0:
                row["old_upload_view_share"] = {"value": round(max(0.0, 1 - new_views / gained), 3), "label": "estimated"}
        own = sorted((latest[v]["views"] for v, x in vids.items() if x["channel_id"] == cid and v in latest
                      and latest[v]["age_hours"] >= 30 * 24), reverse=True)
        if len(own) >= 10:
            k = max(1, round(len(own) * 0.1))
            row["top10pct_view_share"] = {"value": round(sum(own[:k]) / sum(own), 3) if sum(own) else None, "label": "measured", "n": len(own)}
        out["channel_rows"].append(row)
    young = [r for r in out["channel_rows"] if r["age_days"] is not None and r["age_days"] < rules["young_days"]]
    out["young_channels"] = {"n": len(young), "subs_median": _m([r["subs"] for r in young]),
                             "subs_per_day_median": _m([r.get("subs_per_day", {}).get("value") for r in young])}
    return out


def save_report(con: sqlite3.Connection, now: dt.datetime | None = None) -> str:
    rep = report(con, now)
    path = config.DATA_DIR / "tracker_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    return str(path)
