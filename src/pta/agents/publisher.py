"""Publisher (AUTONOMY_PLAN P3-P6): policy gate -> private upload with a scheduled publish time -> record -> reconcile.

Nothing is uploaded unless every gate passes. A video file is uploaded at most once per channel
(`upload_key`), and an upload whose outcome is unknown is never retried automatically.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
from zoneinfo import ZoneInfo

from .. import plan as planmod
from ..adapters import youtube
from ..core import budget, config, db
from ..core.hashing import sha256_bytes, sha256_file
from ..core.log import get_logger
from . import analyst, packager, producer, reviewer

log = get_logger("publisher")
KILL_SWITCH = "publish_enabled"
RECONCILE_WAITS = (0, 5, 15, 30)  # seconds before each read-back; YouTube can lag right after an upload
_sleep = time.sleep
ACTIVE = ("UPLOADING", "SCHEDULED", "PRIVATE", "PUBLIC")  # rows that count against the limits


class Hold(RuntimeError):
    """A gate failed. Nothing was uploaded."""


def load_policy() -> dict:
    return json.loads(config.POLICY_PATH.read_text())


def paused(con: sqlite3.Connection) -> str | None:
    if db.get_setting(con, KILL_SWITCH, "1") != "1":
        return db.get_setting(con, "pause_reason", "paused") or "paused"
    return None


def pause(con: sqlite3.Connection, reason: str) -> None:
    db.set_setting(con, KILL_SWITCH, "0")
    db.set_setting(con, "pause_reason", reason)
    log.warning(f"publishing paused: {reason}")


def resume(con: sqlite3.Connection) -> None:
    db.set_setting(con, KILL_SWITCH, "1")
    db.set_setting(con, "pause_reason", "")
    db.set_setting(con, "consecutive_failures", "0")


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def counts(con: sqlite3.Connection, fmt: str, now: dt.datetime, tz: str, exclude: str | None = None) -> dict:
    """Uploads of this format today and in the last 7 days. `exclude`: a video id whose own uploads are left out."""
    zone = ZoneInfo(tz)
    today = now.astimezone(zone).date()
    rows = con.execute(f"SELECT created_at FROM publications WHERE format=? AND status IN ({','.join('?' * len(ACTIVE))}) "
                       "AND video_id IS NOT ?", (fmt, *ACTIVE, exclude)).fetchall()
    days = [dt.datetime.fromisoformat(r["created_at"]).replace(tzinfo=dt.timezone.utc).astimezone(zone).date() for r in rows]
    return {"day": sum(d == today for d in days), "week": sum((today - d).days < 7 for d in days)}


def gate(video_id: str, con: sqlite3.Connection, policy: dict, now: dt.datetime, env: str) -> dict:
    """All checks that need no network. Returns the upload package metadata."""
    reason = paused(con)
    if reason:
        raise Hold(f"kill switch is on: {reason}")
    if env == "prod" and not policy.get("enabled"):
        raise Hold("auto-publish policy is not approved yet (config/autopublish.json enabled=false)")
    out = producer.latest(video_id)
    rp = out / "review.json"
    if not rp.exists():
        raise Hold("not reviewed")
    review = json.loads(rp.read_text())
    if review["verdict"] != "PASS":
        raise Hold(f"review verdict is {review['verdict']}")
    warns = [c["name"] for c in review["checks"] if c["result"] == "WARN"]
    if env == "prod" and policy.get("require_no_warn") and warns:
        raise Hold("review has warnings: " + ", ".join(warns))
    pkg = packager.package(video_id, con)  # re-checks PASS and that the file is the reviewed file
    meta = json.loads((pkg / "metadata.json").read_text())
    if sha256_file(pkg / "video.mp4") != review["video_sha256"]:
        raise Hold("packaged video differs from the reviewed video")
    plan = json.loads((out / "plan.json").read_text())
    fmt = plan["format"]
    # test uploads are always private, so a corrected render of the same video may replace its earlier upload
    # without using a second slot. In prod a replacement would be a second public video, so it still counts.
    n = counts(con, fmt, now, policy["timezone"], exclude=video_id if env == "test" else None)
    if n["day"] >= policy["per_day"][fmt]:
        raise Hold(f"daily limit reached for {fmt}: {n['day']}/{policy['per_day'][fmt]}")
    if n["week"] >= policy["per_week"][fmt]:
        raise Hold(f"weekly limit reached for {fmt}: {n['week']}/{policy['per_week'][fmt]}")
    from . import legal
    terms = legal.description_terms(meta["description"], json.loads((out / "render_manifest.json").read_text())["datasets"])
    if terms:
        raise Hold("description fails the legal check: " + "; ".join(terms))
    if len(meta["titles"][0]) > 100 or len(meta["description"].encode()) > 5000:
        raise Hold("title or description is over the YouTube length limit")
    return {"meta": meta, "pkg": pkg, "format": fmt, "plan": plan}


def request_body(meta: dict, policy: dict, publish_at: str | None) -> dict:
    status = {"privacyStatus": "private", "selfDeclaredMadeForKids": bool(policy["made_for_kids"]),
              "containsSyntheticMedia": bool(meta["altered_or_synthetic_content"]), "embeddable": True}
    if publish_at:
        status["publishAt"] = publish_at
    return {"snippet": {"title": meta["titles"][0], "description": meta["description"],
                        "tags": [h.lstrip("#") for h in meta["hashtags"]], "categoryId": policy["category_id"],
                        "defaultLanguage": policy["language"], "defaultAudioLanguage": policy["language"]},
            "status": status}


def publish_time(now: dt.datetime, policy: dict, slot: str | None) -> dt.datetime:
    """Earliest allowed public time: `min_delay_hours` after upload, then (with a slot) the next HH:MM in the slot zone."""
    earliest = now + dt.timedelta(hours=policy["min_delay_hours"])
    if not slot:
        return earliest
    local = earliest.astimezone(ZoneInfo(policy["publish_slots"]["timezone"]))
    h, m = map(int, slot.split(":"))
    at = local.replace(hour=h, minute=m, second=0, microsecond=0)
    if at < local:
        at += dt.timedelta(days=1)  # wall-clock day, so the hour stays the same across a clock change
    return at.astimezone(dt.timezone.utc)


def make_uploader(env: str):
    if reason := config.prod_blocked_reason(env):
        raise Hold(reason)
    if env == "dev":
        return youtube.FakeUploader()
    return youtube.YouTube(youtube.Credentials.from_env())


def publish(video_id: str, con: sqlite3.Connection, *, uploader=None, now: dt.datetime | None = None,
            env: str | None = None, dry_run: bool = False, policy: dict | None = None) -> dict:
    env = env or config.APP_ENV
    now = now or _now()
    policy = policy or load_policy()
    g = gate(video_id, con, policy, now, env)
    meta, video = g["meta"], g["pkg"] / "video.mp4"
    uploader = uploader or make_uploader(env)

    try:
        ch = uploader.my_channel()
    except youtube.AuthExpired as e:
        pause(con, "YouTube login expired; owner must run `pta auth youtube` again")
        raise Hold(str(e)) from e
    expected = getattr(getattr(uploader, "creds", None), "channel_id", None) or ch["id"]
    if ch["id"] != expected:
        raise Hold("logged-in channel is not the configured channel; nothing uploaded")

    key = sha256_bytes((meta["video_sha256"] + ch["id"]).encode())
    row = con.execute("SELECT * FROM publications WHERE upload_key=?", (key,)).fetchone()
    if row and row["status"] in ("SCHEDULED", "PRIVATE", "PUBLIC"):
        out = {"status": row["status"], "platform_video_id": row["platform_video_id"], "publish_at": row["publish_at"],
               "duplicate": True}
        if not row["thumb_variant"] and not dry_run:  # an earlier thumbnail attempt failed: try once more
            out["thumbnail"] = _thumbnail(con, uploader, key, row["platform_video_id"], g, video_id)
        if not dry_run:  # the same for a caption track or playlist entry that did not go through
            out.update(_extras(con, uploader, key, row["platform_video_id"], g, video_id, policy))
        return out
    if row and row["status"] == "UNKNOWN":
        raise Hold("an earlier upload of this file has an unknown result; check YouTube Studio, then fix the row by hand")
    # test environment never schedules a public release
    slot = None if env == "test" else analyst.next_publish_slot(con, g["format"], (policy.get("publish_slots") or {}).get("times", []))
    publish_at = None if env == "test" else publish_time(now, policy, slot).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = request_body(meta, policy, publish_at)
    if dry_run:
        return {"status": "DRY_RUN", "channel": ch["title"], "publish_at": publish_at, "title": body["snippet"]["title"],
                "upload_key": key}

    try:
        if row and row["session_uri"]:  # interrupted earlier: continue the same session, never open a second one
            session = row["session_uri"]
        else:
            session = uploader.start_upload(video, body)
            # created_at comes from the same clock the limits are counted on (`now`), not from the database's own clock
            con.execute("INSERT INTO publications(upload_key, video_id, platform, privacy, publish_at, status, format, session_uri, created_at) "
                        "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(upload_key) DO UPDATE SET status='UPLOADING', session_uri=excluded.session_uri, "
                        "publish_at=excluded.publish_at, error=NULL",
                        (key, video_id, uploader.name, "private", publish_at, "UPLOADING", g["format"], session,
                         now.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")))
            con.execute("UPDATE publications SET variant=?, publish_slot=?, length_variant=?, title_variant=? WHERE upload_key=?",
                        (g["plan"].get("style_variant", "A"), slot,
                         g["plan"].get("length_variant", "S") if g["format"] == "long" else None,
                         ("T" if g["plan"].get("title_bar") else "N") if g["format"] == "short" else None, key))
            if g["format"] == "long" and g["plan"].get("topic_slot") in ("T", "B"):
                con.execute("UPDATE publications SET topic_slot=?, trend_id=? WHERE upload_key=?",
                            (g["plan"]["topic_slot"], g["plan"].get("trend_id"), key))
            con.commit()
            budget.record(con, "youtube", 0.0, units=youtube.INSERT_QUOTA_UNITS, video_id=video_id, note="videos.insert quota units")
        res = uploader.resume_upload(session, video)
    except youtube.UploadUnknown as e:
        _fail(con, key, "UNKNOWN", str(e), policy, video_id, g["format"])
        pause(con, f"upload result unknown for {video_id}")
        raise Hold(str(e)) from e
    except youtube.AuthExpired as e:
        _fail(con, key, "FAILED", "auth expired", policy, video_id, g["format"])
        pause(con, "YouTube login expired; owner must run `pta auth youtube` again")
        raise Hold(str(e)) from e
    except youtube.YouTubeError as e:
        _fail(con, key, "FAILED", str(e), policy, video_id, g["format"])
        raise

    status = "SCHEDULED" if publish_at else "PRIVATE"
    con.execute("UPDATE publications SET platform_video_id=?, status=?, session_uri=NULL, error=NULL WHERE upload_key=?",
                (res["id"], status, key))
    con.commit()
    db.set_setting(con, "consecutive_failures", "0")

    # reconcile: what the platform holds must match what was asked for
    def matches(seen) -> bool:
        return bool(seen and seen["privacy"] == "private" and seen["channel_id"] == ch["id"] and (not publish_at or seen["publish_at"]))

    ok = False
    for wait in RECONCILE_WAITS:  # a read just after the upload can miss the video or its publish time; re-read before pausing
        if wait:
            _sleep(wait)
        if matches(uploader.find_video(res["id"])):
            ok = True
            break
    if not ok:
        pause(con, f"uploaded video {video_id} does not match the request; check YouTube Studio")
        raise Hold("reconciliation failed after upload; publishing paused")
    log.info(f"uploaded {video_id}: {status}, public at {publish_at}", extra={"video_id": video_id})
    return {"status": status, "platform_video_id": res["id"], "publish_at": publish_at, "channel": ch["title"], "duplicate": False,
            "publish_slot": slot, "thumbnail": _thumbnail(con, uploader, key, res["id"], g, video_id),
            **_extras(con, uploader, key, res["id"], g, video_id, policy)}


def next_slot(now: dt.datetime, policy: dict, margin_minutes: int = 30) -> tuple[dt.datetime, str]:
    """The nearest publish slot that is at least `margin_minutes` away: (UTC time, 'HH:MM' in the slot time zone)."""
    cfg = policy["publish_slots"]
    zone = ZoneInfo(cfg["timezone"])
    local = (now + dt.timedelta(minutes=margin_minutes)).astimezone(zone)
    options = []
    for day in (0, 1):
        for t in cfg["times"]:
            h, m = map(int, t.split(":"))
            at = (local + dt.timedelta(days=day)).replace(hour=h, minute=m, second=0, microsecond=0)
            if at >= local:
                options.append((at.astimezone(dt.timezone.utc), t))
    return min(options)


def release(video_id: str, con: sqlite3.Connection, *, uploader=None, now: dt.datetime | None = None, env: str | None = None,
            policy: dict | None = None) -> dict:
    """Owner-approved release of one private upload: schedule it public at the nearest publish slot.
    Only for the exact file the current reviewer passed with the editor pass run: the latest render must be PASS under
    reviewer v6 or later with no editor check skipped, and its hash must be the hash of the upload on record."""
    env = env or config.APP_ENV
    policy = policy or load_policy()
    now = now or _now()
    reason = paused(con)
    if reason:
        raise Hold(f"kill switch: {reason}")
    out = producer.latest(video_id)
    rp = out / "review.json"
    review = json.loads(rp.read_text()) if rp.exists() else {}
    if review.get("verdict") != "PASS" or int(review.get("reviewer_version", "0")) < 6:
        raise Hold(f"latest render is not PASS under reviewer v6 (verdict {review.get('verdict')}, v{review.get('reviewer_version')})")
    names = {name for name, _ in reviewer.EDITOR_CHECKS.values()} | {"caption_sync", "caption_words"}
    unread = [c["name"] for c in review["checks"] if c["name"] in names and c["result"] != "PASS"]
    if unread or names - {c["name"] for c in review["checks"]}:
        raise Hold(f"these checks did not run or did not pass: {sorted(unread) or sorted(names)}")
    uploader = uploader or make_uploader(env)
    ch = uploader.my_channel()
    key = sha256_bytes((review["video_sha256"] + ch["id"]).encode())
    row = con.execute("SELECT * FROM publications WHERE upload_key=?", (key,)).fetchone()
    if not row or not row["platform_video_id"]:
        raise Hold("the reviewed file is not the file on YouTube; upload this render first")
    if row["status"] != "PRIVATE":
        raise Hold(f"upload is {row['status']}, not PRIVATE; nothing changed")
    for other in con.execute("SELECT platform_video_id FROM publications WHERE video_id=? AND platform_video_id IS NOT NULL "
                             "AND upload_key<>? AND status IN ('SCHEDULED','PUBLIC')", (video_id, key)):
        live = uploader.find_video(other["platform_video_id"])
        if live and (live.get("privacy") != "private" or live.get("publish_at")):
            raise Hold(f"an earlier upload of {video_id} ({other['platform_video_id']}) is public or scheduled on YouTube; "
                       "releasing this one would publish the same video twice. Nothing changed")
    at, slot = next_slot(now, policy)
    publish_at = at.strftime("%Y-%m-%dT%H:%M:%SZ")
    seen = uploader.find_video(row["platform_video_id"])
    if not seen:
        raise Hold("the upload is not on YouTube any more; nothing changed")
    if seen.get("privacy") == "private" and seen.get("publish_at"):
        publish_at = seen["publish_at"]  # an earlier attempt already scheduled it: record that, do not move it
        slot = dt.datetime.fromisoformat(publish_at.replace("Z", "+00:00")).astimezone(
            ZoneInfo(policy["publish_slots"]["timezone"])).strftime("%H:%M")
    elif seen.get("privacy") != "private":
        raise Hold(f"the upload is {seen.get('privacy')} on YouTube, not private; nothing changed")
    else:
        got = uploader.schedule_public(row["platform_video_id"], publish_at)
        budget.record(con, "youtube", 0.0, units=youtube.UPDATE_QUOTA_UNITS, video_id=video_id, note="videos.update quota units")
        if got.get("privacy") != "private" or not got.get("publish_at"):
            raise Hold(f"YouTube answered the update without a publish time (privacy {got.get('privacy')}); check the video in Studio")
        publish_at = got["publish_at"]
    con.execute("UPDATE publications SET status='SCHEDULED', publish_at=?, publish_slot=? WHERE upload_key=?", (publish_at, slot, key))
    con.commit()
    log.info(f"released {video_id}: public at {publish_at}", extra={"video_id": video_id})
    return {"status": "SCHEDULED", "platform_video_id": row["platform_video_id"], "publish_at": publish_at, "publish_slot": slot}


def retire_superseded(video_id: str, con: sqlite3.Connection, *, uploader=None, env: str | None = None) -> dict:
    """Delete earlier private uploads of a video once a newer upload of it is on record (owner, 2026-12-01).
    Deleting cannot be undone, so every condition must hold: the upload is ours (on record), it is not the newest
    upload of this video, our record says PRIVATE, and YouTube itself says private with no publish time, on our channel."""
    if reason := config.destructive_blocked_reason():
        raise Hold(reason)  # before anything is read or listed: no deletion path starts without the owner switch
    rows = con.execute("SELECT * FROM publications WHERE video_id=? AND platform_video_id IS NOT NULL AND status IN "
                       "('PRIVATE','SCHEDULED','PUBLIC') ORDER BY created_at DESC, rowid DESC", (video_id,)).fetchall()
    out = {"deleted": [], "kept": []}
    if len(rows) < 2:
        return out
    uploader = uploader or make_uploader(env or config.APP_ENV)
    mine = uploader.my_channel()["id"]
    newest = rows[0]["platform_video_id"]
    if not uploader.find_video(newest):
        raise Hold("the newest upload is not on YouTube; nothing deleted")
    for r in rows[1:]:
        pid = r["platform_video_id"]
        seen = uploader.find_video(pid)
        if seen is None:
            con.execute("UPDATE publications SET status='REMOVED' WHERE upload_key=?", (r["upload_key"],))
        elif (seen.get("privacy") != "private" or seen.get("channel_id") != mine or pid == newest or r["status"] == "PUBLIC"
              or (r["status"] == "SCHEDULED" and seen.get("publish_at"))):
            # A schedule on our record that YouTube still holds is live and is never deleted. One that YouTube shows as
            # private with no publish time was pulled back by hand in Studio (the owner held l005 on 2026-12-02 to have
            # it remade): it is a replaced private upload like any other.
            out["kept"].append(pid)
            log.info(f"kept {pid}: record {r['status']}, YouTube {seen.get('privacy')}, publish time {seen.get('publish_at')}",
                     extra={"video_id": video_id})
        else:
            # Every publish time we set is recorded as SCHEDULED. A publish time on an upload our record calls PRIVATE
            # is left over from an attempt that failed after YouTube took it (jc1nxFda830, 2026-12-01). Left alone, the
            # replaced file would go public next to the new one, so it is deleted like any other replaced private upload.
            if seen.get("publish_at"):
                out.setdefault("orphan_schedule", []).append(pid)
            if reason := config.destructive_blocked_reason():  # again at the side effect itself
                raise Hold(reason)
            uploader.delete_video(pid)
            budget.record(con, "youtube", 0.0, units=youtube.UPDATE_QUOTA_UNITS, video_id=video_id, note="videos.delete quota units")
            con.execute("UPDATE publications SET status='REMOVED' WHERE upload_key=?", (r["upload_key"],))
            out["deleted"].append(pid)
            log.info(f"deleted superseded private upload {pid}", extra={"video_id": video_id})
    con.commit()
    return out


def refresh_description(video_id: str, plan_path, con: sqlite3.Connection, *, uploader=None, env: str | None = None) -> dict:
    """Rewrite the description of a video that is already on YouTube in the current layout (packager.build_description).
    Nothing else about the video changes. Chapters and source lines already in the description are kept as they are:
    the datasets may have been fetched again since, and the video shows the period it was made from."""
    from ..adapters.datasets import store
    row = con.execute("SELECT * FROM publications WHERE video_id=? AND status IN ('PRIVATE','SCHEDULED','PUBLIC') AND platform_video_id "
                      "IS NOT NULL ORDER BY created_at DESC", (video_id,)).fetchone()
    if not row:
        raise Hold(f"no live upload on record for {video_id}")
    uploader = uploader or make_uploader(env or config.APP_ENV)
    pid = row["platform_video_id"]
    snippet = uploader.get_snippet(pid)
    if snippet is None:
        raise Hold(f"{pid} is not on YouTube any more")
    if snippet.get("channelId") != uploader.my_channel()["id"]:
        raise Hold("that video is not on the logged-in channel; nothing changed")
    plan = planmod.resolve(planmod.load_raw(plan_path))
    metas = {d: store.load(d)[1] for d in producer.used_datasets(plan)}
    old = snippet.get("description", "")
    chapters = []
    if "\nChapters\n" in old:
        chapters = old.split("\nChapters\n", 1)[1].split("\n\n", 1)[0].splitlines()
    sources = []
    if "\nSources\n" in old:
        sources = [x for x in old.split("\nSources\n", 1)[1].split("\n\n", 1)[0].splitlines() if x.startswith("- ")]
    new = packager.build_description(plan, {"datasets": {d: {"retrieved": m["retrieved"]} for d, m in metas.items()}}, metas, chapters,
                                     sources)
    if new.strip() == old.strip():
        return {"platform_video_id": pid, "description": "unchanged", "chars": len(new)}
    uploader.update_description(pid, snippet, new)
    budget.record(con, "youtube", 0.0, units=youtube.UPDATE_QUOTA_UNITS, video_id=video_id, note="videos.update quota units")
    con.commit()
    return {"platform_video_id": pid, "description": "updated", "chars": len(new), "chars_before": len(old)}


def playlist_titles(policy: dict, fmt: str, title: str) -> list[str]:
    """Playlists a video belongs in: one for its format, plus the fixed series when its title is in one."""
    cfg = policy.get("playlists") or {}
    series = reviewer.series_of(title)
    return [t for t in (cfg.get(fmt), (cfg.get("series") or {}).get(series) if series else None) if t]


def _extras(con: sqlite3.Connection, uploader, key: str, platform_video_id: str, g: dict, video_id: str, policy: dict) -> dict:
    """Caption track and playlists. Like the thumbnail, a failure here never undoes or blocks the upload; it is
    reported and tried once more on the next run. Each is recorded when done, so nothing is attached twice."""
    row = con.execute("SELECT captions, playlists FROM publications WHERE upload_key=?", (key,)).fetchone()
    out = {}

    def attempt(name: str, column: str, work) -> None:
        if row[column] == "OK":
            return
        try:
            work()
        except youtube.AuthExpired:
            out[name] = "FAILED: auth expired"
        except youtube.YouTubeError as e:
            log.warning(f"{name} not set for {video_id}: {e}", extra={"video_id": video_id})
            out[name] = f"FAILED: {e}"[:200]
        else:
            out[name] = "OK"
            con.execute(f"UPDATE publications SET {column}='OK' WHERE upload_key=?", (key,))
            con.commit()

    def captions() -> None:
        uploader.add_caption(platform_video_id, g["pkg"] / "subs.srt", policy["language"])
        budget.record(con, "youtube", 0.0, units=youtube.CAPTION_QUOTA_UNITS, video_id=video_id, note="captions.insert quota units")

    def playlists() -> None:
        for title in playlist_titles(policy, g["format"], g["meta"]["titles"][0]):
            done = f"playlist_done:{key}:{title}"
            if db.get_setting(con, done, ""):
                continue
            pid = db.get_setting(con, f"playlist_id:{title}", "") or uploader.find_playlist(title)
            if not pid:
                pid = uploader.create_playlist(title)
                budget.record(con, "youtube", 0.0, units=youtube.PLAYLIST_QUOTA_UNITS, video_id=video_id, note="playlists.insert quota units")
            db.set_setting(con, f"playlist_id:{title}", pid)
            uploader.add_to_playlist(pid, platform_video_id)
            db.set_setting(con, done, "1")
            budget.record(con, "youtube", 0.0, units=youtube.PLAYLIST_QUOTA_UNITS, video_id=video_id, note="playlistItems.insert quota units")

    out.update(_chapters(uploader, platform_video_id, g, video_id))
    if policy.get("captions"):
        attempt("captions", "captions", captions)
    if playlist_titles(policy, g["format"], g["meta"]["titles"][0]):
        attempt("playlists", "playlists", playlists)
    return out


def _chapters(uploader, platform_video_id: str, g: dict, video_id: str) -> dict:
    """Read the description back from YouTube and check it against YouTube's chapter conditions (owner, 2026-12-02:
    check by API what nobody looks at). Only for a video packaged with chapters, or a long video, which must have them.
    Reported like the thumbnail: it never undoes or blocks the upload."""
    packaged = packager.chapter_problems(g["meta"].get("description", ""))[1]
    if not packaged and g["format"] != "long":
        return {}
    if not packaged:
        return {"chapters": "FAILED: the long video was packaged without chapters"}
    try:
        sn = uploader.get_snippet(platform_video_id)
    except Exception as e:  # noqa: BLE001
        return {"chapters": f"FAILED: could not read the description back ({type(e).__name__})"}
    if sn is None:
        return {"chapters": "FAILED: video not found"}
    bad, n = packager.chapter_problems(sn.get("description", ""))
    if not bad and n != packaged:
        bad = [f"{n} timestamps on YouTube, {packaged} packaged"]
    if bad:
        log.warning(f"chapters on {platform_video_id}: {'; '.join(bad)}", extra={"video_id": video_id})
    return {"chapters": f"FAILED: {'; '.join(bad)}"[:200] if bad else f"OK ({n})"}


def check_chapters(video_id: str, con: sqlite3.Connection, *, uploader=None, env: str | None = None) -> dict:
    """Read-only check of the newest live upload of a video: does the description YouTube holds meet the chapter
    conditions. Changes nothing on YouTube."""
    row = con.execute("SELECT * FROM publications WHERE video_id=? AND status IN ('PRIVATE','SCHEDULED','PUBLIC') AND platform_video_id "
                      "IS NOT NULL ORDER BY created_at DESC, rowid DESC", (video_id,)).fetchone()
    if not row:
        raise Hold(f"no live upload on record for {video_id}")
    uploader = uploader or make_uploader(env or config.APP_ENV)
    sn = uploader.get_snippet(row["platform_video_id"])
    if sn is None:
        raise Hold("the upload is not on YouTube any more")
    bad, n = packager.chapter_problems(sn.get("description", ""))
    budget.record(con, "youtube", 0.0, units=1, video_id=video_id, note="videos.list quota units")
    stamps = [line.strip() for line in sn.get("description", "").splitlines() if packager.STAMP.match(line.strip())]
    return {"platform_video_id": row["platform_video_id"], "status": row["status"], "chapters": "FAILED" if bad else "OK",
            "count": n, "problems": bad, "timestamps": stamps}


def _thumbnail(con: sqlite3.Connection, uploader, key: str, platform_video_id: str, g: dict, video_id: str) -> str | None:
    """Attach the packaged thumbnail. A failure here never undoes or blocks the upload; it is reported."""
    thumbs = g["meta"].get("thumbnails")
    if not thumbs:
        return None
    variant = analyst.next_thumb_variant(con)
    path = g["pkg"] / thumbs[variant]["file"]
    if sha256_file(path) != thumbs[variant]["sha256"]:
        return "FAILED: thumbnail file changed after packaging"
    try:
        uploader.set_thumbnail(platform_video_id, path)
    except youtube.AuthExpired:
        return "FAILED: auth expired"
    except youtube.YouTubeError as e:
        log.warning(f"thumbnail not set for {video_id}: {e}", extra={"video_id": video_id})
        return f"FAILED: {e}"[:200]
    budget.record(con, "youtube", 0.0, units=youtube.THUMB_QUOTA_UNITS, video_id=video_id, note="thumbnails.set quota units")
    con.execute("UPDATE publications SET thumb_variant=? WHERE upload_key=?", (variant, key))
    con.commit()
    return variant


def _fail(con: sqlite3.Connection, key: str, status: str, error: str, policy: dict, video_id: str, fmt: str) -> None:
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, error) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(upload_key) DO UPDATE SET status=excluded.status, error=excluded.error",
                (key, video_id, "youtube", status, fmt, error[:300]))
    con.commit()
    n = int(db.get_setting(con, "consecutive_failures", "0") or 0) + 1
    db.set_setting(con, "consecutive_failures", str(n))
    if n >= policy["max_consecutive_failures"]:
        pause(con, f"{n} upload failures in a row")
