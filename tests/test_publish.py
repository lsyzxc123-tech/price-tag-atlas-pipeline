import copy
import datetime as dt
import json
import logging
import urllib.parse

import pytest

from pta import plan as planmod
from pta.adapters import youtube
from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import analyst, producer, publisher, reviewer
from pta.core import db, log as logmod, secrets

NOW = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.timezone.utc)
POLICY = {"enabled": True, "timezone": "Asia/Seoul", "per_day": {"short": 1, "long": 1}, "per_week": {"short": 4, "long": 1},
          "min_delay_hours": 12, "require_no_warn": False, "category_id": "27", "language": "en", "made_for_kids": False,
          "max_consecutive_failures": 3}
CREDS = youtube.Credentials("cid", "csecret-value", "1//refresh-token-value-0123456789", "UC_main")


class FakeServer:
    """Stands in for Google: token endpoint, channels, resumable upload, videos.list."""

    def __init__(self, channel="UC_main", fail_puts=0, drop_after=None, grant_ok=True):
        self.channel, self.fail_puts, self.drop_after, self.grant_ok = channel, fail_puts, drop_after, grant_ok
        self.stored = b""
        self.size = None
        self.meta = None
        self.inserts = 0
        self.video = None
        self.calls = []
        self.session_gone = False

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url.split("?")[0]))
        if url == youtube.TOKEN_URL:
            form = dict(urllib.parse.parse_qsl(body.decode()))
            if not self.grant_ok:
                return 400, {}, b'{"error": "invalid_grant"}'
            return 200, {}, json.dumps({"access_token": "ya29.fake-access", "expires_in": 3600,
                                        **({"refresh_token": "1//new-refresh-token-abcdefghij"} if form["grant_type"] == "authorization_code" else {})}).encode()
        assert headers["Authorization"] == "Bearer ya29.fake-access"
        if "/channels" in url:
            return 200, {}, json.dumps({"items": [{"id": self.channel, "snippet": {"title": "Price Tag Atlas"}}]}).encode()
        if url.startswith(youtube.UPLOAD_URL):
            self.inserts += 1
            self.meta, self.size = json.loads(body), int(headers["X-Upload-Content-Length"])
            return 200, {"location": "https://upload.example/session/abc"}, b""
        if url.startswith("https://upload.example/session/"):
            if self.session_gone:
                return 404, {}, b"{}"
            if body:
                if self.fail_puts > 0:
                    self.fail_puts -= 1
                    return 503, {}, b"{}"
                start = int(headers["Content-Range"].split()[1].split("-")[0])
                assert start == len(self.stored)
                if self.drop_after is not None:  # server keeps part of the chunk, then the connection dies
                    self.stored += body[:self.drop_after]
                    self.drop_after = None
                    raise OSError("connection reset")
                self.stored += body
            if len(self.stored) == self.size:
                self.video = {"id": "vid123", "status": {"privacyStatus": self.meta["status"]["privacyStatus"],
                                                         "publishAt": self.meta["status"].get("publishAt"), "uploadStatus": "uploaded"},
                              "snippet": {"channelId": self.channel, "title": self.meta["snippet"]["title"]}}
                return 200, {}, json.dumps(self.video).encode()
            return 308, ({"range": f"bytes=0-{len(self.stored) - 1}"} if self.stored else {}), b""
        if url.startswith(youtube.THUMB_URL):
            self.thumbs = getattr(self, "thumbs", []) + [(urllib.parse.parse_qs(urllib.parse.urlparse(url).query), headers["Content-Type"], body)]
            if getattr(self, "thumb_status", 200) != 200:
                return self.thumb_status, {}, b'{"error": {"errors": [{"reason": "forbidden"}]}}'
            return 200, {}, b"{}"
        if "/search" in url:
            self.searches = getattr(self, "searches", []) + [dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))]
            return 200, {}, json.dumps({"items": [{"id": {"videoId": v}} for v in getattr(self, "search_ids", [])]}).encode()
        if "/videos" in url and "statistics" in url:
            return 200, {}, json.dumps({"items": getattr(self, "stats_items", [])}).encode()
        if "/videos" in url:
            return 200, {}, json.dumps({"items": [self.video] if self.video else []}).encode()
        if url.startswith(youtube.ANALYTICS_URL):
            return 200, {}, json.dumps({"columnHeaders": [{"name": "views"}, {"name": "averageViewPercentage"}], "rows": [[120, 61.5]]}).encode()
        raise AssertionError(url)


def yt(server, chunk=256 * 1024):
    return youtube.YouTube(CREDS, server, chunk=chunk, _sleep=lambda s: None)


@pytest.fixture()
def reviewed(env, con, rendered):
    import shutil
    shutil.copytree(rendered, env / "artifacts")
    return "s001-cpi-100-dollars"


def pub(vid, con, server, **kw):
    return publisher.publish(vid, con, uploader=yt(server), now=kw.pop("now", NOW), env=kw.pop("env", "prod"),
                             policy=kw.pop("policy", POLICY), **kw)


def test_upload_is_private_scheduled_and_recorded(reviewed, con):
    s = FakeServer()
    r = pub(reviewed, con, s)
    assert r["status"] == "SCHEDULED" and r["platform_video_id"] == "vid123" and r["publish_at"] == "2026-12-01T15:00:00Z"
    st = s.meta["status"]
    assert st["privacyStatus"] == "private" and st["publishAt"] == r["publish_at"]
    assert st["selfDeclaredMadeForKids"] is False and st["containsSyntheticMedia"] is False
    assert s.meta["snippet"]["categoryId"] == "27" and "AI-generated narration" in s.meta["snippet"]["description"]
    row = con.execute("SELECT * FROM publications").fetchone()
    assert row["status"] == "SCHEDULED" and row["session_uri"] is None and row["format"] == "short"


def test_same_video_twice_uploads_once(reviewed, con):
    s = FakeServer()
    pub(reviewed, con, s)
    r = pub(reviewed, con, s, now=NOW + dt.timedelta(days=2))
    assert r["duplicate"] and s.inserts == 1


def test_upload_row_is_dated_by_the_run_clock(reviewed, con):
    """The limits count rows by `created_at`. Dated by the database clock instead, tests that move `now` failed on the
    one real day that matched (2026-12-03 KST: 'daily limit reached for short: 1/1')."""
    pub(reviewed, con, FakeServer())
    assert con.execute("SELECT created_at FROM publications").fetchone()[0] == "2026-12-01 03:00:00"


def test_interrupted_upload_resumes_from_server_offset(reviewed, con):
    s = FakeServer(drop_after=1000)
    r = pub(reviewed, con, s)
    assert r["status"] == "SCHEDULED" and s.inserts == 1 and len(s.stored) == s.size


def test_5xx_three_times_fails_then_next_run_continues_same_session(reviewed, con):
    s = FakeServer(fail_puts=3)
    with pytest.raises(youtube.YouTubeError):
        pub(reviewed, con, s)
    assert con.execute("SELECT status FROM publications").fetchone()[0] == "FAILED"
    r = pub(reviewed, con, s)
    assert r["status"] == "SCHEDULED" and s.inserts == 1


def test_expired_session_is_never_reuploaded(reviewed, con):
    s = FakeServer(fail_puts=3)
    with pytest.raises(youtube.YouTubeError):
        pub(reviewed, con, s)
    s.session_gone = True
    with pytest.raises(publisher.Hold, match="expired"):
        pub(reviewed, con, s)
    assert publisher.paused(con)
    publisher.resume(con)
    with pytest.raises(publisher.Hold, match="unknown result"):
        pub(reviewed, con, s)
    assert s.inserts == 1


def test_three_failures_trip_the_kill_switch(reviewed, con):
    for _ in range(3):
        with pytest.raises(youtube.YouTubeError):
            pub(reviewed, con, FakeServer(fail_puts=99))
    assert "3 upload failures" in publisher.paused(con)


@pytest.mark.parametrize("setup, expect", [
    (lambda con: publisher.pause(con, "owner"), "kill switch"),
    (lambda con: con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, created_at) "
                             "VALUES('k','x','youtube','SCHEDULED','short','2026-12-01 01:00:00')"), "daily limit"),
    (lambda con: [con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, created_at) "
                              "VALUES(?,?,'youtube','PUBLIC','short',?)", (f"k{i}", "x", f"2026-11-{26 + i} 01:00:00")) for i in range(4)],
     "weekly limit"),
])
def test_gates_block_before_any_network_call(reviewed, con, setup, expect):
    setup(con)
    s = FakeServer()
    with pytest.raises(publisher.Hold, match=expect):
        pub(reviewed, con, s)
    assert s.calls == []


def test_policy_not_approved_blocks_prod_and_warnings_block(reviewed, con):
    s = FakeServer()
    with pytest.raises(publisher.Hold, match="not approved"):
        pub(reviewed, con, s, policy={**POLICY, "enabled": False})
    out = producer.latest(reviewed) / "review.json"
    r = json.loads(out.read_text())
    r["checks"][3]["result"] = "WARN"
    out.write_text(json.dumps(r))
    with pytest.raises(publisher.Hold, match="warnings"):
        pub(reviewed, con, s, policy={**POLICY, "require_no_warn": True})
    assert s.calls == []


def test_sample_policy_ships_switched_off():
    p = publisher.load_policy()
    assert p["enabled"] is False and p["per_day"]["short"] == 1 and p["per_week"] == {"short": 7, "long": 1} and p["min_delay_hours"] == 12
    assert p["long_weekday"] == 6  # Sunday (KST): the long video, then that day's short


def test_wrong_channel_and_changed_file_block(reviewed, con):
    s = FakeServer(channel="UC_other")
    with pytest.raises(publisher.Hold, match="not the configured channel"):
        pub(reviewed, con, s)
    assert s.inserts == 0
    (producer.latest(reviewed) / "video.mp4").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="changed after review"):
        pub(reviewed, con, FakeServer())


def test_invalid_grant_pauses_and_is_not_retried(reviewed, con):
    s = FakeServer(grant_ok=False)
    with pytest.raises(publisher.Hold, match="pta auth youtube"):
        pub(reviewed, con, s)
    assert s.calls == [("POST", youtube.TOKEN_URL)] and "login expired" in publisher.paused(con)


def test_test_env_never_schedules_and_dev_uses_fake(reviewed, con):
    s = FakeServer()
    r = pub(reviewed, con, s, env="test")
    assert r["status"] == "PRIVATE" and "publishAt" not in s.meta["status"]
    assert isinstance(publisher.make_uploader("dev"), youtube.FakeUploader)


def test_dry_run_uploads_nothing(reviewed, con):
    s = FakeServer()
    assert pub(reviewed, con, s, dry_run=True)["status"] == "DRY_RUN"
    assert s.inserts == 0 and con.execute("SELECT COUNT(*) FROM publications").fetchone()[0] == 0


def test_login_writes_env_and_prints_no_secret(tmp_path, capsys):
    cj = tmp_path / "client.json"
    cj.write_text(json.dumps({"installed": {"client_id": "cid.apps", "client_secret": "GOCSPX-secretsecret"}}))
    envf = tmp_path / ".env"
    envf.write_text("APP_ENV=dev\nYT_CLIENT_ID=\n")
    seen = {}

    def wait(srv, url):
        seen.update(dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query)))
        return "auth-code"
    ch = youtube.login(cj, transport=FakeServer(), wait_for_code=wait, save=lambda d: secrets.write_env(d, envf))
    assert ch == {"id": "UC_main", "title": "Price Tag Atlas"}
    assert seen["access_type"] == "offline" and seen["code_challenge_method"] == "S256" and seen["redirect_uri"].startswith("http://127.0.0.1:")
    text = envf.read_text()
    assert "APP_ENV=dev" in text and "YT_REFRESH_TOKEN=1//new-refresh-token-abcdefghij" in text and "YT_CHANNEL_ID=UC_main" in text
    assert oct(envf.stat().st_mode)[-3:] == "600"
    out = capsys.readouterr()
    assert "GOCSPX" not in out.out + out.err and "1//new" not in out.out + out.err
    with pytest.raises(youtube.YouTubeError, match="Desktop app"):
        (tmp_path / "web.json").write_text('{"web": {}}')
        youtube.read_client_json(tmp_path / "web.json")


def test_tokens_are_masked_in_logs(monkeypatch):
    monkeypatch.setenv("YT_REFRESH_TOKEN", "1//refresh-token-value-0123456789")
    monkeypatch.setenv("YT_CLIENT_SECRET", "GOCSPX-secretsecret")
    rec = logging.LogRecord("pta", logging.INFO, "", 0, "tok 1//refresh-token-value-0123456789 GOCSPX-secretsecret Bearer ya29.abcdefghijkl", None, None)
    line = logmod._JsonFormatter().format(rec)
    assert "refresh-token" not in line and "GOCSPX" not in line and "ya29" not in line


def test_error_text_never_carries_the_session_or_token(reviewed, con):
    s = FakeServer(fail_puts=99)
    with pytest.raises(youtube.YouTubeError) as e:
        pub(reviewed, con, s)
    row = con.execute("SELECT error FROM publications").fetchone()[0]
    for text in (str(e.value), row):
        assert "upload.example" not in text and "ya29" not in text


def test_metrics_collected_once_per_age(reviewed, con):
    s = FakeServer()
    pub(reviewed, con, s)
    s.video["status"]["privacyStatus"] = "public"
    later = NOW + dt.timedelta(hours=12 + 50)
    first = analyst.collect(con, yt(s), later)
    assert first["went_public"] == 1 and first["snapshots"] == 1 and first["public"] == [[reviewed, s.video["id"]]]
    again = analyst.collect(con, yt(s), later)  # same age: not a new snapshot, but the open 48h window is re-read
    assert again["snapshots"] == 0 and again["went_public"] == 0 and again["refreshed"] == 1
    rows = {r["name"]: (r["age_hours"], r["value"]) for r in con.execute("SELECT * FROM metrics WHERE age_hours>0")}
    assert rows == {"views": (48, 120.0), "averageViewPercentage": (48, 61.5)}
    # once the window has settled (48h + 96h) it is frozen: no re-read
    settled = analyst.collect(con, yt(s), NOW + dt.timedelta(hours=12 + 48 + 100))
    assert settled.get("refreshed", 0) == 0
    # a closed window is re-read once into `views_settled`; the frozen `views` row is left as it was
    assert settled["settled"] == 1
    got = {r["name"]: r["value"] for r in con.execute("SELECT name, value FROM metrics WHERE age_hours=48")}
    assert got["views_settled"] == 120.0 and got["views"] == 120.0
    assert analyst.collect(con, yt(s), NOW + dt.timedelta(hours=12 + 48 + 101)).get("settled", 0) == 0


def test_settings_migration_on_old_database(tmp_path):
    import sqlite3
    p = tmp_path / "old.sqlite"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE publications(upload_key TEXT PRIMARY KEY, video_id TEXT NOT NULL, platform TEXT NOT NULL, "
              "platform_video_id TEXT, privacy TEXT, publish_at TEXT, status TEXT NOT NULL, created_at TEXT)")
    c.commit(); c.close()
    con = db.connect(p)
    assert {"format", "session_uri", "error"} <= {r["name"] for r in con.execute("PRAGMA table_info(publications)")}


def test_corrected_render_may_replace_its_own_private_upload_in_test_only(reviewed, con):
    """A fixed re-render of today's video is a different file (new upload key). In test it is private and may go up;
    in prod it would be a second public video, so the daily limit still stops it."""
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, created_at) "
                "VALUES('old',?,'youtube','PRIVATE','short','2026-12-01 01:00:00')", (reviewed,))
    with pytest.raises(publisher.Hold, match="daily limit"):
        pub(reviewed, con, FakeServer(), env="prod")
    assert pub(reviewed, con, FakeServer(), env="test")["status"] == "PRIVATE"


def _lagging(server, misses):
    up, waits = yt(server), []
    real = up.find_video

    def find(video_id):
        seen = real(video_id)
        if misses[0] > 0:
            misses[0] -= 1
            return {**seen, "publish_at": None} if seen else None
        return seen

    up.find_video = find
    return up, waits


def test_read_lag_after_upload_is_reread_before_pausing(reviewed, con, monkeypatch):
    up, waits = _lagging(FakeServer(), [2])
    monkeypatch.setattr(publisher, "_sleep", waits.append)
    r = publisher.publish(reviewed, con, uploader=up, now=NOW, env="prod", policy=POLICY)
    assert r["status"] == "SCHEDULED" and waits == [5, 15] and publisher.paused(con) is None


def test_publish_time_never_seen_still_pauses(reviewed, con, monkeypatch):
    up, waits = _lagging(FakeServer(), [99])
    monkeypatch.setattr(publisher, "_sleep", waits.append)
    with pytest.raises(publisher.Hold, match="reconciliation"):
        publisher.publish(reviewed, con, uploader=up, now=NOW, env="prod", policy=POLICY)
    assert waits == [5, 15, 30] and publisher.paused(con)
