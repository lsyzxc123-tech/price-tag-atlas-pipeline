"""After the upload: caption track, playlists, and the publish-time rotation (exp004)."""
import datetime as dt
import json
import urllib.parse

import pytest

from pta.adapters import youtube
from pta.agents import analyst, daily, publisher
from test_publish import NOW, POLICY, FakeServer, reviewed, yt  # noqa: F401  (fixture)

EXTRAS = {**POLICY, "captions": True,
          "playlists": {"short": "Price Tag Atlas Shorts", "long": "Long", "series": {"paycheck-vs-rent": "Paycheck vs Rent"}}}
SLOTS = {**POLICY, "per_week": {"short": 7, "long": 1}, "publish_slots": {"timezone": "America/New_York", "times": ["07:00", "12:00", "18:00"]}}


class Server(FakeServer):
    """FakeServer plus captions and playlists."""

    def __init__(self, existing=None, caption_status=200, item_status=200, **kw):
        super().__init__(**kw)
        self.lists = dict(existing or {})
        self.caption_status, self.item_status = caption_status, item_status
        self.captions, self.items, self.created, self.busy = [], [], [], 0

    def __call__(self, method, url, headers, body, timeout):
        if url.startswith(youtube.CAPTION_URL):
            self.calls.append((method, url.split("?")[0]))
            if self.caption_status != 200:
                return self.caption_status, {}, b'{"error": {"errors": [{"reason": "insufficientPermissions"}]}}'
            self.captions.append((headers["Content-Type"], body))
            return 200, {}, b"{}"
        if "/playlistItems" in url:
            self.calls.append((method, url.split("?")[0]))
            if self.busy > 0:
                self.busy -= 1
                return 409, {}, b'{"error": {"errors": [{"reason": "SERVICE_UNAVAILABLE"}]}}'
            if self.item_status != 200:
                return self.item_status, {}, b'{"error": {"errors": [{"reason": "backendError"}]}}'
            s = json.loads(body)["snippet"]
            self.items.append((s["playlistId"], s["resourceId"]["videoId"]))
            return 200, {}, b"{}"
        if "/playlists" in url:
            self.calls.append((method, url.split("?")[0]))
            if method == "GET":
                assert dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))["mine"] == "true"
                return 200, {}, json.dumps({"items": [{"id": i, "snippet": {"title": t}} for t, i in self.lists.items()]}).encode()
            d = json.loads(body)
            assert d["status"]["privacyStatus"] == "public"
            self.lists[d["snippet"]["title"]] = f"PL{len(self.lists) + 1}"
            self.created.append(d["snippet"]["title"])
            return 200, {}, json.dumps({"id": self.lists[d["snippet"]["title"]]}).encode()
        return super().__call__(method, url, headers, body, timeout)


def pub(vid, con, server, **kw):
    return publisher.publish(vid, con, uploader=yt(server), now=kw.pop("now", NOW), env=kw.pop("env", "prod"),
                             policy=kw.pop("policy", EXTRAS), **kw)


def test_login_asks_for_channel_management():
    assert "https://www.googleapis.com/auth/youtube.force-ssl" in youtube.SCOPES


def test_caption_file_and_playlist_follow_the_upload(reviewed, con):
    s = Server()
    out = pub(reviewed, con, s)
    assert out["status"] == "SCHEDULED" and out["captions"] == "OK" and out["playlists"] == "OK"
    ctype, body = s.captions[0]
    assert ctype.startswith("multipart/related; boundary=")
    meta = json.loads(body.split(b"\r\n\r\n")[1].split(b"\r\n--")[0])
    assert meta["snippet"] == {"videoId": "vid123", "language": "en", "name": "", "isDraft": False}
    assert b"-->" in body  # the subtitle file itself
    assert s.created == ["Price Tag Atlas Shorts"] and s.items == [("PL1", "vid123")]
    units = {r["note"]: r["units"] for r in con.execute("SELECT note, units FROM cost_ledger WHERE provider='youtube'")}
    assert units["captions.insert quota units"] == 400 and units["playlistItems.insert quota units"] == 50

    again = pub(reviewed, con, s, now=NOW + dt.timedelta(days=2))  # same file again: nothing is attached twice
    assert again["duplicate"] and "captions" not in again and "playlists" not in again
    assert len(s.captions) == 1 and len(s.items) == 1


def test_busy_playlist_backend_is_retried_in_the_same_run(reviewed, con):
    s = Server()
    s.busy = 2  # YouTube answered 409 SERVICE_UNAVAILABLE on the first real upload (2026-12-01)
    out = pub(reviewed, con, s)
    assert out["playlists"] == "OK" and s.items == [("PL1", "vid123")]


def test_private_upload_deleted_in_studio_is_marked_removed(reviewed, con):
    s = Server()
    pub(reviewed, con, s, env="test")
    assert analyst.collect(con, yt(s), NOW).get("removed") is None
    s.video = None
    assert analyst.collect(con, yt(s), NOW)["removed"] == 1
    assert con.execute("SELECT status FROM publications").fetchone()[0] == "REMOVED"
    assert "removed" not in analyst.collect(con, yt(s), NOW)


def test_existing_playlist_is_reused_and_series_title_adds_its_playlist(reviewed, con):
    s = Server(existing={"Price Tag Atlas Shorts": "PLshorts"})
    assert publisher.playlist_titles(EXTRAS, "short", "Paycheck vs Rent: nurses, New York") == ["Price Tag Atlas Shorts", "Paycheck vs Rent"]
    assert publisher.playlist_titles(EXTRAS, "long", "What $100 buys") == ["Long"]
    assert publisher.playlist_titles(POLICY, "short", "x") == []
    pub(reviewed, con, s)
    assert s.created == [] and s.items == [("PLshorts", "vid123")]


def test_old_login_without_the_permission_keeps_the_upload_and_retries_later(reviewed, con):
    s = Server(caption_status=403, item_status=500)
    out = pub(reviewed, con, s)
    assert out["status"] == "SCHEDULED" and out["captions"].startswith("FAILED") and out["playlists"].startswith("FAILED")
    assert publisher.paused(con) is None
    msg = daily.message([{"result": "OK", "env": "prod", "video_id": reviewed, "steps": [{"step": "publish", **out}]}])
    assert "자막 FAILED" in msg and "재생목록 FAILED" in msg
    s.caption_status = s.item_status = 200
    again = pub(reviewed, con, s, now=NOW + dt.timedelta(days=2))
    assert again["duplicate"] and again["captions"] == "OK" and again["playlists"] == "OK"
    assert s.inserts == 1 and s.created == ["Price Tag Atlas Shorts"]  # one video, one playlist


def test_policy_without_extras_makes_no_extra_calls(reviewed, con):
    s = Server()
    out = pub(reviewed, con, s, policy=POLICY)
    assert "captions" not in out and not s.captions and not s.items


def test_dev_fake_uploader_takes_captions_and_playlists(reviewed, con):
    fake = youtube.FakeUploader()
    out = publisher.publish(reviewed, con, uploader=fake, now=NOW, env="dev", policy=EXTRAS)
    v = fake.videos[out["platform_video_id"]]
    assert v["caption"] == "en" and v["playlists"] == ["PL_fake_1"]


# ---------- publish time
def test_publish_time_is_the_next_slot_after_the_minimum_delay():
    utc = dt.timezone.utc
    now = dt.datetime(2026, 12, 1, 21, 17, tzinfo=utc)  # the daily run: 06:17 KST, 16:17 in New York
    assert publisher.publish_time(now, SLOTS, None) == dt.datetime(2026, 12, 2, 9, 17, tzinfo=utc)
    assert publisher.publish_time(now, SLOTS, "07:00") == dt.datetime(2026, 12, 2, 12, 0, tzinfo=utc)
    assert publisher.publish_time(now, SLOTS, "18:00") == dt.datetime(2026, 12, 2, 23, 0, tzinfo=utc)
    late = dt.datetime(2026, 12, 2, 1, 0, tzinfo=utc)  # earliest is 08:00 in New York: 07:00 has passed, take the next day
    assert publisher.publish_time(late, SLOTS, "07:00") == dt.datetime(2026, 12, 3, 12, 0, tzinfo=utc)
    summer = dt.datetime(2027, 7, 1, 21, 17, tzinfo=utc)  # daylight time: 07:00 in New York is 11:00 UTC
    assert publisher.publish_time(summer, SLOTS, "07:00") == dt.datetime(2027, 7, 2, 11, 0, tzinfo=utc)


def test_slots_rotate_over_shorts_and_stop_when_the_experiment_has_a_result(con):
    analyst.register_experiments(con)
    e = con.execute("SELECT * FROM experiments WHERE id='exp004-publish-time'").fetchone()
    assert e["sample_min"] == 24 and e["stop_rule"]
    times = SLOTS["publish_slots"]["times"]
    got = []
    for i in range(6):
        slot = analyst.next_publish_slot(con, "short", times)
        got.append(slot)
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, publish_slot) VALUES(?,?,?,?,?,?)",
                    (f"k{i}", f"v{i}", "youtube", "SCHEDULED", "short", slot))
    assert got == times * 2
    assert analyst.next_publish_slot(con, "long", times) is None and analyst.next_publish_slot(con, "short", []) is None
    con.execute("UPDATE experiments SET result='18:00 adopted' WHERE id='exp004-publish-time'")
    assert analyst.next_publish_slot(con, "short", times) == "18:00"
    con.execute("UPDATE experiments SET result='no difference' WHERE id='exp004-publish-time'")
    assert analyst.next_publish_slot(con, "short", times) == "07:00"


def test_upload_is_scheduled_at_its_slot_and_the_slot_is_recorded(reviewed, con):
    s = Server()
    out = pub(reviewed, con, s, policy=SLOTS, now=dt.datetime(2026, 12, 1, 21, 17, tzinfo=dt.timezone.utc))
    assert out["publish_slot"] == "07:00" and out["publish_at"] == "2026-12-02T12:00:00Z"
    assert s.meta["status"]["publishAt"] == "2026-12-02T12:00:00Z"
    assert con.execute("SELECT publish_slot FROM publications").fetchone()["publish_slot"] == "07:00"


def test_test_environment_stays_private_with_no_slot(reviewed, con):
    out = pub(reviewed, con, Server(), policy=SLOTS, env="test")
    assert out["status"] == "PRIVATE" and out["publish_at"] is None and out["publish_slot"] is None


def test_shipped_policy_has_the_approved_extras():
    p = publisher.load_policy()
    assert p["captions"] is True and p["publish_slots"]["times"] == ["07:00", "12:00", "18:00"]
    assert p["min_delay_hours"] == 12
