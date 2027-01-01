"""scripts/longform_upload.py: hand-run upload of one finished long video. Every safety check, with a stand-in uploader (no network)."""
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pta.adapters import youtube

spec = importlib.util.spec_from_file_location("longform_upload", Path(__file__).resolve().parent.parent / "scripts" / "longform_upload.py")
lf = importlib.util.module_from_spec(spec)
sys.modules["longform_upload"] = lf
spec.loader.exec_module(lf)

NOW = dt.datetime(2027, 1, 2, 3, 0, tzinfo=dt.timezone.utc)
AT = "2027-01-04T13:00:00Z"
CH = "UC_dev_fake_channel"


class Stub(youtube.FakeUploader):
    def __init__(self, titles=(), channel=CH):
        super().__init__(channel)
        self.titles, self.thumbs, self.calls = list(titles), [], []

    def _call(self, method, url, **kw):
        self.calls.append((method, url))
        return 200, {}, json.dumps({"items": [{"snippet": {"title": t}} for t in self.titles]}).encode()

    def set_thumbnail(self, video_id, path):
        self.thumbs.append((video_id, Path(path).name))

    def find_video(self, video_id):
        return self.videos.get(video_id)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def inbox(tmp_path):
    video = b"not a real video " * 1000
    parts = [video[:9000], video[9000:]]
    for i, p in enumerate(parts):
        (tmp_path / f"p{i}").write_bytes(p)
    (tmp_path / "desc.txt").write_text("A plain description.\nSources: example.")
    (tmp_path / "thumb.png").write_bytes(b"png-bytes")
    m = {"id": "ep2", "title": "A title", "description_file": "desc.txt", "description_sha256": sha(b"A plain description.\nSources: example."),
         "thumbnail": "thumb.png", "thumbnail_sha256": sha(b"png-bytes"),
         "video_parts": [{"file": f"p{i}", "sha256": sha(p)} for i, p in enumerate(parts)], "video_sha256": sha(video),
         "publish_at": AT, "altered_or_synthetic": False, "made_for_kids": False, "category_id": "27", "language": "en", "tags": []}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    return tmp_path, m, sha(video)


def go(inbox, *, sha_=None, at=AT, execute=True, yt=None, now=NOW, channel=CH):
    base, m, vsha = inbox
    return lf.run(base, sha_ or vsha, at, execute, yt=yt or Stub(), channel_id=channel, now=now)


def test_execute_uploads_private_with_the_approved_time_and_sets_the_thumbnail(inbox):
    yt = Stub()
    out = go(inbox, yt=yt)
    assert out["state"] == "SCHEDULED" and out["thumbnail"] == "OK"
    v = yt.videos[out["video_id"]]
    assert v["privacy"] == "private" and v["publish_at"] == AT
    assert yt.thumbs == [(out["video_id"], "thumb.png")]
    meta = next(iter(yt.sessions.values()))
    assert meta["status"]["selfDeclaredMadeForKids"] is False and meta["status"]["privacyStatus"] == "private"


def test_dry_run_uploads_nothing(inbox):
    yt = Stub()
    out = go(inbox, execute=False, yt=yt)
    assert out["mode"] == "dry-run" and yt.videos == {} and yt.sessions == {}


@pytest.mark.parametrize("kw,why", [
    ({"sha_": "0" * 64}, "approved one"),
    ({"sha_": "xyz"}, "not a sha256"),
    ({"at": "2027-01-04T14:00:00Z"}, "approved one"),
    ({"at": "not a time"}, "approved one"),
])
def test_refuses_when_the_approved_values_do_not_match(inbox, kw, why):
    yt = Stub()
    with pytest.raises(lf.Refused, match=why):
        go(inbox, yt=yt, **kw)
    assert yt.sessions == {}


def _edit(inbox, **changes):
    base, m, vsha = inbox
    m = {**m, **changes}
    (base / "manifest.json").write_text(json.dumps(m))
    return base, m, vsha


def test_refuses_a_time_too_soon_or_too_far(inbox):
    soon = _edit(inbox, publish_at="2027-01-02T03:30:00Z")
    with pytest.raises(lf.Refused, match="1 hour and 14 days"):
        go(soon, at="2027-01-02T03:30:00Z")
    far = _edit(inbox, publish_at="2027-02-04T13:00:00Z")
    with pytest.raises(lf.Refused, match="1 hour and 14 days"):
        go(far, at="2027-02-04T13:00:00Z")


def test_refuses_changed_files(inbox):
    base, _, _ = inbox
    (base / "thumb.png").write_bytes(b"other")
    with pytest.raises(lf.Refused, match="thumbnail changed"):
        go(inbox)
    (base / "thumb.png").write_bytes(b"png-bytes")
    (base / "p1").write_bytes(b"x")
    with pytest.raises(lf.Refused, match="video part changed"):
        go(inbox)


def test_refuses_a_joined_file_that_differs_from_the_approved_hash(inbox):
    base, m, _ = inbox
    wrong = _edit(inbox, video_sha256=sha(b"something else"))
    with pytest.raises(lf.Refused, match="joined video"):
        go(wrong, sha_=sha(b"something else"))


def test_refuses_the_wrong_channel(inbox):
    with pytest.raises(lf.Refused, match="configured one"):
        go(inbox, yt=Stub(channel="UC_other"))


def test_refuses_a_title_that_is_already_uploaded(inbox):
    yt = Stub(titles=["Other", "A title"])
    with pytest.raises(lf.Refused, match="already among"):
        go(inbox, yt=yt)
    assert yt.sessions == {}


def test_reading_the_uploads_playlist_uses_the_channel_id(inbox):
    yt = Stub()
    go(inbox, execute=False, yt=yt)
    assert any(url.endswith("playlistId=UU_dev_fake_channel") for _, url in yt.calls)


@pytest.mark.parametrize("changes,why", [
    ({"made_for_kids": True}, "made_for_kids"),
    ({"title": "x" * 101}, "title"),
    ({"title": "<b>"}, "title"),
    ({"id": "../x"}, "plain id"),
    ({"video_parts": [{"file": "../manifest.json", "sha256": "0" * 64}]}, "outside"),
])
def test_refuses_bad_manifest_values(inbox, changes, why):
    with pytest.raises(lf.Refused, match=why):
        go(_edit(inbox, **changes))


def test_a_lost_upload_session_is_reported_not_retried(inbox):
    class Lost(Stub):
        def resume_upload(self, session_uri, path, offset=None):
            raise youtube.UploadUnknown("gone")
    out = go(inbox, yt=Lost())
    assert out["state"] == "UNKNOWN"


def test_a_failed_thumbnail_keeps_the_upload(inbox):
    class NoThumb(Stub):
        def set_thumbnail(self, video_id, path):
            raise youtube.YouTubeError("custom thumbnails not allowed")
    out = go(inbox, yt=NoThumb())
    assert out["state"] == "SCHEDULED" and out["thumbnail"].startswith("FAILED")


def test_the_script_never_makes_a_video_public(inbox):
    assert "privacyStatus\": \"public\"" not in Path(lf.__file__).read_text() and "'public'" not in Path(lf.__file__).read_text()
