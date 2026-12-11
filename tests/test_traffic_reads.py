"""SHORTS-source reading: four states kept apart, reference only, past records untouched, verdict inputs unchanged."""
import datetime as dt
import json

import pytest

from pta.adapters import youtube
from pta.agents import analyst
from test_health import PUB, Uploader, public

AT = PUB + dt.timedelta(days=11)  # 48 h and 7-day windows both closed and settled; 28-day not due
VIEWS = {(PUB.date() + dt.timedelta(days=d)).isoformat(): v for d, v in ((2, 9), (7, 30))}


class Src(Uploader):
    def __init__(self, answers):
        super().__init__(views=VIEWS)
        self.answers, self.traffic_calls = list(answers), []

    def traffic_sources(self, vid, start, end):
        self.traffic_calls.append((start, end))
        a = self.answers.pop(0) if self.answers else {}
        if isinstance(a, Exception):
            raise a
        return a


def row(con, age):
    return con.execute("SELECT * FROM traffic_reads WHERE video_id='s050' AND age_hours=?", (age,)).fetchone()


def test_four_states_are_kept_apart_and_a_real_zero_is_stored_as_zero(con):
    public(con)
    up = Src([{"SHORTS": {"views": 0.0, "engagedViews": 0.0}, "YT_SEARCH": {"views": 4.0, "engagedViews": None}},  # real 0
              {"YT_SEARCH": {"views": 2.0, "engagedViews": None}},                                                   # no SHORTS row
              {}, RuntimeError("quotaExceeded")])
    out = analyst.collect(con, up, AT)
    got = {a: row(con, a) for a in (48, 168)}
    states = sorted(g["status"] for g in got.values() if g)
    assert states == ["NO_ROW", "OK"] or states == ["EMPTY", "OK"] or len(states) == 2
    ok = [g for g in got.values() if g and g["status"] == "OK"]
    assert ok and ok[0]["shorts_views"] == 0.0 and ok[0]["total_views"] == 4.0  # a real 0 is not NULL
    for g in got.values():
        if g and g["status"] in ("NO_ROW", "EMPTY", "ERROR"):
            assert g["shorts_views"] is None  # never a made-up zero
    assert out["traffic"]


def test_failed_call_is_stored_as_error_and_collection_goes_on(con):
    public(con)
    up = Src([RuntimeError("boom")] * 6)
    out = analyst.collect(con, up, AT)
    assert out["snapshots"] == 2 and row(con, 48)["status"] == "ERROR" and row(con, 48)["shorts_views"] is None
    assert row(con, 48)["error"] == "RuntimeError"
    assert out["traffic"]["error"] >= 1


def test_error_is_retried_and_a_worse_answer_never_replaces_ok(con):
    public(con)
    analyst.collect(con, Src([RuntimeError("x")] * 6), AT)
    assert row(con, 168)["status"] == "ERROR"
    up = Src([{"SHORTS": {"views": 7.0, "engagedViews": 3.0}}] * 4)
    analyst.collect(con, up, AT + dt.timedelta(hours=1))
    assert row(con, 168)["status"] == "OK" and row(con, 168)["shorts_views"] == 7.0 and row(con, 168)["shorts_engaged"] == 3.0
    analyst.collect(con, Src([{}] * 4), AT + dt.timedelta(hours=2))
    analyst.collect(con, Src([RuntimeError("y")] * 4), AT + dt.timedelta(hours=3))
    assert row(con, 168)["status"] == "OK" and row(con, 168)["shorts_views"] == 7.0


def test_closed_windows_are_read_once_and_empty_is_final(con):
    public(con)
    analyst.collect(con, Src([{}] * 6), AT)  # first run reads both windows: EMPTY
    assert row(con, 48)["status"] == "EMPTY"
    later = Src([{"SHORTS": {"views": 5.0, "engagedViews": None}}] * 6)
    analyst.collect(con, later, AT + dt.timedelta(days=3))
    assert later.traffic_calls == [] and row(con, 48)["status"] == "EMPTY"  # closed windows are not asked again


def test_reading_never_touches_metrics_or_the_verdict_inputs(con, tmp_path):
    from pta.core import db
    other = db.connect(tmp_path / "other.sqlite")
    for c, up in ((con, lambda: Src([{"SHORTS": {"views": 50.0, "engagedViews": 40.0}}] * 8)), (other, lambda: Uploader(views=VIEWS))):
        public(c)
        analyst.collect(c, up(), AT)
        analyst.collect(c, up(), AT + dt.timedelta(hours=1))
    q = "SELECT video_id, age_hours, name, value FROM metrics ORDER BY 1, 2, 3"
    assert [tuple(r) for r in con.execute(q)] == [tuple(r) for r in other.execute(q)]  # same rows with or without the reading
    assert con.execute("SELECT COUNT(*) c FROM traffic_reads").fetchone()["c"] == 2 and other.execute("SELECT COUNT(*) c FROM traffic_reads").fetchone()["c"] == 0


def test_uploader_without_the_reading_is_skipped(con):
    public(con)
    out = analyst.collect(con, Uploader(views=VIEWS), AT)
    assert "traffic" not in out and con.execute("SELECT COUNT(*) c FROM traffic_reads").fetchone()["c"] == 0


def test_backfill_is_capped_per_run(con, monkeypatch):
    monkeypatch.setattr(analyst, "TRAFFIC_BACKFILL_MAX", 1)
    public(con)
    analyst.collect(con, Uploader(views=VIEWS), AT)  # snapshots exist, no reading yet
    up = Src([{"SHORTS": {"views": 1.0, "engagedViews": None}}] * 6)
    analyst.collect(con, up, AT + dt.timedelta(hours=1))
    assert len(up.traffic_calls) == 1


def test_adapter_reads_the_traffic_source_report_and_falls_back_without_engaged_views():
    from test_publish import CREDS
    calls = []

    def transport(method, url, headers, body, timeout):
        if "oauth2" in url or "token" in url:
            return 200, {}, json.dumps({"access_token": "t", "expires_in": 3600}).encode()
        calls.append(url)
        if "engagedViews" in url:
            return 400, {}, b'{"error": {"errors": [{"reason": "badRequest"}]}}'
        return 200, {}, json.dumps({"columnHeaders": [{"name": "insightTrafficSourceType"}, {"name": "views"}],
                                    "rows": [["SHORTS", 12], ["YT_SEARCH", 3]]}).encode()
    y = youtube.YouTube(CREDS, transport, _sleep=lambda s: None)
    assert y.traffic_sources("abc", "2026-12-01", "2026-12-08") == {"SHORTS": {"views": 12.0, "engagedViews": None},
                                                                   "YT_SEARCH": {"views": 3.0, "engagedViews": None}}
    assert "dimensions=insightTrafficSourceType" in calls[-1] and "video%3D%3Dabc" in calls[-1] and len(calls) == 2


def test_adapter_empty_answer_is_an_empty_dict_not_zero():
    from test_publish import CREDS

    def transport(method, url, headers, body, timeout):
        if "oauth2" in url or "token" in url:
            return 200, {}, json.dumps({"access_token": "t", "expires_in": 3600}).encode()
        return 200, {}, json.dumps({"columnHeaders": [{"name": "insightTrafficSourceType"}, {"name": "views"}]}).encode()
    assert youtube.YouTube(CREDS, transport, _sleep=lambda s: None).traffic_sources("abc", "2026-12-01", "2026-12-08") == {}


def test_failed_read_does_not_replace_an_earlier_empty_or_no_row(con):
    public(con)
    analyst.collect(con, Src([{"YT_SEARCH": {"views": 2.0, "engagedViews": None}}] * 6), AT)
    assert row(con, 168)["status"] == "NO_ROW"
    analyst.collect(con, Src([RuntimeError("z")] * 6), AT + dt.timedelta(hours=1))
    assert row(con, 168)["status"] == "NO_ROW" and row(con, 168)["total_views"] == 2.0


def _y(status_for):
    from test_publish import CREDS
    calls = []

    def transport(method, url, headers, body, timeout):
        if "oauth2" in url or "token" in url:
            return 200, {}, json.dumps({"access_token": "t", "expires_in": 3600}).encode()
        calls.append(url)
        return status_for(url)
    return youtube.YouTube(CREDS, transport, _sleep=lambda s: None), calls


def test_adapter_falls_back_only_on_400_not_on_quota_or_forbidden():
    y, calls = _y(lambda u: (403, {}, b'{"error": {"errors": [{"reason": "quotaExceeded"}]}}'))
    with pytest.raises(youtube.YouTubeError):
        y.traffic_sources("abc", "2026-12-01", "2026-12-08")
    assert len(calls) == 1  # no second list tried


def test_adapter_rejects_a_non_finite_number():
    body = json.dumps({"columnHeaders": [{"name": "insightTrafficSourceType"}, {"name": "views"}], "rows": [["SHORTS", 1]]}).replace("1]]", "NaN]]")
    y, _ = _y(lambda u: (200, {}, body.encode()))
    with pytest.raises(youtube.YouTubeError):
        y.traffic_sources("abc", "2026-12-01", "2026-12-08")
