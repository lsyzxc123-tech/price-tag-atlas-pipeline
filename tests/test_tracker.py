"""Competitor tracker: daily public snapshots, age buckets, tier quotas, labelled report; and the benchmark's young-channel counts."""
import datetime as dt
import json
import urllib.parse

from pta.adapters import youtube
from pta.agents import benchmark, tracker

NOW = dt.datetime(2026, 12, 3, 3, 0, tzinfo=dt.timezone.utc)
CREDS = youtube.Credentials("cid", "csecret-value", "1//refresh-token-value-0123456789", "UC_main")


def iso(d: dt.datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


class Panel:
    """Google stand-in: channels (by id or handle), uploads playlists, videos with views that grow with age, search."""

    def __init__(self):
        self.now = NOW
        self.channels = {}  # id -> dict(handle, subs, created, uploads=[(vid, published)])
        self.views = {}  # vid -> function(age_days) -> views
        self.search_ids = []
        self.calls = []

    def add(self, cid, handle, subs, created_days_ago, uploads):
        self.channels[cid] = {"handle": handle, "subs": subs, "created": NOW - dt.timedelta(days=created_days_ago), "uploads": uploads}

    def pub(self, vid):
        for c in self.channels.values():
            for v, p in c["uploads"]:
                if v == vid:
                    return p
        return NOW - dt.timedelta(days=1)

    def __call__(self, method, url, headers, body, timeout):
        path = url.split("?")[0]
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        self.calls.append((path.rsplit("/", 1)[-1], q))
        if url == youtube.TOKEN_URL:
            return 200, {}, json.dumps({"access_token": "ya29.fake-access", "expires_in": 3600}).encode()
        if path.endswith("/channels"):
            if "forHandle" in q:
                ids = [k for k, c in self.channels.items() if c["handle"] == q["forHandle"].lower()]
            else:
                ids = [i for i in q["id"].split(",") if i in self.channels]
            items = [{"id": i, "snippet": {"title": f"Channel {i}", "customUrl": self.channels[i]["handle"],
                                           "publishedAt": iso(self.channels[i]["created"])},
                      "statistics": {"subscriberCount": str(self.channels[i]["subs"]), "viewCount": str(1000 * self.channels[i]["subs"]),
                                     "videoCount": str(len(self.channels[i]["uploads"]))},
                      "contentDetails": {"relatedPlaylists": {"uploads": "UU" + i}}} for i in ids]
            return 200, {}, json.dumps({"items": items}).encode()
        if path.endswith("/playlistItems"):
            ups = sorted(self.channels[q["playlistId"][2:]]["uploads"], key=lambda x: x[1], reverse=True)[:int(q["maxResults"])]
            return 200, {}, json.dumps({"items": [{"contentDetails": {"videoId": v, "videoPublishedAt": iso(p)}} for v, p in ups]}).encode()
        if path.endswith("/videos"):
            items = []
            for v in q["id"].split(","):
                p = self.pub(v)
                cid = next((k for k, c in self.channels.items() if any(x == v for x, _ in c["uploads"])), "UC_other")
                age = (self.now - p).total_seconds() / 86400
                items.append({"id": v, "snippet": {"title": f"Title {v}", "channelTitle": "x", "channelId": cid, "publishedAt": iso(p)},
                              "statistics": {"viewCount": str(int(self.views.get(v, lambda a: 100 * a)(age))), "likeCount": "10", "commentCount": "2"},
                              "contentDetails": {"duration": "PT45S" if v.startswith("s") else "PT12M"}})
            return 200, {}, json.dumps({"items": items}).encode()
        if path.endswith("/search"):
            return 200, {}, json.dumps({"items": [{"id": {"videoId": v}} for v in self.search_ids]}).encode()
        raise AssertionError(url)


def yt(server):
    return youtube.YouTube(CREDS, server, _sleep=lambda s: None)


CFG = {**tracker.DEFAULTS, "seeds": ["@big", "@Young"], "interval_hours": 20,
       "discover": {**tracker.DEFAULTS["discover"], "queries_new": ["cost of living"], "queries_old": ["rent by city"], "max_new": 5}}


def panel():
    s = Panel()
    d = lambda n: NOW - dt.timedelta(days=n)  # noqa: E731
    s.add("UC_big", "@big", 500000, 3000, [("L1", d(3)), ("L2", d(40)), ("L3", d(800))])
    s.add("UC_young", "@young", 2000, 60, [("L4", d(10)), ("s1", d(2))])
    s.add("UC_quiet", "@quiet", 50000, 2000, [("L5", d(400))])  # last upload over 180 days ago: stopped
    s.add("UC_new", "@new", 300, 30, [("L6", d(5))])
    return s


def test_tier_rules():
    r = tracker.DEFAULTS["tier_rules"]
    assert tracker.tier(500000, NOW - dt.timedelta(days=3), NOW, r) == "success"
    assert tracker.tier(50000, NOW - dt.timedelta(days=3), NOW, r) == "mid"
    assert tracker.tier(900, NOW - dt.timedelta(days=3), NOW, r) == "low"
    assert tracker.tier(900000, NOW - dt.timedelta(days=200), NOW, r) == "stopped"
    assert tracker.tier(900, None, NOW, r) == "stopped"
    ms = tracker.DEFAULTS["milestones_days"]
    assert [tracker.bucket(a, ms) for a in (0.2, 6.9, 7.0, 29, 31, 400)] == [0, 6, 7, 21, 30, 365]


def test_daily_snapshots_seeds_discovery_and_buckets(con):
    s = panel()
    s.search_ids = ["L5", "L6"]
    r = tracker.run(con, yt(s), NOW, cfg=CFG)
    assert r["seeds_added"] == 2 and r["discovered"] == 2 and r["channels"] == 4
    assert {x["source"] for x in con.execute("SELECT source FROM tracked_channels")} == {"seed", "discover", "discover-young"}
    # the 800-day-old upload is outside the 400-day window; everything else is followed
    assert {x["video_id"] for x in con.execute("SELECT video_id FROM tracked_videos")} == {"L1", "L2", "L4", "s1", "L5", "L6"}
    b = {x["video_id"]: x["bucket"] for x in con.execute("SELECT video_id, bucket FROM video_snaps")}
    assert b == {"L1": 3, "L2": 30, "L4": 7, "s1": 2, "L5": 365, "L6": 5}
    units = con.execute("SELECT SUM(units) FROM cost_ledger WHERE note LIKE '%tracker%'").fetchone()[0]
    assert units == r["quota_units"] < 600  # two searches are most of it; free quota is 10,000 a day
    assert tracker.run(con, yt(s), NOW + dt.timedelta(hours=5), cfg=CFG) == {"skipped": "not due yet"}

    # four days later: one new channel snapshot per channel, and only videos that crossed a milestone get a new row
    s.now = later = NOW + dt.timedelta(days=4)
    s.channels["UC_young"]["subs"] = 2400
    n_calls = len(s.calls)
    r2 = tracker.run(con, yt(s), later, cfg=CFG)
    assert r2["seeds_added"] == 0 and "discovered" not in r2  # discovery is weekly
    assert not any(c[0] == "search" for c in s.calls[n_calls:])
    assert con.execute("SELECT COUNT(*) FROM channel_snaps").fetchone()[0] == 8
    b2 = {(x["video_id"], x["bucket"]) for x in con.execute("SELECT video_id, bucket FROM video_snaps")}
    assert ("L1", 7) in b2 and ("s1", 6) in b2 and ("L5", 365) in b2 and ("L2", 30) in b2
    assert sum(1 for v, _ in b2 if v == "L2") == 1 and sum(1 for v, _ in b2 if v == "L5") == 1  # no new milestone: no new row


def test_discovery_respects_tier_quota_and_prefers_young_channels(con):
    s = panel()
    s.search_ids = ["L5", "L6", "L4"]
    cfg = {**CFG, "seeds": [], "tier_quota": {"success": 1, "mid": 1, "low": 1, "stopped": 0}}
    r = tracker.run(con, yt(s), NOW, cfg=cfg)
    got = {x["channel_id"]: x["source"] for x in con.execute("SELECT channel_id, source FROM tracked_channels")}
    assert "UC_quiet" not in got  # stopped quota is 0
    # one low slot: both small channels are young; UC_big and the stopped one are not candidates (search found neither)
    assert r["discovered"] == len(got) == 1 and set(got) <= {"UC_new", "UC_young"}
    assert list(got.values()) == ["discover-young"]


def test_report_labels_curves_and_young_growth(con):
    s = panel()
    s.views = {"L1": lambda a: 1000 * a, "L4": lambda a: 500 * a, "s1": lambda a: 50 * a}
    s.search_ids = ["L6"]
    days = [NOW + dt.timedelta(days=i) for i in range(0, 35)]
    for d in days:
        s.now = d
        s.channels["UC_young"]["subs"] = 2000 + 50 * (d - NOW).days
        tracker.run(con, yt(s), d, cfg=CFG)
    rep = tracker.report(con, days[-1], CFG)
    long_all = rep["groups"]["all/long"]
    assert long_all["views_day_7"]["label"] == "measured" and long_all["views_day_7"]["n"] >= 2
    assert long_all["views_day_30"]["n"] >= 1 and long_all["ratio_30_to_7"]["value"] > 1
    assert rep["groups"]["all/short"]["views_day_7"]["n"] == 1
    assert rep["groups"]["stopped/long"]["views_day_365"]["label"] in ("measured", "missing")
    dist = long_all["distribution_day_30"]
    assert dist["label"] == "measured" and abs(sum(v for v in dist["share"].values()) - 1) < 0.01
    young = next(r for r in rep["channel_rows"] if r["channel_id"] == "UC_young")
    assert young["subs_per_day"] == {"value": 50.0, "label": "measured", "n": 28}
    assert young["days_to_10k"]["label"] == "estimated" and young["days_to_10k"]["value"] == round((10000 - young["subs"]) / 50)
    assert rep["young_channels"]["n"] >= 1
    assert all(v["label"] in tracker.LABELS for g in rep["groups"].values() for k, v in g.items() if isinstance(v, dict) and "label" in v)
    tracker.save_report(con, days[-1])


def test_tracker_without_api_and_benchmark_counts_young_channels(con):
    assert tracker.run(con, youtube.FakeUploader(), NOW, cfg=CFG) == {"skipped": "no YouTube API in this environment"}
    rows = [{"title": "A 1", "views": 100, "duration_s": 600, "channel_id": "UC_young", "channel_published_at": iso(NOW - dt.timedelta(days=60))},
            {"title": "B", "views": 900, "duration_s": 600, "channel_id": "UC_big", "channel_published_at": iso(NOW - dt.timedelta(days=3000))},
            {"title": "C", "views": 300, "duration_s": 600, "channel_id": "UC_young", "channel_published_at": iso(NOW - dt.timedelta(days=60))}]
    st = benchmark.stats(rows, NOW)
    assert st["channels_under_1y"] == 1 and st["pct_videos_from_channels_under_1y"] == 67 and st["median_views_channels_under_1y"] == 200
    assert benchmark.stats([{**r, "channel_published_at": None} for r in rows], NOW)["channels_under_1y"] is None


def test_breakout_context_counts_the_28_day_reading(con):
    from pta.agents import analyst
    views = {"l1": [(168, 300), (672, 400)], "l2": [(168, 250), (672, 380)], "l3": [(168, 200), (672, 5000)], "l4": [(168, 350)]}
    for vid, snaps in views.items():
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format) VALUES(?,?,?,?,?)",
                    (vid, vid, "youtube", "PUBLIC", "long"))
        con.execute("INSERT INTO scripts(video_id, format, hook, text, plan_sha256, title) VALUES(?,?,?,?,?,?)",
                    (vid, "long", "h", "t", "x", f"Title {vid}"))
        for age, v in snaps:
            con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)", (vid, age, "views", v))
    ctx = analyst.breakout_context(con, "long")
    assert "Title l3: 5000 views at day 28" in ctx and "Title l1" not in ctx  # low at day 7, a breakout by day 28 (28-day readings only)
    assert analyst.breakout_context(con, "short") is None
