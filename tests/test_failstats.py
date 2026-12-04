"""Review fail tally: lessons counted by check name, repeats flagged, secrets masked."""
from pta.agents import failstats


def _fail(con, video_id, text):
    con.execute("INSERT INTO lessons(video_id, kind, text) VALUES(?,?,?)", (video_id, "review_fail", text))
    con.commit()


def test_checks_are_counted_per_video_and_repeats_come_first(con):
    _fail(con, "l002", "container: duration 328.3s outside 360.0-540.0s; caption_sync: caption 'it.' at 22.54s; caption 'job.' at 165.00s")
    _fail(con, "l003", "caption_sync: caption 'look different once' at 47.37s appears 0.34s before its words")
    _fail(con, "l003", "caption_sync: caption 'once' at 12.00s appears 0.40s before its words")
    con.execute("INSERT INTO lessons(video_id, kind, text) VALUES('l003','retention','not a review fail: ignored')")
    rows = failstats.tally(con)
    assert [r["check"] for r in rows] == ["caption_sync", "container"]
    assert rows[0]["videos"] == ["l002", "l003"] and rows[0]["fails"] == 3
    assert rows[0]["example"].startswith("caption 'once'")
    assert rows[1]["example"] == "duration 328.3s outside 360.0-540.0s"
    text = failstats.report(con)
    assert "caption_sync **REPEAT**" in text and "container **REPEAT**" not in text


def test_empty_and_written_report(con, env):
    assert "No failed review" in failstats.report(con)
    _fail(con, "s009", "visual_qa: frame 2: token sk-ant-" + "A" * 24 + " shown | on screen")
    path = failstats.write(con)
    body = open(path).read()
    assert path.endswith("review_fails.md") and "visual_qa" in body
    assert "sk-ant-" not in body and "shown / on screen" in body


def test_weekly_counts_only_the_last_seven_days_and_runs_once_a_week(con, env):
    import datetime as dt
    now = dt.datetime(2026, 12, 11, 6, 0, tzinfo=dt.timezone.utc)
    _fail(con, "s001", "scene_values: counter ends on $71")
    con.execute("UPDATE lessons SET created_at='2026-11-20 00:00:00'")  # older than a week
    _fail(con, "s005", "data_period: 'October 2025' has no value")
    _fail(con, "s006", "data_period: 'every month' claims an unbroken record")
    con.execute("UPDATE lessons SET created_at='2026-12-08 00:00:00' WHERE created_at > '2026-12-01'")
    out = failstats.weekly(con, now)
    assert out["checks"] == [{"check": "data_period", "videos": 2, "fails": 2}] and out["repeats"] == ["data_period"]
    body = (failstats.config.DATA_DIR / "review_fails_weekly.md").read_text()
    assert "data_period" in body and "scene_values" not in body
    assert failstats.weekly(con, now + dt.timedelta(days=3)) == {"skipped": "not due yet"}
    assert "checks" in failstats.weekly(con, now + dt.timedelta(days=7))
