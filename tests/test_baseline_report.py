"""scripts/baseline_report.py: baseline selection, topic side by number parity, 7-day reads, projection. Read-only, no network."""
import importlib.util
import pathlib
import sqlite3

from pta.core import db

spec = importlib.util.spec_from_file_location("baseline_report", pathlib.Path(__file__).parents[1] / "scripts" / "baseline_report.py")
br = importlib.util.module_from_spec(spec)
spec.loader.exec_module(br)


def seed(path):
    con = db.connect(path)
    for i, (vid, st, at) in enumerate([("s017", "PUBLIC", "2026-12-16T17:00:00Z"), ("s018", "PUBLIC", "2026-12-17T23:00:00Z"),
                                       ("s019", "PUBLIC", "2026-12-18T23:00:00Z"), ("s021", "SCHEDULED", "2026-12-20T23:00:00Z")]):
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, publish_at, format, variant, title_variant) "
                    "VALUES(?,?,?,?,?,?,?,?)", (f"k{i}", vid, "youtube", st, at, "short", "A", "N"))
    for vid, name, v in [("s018", "views", 50), ("s018", "engagedViews", 40), ("s018", "averageViewPercentage", 61.5),
                         ("s019", "views", 10), ("s019", "engagedViews", 5)]:
        con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)", (vid, 168, name, v))
    con.execute("INSERT INTO traffic_reads(video_id, age_hours, status, shorts_views, shorts_engaged, total_views) VALUES('s018',168,'OK',30,20,50)")
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd) VALUES('llm','s018',1.5)")
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd) VALUES('llm','s018',0.25)")
    con.commit(); con.close()


def test_collect_and_report(tmp_path):
    p = tmp_path / "a.sqlite"; seed(p)
    con = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
    d = br.collect(con, "s018", 4)
    ids = [r["id"] for r in d["rows"]]
    assert ids == ["s018", "s019", "s021"]  # s017 is before the start; s020 was never made
    assert d["skipped"] == ["s020"] and d["missing"] == 1
    r = {x["id"]: x for x in d["rows"]}
    assert (r["s018"]["topic"], r["s019"]["topic"]) == ("price", "pay")
    assert r["s018"]["has_7d"] and r["s018"]["engaged"] == 40 and r["s018"]["feed_views"] == 30 and r["s018"]["cost"] == 1.75
    assert not r["s021"]["has_7d"]
    assert d["projected_last_publish"] == br.parse("2026-12-21T23:00:00Z")  # one more, a day after the last scheduled
    text = br.report(d, 4, min_engaged=10, floor=30, due="2027-01-07")
    assert "s020" in text and "문턱 30" in text and "판정일 2027-01-07" in text
    assert "price n=1 (최소 engaged 충족 1)" in text and "pay   n=1 (최소 engaged 충족 0)" in text


def test_readonly(tmp_path):
    p = tmp_path / "a.sqlite"; seed(p)
    before = p.read_bytes()
    assert br.main([str(p), "--from", "s018", "--count", "4"]) == 0
    assert p.read_bytes() == before
