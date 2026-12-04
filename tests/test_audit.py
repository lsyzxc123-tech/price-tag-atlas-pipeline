from pta.agents import audit

CH = {"made_for_kids": False, "self_declared_kids": False, "privacy": "public", "long_uploads": "allowed"}


def vid(**kw):
    v = {"id": "x", "privacy": "public", "publish_at": None, "upload_status": "processed", "rejection": None, "failure": None,
         "made_for_kids": False, "self_declared_kids": False, "region_block": None, "rating": {}, "live": "none", "desc_links": 0}
    v.update(kw)
    return v


def test_clean_video_has_no_findings():
    assert audit.findings(vid(), CH, "2026-12-04T00:00:00Z") == []


def test_flags_kids_region_and_stuck_schedule():
    f = audit.findings(vid(privacy="private", publish_at="2026-12-01T00:00:00Z", made_for_kids=True, region_block={"blocked": ["US"]}),
                       CH, "2026-12-04T00:00:00Z")
    assert len(f) == 3 and "공개 전환 안 됨" in f[0]


class Stub:
    def audit(self, ids):
        return {"channel": CH, "videos": [vid(id="a")]}


def test_run_reports_missing_and_clean(tmp_path):
    import sqlite3
    con = sqlite3.connect(":memory:"); con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE publications (video_id, platform_video_id)")
    con.executemany("INSERT INTO publications VALUES (?,?)", [("s1", "a"), ("s2", "b")])
    r = audit.run(Stub(), con, "2026-12-04T00:00:00Z")
    assert r["missing"] == ["s2"] and r["problems"] == 1 and "사라진" in audit.telegram_text(r)
