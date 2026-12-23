"""scripts/ops_verdict.py: number counting from the first cost row, success/failure/pending, gates, stages. Read-only, synthetic values only."""
import importlib.util
import json
import pathlib

from pta.core import db

spec = importlib.util.spec_from_file_location("ops_verdict", pathlib.Path(__file__).parents[1] / "scripts" / "ops_verdict.py")
ov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ov)
CFG = json.loads((pathlib.Path(__file__).parents[1] / "ops.sample" / "ops_verdict.json").read_text())
AFTER = ov.parse("2026-01-10T00:00:00Z")
NOW = ov.parse("2026-01-20T00:00:00Z")


def seed(path, spec_rows):
    con = db.connect(path)
    for i, (vid, ts, usd, pub) in enumerate(spec_rows):
        con.execute("INSERT INTO cost_ledger(ts, provider, video_id, usd) VALUES(?,?,?,?)", (ts, "llm", vid, usd))
        if pub:
            con.execute("INSERT INTO publications(upload_key, video_id, platform, status, publish_at, format) VALUES(?,?,?,?,?,?)",
                        (f"k{i}", vid, "youtube", "PUBLIC", pub, "short"))
    con.commit()
    return con


def test_go_and_gates(tmp_path):
    con = seed(tmp_path / "a.sqlite", [("s001", "2026-01-05 10:00:00", 1, "2026-01-06T10:00:00Z"),  # before the cutoff: not counted
                                       ("s002", "2026-01-11 10:00:00", 1, "2026-01-12T10:00:00Z"),
                                       ("s003", "2026-01-12 10:00:00", 1, "2026-01-13T10:00:00Z")])
    rows = ov.collect(con, AFTER, NOW)
    assert [r["id"] for r in rows] == ["s002", "s003"]
    res = ov.judge(rows, CFG, NOW, manual_recovery=0, final_review_pct=100)
    assert res[0]["verdict"] == "HOLD"  # counts are fine, but 7 days since the last post breaks the gap gate
    assert res[0]["gates"]["max_gap_days"] is False
    res = ov.judge(rows, CFG, ov.parse("2026-01-15T00:00:00Z"), manual_recovery=0, final_review_pct=100)
    assert res[0]["verdict"] == "GO"


def test_missing_manual_input_is_never_go(tmp_path):
    con = seed(tmp_path / "a.sqlite", [("s002", "2026-01-11 10:00:00", 1, "2026-01-12T10:00:00Z"),
                                       ("s003", "2026-01-12 10:00:00", 1, "2026-01-13T10:00:00Z")])
    rows = ov.collect(con, AFTER, ov.parse("2026-01-14T00:00:00Z"))
    assert ov.judge(rows, CFG, ov.parse("2026-01-14T00:00:00Z"))[0]["verdict"] == "GO_PENDING_INPUT"


def test_failures_pending_and_stage_two(tmp_path):
    con = seed(tmp_path / "a.sqlite", [("s002", "2026-01-11 10:00:00", 1, None), ("s003", "2026-01-12 10:00:00", 1, "2026-01-13T10:00:00Z"),
                                       ("s004", "2026-01-13 10:00:00", 1, "2026-01-14T10:00:00Z"), ("s005", "2026-01-14 10:00:00", 1, "2026-01-15T10:00:00Z"),
                                       ("s006", "2026-01-19 23:00:00", 1, None)])
    now = ov.parse("2026-01-20T00:00:00Z")
    rows = ov.collect(con, AFTER, now)
    assert [r["state"] for r in rows] == ["fail", "ok", "ok", "ok", "pending"]  # s006 is younger than 12 h
    res = ov.judge(rows, CFG, now, 0, 100)
    assert [d["verdict"] for d in res] == ["HOLD", "HOLD"] and [d["n"] for d in res] == [2, 4]  # stage 2 has 1 failure (go_max 0); stage 4 fine on counts, gap gate fails
    assert res[1]["fails"] == 1 and res[1]["gates"]["max_gap_days"] is False and res[1]["pending"] == 1


def test_readonly(tmp_path):
    p = tmp_path / "a.sqlite"; seed(p, [("s002", "2026-01-11 10:00:00", 1, "2026-01-12T10:00:00Z")]).close()
    before = p.read_bytes()
    cfg = tmp_path / "c.json"; cfg.write_text(json.dumps(CFG))
    assert ov.main([str(p), "--config", str(cfg), "--after", "2026-01-10T00:00:00Z", "--now", "2026-01-20T00:00:00Z"]) == 0
    assert p.read_bytes() == before
