"""Collection regressions, separation of reference numbers from verdict inputs, health checks (shadow), verdict
simulation on synthetic data, cost per video. Every row here lives in the test's own temporary database."""
import ast
import datetime as dt
import json
import random
from pathlib import Path

import pytest

from pta.adapters import claude_api
from pta.agents import analyst, daily, health, verdict
from pta.core import budget
from test_scorecard import NOW, add

SRC = Path(__file__).resolve().parents[1] / "src" / "pta"
PUB = NOW - dt.timedelta(days=10)


class Uploader:
    """Stand-in for YouTube: `views` per window end date, a public count, and switches to fail."""

    def __init__(self, views=None, api=50, fail_stats=False, fail_analytics=False):
        self.views, self.api, self.fail_stats, self.fail_analytics = views or {}, api, fail_stats, fail_analytics
        self.calls = []

    def find_video(self, vid):
        return {"privacy": "public"}

    def analytics(self, vid, start, end):
        self.calls.append((start, end))
        if self.fail_analytics:
            raise RuntimeError("quotaExceeded")
        v = self.views.get(end)
        return {"views": v} if v is not None else {}

    def video_stats(self, ids):
        if self.fail_stats:
            raise RuntimeError("boom")
        return [{"views": self.api}]


def public(con, vid="s050", pub=PUB):
    con.execute("INSERT INTO publications(upload_key, video_id, platform, platform_video_id, privacy, publish_at, status, format) "
                "VALUES(?,?,?,?,?,?,?,?)", (f"k-{vid}", vid, "youtube", f"yt-{vid}", "public",
                                            pub.strftime("%Y-%m-%dT%H:%M:%SZ"), "PUBLIC", "short"))
    con.commit()


def m(con, vid, age, name):
    r = con.execute("SELECT value FROM metrics WHERE video_id=? AND age_hours=? AND name=?", (vid, age, name)).fetchone()
    return None if r is None else r["value"]


# ---------- 1. collection regressions
def test_empty_answer_is_not_a_snapshot_and_is_tried_again(con):
    public(con)
    at = PUB + dt.timedelta(hours=50)
    up = Uploader()
    assert analyst.collect(con, up, at)["snapshots"] == 0 and m(con, "s050", 48, "views") is None
    up.views[(PUB.date() + dt.timedelta(days=2)).isoformat()] = 7
    assert analyst.collect(con, up, at + dt.timedelta(hours=1))["snapshots"] == 1 and m(con, "s050", 48, "views") == 7


def test_window_never_ends_after_its_age_and_freezes_after_settling(con):
    public(con)
    end2 = (PUB.date() + dt.timedelta(days=2)).isoformat()
    up = Uploader({end2: 6})
    analyst.collect(con, up, PUB + dt.timedelta(hours=50))
    up.views[end2] = 49                                   # late Analytics data lands inside the 96 h re-read
    analyst.collect(con, up, PUB + dt.timedelta(hours=100))
    assert m(con, "s050", 48, "views") == 49
    assert all(e <= end2 for s, e in up.calls)            # the 2-day window is never read past day 2
    up.views[end2] = 500                                  # after 48 + 96 h the window is closed
    up.calls.clear()
    analyst.collect(con, up, PUB + dt.timedelta(hours=48 + 97))
    assert m(con, "s050", 48, "views") == 49              # frozen verdict input untouched
    assert m(con, "s050", 48, "views_settled") == 500     # read once, beside it
    analyst.collect(con, up, PUB + dt.timedelta(hours=48 + 98))
    assert m(con, "s050", 48, "views_settled") == 500 and m(con, "s050", 48, "views") == 49


def test_reference_count_failure_never_stops_collection(con):
    public(con)
    up = Uploader({(PUB.date() + dt.timedelta(days=2)).isoformat(): 9}, fail_stats=True)
    assert analyst.collect(con, up, PUB + dt.timedelta(hours=50))["snapshots"] == 1
    assert m(con, "s050", 0, "apiViews") is None


def test_reference_count_keeps_one_read_per_day(con):
    public(con)
    up = Uploader(api=10)
    for h, v in ((1, 10), (2, 12), (30, 15)):
        up.api = v
        analyst.collect(con, up, PUB + dt.timedelta(hours=h))
    rows = [tuple(r) for r in con.execute("SELECT day, value FROM metric_reads WHERE video_id='s050' ORDER BY day")]
    assert len(rows) == 2 and rows[0][1] == 12 and rows[1][1] == 15
    assert m(con, "s050", 0, "apiViews") == 15


# ---------- 2. reference numbers never reach a verdict; written verdicts are never overwritten
def _with_reference(con, vid, views, settled, api):
    add(con, vid, views=views, engaged=None)
    con.executemany("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                    [(vid, 168, "views_settled", settled), (vid, 0, "apiViews", api)])
    con.commit()


def test_settled_and_api_counts_change_no_verdict_input(con):
    _with_reference(con, "s060", 50, 5000, 9000)   # under the floor; huge reference numbers must not lift it
    _with_reference(con, "s061", 150, 10, 3)       # over the floor; tiny reference numbers must not drop it
    vs = {v["video_id"]: v for v in verdict.collect(con, verdict.load_config(), {"short": [], "long": []})}
    assert (vs["s060"]["views"], vs["s060"]["base"], vs["s060"]["judgeable"]) == (50, 50, False)
    assert (vs["s061"]["views"], vs["s061"]["base"], vs["s061"]["judgeable"]) == (150, 150, True)
    assert vs["s060"]["api_views"] == 9000          # shown only as a reference
    assert verdict.snapshot(con, "s060")["age_hours"] == 168


def test_verdict_inputs_read_views_by_name_only():
    """Every verdict/scorecard/learner query keys on the metric name, so `views_settled` and `apiViews` can sit beside `views`."""
    for f in ("verdict.py", "scorecard.py", "learner.py", "packscore.py"):
        text = (SRC / "agents" / f).read_text()
        assert "views_settled" not in text, f


def test_a_second_verdict_the_same_day_gets_its_own_file(tmp_path):
    first = verdict.new_path(tmp_path, NOW)
    first.write_text("original\n")
    second = verdict.new_path(tmp_path, NOW)
    assert second.name.endswith("-2.md") and first.read_text() == "original\n"
    second.write_text("x")
    assert verdict.new_path(tmp_path, NOW).name.endswith("-3.md")


def test_thresholds_are_unchanged():
    d = verdict.DEFAULTS
    assert (d["min_age_hours"], d["min_views"], d["min_group"], d["script_share"], d["shorts_quality_share"]) == (48, 100, 3, 0.6, 0.67)


# ---------- 3. health (shadow)
def test_missing_snapshot_and_failed_metrics_steps_are_reported(con, env):
    public(con, pub=NOW - dt.timedelta(hours=80))  # day 2 is 32 h overdue
    runs = env / "data" / "runs"
    runs.mkdir(parents=True)
    for i, err in enumerate((None, "HttpError 403 quotaExceeded", "HttpError 500")):
        steps = [{"step": "metrics", **({"error": err} if err else {"snapshots": 0})}]
        (runs / f"2026-12-1{i}.json").write_text(json.dumps({"steps": steps}))
    kinds = [(i["kind"], i["detail"]) for i in health.metrics(con, NOW, runs)]
    assert ("missing", "2일차 스냅샷 없음(공개 80시간 경과)") in kinds
    assert any(k == "api_error" and "3회 중 2회" in d for k, d in kinds)


def test_shrinking_jumping_and_stuck_numbers_are_reported(con):
    public(con, "s070", NOW - dt.timedelta(days=8))
    con.executemany("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                    [("s070", 48, "views", 40), ("s070", 168, "views", 30), ("s070", 48, "views_settled", 35)])
    for d, v in enumerate((5, 5, 900, 900, 900)):
        con.execute("INSERT INTO metric_reads VALUES('s070','apiViews',?,?)", (f"2026-12-0{d + 1}", v))
    public(con, "s071", NOW - dt.timedelta(days=8))
    for d, v in enumerate((20, 18)):
        con.execute("INSERT INTO metric_reads VALUES('s071','apiViews',?,?)", (f"2026-12-0{d + 1}", v))
    con.commit()
    found = [(i["kind"], i["video_id"], i["detail"]) for i in health.metrics(con, NOW)]
    assert ("abnormal", "s070", "누적 조회가 줄어듦: 2일차 40 → 7일차 30") in found
    assert ("abnormal", "s070", "2일차 재수집 값(35)이 고정 값(40)보다 작음") in found
    assert any(k == "abnormal" and v == "s070" and "급증 5 → 900" in d for k, v, d in found)
    assert any(k == "stuck" and v == "s070" for k, v, _ in found)
    assert any(k == "abnormal" and v == "s071" and "줄어듦 20 → 18" in d for k, v, d in found)


def test_healthy_video_reports_nothing(con):
    public(con, "s080", NOW - dt.timedelta(days=3))
    con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES('s080', 48, 'views', 12)")
    for d, v in enumerate((3, 8)):
        con.execute("INSERT INTO metric_reads VALUES('s080','apiViews',?,?)", (f"2026-12-0{d + 1}", v))
    con.commit()
    assert health.metrics(con, NOW) == []


def test_title_close_to_a_competitor_is_listed_not_blocked(con):
    con.execute("INSERT INTO scripts(video_id, format, hook, text, plan_sha256, title) VALUES('s090','short','h','t','x',?)",
                ("Your $100 in 1990 buys this much today",))
    con.execute("INSERT INTO scripts(video_id, format, hook, text, plan_sha256, title) VALUES('s091','short','h','t','x',?)",
                ("Why nurses in Ohio pay less rent",))
    con.execute("INSERT INTO tracked_videos(video_id, channel_id, title, published_at) VALUES('yt1','c','Your $250 in 1985 buys this much today','2026-11-01')")
    con.commit()
    got = health.overlap(con)
    assert [g["video_id"] for g in got] == ["s090"] and "yt1" in got[0]["detail"]


def test_health_never_writes_metrics_and_runs_in_the_daily_step_as_shadow(con):
    public(con, "s095", NOW - dt.timedelta(days=5))
    before = con.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    r = health.run(con, NOW)
    assert r["mode"] == "shadow" and r["counts"].get("missing") == 1
    assert con.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == before


# ---------- 4. verdict simulation on synthetic data (never mixed with real numbers: each run is its own temp database)
@pytest.mark.parametrize("views, days, ok", [(99, 8, False), (100, 8, True), (100, 1, False), (5000, 2, True), (0, 30, False)])
def test_floor_edges(con, views, days, ok):
    add(con, "s100", views=views, engaged=None, days_old=days)
    con.execute("UPDATE metrics SET age_hours=? WHERE video_id='s100'", (min(days * 24, 672),))
    con.commit()
    v = verdict.collect(con, verdict.load_config(), {"short": [], "long": []})[0]
    assert v["judgeable"] is ok


@pytest.mark.parametrize("seed", range(12))
def test_random_channels_keep_the_rules(con, seed):
    """Random small channels: judged counts match the floors, below min_group every decision holds, and no decision
    ever adds uploads while most judged shorts miss their targets."""
    rnd = random.Random(seed)
    cfg = verdict.load_config()
    for i in range(rnd.randint(0, 8)):
        views = rnd.choice([10, 60, 99, 100, 150, 400, 2000])
        add(con, f"s{200 + i}", views=views, engaged=int(views * rnd.uniform(0.05, 0.95)), avg=rnd.uniform(10, 90),
            subs=rnd.randint(0, 6))
    vs = verdict.collect(con, cfg, verdict.scorecard.load_config()["targets"])
    expect = sum(1 for v in vs if v["base"] is not None and v["base"] >= cfg["min_views"])
    an = verdict.analyse(vs, cfg, verdict.scorecard.load_config()["targets"])
    assert an["formats"]["short"]["judged"] == expect
    dec = {q: a for q, a, _ in verdict.decisions(con, an, cfg)}
    if expect < cfg["min_group"]:
        assert all(a == verdict.HOLD for q, a in dec.items() if not q.startswith("exp001"))
    sh = an["formats"]["short"]
    if sh["judged"] and sh["causes"].get("달성", 0) / sh["judged"] < cfg["shorts_quality_share"]:
        assert dec["쇼츠 하루 2개 시험"] in (verdict.HOLD, "하지 않음")


# ---------- 5. shadow checks stay shadow
def test_shadow_checks_never_feed_a_gate():
    """The pronunciation check (speechcheck) and analysis.json are read by no gate: only analysis and the CLI import
    speechcheck, and the reviewer writes analysis after its verdict is fixed."""
    importers = []
    for f in SRC.rglob("*.py"):
        tree = ast.parse(f.read_text())
        for n in ast.walk(tree):
            names = [a.name for a in n.names] if isinstance(n, (ast.Import, ast.ImportFrom)) else []
            mod = getattr(n, "module", None) or ""
            if "speechcheck" in names or mod.endswith("speechcheck"):
                importers.append(f.name)
    assert set(importers) <= {"analysis.py", "cli.py"}
    rv = (SRC / "agents" / "reviewer.py").read_text()
    assert rv.index("analysis.write(out)") > rv.index('verdict = "PASS" if not fails')
    for f in ("publisher.py", "daily.py", "reviewer.py"):
        assert "analysis.json" not in (SRC / "agents" / f).read_text().replace('"analysis.json not written', "")


# ---------- 6. cost and time per video
class _Usage:
    input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens = 1200, 300, 0, 0


def test_costs_per_video_from_the_ledger_and_run_logs(con, env):
    budget.record(con, "anthropic", 0.02, units=100, video_id="s300", note="claude-opus-5-5 script")  # before token notes
    budget.record(con, "anthropic", 0.01, units=300, video_id="s300", note="claude-opus-5-5 in=1200 out=300 review")
    budget.record(con, "youtube", 0.0, units=1600, video_id="s300", note="videos.insert quota units")
    runs = env / "data" / "runs"
    runs.mkdir(parents=True)
    (runs / "2026-12-10-s300.json").write_text(json.dumps({"video_id": "s300", "run_seconds": 412.5}))
    (runs / "2026-12-10.json").write_text(json.dumps({"run_seconds": 3}))  # a run that made nothing
    c = health.costs(con, runs)
    assert c == [{"video_id": "s300", "calls": 2, "usd": 0.03, "out_tokens": 400, "in_tokens": 1200, "in_known": 1, "run_seconds": 412.5}]


def test_daily_run_log_carries_its_wall_time(env):
    out = {"started": "2026-12-10T00:00:00+00:00", "steps": []}
    daily._clock(out, 0.0)
    daily._save(out)
    saved = json.loads((env / "data" / "runs" / "2026-12-10.json").read_text())
    assert isinstance(saved["run_seconds"], float)


def test_claude_ledger_note_keeps_stage_last_with_token_counts(con):
    class Msg:
        model, usage, stop_reason, content = "claude-haiku-5-5", _Usage(), "end_turn", []

    class Stream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return Msg()

    class Client:
        class messages:
            @staticmethod
            def stream(**kw): return Stream()

    claude_api.complete(con, "s", [{"role": "user", "content": "x"}], client=Client(), model_id="claude-haiku-5-5", stage="summary", video_id="s301")
    note = con.execute("SELECT note FROM cost_ledger WHERE video_id='s301'").fetchone()[0]
    assert note == "claude-haiku-5-5 in=1200 out=300 summary"
    assert health.costs(con)[0]["in_tokens"] == 1200


# ---------- 4. stall alarm: repeated HOLD, no upload for a day (reads only)
def _runlog(d, name, started, result, vid=None, reason=""):
    o = {"started": started, "env": "prod", "steps": [], "result": result, "reason": reason}
    if vid:
        o["video_id"] = vid
    (d / f"{name}.json").write_text(json.dumps(o))


def _upload(con, vid, created):
    con.execute("INSERT INTO publications(upload_key, video_id, platform, platform_video_id, privacy, publish_at, status, format, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)", (f"k-{vid}", vid, "youtube", f"yt-{vid}", "private", None, "SCHEDULED", "short", created))
    con.commit()


def test_two_holds_in_a_row_and_a_day_without_upload_are_reported(con, tmp_path, monkeypatch):
    monkeypatch.delenv("PTA_REQUIRE_AUTORUN", raising=False)
    _runlog(tmp_path, "2026-12-13", "2026-12-13T21:18:12+00:00", "HOLD", reason="planner: per-video cap")
    _runlog(tmp_path, "2026-12-14", "2026-12-14T21:18:27+00:00", "HOLD", reason="planner: per-video cap")
    _upload(con, "s014", "2026-12-10 21:18:21")
    items = {i["kind"]: i for i in health.stall(con, dt.datetime(2026, 12, 14, 21, 30, tzinfo=dt.timezone.utc), tmp_path)}
    assert set(items) == {"repeat_hold", "no_upload"} and "per-video cap" in items["repeat_hold"]["detail"]
    assert {i["kind"] for i in health.run(con, dt.datetime(2026, 12, 14, 21, 30, tzinfo=dt.timezone.utc), tmp_path)["items"]} >= {"repeat_hold", "no_upload"}


def test_a_good_run_a_recent_upload_or_a_single_hold_report_nothing(con, tmp_path, monkeypatch):
    monkeypatch.delenv("PTA_REQUIRE_AUTORUN", raising=False)
    now = dt.datetime(2026, 12, 15, 22, 0, tzinfo=dt.timezone.utc)
    _runlog(tmp_path, "2026-12-14", "2026-12-14T21:18:27+00:00", "HOLD")
    _runlog(tmp_path, "2026-12-15", "2026-12-15T15:28:23+00:00", "HOLD")
    _runlog(tmp_path, "2026-12-15-s017", "2026-12-15T15:47:22+00:00", "OK", "s017")
    _upload(con, "s017", "2026-12-15 15:47:22")
    assert health.stall(con, now, tmp_path) == []


def test_a_quiet_channel_is_not_an_alarm_when_the_owner_switch_is_off(con, tmp_path, monkeypatch):
    monkeypatch.setenv("PTA_REQUIRE_AUTORUN", "true")
    monkeypatch.setenv("AUTORUN", "false")
    monkeypatch.setattr("pta.core.config.APP_ENV", "prod")
    _runlog(tmp_path, "2026-12-13", "2026-12-13T21:18:12+00:00", "HOLD")
    _runlog(tmp_path, "2026-12-14", "2026-12-14T21:18:27+00:00", "HOLD")
    assert health.stall(con, dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc), tmp_path) == []


def test_one_hold_dev_logs_and_a_damaged_log_report_nothing(con, tmp_path, monkeypatch):
    monkeypatch.delenv("PTA_REQUIRE_AUTORUN", raising=False)
    now = dt.datetime(2026, 12, 15, 22, 0, tzinfo=dt.timezone.utc)
    _runlog(tmp_path, "2026-12-14", "2026-12-14T21:18:27+00:00", "OK", "s001")
    _runlog(tmp_path, "2026-12-15", "2026-12-15T21:18:27+00:00", "HOLD")          # only one of the last two
    assert health.stall(con, now, tmp_path) == []
    o = json.loads((tmp_path / "2026-12-14.json").read_text())
    o["env"], o["result"] = "dev", "HOLD"
    (tmp_path / "2026-12-14.json").write_text(json.dumps(o))                       # a dev HOLD is not production
    (tmp_path / "2026-12-13.json").write_text("{broken")
    assert health.stall(con, now, tmp_path) == []
    _upload(con, "s009", "2026-12-15 21:00:00")
    con.execute("UPDATE publications SET status='REMOVED'")
    con.commit()
    assert [i["kind"] for i in health.stall(con, now, tmp_path)] == []              # nothing but a removed row: no upload to age


def test_a_failing_stall_check_does_not_hide_the_other_readings(con, tmp_path, monkeypatch):
    monkeypatch.setattr(health, "stall", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad log")))
    r = health.run(con, dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc), tmp_path)
    assert any(i["kind"] == "api_error" and "stall check failed" in i["detail"] for i in r["items"])
