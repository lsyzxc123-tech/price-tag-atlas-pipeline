"""Title-first gate (packscore), the Studio title-test wordings, age-matched breakouts with follow-ups, and the
champion / challenger view of the experiments."""
import datetime as dt
import json

import pytest

from pta.agents import analyst, daily, packager, packscore, planner
from test_planner import META, FakeClient, _ctx, plans_dir  # noqa: F401  (fixtures)

LOST = "100 - 100 / (s('cpi_u','2026-09') / s('cpi_u','2020-01'))"


def cand(title, alts=None):
    c = {"title": title, "promise": "How much $100 lost since 2020.", "key": {"name": "lost", "expr": LOST, "decimals": 0},
         "thumbnail": {"prefix": "-$", "suffix": "", "label": "Lost from $100 since 2020", "kicker": "2020 to 2026"}}
    if alts is not None:
        c["alt_titles"] = alts
    return c


def reply(cands, pick=0):
    return json.dumps({"candidates": cands, "pick": pick, "why": "w"})


GATE = {"mode": "enforce", "pass_score": 70, "candidates": 5, "studio_titles": 3, "enforce_from": None}
WEAK = "The price of almost everything has changed quite a lot lately"  # no group, long, no frame, no number
STRONG = "Your $100 bill quietly lost $23"


def scored(con, vid):
    return {r["title"]: dict(r) for r in con.execute("SELECT * FROM packaging_scores WHERE video_id=?", (vid,))}


# ---------- the score
def test_score_rewards_a_named_group_short_titles_frames_and_novelty():
    good = packscore.score("Nurse pay vs New York rent", "short", [])
    assert good["parts"] == {"who": 30, "length": 20, "frame": 15, "concrete": 5, "novelty": 20} and good["score"] == 90
    bad = packscore.score(WEAK, "short", [])
    assert bad["score"] < 70 and any("whose money" in n for n in bad["notes"])
    late = packscore.score("A detailed look at prices since 2020 for nurses", "long", [])
    assert late["parts"]["who"] == 15  # the group comes after the first 30 characters
    again = packscore.score(STRONG, "short", ["Your $100 bill quietly lost $40"])
    assert again["parts"]["novelty"] == 0 and any("similar" in n for n in again["notes"])
    assert packscore.score("Why rent costs a teacher more", "long", [], {"label": "Rent share of pay"})["parts"]["concrete"] == 15


def test_gate_defaults_to_shadow_and_switches_on_its_date(tmp_path):
    assert packscore.gate(path=tmp_path / "missing.json")["mode"] == "shadow"
    f = tmp_path / "g.json"
    f.write_text(json.dumps({"mode": "shadow", "enforce_from": "2026-12-10"}))
    assert packscore.gate(dt.date(2026, 12, 9), f)["mode"] == "shadow"
    assert packscore.gate(dt.date(2026, 12, 10), f)["mode"] == "enforce"
    f.write_text(json.dumps({"mode": "nonsense"}))
    assert packscore.gate(path=f)["mode"] == "shadow"


# ---------- shadow: scores are kept, the choice is the model's as before
def test_shadow_records_scores_and_keeps_the_models_pick(con, cpi):
    c = FakeClient([reply([cand(WEAK), cand(STRONG)], pick=0)])
    pk = planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, c)
    assert pk["title"] == WEAK and pk["gate"] == "shadow"  # weaker, but shadow mode changes nothing
    assert c.requests[0]["max_tokens"] == planner.PACKAGING_TOKENS
    assert "candidates this time" not in c.requests[0]["messages"][0]["content"]
    rows = scored(con, "s009")
    assert rows[WEAK]["chosen"] == 1 and rows[WEAK]["passed"] == 0 and rows[STRONG]["passed"] == 1 and rows[STRONG]["rubric"] == "pk1"
    plan = {"format": "short", "titles": ["a", "b"], "data_points": {}}
    planner.apply_packaging(plan, pk)
    assert plan["packaging"]["gate"] == "shadow" and len(plan["packaging"]["scores"]) == 2 and "studio_titles" not in plan["packaging"]


# ---------- enforce: only passing titles are made, the best wins
def test_enforce_picks_the_highest_passing_title_and_asks_for_five(con, cpi, monkeypatch):
    monkeypatch.setattr(packscore, "gate", lambda *a, **k: dict(GATE))
    c = FakeClient([reply([cand(WEAK), cand(STRONG)], pick=0)])
    pk = planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, c)
    assert pk["title"] == STRONG and pk["gate"] == "enforce" and pk["rejected_titles"] == [WEAK]
    assert "Write 5 candidates" in c.requests[0]["messages"][0]["content"]
    assert c.requests[0]["max_tokens"] == planner.PACKAGING_TOKENS_GATE


def test_enforce_makes_nothing_when_no_title_passes(con, cpi, monkeypatch):
    monkeypatch.setattr(packscore, "gate", lambda *a, **k: dict(GATE))
    with pytest.raises(planner.PlanRejected, match="no title reached 70"):
        planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient([reply([cand(WEAK)])]))
    assert scored(con, "s009")[WEAK]["chosen"] == 0  # kept for learning even though nothing was made
    with pytest.raises(planner.PlanRejected, match="not JSON"):
        planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient(["no json", "no json"]))


def test_generate_records_a_lesson_when_the_gate_turns_everything_back(con, cpi, plans_dir, monkeypatch):
    monkeypatch.setattr(planner, "PACKAGING", True)
    monkeypatch.setattr(packscore, "gate", lambda *a, **k: dict(GATE))
    with pytest.raises(planner.PlanRejected):
        planner.generate(con, client=FakeClient([reply([cand(WEAK)])]), data={"cpi_u": (cpi, META)})
    assert "no title reached" in con.execute("SELECT text FROM lessons WHERE kind='planner_reject'").fetchone()[0]


# ---------- long-form: wordings for a Studio title test
def test_long_form_keeps_checked_wordings_for_a_studio_title_test(con, cpi, monkeypatch):
    monkeypatch.setattr(packscore, "gate", lambda *a, **k: dict(GATE))
    alts = ["How your $100 bill lost $23 since 2020", "Your $100 bill lost $40", "You won't believe what $100 buys"]
    c = FakeClient([reply([cand(STRONG, alts)])])
    pk = planner.decide_packaging(con, "long", "l009", None, {"cpi_u": (cpi, META)}, c)
    assert pk["alts"] == ["How your $100 bill lost $23 since 2020"]  # a wrong number and banned wording are dropped
    assert "alt_titles" in c.requests[0]["messages"][0]["content"]
    plan = {"format": "long", "titles": ["a", "b"], "data_points": {}}
    planner.apply_packaging(plan, pk)
    assert plan["packaging"]["studio_titles"] == [STRONG, "How your $100 bill lost $23 since 2020"]
    assert plan["titles"] == [STRONG, "How your $100 bill lost $23 since 2020"]


def test_no_studio_title_test_while_the_title_experiment_runs(con, cpi, monkeypatch):
    monkeypatch.setattr(packscore, "gate", lambda *a, **k: dict(GATE))
    analyst.register_experiments(con)
    if "exp009-long-narrow-group" not in {e["id"] for e in analyst.EXPERIMENTS}:
        con.execute("INSERT INTO experiments(id, hypothesis, variable, metric, sample_min, window_days, stop_rule) "
                    "VALUES('exp009-long-narrow-group','h','v','m',8,84,'s')")
    con.execute("UPDATE experiments SET result='B kept' WHERE id='exp008-long-topic-slot'")  # exp009 no longer waits: it runs
    monkeypatch.setattr(analyst, "queued", lambda con: [])
    assert planner.title_test_open(con) is False
    c = FakeClient([reply([cand(STRONG, ["How your $100 bill lost $23 since 2020"])])])
    pk = planner.decide_packaging(con, "long", "l009", None, {"cpi_u": (cpi, META)}, c)
    assert pk["alts"] == [] and "alt_titles" not in c.requests[0]["messages"][0]["content"]


def test_owner_is_told_about_the_studio_titles():
    outs = [{"env": "prod", "result": "OK", "video_id": "l009", "steps": [
        {"step": "publish", "status": "SCHEDULED", "publish_at": "2026-12-12T00:00:00Z"},
        {"step": "studio_titles", "titles": ["A", "B", "C"], "platform_video_id": "x"}]}]
    msg = daily.message(outs, today=dt.date(2026, 12, 12))
    assert "Studio 제목 A/B 후보 3안 준비: l009" in msg and "A / B / C" in msg


# ---------- does the score predict anything?
def test_report_is_inconclusive_until_enough_videos_then_gives_rho(con):
    def add(i, score, views):
        vid = f"s{i:03d}"
        con.execute("INSERT INTO packaging_scores(video_id, idx, format, title, score, passed, chosen, mode, rubric) "
                    "VALUES(?,?,?,?,?,?,?,?,?)", (vid, 0, "short", f"t{i}", score, 1, 1, "shadow", packscore.RUBRIC))
        con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)", (vid, 168, "views", views))
    for i in range(3):
        add(i, 60 + i * 10, 100 + i * 50)
    assert packscore.report(con)["short"]["verdict"].startswith("INCONCLUSIVE")
    for i in range(3, 9):
        add(i, 60 + i * 10, 100 + i * 50)
    r = packscore.report(con)["short"]
    assert r["n"] == 9 and r["rho_views"] == pytest.approx(1.0) and r["verdict"] == "score predicts views"
    assert packscore.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


# ---------- breakouts at the same age, with follow-ups
def _video(con, vid, fmt, snaps, occ=None, reg=None):
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format) VALUES(?,?,?,?,?)", (vid, vid, "youtube", "PUBLIC", fmt))
    con.execute("INSERT INTO scripts(video_id, format, hook, text, plan_sha256, title, occupation, region) VALUES(?,?,?,?,?,?,?,?)",
                (vid, fmt, "h", "t", "x", f"Title {vid}", occ, reg))
    for age, v in snaps:
        con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)", (vid, age, "views", v))


def test_breakouts_compare_only_the_same_age(con):
    _video(con, "s1", "short", [(168, 100)])
    _video(con, "s2", "short", [(168, 120)])
    _video(con, "s3", "short", [(168, 110), (672, 900)])  # big at 28 days, but no other 28-day reading to compare with
    assert analyst.breakouts(con, "short") == []
    _video(con, "s4", "short", [(168, 500)], "Registered nurses", "New York")
    hits = analyst.breakouts(con, "short")
    assert [h["video_id"] for h in hits] == ["s4"] and hits[0]["age_days"] == 7


def test_followups_change_one_thing_and_skip_what_was_made(con):
    _video(con, "s1", "short", [], "Registered nurses", "Los Angeles")
    hit = {"occupation": "Registered nurses", "region": "New York"}
    f = analyst.followups(con, hit)
    assert f == ["Registered nurses in Chicago", "Registered nurses in Houston"]  # LA was already made
    assert analyst.followups(con, {"occupation": None, "region": "New York"}) == []


def test_breakout_context_lists_follow_ups(con):
    for vid, v in (("l1", 300), ("l2", 250), ("l3", 2000)):
        _video(con, vid, "long", [(168, v)], "Software developers" if vid == "l3" else None, "Miami" if vid == "l3" else None)
    ctx = analyst.breakout_context(con, "long")
    assert "Title l3: 2000 views at day 7" in ctx and "same question for Software developers in New York" in ctx
    assert analyst.breakout_context(con, "short") is None


# ---------- champion / challenger
def test_champion_board_counts_uploads_carrying_a_challenger(con):
    analyst.register_experiments(con)
    for i, (v, tv, slot) in enumerate([("A", "N", "07:00"), ("B", "N", "12:00"), ("A", "T", "07:00"), ("A", "N", "07:00")]):
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, variant, title_variant, publish_slot) "
                    "VALUES(?,?,?,?,?,?,?,?)", (f"k{i}", f"s{i}", "youtube", "PUBLIC", "short", v, tv, slot))
    b = analyst.champion_board(con)
    ex = {e["id"]: e for e in b["experiments"]}
    assert ex["exp001-short-style"]["champion"] == "A" and ex["exp001-short-style"]["status"] == "running"
    assert b["share"]["short"] == {"uploads": 4, "with_challenger": 2, "share": 0.5, "over_target": True}
    assert b["share"]["long"]["uploads"] == 0 and b["share"]["long"]["share"] is None
    con.execute("UPDATE experiments SET result='A kept' WHERE id='exp001-short-style'")
    assert {e["id"]: e for e in analyst.champion_board(con)["experiments"]}["exp001-short-style"]["status"] == "decided"
