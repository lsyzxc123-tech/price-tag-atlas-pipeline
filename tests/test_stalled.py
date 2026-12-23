"""Zero-cost synthetic tests of the closing rule (stalled.py) and its wiring into the daily run, the next number and
the packaging step. The two replays are modelled on the two stuck numbers of 2026-12-11..15, with made-up titles."""
import datetime as dt
import json

import pytest

from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import daily, planner, producer, publisher, reviewer
from pta.agents import stalled as s
from pta.core import config
from test_planner import _ctx, plans_dir  # noqa: F401  (fixtures: the fake client as a context manager, a temp plans dir)

CAP, CALL = 3.0, 0.5
Q = "Which pay goes further after rent in two cities?"


def _fail(states, vid, day, kind="content", q=Q):
    return s.record_failure(states, vid, day, kind, questions=[q])


# ---------- the rule
def test_two_tries_on_one_utc_day_do_not_close():
    st = {}
    for _ in range(4):
        _fail(st, "s100", "2026-12-13")
    assert st["s100"].fail_days == ["2026-12-13"] and not st["s100"].closed
    assert s.decide(st, "s100", "content", 1.0, CAP, CALL) == s.PROCEED


def test_two_different_utc_days_close_at_the_boundary():
    st = {}
    _fail(st, "s100", "2026-12-13")  # 23:59 UTC
    _fail(st, "s100", "2026-12-14")  # 00:00 UTC next day
    assert st["s100"].closed and st["s100"].fail_days == ["2026-12-13", "2026-12-14"]
    assert s.decide(st, "s100", "content", 1.0, CAP, CALL) == s.CLOSE_AND_ADVANCE


def test_restart_and_double_close_are_idempotent_and_never_reopen():
    st = {}
    _fail(st, "s100", "2026-12-13"); _fail(st, "s100", "2026-12-14")
    first = (list(st["s100"].fail_days), st["s100"].reason)
    _fail(st, "s100", "2026-12-14"); _fail(st, "s100", "2026-12-15")  # a restart replays the record, a later try is added
    assert st["s100"].closed and st["s100"].fail_days == first[0] and st["s100"].reason == first[1]
    assert s.decide(st, "s100", None, 1.0, CAP, CALL) == s.NO_PAID_RETRY  # a later run does not spend on a closed number


def test_a_closed_number_keeps_its_questions_and_reason_when_written_again():
    st = {}
    _fail(st, "s100", "2026-12-13"); _fail(st, "s100", "2026-12-14")
    s.record_failure(st, "s100", "2026-12-15", "content", questions=["Something else entirely now?"], reason="other")
    s.record_failure(st, "s100", "2026-12-15", "system", questions=["A third question?"])
    s.close_for_cap(st, "s100", questions=["A fourth question?"])
    assert st["s100"].questions == [Q] and st["s100"].reason.startswith("content failures")
    assert not s.next_content_allowed(st, Q)  # the closed content still blocks, not a later wording written over it


def test_same_content_under_a_new_number_is_blocked_and_a_different_one_is_not():
    st = {}
    _fail(st, "s100", "2026-12-13"); _fail(st, "s100", "2026-12-14")
    assert not s.next_content_allowed(st, "Which pay goes further after rent, in these two cities?")
    assert s.next_content_allowed(st, "How much more does a used truck cost than three years ago?")


@pytest.mark.parametrize("closed,again", [
    ("Austin nurses vs cashiers: how far apart are they after rent?",
     "How far apart are an Austin nurse and a cashier after rent?"),  # plural folded, filler words ignored
    ("Boston or Denver: which cashier paycheck goes further after rent?",
     "Which cashier paycheck goes further after rent: Denver or Boston?"),  # word order
    ("Your next used truck: how much more does it cost than in March 2019?",
     "How much more does your next used truck cost than in March 2019?"),
])
def test_rewording_does_not_get_round_the_same_content_check(closed, again):
    st = {}
    s.close_for_cap(st, "s100", questions=[closed])
    assert not s.next_content_allowed(st, again)


@pytest.mark.parametrize("closed,other", [
    ("Did eggs cost more in 2025 than 2020?", "Did gas cost more in 2025 than 2020?"),  # shared years and filler only
    ("How much rent does $50,000 cover in 2025?", "How much food does $50,000 buy in 2025?"),
    ("Paycheck vs Rent: Nurse, Denver", "Paycheck vs Rent: Teacher, Denver"),  # the fixed series: another episode
    ("Paycheck vs Rent: Nurse, Denver", "Paycheck vs Rent: Nurse, Boston"),
    ("Why does a nurse in Denver keep less than one in Austin?", "Why does a teacher in Denver keep less than one in Austin?"),
    ("How many hours must a cashier in Miami work to pay rent in 2024?", "How many hours must a waiter in Miami work to pay rent in 2024?"),
    ("Minimum wage hours to afford rent in Seattle", "Minimum wage hours to afford rent in Boston"),
    ("Why did car insurance jump faster than car prices since 2020?", "Why did car repair costs jump faster than car prices since 2020?"),
    ("How many hours must a cashier work to afford rent in Phoenix?", "How many hours must a cashier in Phoenix work to afford groceries?"),
    ("Hours of work to afford rent in Phoenix: cashier", "Hours of work to afford a car in Phoenix: cashier"),
    ("How long must a waiter in Miami work for rent?", "How long must a waiter in Miami work for groceries?"),
])
def test_different_episodes_that_share_a_city_job_or_year_are_not_blocked(closed, other):
    st = {}
    s.close_for_cap(st, "s100", questions=[closed])
    assert s.next_content_allowed(st, other)


@pytest.mark.parametrize("closed,again", [
    ("Paycheck vs Rent: Nurse, Chicago", "Paycheck vs Rent: Nurse, Chicago"),  # only two content words left, still a repeat
    ("Paycheck vs Rent: Nurse, Chicago", "Nurse in Chicago: paycheck versus rent"),
    ("How much does an electrician earn in Ohio?", "How much does an electrician earn in Ohio?"),
    ("Did egg prices double since 2020?", "Since 2020, did egg prices double?"),
])
def test_exact_or_reordered_repeats_of_short_titles_are_blocked(closed, again):
    st = {}
    s.close_for_cap(st, "s100", questions=[closed])
    assert not s.next_content_allowed(st, again)


def test_short_place_codes_count_and_filler_words_do_not_make_a_match():
    assert s._words("LA vs NY pay in 2025") == {"la", "ny", "pay"} and s._words("Paycheck vs Rent: Nurse, Denver") == {"nurse", "denver"}
    assert s.next_content_allowed({"s1": s.VideoState(closed=True, questions=["How much is it after the rent?"])},
                                  "How much did a kilowatt-hour cost in 2017?")


def test_a_closed_number_without_any_question_blocks_nothing_but_still_closes():
    st = {}
    s.close_for_cap(st, "s100")
    assert st["s100"].closed and s.closed_ids(st) == {"s100"} and s.next_content_allowed(st, Q)


def test_system_errors_never_count_a_day():
    st = {}
    for day in ("2026-12-13", "2026-12-14", "2026-12-15"):
        _fail(st, "s100", day, kind="system")
    assert st["s100"].fail_days == [] and not st["s100"].closed
    assert s.decide(st, "s100", "system", 1.0, CAP, CALL) == s.HOLD_SYSTEM


def test_classifying_plan_problems_is_conservative():
    assert s.kind_of_problems(["caption number 4 is not backed by its facts"]) == "content"
    assert s.kind_of_problems(["text runs off the frame: 'x'"]) == "system"
    assert s.kind_of_problems(["a scene cannot be drawn: ValueError: x"]) == "system"
    assert s.kind_of_problems(["something new nobody has seen"]) == "system"  # doubt never adds a day
    assert s.kind_of_problems(["caption number 4 is not backed by its facts", "text is too small to read"]) == "system"
    assert s.kind_of_problems([]) == "system"


def test_cap_reached_closes_without_counting_a_failure_day():
    st = {}
    assert s.decide(st, "s100", "content", 2.9, CAP, CALL) == s.NO_PAID_RETRY
    s.close_for_cap(st, "s100", questions=[Q])
    assert st["s100"].closed and st["s100"].fail_days == [] and st["s100"].reason == s.CAP_REASON


def test_state_round_trips_through_the_settings_table(con):
    st = {}
    _fail(st, "s100", "2026-12-13"); s.close_for_cap(st, "s101", questions=["q one?"])
    s.save(con, st)
    back = s.load(con)
    assert back == st and s.closed_ids(back) == {"s101"}
    con.execute("UPDATE settings SET value=? WHERE key=?", (json.dumps({"s9": {"closed": True, "question": "old form?"}}), s.SETTING))
    assert s.load(con)["s9"].questions == ["old form?"]  # the draft's one-question form still reads


# ---------- wiring
@pytest.fixture()
def flow(con, env, monkeypatch, tmp_path):
    """A daily run with the paid steps replaced; `behaviour` decides what each generate call does. Run times are 21:18 UTC
    on days that are not the KST long-form Sunday, so every run makes a short."""
    plans = tmp_path / "plans"
    plans.mkdir()
    monkeypatch.setattr(planner, "PLANS", plans)
    monkeypatch.setattr(daily.store, "load", lambda ds: ({"2020-01": 1.0, "2020-02": 2.0}, {}))
    seen = {"generated": [], "published": []}
    behaviour = {"fn": None}

    def generate(con, **kw):
        vid = planner.next_id(con, kw["fmt"])
        seen["generated"].append(vid)
        return behaviour["fn"](con, vid)
    monkeypatch.setattr(planner, "generate", generate)
    monkeypatch.setattr(planner, "revise", lambda con, path, bad, **kw: path)
    monkeypatch.setattr(producer, "prepare", lambda path, con, tts=None: {})
    monkeypatch.setattr(producer, "produce", lambda *a, **k: {"duration": 40.0, "version": 1})
    monkeypatch.setattr(reviewer, "preflight", lambda prep: [])
    monkeypatch.setattr(reviewer, "review", lambda vid, con, env=None, client=None: {"verdict": "PASS", "checks": []})
    monkeypatch.setattr(publisher, "publish", lambda vid, *a, **k: seen["published"].append(vid) or {"status": "SCHEDULED"})

    def run(day):
        import datetime as dt
        now = dt.datetime.fromisoformat(day + "T21:18:00+00:00")
        return daily.run(con, env="dev", client=object(), tts=FakeTTS(), now=now,
                         fetch=lambda ds, con: {"is_primary_source": True, "last": "x"})
    return seen, behaviour, run, plans


def _saved(plans, vid):
    p = plans / f"{vid}.json"
    p.write_text(json.dumps({"video_id": vid}))
    return p


def _spend(con, vid, usd):
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, note) VALUES('anthropic', ?, ?, 'test')", (vid, usd))
    con.commit()


def test_replay_layout_rejections_add_no_day_then_the_cap_closes_it_and_a_new_number_starts(flow, con):
    seen, behaviour, run, plans = flow
    rows = lambda: con.execute("SELECT COUNT(*), ROUND(SUM(usd), 2) FROM cost_ledger WHERE video_id='s001'").fetchone()  # noqa: E731
    con.execute("INSERT INTO lessons(video_id, kind, text) VALUES('s001','planner_reject',?)",
                ("text runs off the frame: 'Your next used truck: how much more does it cost than in March 2019?'",))
    _spend(con, "s001", 2.40)
    behaviour["fn"] = lambda con, vid: (_ for _ in ()).throw(planner.PlanRejected(
        ["text runs off the frame: 'Boston or Denver: which cashier paycheck goes further after rent?'"]))
    for day in ("2026-12-14", "2026-12-15"):
        out = run(day)
        assert out["result"] == "HOLD" and out["attempts"] == 4  # the run's attempt count is unchanged
    st = s.load(con)["s001"]
    assert st.fail_days == [] and not st.closed  # layout failures are the system's: no day counted

    behaviour["fn"] = lambda con, vid: (_ for _ in ()).throw(daily.claude_api.budget.BudgetExceeded("per-video cap: 2.40+0.80 > 3.0"))
    out = run("2026-12-16")
    assert out["result"] == "HOLD" and "per-video cap" in out["reason"] and out["attempts"] == 1  # no extra attempt
    st = s.load(con)["s001"]
    assert st.closed and st.reason == s.CAP_REASON and st.fail_days == []
    assert "Your next used truck: how much more does it cost than in March 2019?" in st.questions
    assert any(x["step"] == "closed" and x["video_id"] == "s001" for x in out["steps"])
    assert tuple(rows()) == (1, 2.4)  # its cost and record stay

    behaviour["fn"] = lambda con, vid: _saved(plans, vid)
    out = run("2026-12-17")
    assert out["result"] == "OK" and seen["published"] == ["s002"] and seen["generated"][-1] == "s002"


def test_replay_repeated_hold_raises_the_alarm_then_the_cap_closes_the_number_and_the_alarm_clears(flow, con, monkeypatch):
    """One number rejected again and again until its own spend reaches the per-video cap : the health step reports
    the repeated HOLD, the number closes without raising any cap, the next run makes a new number and the alarm is gone."""
    from pta.agents import health
    seen, behaviour, run, plans = flow
    monkeypatch.setattr("pta.core.config.APP_ENV", "prod")
    monkeypatch.delenv("PTA_REQUIRE_AUTORUN", raising=False)
    _spend(con, "s001", 3.37)
    behaviour["fn"] = lambda con, vid: (_ for _ in ()).throw(daily.claude_api.budget.BudgetExceeded(f"per-video cap: 3.37+0.38 > {config.CAP_PER_VIDEO}"))

    def prod_logs():  # the replay runs as "dev"; the alarm reads production logs only
        d = config.DATA_DIR / "runs"
        for f in d.glob("????-??-??*.json"):
            o = json.loads(f.read_text())
            o["env"] = "prod"
            f.write_text(json.dumps(o))
        return d

    out = run("2026-12-14")
    assert out["result"] == "HOLD" and s.closed_ids(s.load(con)) == {"s001"}  # the cap closes it on the first stop
    cost = con.execute("SELECT ROUND(SUM(usd), 2) FROM cost_ledger WHERE video_id='s001'").fetchone()[0]
    assert cost == 3.37  # nothing raised, nothing spent by the stop
    out = run("2026-12-15")  # a second stop, whatever its cause, is the case the alarm exists for
    assert out["result"] == "HOLD"
    now = dt.datetime.fromisoformat("2026-12-15T22:00:00+00:00")
    assert [i["kind"] for i in health.stall(con, now, prod_logs())] == ["repeat_hold"]

    behaviour["fn"] = lambda con, vid: _saved(plans, vid)
    out = run("2026-12-16")
    assert out["result"] == "OK" and seen["published"] and "s001" not in seen["published"] and seen["published"][-1] == seen["generated"][-1]
    now = dt.datetime.fromisoformat("2026-12-16T22:00:00+00:00")
    assert health.stall(con, now, prod_logs()) == []


def test_replay_content_rejections_on_two_utc_days_close_the_number(flow, con):
    seen, behaviour, run, plans = flow
    behaviour["fn"] = lambda con, vid: (_ for _ in ()).throw(planner.PlanRejected(
        ["line c3f: caption number 4 is not backed by its facts", "insight number 2022 is not backed by its facts"]))
    run("2026-12-14")
    assert s.load(con)["s001"].fail_days == ["2026-12-14"] and not s.load(con)["s001"].closed
    out = run("2026-12-15")
    assert s.load(con)["s001"].closed and out["attempts"] == 4
    # once closed, the remaining attempts of that run already carry the next number (no attempt added)
    assert seen["generated"][:4] == ["s001"] * 4 and "s002" in seen["generated"][4:]


def test_other_budget_stops_and_api_refusals_close_nothing(flow, con):
    seen, behaviour, run, plans = flow
    for err in ("daily cap: 6.00+1.00 > 6.0", "monthly cap: 49.9+0.4 > 50.0", "daily pace: 3.1+0.4 > 3.2"):
        behaviour["fn"] = lambda con, vid, e=err: (_ for _ in ()).throw(daily.claude_api.budget.BudgetExceeded(e))
        assert run("2026-12-15")["result"] == "HOLD"
    behaviour["fn"] = lambda con, vid: (_ for _ in ()).throw(daily.claude_api.Refused("refused"))
    run("2026-12-15")
    assert s.load(con) == {} and planner.next_id(con, "short") == "s001"


def test_a_cap_stop_during_the_review_closes_the_saved_number_only(flow, con, monkeypatch):
    seen, behaviour, run, plans = flow
    behaviour["fn"] = lambda con, vid: _saved(plans, vid)
    monkeypatch.setattr(daily, "review_loop", lambda *a, **k: (_ for _ in ()).throw(
        daily.claude_api.budget.BudgetExceeded("per-video cap: 2.95+0.21 > 3.0")))
    out = run("2026-12-15")
    assert out["result"] == "HOLD" and s.closed_ids(s.load(con)) == {"s001"} and not seen["published"]


def test_caps_are_unchanged():
    assert (config.CAP_PER_VIDEO, config.CAP_PER_MONTH) == (5.00, 70.00)  # owner, 2026-12-15
    assert (daily.MAX_ATTEMPTS, daily.MAX_FAILS_PER_DAY) == (4, 6)


def test_packaging_drops_a_candidate_with_the_content_of_a_closed_number(con, cpi):
    from test_packaging import candidates
    from test_planner import META, FakeClient
    data = {"cpi_u": (cpi, META)}
    assert planner.decide_packaging(con, "short", "s009", None, data, FakeClient([candidates()]))["title"] == "Your $100 bill quietly lost $23"
    st = {}
    s.close_for_cap(st, "s005", questions=["Your $100 bill quietly lost value: how much?"])  # same question, other wording
    s.save(con, st)
    c = FakeClient([candidates()])
    with pytest.raises(planner.PlanRejected, match="repeat the question of a closed video number"):  # never an unchecked fallback
        planner.decide_packaging(con, "short", "s009", None, data, c)
    assert "Your $100 bill quietly lost value: how much?" in c.requests[0]["messages"][0]["content"]  # told up front, too


def test_generate_turns_back_a_plan_whose_main_question_is_a_closed_one(con, cpi, sample_plan, plans_dir, monkeypatch):
    from test_planner import FakeClient
    monkeypatch.setattr(planner, "PACKAGING", False)
    st = {}
    s.close_for_cap(st, "s005", questions=[sample_plan["titles"][0]])
    s.save(con, st)
    reply = json.dumps(sample_plan)
    with pytest.raises(planner.PlanRejected, match="repeats a closed video number"):
        planner.generate(con, fmt="short", client=FakeClient([reply] * 3), env="dev")
    assert s.kind_of_problems(["the main question repeats a closed video number's question; ask a different question"]) == "system"


def test_after_a_number_closes_the_rest_of_the_run_moves_off_its_topic(flow, con, monkeypatch):
    seen, behaviour, run, plans = flow
    topics = []
    orig = planner.generate

    def gen(con, **kw):
        topics.append(kw["topic"])
        return orig(con, **kw)
    monkeypatch.setattr(planner, "generate", gen)
    monkeypatch.setattr(daily.analyst, "topic_slot", lambda con, fmt, topic, data: (None, None, "Nurse pay after rent in Miami", None))
    behaviour["fn"] = lambda con, vid: (_ for _ in ()).throw(planner.PlanRejected(["insight number 2022 is not backed by its facts"]))
    run("2026-12-14")
    topics.clear()
    out = run("2026-12-15")  # attempt 1 closes s001 on its second content day
    assert out["attempts"] == 4 and topics[0] == "Nurse pay after rent in Miami"
    assert all("Nurse pay after rent in Miami" not in (t or "") or t.startswith("Choose a different question") for t in topics[1:])
    assert topics[1].startswith("Choose a different question")  # attempt 2 would have been 'fresh' on the same topic


def test_a_closed_rising_topic_is_not_handed_out_again(con, tmp_path):
    from pta.agents import analyst
    f = tmp_path / "trend.json"
    f.write_text(json.dumps({"topics": [{"id": "power", "topic": "Power prices", "datasets": ["cpi_u"]},
                                        {"id": "goods", "topic": "Goods prices", "datasets": ["cpi_u"]}]}))
    data = {"cpi_u": ({}, {})}
    assert analyst.next_trend_topic(con, data, f)["id"] == "power"
    st = {}
    s.close_for_cap(st, "l900", questions=["Is power outrunning prices?"], trend_id="power")
    s.save(con, st)
    assert analyst.next_trend_topic(con, data, f)["id"] == "goods"


def test_an_unreadable_stored_value_does_not_crash_the_run(con):
    con.execute("INSERT INTO settings(key, value) VALUES(?, ?)", (s.SETTING, "{not json"))
    con.commit()
    assert s.load(con) == {} and planner.next_id(con, "short").startswith("s")


def test_quoted_titles_are_read_after_a_space_or_colon_not_an_apostrophe(con):
    con.execute("INSERT INTO lessons(video_id, kind, text) VALUES('s7','planner_reject',?)",
                ("too close to another channel's title: 'Which city keeps more of a nurse paycheck?'",))
    con.commit()
    assert s.known_questions(con, "s7") == ["Which city keeps more of a nurse paycheck?"]


def test_a_rejected_plan_leaves_its_title_for_the_closed_record(con, sample_plan, plans_dir, monkeypatch):
    from test_planner import FakeClient
    monkeypatch.setattr(planner, "PACKAGING", False)
    bad = dict(sample_plan, titles=["Which city keeps more of a nurse paycheck, Denver or Austin?"] + sample_plan["titles"][1:])
    bad["data_points"] = {}
    with pytest.raises(planner.PlanRejected):
        planner.generate(con, fmt="short", client=FakeClient([json.dumps(bad)] * 3), env="dev")
    vid = con.execute("SELECT video_id FROM lessons WHERE kind='planner_reject' ORDER BY id DESC").fetchone()[0]
    assert "Which city keeps more of a nurse paycheck, Denver or Austin?" in s.known_questions(con, vid)


def test_an_unreadable_value_is_kept_aside_before_it_is_replaced(con):
    con.execute("INSERT INTO settings(key, value) VALUES(?, ?)", (s.SETTING, "{not json"))
    con.commit()
    s.save(con, {"s1": s.VideoState(closed=True, reason="r")})
    assert con.execute("SELECT value FROM settings WHERE key=?", (s.SETTING + "_unreadable",)).fetchone()[0] == "{not json"
    assert s.closed_ids(s.load(con)) == {"s1"}


def test_a_damaged_entry_is_skipped_not_a_crash(con):
    con.execute("INSERT INTO settings(key, value) VALUES(?, ?)",
                (s.SETTING, json.dumps({"s1": {"closed": True, "questions": 5}, "s2": {"closed": True, "fail_days": None},
                                        "s3": "x", "s4": {"closed": True, "questions": ["Fine one here?"]}})))
    con.commit()
    st = s.load(con)
    assert "s1" not in st and "s3" not in st and st["s2"].closed and st["s4"].questions == ["Fine one here?"]
    assert planner.next_id(con, "short").startswith("s")


def test_a_title_with_an_apostrophe_is_read_back_whole(con):
    con.execute("INSERT INTO lessons(video_id, kind, text) VALUES('s8','planner_reject',?)",
                ("text runs off the frame: 'What's left after rent for a nurse in Miami?' | title tried: 'What's left after rent for a nurse in Miami?'",))
    con.commit()
    assert s.known_questions(con, "s8") == ["What's left after rent for a nurse in Miami?"]


def test_a_number_with_no_room_for_an_attempt_is_closed_before_any_paid_call(flow, con):
    seen, behaviour, run, plans = flow
    _spend(con, "s001", config.CAP_PER_VIDEO - config.MIN_ATTEMPT_USD["short"] + 0.01)
    behaviour["fn"] = lambda con, vid: _saved(plans, vid)
    before = con.execute("SELECT COUNT(*), ROUND(SUM(usd), 4) FROM cost_ledger").fetchone()
    run("2026-12-14")
    assert seen["generated"][0] == "s002"  # s001 was never handed to a paid call
    assert s.closed_ids(s.load(con)) == {"s001"}
    assert s.load(con)["s001"].reason == s.CAP_REASON
    assert con.execute("SELECT COUNT(*), ROUND(SUM(usd), 4) FROM cost_ledger WHERE video_id='s001'").fetchone()[:] == (1, before[1])


def test_a_number_with_room_is_not_closed_early(flow, con):
    seen, behaviour, run, plans = flow
    _spend(con, "s001", config.CAP_PER_VIDEO - config.MIN_ATTEMPT_USD["short"])
    behaviour["fn"] = lambda con, vid: _saved(plans, vid)
    run("2026-12-14")
    assert seen["generated"][0] == "s001" and s.closed_ids(s.load(con)) == set()
