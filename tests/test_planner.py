import copy
import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from pta.adapters import claude_api
from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import daily, planner, publisher
from pta.core import budget, config

META = {"title": "CPI-U", "publisher": "BLS", "caveats": "", "is_primary_source": True, "primary_check": None, "last": "2026-09"}


class FakeClient:
    """Replays canned replies through the same `messages.stream(...).get_final_message()` shape the SDK has."""

    def __init__(self, replies, usage=(9000, 4000), stop="end_turn"):
        self.replies, self.usage, self.stop, self.requests = list(replies), usage, stop, []
        self.messages = self.beta = self

    def stream(self, **kw):
        self.requests.append(copy.deepcopy(kw))
        text = self.replies.pop(0)
        msg = NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=text)], stop_reason=self.stop,
                 usage=NS(input_tokens=self.usage[0], output_tokens=self.usage[1]))
        return NS(__enter__=lambda *a: NS(get_final_message=lambda: msg), __exit__=lambda *a: False)


class Ctx:
    def __init__(self, msg): self.msg = msg
    def __enter__(self): return NS(get_final_message=lambda: self.msg)
    def __exit__(self, *a): return False


@pytest.fixture(autouse=True)
def _ctx(monkeypatch):
    orig = FakeClient.stream
    monkeypatch.setattr(FakeClient, "stream", lambda self, **kw: Ctx(orig(self, **kw).__enter__().get_final_message()))


@pytest.fixture()
def plans_dir(tmp_path, monkeypatch):
    d = tmp_path / "plans"
    d.mkdir()
    for f in planner.EXAMPLES.values():
        (d / f).write_text((config.ROOT / "ops.sample" / "plans" / f).read_text())
    monkeypatch.setattr(planner, "PLANS", d)
    monkeypatch.setattr(planner, "PACKAGING", False)  # the packaging step has its own tests in test_packaging.py
    return d


def new_plan(sample_plan):
    """A plan the model could have written: a different hook, and no computed values."""
    p = copy.deepcopy(sample_plan)
    for dp in p["data_points"].values():
        dp.pop("value", None) if "expr" in dp else None
    return p


def test_disabled_without_key(con, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert not claude_api.available()
    with pytest.raises(claude_api.Disabled):
        claude_api.complete(con, "s", [{"role": "user", "content": "x"}])
    assert con.execute("SELECT COUNT(*) FROM cost_ledger WHERE provider='anthropic'").fetchone()[0] == 0


def test_cost_is_recorded_from_usage_and_request_shape(con):
    c = FakeClient(["{}"])
    claude_api.complete(con, "sys", [{"role": "user", "content": "x"}], client=c)
    row = con.execute("SELECT usd FROM cost_ledger WHERE provider='anthropic'").fetchone()
    assert row["usd"] == pytest.approx((9000 * 4 + 4000 * 20) / 1e6)
    req = c.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["thinking"] == {"type": "adaptive"} and "temperature" not in req
    assert req["betas"] == [claude_api.FALLBACK_BETA] and req["fallbacks"] == "default"


def test_each_stage_has_its_model_and_can_be_overridden(con, monkeypatch):
    assert [claude_api.model(s) for s in ("packaging", "script", "summary")] == ["claude-opus-5-5", "claude-opus-5-5", "claude-haiku-5-5"]
    c = FakeClient(["{}", "{}"])
    claude_api.complete(con, "sys", [{"role": "user", "content": "x"}], client=c, stage="summary")
    assert c.requests[0]["model"] == "claude-haiku-5-5" and "fallbacks" not in c.requests[0]  # Haiku has no server-side fallback
    monkeypatch.setenv("PTA_MODEL_SCRIPT", "claude-sonnet-5-5")
    monkeypatch.setenv("PTA_MODEL_SUMMARY", "")
    claude_api.complete(con, "sys", [{"role": "user", "content": "x"}], client=c)
    assert c.requests[1]["model"] == "claude-sonnet-5-5" and claude_api.model("summary") == "claude-haiku-5-5"
    notes = [r["note"] for r in con.execute("SELECT note FROM cost_ledger WHERE provider='anthropic' ORDER BY id")]
    assert [n.split()[0] + " " + n.split()[-1] for n in notes] == ["claude-haiku-5-5 summary", "claude-sonnet-5-5 script"]
    assert all(" in=" in n and " out=" in n for n in notes)  # token counts per call (health.costs)
    assert config.CAP_LLM_MONTH == 70 and config.CAP_PER_MONTH == config.CAP_LLM_MONTH + config.RESERVED_MONTHLY


def test_monthly_llm_cap_blocks_before_the_call(con):
    budget.record(con, "anthropic", config.CAP_LLM_MONTH - 0.01)
    c = FakeClient(["{}"])
    with pytest.raises(budget.BudgetExceeded):
        claude_api.complete(con, "sys", [{"role": "user", "content": "x"}], client=c)
    assert c.requests == []


def test_unknown_model_and_refusal(con, monkeypatch):
    with pytest.raises(claude_api.Disabled, match="no price"):
        claude_api.complete(con, "s", [], client=FakeClient(["{}"]), model_id="some-other-model")
    with pytest.raises(claude_api.Refused):
        claude_api.complete(con, "s", [{"role": "user", "content": "x"}], client=FakeClient(["{}"], stop="refusal"))


@pytest.mark.slow
def test_generate_fills_numbers_and_saves(con, cpi, sample_plan, plans_dir):
    c = FakeClient(["Here it is:\n" + json.dumps(new_plan(sample_plan))])
    path = planner.generate(con, client=c, data={"cpi_u": (cpi, META)})
    plan = json.loads(path.read_text())
    assert plan["video_id"] == "s002" and path.name.startswith("s002-")
    assert plan["data_points"]["rise"]["value"] == pytest.approx(sample_plan["data_points"]["rise"]["value"])
    assert "cpi_u" in c.requests[0]["system"][0]["text"] and "s('dataset','key')" in c.requests[0]["system"][0]["text"]


@pytest.mark.slow
def test_model_written_value_is_ignored(con, cpi, sample_plan, plans_dir):
    p = new_plan(sample_plan)
    p["data_points"]["rise"]["value"] = 99.0
    c = FakeClient([json.dumps(p), json.dumps(new_plan(sample_plan))])
    with pytest.raises(planner.PlanRejected):  # recomputed value no longer matches the captions, twice revised, rejected
        planner.generate(con, client=FakeClient([json.dumps(_wrong_caption(p))] * 3), data={"cpi_u": (cpi, META)})
    out = planner.generate(con, client=c, data={"cpi_u": (cpi, META)}, save=False)
    assert out["data_points"]["rise"]["value"] != 99.0


def _wrong_caption(p):
    p = copy.deepcopy(p)
    p["script"][1]["cap"] = "It still lost $25."
    return p


@pytest.mark.slow
def test_problems_are_sent_back_then_accepted(con, cpi, sample_plan, plans_dir):
    good = new_plan(sample_plan)
    c = FakeClient(["not json at all", json.dumps(_wrong_caption(good)), json.dumps(good)])
    planner.generate(con, client=c, data={"cpi_u": (cpi, META)})
    assert len(c.requests) == 3
    assert "caption number 25" in str(c.requests[2]["messages"][-1]["content"])
    assert c.requests[2]["messages"][-2]["role"] == "assistant"


def test_rejected_after_two_revisions_records_a_lesson(con, cpi, sample_plan, plans_dir, monkeypatch):
    bad = new_plan(sample_plan)
    bad["sources"] = [{"dataset": "made_up"}]
    c = FakeClient([json.dumps(bad)] * 3)
    warned = []
    monkeypatch.setattr(planner.log, "warning", lambda msg, *a, **k: warned.append(msg))
    with pytest.raises(planner.PlanRejected, match="unavailable dataset"):
        planner.generate(con, client=c, data={"cpi_u": (cpi, META)})
    attempts = [w for w in warned if w.startswith("plan attempt")]
    assert len(attempts) == 3 and all("; first: " in w and "unavailable dataset" in w for w in attempts)  # which rule sent it back
    assert len(c.requests) == 3 and list(plans_dir.glob("s002*")) == []
    assert con.execute("SELECT kind FROM lessons").fetchone()[0] == "planner_reject"


def test_bad_scene_parameters_are_caught_before_render(con, cpi, sample_plan, plans_dir):
    p = new_plan(sample_plan)
    del p["script"][5]["scene"]["bars"]
    found, _ = planner.problems(p, con, {"cpi_u": (cpi, META)})
    assert any("cannot be drawn" in f for f in found)


def test_daily_run_stops_before_paying_for_a_script_when_word_times_cannot_be_had(env, con, monkeypatch):
    from pta.adapters import tts_kokoro
    monkeypatch.setattr(tts_kokoro, "timing_ready", lambda: False)
    c = FakeClient([])
    r = daily.run(con, env="test", client=c, uploader=publisher.make_uploader("dev"))
    assert r["result"] == "HOLD" and r["reason"].startswith("caption word timing") and c.requests == []
    assert "대본 비용은 쓰지 않았다" in daily.stop_line(r)


def test_daily_run_holds_without_key_and_when_paused(env, con, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = daily.run(con, env="dev")
    assert r["result"] == "HOLD" and "key is not set" in r["reason"] and "budget_warning" not in r
    budget.record(con, "llm", config.WARN_PER_MONTH)
    assert "$40" in daily.run(con, env="dev")["budget_warning"]  # reported on every run past the line
    publisher.pause(con, "owner")
    assert "kill switch" in daily.run(con, env="dev")["reason"]
    publisher.resume(con)
    off = {**publisher.load_policy(), "enabled": False}  # the shipped policy is on since 2026-12-02; an off policy must still stop prod
    monkeypatch.setattr(publisher, "load_policy", lambda: off)
    assert "not approved" in daily.run(con, env="prod", uploader=publisher.make_uploader("dev"))["reason"]


@pytest.mark.slow
def test_daily_run_end_to_end_in_dev(env, con, cpi, sample_plan, plans_dir):
    c = FakeClient([json.dumps(new_plan(sample_plan))])

    def fetch(ds, con):
        if ds != "cpi_u":
            raise RuntimeError("blocked")
        return META
    wed = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)  # a fixed weekday: on the long-form weekday (Sunday, Seoul) the run takes another path
    r = daily.run(con, env="dev", now=wed, client=c, tts=FakeTTS(), workers=2, fetch=fetch)
    assert r["result"] == "OK", r
    assert [s["step"] for s in r["steps"]] == ["metrics", "fetch", "plan", "produce", "review", "publish"]
    row = con.execute("SELECT * FROM publications").fetchone()
    assert row["status"] == "SCHEDULED" and row["platform"] == "fake"
    again = daily.run(con, env="dev", now=wed, client=FakeClient([]), tts=FakeTTS(), fetch=fetch)
    assert again["result"] == "HOLD" and "limits reached" in again["reason"]


def test_style_experiment_is_registered_and_variants_alternate(con, sample_plan):
    from pta.agents import analyst
    from pta.render import frames, style
    analyst.register_experiments(con)
    analyst.register_experiments(con)
    assert con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == len(analyst.EXPERIMENTS)
    assert analyst.next_variant(con, "short") == "A" and analyst.next_variant(con, "long") == "A"
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, variant) VALUES('k','x','fake','SCHEDULED','short','A')")
    assert analyst.next_variant(con, "short") == "B"
    con.execute("UPDATE experiments SET result='keep A'")
    assert analyst.next_variant(con, "short") == "A"
    assert style.VARIANTS["A"] == {"punch": 0.06, "drift": 0.035, "open": 0.0}  # the approved look does not move


def test_variant_b_changes_only_motion(cpi, sample_plan):
    from pta import plan as planmod
    from pta.render import frames
    a = planmod.resolve(sample_plan)
    b = {**a, "style_variant": "B"}
    tl = frames.timeline(a, [2.0] * len(a["script"]))
    load = {"cpi_u": cpi}.__getitem__
    n = 3  # 0.1 s in: B opens closer
    assert frames.render_frame(a, tl, n, load).tobytes() != frames.render_frame(b, tl, n, load).tobytes()
    assert frames.render_frame(a, tl, n, load).size == frames.render_frame(b, tl, n, load).size


def test_length_experiment_assigns_two_short_then_two_long(con):
    from pta.agents import analyst, reviewer
    assert analyst.next_length_variant(con, "long") == "S"  # nothing registered yet: the usual length
    analyst.register_experiments(con)
    e = con.execute("SELECT * FROM experiments WHERE id='exp005-long-length'").fetchone()
    assert e["sample_min"] == 8 and e["stop_rule"]
    seen = []
    for i in range(5):
        seen.append(analyst.next_length_variant(con, "long"))
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, length_variant) "
                    "VALUES(?,?,?,?,?,?)", (f"k{i}", f"l{i}", "fake", "SCHEDULED", "long", seen[-1]))
    assert seen == ["S", "S", "L", "L", "S"] and analyst.next_length_variant(con, "short") == "S"
    con.execute("UPDATE experiments SET result='L adopted, 1.4 times' WHERE id='exp005-long-length'")
    assert analyst.next_length_variant(con, "long") == "L"
    con.execute("UPDATE experiments SET result='no difference, keep S' WHERE id='exp005-long-length'")
    assert analyst.next_length_variant(con, "long") == "S"
    assert reviewer.length_limits({"format": "long"}) == (reviewer.WORDS["long"], reviewer.SECONDS["long"])
    assert reviewer.length_limits({"format": "long", "length_variant": "L"}) == ((2100, 2500), (720.0, 900.0))
    assert reviewer.length_limits({"format": "short", "length_variant": "L"}) == (reviewer.WORDS["short"], reviewer.SECONDS["short"])


def test_long_cut_is_asked_for_and_marked_by_code_only(con, cpi, sample_plan, plans_dir, monkeypatch):
    monkeypatch.setattr(planner, "PACKAGING", False)
    monkeypatch.setattr(planner, "problems", lambda plan, con, data: ([], plan))
    p = {**new_plan(sample_plan), "format": "long"}
    c = FakeClient([json.dumps(p)])
    plan = json.loads(planner.generate(con, fmt="long", client=c, data={"cpi_u": (cpi, META)}, length="L").read_text())
    assert plan["length_variant"] == "L" and c.requests[0]["max_tokens"] == planner.MAX_TOKENS_L
    assert "exp005-long-length" in c.requests[0]["messages"][0]["content"] and "2100-2500 spoken words" in c.requests[0]["messages"][0]["content"]
    c = FakeClient([json.dumps({**p, "length_variant": "L"})])  # the model cannot choose the long cut itself
    plan = json.loads(planner.generate(con, fmt="long", client=c, data={"cpi_u": (cpi, META)}).read_text())
    assert "length_variant" not in plan and c.requests[0]["max_tokens"] == planner.MAX_TOKENS["long"]
    assert "exp005" not in c.requests[0]["messages"][0]["content"]


@pytest.mark.slow
def test_rejected_long_cut_falls_back_to_the_usual_length(env, con, cpi, sample_plan, plans_dir, monkeypatch):
    from pta.agents import analyst
    monkeypatch.setattr(analyst, "next_length_variant", lambda con, fmt: "L")
    real, asked = planner.generate, []

    def generate(con, **kw):
        asked.append(kw.get("length"))
        if kw.get("length") == "L":
            raise planner.PlanRejected("too few findings")
        return real(con, **kw)
    monkeypatch.setattr(planner, "generate", generate)
    r = daily.run(con, env="dev", client=FakeClient([json.dumps(new_plan(sample_plan))]), tts=FakeTTS(), workers=2,
                  fetch=lambda ds, con: META if ds == "cpi_u" else (_ for _ in ()).throw(RuntimeError("blocked")))
    assert r["result"] == "OK", r
    assert asked == ["L", None] and "plan_long_cut_rejected" in [s["step"] for s in r["steps"]]
    assert next(s for s in r["steps"] if s["step"] == "plan")["length_variant"] == "S"


def test_title_band_experiment_assigns_in_pairs_and_crosses_the_style_experiment(con):
    from pta.agents import analyst
    assert analyst.next_title_variant(con, "short") == "N"  # not registered: no band
    analyst.register_experiments(con)
    assert con.execute("SELECT 1 FROM experiments WHERE id='exp007-short-title-bar'").fetchone()
    assert "exp007-short-title-bar" not in analyst.queued(con)
    seen = []
    for k in range(8):
        style_v, title_v = analyst.next_variant(con, "short"), analyst.next_title_variant(con, "short")
        seen.append(style_v + title_v)
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, variant, title_variant) "
                    "VALUES(?,?,'fake','SCHEDULED','short',?,?)", (f"k{k}", f"v{k}", style_v, title_v))
    assert seen[:4] == ["AN", "BN", "AT", "BT"] and seen[4:] == seen[:4]  # every pair once in four shorts
    assert analyst.next_title_variant(con, "long") == "N"
    con.execute("UPDATE experiments SET result='T adopted' WHERE id='exp007-short-title-bar'")
    assert analyst.next_title_variant(con, "short") == "T"
    con.execute("UPDATE experiments SET result='keep N' WHERE id='exp007-short-title-bar'")
    assert analyst.next_title_variant(con, "short") == "N"


def test_generate_marks_the_title_band_only_when_the_title_fits(con, cpi, sample_plan, plans_dir):
    p = new_plan(sample_plan)
    plan = planner.generate(con, client=FakeClient([json.dumps({**p, "title_bar": False})]), data={"cpi_u": (cpi, META)},
                            title_bar=True, save=False)
    assert plan["title_bar"] is True  # set by code, whatever the model wrote
    plan = planner.generate(con, client=FakeClient([json.dumps({**p, "title_bar": True})]), data={"cpi_u": (cpi, META)}, save=False)
    assert "title_bar" not in plan
    long = {**p, "titles": [p["titles"][0] + " WHEN NOBODY WAS WATCHING IT, YEAR AFTER YEAR AFTER YEAR AFTER YEAR", p["titles"][1]]}
    plan = planner.generate(con, client=FakeClient([json.dumps(long)]), data={"cpi_u": (cpi, META)}, title_bar=True, save=False)
    assert "title_bar" not in plan  # too long for the band: made without it


def _trend_file(tmp_path, topics):
    p = tmp_path / "trend_topics.json"
    p.write_text(json.dumps({"topics": topics}))
    return p


def test_topic_slot_experiment_crosses_thumbnail_and_length(con):
    from pta.agents import analyst
    assert analyst.next_topic_slot(con, "long") is None  # not registered: the planner chooses, nothing counted
    analyst.register_experiments(con)
    assert con.execute("SELECT sample_min FROM experiments WHERE id='exp008-long-topic-slot'").fetchone()[0] == 8
    seen = []
    for i in range(8):
        thumb, length, slot = analyst.next_thumb_variant(con), analyst.next_length_variant(con, "long"), analyst.next_topic_slot(con, "long")
        seen.append(thumb + length + slot)
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, thumb_variant, length_variant, topic_slot) "
                    "VALUES(?,?,'fake','SCHEDULED','long',?,?,?)", (f"k{i}", f"l{i}", thumb, length, slot))
    assert [s[2] for s in seen[:4]] == ["T", "B", "B", "T"] and seen[4:] == seen[:4]
    t = sorted(s[:2] for s in seen[:4] if s[2] == "T")
    b = sorted(s[:2] for s in seen[:4] if s[2] == "B")
    assert {x[0] for x in t} == {"A", "B"} and {x[1] for x in t} == {"S", "L"}  # each slot sees both thumbnails and both lengths
    assert {x[0] for x in b} == {"A", "B"} and {x[1] for x in b} == {"S", "L"}
    assert analyst.next_topic_slot(con, "short") is None
    con.execute("UPDATE experiments SET result='T adopted, 1.5 times' WHERE id='exp008-long-topic-slot'")
    assert analyst.next_topic_slot(con, "long") == "T"
    con.execute("UPDATE experiments SET result='no difference, keep B' WHERE id='exp008-long-topic-slot'")
    assert analyst.next_topic_slot(con, "long") == "B"


def test_rising_topic_is_picked_once_and_only_with_its_data(con, tmp_path):
    from pta.agents import analyst
    path = _trend_file(tmp_path, [
        {"id": "t1", "topic": "first", "datasets": ["cpi_electricity", "oews_metro_median"]},
        {"id": "t2", "topic": "second", "datasets": ["cpi_u"]},
    ])
    data = {"cpi_u": None}
    assert analyst.next_trend_topic(con, data, path)["id"] == "t2"  # t1's data is not on hand today
    assert analyst.next_trend_topic(con, {**data, "cpi_electricity": None, "oews_metro_median": None}, path)["id"] == "t1"
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, topic_slot, trend_id) "
                "VALUES('k','l1','fake','PUBLIC','long','T','t2')")
    assert analyst.next_trend_topic(con, data, path) is None  # each rising topic is made once
    assert analyst.next_trend_topic(con, data, tmp_path / "missing.json") is None


def test_topic_slot_falls_back_and_marks_the_plan_by_code(con, tmp_path, monkeypatch):
    from pta.agents import analyst
    analyst.register_experiments(con)
    monkeypatch.setattr(analyst, "TREND_TOPICS_PATH", _trend_file(tmp_path, [{"id": "t1", "topic": "Q?", "datasets": ["cpi_u"]}]))
    slot, trend, topic, note = analyst.topic_slot(con, "long", None, {"cpi_u": None})
    assert slot == "T" and trend["id"] == "t1" and topic.startswith("Q?") and "cpi_u" in topic and note is None
    assert analyst.topic_slot(con, "long", "by hand", {"cpi_u": None}) == (None, None, "by hand", None)
    assert analyst.topic_slot(con, "short", None, {"cpi_u": None})[0] is None
    slot, trend, topic, note = analyst.topic_slot(con, "long", None, {})  # no data for any rising topic
    assert (slot, trend, topic) == (None, None, None) and "not counted" in note
    plan = tmp_path / "p.json"
    plan.write_text(json.dumps({"video_id": "l1"}))
    analyst.mark_topic_slot(plan, "T", {"id": "t1"})
    assert json.loads(plan.read_text()) == {"video_id": "l1", "topic_slot": "T", "trend_id": "t1"}
    analyst.mark_topic_slot(plan, None, None)
    assert json.loads(plan.read_text())["trend_id"] == "t1"


def test_model_cannot_set_the_topic_slot(con, cpi, sample_plan, plans_dir, monkeypatch):
    monkeypatch.setattr(planner, "PACKAGING", False)
    monkeypatch.setattr(planner, "problems", lambda plan, con, data: ([], plan))
    p = {**new_plan(sample_plan), "format": "long", "topic_slot": "T", "trend_id": "made-up"}
    plan = json.loads(planner.generate(con, fmt="long", client=FakeClient([json.dumps(p)]), data={"cpi_u": (cpi, META)}).read_text())
    assert "topic_slot" not in plan and "trend_id" not in plan


def test_curiosity_brief_says_the_obvious_measure_must_be_in_a_line_facts():
    from pta.agents import curiosity
    pk = {"title": "t?", "promise": "p", "name": "k", "expr": "1", "value": 1.0, "decimals": 0,
          "surprise": {"kind": "flip", "naive_expr": "2", "naive_value": 2.0, "naive_says": "x"}}
    assert 'in its "facts"' in curiosity.brief(pk, "short")


def test_complete_marks_cache_breakpoints_and_prices_cache_tokens(monkeypatch):
    from pta.adapters import claude_api
    msgs = [{"role": "user", "content": "first"}, {"role": "assistant", "content": [NS(type="text", text="x")]},
            {"role": "user", "content": "fix it"}]
    sys_blocks, out = claude_api.with_cache("SYS", msgs)
    assert sys_blocks[0]["cache_control"] == {"type": "ephemeral"} and sys_blocks[0]["text"] == "SYS"
    assert out[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"} and out[-1]["content"][-1]["text"] == "fix it"
    assert msgs[-1]["content"] == "fix it"  # the caller's list is untouched
    assert "cache_control" not in str(out[:-1])
    usage = NS(input_tokens=1000, output_tokens=0, cache_creation_input_tokens=2000, cache_read_input_tokens=10000)
    assert claude_api.cost("claude-opus-5-5", usage) == pytest.approx((1000 + 2500 + 500) * 4.0 / 1e6)
    assert claude_api.cost("claude-haiku-5-5", usage) == pytest.approx((1000 + 2500 + 1000) * 0.10 / 1e6)


@pytest.mark.slow
def test_each_failed_attempt_is_kept_for_later_study(con, cpi, sample_plan, plans_dir):
    """A turned-back plan leaves its full problem list and its content in the private state, one line per attempt."""
    wrong = _wrong_caption(new_plan(sample_plan))
    c = FakeClient([json.dumps(wrong)] * 3)
    with pytest.raises(planner.PlanRejected):
        planner.generate(con, client=c, data={"cpi_u": (cpi, META)})
    assert len(c.requests) == planner.MAX_REVISIONS + 1  # recording changes no decision
    kept = [json.loads(line) for line in (config.DATA_DIR / planner.FAILED_DIR / "s002.jsonl").read_text().splitlines()]
    assert [k["attempt"] for k in kept] == [1, 2, 3]
    assert kept[0]["problems"] and kept[0]["plan"]["video_id"] == "s002"


def test_failed_attempt_record_never_raises(con, monkeypatch, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("x")
    monkeypatch.setattr(config, "DATA_DIR", blocked)  # a directory cannot be made under a file
    planner.record_failed_attempt("s999", 1, ["p"], {"a": 1})


# ---- repair hints: the usual problem kinds come back with a concrete next step, in the same revision message ----

def _hint_plan():
    return {"data_points": {"ratio": {"expr": "1+1", "value": 3.5}, "yr": {"literal": 2021}},
            "insight": {"text": "Since 2021 it rose 3.5 times", "facts": ["ratio"]},
            "script": [{"id": "hook", "say": "one two three four five", "facts": []},
                       {"id": "body", "say": "one two three", "facts": ["ratio"]}]}


def test_hint_for_a_script_over_the_limit_names_the_cut_and_the_longest_lines():
    h = planner.repair_hints(["156 spoken words, expected 80-150"], _hint_plan())
    assert len(h) == 1 and "Cut at least 6 words" in h[0] and "hook (5 words)" in h[0]


def test_hint_for_a_script_under_the_limit_asks_to_add_not_repeat():
    h = planner.repair_hints(["826 spoken words, expected 1050-1450"], _hint_plan())
    assert "Add at least 224 words" in h[0] and "do not repeat" in h[0]


def test_hint_for_the_promised_number_names_the_key_value_and_the_lines_that_count():
    h = planner.repair_hints(["the promised number (ratio) is not stated in the first 2 lines; the opening must deliver what the title promises"],
                             _hint_plan())
    assert "`ratio`" in h[0] and "3.5" in h[0] and "first 2 lines" in h[0]


def test_hint_for_insight_numbers_lists_what_to_remove_and_what_is_available():
    h = planner.repair_hints(["insight number 2021 is not backed by its facts", "insight number 2021 is not backed by its facts"], _hint_plan())
    assert len(h) == 1 and "Remove 2021" in h[0] and "ratio=3.5" in h[0]


def test_hint_for_screen_numbers_and_rotation_and_unknown_kinds():
    h = planner.repair_hints(["line c1: caption number 25 is not backed by its facts", "something never seen before"], _hint_plan())
    assert len(h) == 1 and "same line's" in h[0]
    rot = 'the last two short videos used the same datasets ["a", "b"]: build this one on a different dataset'
    assert "c" in planner.repair_hints([rot], _hint_plan(), data={"a": 1, "b": 2, "c": 3})[0]
    assert planner.repair_hints([rot], _hint_plan()) == []           # nothing else on hand: say nothing
    assert planner.repair_hints([], None) == [] and planner.repair_hints(["x"], None) == []


def test_hints_are_part_of_the_same_revision_message_and_change_no_limit(con, cpi, sample_plan, plans_dir):
    good = new_plan(sample_plan)
    c = FakeClient([json.dumps(_wrong_caption(good)), json.dumps(good)])
    planner.generate(con, client=c, data={"cpi_u": (cpi, META)})
    assert len(c.requests) == 2                                       # no extra call
    msg = str(c.requests[1]["messages"][-1]["content"])
    assert "caption number 25" in msg and "How to fix the usual ones" in msg
    assert planner.MAX_REVISIONS == 2
