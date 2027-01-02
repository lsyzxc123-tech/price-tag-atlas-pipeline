"""Calls per stage per video (pta.core.stagecap). Fake client only: no network, no cost. Cap values here are test values."""
import json
from types import SimpleNamespace as NS

import pytest

from pta.adapters import claude_api
from pta.agents import stalled
from pta.core import budget, config, stagecap
from test_stalled import _saved, flow  # noqa: F401  (fixture: a daily run with the paid steps replaced)

SYS, MSG = "s" * 300, [{"role": "user", "content": "q" * 300}]
MODEL = "claude-sonnet-5-5"


class Ctx:
    def __init__(self, msg): self.msg = msg
    def __enter__(self): return NS(get_final_message=lambda: self.msg)
    def __exit__(self, *a): return False


class Client:
    def __init__(self):
        self.calls = 0
        self.messages = self.beta = self

    def stream(self, **kw):
        self.calls += 1
        return Ctx(NS(content=[NS(type="text", text="{}")], stop_reason="end_turn", model=None,
                      usage=NS(input_tokens=100, output_tokens=100)))


@pytest.fixture()
def caps(tmp_path, monkeypatch):
    """Write the settings file the module reads; returns a setter."""
    path = tmp_path / "stage_caps.json"
    monkeypatch.setattr(stagecap, "PATH", path)

    def set_(mode, caps=None, raw=None):
        path.write_text(raw if raw is not None else json.dumps({"mode": mode, "caps": caps or {}}))
    return set_


def call(con, client, vid="s001", stage="script"):
    return claude_api.complete(con, SYS, MSG, max_tokens=500, client=client, model_id=MODEL, video_id=vid, stage=stage)


def rows(con, vid="s001"):
    return con.execute("SELECT COUNT(*) FROM cost_ledger WHERE video_id=?", (vid,)).fetchone()[0]


def test_the_engine_sample_is_off_and_has_no_values():
    s = stagecap.settings(config.ROOT / "ops.sample" / "config" / "stage_caps.json")
    assert s == {"mode": "off", "caps": {}}


def test_missing_or_broken_settings_mean_off(caps, tmp_path):
    assert stagecap.settings(tmp_path / "nope.json")["mode"] == "off"
    caps(None, raw="{not json")
    assert stagecap.settings()["mode"] == "off"
    caps(None, raw=json.dumps({"mode": "ENFORCE!", "caps": {"script": 1}}))
    assert stagecap.settings()["mode"] == "off"
    caps("enforce", {"script": 0, "review": "3", "packaging": True, "summary": 2})
    assert stagecap.settings()["caps"] == {"summary": 2}  # only whole numbers of 1 or more count


def test_off_changes_nothing(con, caps):
    caps("off", {"script": 1})
    c = Client()
    for _ in range(4):
        call(con, c)
    assert c.calls == 4 and rows(con) == 4 and stalled.load(con) == {}


def test_enforce_refuses_the_call_past_the_cap_before_it_is_sent_and_holds_the_video(con, caps):
    caps("enforce", {"script": 2})
    c = Client()
    call(con, c); call(con, c)
    with pytest.raises(stagecap.StageCapReached) as e:
        call(con, c)
    assert isinstance(e.value, budget.BudgetExceeded)  # every caller that stops on a budget stop stops here too
    assert str(e.value).startswith("stage cap: script has made 2 of 2")
    assert c.calls == 2 and rows(con) == 2  # nothing sent, nothing written to the ledger
    st = stalled.load(con)["s001"]
    assert st.closed and st.reason.startswith("stage cap")
    with pytest.raises(stagecap.StageCapReached):  # held: no other stage may spend on it either
        call(con, c, stage="packaging")
    assert c.calls == 2


def test_other_videos_unlisted_stages_and_calls_without_a_video_are_not_capped(con, caps):
    caps("enforce", {"script": 1})
    c = Client()
    call(con, c)
    call(con, c, stage="review"); call(con, c, stage="review")  # review is not listed
    call(con, c, vid="s002")
    claude_api.complete(con, SYS, MSG, max_tokens=500, client=c, model_id=MODEL, video_id=None, stage="script")
    claude_api.complete(con, SYS, MSG, max_tokens=500, client=c, model_id=MODEL, video_id=None, stage="script")
    assert c.calls == 6 and stalled.load(con) == {}


def test_a_reservation_row_counts_as_a_call(con, caps):
    """A write-ahead reservation (reserved=1, stage name still last in the note) is a call whose cost is not settled yet."""
    caps("enforce", {"script": 2})
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, reserved, note) VALUES('anthropic','s001',0.4,1,?)",
                (f"{MODEL} PENDING est script",))
    con.commit()
    c = Client()
    call(con, c)
    with pytest.raises(stagecap.StageCapReached):
        call(con, c)
    assert c.calls == 1


def test_the_count_reads_the_stage_at_the_end_of_the_note_only(con):
    for note in (f"{MODEL} in=1 out=1 script", f"{MODEL} in=1 out=1 review", "script draft packaging", "test"):
        con.execute("INSERT INTO cost_ledger(provider, video_id, usd, note) VALUES('anthropic','s001',0.1,?)", (note,))
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, note) VALUES('telegram','s001',0,'x script')")
    con.commit()
    assert [stagecap.count(con, "s001", s) for s in ("script", "review", "packaging")] == [1, 1, 1]


def test_shadow_logs_but_never_refuses_or_holds(con, caps, caplog):
    caps("shadow", {"script": 1})
    c = Client()
    for _ in range(3):
        call(con, c)
    assert c.calls == 3 and stalled.load(con) == {}
    assert sum("would hold: stage cap" in r.getMessage() for r in caplog.records) == 2


def test_a_number_closed_for_another_reason_keeps_its_first_reason(con, caps):
    states = stalled.load(con)
    stalled.close_for_cap(states, "s001")
    stalled.save(con, states)
    caps("enforce", {"script": 1})
    con.execute("INSERT INTO cost_ledger(provider, video_id, usd, note) VALUES('anthropic','s001',0.1,'m script')")
    con.commit()
    with pytest.raises(stagecap.StageCapReached):
        call(con, Client())
    assert stalled.load(con)["s001"].reason == stalled.CAP_REASON


def test_daily_run_holds_with_the_reason_and_the_next_run_starts_a_new_number(flow, con, caps):  # noqa: F811
    seen, behaviour, run, plans = flow
    caps("enforce", {"script": 2})
    for _ in range(2):  # an earlier day already made the stage's allowed calls on s001
        con.execute("INSERT INTO cost_ledger(provider, video_id, usd, note) VALUES('anthropic','s001',0.2,'m in=1 out=1 script')")
    con.commit()
    behaviour["fn"] = lambda con, vid: (stagecap.check(con, vid, "script"), _saved(plans, vid))[1]  # the paid call's gate
    out = run("2026-12-15")
    assert out["result"] == "HOLD" and out["reason"].startswith("planner: stage cap") and out["attempts"] == 1
    assert not seen["published"] and stalled.closed_ids(stalled.load(con)) == {"s001"}
    assert rows(con) == 2  # its cost and record stay; nothing was spent by the refused call
    out = run("2026-12-16")
    assert out["result"] == "OK" and seen["published"] == ["s002"]
