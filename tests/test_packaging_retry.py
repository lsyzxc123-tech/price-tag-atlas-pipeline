"""A title-step reply cut off at the token allowance used to stop the video number with "packaging reply is not JSON". The step now
asks once more with a larger allowance, and reads the first JSON object even when prose with braces follows it. Replayed answers only:
no model call."""
import json
from types import SimpleNamespace as NS

import pytest

from pta.agents import planner
from pta.core import budget
from test_planner import META, Ctx, _ctx  # noqa: F401  (fixture)
from test_packaging import candidates


class Replay:
    """Like FakeClient, but each canned reply carries its own stop reason."""

    def __init__(self, replies, out_tokens=3000):
        self.replies, self.out, self.requests = list(replies), out_tokens, []
        self.messages = self.beta = self

    def stream(self, **kw):
        self.requests.append(kw)
        text, stop = self.replies.pop(0)
        msg = NS(content=[NS(type="text", text=text)], stop_reason=stop, usage=NS(input_tokens=3800, output_tokens=self.out))
        return Ctx(msg)


def decide(con, cpi, client):
    return planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, client)


def cut_off():
    return candidates()[:700], "max_tokens"


def test_a_reply_cut_off_at_the_allowance_is_asked_for_again_with_a_larger_one(con, cpi):
    c = Replay([cut_off(), (candidates(), "end_turn")])
    pk = decide(con, cpi, c)
    assert pk["title"] == "Your $100 bill quietly lost $23"
    assert [r["max_tokens"] for r in c.requests] == [planner.PACKAGING_TOKENS, int(planner.PACKAGING_TOKENS * planner.PACKAGING_RETRY_X)]
    assert con.execute("SELECT COUNT(*) FROM cost_ledger WHERE provider='anthropic' AND video_id='s009'").fetchone()[0] == 2  # both calls are on the books


def test_a_reply_that_is_not_json_gets_the_same_single_retry(con, cpi):
    c = Replay([("Sorry, here are some ideas in prose.", "end_turn"), (candidates(), "end_turn")])
    assert decide(con, cpi, c)["title"] == "Your $100 bill quietly lost $23" and len(c.requests) == 2


def test_the_retry_is_bounded_to_one_extra_call(con, cpi):
    c = Replay([cut_off(), cut_off(), (candidates(), "end_turn")])
    assert decide(con, cpi, c) is None  # same outcome as before the fix when it never works: no title, plan written without the step
    assert len(c.requests) == 2 and len(c.replies) == 1


def test_enforced_gate_still_rejects_after_the_one_retry(con, cpi, monkeypatch):
    monkeypatch.setattr(planner.packscore, "gate", lambda *a, **k: {"mode": "enforce", "pass_score": 60, "candidates": 5, "studio_titles": 0})
    c = Replay([cut_off(), cut_off()])
    with pytest.raises(planner.PlanRejected, match="not JSON"):
        decide(con, cpi, c)
    assert len(c.requests) == 2


def test_the_retry_still_goes_through_the_budget_check(con, cpi, monkeypatch):
    c = Replay([cut_off(), (candidates(), "end_turn")])

    def check(*a, **k):
        if c.requests:  # the second call is refused by the cap
            raise budget.BudgetExceeded("per-video cap")
    monkeypatch.setattr(budget, "check", check)
    with pytest.raises(budget.BudgetExceeded):
        decide(con, cpi, c)
    assert len(c.requests) == 1


def test_parse_reads_the_first_object_even_with_braces_in_prose_after_it():
    obj = {"candidates": [], "pick": 0}
    assert planner.parse("```json\n" + json.dumps(obj) + "\n```\nNote: use {title} as the frame.") == obj
    with pytest.raises(ValueError):
        planner.parse("no braces at all")
    assert planner.parse('Use {title} as the frame. {"pick": 1}') == {"pick": 1}  # a brace in prose BEFORE the object
    with pytest.raises(ValueError):
        planner.parse('{"candidates": [{"title": "cut off')
    with pytest.raises(ValueError, match="cut off"):  # a finished inner object of a cut-off reply is not the answer
        planner.parse('{"candidates": [{"title": "a", "key": {"name": "k"}}, {"title": "b", "ke')
