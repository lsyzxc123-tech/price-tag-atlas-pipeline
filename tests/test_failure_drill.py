"""Failure drill: fake API, throwaway databases and local git remotes only (no network, no cost, no real state).

Each test pins what the code does today when a run is cut short, so a later change shows up as a failing test.
Where today's behaviour is a gap (not a bug in a rule, but a place where cost or a failure goes unrecorded) the
test name starts with `gap_` in its docstring: the assertion states the gap, and fixing it means changing that
assertion on purpose. Nothing here is a production change.
"""
import copy
import json
import sqlite3
import threading
from types import SimpleNamespace as NS

import pytest
import yaml

import test_state_sh as ss
from pta.adapters import claude_api
from pta.agents import daily, failstats, planner
from pta.core import budget, config, db, jobs

from test_planner import Ctx, FakeClient, _ctx, plans_dir  # noqa: F401  (fixtures re-used)


class Dies(FakeClient):
    """A client whose request fails in flight (connection cut) after `ok` good replies."""

    def __init__(self, replies, ok=0, exc=ConnectionError("connection cut"), **kw):
        super().__init__(replies, **kw)
        self.ok, self.exc, self.calls = ok, exc, 0

    def stream(self, **kw):
        self.calls += 1
        if self.calls > self.ok:
            raise self.exc
        return super().stream(**kw)


def api_rows(con):
    return con.execute("SELECT video_id, usd FROM cost_ledger WHERE provider='anthropic' ORDER BY id").fetchall()


def new_plan(sample_plan):
    p = copy.deepcopy(sample_plan)
    for dp in p["data_points"].values():
        dp.pop("value", None) if "expr" in dp else None
    return p


def fetch(ds, con):
    return {"title": "CPI-U", "publisher": "BLS", "caveats": "", "is_primary_source": True, "primary_check": None, "last": "2026-09"} if ds == "cpi_u" else (_ for _ in ()).throw(RuntimeError("blocked"))


# 1. the call dies in flight -------------------------------------------------------------------------------------

def test_call_cut_in_flight_writes_no_ledger_row_and_raises_out_of_the_run(env, con, plans_dir, monkeypatch):
    """gap_1: a request that fails after the API may have billed it leaves no ledger row (cost invisible), and the
    exception is not one of Disabled/Refused/BudgetExceeded, so daily.run does not stop cleanly: it raises, no run
    record is written and nothing is sent to the owner."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    c = Dies([], ok=0)
    with pytest.raises(ConnectionError):
        daily.run(con, env="dev", client=c, tts=None, fetch=fetch)
    assert api_rows(con) == []
    assert not list((config.DATA_DIR / "runs").glob("*.json"))  # no run record of the dead run


def test_refused_reply_is_billed_and_stops_the_run_cleanly(env, con, plans_dir):
    c = FakeClient(["{}"], stop="refusal")
    r = daily.run(con, env="dev", client=c, fetch=fetch)
    assert r["result"] == "HOLD" and "declined" in r["reason"]
    assert len(api_rows(con)) == 1 and api_rows(con)[0]["usd"] > 0
    assert list((config.DATA_DIR / "runs").glob("*.json"))


# 2. cut after one good paid reply -------------------------------------------------------------------------------

def test_cut_on_the_second_call_keeps_the_first_calls_cost(con, plans_dir, sample_plan):
    bad = new_plan(sample_plan)
    bad["sources"] = [{"dataset": "made_up"}]  # the first reply is rejected, so a second call (the revision) is made
    c = Dies([json.dumps(bad)], ok=1)
    with pytest.raises(ConnectionError):
        planner.generate(con, client=c)
    assert len(api_rows(con)) == 1  # the paid call is kept, the dead one is not there
    assert con.execute("SELECT COUNT(*) FROM scripts").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM lessons").fetchone()[0] == 0  # and no failure record for the half-done plan


# 3. rejected plans reuse the video id ------------------------------------------------------------------------

def test_rejected_plans_share_one_video_id_so_the_per_video_cap_counts_every_attempt(con, plans_dir, sample_plan):
    """gap_3: a rejected plan writes no plan file and no scripts row, so next_id() gives the next attempt the same id.
    Costs of every rejected attempt pile up on that id and the per-video cap ($3) ends the day's remakes early."""
    bad = new_plan(sample_plan)
    bad["sources"] = [{"dataset": "made_up"}]
    big = (60000, 14000)  # ~$0.52 a call
    c = FakeClient([json.dumps(bad)] * 12, usage=big)
    ids = []
    for _ in range(3):
        try:
            planner.generate(con, client=c)
        except planner.PlanRejected:
            ids.append("rejected")
        except budget.BudgetExceeded as e:
            ids.append("cap" if "per-video cap" in str(e) else str(e))
            break
    vids = {r["video_id"] for r in api_rows(con)}
    assert len(vids) == 1  # one id for every attempt
    assert ids[-1] == "cap" and ids.count("rejected") < 3  # a later round stops on the video cap, not on its own rules
    lessons = con.execute("SELECT video_id, kind FROM lessons WHERE kind='planner_reject'").fetchall()
    assert len(lessons) == ids.count("rejected")  # the capped round left no failure record at all


# 4. budget stop leaves no failure record -----------------------------------------------------------------------

def test_budget_stop_is_a_hold_with_a_run_record_but_not_counted_by_failstats(env, con, plans_dir):
    budget.record(con, "anthropic", config.CAP_PER_DAY)  # today's cap is spent
    c = FakeClient([])
    r = daily.run(con, env="dev", client=c, fetch=fetch)
    assert r["result"] == "HOLD" and "daily cap" in r["reason"]
    assert c.requests == [] and len(api_rows(con)) == 1  # nothing new was paid or recorded
    assert list((config.DATA_DIR / "runs").glob("*.json"))
    assert failstats.tally(con) == []  # gap_4: a cap stop never shows in the failure counts
    assert con.execute("SELECT COUNT(*) FROM lessons").fetchone()[0] == 0


# 5. two runs at once ---------------------------------------------------------------------------------------------

def test_two_calls_that_pass_the_cap_check_together_can_overshoot_it(env, tmp_path):
    """gap_5: check and record are two steps with the call between them, with no reservation. Two runs on the same
    database that both pass `check` before either records can spend past the cap. In production the Actions group
    `pta-state` and the state lease keep a second run out; this shows what they are the only protection for."""
    path = tmp_path / "data" / "shared.sqlite"
    a = db.connect(path)
    a.execute("INSERT INTO cost_ledger(ts, provider, usd) VALUES(date('now','start of month'), 'anthropic', ?)", (config.CAP_LLM_MONTH - 0.7,))
    a.commit()  # earlier this month, so only the monthly cap is tight: room for one ~$0.52 call, not two
    gate = threading.Barrier(2, timeout=10)

    class Both(FakeClient):
        def stream(self, **kw):
            gate.wait()  # both have passed the cap check
            return super().stream(**kw)

    def one():
        claude_api.complete(db.connect(path), "s", [{"role": "user", "content": "x"}], client=Both(["{}"], usage=(60000, 14000)))

    out = [threading.Thread(target=one) for _ in range(2)]
    for t in out:
        t.start()
    for t in out:
        t.join(15)
    month = a.execute("SELECT SUM(usd) FROM cost_ledger WHERE provider='anthropic'").fetchone()[0]
    assert month > config.CAP_LLM_MONTH  # overshoot happened
    assert a.execute("SELECT COUNT(*) FROM cost_ledger WHERE provider='anthropic'").fetchone()[0] == 3  # the old row and both new ones


def test_daily_workflow_serialises_runs_and_never_cancels_one_midway():
    wf = yaml.safe_load(open(config.ROOT / ".github" / "workflows" / "daily.yml"))
    assert wf["concurrency"] == {"group": "pta-state", "cancel-in-progress": False}


def test_second_production_claim_the_same_day_is_open_only_until_a_video_exists(con):
    first = daily.claim_production_day(con)
    assert first and daily.claim_production_day(con) == first  # nothing uploaded and no fails: the day stays open (by design)
    for _ in range(daily.MAX_FAILS_PER_DAY):
        daily.bump_fails(con, first)
    assert daily.claim_production_day(con) is None


# 6. a crash leaves a job RUNNING ------------------------------------------------------------------------------

def test_a_job_left_running_by_a_crash_is_run_again_not_skipped(con):
    calls = []
    jobs.run_once(con, "s001", "render", ["h"], lambda: calls.append(1))
    con.execute("UPDATE jobs SET status='RUNNING', finished_at=NULL")  # what a kill during fn leaves
    con.commit()
    ran, _ = jobs.run_once(con, "s001", "render", ["h"], lambda: calls.append(2))
    row = con.execute("SELECT status, attempts FROM jobs").fetchone()
    assert ran and calls == [1, 2] and row["status"] == "DONE" and row["attempts"] == 2


# 7. state.sh: run killed before save ----------------------------------------------------------------------------

@pytest.fixture
def e(tmp_path):
    return ss.Env(tmp_path)


def count(path):
    c = sqlite3.connect(path)
    n = c.execute("SELECT COUNT(*) FROM cost_ledger").fetchone()[0]
    c.close()
    return n


def test_killed_run_spend_is_not_in_the_saved_state_after_the_owner_takes_over(e):
    """gap_7: a run that paid and was killed before save: the lease holds the next run back (correct), but the rows it wrote
    only existed on the dead runner. After the owner takes the lease over, the saved ledger is the old one, so the
    spend can be compared only against the provider's console, not against anything in the state."""
    e.seed_remote_state(ledger_rows=3)
    assert e.run("restore", RUN_ID="100").returncode == 0
    ss.edit(e, ss.ADD_ROW)
    ss.edit(e, ss.ADD_ROW)  # the run paid twice
    (e.work / ".state_restore").unlink()  # killed: no save, work dir gone with the runner
    lease = e.sha("pta-state-open")
    blocked = e.run("restore", RUN_ID="101")
    assert blocked.returncode != 0 and f"PTA_STATE_RECONCILE=100@{lease[:12]}" in blocked.stderr
    fresh = ss.Env(e.tmp / "again")
    fresh.remote = e.remote
    fresh.ops = e.ops
    fresh.env["PTA_OPS_DIR"] = str(e.ops)
    taken = fresh.run("restore", RUN_ID="101", PTA_STATE_RECONCILE=f"100@{lease[:12]}", PTA_STATE_RECONCILE_EVIDENCE="drill: console compared")
    assert taken.returncode == 0, taken.stderr
    assert count(fresh.db()) == 3  # the two paid rows are gone


def test_save_while_the_old_lease_is_still_held_by_a_running_run_is_refused(e):
    e.seed_remote_state(ledger_rows=2)
    assert e.run("restore", RUN_ID="100").returncode == 0
    ss.edit(e, ss.ADD_ROW)
    # a second runner starts while the first is still working: the lease is create-only
    other = ss.Env(e.tmp / "second")
    other.remote, other.ops = e.remote, e.ops
    other.env["PTA_OPS_DIR"] = str(e.ops)
    r = other.run("restore", RUN_ID="101", STUB_RUN_STATUS="in_progress")
    assert r.returncode != 0 and "PTA_STATE_RECONCILE" in r.stderr
    taken = other.run("restore", RUN_ID="101", STUB_RUN_STATUS="in_progress",
                      PTA_STATE_RECONCILE=f"100@{e.sha('pta-state-open')[:12]}", PTA_STATE_RECONCILE_EVIDENCE="x")
    assert taken.returncode != 0 and "not finished" in taken.stderr  # not even the owner's variable opens it while run 100 is live
    assert e.run("save").returncode == 0  # and the first run still saves its own work
    assert "pta-state-open" not in e.branches()
