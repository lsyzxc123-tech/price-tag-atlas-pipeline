"""Publishing, deleting, rewriting and restarting wait for the owner's approval on the run page (no network, no cost).

Owner audit 2026-12-11: the token that starts the daily workflow from outside can start any workflow with any input, and the
owner switch PTA_AUTORUN is normally on, so these inputs needed nothing more than a dispatch."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import owner_gate  # noqa: E402
import run_guard  # noqa: E402

WF = yaml.safe_load((ROOT / ".github" / "workflows" / "daily.yml").read_text())
INPUT = {"RELEASE": "release", "RETIRE": "retire", "REDO": "redo", "REDESCRIBE": "redescribe", "RESUME": "resume"}


def env_doc(*reviewers, kind="required_reviewers"):
    return {"name": owner_gate.OWNER_ENV, "protection_rules": [
        {"type": kind, "reviewers": [{"type": "User", "reviewer": {"login": r}} for r in reviewers]}]}


def test_every_owner_act_of_the_guard_goes_through_the_gate():
    """The gate's input list is the run guard's list: a new owner act cannot skip the approval."""
    assert set(INPUT) == set(run_guard.OWNER_ACTS)
    gate_if = WF["jobs"]["owner_gate"]["if"]
    run_if = WF["jobs"]["run"]["if"]
    for name in INPUT.values():
        assert f"inputs.{name} != ''" in gate_if
        assert f"inputs.{name} == ''" in run_if  # a skipped gate lets the run start only when no owner act was asked for


def test_the_run_needs_the_gate_and_the_gate_sits_in_the_owner_environment():
    gate, run = WF["jobs"]["owner_gate"], WF["jobs"]["run"]
    assert gate["environment"] == owner_gate.OWNER_ENV
    assert run["needs"] == "owner_gate"
    assert "needs.owner_gate.result == 'success'" in run["if"] and "!cancelled()" in run["if"]
    assert "secrets." not in str(gate)  # the gate job carries no secret
    steps = gate["steps"]
    assert any(st.get("run") == "python3 scripts/owner_gate.py" for st in steps)
    assert steps[-1].get("id") == "approved"  # the attempt is recorded only after the gate script passed


def test_the_gate_runs_only_on_main():
    assert "github.ref == 'refs/heads/main'" in WF["jobs"]["owner_gate"]["if"]


def test_an_approval_is_not_reused_by_a_partial_rerun():
    """Re-running only the failed run job keeps the gate's earlier result; the run must see the same attempt."""
    assert WF["jobs"]["owner_gate"]["outputs"]["attempt"] == "${{ steps.approved.outputs.attempt }}"
    run_if = WF["jobs"]["run"]["if"]
    assert ("needs.owner_gate.result == 'success' && needs.owner_gate.outputs.attempt == format('{0}', github.run_attempt)"
            in run_if)


def test_a_run_waiting_for_the_owner_does_not_hold_the_shared_state():
    assert "concurrency" not in WF
    assert WF["jobs"]["run"]["concurrency"] == {"group": "pta-state", "cancel-in-progress": False}
    assert "concurrency" not in WF["jobs"]["owner_gate"]


def test_gate_passes_only_with_the_owner_as_required_reviewer():
    assert owner_gate.decide(env_doc("own"), "own")[0] is True
    assert owner_gate.decide(env_doc("someone"), "own")[0] is False
    assert owner_gate.decide(env_doc(), "own")[0] is False


@pytest.mark.parametrize("doc", [None, {}, {"protection_rules": []}, {"protection_rules": None}, "text",
                                 env_doc("own", kind="wait_timer"), env_doc("own", kind="branch_policy")])
def test_an_environment_without_the_rule_stops(doc):
    """GitHub creates a missing environment with no rules: that must not count as approval."""
    assert owner_gate.decide(doc, "own")[0] is False


def test_a_team_reviewer_does_not_stand_in_for_the_owner():
    doc = {"protection_rules": [{"type": "required_reviewers", "reviewers": [{"type": "Team", "reviewer": {"login": "own"}}]}]}
    assert owner_gate.decide(doc, "own")[0] is False


def test_a_read_error_stops(monkeypatch, capsys):
    monkeypatch.setenv("REPO", "own/repo")
    monkeypatch.setenv("OWNER", "own")

    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(owner_gate.urllib.request, "urlopen", boom)
    import runpy
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts" / "owner_gate.py"), run_name="__main__")
    assert e.value.code == 1
