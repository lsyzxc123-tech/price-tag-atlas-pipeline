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


MAIN_ONLY = [{"name": "main", "type": "branch"}]


def env_doc(*reviewers, kind="required_reviewers", bypass=False, dbp=None):
    return {"name": owner_gate.OWNER_ENV, "can_admins_bypass": bypass,
            "deployment_branch_policy": {"protected_branches": False, "custom_branch_policies": True} if dbp is None else dbp,
            "protection_rules": [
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
    assert owner_gate.decide(env_doc("own"), "own", MAIN_ONLY)[0] is True
    assert owner_gate.decide(env_doc("someone"), "own", MAIN_ONLY)[0] is False
    assert owner_gate.decide(env_doc(), "own", MAIN_ONLY)[0] is False


@pytest.mark.parametrize("doc", [None, {}, {"protection_rules": []}, {"protection_rules": None}, "text",
                                 env_doc("own", kind="wait_timer"), env_doc("own", kind="branch_policy")])
def test_an_environment_without_the_rule_stops(doc):
    """GitHub creates a missing environment with no rules: that must not count as approval."""
    assert owner_gate.decide(doc, "own", MAIN_ONLY)[0] is False


def test_a_team_reviewer_does_not_stand_in_for_the_owner():
    doc = {"protection_rules": [{"type": "required_reviewers", "reviewers": [{"type": "Team", "reviewer": {"login": "own"}}]}]}
    assert owner_gate.decide(doc, "own", MAIN_ONLY)[0] is False


def test_another_reviewer_next_to_the_owner_stops():
    """Any listed reviewer can approve: a second user means someone else can approve release or retire."""
    ok, why = owner_gate.decide(env_doc("own", "other"), "own", MAIN_ONLY)
    assert ok is False and "only" in why


def test_a_team_next_to_the_owner_stops():
    doc = env_doc("own")
    doc["protection_rules"][0]["reviewers"].append({"type": "Team", "reviewer": {"slug": "ops"}})
    assert owner_gate.decide(doc, "own", MAIN_ONLY)[0] is False


@pytest.mark.parametrize("bypass", [True, None, "false"])
def test_admin_bypass_or_unknown_stops(bypass):
    assert owner_gate.decide(env_doc("own", bypass=bypass), "own", MAIN_ONLY)[0] is False
    doc = env_doc("own"); del doc["can_admins_bypass"]
    assert owner_gate.decide(doc, "own", MAIN_ONLY)[0] is False


@pytest.mark.parametrize("dbp", [None, {}, {"protected_branches": True, "custom_branch_policies": False},
                                 {"protected_branches": False, "custom_branch_policies": False},
                                 {"protected_branches": True, "custom_branch_policies": True}])
def test_environment_open_to_every_branch_stops(dbp):
    doc = env_doc("own"); doc["deployment_branch_policy"] = dbp
    assert owner_gate.decide(doc, "own", MAIN_ONLY)[0] is False


@pytest.mark.parametrize("policies", [None, [], "x", [{"name": "dev", "type": "branch"}], [{"name": "main*", "type": "branch"}],
                                      [{"name": "main", "type": "tag"}], [{"name": "main"}], MAIN_ONLY + [{"name": "dev", "type": "branch"}],
                                      ["main"]])
def test_branch_rule_must_be_exactly_main(policies):
    assert owner_gate.decide(env_doc("own"), "own", policies)[0] is False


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


def _run_main(monkeypatch, capsys, responses):
    """Run the script as the job does, with GitHub's two answers (environment, branch policies) served from `responses`."""
    import io
    import json
    import runpy
    monkeypatch.setenv("REPO", "own/repo")
    monkeypatch.setenv("OWNER", "own")
    urls = []

    def fake(req, timeout=0):
        urls.append(req.full_url)
        key = "policies" if req.full_url.endswith("/deployment-branch-policies") else "env"
        if isinstance(responses[key], Exception):
            raise responses[key]
        return io.BytesIO(json.dumps(responses[key]).encode())
    monkeypatch.setattr(owner_gate.urllib.request, "urlopen", lambda r, timeout=0: fake(r, timeout))
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts" / "owner_gate.py"), run_name="__main__")
    return e.value.code, urls


def test_the_job_reads_the_environment_and_its_branch_rules(monkeypatch, capsys):
    code, urls = _run_main(monkeypatch, capsys, {"env": env_doc("own"), "policies": {"branch_policies": MAIN_ONLY}})
    assert code == 0 and len(urls) == 2 and urls[1].endswith("/environments/owner-acts/deployment-branch-policies")


def test_the_job_stops_when_the_branch_rules_cannot_be_read_or_allow_more(monkeypatch, capsys):
    assert _run_main(monkeypatch, capsys, {"env": env_doc("own"), "policies": OSError("x")})[0] == 1
    assert _run_main(monkeypatch, capsys, {"env": env_doc("own"), "policies": {"branch_policies": []}})[0] == 1
    assert _run_main(monkeypatch, capsys, {"env": env_doc("own", "other"), "policies": {"branch_policies": MAIN_ONLY}})[0] == 1


@pytest.mark.parametrize("owner", ["", None])
def test_an_unknown_owner_stops(owner):
    assert owner_gate.decide(env_doc(""), owner, MAIN_ONLY)[0] is False


def test_the_gate_script_gets_what_it_needs_from_the_job():
    step = next(st for st in WF["jobs"]["owner_gate"]["steps"] if st.get("run") == "python3 scripts/owner_gate.py")
    for key in ("REPO", "OWNER", "GH_READ"):
        assert key in step["env"]



def test_nothing_of_an_approval_survives_outside_its_attempt():
    """A new dispatch (the safe re-request after a cancelled pending run) must ask again: the gate job keeps no cache,
    artifact or variable that a later run could read as 'already approved'."""
    gate = WF["jobs"]["owner_gate"]
    uses = [st.get("uses", "") for st in gate["steps"]]
    assert not any(("cache" in u or "artifact" in u) for u in uses)
    assert set(gate["outputs"]) == {"attempt"}
    text = str(gate)
    assert "gh variable" not in text and "GITHUB_ENV" not in text


def test_a_cancelled_or_failed_gate_never_starts_the_run():
    """If the waiting run is cancelled (GitHub keeps one pending per concurrency group), the result is 'no run', never 'run'."""
    run_if = WF["jobs"]["run"]["if"]
    assert "!cancelled()" in run_if
    assert "needs.owner_gate.result == 'failure'" not in run_if and "always()" not in run_if
    assert "needs.owner_gate.result == 'cancelled'" not in run_if
