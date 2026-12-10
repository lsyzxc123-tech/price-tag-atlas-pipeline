"""PTA_AUTORUN cannot be bypassed by PTA_ENV, an input-less dispatch or a forced prod (no network, no cost)."""
import sys
from pathlib import Path

import pytest
import yaml

from pta.adapters import claude_api
from pta.agents import daily, publisher
from pta.core import config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_guard  # noqa: E402


def d(**kw):
    return run_guard.decide({k.upper(): v for k, v in kw.items()})[0]


def test_production_schedules_need_the_switch():
    assert d(event="schedule", schedule="17 21 * * *", autorun="") == "stop"
    assert d(event="schedule", schedule="50 21 * * *", autorun="false") == "stop"
    assert d(event="schedule", schedule="17 21 * * *", autorun="true") == "run"
    assert d(event="schedule", schedule="35 12 * * *", autorun="") == "run"  # publish check only reads


@pytest.mark.parametrize("autorun", ["true", "false", ""])
def test_an_input_less_dispatch_is_never_accepted(autorun):
    """It cannot be told from the automatic call, so it is not one: a call names itself, whatever the switch says."""
    assert d(event="workflow_dispatch", autorun=autorun) == "stop"
    assert d(event="workflow_dispatch", autorun=autorun, topic="  ", test="") == "stop"


def test_arbitrary_input_is_not_the_owners_approval_to_spend():
    for k in ("topic", "format", "redo", "release", "redescribe", "retire", "resume"):
        assert d(event="workflow_dispatch", autorun="false", **{k: "x"}) == "stop", k
        assert d(event="workflow_dispatch", autorun="", **{k: "x"}) == "stop", k
        assert d(event="workflow_dispatch", autorun="true", **{k: "x"}) == "run", k
    assert d(event="workflow_dispatch", autorun="false", test="no") == "stop"  # only test=yes says "manual test"
    assert d(event="workflow_dispatch", autorun="true", production="maybe") == "stop"


def test_an_explicit_manual_test_may_spend_only_on_a_test_run():
    for k in ("topic", "format"):
        assert d(event="workflow_dispatch", autorun="false", test="yes", **{k: "x"}) == "run", k
    assert d(event="workflow_dispatch", autorun="", test="yes") == "run"


@pytest.mark.parametrize("autorun", ["false", ""])
@pytest.mark.parametrize("act", ["release", "retire", "redo", "redescribe", "resume"])
def test_test_yes_does_not_stand_in_for_publish_delete_rewrite_or_restart(autorun, act):
    assert d(event="workflow_dispatch", autorun=autorun, test="yes", **{act: "s003"}) == "stop"
    assert d(event="workflow_dispatch", autorun=autorun, **{act: "s003"}) == "stop"
    assert d(event="workflow_dispatch", autorun="true", **{act: "s003"}) == "run"


def test_read_only_operations_run_without_the_switch_only_with_a_valid_value():
    for k in ("confirm", "audit", "verdict"):
        assert d(event="workflow_dispatch", autorun="", **{k: "yes"}) == "run", k
    assert d(event="workflow_dispatch", autorun="", chapters="l005") == "run"
    assert d(event="workflow_dispatch", autorun="", metric="l005 impressionsCtr 4.2") == "run"
    assert d(event="workflow_dispatch", autorun="", confirm="yes", topic="x") == "stop"  # a read-only name does not carry a spending input
    assert d(event="workflow_dispatch", autorun="", confirm="yes", test="yes") == "stop"


@pytest.mark.parametrize("autorun", ["true", "false", ""])
@pytest.mark.parametrize("k,bad", [("confirm", "no"), ("confirm", "YES "), ("audit", "true"), ("verdict", "1"), ("chapters", "x"),
                                   ("metric", "l005 impressionsCtr"), ("metric", "$(id)")])
def test_an_invalid_read_only_value_never_falls_through_to_the_ordinary_production_path(autorun, k, bad):
    assert d(event="workflow_dispatch", autorun=autorun, **{k: bad}) == "stop"


def test_the_workflow_also_refuses_an_unrecognised_operation_value():
    """Second line: the Run step's last branch (ordinary production) refuses a confirm, verdict or audit value that is not yes."""
    text = (ROOT / ".github" / "workflows" / "daily.yml").read_text()
    last = text.split("          else\n            # an operation input with a value no branch above accepted", 1)[1].split("pta run-daily", 1)[0]
    assert '[ -z "$CONFIRM$VERDICT$AUDIT" ] ||' in last and "exit 2" in last


def test_production_yes_and_unknown_triggers_stop_without_the_switch():
    assert d(event="workflow_dispatch", autorun="", production="yes") == "stop"
    assert d(event="workflow_dispatch", autorun="", production="yes", test="yes") == "stop"
    assert d(event="workflow_dispatch", autorun="true", production="yes") == "run"
    assert d(event="push", autorun="true") == "stop"


def eval_app_env(expr, *, autorun, pta_env, event="workflow_dispatch", schedule="", production=""):
    """Evaluate the workflow's APP_ENV expression the way Actions does (and/or return an operand, '' is false)."""
    import re
    vars_ = {"PTA_AUTORUN": autorun, "PTA_ENV": pta_env}
    py = expr.strip()[3:-2].strip().replace("&&", " and ").replace("||", " or ")
    py = re.sub(r"vars\.(\w+)", r"V['\1']", py)
    py = py.replace("github.event.schedule", "SCHEDULE").replace("inputs.production", "PRODUCTION")
    py = re.sub(r"(?<![=!])==", "==", py)
    return eval(py, {"V": vars_, "SCHEDULE": schedule, "PRODUCTION": production})


@pytest.mark.parametrize("pta_env", ["", "prod", "test", "dev"])
@pytest.mark.parametrize("autorun", ["false", "", "yes"])
@pytest.mark.parametrize("trigger", [dict(schedule="17 21 * * *"), dict(schedule="50 21 * * *"), dict(production="yes"), dict()])
def test_without_the_switch_no_variable_or_trigger_reaches_prod(autorun, pta_env, trigger):
    """The demotion to test must leave the spending/publishing boundaries closed: APP_ENV is never prod unless PTA_AUTORUN is exactly true."""
    wf = (ROOT / ".github" / "workflows" / "daily.yml").read_text()
    line = next(x for x in wf.splitlines() if x.strip().startswith("APP_ENV:"))
    expr = line.split("APP_ENV:", 1)[1].strip()
    assert eval_app_env(expr, autorun=autorun, pta_env=pta_env, **trigger) != "prod"
    on = eval_app_env(expr, autorun="true", pta_env=pta_env, **trigger)
    assert on == "prod" or pta_env in ("test", "dev") or not trigger  # with the switch on, the schedule and production=yes do reach prod


def test_a_test_run_never_publishes_publicly_and_the_boundary_is_prod_only():
    """The demotion lands in `test`: that environment is the one the workflow documents as always private, and the code boundary only
    concerns prod, so AUTORUN=false never gets a paid prod call or a public upload from a manual test either."""
    wf = (ROOT / ".github" / "workflows" / "daily.yml").read_text()
    assert "항상 비공개" in wf and "test 환경 전용" in wf
    assert config.prod_blocked_reason("test", {"PTA_REQUIRE_AUTORUN": "true"}) is None


def test_prod_is_refused_at_the_boundaries_without_the_switch(monkeypatch):
    monkeypatch.setenv("PTA_REQUIRE_AUTORUN", "true")
    monkeypatch.delenv("AUTORUN", raising=False)
    assert config.prod_blocked_reason("prod")
    assert config.prod_blocked_reason("test") is None and config.prod_blocked_reason("dev") is None
    with pytest.raises(publisher.Hold):
        publisher.make_uploader("prod")
    monkeypatch.setattr(config, "APP_ENV", "prod")
    with pytest.raises(claude_api.Disabled):
        claude_api.complete(None, "s", [{"role": "user", "content": "x"}], client=object())  # refused before any estimate or call
    monkeypatch.setenv("AUTORUN", "true")
    assert config.prod_blocked_reason("prod") is None


def test_daily_run_holds_before_any_call_when_prod_is_not_allowed(con, monkeypatch):
    monkeypatch.setenv("PTA_REQUIRE_AUTORUN", "true")
    monkeypatch.delenv("AUTORUN", raising=False)
    monkeypatch.setattr(publisher, "make_uploader", lambda env: (_ for _ in ()).throw(AssertionError("no uploader")))
    monkeypatch.setattr(claude_api, "complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no paid call")))
    out = daily.run(con, env="prod")
    assert out["result"] == "HOLD" and "owner switch" in out["reason"]


def test_outside_the_workflow_nothing_changes(monkeypatch):
    monkeypatch.delenv("PTA_REQUIRE_AUTORUN", raising=False)
    assert config.prod_blocked_reason("prod") is None


def test_workflow_is_wired_to_the_guard():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "daily.yml").read_text())
    job = wf["jobs"]["run"]
    names = [s.get("name", "") for s in job["steps"]]
    assert names.index("Owner switch guard") < names.index("Install") < names.index("Private ops")
    guard = job["steps"][names.index("Owner switch guard")]
    assert "secrets." not in str(guard) and guard["run"] == "python3 scripts/run_guard.py"
    assert job["env"]["PTA_REQUIRE_AUTORUN"] == "true"
    on = wf.get(True, wf.get("on"))  # YAML reads the bare key `on` as true
    assert "test" in on["workflow_dispatch"]["inputs"]
    assert job["env"]["APP_ENV"].startswith("${{ (vars.PTA_ENV == 'prod' && vars.PTA_AUTORUN != 'true' && 'test')")


def test_the_real_external_production_call_is_not_blocked():
    """The external schedule sends production=yes alone (seen on the 06:17 run page 12-10; every other input empty, AUTORUN true)."""
    blank = dict(topic="", format="", redescribe="", release="", retire="", chapters="", confirm="", verdict="", audit="", metric="",
                 redo="", resume="", test="", schedule="")
    assert d(event="workflow_dispatch", autorun="true", production="yes", **blank) == "run"
    assert d(event="workflow_dispatch", autorun="false", production="yes", **blank) == "stop"  # and the switch still stops it


class RecordingUploader:
    """Stands in for YouTube: counts deletions, never touches a network."""
    def __init__(self):
        self.deleted = []

    def my_channel(self):
        return {"id": "c1"}

    def find_video(self, pid):
        return {"privacy": "private", "channel_id": "c1", "publish_at": None}

    def delete_video(self, pid):
        self.deleted.append(pid)


def _two_uploads(con):
    for key, pid, at in (("k_old", "old1", "2026-11-30 00:00:00"), ("k_new", "new1", "2026-12-01 00:00:00")):
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, platform_video_id, created_at) "
                    "VALUES(?,?,?,?,?,?,?)", (key, "v1", "youtube", "PRIVATE", "short", pid, at))


def test_redo_without_the_switch_makes_zero_deletion_calls_at_the_side_effect(con, monkeypatch):
    """redo = render, review, upload, then `pta retire` of the replaced upload. With test=yes and the switch off, nothing may delete:
    checked where the deletion happens (the publisher and the YouTube adapter), not by input names."""
    from pta.adapters import youtube
    monkeypatch.setenv("PTA_REQUIRE_AUTORUN", "true")
    monkeypatch.delenv("AUTORUN", raising=False)
    _two_uploads(con)
    rec = RecordingUploader()
    with pytest.raises(publisher.Hold, match="owner switch"):
        publisher.retire_superseded("v1", con, uploader=rec, env="test")
    assert rec.deleted == []
    assert con.execute("SELECT COUNT(*) FROM publications WHERE status='REMOVED'").fetchone()[0] == 0
    # the adapter itself, the last line before videos.delete, refuses too
    yt = object.__new__(youtube.YouTube)
    monkeypatch.setattr(youtube.YouTube, "_call", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the API must not be reached")))
    with pytest.raises(RuntimeError, match="owner switch"):
        yt.delete_video("old1")
    # positive control: with the switch on, the same call deletes
    monkeypatch.setenv("AUTORUN", "true")
    assert publisher.retire_superseded("v1", con, uploader=rec, env="test")["deleted"] == ["old1"] and rec.deleted == ["old1"]


def test_deletion_is_unchanged_outside_the_workflow(con, monkeypatch):
    monkeypatch.delenv("PTA_REQUIRE_AUTORUN", raising=False)
    monkeypatch.delenv("AUTORUN", raising=False)
    _two_uploads(con)
    rec = RecordingUploader()
    assert publisher.retire_superseded("v1", con, uploader=rec, env="test")["deleted"] == ["old1"]
