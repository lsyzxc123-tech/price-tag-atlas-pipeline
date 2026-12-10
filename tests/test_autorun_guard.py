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


def test_an_input_less_dispatch_is_the_automatic_call():
    assert d(event="workflow_dispatch", autorun="") == "stop"
    assert d(event="workflow_dispatch", autorun="false", topic="  ") == "stop"
    assert d(event="workflow_dispatch", autorun="true") == "run"


def test_an_explicit_manual_test_runs_without_the_switch():
    assert d(event="workflow_dispatch", autorun="", test="yes") == "run"
    assert d(event="workflow_dispatch", autorun="", confirm="yes") == "run"
    assert d(event="workflow_dispatch", autorun="", topic="x") == "run"


def test_production_yes_and_unknown_triggers_stop_without_the_switch():
    assert d(event="workflow_dispatch", autorun="", production="yes") == "stop"
    assert d(event="workflow_dispatch", autorun="true", production="yes") == "run"
    assert d(event="push", autorun="true") == "stop"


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
