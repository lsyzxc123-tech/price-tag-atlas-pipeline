"""Standing security checks (SECURITY.md). They read the committed files only: no network, no cost."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pta import calc
from pta.core.log import mask

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
GUARD = ROOT / ".claude" / "hooks" / "security_guard.py"
MAY_WRITE: dict = {"watchdog.yml": {"contents": "read", "actions": "write"}}  # only the watchdog may start the daily workflow; nothing writes to the repository itself
FAKES = ("sk-ant-abcdefghijklmnopqrstu", "123456789:AAExampleExampleExampleExampleExample", "1//refresh-token-value-0123456789",
         "1//new-refresh-token-abcdefghij", "GOCSPX-secretsecret", "1//0abcdefghijklmnopqrstuvwx")
SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}|ya29\.[A-Za-z0-9_.\-]{20,}|1//[A-Za-z0-9_\-]{20,}|\b\d{8,10}:AA[A-Za-z0-9_\-]{30,}"
                    r"|GOCSPX-[A-Za-z0-9_\-]{6,}|\bgh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY")


def load(path: Path) -> dict:
    d = yaml.safe_load(path.read_text())
    d["on"] = d.pop(True, d.get("on"))  # YAML reads the bare key `on` as true
    return d


def steps(wf: dict):
    for job in wf["jobs"].values():
        yield from job.get("steps", [])


def test_there_are_workflows():
    assert WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_triggers_never_run_outside_input_with_secrets(path):
    on = load(path)["on"]
    names = set(on) if isinstance(on, dict) else set([on] if isinstance(on, str) else on)
    assert names <= {"workflow_dispatch", "schedule", "pull_request", "push"}, names


def test_nothing_from_a_run_is_published_on_this_public_repository():
    """Artifacts and step summaries of a public repository can be read by anyone."""
    for path in WORKFLOWS:
        text = path.read_text()
        assert "upload-artifact" not in text, path.name
        if "secrets." in text and path.name == "daily.yml":
            assert 'PTA_RUN_LOG=' in text and ') > "$PTA_RUN_LOG" 2>&1' in text


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_token_permissions_are_declared_and_minimal(path):
    wf = load(path)
    want = dict(MAY_WRITE.get(path.name, {"contents": "read"}))
    assert wf.get("permissions") == want
    assert all("permissions" not in job for job in wf["jobs"].values())


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_actions_are_pinned_to_a_commit(path):
    used = [s["uses"] for s in steps(load(path)) if "uses" in s]
    assert all(re.fullmatch(r"actions/[\w\-]+@[0-9a-f]{40}", u) for u in used), used  # GitHub's own actions only


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_secrets_reach_only_the_step_that_needs_them(path):
    wf = load(path)
    outer = json.dumps([wf.get("env", {})] + [job.get("env", {}) for job in wf["jobs"].values()])
    assert "secrets." not in outer
    for s in steps(wf):
        if "secrets." in json.dumps(s.get("env", {})) + json.dumps(s.get("with", {})):
            assert "uses" not in s and "pip install" not in s["run"] and "curl" not in s["run"]
    if "pull_request" in json.dumps(wf["on"]):
        assert "secrets." not in path.read_text()


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_scripts_take_inputs_through_the_environment(path):
    for s in steps(load(path)):
        assert "${{" not in s.get("run", ""), s.get("name")


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_dependencies_install_from_the_hashed_lock(path):
    for s in steps(load(path)):
        for line in s.get("run", "").splitlines():
            for cmd in re.findall(r"pip install[^&|;]*", line):
                assert "--require-hashes -r requirements.lock" in cmd or "--no-deps --no-build-isolation -e ." in cmd, cmd


def test_checkout_never_keeps_its_token():
    for path in WORKFLOWS:
        for s in steps(load(path)):
            if s.get("uses", "").startswith("actions/checkout@") and path.name not in MAY_WRITE:
                assert s.get("with", {}).get("persist-credentials") is False, path.name


def test_lock_pins_every_package_with_a_hash():
    blocks = re.split(r"\n(?=\S)", (ROOT / "requirements.lock").read_text().strip())
    assert len(blocks) > 20
    for b in blocks:
        assert re.match(r"[A-Za-z0-9_.\-]+==\S+ \\\n", b) and "--hash=sha256:" in b, b[:60]


def test_no_secret_shaped_text_is_committed():
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    assert ".env" not in files and not [f for f in files if re.search(r"client_secret.*\.json$|\.pem$|\.sqlite", f)]
    for f in files:
        p = ROOT / f
        if not p.is_file() or p.stat().st_size > 2_000_000 or f == "requirements.lock":
            continue
        text = p.read_text(errors="ignore")
        for fake in FAKES:
            text = text.replace(fake, "")
        assert not SECRET.search(text), f


def test_env_example_holds_no_values():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if re.search(r"KEY|TOKEN|SECRET|CHAT_ID|CLIENT_ID|CHANNEL_ID", line.split("=")[0]) and not line.startswith("#"):
            assert line.split("=", 1)[1].strip() == "", line.split("=")[0]


def test_mask_covers_values_github_does_not_know(monkeypatch):
    for name in ("YT_CLIENT_SECRET", "TELEGRAM_BOT_TOKEN", "CENSUS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    out = mask("GOCSPX" + "-abcdefghij0123456789 https://x/upload?uploadType=resumable&upload_id=ABCDEFGHIJKLMNOP "
               "https://api.telegram.org/bot99999:whatever-token-text/sendMessage https://api.census.gov/data?get=NAME&key=abcdef123456")
    for leaked in ("abcdefghij0123456789", "ABCDEFGHIJKLMNOP", "whatever-token-text", "abcdef123456"):
        assert leaked not in out
    assert "get=NAME" in out and "sendMessage" in out


@pytest.mark.parametrize("expr", ["9**9**9", "2**100000", "'a'*10**9", "10**400 * 1.5"])
def test_calc_refuses_expressions_that_would_hang_or_overflow(expr):
    with pytest.raises(calc.ExprError):
        calc.evaluate(expr, lambda ds: {})


def test_calc_still_compounds():
    assert calc.evaluate("100 * 1.03 ** 10", lambda ds: {}) == pytest.approx(134.39, abs=0.01)


def guard(tmp_path, monkeypatch, session, rel, text):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(ROOT))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    call = {"session_id": session, "tool_name": "Write", "tool_input": {"file_path": str(ROOT / rel), "content": text}}
    return subprocess.run([sys.executable, str(GUARD)], input=json.dumps(call), capture_output=True, text=True)


def test_guard_is_wired_in_and_refuses_a_secret_every_time(tmp_path, monkeypatch):
    hooks = json.loads((ROOT / ".claude" / "settings.json").read_text())["hooks"]["PreToolUse"]
    assert any(h["matcher"] == "Edit|Write" and "security_guard.py" in h["hooks"][0]["command"] for h in hooks)
    key = "sk-ant-" + "x" * 40
    for _ in range(2):
        r = guard(tmp_path, monkeypatch, "s1", "src/pta/new.py", f'KEY = "{key}"')
        assert r.returncode == 2 and key not in r.stderr


def test_guard_reminds_once_then_lets_the_same_edit_through(tmp_path, monkeypatch):
    bad = "on:\n  pull_request_target:\njobs:\n  a:\n    steps:\n      - uses: actions/checkout@v4\n"
    first = guard(tmp_path, monkeypatch, "s2", ".github/workflows/new.yml", bad)
    assert first.returncode == 2 and "pull_request_target" in first.stderr and "commit SHA" in first.stderr
    assert guard(tmp_path, monkeypatch, "s2", ".github/workflows/new.yml", bad).returncode == 0


def test_guard_stays_out_of_the_way(tmp_path, monkeypatch):
    assert guard(tmp_path, monkeypatch, "s3", "docs/NOTE.md", "plain text").returncode == 0
    assert guard(tmp_path, monkeypatch, "s3", "src/pta/render/x.py", "x = 1\n").returncode == 0
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(ROOT))
    assert subprocess.run([sys.executable, str(GUARD)], input="not json", capture_output=True, text=True).returncode == 0


def test_a_manual_run_publishes_only_behind_the_owner_switch():
    """production=yes starts the scheduled production by hand. It may reach prod only while PTA_AUTORUN is on, alone."""
    text = (ROOT / ".github/workflows/daily.yml").read_text()
    env = next(l for l in text.splitlines() if l.strip().startswith("APP_ENV:"))
    assert "|| inputs.production == 'yes') && vars.PTA_AUTORUN == 'true' && 'prod'" in env  # every way into prod sits behind the switch
    assert env.count("&& 'prod' ||") == 1 and "inputs.production == 'yes' ||" not in env  # the one place that grants prod
    assert env.split("||")[0].strip().endswith("&& 'test')") and "vars.PTA_ENV == 'prod' && vars.PTA_AUTORUN != 'true'" in env  # PTA_ENV=prod alone cannot reach prod
    guard = text.split('if [ "$PRODUCTION" = "yes" ]; then', 1)[1].split("\n          fi\n", 1)[0]
    assert '[ "$APP_ENV" = "prod" ] ||' in guard and "exit 2" in guard
    assert '[ "$AUTORUN" = "true" ] ||' in guard and "AUTORUN: ${{ vars.PTA_AUTORUN }}" in text  # PTA_ENV cannot replace the switch
    for other in ("TOPIC", "FORMAT", "REDESCRIBE", "RELEASE", "RETIRE", "CHAPTERS", "CONFIRM", "VERDICT", "METRIC", "REDO"):
        assert f"${other}" in guard


def test_stand_in_schedule_publishes_only_behind_the_owner_switch():
    """The 06:50 stand-in may reach prod like the 06:17 schedule: only while PTA_AUTORUN is on, and once a day."""
    text = (ROOT / ".github/workflows/daily.yml").read_text()
    job_if = yaml.safe_load(text)["jobs"]["run"]["if"]  # the run job's own condition (the owner_gate job sits before it)
    assert "(github.event.schedule == '17 21 * * *' || github.event.schedule == '50 21 * * *') && vars.PTA_AUTORUN == 'true'" in job_if
    assert 'args+=(--once-a-day)' in text and '[ "$SCHEDULE" = "50 21 * * *" ] && args+=(--standin)' in text
