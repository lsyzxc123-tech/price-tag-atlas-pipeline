"""scripts/state.sh fails closed (no network, no cost, no real state: local git remotes and throwaway databases only)."""
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "state.sh"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "init.defaultBranch=main"]


def sh(*cmd, cwd=None, check=True):
    return subprocess.run(list(cmd), cwd=cwd, check=check, capture_output=True, text=True)


def make_db(path: Path, ledger_rows: int, corrupt=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    if corrupt:
        path.write_bytes(b"this is not a database" * 100)
        return
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS cost_ledger (provider TEXT, usd REAL, ts TEXT)")
    for _ in range(ledger_rows):
        con.execute("INSERT INTO cost_ledger VALUES ('claude', 0.01, '2026-12-01T00:00:00')")
    con.commit()
    con.close()


class Env:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.remote = tmp / "remote.git"
        sh("git", "init", "-q", "--bare", str(self.remote))
        self.ops = tmp / "ops"
        sh("git", "clone", "-q", str(self.remote), str(self.ops))
        sh(*GIT, "commit", "-q", "--allow-empty", "-m", "ops", cwd=self.ops)  # the real clone has a main; it is never pushed
        (self.ops / "plans").mkdir()
        self.work = tmp / "work"
        self.work.mkdir()
        bindir = tmp / "bin"
        bindir.mkdir()
        (bindir / "python").symlink_to(sys.executable)
        self.env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "PTA_OPS_DIR": str(self.ops),
                    "PTA_STATE_RETRY_SLEEP": "0", "RUN_ID": "100"}
        for k in ("PTA_STATE_INIT", "PTA_STATE_RECONCILE"):
            self.env.pop(k, None)

    def run(self, action, **extra):
        env = {**self.env, **{k: str(v) for k, v in extra.items()}}
        return subprocess.run(["bash", str(SCRIPT), action], cwd=self.work, env=env, capture_output=True, text=True)

    def seed_remote_state(self, ledger_rows=3, corrupt=False, with_db=True):
        """Put a pta-state branch on the remote the way a finished run would have."""
        seed = self.tmp / "seed"
        sh("git", "init", "-q", str(seed))
        sh(*GIT, "checkout", "-q", "-b", "pta-state", cwd=seed)
        (seed / "plans").mkdir()
        (seed / "plans" / "p.json").write_text("{}")
        if with_db:
            make_db(seed / "data" / "app.sqlite", ledger_rows, corrupt)
        else:
            (seed / "data").mkdir()
            (seed / "data" / "note.txt").write_text("x")
        sh(*GIT, "add", "-A", "-f", cwd=seed)
        sh(*GIT, "commit", "-q", "-m", "seed", cwd=seed)
        sh("git", "push", "-q", str(self.remote), "pta-state", cwd=seed)
        shutil.rmtree(seed)

    def remote_branches(self):
        return set(sh("git", "for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=self.remote).stdout.split())

    def remote_sha(self, name):
        return sh("git", "rev-parse", name, cwd=self.remote).stdout.strip()


@pytest.fixture
def e(tmp_path):
    return Env(tmp_path)


def test_happy_path_round_trip_releases_the_lease(e):
    e.seed_remote_state(ledger_rows=3)
    assert e.run("restore").returncode == 0
    assert "pta-state-open" in e.remote_branches()  # lease held while the run works
    make_db(e.work / "data" / "app.sqlite", 4)  # the run added a ledger row
    r = e.run("save")
    assert r.returncode == 0, r.stderr
    assert "pta-state-open" not in e.remote_branches()
    assert not (e.work / ".state_restore").exists()
    # a following run restores the saved state with the new row
    assert e.run("restore", RUN_ID="101").returncode == 0
    assert sqlite3.connect(e.work / "data" / "app.sqlite").execute("SELECT COUNT(*) FROM cost_ledger").fetchone()[0] == 4


def test_unreadable_remote_is_not_a_first_run(e):
    """Network failure: the remote cannot be read. Restore stops, save refuses, nothing is created."""
    e.seed_remote_state()
    e.env["PTA_STATE_REMOTE"] = str(e.tmp / "no-such-remote.git")
    r = e.run("restore")
    assert r.returncode != 0 and "cannot read" in r.stderr
    assert not (e.work / ".state_restore").exists()
    (e.work / "data").mkdir()
    make_db(e.work / "data" / "app.sqlite", 0)  # an empty state the run would have built by itself
    s = e.run("save")
    assert s.returncode != 0 and "no restore record" in s.stderr
    assert e.remote_branches() == {"pta-state"}  # untouched, no lease, no overwrite


def test_missing_branch_needs_the_owner_switch(e):
    """Branch missing: stop. Only PTA_STATE_INIT=yes creates the first state, and then save may create it."""
    r = e.run("restore")
    assert r.returncode != 0 and "PTA_STATE_INIT" in r.stderr
    assert e.remote_branches() == set()
    assert e.run("restore", PTA_STATE_INIT="yes").returncode == 0
    make_db(e.work / "data" / "app.sqlite", 1)
    assert e.run("save").returncode == 0
    assert e.remote_branches() == {"pta-state"}


def test_existing_state_without_a_database_fails_closed(e):
    e.seed_remote_state(with_db=False)
    r = e.run("restore", PTA_STATE_INIT="yes")  # the switch does not excuse a state that lost its database
    assert r.returncode != 0 and "no database" in r.stderr
    assert "pta-state-open" not in e.remote_branches()


def test_corrupt_database_is_refused_on_restore_and_on_save(e):
    e.seed_remote_state(corrupt=True)
    r = e.run("restore")
    assert r.returncode != 0 and "integrity" in r.stderr
    assert "pta-state-open" not in e.remote_branches()
    # a database damaged during the run is not saved over the good state
    good = Env(e.tmp / "g")
    good.seed_remote_state(ledger_rows=2)
    assert good.run("restore").returncode == 0
    before = good.remote_sha("pta-state")
    make_db(good.work / "data" / "app.sqlite", 0, corrupt=True)
    s = good.run("save")
    assert s.returncode != 0 and "integrity" in s.stderr
    assert good.remote_sha("pta-state") == before
    assert "pta-state-open" in good.remote_branches()  # lease stays


def test_save_conflict_keeps_the_lease_and_blocks_the_next_run(e):
    """Another writer moved the state between restore and save: no push, lease stays, next restore stops."""
    e.seed_remote_state(ledger_rows=3)
    assert e.run("restore").returncode == 0
    other = e.tmp / "other"
    sh("git", "clone", "-q", "-b", "pta-state", str(e.remote), str(other))
    (other / "plans" / "q.json").write_text("{}")
    sh(*GIT, "add", "-A", cwd=other)
    sh(*GIT, "commit", "-q", "-m", "someone else", cwd=other)
    sh("git", "push", "-q", "origin", "pta-state", cwd=other)
    moved = e.remote_sha("pta-state")
    make_db(e.work / "data" / "app.sqlite", 4)
    s = e.run("save")
    assert s.returncode != 0 and "moved" in s.stderr
    assert e.remote_sha("pta-state") == moved and "pta-state-open" in e.remote_branches()
    nxt = e.run("restore", RUN_ID="101")
    assert nxt.returncode != 0 and "PTA_STATE_RECONCILE=100" in nxt.stderr


def test_interrupted_run_leaves_a_lease_only_the_owner_can_take_over(e):
    """Process interruption: restore ran, save never did. The next run stops; the owner's explicit run id lets one run go on."""
    e.seed_remote_state()
    assert e.run("restore").returncode == 0
    (e.work / ".state_restore").unlink()  # the runner is gone
    assert e.run("restore", RUN_ID="101").returncode != 0
    assert e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE="999").returncode != 0  # wrong id
    ok = e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE="100")
    assert ok.returncode == 0, ok.stderr
    assert e.run("save", RUN_ID="101").returncode == 0
    assert "pta-state-open" not in e.remote_branches()


def test_a_shorter_cost_ledger_is_never_saved(e):
    e.seed_remote_state(ledger_rows=5)
    assert e.run("restore").returncode == 0
    make_db(e.work / "data" / "app.sqlite", 2)  # the ledger lost rows during the run
    s = e.run("save")
    assert s.returncode != 0 and "ledger" in s.stderr
    assert "pta-state-open" in e.remote_branches()


def test_push_refused_by_the_remote_keeps_the_lease(e):
    """Permission error on the remote: a read-only remote refuses the lease, so restore stops before any work."""
    e.seed_remote_state()
    hook = e.remote / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    r = e.run("restore")
    assert r.returncode != 0 and "lease" in r.stderr
    assert not (e.work / ".state_restore").exists()


def test_workflow_blocks_run_and_save_after_a_failed_restore():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "daily.yml").read_text())
    steps = wf["jobs"]["run"]["steps"]
    names = [s.get("name", "") for s in steps]
    restore, run, save = names.index("Restore state"), names.index("Run"), names.index("Save state")
    assert restore < run < save
    assert "if" not in steps[restore] and "if" not in steps[run]  # a failed restore stops the paid run
    assert "state.sh save" in steps[save]["run"]  # save is always() on purpose: the script itself refuses without a restore record
    env_save = steps[save].get("env", {})
    assert "PTA_STATE_RECONCILE" in steps[restore].get("env", {}) and "PTA_STATE_INIT" in env_save
