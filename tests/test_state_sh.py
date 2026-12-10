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
REAL_GIT = shutil.which("git")


def sh(*cmd, cwd=None, check=True):
    return subprocess.run(list(cmd), cwd=cwd, check=check, capture_output=True, text=True)


def make_db(path: Path, ledger_rows=0, corrupt=False, drop=(), pubs=(("k1", "v1", "youtube", "yt1", "SCHEDULED"),), tweak=None):
    """A throwaway state database. `ledger_rows` rows of usd 0.01; `tweak(con)` edits it before it is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    if corrupt:
        path.write_bytes(b"this is not a database" * 100)
        return
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE cost_ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, provider TEXT, usd REAL, note TEXT)")
    con.execute("CREATE TABLE publications (upload_key TEXT PRIMARY KEY, video_id TEXT, platform TEXT, platform_video_id TEXT, status TEXT)")
    con.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT)")
    for i in range(ledger_rows):
        con.execute("INSERT INTO cost_ledger (ts, provider, usd, note) VALUES ('2026-12-01T00:00:00', 'claude', 0.01, ?)", (f"row{i}",))
    for p in pubs:
        con.execute("INSERT INTO publications VALUES (?,?,?,?,?)", p)
    for t in drop:
        con.execute(f"DROP TABLE {t}")
    if tweak:
        tweak(con)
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
        self.bin = tmp / "bin"
        self.bin.mkdir()
        (self.bin / "python").symlink_to(sys.executable)
        # curl stand-in for the GitHub run lookup: STUB_RUN_STATUS = completed | in_progress | fail
        (self.bin / "curl").write_text('#!/bin/bash\n[ "$STUB_RUN_STATUS" = fail ] && exit 22\necho "{\\"status\\": \\"${STUB_RUN_STATUS:-completed}\\"}"\n')
        (self.bin / "curl").chmod(0o755)
        self.env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "PTA_OPS_DIR": str(self.ops),
                    "PTA_STATE_RETRY_SLEEP": "0", "RUN_ID": "100", "GITHUB_REPOSITORY": "o/r"}
        for k in ("PTA_STATE_INIT", "PTA_STATE_RECONCILE", "PTA_STATE_RECONCILE_EVIDENCE"):
            self.env.pop(k, None)

    def run(self, action, **extra):
        env = {**self.env, **{k: str(v) for k, v in extra.items()}}
        return subprocess.run(["bash", str(SCRIPT), action], cwd=self.work, env=env, capture_output=True, text=True)

    def seed_remote_state(self, ledger_rows=3, **kw):
        """Put a pta-state branch on the remote the way a finished run would have."""
        seed = self.tmp / "seed"
        shutil.rmtree(seed, ignore_errors=True)
        sh("git", "init", "-q", str(seed))
        sh(*GIT, "checkout", "-q", "-b", "pta-state", cwd=seed)
        (seed / "plans").mkdir()
        (seed / "plans" / "p.json").write_text("{}")
        if kw.pop("with_db", True):
            make_db(seed / "data" / "app.sqlite", ledger_rows, **kw)
        else:
            (seed / "data").mkdir()
            (seed / "data" / "note.txt").write_text("x")
        sh(*GIT, "add", "-A", "-f", cwd=seed)
        sh(*GIT, "commit", "-q", "-m", "seed", cwd=seed)
        sh("git", "push", "-q", str(self.remote), "pta-state", cwd=seed)
        shutil.rmtree(seed)

    def branches(self):
        return set(sh("git", "for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=self.remote).stdout.split())

    def sha(self, name):
        return sh("git", "rev-parse", name, cwd=self.remote).stdout.strip()

    def db(self):
        return self.work / "data" / "app.sqlite"

    def wrap_git(self, push_mode):
        """git stand-in: the state push really lands but reports failure (`landed`), or also loses the remote afterwards (`unknown`)."""
        (self.bin / "git").write_text(f'''#!/bin/bash
case " $* " in
  *"HEAD:refs/heads/pta-state"*) {REAL_GIT} "$@"; touch "{self.tmp}/pushed"; exit 1;;
  *" ls-remote "*) if [ "{push_mode}" = unknown ] && [ -e "{self.tmp}/pushed" ]; then exit 1; fi;;
esac
exec {REAL_GIT} "$@"
''')
        (self.bin / "git").chmod(0o755)


@pytest.fixture
def e(tmp_path):
    return Env(tmp_path)


def interrupted(e, run_id="100"):
    """A run that restored and then vanished before saving; returns the lease sha the next restore will name."""
    assert e.run("restore", RUN_ID=run_id).returncode == 0
    (e.work / ".state_restore").unlink()
    return e.sha("pta-state-open")


def edit(e, sql):
    con = sqlite3.connect(e.db())
    con.execute(sql)
    con.commit()
    con.close()


ADD_ROW = "INSERT INTO cost_ledger (ts, provider, usd, note) VALUES ('2026-12-02', 'claude', 0.5, 'new')"


def test_happy_path_round_trip_releases_the_lease(e):
    e.seed_remote_state(ledger_rows=3)
    assert e.run("restore").returncode == 0
    assert "pta-state-open" in e.branches()  # lease held while the run works
    edit(e, ADD_ROW)  # a run only adds to the ledger
    r = e.run("save")
    assert r.returncode == 0, r.stderr
    assert "pta-state-open" not in e.branches()
    assert not (e.work / ".state_restore").exists() and not (e.work / ".state_baseline.sqlite").exists()
    assert e.run("restore", RUN_ID="101").returncode == 0  # the next run restores the saved state with the new row
    assert sqlite3.connect(e.db()).execute("SELECT COUNT(*) FROM cost_ledger").fetchone()[0] == 4


def test_unreadable_remote_is_not_a_first_run(e):
    """Network failure: the remote cannot be read. Restore stops, save refuses, nothing is created."""
    e.seed_remote_state()
    e.env["PTA_STATE_REMOTE"] = str(e.tmp / "no-such-remote.git")
    r = e.run("restore")
    assert r.returncode != 0 and "cannot read" in r.stderr
    assert not (e.work / ".state_restore").exists()
    make_db(e.db(), 0)  # an empty state the run would have built by itself
    s = e.run("save")
    assert s.returncode != 0 and "no restore record" in s.stderr
    assert e.branches() == {"pta-state"}  # untouched: no lease, no overwrite


def test_missing_branch_needs_the_owner_switch(e):
    r = e.run("restore")
    assert r.returncode != 0 and "PTA_STATE_INIT" in r.stderr and e.branches() == set()
    assert e.run("restore", PTA_STATE_INIT="yes").returncode == 0
    make_db(e.db(), 1)
    assert e.run("save").returncode == 0
    assert e.branches() == {"pta-state"}


def test_existing_state_without_a_database_fails_closed(e):
    e.seed_remote_state(with_db=False)
    r = e.run("restore", PTA_STATE_INIT="yes")  # the switch does not excuse a state that lost its database
    assert r.returncode != 0 and "no database" in r.stderr and "pta-state-open" not in e.branches()


def test_corrupt_database_is_refused_on_restore_and_on_save(e):
    e.seed_remote_state(corrupt=True)
    r = e.run("restore")
    assert r.returncode != 0 and "failed its check" in r.stderr and "pta-state-open" not in e.branches()
    good = Env(e.tmp / "g")
    good.seed_remote_state(ledger_rows=2)
    assert good.run("restore").returncode == 0
    before = good.sha("pta-state")
    make_db(good.db(), corrupt=True)
    s = good.run("save")
    assert s.returncode != 0 and "failed its check" in s.stderr
    assert good.sha("pta-state") == before and "pta-state-open" in good.branches()


@pytest.mark.parametrize("table", ["cost_ledger", "publications", "settings"])
def test_a_missing_required_table_is_never_read_as_zero(e, table):
    e.seed_remote_state(drop=(table,))
    r = e.run("restore")
    assert r.returncode != 0 and "failed its check" in r.stderr and "pta-state-open" not in e.branches()
    good = Env(e.tmp / "g")
    good.seed_remote_state(ledger_rows=2)
    assert good.run("restore").returncode == 0
    make_db(good.db(), 2, drop=(table,))
    s = good.run("save")
    assert s.returncode != 0 and "failed its check" in s.stderr and "pta-state-open" in good.branches()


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
    moved = e.sha("pta-state")
    edit(e, ADD_ROW)
    s = e.run("save")
    assert s.returncode != 0 and "moved" in s.stderr
    assert e.sha("pta-state") == moved and "pta-state-open" in e.branches()
    nxt = e.run("restore", RUN_ID="101")
    assert nxt.returncode != 0 and "PTA_STATE_RECONCILE=100@" in nxt.stderr


def test_state_moved_right_after_the_lease_stops_before_any_call(e):
    """Race: the state changes between the first read and the lease. Restore gives its lease back and writes no restore record."""
    e.seed_remote_state(ledger_rows=2)
    hook = e.remote / "hooks" / "post-receive"
    hook.write_text("\n".join([
        "#!/bin/sh",
        "export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.invalid GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.invalid",
        "while read old new ref; do",
        '  if [ "$ref" = refs/heads/pta-state-open ]; then',
        '    n=$(git commit-tree "$(git rev-parse pta-state^{tree})" -p pta-state -m raced)',
        '    git update-ref refs/heads/pta-state "$n"',
        "  fi",
        "done", ""]))
    hook.chmod(0o755)
    r = e.run("restore")
    assert r.returncode != 0 and "moved while the lease" in r.stderr
    assert not (e.work / ".state_restore").exists() and "pta-state-open" not in e.branches()


def test_save_refuses_when_its_lease_was_taken_from_it(e):
    e.seed_remote_state()
    assert e.run("restore").returncode == 0
    sh("git", "push", "-q", "--force", "origin", f"{e.sha('pta-state')}:refs/heads/pta-state-open", cwd=e.ops)  # someone else's lease
    edit(e, ADD_ROW)
    before = e.sha("pta-state")
    s = e.run("save")
    assert s.returncode != 0 and "lease is no longer in place" in s.stderr
    assert e.sha("pta-state") == before and "pta-state-open" in e.branches()


def test_interrupted_run_leaves_a_lease_only_a_bound_approval_with_evidence_can_take_over(e):
    e.seed_remote_state()
    lease = interrupted(e)
    want = f"100@{lease[:12]}"
    ev = {"PTA_STATE_RECONCILE_EVIDENCE": "ledger and uploads of run 100 compared"}
    assert e.run("restore", RUN_ID="101").returncode != 0
    assert e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE="100", **ev).returncode != 0  # a bare run id is not enough
    assert e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE=want).returncode != 0  # evidence missing
    assert "not finished" in e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE=want, STUB_RUN_STATUS="in_progress", **ev).stderr
    assert "cannot confirm" in e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE=want, STUB_RUN_STATUS="fail", **ev).stderr
    assert e.sha("pta-state-open") == lease  # no refusal moved the lease
    ok = e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE=want, **ev)
    assert ok.returncode == 0, ok.stderr
    assert "run 100" in (e.work / "data" / "reconcile.log").read_text()  # the evidence stays with the state
    assert e.run("save", RUN_ID="101").returncode == 0
    assert "pta-state-open" not in e.branches()


def test_an_old_approval_does_not_open_a_later_lease(e):
    e.seed_remote_state()
    first = interrupted(e)
    old = f"100@{first[:12]}"
    ev = {"PTA_STATE_RECONCILE_EVIDENCE": "compared"}
    assert e.run("restore", RUN_ID="101", PTA_STATE_RECONCILE=old, **ev).returncode == 0
    (e.work / ".state_restore").unlink()  # run 101 vanishes too: a new lease, a new approval is needed
    r = e.run("restore", RUN_ID="102", PTA_STATE_RECONCILE=old, **ev)
    assert r.returncode != 0 and "PTA_STATE_RECONCILE=101@" in r.stderr


def test_a_shorter_cost_ledger_is_never_saved(e):
    e.seed_remote_state(ledger_rows=5)
    assert e.run("restore").returncode == 0
    edit(e, "DELETE FROM cost_ledger WHERE id = 5")
    s = e.run("save")
    assert s.returncode != 0 and "cost or publication" in s.stderr and "pta-state-open" in e.branches()


def test_a_changed_ledger_row_is_never_saved_even_when_the_count_grows(e):
    e.seed_remote_state(ledger_rows=5)
    assert e.run("restore").returncode == 0
    edit(e, "UPDATE cost_ledger SET usd = 0 WHERE id = 2")  # a cost erased, and a row added so the count looks fine
    edit(e, ADD_ROW)
    s = e.run("save")
    assert s.returncode != 0 and "cost or publication" in s.stderr and "pta-state-open" in e.branches()


def test_a_removed_or_changed_publication_is_never_saved(e):
    e.seed_remote_state()
    assert e.run("restore").returncode == 0
    edit(e, "UPDATE publications SET status = 'PUBLIC'")  # a status may move on
    assert e.run("save").returncode == 0
    assert e.run("restore", RUN_ID="101").returncode == 0
    edit(e, "UPDATE publications SET platform_video_id = 'other'")
    s = e.run("save", RUN_ID="101")
    assert s.returncode != 0 and "cost or publication" in s.stderr
    edit(e, "DELETE FROM publications")
    assert e.run("save", RUN_ID="101").returncode != 0


def test_push_refused_by_the_remote_stops_restore(e):
    """Permission error on the remote: a read-only remote refuses the lease, so restore stops before any work."""
    e.seed_remote_state()
    hook = e.remote / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    r = e.run("restore")
    assert r.returncode != 0 and "lease" in r.stderr and not (e.work / ".state_restore").exists()


def test_a_push_that_failed_but_landed_is_recognised_and_one_that_is_unknown_keeps_the_lease(e):
    e.seed_remote_state(ledger_rows=2)
    assert e.run("restore").returncode == 0
    edit(e, ADD_ROW)
    e.wrap_git("landed")  # the state reaches the remote, the client is told it failed, the remote can still be read
    ok = e.run("save")
    assert ok.returncode == 0, ok.stderr
    assert "pta-state-open" not in e.branches()
    (e.tmp / "pushed").unlink()
    (e.bin / "git").unlink()
    assert e.run("restore", RUN_ID="101").returncode == 0
    edit(e, ADD_ROW)
    e.wrap_git("unknown")  # the push fails and afterwards the remote cannot be read: the outcome is unknown
    lease = e.sha("pta-state-open")
    s = e.run("save", RUN_ID="101")
    assert s.returncode != 0 and "unknown" in s.stderr
    (e.bin / "git").unlink()
    assert e.sha("pta-state-open") == lease  # nothing was reset or released


def test_workflow_blocks_run_and_save_after_a_failed_restore():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "daily.yml").read_text())
    steps = wf["jobs"]["run"]["steps"]
    names = [s.get("name", "") for s in steps]
    restore, run, save = [next(i for i, n in enumerate(names) if n.startswith(x)) for x in ("Restore state", "Run", "Save state")]
    assert restore < run < save
    assert "if" not in steps[restore] and "if" not in steps[run]  # a failed restore stops the paid run
    assert "state.sh save" in steps[save]["run"]  # save is always() on purpose: the script itself refuses without a restore record
    for i in (restore, save):
        assert {"PTA_STATE_INIT", "PTA_STATE_RECONCILE", "PTA_STATE_RECONCILE_EVIDENCE"} <= set(steps[i].get("env", {}))
