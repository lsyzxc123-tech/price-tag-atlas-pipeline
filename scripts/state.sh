#!/usr/bin/env bash
# Saved state for GitHub Actions: data/ (SQLite, dataset cache, run records, run logs) and the generated plans are kept
# on the pta-state branch of the private operations repository ($PTA_OPS_DIR, cloned by scripts/ops.sh).
# A server with its own disk does not need this script.
#
# Fail closed. A run never starts from an empty state by accident and never overwrites a state it did not restore:
#   restore  reads the remote head (a read failure is not "first run"), refuses a missing or damaged state, checks the
#            database, then takes a lease (branch pta-state-open) that only save releases. It writes .state_restore.
#   save     needs .state_restore from this run, re-checks the database, refuses when the saved state moved since restore or
#            the cost ledger got shorter, pushes without force, then releases the lease. Any failure keeps the lease.
#   A kept lease means the previous run did not finish saving: the next restore stops until the owner has compared
#   the state and sets PTA_STATE_RECONCILE to that run's id (printed). Nothing here resets by itself.
# Switches (repository variables, normally unset): PTA_STATE_INIT=yes allows creating the very first state;
# PTA_STATE_RECONCILE=<run id of the kept lease> lets one run take that lease over.
set -euo pipefail
: "${PTA_OPS_DIR:?state lives in the operations repository; set PTA_OPS_DIR}"
branch=pta-state
lease_branch=pta-state-open
remote=${PTA_STATE_REMOTE:-origin}
ops=$(cd "$PTA_OPS_DIR" && pwd)
plans="$ops/plans"
dir="$PWD/.state"
mark="$PWD/.state_restore"
run_id=${RUN_ID:-local}
g() { git -C "$ops" "$@"; }
die() { echo "state: $*" >&2; exit 1; }

# sha of a remote branch; empty output = the branch does not exist; failure = the remote could not be read
remote_head() {
  local out
  out=$(g ls-remote --heads "$remote" "refs/heads/$1") || return 1
  printf '%s' "${out%%[[:space:]]*}"
}

# integrity of a database file; prints the number of cost_ledger rows, fails on damage
db_check() {
  python - "$1" 2>/dev/null <<'PY'
import pathlib, sqlite3, sys
con = sqlite3.connect(pathlib.Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
if con.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or con.execute("PRAGMA foreign_key_check").fetchall():
    sys.exit(1)
try:
    print(con.execute("SELECT COUNT(*) FROM cost_ledger").fetchone()[0])
except sqlite3.OperationalError:
    print(0)
PY
}

push_retry() {  # plain pushes only, never forced; a rejected (moved) branch fails every time
  local i
  for i in 1 2 3; do
    g push -q "$@" 2>/dev/null && return 0
    sleep $(( i * ${PTA_STATE_RETRY_SLEEP:-3} ))
  done
  return 1
}

case "${1:-}" in
  restore)
    rm -f "$mark"
    head=$(remote_head "$branch") || die "cannot read the state remote; stopping so no run starts from an empty state"
    lease=$(remote_head "$lease_branch") || die "cannot read the state remote; stopping so no run starts from an empty state"
    if [ -n "$lease" ]; then
      g fetch -q --depth 1 "$remote" "$lease_branch" 2>/dev/null || die "cannot read the kept lease; stopping"
      prev=$(g log -1 --format=%s FETCH_HEAD)
      prev=${prev#lease run=}
      [ -n "${PTA_STATE_RECONCILE:-}" ] && [ "$PTA_STATE_RECONCILE" = "$prev" ] \
        || die "the previous run (id $prev) did not finish saving. Compare the saved state with that run, then set PTA_STATE_RECONCILE=$prev"
      echo "state: taking over the lease of run $prev as the owner asked"
    fi
    ledger=0
    if [ -z "$head" ]; then
      [ "${PTA_STATE_INIT:-}" = "yes" ] || die "no saved state on the remote and PTA_STATE_INIT is not yes; not creating one by itself"
      base=INIT
    else
      g fetch -q --depth 1 "$remote" "$branch" 2>/dev/null || die "cannot fetch the saved state"
      base=$(g rev-parse FETCH_HEAD)
      [ "$base" = "$head" ] || die "the saved state moved while it was being read; stopping"
      g worktree remove --force "$dir" 2>/dev/null || rm -rf "$dir"
      g worktree prune
      g worktree add -q --detach "$dir" "$base"
      [ -f "$dir/data/app.sqlite" ] || { g worktree remove --force "$dir" || true; die "the saved state has no database; stopping"; }
      ledger=$(db_check "$dir/data/app.sqlite") || { g worktree remove --force "$dir" || true; die "the saved database failed its integrity check; stopping"; }
    fi
    # take the lease last, so a stop above leaves nothing behind. create-only unless the owner reconciled a kept one
    tree=$(g mktree </dev/null)
    commit=$(git -C "$ops" -c user.name=pta-bot -c user.email=pta-bot@users.noreply.github.com commit-tree "$tree" -m "lease run=$run_id")
    expect=${lease:-}
    push_retry --force-with-lease="refs/heads/$lease_branch:$expect" "$remote" "$commit:refs/heads/$lease_branch" \
      || { [ ! -d "$dir" ] || g worktree remove --force "$dir" || true; die "could not take the state lease; stopping"; }
    if [ "$base" != INIT ]; then
      mkdir -p data "$plans"
      cp -a "$dir/data/." data/
      [ -d "$dir/plans" ] && cp -an "$dir/plans/." "$plans/"
      g worktree remove --force "$dir"
      echo "state restored"
    else
      mkdir -p data "$plans"
      echo "state initialised (owner switch PTA_STATE_INIT)"
    fi
    # plans corrected after a review (plans/corrections/) replace the stored plan of the same name
    if ls "$plans"/corrections/*.json >/dev/null 2>&1; then cp -a "$plans"/corrections/*.json "$plans/"; fi
    printf 'base=%s\nledger=%s\nlease=%s\n' "$base" "$ledger" "$commit" > "$mark"
    ;;
  save)
    [ -f "$mark" ] || die "no restore record from this run; nothing is saved"
    base=$(sed -n 's/^base=//p' "$mark"); ledger=$(sed -n 's/^ledger=//p' "$mark"); lease=$(sed -n 's/^lease=//p' "$mark")
    [ -n "$base" ] && [ -n "$lease" ] || die "restore record is damaged; nothing is saved"
    [ -f data/app.sqlite ] || die "no database to save; the lease stays"
    python - 2>/dev/null <<'PY' || die "the database failed its integrity check (could not be opened); not saved, the lease stays"
import sqlite3, pathlib
c = sqlite3.connect(pathlib.Path("data/app.sqlite"))
c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
c.close()
PY
    now=$(db_check data/app.sqlite) || die "the database failed its integrity check; not saved, the lease stays"
    [ "$now" -ge "$ledger" ] || die "the cost ledger is shorter than when it was restored; not saved, the lease stays"
    head=$(remote_head "$branch") || die "cannot read the state remote; not saved, the lease stays"
    if [ "$base" = INIT ]; then
      [ -z "$head" ] || die "a state appeared on the remote during this run; not saved, the lease stays"
    else
      [ "$head" = "$base" ] || die "the saved state moved since this run restored it; not saved, the lease stays"
    fi
    g worktree remove --force "$dir" 2>/dev/null || rm -rf "$dir"
    g worktree prune
    if [ "$base" = INIT ]; then
      g worktree add -q --detach "$dir"
      git -C "$dir" checkout -q --orphan "$branch"
      git -C "$dir" rm -rfq . || true
    else
      g fetch -q --depth 1 "$remote" "$branch" 2>/dev/null || die "cannot fetch the saved state; not saved, the lease stays"
      [ "$(g rev-parse FETCH_HEAD)" = "$base" ] || die "the saved state moved since this run restored it; not saved, the lease stays"
      g worktree add -q -B "$branch" "$dir" FETCH_HEAD
    fi
    rm -rf "$dir/data"
    mkdir -p "$dir/data" "$dir/plans"
    cp -a data/. "$dir/data/"
    find "$dir/data" \( -name '*.raw' -o -name '*-wal' -o -name '*-shm' \) -delete
    cp -a "$plans/." "$dir/plans/"
    git -C "$dir" add -A -f
    if git -C "$dir" diff --cached --quiet; then
      echo "state unchanged"
    else
      git -C "$dir" -c user.name="pta-bot" -c user.email="pta-bot@users.noreply.github.com" commit -q -m "state $(date -u +%FT%TZ)"
      i=0
      until git -C "$dir" push -q "$remote" "HEAD:refs/heads/$branch" 2>/dev/null; do
        i=$((i + 1)); [ "$i" -lt 3 ] || { g worktree remove --force "$dir" || true; die "state push failed; not saved, the lease stays"; }
        sleep $(( i * ${PTA_STATE_RETRY_SLEEP:-3} ))
      done
      echo "state saved"
    fi
    g worktree remove --force "$dir"
    # the state is on the remote: release the lease (only the one this run took)
    push_retry --force-with-lease="refs/heads/$lease_branch:$lease" "$remote" --delete "$lease_branch" \
      || die "state saved but the lease could not be released; the next run will stop until it is reconciled"
    rm -f "$mark"
    ;;
  *) echo "usage: state.sh restore|save"; exit 1 ;;
esac
