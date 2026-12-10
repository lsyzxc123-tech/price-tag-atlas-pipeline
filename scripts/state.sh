#!/usr/bin/env bash
# Saved state for GitHub Actions: data/ (SQLite, dataset cache, run records, run logs) and the generated plans are kept
# on the pta-state branch of the private operations repository ($PTA_OPS_DIR, cloned by scripts/ops.sh).
# A server with its own disk does not need this script.
#
# Fail closed. A run never starts from an empty state by accident and never overwrites a state it did not restore:
#   restore  reads the remote head (a read failure is not "first run"), refuses a missing or damaged state or a database
#            without its required tables, takes a lease (branch pta-state-open) that only save releases, then reads the remote
#            head again: if the state moved meanwhile the lease is given back and the run stops before any call.
#            It keeps a copy of the restored database (.state_baseline.sqlite) and writes .state_restore.
#   save     needs .state_restore from this run and its own lease still in place, re-checks the database, refuses when the
#            saved state moved since restore, when any earlier cost-ledger row or publication is missing or changed, pushes
#            without force, and releases the lease only when it can see the state landed. Any doubt keeps the lease.
#   A kept lease means the previous run did not finish saving. The next restore stops until the owner, having compared cost
#   and publication records, sets BOTH PTA_STATE_RECONCILE=<run id>@<first 12 of the lease commit> (printed) and
#   PTA_STATE_RECONCILE_EVIDENCE=<what was compared>; the run behind the lease must also be finished according to GitHub.
#   The approval is bound to that one lease commit, so it cannot be reused for a later lease. Nothing resets by itself.
# Switches (repository variables, normally unset): PTA_STATE_INIT=yes allows creating the very first state.
set -euo pipefail
: "${PTA_OPS_DIR:?state lives in the operations repository; set PTA_OPS_DIR}"
branch=pta-state
lease_branch=pta-state-open
remote=${PTA_STATE_REMOTE:-origin}
ops=$(cd "$PTA_OPS_DIR" && pwd)
plans="$ops/plans"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dir="$PWD/.state"
mark="$PWD/.state_restore"
baseline="$PWD/.state_baseline.sqlite"
run_id=${RUN_ID:-local}
g() { git -C "$ops" "$@"; }
die() { echo "state: $*" >&2; exit 1; }

# sha of a remote branch; empty output = the branch does not exist; failure = the remote could not be read
remote_head() {
  local out
  out=$(g ls-remote --heads "$remote" "refs/heads/$1") || return 1
  printf '%s' "${out%%[[:space:]]*}"
}

push_retry() {  # plain pushes only, never forced; a rejected (moved) branch fails every time
  local i
  for i in 1 2 3; do
    g push -q "$@" 2>/dev/null && return 0
    sleep $(( i * ${PTA_STATE_RETRY_SLEEP:-3} ))
  done
  return 1
}

# give back the lease this run took (only that commit); no failure here may hide the reason the caller stops
release_own_lease() { g push -q --force-with-lease="refs/heads/$lease_branch:$1" "$remote" --delete "$lease_branch" 2>/dev/null || true; }
drop_worktree() { [ ! -d "$dir" ] || g worktree remove --force "$dir" 2>/dev/null || true; }

case "${1:-}" in
  restore)
    rm -f "$mark" "$baseline"
    head=$(remote_head "$branch") || die "cannot read the state remote; stopping so no run starts from an empty state"
    lease=$(remote_head "$lease_branch") || die "cannot read the state remote; stopping so no run starts from an empty state"
    reconciled=none
    if [ -n "$lease" ]; then
      g fetch -q --depth 1 "$remote" "$lease_branch" 2>/dev/null || die "cannot read the kept lease; stopping"
      subject=$(g log -1 --format=%s FETCH_HEAD)
      prev=${subject#lease run=}; prev=${prev%% *}
      want="$prev@${lease:0:12}"
      [ -n "${PTA_STATE_RECONCILE:-}" ] && [ "$PTA_STATE_RECONCILE" = "$want" ] \
        || die "the previous run (id $prev) did not finish saving. Compare its cost and publication records with the saved state, then set PTA_STATE_RECONCILE=$want and PTA_STATE_RECONCILE_EVIDENCE=<what was compared>"
      [ -n "${PTA_STATE_RECONCILE_EVIDENCE:-}" ] || die "PTA_STATE_RECONCILE_EVIDENCE is empty; say what was compared (cost records, publications) before taking the lease over"
      [[ "$prev" =~ ^[0-9]+$ ]] || die "the kept lease does not name a run id; it cannot be taken over by variable"
      status=$(curl -fsS --max-time 20 "https://api.github.com/repos/${GITHUB_REPOSITORY:?}/actions/runs/$prev" 2>/dev/null \
        | python -c 'import json,sys; print(json.load(sys.stdin)["status"])' 2>/dev/null) || die "cannot confirm that run $prev has finished; the lease is not taken over"
      [ "$status" = completed ] || die "run $prev is not finished ($status); the lease is not taken over while it may still be working"
      reconciled=$prev
      echo "state: taking over the lease of finished run $prev as the owner asked"
    fi
    ledger=0; pubs=0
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
      [ -f "$dir/data/app.sqlite" ] || { drop_worktree; die "the saved state has no database; stopping"; }
      counts=$(python "$here/state_check.py" check "$dir/data/app.sqlite") || { drop_worktree; die "the saved database failed its check (integrity or a required table); stopping"; }
      read -r ledger pubs <<< "$counts"
    fi
    # take the lease last, so a stop above leaves nothing behind. create-only unless the owner reconciled a kept one
    tree=$(g mktree </dev/null)
    commit=$(git -C "$ops" -c user.name=pta-bot -c user.email=pta-bot@users.noreply.github.com commit-tree "$tree" \
      -m "lease run=$run_id base=$base ledger=$ledger pubs=$pubs reconciled=$reconciled")
    push_retry --force-with-lease="refs/heads/$lease_branch:${lease:-}" "$remote" "$commit:refs/heads/$lease_branch" \
      || { drop_worktree; die "could not take the state lease; stopping"; }
    # the state must still be the one that was checked, now that nobody else can take the lease
    after=$(remote_head "$branch") || { release_own_lease "$commit"; drop_worktree; die "cannot read the state remote after taking the lease; stopping"; }
    moved=0
    if [ "$base" = INIT ]; then [ -z "$after" ] || moved=1; else [ "$after" = "$base" ] || moved=1; fi
    if [ "$moved" = 1 ]; then
      release_own_lease "$commit"; drop_worktree
      die "the saved state moved while the lease was being taken; stopping before any call"
    fi
    mkdir -p data "$plans"
    if [ "$base" != INIT ]; then
      cp -a "$dir/data/." data/
      cp -a "$dir/data/app.sqlite" "$baseline"
      [ -d "$dir/plans" ] && cp -an "$dir/plans/." "$plans/"
      g worktree remove --force "$dir"
      echo "state restored"
    else
      echo "state initialised (owner switch PTA_STATE_INIT)"
    fi
    if [ "$reconciled" != none ]; then  # keep the owner's evidence with the state
      printf '%s run=%s took over the lease of run %s: %s\n' "$(date -u +%FT%TZ)" "$run_id" "$reconciled" \
        "$(printf '%s' "${PTA_STATE_RECONCILE_EVIDENCE}" | tr -d '\r\n' | cut -c1-300)" >> data/reconcile.log
    fi
    # plans corrected after a review (plans/corrections/) replace the stored plan of the same name
    if ls "$plans"/corrections/*.json >/dev/null 2>&1; then cp -a "$plans"/corrections/*.json "$plans/"; fi
    printf 'base=%s\nledger=%s\nlease=%s\n' "$base" "$ledger" "$commit" > "$mark"
    ;;
  save)
    [ -f "$mark" ] || die "no restore record from this run; nothing is saved"
    base=$(sed -n 's/^base=//p' "$mark"); lease=$(sed -n 's/^lease=//p' "$mark")
    [ -n "$base" ] && [ -n "$lease" ] || die "restore record is damaged; nothing is saved"
    [ "$(remote_head "$lease_branch")" = "$lease" ] || die "this run's lease is no longer in place; nothing is saved and nothing is released"
    [ -f data/app.sqlite ] || die "no database to save; the lease stays"
    python - 2>/dev/null <<'PY' || die "the database failed its check (could not be opened); not saved, the lease stays"
import sqlite3, pathlib
c = sqlite3.connect(pathlib.Path("data/app.sqlite"))
c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
c.close()
PY
    python "$here/state_check.py" check data/app.sqlite >/dev/null || die "the database failed its check (integrity or a required table); not saved, the lease stays"
    if [ "$base" != INIT ]; then
      [ -f "$baseline" ] || die "the restored copy is missing; not saved, the lease stays"
      python "$here/state_check.py" compare "$baseline" data/app.sqlite || die "earlier cost or publication records are missing or changed; not saved, the lease stays"
    fi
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
      [ "$(remote_head "$lease_branch")" = "$lease" ] || { drop_worktree; die "this run's lease is no longer in place; nothing is saved and nothing is released"; }
      mine=$(git -C "$dir" rev-parse HEAD)
      i=0
      until git -C "$dir" push -q "$remote" "HEAD:refs/heads/$branch" 2>/dev/null; do
        # a failed push may still have landed: only the remote head tells. Unknown or different = stop, keep the lease
        landed=$(remote_head "$branch") || { drop_worktree; die "the result of the state push is unknown; nothing is reset, the lease stays"; }
        [ "$landed" != "$mine" ] || break
        i=$((i + 1)); [ "$i" -lt 3 ] || { drop_worktree; die "state push failed; not saved, the lease stays"; }
        sleep $(( i * ${PTA_STATE_RETRY_SLEEP:-3} ))
      done
      echo "state saved"
    fi
    drop_worktree
    # the state is on the remote: release the lease (only the one this run took), and only report done if it is visibly gone
    g push -q --force-with-lease="refs/heads/$lease_branch:$lease" "$remote" --delete "$lease_branch" 2>/dev/null || true
    left=$(remote_head "$lease_branch") || die "state saved; whether the lease was released is unknown, the next run will stop until it is reconciled"
    [ -z "$left" ] || die "state saved but the lease could not be released; the next run will stop until it is reconciled"
    rm -f "$mark" "$baseline"
    ;;
  *) echo "usage: state.sh restore|save"; exit 1 ;;
esac
