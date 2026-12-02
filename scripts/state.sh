#!/usr/bin/env bash
# Saved state for GitHub Actions: data/ (SQLite, dataset cache, run records, run logs) and the generated plans are kept
# on the pta-state branch of the private operations repository ($PTA_OPS_DIR, cloned by scripts/ops.sh).
# A server with its own disk does not need this script.
set -euo pipefail
: "${PTA_OPS_DIR:?state lives in the operations repository; set PTA_OPS_DIR}"
branch=pta-state
remote=${PTA_STATE_REMOTE:-origin}
ops=$(cd "$PTA_OPS_DIR" && pwd)
plans="$ops/plans"
dir="$PWD/.state"
g() { git -C "$ops" "$@"; }
case "${1:-}" in
  restore)
    if g fetch -q --depth 1 "$remote" "$branch" 2>/dev/null; then
      g worktree add -q "$dir" FETCH_HEAD
      mkdir -p data "$plans"
      [ -d "$dir/data" ] && cp -a "$dir/data/." data/
      [ -d "$dir/plans" ] && cp -an "$dir/plans/." "$plans/"
      g worktree remove --force "$dir"
      echo "state restored"
    else
      echo "no saved state yet"
    fi
    # plans corrected after a review (plans/corrections/) replace the stored plan of the same name
    if ls "$plans"/corrections/*.json >/dev/null 2>&1; then cp -a "$plans"/corrections/*.json "$plans/"; fi
    ;;
  save)
    [ -d data ] || { echo "nothing to save"; exit 0; }
    python - <<'PY'
import sqlite3, pathlib
p = pathlib.Path("data/app.sqlite")
if p.exists():
    c = sqlite3.connect(p); c.execute("PRAGMA wal_checkpoint(TRUNCATE)"); c.close()
PY
    g worktree remove --force "$dir" 2>/dev/null || rm -rf "$dir"
    g worktree prune
    if g fetch -q --depth 1 "$remote" "$branch" 2>/dev/null; then
      g worktree add -q -B "$branch" "$dir" FETCH_HEAD
    else
      g worktree add -q --detach "$dir"
      git -C "$dir" checkout -q --orphan "$branch"
      git -C "$dir" rm -rfq . || true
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
      git -C "$dir" push -q "$remote" "$branch"
      echo "state saved"
    fi
    g worktree remove --force "$dir"
    ;;
  *) echo "usage: state.sh restore|save"; exit 1 ;;
esac
