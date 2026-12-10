"""Checks of a saved state database for scripts/state.sh (no network, no secrets). Exit 0 = fine, 1 = damaged, 3 = a required table is missing.

  state_check.py check <db>               integrity, required tables; prints "<cost_ledger rows> <publications rows>"
  state_check.py compare <before> <after> everything the ledger and the publication list held before is still there
Only counts and short reasons are printed, never row contents (the run page of a public repository is public)."""
import pathlib
import sqlite3
import sys
from collections import Counter

REQUIRED = ("cost_ledger", "publications", "settings")


def open_ro(path):
    return sqlite3.connect(pathlib.Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def check(path) -> int:
    try:
        con = open_ro(path)
        if con.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or con.execute("PRAGMA foreign_key_check").fetchall():
            print("integrity check failed", file=sys.stderr)
            return 1
        missing = [t for t in REQUIRED if t not in tables(con)]
        if missing:
            print(f"required table missing: {','.join(missing)}", file=sys.stderr)
            return 3
        print(con.execute("SELECT COUNT(*) FROM cost_ledger").fetchone()[0], con.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        return 0
    except sqlite3.Error:
        print("database could not be read", file=sys.stderr)
        return 1


def compare(before, after) -> int:
    try:
        a, b = open_ro(before), open_ro(after)
        for t in REQUIRED:
            if t not in tables(a) or t not in tables(b):
                print(f"required table missing: {t}", file=sys.stderr)
                return 3
        old, new = Counter(a.execute("SELECT * FROM cost_ledger").fetchall()), Counter(b.execute("SELECT * FROM cost_ledger").fetchall())
        if any(new[row] < n for row, n in old.items()):  # every earlier ledger row, whole row, must still be there
            print("an earlier cost ledger row is missing or changed", file=sys.stderr)
            return 1
        cols = [r[1] for r in a.execute("PRAGMA table_info(publications)")]
        if "upload_key" not in cols or "platform_video_id" not in cols:
            print("publications table has an unexpected shape", file=sys.stderr)
            return 3
        keep = ("upload_key", "video_id", "platform", "platform_video_id")
        sel = ",".join(keep)
        after_rows = {r[0]: r for r in b.execute(f"SELECT {sel} FROM publications")}
        for row in a.execute(f"SELECT {sel} FROM publications"):
            now = after_rows.get(row[0])
            # a status may move on; the upload itself (key, video, platform, platform id once known) may not change or vanish
            if now is None or now[1:3] != row[1:3] or (row[3] is not None and now[3] != row[3]):
                print("an earlier publication is missing or changed", file=sys.stderr)
                return 1
        return 0
    except sqlite3.Error:
        print("database could not be read", file=sys.stderr)
        return 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "check":
        sys.exit(check(args[1]))
    if len(args) == 3 and args[0] == "compare":
        sys.exit(compare(args[1], args[2]))
    print(__doc__)
    sys.exit(2)
