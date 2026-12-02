"""Asset rights ledger. An asset that is not in the ledger with commercial_ok=1 blocks the video."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3

from .core import config

SEED = config.ROOT / "rights" / "ledger.json"
COLS = ("asset_id", "kind", "source", "license", "commercial_ok", "attribution", "proof", "restrictions",
        "expires_at", "platforms", "verified_on")


def sync(con: sqlite3.Connection) -> int:
    rows = json.loads(SEED.read_text())
    for r in rows:
        con.execute(f"INSERT OR REPLACE INTO rights_ledger({','.join(COLS)}) VALUES({','.join('?' * len(COLS))})",
                    tuple(int(r[c]) if c == "commercial_ok" else r.get(c) for c in COLS))
    con.commit()
    return len(rows)


def problems(con: sqlite3.Connection, asset_ids: list[str], platform: str = "youtube") -> list[str]:
    out = []
    today = dt.date.today().isoformat()
    for a in asset_ids:
        r = con.execute("SELECT * FROM rights_ledger WHERE asset_id=?", (a,)).fetchone()
        if r is None:
            out.append(f"{a}: not in rights ledger")
        elif not r["commercial_ok"]:
            out.append(f"{a}: commercial use not cleared")
        elif r["expires_at"] and r["expires_at"] < today:
            out.append(f"{a}: licence expired {r['expires_at']}")
        elif r["platforms"] not in ("all", None) and platform not in r["platforms"]:
            out.append(f"{a}: not cleared for {platform}")
    return out
