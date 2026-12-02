"""Idempotent job bookkeeping: same stage + same inputs runs once."""
from __future__ import annotations

import sqlite3
from typing import Callable, TypeVar

from .hashing import idempotency_key

T = TypeVar("T")


def run_once(con: sqlite3.Connection, video_id: str, stage: str, input_hashes: list[str],
             fn: Callable[[], T]) -> tuple[bool, T | None]:
    """Run fn unless a DONE job with the same idempotency key exists.

    Returns (ran, result). When skipped, result is None and the caller reads cached artifacts.
    """
    key = idempotency_key(stage, video_id, *input_hashes)
    row = con.execute("SELECT status, attempts FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
    if row and row["status"] == "DONE":
        return False, None
    if row:
        con.execute("UPDATE jobs SET status='RUNNING', attempts=attempts+1, error=NULL WHERE idempotency_key=?", (key,))
    else:
        con.execute("INSERT INTO jobs(video_id, stage, idempotency_key, status, attempts) VALUES(?,?,?,'RUNNING',1)",
                    (video_id, stage, key))
    con.commit()
    try:
        result = fn()
    except Exception as e:  # noqa: BLE001 - recorded then re-raised
        con.execute("UPDATE jobs SET status='FAILED', error=? WHERE idempotency_key=?", (str(e)[:500], key))
        con.commit()
        raise
    con.execute("UPDATE jobs SET status='DONE', finished_at=datetime('now') WHERE idempotency_key=?", (key,))
    con.commit()
    return True, result
