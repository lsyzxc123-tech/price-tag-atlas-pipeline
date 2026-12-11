"""SQLite schema and helpers (SYSTEM_SPEC 7.3). WAL mode."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS ideas(
  id TEXT PRIMARY KEY, question TEXT NOT NULL, angle TEXT, occupation TEXT, region TEXT,
  status TEXT NOT NULL DEFAULT 'IDEA', notes TEXT, created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL, stage TEXT NOT NULL,
  idempotency_key TEXT NOT NULL UNIQUE, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
  locked_by TEXT, locked_until TEXT, error TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')), finished_at TEXT);
CREATE TABLE IF NOT EXISTS artifacts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL, stage TEXT NOT NULL,
  version INTEGER NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL, path TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE(video_id, stage, version, name));
CREATE TABLE IF NOT EXISTS rights_ledger(
  asset_id TEXT PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL, license TEXT NOT NULL,
  commercial_ok INTEGER NOT NULL, attribution TEXT, proof TEXT, restrictions TEXT,
  expires_at TEXT, platforms TEXT, verified_on TEXT);
CREATE TABLE IF NOT EXISTS approvals(
  id TEXT PRIMARY KEY, video_id TEXT NOT NULL, artifact_sha256 TEXT NOT NULL,
  metadata_sha256 TEXT NOT NULL, platform TEXT NOT NULL, cost_usd REAL NOT NULL DEFAULT 0,
  requested_at TEXT NOT NULL, expires_at TEXT NOT NULL, nonce TEXT NOT NULL UNIQUE,
  decision TEXT, decided_by TEXT, decided_at TEXT);
CREATE TABLE IF NOT EXISTS publications(
  upload_key TEXT PRIMARY KEY, video_id TEXT NOT NULL, platform TEXT NOT NULL,
  platform_video_id TEXT, privacy TEXT, publish_at TEXT, status TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS metrics(
  video_id TEXT NOT NULL, age_hours INTEGER NOT NULL, name TEXT NOT NULL, value REAL,
  collected_at TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY(video_id, age_hours, name));
CREATE TABLE IF NOT EXISTS experiments(
  id TEXT PRIMARY KEY, hypothesis TEXT NOT NULL, variable TEXT NOT NULL, metric TEXT NOT NULL,
  sample_min INTEGER NOT NULL, window_days INTEGER NOT NULL, stop_rule TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS lessons(
  id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT, kind TEXT NOT NULL, text TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS scripts(
  video_id TEXT PRIMARY KEY, format TEXT NOT NULL, hook TEXT NOT NULL, text TEXT NOT NULL,
  occupation TEXT, region TEXT, plan_sha256 TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS cost_ledger(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL DEFAULT (datetime('now')),
  provider TEXT NOT NULL, job_id TEXT, video_id TEXT, units REAL NOT NULL DEFAULT 0,
  usd REAL NOT NULL DEFAULT 0, reserved INTEGER NOT NULL DEFAULT 0, note TEXT);
CREATE TABLE IF NOT EXISTS benchmarks(
  video_id TEXT PRIMARY KEY, query TEXT NOT NULL, title TEXT NOT NULL, channel TEXT, views INTEGER NOT NULL DEFAULT 0,
  duration_s INTEGER NOT NULL DEFAULT 0, published_at TEXT, collected_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS retention(
  video_id TEXT NOT NULL, ratio REAL NOT NULL, watch REAL NOT NULL, relative REAL,
  collected_at TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY(video_id, ratio));
CREATE TABLE IF NOT EXISTS craft_notes(
  id INTEGER PRIMARY KEY AUTOINCREMENT, source_id TEXT NOT NULL, source TEXT NOT NULL, url TEXT NOT NULL,
  published TEXT, note TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS scorecard(
  video_id TEXT NOT NULL, metric TEXT NOT NULL, value REAL, target REAL NOT NULL, status TEXT NOT NULL,
  variable TEXT, note TEXT, created_at TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY(video_id, metric));
CREATE TABLE IF NOT EXISTS remedies(
  id INTEGER PRIMARY KEY AUTOINCREMENT, format TEXT NOT NULL, metric TEXT NOT NULL, variable TEXT NOT NULL,
  directive TEXT NOT NULL, basis TEXT, baseline REAL NOT NULL, baseline_n INTEGER NOT NULL, spread REAL NOT NULL,
  started_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE', result TEXT, closed_at TEXT);
CREATE TABLE IF NOT EXISTS remedy_videos(
  remedy_id INTEGER NOT NULL, video_id TEXT NOT NULL, PRIMARY KEY(remedy_id, video_id));
CREATE TABLE IF NOT EXISTS tracked_channels(
  channel_id TEXT PRIMARY KEY, handle TEXT, title TEXT, source TEXT NOT NULL, published_at TEXT, country TEXT,
  uploads TEXT, last_upload_at TEXT, added_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS channel_snaps(
  channel_id TEXT NOT NULL, day TEXT NOT NULL, subs INTEGER, views INTEGER NOT NULL, videos INTEGER NOT NULL,
  PRIMARY KEY(channel_id, day));
CREATE TABLE IF NOT EXISTS tracked_videos(
  video_id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, title TEXT NOT NULL, published_at TEXT NOT NULL,
  duration_s INTEGER NOT NULL DEFAULT 0, first_seen TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS video_snaps(
  video_id TEXT NOT NULL, bucket INTEGER NOT NULL, age_hours INTEGER NOT NULL, views INTEGER NOT NULL,
  likes INTEGER, comments INTEGER, collected_at TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY(video_id, bucket));
CREATE TABLE IF NOT EXISTS packaging_scores(
  video_id TEXT NOT NULL, idx INTEGER NOT NULL, format TEXT NOT NULL, title TEXT NOT NULL, score REAL, parts TEXT, notes TEXT,
  passed INTEGER NOT NULL DEFAULT 0, chosen INTEGER NOT NULL DEFAULT 0, mode TEXT NOT NULL, rubric TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY(video_id, idx));
CREATE TABLE IF NOT EXISTS metric_reads(
  video_id TEXT NOT NULL, name TEXT NOT NULL, day TEXT NOT NULL, value REAL NOT NULL, PRIMARY KEY(video_id, name, day));
CREATE TABLE IF NOT EXISTS traffic_reads(
  video_id TEXT NOT NULL, age_hours INTEGER NOT NULL, status TEXT NOT NULL, shorts_views REAL, shorts_engaged REAL,
  total_views REAL, sources TEXT, error TEXT, collected_at TEXT NOT NULL DEFAULT (datetime('now')),
  PRIMARY KEY(video_id, age_hours));
CREATE TABLE IF NOT EXISTS settings(
  key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT (datetime('now')));
"""

# Columns added after the first release: (table, column, declaration)
MIGRATIONS = [
    ("publications", "format", "TEXT"),
    ("publications", "session_uri", "TEXT"),
    ("publications", "error", "TEXT"),
    ("publications", "variant", "TEXT"),
    ("publications", "thumb_variant", "TEXT"),
    ("publications", "captions", "TEXT"), ("publications", "playlists", "TEXT"),  # 'OK' once attached
    ("publications", "publish_slot", "TEXT"),  # exp004: local publish time this upload was assigned, e.g. '07:00'
    ("publications", "length_variant", "TEXT"),  # exp005: 'S' or 'L', long-form only
    ("publications", "title_variant", "TEXT"),  # exp007: 'N' (no title band) or 'T' (title band), shorts only
    ("publications", "topic_slot", "TEXT"),  # exp008: 'T' (rising topic from OPS/config/trend_topics.json) or 'B', long-form only
    ("publications", "trend_id", "TEXT"),  # exp008: id of the rising topic a T video was made on
    # what each earlier video was made of, for the repetition checks (reviewer.check_originality)
    ("benchmarks", "channel_id", "TEXT"), ("benchmarks", "channel_published_at", "TEXT"), ("benchmarks", "channel_subs", "INTEGER"),
    ("scripts", "title", "TEXT"), ("scripts", "datasets", "TEXT"), ("scripts", "key_expr", "TEXT"),
    ("scripts", "timing", "TEXT"),  # rendered line starts and scene types, so a retention curve can be read line by line (learner)
    ("scripts", "conclusion", "TEXT"), ("scripts", "insight", "TEXT"), ("scripts", "scenes", "TEXT"), ("scripts", "music", "TEXT"),
]



def connect(path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(path) if path else config.DB_PATH
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    for table, col, decl in MIGRATIONS:
        if col not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    con.commit()
    return con


def get_setting(con: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    r = con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return r["value"] if r else default


def set_setting(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("INSERT INTO settings(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
                "updated_at=datetime('now')", (key, value))
    con.commit()
