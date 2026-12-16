"""Health checks, shadow only: they report and never stop, change or re-judge anything (no model call, no API call, no cost).

1. metrics  collection problems in the stored numbers: a snapshot that never came, a reference count that stopped moving,
            a number that went backwards or jumped, and metrics steps that failed in recent daily runs.
2. costs    per video: Claude API calls, USD and tokens from the cost ledger, plus production run seconds from the run logs.
3. stall    production stopped without anyone noticing: the last two production runs both ended in HOLD, or no upload was
            made for a day.
4. overlap  our titles against the competitor titles we already collect (benchmark + tracker): a title too close to one of
            theirs is listed for a look. The reviewer's own repetition checks against our videos stay as they are.

Verdict inputs (`views` per age) are only read here. Nothing is written to `metrics`.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re
import sqlite3
from pathlib import Path

from ..core import config
from . import analyst

GRACE_HOURS = 24        # a snapshot later than its age + this is reported missing
STUCK_DAYS = 3          # this many daily reference reads in a row with the same value is reported as stuck
STUCK_MAX_AGE_H = 672   # a video older than 28 days may well stop moving; not reported
JUMP_X, JUMP_MIN = 10.0, 500  # a day-over-day reference jump of at least 10x and +500 views is reported
RECENT_RUNS = 3         # daily runs read for metrics step errors
OVERLAP_LIMIT = 0.85    # title similarity (lower-case, digits folded) that is listed
OVERLAP_DAYS = 30
HOLD_RUNS = 2           # this many production runs in a row ending in HOLD is reported
NO_UPLOAD_HOURS = 26    # no upload made for this long is reported (one daily run plus a late start)


def _t(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def record_read(con: sqlite3.Connection, video_id: str, name: str, value: float, now: dt.datetime) -> None:
    """One reference read per video, metric and UTC day (the last read of the day wins). Only `apiViews` uses it."""
    con.execute("INSERT OR REPLACE INTO metric_reads(video_id, name, day, value) VALUES(?,?,?,?)",
                (video_id, name, now.date().isoformat(), float(value)))


def metrics(con: sqlite3.Connection, now: dt.datetime | None = None, runs_dir: Path | None = None) -> list[dict]:
    now = now or dt.datetime.now(dt.timezone.utc)
    out: list[dict] = []
    for p in con.execute("SELECT video_id, publish_at FROM publications WHERE status='PUBLIC' AND publish_at IS NOT NULL").fetchall():
        vid, age = p["video_id"], (now - _t(p["publish_at"])).total_seconds() / 3600
        rows = {(r["age_hours"], r["name"]): r["value"] for r in con.execute("SELECT age_hours, name, value FROM metrics WHERE video_id=?", (vid,))}
        for a in analyst.AGES_HOURS:
            if age >= a + GRACE_HOURS and (a, "views") not in rows:
                out.append({"kind": "missing", "video_id": vid, "detail": f"{a // 24}일차 스냅샷 없음(공개 {age:.0f}시간 경과)"})
        views = [(a, rows[(a, "views")]) for a in analyst.AGES_HOURS if (a, "views") in rows]
        for (a1, v1), (a2, v2) in zip(views, views[1:]):
            if v2 < v1:
                out.append({"kind": "abnormal", "video_id": vid, "detail": f"누적 조회가 줄어듦: {a1 // 24}일차 {v1:g} → {a2 // 24}일차 {v2:g}"})
        for a, v in views:
            s = rows.get((a, "views_settled"))
            if s is not None and s < v:
                out.append({"kind": "abnormal", "video_id": vid, "detail": f"{a // 24}일차 재수집 값({s:g})이 고정 값({v:g})보다 작음"})
        if any(v is not None and v < 0 for v in rows.values()):
            out.append({"kind": "abnormal", "video_id": vid, "detail": "음수 지표 값"})
        reads = [r["value"] for r in con.execute("SELECT value FROM metric_reads WHERE video_id=? AND name='apiViews' ORDER BY day", (vid,))]
        for x, y in zip(reads, reads[1:]):
            if y < x:
                out.append({"kind": "abnormal", "video_id": vid, "detail": f"공개 API 조회가 줄어듦 {x:g} → {y:g}"})
            elif y >= JUMP_MIN + x and y >= JUMP_X * max(x, 1):
                out.append({"kind": "abnormal", "video_id": vid, "detail": f"공개 API 조회 급증 {x:g} → {y:g}(확인 필요)"})
        if len(reads) >= STUCK_DAYS and age < STUCK_MAX_AGE_H and len(set(reads[-STUCK_DAYS:])) == 1:
            out.append({"kind": "stuck", "video_id": vid, "detail": f"공개 API 조회가 {STUCK_DAYS}일 연속 {reads[-1]:g}(실제 정체일 수 있음)"})
    errs = run_errors(runs_dir)
    if errs:
        out.append({"kind": "api_error", "video_id": None, "detail": f"최근 daily {RECENT_RUNS}회 중 {len(errs)}회 지표 수집 실패: {errs[-1][:160]}"})
    return out


def run_errors(runs_dir: Path | None = None) -> list[str]:
    """Errors of the `metrics` step in the last RECENT_RUNS daily run logs, oldest first."""
    d = runs_dir or (config.DATA_DIR / "runs")
    files = sorted(d.glob("????-??-??*.json")) if d.exists() else []
    out = []
    for f in files[-RECENT_RUNS:]:
        try:
            steps = json.loads(f.read_text()).get("steps", [])
        except (OSError, ValueError, AttributeError):
            continue
        out += [str(s["error"]) for s in steps if s.get("step") == "metrics" and s.get("error")]
    return out


_TOK = re.compile(r"\b(in|out)=(\d+)")


def costs(con: sqlite3.Connection, runs_dir: Path | None = None) -> list[dict]:
    """Per video: Claude calls, USD, output tokens (ledger units) and input tokens where the ledger note has them
    (recorded from 2026-12-10; earlier rows say N/A), and the summed run seconds of the daily runs that made it."""
    by: dict[str, dict] = {}
    for r in con.execute("SELECT video_id, usd, units, note FROM cost_ledger WHERE provider='anthropic' AND video_id IS NOT NULL ORDER BY id"):
        v = by.setdefault(r["video_id"], {"video_id": r["video_id"], "calls": 0, "usd": 0.0, "out_tokens": 0, "in_tokens": 0,
                                          "in_known": 0, "run_seconds": None})
        v["calls"] += 1
        v["usd"] += r["usd"] or 0.0
        v["out_tokens"] += int(r["units"] or 0)
        toks = dict(_TOK.findall(r["note"] or ""))
        if "in" in toks:
            v["in_tokens"] += int(toks["in"])
            v["in_known"] += 1
    d = runs_dir or (config.DATA_DIR / "runs")
    for f in (sorted(d.glob("????-??-??-*.json")) if d.exists() else []):
        try:
            o = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        vid, secs = o.get("video_id"), o.get("run_seconds")
        if vid and isinstance(secs, (int, float)):
            v = by.setdefault(vid, {"video_id": vid, "calls": 0, "usd": 0.0, "out_tokens": 0, "in_tokens": 0, "in_known": 0, "run_seconds": None})
            v["run_seconds"] = (v["run_seconds"] or 0) + secs
    for v in by.values():
        v["usd"] = round(v["usd"], 4)
        if not v["in_known"]:
            v["in_tokens"] = None  # every call predates the input-token note
    return sorted(by.values(), key=lambda v: v["video_id"])


def stall(con: sqlite3.Connection, now: dt.datetime | None = None, runs_dir: Path | None = None) -> list[dict]:
    """Reads only. `repeat_hold`: the last HOLD_RUNS production run logs (by start time) all ended in HOLD.
    `no_upload`: the newest upload (any state but removed) is older than NO_UPLOAD_HOURS. Only when the owner switch lets
    production run at all (otherwise a quiet channel is intended), and never for a channel with no upload yet."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if config.prod_blocked_reason("prod"):
        return []
    out: list[dict] = []
    d = runs_dir or (config.DATA_DIR / "runs")
    logs = []
    for f in (sorted(d.glob("????-??-??*.json")) if d.exists() else []):
        try:
            o = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(o, dict) and o.get("env") == "prod" and o.get("result") and o.get("started"):
            logs.append(o)
    logs.sort(key=lambda o: o["started"])
    last = logs[-HOLD_RUNS:]
    if len(last) == HOLD_RUNS and all(o["result"] == "HOLD" for o in last):
        who = ", ".join(sorted({o["video_id"] for o in last if o.get("video_id")})) or "no number"
        out.append({"kind": "repeat_hold", "video_id": None,
                    "detail": f"production ended in HOLD {HOLD_RUNS} runs in a row ({who}): {str(last[-1].get('reason', ''))[:140]}"})
    row = con.execute("SELECT MAX(created_at) AS t FROM publications WHERE status != 'REMOVED'").fetchone()
    if row and row["t"]:
        t = _t(row["t"].replace(" ", "T"))
        t = t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
        hours = (now - t).total_seconds() / 3600
        if hours >= NO_UPLOAD_HOURS:
            out.append({"kind": "no_upload", "video_id": None, "detail": f"no upload for {hours:.0f} hours (limit {NO_UPLOAD_HOURS})"})
    return out


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\d$,.%]+", "#", t.lower())).strip()


def overlap(con: sqlite3.Connection, limit: float = OVERLAP_LIMIT, days: int = OVERLAP_DAYS) -> list[dict]:
    ours = con.execute(f"SELECT video_id, title FROM scripts WHERE title IS NOT NULL AND created_at >= datetime('now', '-{days} days')").fetchall()
    theirs = [(r["video_id"], r["title"]) for r in con.execute("SELECT video_id, title FROM tracked_videos UNION SELECT video_id, title FROM benchmarks")]
    out = []
    for o in ours:
        a = _norm(o["title"])
        best = max(((difflib.SequenceMatcher(None, a, _norm(t)).ratio(), vid, t) for vid, t in theirs), default=None)
        if best and best[0] >= limit:
            out.append({"kind": "overlap", "video_id": o["video_id"], "detail": f"제목이 경쟁 영상 {best[1]}와 {best[0]:.2f} 유사: {best[2][:80]!r}"})
    return out


def run(con: sqlite3.Connection, now: dt.datetime | None = None, runs_dir: Path | None = None) -> dict:
    items = metrics(con, now, runs_dir)
    try:  # a damaged run log must not take the other readings down with it
        items += stall(con, now, runs_dir)
    except Exception as e:  # noqa: BLE001
        items.append({"kind": "api_error", "video_id": None, "detail": f"stall check failed: {type(e).__name__}"})
    items += overlap(con)
    counts: dict[str, int] = {}
    for i in items:
        counts[i["kind"]] = counts.get(i["kind"], 0) + 1
    return {"mode": "shadow", "counts": counts, "items": items}
