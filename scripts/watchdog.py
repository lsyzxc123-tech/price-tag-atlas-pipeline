"""Watchdog for the daily production run. No AI, no secrets: it reads this repository's run list and, only when it is
clearly safe, starts the production run once (production=yes). Anything unclear means do nothing.

Allowed only between WINDOW_START and WINDOW_END (KST), judged by the real clock at execution time.
Any daily run created since SINCE (KST) of any kind or state (queued, running, failed, cancelled) counts as "already started".
"""
import json
import subprocess
import sys
from datetime import datetime, time, timedelta, timezone

KST = timezone(timedelta(hours=9))
WINDOW_START = time(6, 17)
WINDOW_END = time(8, 30)
SINCE = time(6, 0)  # earlier than the cron, so a run that began slightly before the window still counts


def parse(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def decide(now, runs, autorun):
    """-> (action, reason). action is 'dispatch' or 'skip'. Pure function."""
    if autorun != "true":
        return "skip", "autorun off"
    local = now.astimezone(KST)
    if not (WINDOW_START <= local.time() <= WINDOW_END):
        return "skip", "outside window"
    if not isinstance(runs, list):
        return "skip", "run list unreadable"
    since = datetime.combine(local.date(), SINCE, tzinfo=KST)
    try:
        started = [r for r in runs if parse(r["created_at"]) >= since]
    except (KeyError, TypeError, ValueError):
        return "skip", "run list unclear"
    if started:
        return "skip", "today's run already started"
    return "dispatch", "no run started today"


def gh(args, fields=()):
    cmd = ["gh", "api", *args]
    for f in fields:
        cmd += ["-f", f]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return out.returncode, out.stdout


def main(repo, autorun):
    rc, body = gh(["-X", "GET", f"repos/{repo}/actions/workflows/daily.yml/runs?per_page=50"])
    try:
        runs = json.loads(body)["workflow_runs"] if rc == 0 else None
    except (ValueError, KeyError, TypeError):
        runs = None
    action, why = decide(datetime.now(timezone.utc), runs, autorun)
    if action == "dispatch":
        rc, _ = gh(["-X", "POST", f"repos/{repo}/actions/workflows/daily.yml/dispatches"], ["ref=main", "inputs[production]=yes"])
        print("watchdog: dispatched" if rc == 0 else "watchdog: dispatch failed")
        return 0 if rc == 0 else 1
    print(f"watchdog: skip ({why})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
