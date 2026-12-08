"""The watchdog starts production only when it is clearly safe (no network, no cost)."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import watchdog  # noqa: E402

KST = timezone(timedelta(hours=9))


def at(h, m=0, d=8):
    return datetime(2026, 12, d, h, m, tzinfo=KST)


def run(ts):
    return {"created_at": ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}


def test_dispatches_inside_window_when_nothing_started():
    old = [run(at(21, 35, d=7))]  # yesterday's publish check
    assert watchdog.decide(at(7, 30), old, "true")[0] == "dispatch"
    assert watchdog.decide(at(7, 30), [], "true")[0] == "dispatch"


def test_window_edges_use_the_real_clock():
    assert watchdog.decide(at(6, 16), [], "true")[0] == "skip"
    assert watchdog.decide(at(6, 17), [], "true")[0] == "dispatch"
    assert watchdog.decide(at(8, 30), [], "true")[0] == "dispatch"
    assert watchdog.decide(at(8, 31), [], "true")[0] == "skip"
    assert watchdog.decide(at(23, 0), [], "true")[0] == "skip"


def test_any_run_today_blocks_even_a_failed_or_odd_one():
    assert watchdog.decide(at(7, 30), [run(at(6, 20))], "true")[0] == "skip"
    assert watchdog.decide(at(7, 30), [run(at(6, 1))], "true")[0] == "skip"


def test_unclear_means_do_nothing():
    assert watchdog.decide(at(7, 30), None, "true")[0] == "skip"
    assert watchdog.decide(at(7, 30), [{"x": 1}], "true")[0] == "skip"
    assert watchdog.decide(at(7, 30), [{"created_at": "bad"}], "true")[0] == "skip"


def test_autorun_must_be_true():
    for v in ("", "false", "True", None):
        assert watchdog.decide(at(7, 30), [], v)[0] == "skip"


def test_dispatch_asks_only_for_production(monkeypatch):
    calls = []
    monkeypatch.setattr(watchdog, "gh", lambda a, f=(): (calls.append((a, tuple(f))) or (0, '{"workflow_runs": []}')))
    monkeypatch.setattr(watchdog, "decide", lambda *a: ("dispatch", "x"))
    assert watchdog.main("o/r", "true") == 0
    post = [c for c in calls if "POST" in c[0]][0]
    assert post[1] == ("ref=main", "inputs[production]=yes")
