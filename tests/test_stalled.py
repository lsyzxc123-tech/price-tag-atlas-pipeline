"""Zero-cost synthetic tests of the closing rule (stalled.py is not wired into the daily run)."""
from pta.agents import stalled as s

CAP, CALL = 3.0, 0.5


def _fail(states, vid, day, kind="content", q="Which pay goes further after rent in two cities?"):
    return s.record_failure(states, vid, day, kind, question=q)


def test_two_tries_on_one_utc_day_do_not_close():
    st = {}
    for _ in range(4):
        _fail(st, "s100", "2026-12-13")
    assert st["s100"].fail_days == ["2026-12-13"] and not st["s100"].closed
    assert s.decide(st, "s100", "content", 1.0, CAP, CALL) == s.PROCEED


def test_two_different_utc_days_close_at_the_boundary():
    st = {}
    _fail(st, "s100", "2026-12-13")  # 23:59 UTC
    _fail(st, "s100", "2026-12-14")  # 00:00 UTC next day
    assert st["s100"].closed and st["s100"].fail_days == ["2026-12-13", "2026-12-14"]
    assert s.decide(st, "s100", "content", 1.0, CAP, CALL) == s.CLOSE_AND_ADVANCE


def test_restart_and_double_close_are_idempotent_and_never_reopen():
    st = {}
    _fail(st, "s100", "2026-12-13"); _fail(st, "s100", "2026-12-14")
    first = (list(st["s100"].fail_days), st["s100"].reason)
    _fail(st, "s100", "2026-12-14"); _fail(st, "s100", "2026-12-15")  # a restart replays the record, a later try is added
    assert st["s100"].closed and st["s100"].fail_days == first[0] and st["s100"].reason == first[1]
    assert s.decide(st, "s100", None, 1.0, CAP, CALL) == s.NO_PAID_RETRY  # a later run does not spend on a closed number


def test_same_content_under_a_new_number_is_blocked_and_a_different_one_is_not():
    st = {}
    _fail(st, "s100", "2026-12-13"); _fail(st, "s100", "2026-12-14")
    assert not s.next_content_allowed(st, "Which pay goes further after rent, in these two cities?")
    assert s.next_content_allowed(st, "How much more does a used truck cost than three years ago?")


def test_system_errors_hold_and_never_count_a_day():
    st = {}
    for day in ("2026-12-13", "2026-12-14", "2026-12-15"):
        _fail(st, "s100", day, kind="system")
    assert st["s100"].fail_days == [] and not st["s100"].closed
    assert s.decide(st, "s100", "system", 1.0, CAP, CALL) == s.HOLD_SYSTEM


def test_classifying_plan_problems_is_conservative():
    assert s.kind_of_problems(["caption number 4 is not backed by its facts"]) == "content"
    assert s.kind_of_problems(["text runs off the frame: 'x'"]) == "system"
    assert s.kind_of_problems(["a scene cannot be drawn: ValueError: x"]) == "system"
    assert s.kind_of_problems(["something new nobody has seen"]) == "system"  # doubt never closes a video
    assert s.kind_of_problems(["caption number 4 is not backed by its facts", "text is too small to read"]) == "system"
    assert s.kind_of_problems([]) == "system"


def test_cap_reached_blocks_paid_retry_without_counting_a_failure_day():
    st = {}
    assert s.decide(st, "s100", "content", 2.9, CAP, CALL) == s.NO_PAID_RETRY
    assert "s100" not in st  # nothing recorded: a budget stop is not a failure day


def test_normal_completion_leaves_no_state():
    st = {}
    assert s.decide(st, "s101", None, 0.0, CAP, CALL) == s.PROCEED and st == {}
