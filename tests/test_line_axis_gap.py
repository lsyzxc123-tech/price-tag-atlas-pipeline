"""A line chart whose data leaves its y range is turned back at plan time; a missing month breaks the drawn line (12-20: two renders
and two reviews spent on exactly these two faults)."""
import graphharness as H
from pta.agents import graph_check as g, planner
from pta.render import scenes

DL = H.data_load()


def _plan(sp):
    return H.with_scene(H.base_plan("short"), sp)


def test_axis_too_small_for_the_data_is_a_plan_problem():
    p = _plan(H.line(y=(230, 250)))
    found = planner.axis_problems(p, H.timeline(p), DL)
    assert len(found) == 1 and "too small for the data" in found[0] and "widen y" in found[0]


def test_axis_that_holds_the_data_passes():
    p = _plan(H.line())
    assert planner.axis_problems(p, H.timeline(p), DL) == []


def test_missing_month_splits_the_series_into_runs():
    ser = [("2025-08", 1.0), ("2025-09", 2.0), ("2025-11", 3.0), ("2025-12", 4.0)]
    segs = scenes._segments(ser)
    assert [[ym for ym, _ in s] for s in segs] == [["2025-08", "2025-09"], ["2025-11", "2025-12"]]
    assert len(scenes._segments(ser[:2])) == 1 and scenes._segments([]) == []
