"""A monthly series with a missing month must not be described as unbroken (12-04: 'every month since 2017')."""
from pta.agents import planner

CPI = {f"{y}-{m:02d}": 100.0 for y in (2024, 2025) for m in range(1, 13) if (y, m) != (2025, 10)}
DATA = {"cpi_u": (CPI, {"title": "CPI-U", "publisher": "BLS"}), "oews": ({"a@b": 1.0}, {"title": "OEWS", "publisher": "BLS"})}


def plan(say, ds="cpi_u", title="What $100 lost", description="Your $100 since 2024."):
    return {"sources": [{"dataset": ds}], "titles": [title], "description": description,
            "script": [{"id": "hook", "say": say, "cap": say, "scene": {"type": "bill"}}]}


def test_missing_months_lists_the_hole_only():
    assert planner.missing_months(CPI) == ["2025-10"]
    assert planner.missing_months({"a@b": 1.0}) == []


def test_every_month_against_a_series_with_a_hole_is_a_problem():
    found = planner.continuity_problems(plan("Here's the path, every month since 2024."), DATA)
    assert len(found) == 1 and "line hook" in found[0] and "2025-10" in found[0] and "since <year>" in found[0]


def test_titles_and_descriptions_are_checked_too():
    found = planner.continuity_problems(plan("Since 2024.", title="Prices rose month after month",
                                             description="Without a gap since 2024."), DATA)
    assert [f.split(":")[0] for f in found] == ["continuity wording at title", "continuity wording at description"]


def test_plain_wording_and_complete_series_pass():
    assert planner.continuity_problems(plan("Here's the path since 2024."), DATA) == []
    assert planner.continuity_problems(plan("Every month, the same rent.", ds="oews"), DATA) == []


def test_the_planner_is_told_about_the_hole_up_front():
    text = planner.catalog(DATA)
    assert "Missing months: 2025-10" in text and "every month" in text
    assert text.count("Missing months") == 1
