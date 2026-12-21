"""Code-only checks that run before the render: counter against its scene, months against the data, text slips."""
import copy
import json
from pathlib import Path

import pytest

from pta import plan as planmod
from pta.agents import prechecks, producer, reviewer
from pta.adapters.tts_kokoro import FakeTTS

# Anchored to the repository, so the file passes from any working directory (pytest run inside tests/ too).
PLANS = Path(__file__).resolve().parents[1] / "ops.sample" / "plans"
SHORT = str(PLANS / "s001-cpi-100-dollars.json")


def grid(**kw):
    sp = {"type": "unit_grid", "base": 100, "counter": {"from": 100, "to": 100, "prefix": "$"}, **kw}
    return {"script": [{"id": "g", "say": "x", "cap": "x", "scene": sp}], "titles": ["t"]}


def test_a_counter_that_stops_on_the_grids_own_count_passes():
    assert prechecks.scene_values(grid(fade=40, counter={"from": 100, "to": 60})) == []
    assert prechecks.scene_values(grid(add=25, counter={"from": 100, "to": 125})) == []
    assert prechecks.scene_values(grid()) == []


def test_s006_a_counter_that_disagrees_with_its_grid_fails():
    out = prechecks.scene_values(grid(fade=40, counter={"from": 100, "to": 71, "prefix": "$"}))
    assert len(out) == 1 and "$71" in out[0] and "60 squares" in out[0]
    assert prechecks.scene_values(grid(add=25, counter={"from": 100, "to": 100}))


def test_month_missing_from_the_data_is_found_before_the_render():
    series = {"2025-08": 1.0, "2025-09": 1.1, "2025-11": 1.2, "2025-12": 1.3}  # 2025-10 absent
    plan = grid()
    plan["script"][0]["cap"] = "In October 2025 prices rose."
    plan["script"][0]["say"] = "Prices rose every month since August 2025."
    out = prechecks.data_period(plan, {"cpi": series})
    assert any("October 2025" in e and "no value" in e for e in out)
    assert any("every month" in e and "2025-10" in e for e in out)
    plan["script"][0]["cap"] = "In November 2025 prices rose."
    plan["script"][0]["say"] = "Prices rose since August 2025."
    assert prechecks.data_period(plan, {"cpi": series}) == []


def test_a_month_after_the_newest_data_is_found():
    series = {"2025-08": 1.0, "2025-09": 1.1}
    plan = grid()
    plan["script"][0]["cap"] = "By January 2026 it will be higher."
    assert any("after the newest data" in e for e in prechecks.data_period(plan, {"cpi": series}))


@pytest.mark.parametrize("text", ["Prices rose rose again.", "Prices  rose.", "Prices rose .", "He said \"prices rose.",
                                  "Value is nan today.", "Rent is @rent_now today.", "Rent (up."])
def test_text_slips_are_found(text):
    plan = grid()
    plan["script"][0]["cap"] = text
    assert prechecks.text_hygiene(plan)


def test_clean_text_and_number_words_pass():
    plan = grid()
    plan["script"][0]["cap"] = "Back in twenty twenty, none of this was true."
    assert prechecks.text_hygiene(plan) == []


def test_the_sample_plans_pass_every_precheck():
    for f in (PLANS / "s001-cpi-100-dollars.json", PLANS / "l001-cpi-100-dollars-by-decade.json"):
        plan = planmod.resolve(planmod.load_raw(f))
        assert prechecks.scene_values(plan) == [] and prechecks.text_hygiene(plan) == [], f


def test_preflight_reports_the_new_checks_by_name(con, env):
    prep = producer.prepare(SHORT, con, tts=FakeTTS())
    for key in ("raw", "plan"):
        prep[key]["script"][0]["cap"] += " It rose rose."
    names = [x.split(":", 1)[0] for x in reviewer.preflight(prep)]
    assert "text_hygiene" in names
