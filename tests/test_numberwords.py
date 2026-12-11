"""Number speech rule n1: pair readings of whole numbers become full numbers in `say` only; everything else stays."""
import copy
import json

import pytest

from pta.agents import numberwords as nw
from pta.agents import speechcheck as sc

ON = {"mode": "on", "version": "n1", "from": None, "active": True}
OFF = {"mode": "off", "version": "n1", "from": None, "active": False}


@pytest.mark.parametrize("say,cap,expect", [
    ("It costs forty two sixty four a month.", "It costs $4,264 a month.", "It costs four thousand two hundred sixty four a month."),
    ("Rent is twelve oh five.", "Rent is $1,205.", "Rent is one thousand two hundred five."),
    ("Rent is forty two hundred.", "Rent is 4,200.", "Rent is four thousand two hundred."),
    ("Forty two sixty four, every month.", "4,264, every month.", "Four thousand two hundred sixty four, every month."),
])
def test_pair_reading_becomes_full_number(say, cap, expect):
    new, notes = nw.rewrite_line(say, cap)
    assert new == expect and notes[0]["status"] == "rewritten"
    # reading the new words back gives the caption's number
    assert nw.to_int(notes[0]["new"].lower().replace(",", "").replace(".", "").split()) == notes[0]["n"]


@pytest.mark.parametrize("say,cap", [
    ("In nineteen eighty four it began.", "In 1984 it began."),                       # year
    ("About forty two point six four dollars.", "About $42.64."),                      # decimal money
    ("Up three point five percent.", "Up 3.5%."),                                      # decimal, percent
    ("Down twelve percent.", "Down 12%."),                                             # small number
    ("The zip is nine oh two one oh.", "The zip is 90210."),                           # identifier
    ("Call code twelve thirty four.", "Call code 1234."),                              # after "code"
    ("It costs four thousand two hundred sixty four.", "It costs $4,264."),            # already full
    ("It costs four thousand, two hundred and sixty four.", "It costs $4,264."),       # already full, with "and"
])
def test_other_readings_are_left_alone(say, cap):
    new, _ = nw.rewrite_line(say, cap)
    assert new == say


def test_other_words_are_untouched():
    say = "Forty two sixty four here, and twelve percent there, in nineteen ninety nine."
    new, _ = nw.rewrite_line(say, "$4,264 here, and 12% there, in 1999.")
    assert new == "Four thousand two hundred sixty four here, and twelve percent there, in nineteen ninety nine."


def plan_with(say, cap):
    return {"script": [{"id": "l1", "say": say, "cap": cap}], "data_points": {"rent": {"expr": "4264", "unit": "usd"}}}


def test_apply_changes_only_say_and_is_idempotent():
    p = plan_with("It costs forty two sixty four.", "It costs $4,264.")
    before = copy.deepcopy(p)
    out, log = nw.apply(p, ON)
    assert p == before  # input not modified
    assert out["script"][0]["cap"] == before["script"][0]["cap"]
    assert out["data_points"] == before["data_points"]
    assert out["script"][0]["say"] == "It costs four thousand two hundred sixty four."
    assert out["number_speech"] == "n1" and log[0]["status"] == "rewritten"
    again, _ = nw.apply(out, ON)
    assert again == out


def test_off_returns_plan_unchanged():
    p = plan_with("It costs forty two sixty four.", "It costs $4,264.")
    out, log = nw.apply(p, OFF)
    assert out is p and log == []
    assert "number_speech" not in out


def test_default_config_is_off(tmp_path):
    assert nw.settings(path=tmp_path / "missing.json")["active"] is False
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"mode": "on", "from": "2999-01-01T00:00:00+00:00"}))
    assert nw.settings(path=f)["active"] is False  # not yet started


def test_pair_vs_full_value_is_not_confused():
    assert nw.to_int("forty two sixty four".split()) is None
    assert nw.digit_string("forty two sixty four".split()) == "4264"
    assert nw.to_int("four thousand two hundred sixty four".split()) == 4264
    assert nw.to_int("one million two hundred thousand".split()) == 1200000


def test_asr_notation_difference_is_not_a_pronunciation_error():
    """Script read in pairs, recognizer wrote $42.64: same digits, so a notation difference (not critical)."""
    d = sc.compare(["It is forty two sixty four."], [(w, i * .3, i * .3 + .3) for i, w in enumerate("It is $42.64.".split())])["diffs"]
    assert [(x["kind"], x["critical"]) for x in d] == [("ambiguous_reading", False)]


def test_real_value_difference_stays_critical():
    full = "It is four thousand two hundred sixty four dollars."
    for heard in ("It is $42.64.", "It is $4,246."):
        d = sc.compare([full], [(w, i * .3, i * .3 + .3) for i, w in enumerate(heard.split())])["diffs"]
        assert d and d[0]["critical"] and d[0]["kind"] == "other"
    assert sc.compare([full], [(w, i * .3, i * .3 + .3) for i, w in enumerate("It is $4,264.".split())])["diffs"] == []
